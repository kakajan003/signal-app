"""Daily learning job: generate thousands of candidates per coin x horizon,
score them only on unseen data (walk-forward with purge/embargo), control
multiple testing (BH-FDR + White's Reality Check), test survivors once on the
final hold-out, move them through shadow -> live, export JSON models."""
import itertools
import math
import time

import numpy as np

from .. import dataset
from .. import features as FT
from . import models as MD
from .registry import Registry
from .rules import RuleBank, cid, cond_mask, eval_signals, regime_cond, regimes
from .stats import bh, breakeven, p_greater, shrunk, wilson
from .wf import Split

DAY = 86400000
REG_NAMES = ["vol_hi", "vol_lo", "trend", "range", "asia", "europe", "us", "night"]


def _apply_conds(X, names, conds):
    m = np.ones(len(X), dtype=bool)
    for c in conds:
        m &= cond_mask(X, names, [c["f"], c["op"], c["v"]])
    return m


def _rule_conds_from_q(bank_conds, thr):
    out = []
    for (fname, side, q), v in zip(bank_conds, thr):
        out.append({"f": fname, "op": ">" if side == "hi" else "<", "v": float(v), "q": q, "side": side})
    return out


def _thr_for(Xtr, names, conds_q):
    """quantile thresholds for given (f, side, q) conditions from training rows."""
    vals = []
    for (f, side, q) in conds_q:
        x = Xtr[:, names.index(f)]
        x = x[~np.isnan(x)]
        if len(x) < 200 or x.max() == x.min():
            vals.append(np.nan)
        else:
            vals.append(float(np.quantile(x, q)))
    return vals


class Combo:
    """one coin x horizon: data, split and everything evaluated on it."""

    def __init__(self, coin, h, X, t, y, sp, cfg, names):
        self.coin, self.h, self.X, self.t, self.y, self.sp, self.cfg, self.names = coin, h, X, t, y, sp, cfg, names
        self.gap = h * 60000


def evaluate_rules(cb, BE, prune=()):
    cfg, names, sp = cb.cfg, cb.names, cb.sp
    cc = cfg["candidates"]
    bank = RuleBank(names, cc["quantiles_low"], cc["quantiles_high"])
    rows, masks = [], []
    for (s, e) in sp.folds:
        tr = sp.train_mask(s)
        te = sp.test_mask(s, e)
        thr = bank.thresholds(cb.X[tr])
        rows.append(np.where(te)[0])
        masks.append(bank.masks(cb.X[te], thr))
    R = np.concatenate(rows)
    MASK = np.vstack(masks)
    tO, yO = cb.t[R], cb.y[R]
    XO = cb.X[R]
    blocks = sp.blocks(4)
    # discovery window: first training window only (no look-ahead)
    dm = sp.discovery_mask()
    thr_d = bank.thresholds(cb.X[dm])
    MD_ = bank.masks(cb.X[dm], thr_d)
    td, yd = cb.t[dm], cb.y[dm]
    score = np.zeros(len(bank.conds))
    for k in range(len(bank.conds)):
        r = eval_signals(MD_[:, k], td, yd, cb.gap)
        if r is None:
            continue
        n, kk = r[1]["n"], r[1]["k"]
        if n >= 30:
            score[k] = abs(kk / n - 0.5) * math.sqrt(n)
    pruned = {k for k, (j, s, q) in enumerate(bank.conds) if names[j] in prune}
    order = [k for k in np.argsort(-score) if score[k] > 0 and k not in pruned]
    egap = np.abs(cb.X[dm][:, names.index("ema_gap_1h")])
    egap = egap[~np.isnan(egap)]
    trend_q = float(np.quantile(egap, 0.7)) if len(egap) > 100 else 0.002
    out = []

    def add(kind, conds_k, mask, extra=None):
        r = eval_signals(mask, tO, yO, cb.gap)
        if r is None:
            r = {1: {"n": 0, "k": 0}, -1: {"n": 0, "k": 0}}
        for d in (1, -1):
            cq = [{"f": bank.names[bank.conds[k][0]], "side": bank.conds[k][1], "q": bank.conds[k][2]} for k in conds_k]
            definition = {"coin": cb.coin, "h": cb.h, "type": kind, "conds": cq, "dir": d}
            if extra:
                definition.update(extra)
            out.append({"id": cid(definition), "def": definition, "n": r[d]["n"], "k": r[d]["k"],
                        "_mask": (kind, tuple(conds_k), extra.get("regime") if extra else None)})
    for k in range(len(bank.conds)):
        add("single", [k], MASK[:, k])
    top2 = order[: cc["pair_top_k"]]
    for a, b in itertools.combinations(top2, 2):
        if bank.conds[a][0] == bank.conds[b][0]:
            continue
        add("pair", [a, b], MASK[:, a] & MASK[:, b])
    top3 = order[: cc["triple_top_k"]]
    for a, b, c in itertools.combinations(top3, 3):
        if len({bank.conds[a][0], bank.conds[b][0], bank.conds[c][0]}) < 3:
            continue
        add("triple", [a, b, c], MASK[:, a] & MASK[:, b] & MASK[:, c])
    RG = regimes(XO, names, trend_q)
    for rn in REG_NAMES:
        for k in order[: cc["regime_top_k"]]:
            add("regime", [k], MASK[:, k] & RG[rn], {"regime": rn, "regime_cond": regime_cond(rn, trend_q)})
    # placebo: same single rules, labels shifted in time (breaks any real link).
    # The number that "pass" here is what pure luck produces.
    pr = cfg["promotion"]
    rng = np.random.default_rng(cfg["candidates"]["seed"] + cb.h)
    yp = np.roll(yO, int(rng.integers(len(yO) // 4, 3 * len(yO) // 4)))
    real_cnt = plac_cnt = 0
    for k in range(len(bank.conds)):
        for yy, which in ((yO, 0), (yp, 1)):
            r = eval_signals(MASK[:, k], tO, yy, cb.gap)
            if r is None:
                continue
            for d in (1, -1):
                if r[d]["n"] >= pr["min_signals"] and r[d]["k"] / r[d]["n"] >= BE + pr["edge_points"]:
                    if which:
                        plac_cnt += 1
                    else:
                        real_cnt += 1
    ctx = {"bank": bank, "R": R, "MASK": MASK, "tO": tO, "yO": yO, "XO": XO, "blocks": blocks, "trend_q": trend_q,
           "RG": RG, "placebo": {"singles": 2 * len(bank.conds), "real_pass": real_cnt, "placebo_pass": plac_cnt}}
    return out, ctx


def _mask_for(res, ctx):
    kind, ks, rn = res["_mask"]
    MASK = ctx["MASK"]
    m = MASK[:, ks[0]].copy()
    for k in ks[1:]:
        m &= MASK[:, k]
    if rn:
        m &= ctx["RG"][rn]
    return m


def evaluate_models(cb, BE, log):
    cfg, names, sp = cb.cfg, cb.names, cb.sp
    cc = cfg["candidates"]
    fams = [f for f in cc["model_families"] if f in MD.FAMILIES]
    refit = int(cfg["walkforward"].get("model_refit_days", 28)) * DAY
    maxr = int(cfg["walkforward"].get("max_rows_model", 30000))
    a, b = sp.folds[0][0], sp.folds[-1][1]
    oos = (cb.t >= a) & (cb.t < b)
    P = {f: np.full(len(cb.t), np.nan) for f in fams}
    s = a
    while s < b:
        e = min(s + refit, b)
        tr = np.where(sp.train_mask(s) & (cb.y != 0))[0]
        te = np.where((cb.t >= s) & (cb.t < e))[0]
        if len(tr) >= 400 and len(te):
            step = max(1, len(tr) // maxr)
            tr = tr[::step]
            y01 = (cb.y[tr] > 0).astype(int)
            for f in fams:
                try:
                    m = MD.fit(f, cb.X[tr], y01, names, seed=cc["seed"])
                    if m is not None:
                        P[f][te] = MD.predict(m, cb.X[te], names)
                except Exception as ex:  # one family failing must not stop the day
                    log(f"  model {f} {cb.coin} {cb.h}: {ex}")
        s = e
    out = []
    R = np.where(oos)[0]
    tO, yO = cb.t[R], cb.y[R]
    for f in fams:
        p = P[f][R]
        for thr in cc["model_thresholds"]:
            with np.errstate(invalid="ignore"):
                d = np.where(p >= thr, 1, np.where(p <= 1 - thr, -1, 0)).astype(np.int8)
            mask = d != 0
            r = eval_signals(mask, tO, yO, cb.gap, dir_row=d)
            definition = {"coin": cb.coin, "h": cb.h, "type": "model", "family": f, "thr": thr}
            n, k = (r["m"]["n"], r["m"]["k"]) if r else (0, 0)
            out.append({"id": cid(definition), "def": definition, "n": n, "k": k, "_p": p, "_R": R, "_d": d})
    return out


def sharp_minute(M, coin):
    """sinyal.py signal on every minute: direction (+1 long / -1 short / 0) for
    the RSI-filtered and the unfiltered rule."""
    C = M[coin]["C"]
    T = M[coin]["T"]
    _, _, _, _, best = FT.sharp_all(C)
    n = len(C)
    idx = np.arange(n)
    ok = idx >= 2885 + 75
    rsi = np.full(n, np.nan)
    rsi[ok] = FT.rsi_steps(C, idx[ok], 5)
    with np.errstate(invalid="ignore"):
        fire = np.abs(best) >= FT.K_SIGMA
        filt = np.where(fire & (best < 0) & (rsi < FT.RSI_E), 1, np.where(fire & (best > 0) & (rsi > 100 - FT.RSI_E), -1, 0))
        nof = np.where(fire, -np.sign(np.nan_to_num(best)), 0)
    return T + 60000, filt.astype(int), nof.astype(int), C


def evaluate_sharp(coin, M, h, sp, cache):
    if coin not in cache:
        cache[coin] = sharp_minute(M, coin)
    tm, filt, nof, C = cache[coin]
    n = len(C)
    y = np.full(n, np.nan)
    y[: n - h] = np.sign(C[h:] - C[:-h])
    a, b = sp.folds[0][0], sp.folds[-1][1]
    out = []
    for flag, dirs in ((True, filt), (False, nof)):
        m = (dirs != 0) & (tm >= a) & (tm < b) & ~np.isnan(y)
        r = eval_signals(m, tm, np.nan_to_num(y), h * 60000, dir_row=dirs)
        definition = {"coin": coin, "h": h, "type": "sharp", "rsi_filter": flag}
        nn, kk = (r["m"]["n"], r["m"]["k"]) if r else (0, 0)
        out.append({"id": cid(definition), "def": definition, "n": nn, "k": kk,
                    "_sharp": (tm, dirs, np.nan_to_num(y).astype(np.int8), m)})
    return out


def detail(res, cb_ctx, BE, cfg):
    """per-candidate stability stats (only for those passing the cheap filter)."""
    kind = res["def"]["type"]
    if kind == "model":
        R, d = res["_R"], res["_d"]
        cb, _ = cb_ctx
        r = eval_signals(d != 0, cb.t[R], cb.y[R], cb.gap, blocks=cb.sp.blocks(4), want_detail=True, dir_row=d)
        return r["m"] if r else None
    if kind == "sharp":
        tm, dirs, y, m = res["_sharp"]
        cb, _ = cb_ctx
        r = eval_signals(m, tm, np.nan_to_num(y), res["def"]["h"] * 60000, blocks=cb.sp.blocks(4), want_detail=True, dir_row=dirs)
        return r["m"] if r else None
    cb, ctx = cb_ctx
    mask = _mask_for(res, ctx)
    r = eval_signals(mask, ctx["tO"], ctx["yO"], cb.gap, blocks=ctx["blocks"], want_detail=True)
    return r[res["def"]["dir"]] if r else None


def passes(res, det, BE, pr):
    n, k = res["n"], res["k"]
    why = []
    if n < pr["min_signals"]:
        why.append(f"az sinyal {n}<{pr['min_signals']}")
    hr = k / n if n else 0
    if hr < BE + pr["edge_points"]:
        why.append(f"isabet {hr:.3f}<{BE + pr['edge_points']:.3f}")
    lo = wilson(k, n)[0] if n else 0
    if lo <= BE:
        why.append(f"güven alt sınırı {lo:.3f}<=BE")
    if det:
        good = [b for b in det.get("blocks", []) if b[0] >= 10]
        above = [b for b in good if b[1] / b[0] > BE]
        if len(good) < pr["min_blocks"] or len(above) < pr["min_blocks"]:
            why.append(f"kararsız: {len(above)}/{len(good)} dönem eşik üstü")
        if det.get("max_day_share", 0) > pr["max_day_share"]:
            why.append(f"tek güne bağlı ({det['max_day_share']:.0%})")
        nw = det.get("n_wo_best_day", 0)
        if nw <= 0 or det.get("k_wo_best_day", 0) / nw <= BE:
            why.append("en iyi gün çıkınca eşik altı")
    if not res.get("fdr"):
        why.append("çoklu test düzeltmesini geçemedi")
    return (len(why) == 0), why


# ---------------------------------------------------------------- hold-out
def holdout_eval(res, cb_ctx, M, cfg, names, sharp_cache):
    cb, ctx = cb_ctx
    d = res["def"]
    sp = cb.sp
    hm = sp.holdout_mask()
    if d["type"] == "sharp":
        tm, filt, nof, C = sharp_cache[cb.coin]
        dirs = filt if d["rsi_filter"] else nof
        h = d["h"]
        y = np.full(len(C), np.nan)
        y[: len(C) - h] = np.sign(C[h:] - C[:-h])
        m = (dirs != 0) & (tm >= sp.hold_start) & ~np.isnan(y)
        r = eval_signals(m, tm, np.nan_to_num(y), h * 60000, dir_row=dirs)
        return r["m"] if r else {"n": 0, "k": 0}
    Xh, th, yh = cb.X[hm], cb.t[hm], cb.y[hm]
    trm = sp.holdout_train_mask()
    if d["type"] == "model":
        tr = np.where(trm & (cb.y != 0))[0]
        step = max(1, len(tr) // int(cfg["walkforward"].get("max_rows_model", 30000)))
        tr = tr[::step]
        m = MD.fit(d["family"], cb.X[tr], (cb.y[tr] > 0).astype(int), names, seed=cfg["candidates"]["seed"])
        if m is None:
            return {"n": 0, "k": 0}
        p = MD.predict(m, Xh, names)
        dd = np.where(p >= d["thr"], 1, np.where(p <= 1 - d["thr"], -1, 0))
        r = eval_signals(dd != 0, th, yh, cb.gap, dir_row=dd)
        return r["m"] if r else {"n": 0, "k": 0}
    conds_q = [(c["f"], c["side"], c["q"]) for c in d["conds"]]
    thr = _thr_for(cb.X[trm], names, conds_q)
    if any(np.isnan(v) for v in thr):
        return {"n": 0, "k": 0}
    conds = _rule_conds_from_q(conds_q, thr)
    mask = _apply_conds(Xh, names, conds)
    if d.get("regime_cond"):
        mask &= cond_mask(Xh, names, d["regime_cond"])
    r = eval_signals(mask, th, yh, cb.gap)
    return r[d["dir"]] if r else {"n": 0, "k": 0}


# ---------------------------------------------------------------- export
def export_model(entry, cb_ctx, names, cfg, now_ms):
    """parameters fitted on ALL data whose labels are known now."""
    cb, ctx = cb_ctx
    d = entry["def"]
    allm = cb.t + cb.h * 60000 <= now_ms
    base = {"id": entry["id"], "coin": d["coin"], "h": d["h"], "type": d["type"], "status": entry["status"],
            "trend_q": ctx["trend_q"]}
    if d["type"] == "sharp":
        base.update(rsi_filter=d["rsi_filter"])
    elif d["type"] == "model":
        tr = np.where(allm & (cb.y != 0))[0]
        step = max(1, len(tr) // int(cfg["walkforward"].get("max_rows_model", 30000)))
        tr = tr[::step]
        m = MD.fit(d["family"], cb.X[tr], (cb.y[tr] > 0).astype(int), names, seed=cfg["candidates"]["seed"])
        if m is None:
            return None
        base.update(model=m, thr=d["thr"], family=d["family"])
    else:
        conds_q = [(c["f"], c["side"], c["q"]) for c in d["conds"]]
        thr = _thr_for(cb.X[allm], names, conds_q)
        if any(np.isnan(v) for v in thr):
            return None
        base.update(conds=[{"f": c["f"], "op": c["op"], "v": c["v"]} for c in _rule_conds_from_q(conds_q, thr)],
                    regime_cond=d.get("regime_cond"), dir=d["dir"])
    return base


# ---------------------------------------------------------------- main
def run(store, cfg, sources, registry_path, now_ms=None, live=None, log=print, coins=None, prune=None):
    """live: dict with 'track' (per model forward stats) and 'status' from the data branch."""
    t_start = time.time()
    now_ms = now_ms or int(time.time() * 1000)
    BE = breakeven(cfg["payout"])
    pr = cfg["promotion"]
    names = FT.NAMES
    coins = coins or cfg["coins"]
    horizons = sorted(set(cfg["horizons_min"]) | set(cfg["event_horizons_min"]))
    reg = Registry(registry_path)
    live = live or {}
    prune = prune or {}
    log(f"dataset: building features for {len(coins)} coins")
    data = dataset.build(store, coins)
    M = data["M"]
    results = []
    combos = {}
    info = {}
    sharp_cache = {}
    for coin in coins:
        D = data["coins"].get(coin)
        if D is None:
            for h in horizons:
                info[f"{coin}-{h}"] = {"rows": 0, "reason": "mum verisi yok"}
            continue
        for h in horizons:
            y_all, _ = dataset.labels(M, coin, D["idx"], h)
            use = ~np.isnan(y_all)
            X, t, y = D["X"][use], D["t"][use], y_all[use]
            sp = Split(t, h, cfg)
            info[f"{coin}-{h}"] = {"rows": int(len(t)), "days": round((t[-1] - t[0]) / DAY, 1) if len(t) else 0,
                                   "reason": sp.reason}
            if not sp.ok:
                continue
            cb = Combo(coin, h, X, t, y, sp, cfg, names)
            t0 = time.time()
            rr, ctx = evaluate_rules(cb, BE, prune=set(prune.get(coin, [])))
            mm = evaluate_models(cb, BE, log)
            ss = evaluate_sharp(coin, M, h, sp, sharp_cache)
            combos[(coin, h)] = (cb, ctx)
            for r in rr + mm + ss:
                r["combo"] = (coin, h)
            results += rr + mm + ss
            info[f"{coin}-{h}"].update(candidates=len(rr) + len(mm) + len(ss), folds=len(sp.folds),
                                       sec=round(time.time() - t0, 1))
            log(f"  {coin} {h}m: {len(rr) + len(mm) + len(ss)} candidates, {len(sp.folds)} folds, {time.time() - t0:.1f}s")
    tested = len(results)
    n = np.array([r["n"] for r in results], dtype=float)
    k = np.array([r["k"] for r in results], dtype=float)
    pv = np.where(n >= 20, p_greater(k, n, BE), 1.0) if tested else np.array([])
    disc = bh(pv, pr["fdr_q"]) if tested else np.array([], bool)
    for r, p, dsc in zip(results, pv, disc):
        r["p"] = float(p)
        r["fdr"] = bool(dsc)
    # cheap filter, then stability details
    cand = [r for r in results if r["n"] >= pr["min_signals"] and r["k"] / max(r["n"], 1) >= BE + pr["edge_points"]]
    wf_pass = []
    for r in cand:
        det = detail(r, combos[r["combo"]], BE, cfg)
        ok, why = passes(r, det, BE, pr)
        r["why"] = why
        r["det"] = det
        if ok:
            wf_pass.append(r)
    plac = {"singles": 0, "real_pass": 0, "placebo_pass": 0}
    for key, (cb, ctx) in combos.items():
        for k2 in plac:
            plac[k2] += ctx["placebo"][k2]
        info[f"{key[0]}-{key[1]}"]["placebo"] = ctx["placebo"]
    log(f"tested {tested} candidates; {len(cand)} pass the cheap filter; {len(wf_pass)} pass walk-forward+FDR; "
        f"placebo singles {plac['placebo_pass']} vs real {plac['real_pass']}")
    # one candidate per family of near-identical variants (same features + direction)
    def sig(r):
        d = r["def"]
        if d["type"] == "model":
            return (d["coin"], d["h"], "model", d["family"])
        if d["type"] == "sharp":
            return (d["coin"], d["h"], "sharp", d["rsi_filter"])
        return (d["coin"], d["h"], d["type"], tuple(sorted(c["f"] + c["side"] for c in d["conds"])), d["dir"], d.get("regime"))
    best_of = {}
    for r in sorted(wf_pass, key=lambda r: r["p"]):
        best_of.setdefault(sig(r), r)
    wf_pass = sorted(best_of.values(), key=lambda r: r["p"])

    # ---------------- registry: hold-out once, shadow, live
    hold_days = max(1, int(pr["holdout_frac"] * 365))
    stats_day = {"date": time.strftime("%Y-%m-%d", time.gmtime(now_ms / 1000)), "tested": tested,
                 "cheap": len(cand), "wf_pass": len(wf_pass), "holdout_tested": 0, "holdout_passed": 0,
                 "promoted": 0, "retired": 0, "placebo": plac}
    for r in wf_pass:
        e = reg.get(r["id"])
        entry = {"id": r["id"], "def": r["def"], "wf": {"n": r["n"], "k": r["k"], "p": r["p"],
                                                        "blocks": (r.get("det") or {}).get("blocks")},
                 "last_wf": now_ms}
        if e is None:
            e = reg.upsert(r["id"], dict(entry, first_seen=now_ms, status="wf_pass", history=[]))
        else:
            e = reg.upsert(r["id"], entry)
        st = e.get("status")
        if st in ("shadow", "live"):
            continue
        if st == "holdout_fail" and now_ms < e.get("retest_after", 0):
            continue
        if st == "retired" and now_ms < e.get("retest_after", 0):
            continue
        cap = int(pr.get("max_models_per_combo", 8))
        used = sum(1 for v in reg.by_status("shadow", "live").values()
                   if v["def"]["coin"] == r["def"]["coin"] and v["def"]["h"] == r["def"]["h"])
        if used >= cap:
            continue
        hr = holdout_eval(r, combos[r["combo"]], M, cfg, names, sharp_cache)
        stats_day["holdout_tested"] += 1
        e["holdout"] = {"n": hr["n"], "k": hr["k"], "t": now_ms,
                        "from": int(combos[r["combo"]][0].sp.hold_start)}
        if hr["n"] >= pr["holdout_min_signals"] and hr["k"] / hr["n"] >= BE + pr["holdout_edge_points"]:
            reg.set_status(r["id"], "shadow", f"hold-out {hr['k']}/{hr['n']}", now_ms)
            e["shadow_since"] = now_ms
            stats_day["holdout_passed"] += 1
        else:
            e["retest_after"] = now_ms + hold_days * DAY
            reg.set_status(r["id"], "holdout_fail", f"hold-out {hr['k']}/{hr['n']}", now_ms)
    # forward (shadow/live) records from the collection ticks
    track = live.get("track", {}).get("models", {})
    status_live = live.get("status", {}).get("models", {})
    for mid, e in list(reg.by_status("shadow", "live").items()):
        tr = track.get(mid, {})
        ls = status_live.get(mid, {})
        if e["status"] == "live" and ls.get("demoted"):
            reg.set_status(mid, "shadow", ls.get("why", "canlı isabet eşik altına düştü"), now_ms)
            e["shadow_since"] = now_ms
            e["shadow_base"] = {"n": tr.get("n", 0), "k": tr.get("k", 0)}
            stats_day["retired"] += 1
            continue
        if e["status"] == "shadow":
            base = e.get("shadow_base", {"n": 0, "k": 0})
            sn = tr.get("n", 0) - base["n"]
            sk = tr.get("k", 0) - base["k"]
            days = (now_ms - e.get("shadow_since", now_ms)) / DAY
            e["shadow"] = {"n": sn, "k": sk, "days": round(days, 1)}
            if days >= pr["shadow_min_days"] and sn >= pr["shadow_min_signals"]:
                if sk / sn >= BE:
                    reg.set_status(mid, "live", f"gölge {sk}/{sn} ({days:.0f} gün)", now_ms)
                    e["live_since"] = now_ms
                    e["live_base"] = {"n": tr.get("n", 0), "k": tr.get("k", 0)}
                    stats_day["promoted"] += 1
                else:
                    e["retest_after"] = now_ms + hold_days * DAY
                    reg.set_status(mid, "retired", f"gölge kaydı eşik altı {sk}/{sn}", now_ms)
                    stats_day["retired"] += 1
            elif days >= pr["shadow_max_days"]:
                e["retest_after"] = now_ms + hold_days * DAY
                reg.set_status(mid, "retired", f"{days:.0f} günde yeterli sinyal yok ({sn})", now_ms)
                stats_day["retired"] += 1
    # models that no longer pass on the updated walk-forward are retired too
    passing = {r["id"] for r in wf_pass}
    res_by_id = {r["id"]: r for r in results}
    for mid, e in list(reg.by_status("shadow", "live").items()):
        r = res_by_id.get(mid)
        if r is not None and mid not in passing and r["n"] >= pr["min_signals"] and r["k"] / r["n"] < BE:
            e["retest_after"] = now_ms + hold_days * DAY
            reg.set_status(mid, "retired", f"güncel walk-forward eşik altı {r['k']}/{r['n']}", now_ms)
            stats_day["retired"] += 1
    reg.add_daily(stats_day)

    # ---------------- export shadow + live models
    exported = []
    for mid, e in reg.by_status("shadow", "live").items():
        d = e["def"]
        key = (d["coin"], d["h"])
        if key not in combos:
            continue
        ex = export_model(e, combos[key], names, cfg, now_ms)
        if ex is None:
            continue
        wn = e["wf"]["n"] + e.get("holdout", {}).get("n", 0)
        wk = e["wf"]["k"] + e.get("holdout", {}).get("k", 0)
        ex["n"] = wn
        ex["p"] = shrunk(wk, wn)
        ex["p_reg"] = regime_rates(res_by_id.get(mid), combos[key])
        ex["wf"] = e["wf"]
        ex["holdout"] = e.get("holdout")
        exported.append(ex)
    # ---------------- report bits
    best = {}
    for r in sorted(results, key=lambda r: r["p"]):
        key = f"{r['combo'][0]}-{r['combo'][1]}"
        lst = best.setdefault(key, [])
        if len(lst) < 5:
            if "why" not in r:
                r["why"] = passes(r, None, BE, pr)[1]
            lst.append({"id": r["id"], "def": r["def"], "n": r["n"], "k": r["k"],
                        "hit": round(r["k"] / r["n"], 4) if r["n"] else None, "p": r["p"], "fdr": r["fdr"],
                        "why": r.get("why", [])})
    by_type = {}
    for r in results:
        by_type[r["def"]["type"]] = by_type.get(r["def"]["type"], 0) + 1
    rep = {"generated": now_ms, "be": BE, "payout": cfg["payout"], "tested": tested, "by_type": by_type,
           "cheap_filter": len(cand), "wf_fdr_pass": len(wf_pass), "placebo": plac,
           "today": stats_day, "combos": info, "best": best, "sec": round(time.time() - t_start, 1),
           "live_models": [m["id"] for m in exported if m["status"] == "live"],
           "shadow_models": [m["id"] for m in exported if m["status"] == "shadow"]}
    reg.save()
    return {"report": rep, "exported": exported, "data": data, "combos": combos, "results": results,
            "sharp": sharp_cache}


def regime_rates(res, cb_ctx):
    """OOS hit counts of a candidate's signals inside each regime."""
    if res is None or res["def"]["type"] not in ("single", "pair", "triple", "regime"):
        return {}
    cb, ctx = cb_ctx
    mask = _mask_for(res, ctx)
    out = {}
    from .fast import greedy
    rows = np.where(mask)[0]
    if len(rows) == 0:
        return {}
    sel = rows[greedy(ctx["tO"][rows], cb.gap)]
    ys = ctx["yO"][sel]
    d = res["def"]["dir"]
    for rn, rm in ctx["RG"].items():
        s = rm[sel] & (ys != 0)
        n = int(s.sum())
        if n:
            out[rn] = {"n": n, "k": int((ys[s] == d).sum())}
    return out
