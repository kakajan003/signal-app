"""Feature statistics, drift (PSI), learning from mistakes, sharp-move early
warning, faithful backtest of the sinyal.py rule, calibration tables."""
import math

import numpy as np

from .. import dataset
from .. import features as FT
from . import models as MD
from .fast import greedy
from .stats import breakeven, wilson

DAY = 86400000
NAMES = FT.NAMES


def feature_stats(data, days=60):
    out = {}
    for coin, D in data["coins"].items():
        t, X = D["t"], D["X"]
        cut = t[-1] - days * DAY
        sel = t >= cut
        fs = {}
        for j, n in enumerate(NAMES):
            x = X[sel, j]
            x = x[~np.isnan(x)]
            allx = X[:, j]
            nn = np.where(~np.isnan(allx))[0]
            first = int(t[nn[0]]) if len(nn) else None
            if len(x) < 50:
                fs[n] = {"n": int(len(x)), "first": first}
                continue
            qs = np.quantile(x, [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
            dec = np.quantile(x, np.linspace(0, 1, 11))
            fs[n] = {"n": int(len(x)), "first": first, "q": [float(v) for v in qs], "dec": [float(v) for v in dec],
                     "mean": float(x.mean()), "sd": float(x.std())}
        out[coin] = fs
    return out


def psi(ref_dec, x):
    """population stability index of sample x against reference decile edges."""
    x = x[~np.isnan(x)]
    if len(x) < 50 or ref_dec is None:
        return None
    edges = np.array(ref_dec, dtype=float)
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    if len(edges) < 3:
        return None
    cnt = np.histogram(x, bins=edges)[0].astype(float)
    exp = np.full(len(cnt), 1.0 / len(cnt))
    act = (cnt + 0.5) / (cnt.sum() + 0.5 * len(cnt))
    return float(np.sum((act - exp) * np.log(act / exp)))


def drift(data, ref_stats, recent_days=7):
    """PSI of the last week vs the reference window, per coin."""
    out = {"coins": {}}
    for coin, D in data["coins"].items():
        t, X = D["t"], D["X"]
        sel = t >= t[-1] - recent_days * DAY
        vals = []
        for j, n in enumerate(NAMES):
            if not FT.HIST.get(n) or n.startswith("t_"):
                continue
            ref = (ref_stats.get(coin) or {}).get(n, {}).get("dec")
            v = psi(ref, X[sel, j])
            if v is not None:
                vals.append((n, v))
        if vals:
            vals.sort(key=lambda z: -z[1])
            out["coins"][coin] = {"psi": float(np.median([v for _, v in vals])),
                                  "top": [[n, round(v, 3)] for n, v in vals[:5]]}
    return out


def _contrib(m, x):
    """feature -> contribution toward the predicted side (positive = pushed it)."""
    t = m.get("type")
    out = {}
    if t in ("single", "pair", "triple", "regime"):
        for c in m.get("conds", []):
            out[c["f"]] = out.get(c["f"], 0) + 1.0
        return out
    if t == "sharp":
        return {"sm_best": 1.0, "rsi_5m": 1.0}
    mm = m.get("model") or {}
    if mm.get("kind") == "logit":
        for f, w, mu, sd, med in zip(mm["feats"], mm["w"], mm["mu"], mm["sd"], mm["med"]):
            v = x[NAMES.index(f)]
            v = med if v is None or (isinstance(v, float) and math.isnan(v)) else v
            out[f] = w * (v - mu) / sd
        return out
    if mm.get("kind") in ("tree", "gbm"):
        trees = mm["trees"] if mm["kind"] == "gbm" else [mm["nodes"]]
        z = [x[NAMES.index(f)] for f in mm["feats"]]
        z = [mm["med"][i] if (v is None or (isinstance(v, float) and math.isnan(v))) else v for i, v in enumerate(z)]
        for nodes in trees:
            i = 0
            while nodes[i][2] != -1:
                f, thr, lft, rgt, val = nodes[i]
                nxt = lft if z[f] <= thr else rgt
                name = mm["feats"][f]
                out[name] = out.get(name, 0.0) + (nodes[nxt][4] - val)
                i = nxt
        return out
    return out


def mistakes(recent, models_by_id, days=7, now_ms=None):
    """which features pushed hardest toward the wrong side, per regime."""
    now_ms = now_ms or max([r["t"] for r in recent] + [0])
    agg = {}
    n_wrong = 0
    for r in recent:
        if r.get("hit") is not False or r["t"] < now_ms - days * DAY:
            continue
        m = models_by_id.get(r["model"])
        x = r.get("x")
        if m is None or x is None:
            continue
        x = [float("nan") if v is None else v for v in x]
        n_wrong += 1
        regs = []
        rv = x[NAMES.index("rv_ratio")]
        if not math.isnan(rv):
            regs.append("vol_hi" if rv >= 1.25 else ("vol_lo" if rv <= 0.8 else "vol_mid"))
        ses = x[NAMES.index("t_session")]
        if not math.isnan(ses):
            regs.append(["asia", "europe", "us", "night"][int(ses)])
        c = _contrib(m, x)
        side = r["dir"]
        for f, v in c.items():
            push = v * side if m.get("type") == "model" else abs(v)
            if push <= 0:
                continue
            for rg in regs + ["all"]:
                key = (r["coin"], rg, f)
                a = agg.setdefault(key, [0, 0.0])
                a[0] += 1
                a[1] += push
    rows = [{"coin": k[0], "regime": k[1], "feature": k[2], "wrong": v[0], "push": round(v[1], 3)} for k, v in agg.items()]
    rows.sort(key=lambda r: (-r["wrong"], -r["push"]))
    prune = {}
    for r in rows:
        if r["regime"] == "all" and r["wrong"] >= 10:
            prune.setdefault(r["coin"], [])
            if len(prune[r["coin"]]) < 3:
                prune[r["coin"]].append(r["feature"])
    return {"wrong_calls": n_wrong, "top": rows[:40], "prune": prune}


def sharp_backtest(sharp_cache, M, coins, horizons=(30,)):
    """the sinyal.py rule on every minute of history (no fitting involved)."""
    from .train import sharp_minute
    out = {}
    for coin in coins:
        if coin not in M:
            continue
        if coin not in sharp_cache:
            sharp_cache[coin] = sharp_minute(M, coin)
        tm, filt, nof, C = sharp_cache[coin]
        res = {}
        for h in horizons:
            y = np.full(len(C), np.nan)
            y[: len(C) - h] = np.sign(C[h:] - C[:-h])
            m = (filt != 0) & ~np.isnan(y)
            rows = np.where(m)[0]
            sel = rows[greedy(tm[rows], h * 60000)]
            ys = y[sel]
            hit = ys == filt[sel]
            tie = ys == 0
            n = int((~tie).sum())
            k = int((hit & ~tie).sum())
            months = {}
            for ti, hh, tt in zip(tm[sel], hit, tie):
                if tt:
                    continue
                mo = np.datetime64(int(ti), "ms").astype("datetime64[M]").astype(str)
                a = months.setdefault(mo, [0, 0])
                a[0] += 1
                a[1] += int(hh)
            lo, hi = wilson(k, n) if n else (None, None)
            res[str(h)] = {"n": n, "k": k, "hit": k / n if n else None, "lo": lo, "hi": hi, "months": months,
                           "from": int(tm[FT.W]) if len(tm) > FT.W else None}
        out[coin] = res
    return out


def early_warning(data, M, cfg, coins, log=print):
    """P(a >=2.5 sigma move starts within the next 15 min). Honest OOS precision."""
    out = {"coins": {}, "note": "Yön tahmini değildir; sadece sert hareket başlama olasılığı."}
    for coin in coins:
        D = data["coins"].get(coin)
        if D is None:
            continue
        C = M[coin]["C"]
        _, _, _, _, best = FT.sharp_all(C)
        sharp = (np.abs(np.nan_to_num(best)) >= FT.K_SIGMA)
        idx = D["idx"]
        fut = np.zeros(len(idx), bool)
        for k in range(1, 16):
            j = np.clip(idx + k, 0, len(C) - 1)
            fut |= sharp[j] & (idx + k < len(C))
        y = (fut & ~sharp[idx]).astype(int)
        valid = idx + 15 < len(C)
        X, t, y = D["X"][valid], D["t"][valid], y[valid]
        if len(t) < 5000 or y.sum() < 50:
            out["coins"][coin] = {"ok": False, "why": "yetersiz olay"}
            continue
        start = t[0] + 30 * DAY
        scores = np.full(len(t), np.nan)
        s = start
        while s < t[-1]:
            e = s + 28 * DAY
            tr = np.where(t + 15 * 60000 <= s - 240 * 60000)[0]
            te = np.where((t >= s) & (t < e))[0]
            if len(tr) > 2000 and len(te) and y[tr].sum() > 20:
                step = max(1, len(tr) // 30000)
                m = MD.fit("logit_l2", X[tr[::step]], y[tr[::step]], NAMES)
                if m is not None:
                    scores[te] = MD.predict(m, X[te], NAMES)
            s = e
        ok = ~np.isnan(scores)
        if ok.sum() < 2000:
            out["coins"][coin] = {"ok": False, "why": "yetersiz test verisi"}
            continue
        sc, yy = scores[ok], y[ok]
        base = float(yy.mean())
        table = []
        for q in (0.99, 0.95, 0.9):
            thr = float(np.quantile(sc, q))
            pick = sc >= thr
            prec = float(yy[pick].mean()) if pick.any() else None
            rec = float(yy[pick].sum() / max(1, yy.sum()))
            table.append({"top": round(1 - q, 2), "thr": thr, "precision": prec, "recall": rec})
        tr = np.where(t + 15 * 60000 <= t[-1])[0]
        step = max(1, len(tr) // 30000)
        final = MD.fit("logit_l2", X[tr[::step]], y[tr[::step]], NAMES)
        out["coins"][coin] = {"ok": True, "base_rate": base, "table": table, "model": final, "n_test": int(ok.sum())}
        log(f"  early warning {coin}: base {base:.3f}, top5% precision {table[1]['precision']}")
    return out


def weeks_until_usable(fstats, cfg, now_ms):
    """rough estimate for features collected from day 1 (no free history)."""
    out = {}
    need_days = cfg["walkforward"]["min_train_days"] + 2 * cfg["walkforward"]["test_days"]
    need_days = need_days / (1 - cfg["promotion"]["holdout_frac"])
    for coin, fs in fstats.items():
        for n, s in fs.items():
            if FT.HIST.get(n):
                continue
            first = s.get("first")
            have = (now_ms - first) / DAY if first else 0
            out.setdefault(n, []).append(have)
    res = {}
    for n, v in out.items():
        have = float(np.median(v)) if v else 0.0
        left = max(0.0, need_days - have)
        res[n] = {"days_collected": round(have, 1), "days_left_min": round(left, 0), "weeks_left": round(left / 7, 1)}
    return {"need_days": round(need_days), "features": res}


def calibration(track):
    out = {}
    for group in ("meta", "models"):
        bins = {}
        for k, st in (track.get(group) or {}).items():
            for b, (n, h) in (st.get("bins") or {}).items():
                a = bins.setdefault(b, [0, 0])
                a[0] += n
                a[1] += h
        out[group] = [{"p": float(b), "n": v[0], "hit": v[1] / v[0] if v[0] else None} for b, v in sorted(bins.items())]
    return out
