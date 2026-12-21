"""Collection tick (every ~5 min on GitHub Actions):
fetch -> write one delta file -> live features -> shadow/live predictions ->
resolve finished predictions (forward track record) -> state for the phone."""
import concurrent.futures as cf
import json
import math
import os
import time

import numpy as np

from . import dataset
from . import features as FT
from . import net, venues
from .learn import infer as IF
from .learn.stats import breakeven, wilson
from .store import Store, read_json, write_json, ymd

MIN = 60000


def _first_ok(fns):
    err = None
    for name, fn in fns:
        try:
            return name, fn()
        except Exception as e:
            err = f"{name}: {e}"
    raise RuntimeError(err or "no source")


def collect(store, cfg, sources, now_ms, log=print):
    meta = store.meta()
    coins = cfg["coins"]
    delta = {"t": now_ms, "c1": {}, "c5": {}, "ser": {}, "snap": {}, "dvol": {}, "news": [], "errors": {}}
    end_open = (now_ms // MIN) * MIN - MIN
    cov = meta.setdefault("coverage", {})
    last_c1 = meta.setdefault("last_c1", {})

    def one(coin):
        sp = sources["coins"][coin]
        venue, sym = meta.get("canonical", {}).get(coin) or sp["c1"][0]
        err = {}
        out = {"coin": coin}
        start = max(int(last_c1.get(coin, 0)) + MIN, end_open - 299 * MIN)
        try:
            rows = venues.candles(venue, sym, start, end_open)
            out["c1"] = rows
        except Exception as e:
            err["c1"] = f"{venue}: {e}"[:200]
        bk = tr = None
        try:
            bk = venues.book(venue, sym)
        except Exception as e:
            err["book"] = f"{venue}: {e}"[:200]
        try:
            tr = venues.trades(venue, sym)
        except Exception as e:
            err["trades"] = f"{venue}: {e}"[:200]
        pv = meta.get("perp", {}).get(coin) or sp["perp"]
        pb = {}
        try:
            pb = venues.perp_bundle(pv[0], pv[1], pv[2], pv[3], pv[4])
            for k, v in pb.get("errors", {}).items():
                err["perp_" + k] = f"{pv[0]}: {v}"
        except Exception as e:
            err["perp"] = f"{pv[0]}: {e}"[:200]
        snap = FT.snapshot_metrics(bk, tr, now_ms, sp.get("whale_min_usd", 10000), fund_live=pb.get("fund_live"),
                                   mark=pb.get("mark"), index=pb.get("index"))
        snap["ts"] = now_ms
        snap["src"] = venue
        out["snap"] = snap if (bk or tr or pb) else None
        ser = {}
        if pb.get("fund_hist"):
            ser["fund"] = pb["fund_hist"]
        oi = list(pb.get("oi_hist") or [])
        if pb.get("oi") is not None and not (isinstance(pb["oi"], float) and math.isnan(pb["oi"])):
            oi.append([now_ms, pb["oi"]])
        if oi:
            ser["oi"] = oi
        for k in ("ls_acct", "ls_top", "taker"):
            if pb.get(k):
                ser[k] = pb[k]
        if "liq" in pb:
            ser["liq"] = pb["liq"]
            out["liq_ok"] = True
        out["ser"] = ser
        c5 = {}
        okx_spot = sp.get("spot_okx")
        try:
            if okx_spot:
                c5["okx_spot:" + coin] = [[r[0], r[4]] for r in venues.candles("okx", okx_spot, end_open - 3600000, end_open, 300000)]
            elif pv[0] == "gate":
                c5["okx_spot:" + coin] = [[r[0], r[4]] for r in venues.candles("gate", pv[1], end_open - 3600000, end_open, 300000)]
            c5["okx_swap:" + coin] = [[r[0], r[4]] for r in venues.perp_candles5(pv[0], pv[1], end_open - 3600000, end_open)]
        except Exception as e:
            err["c5"] = str(e)[:200]
        out["c5"] = c5
        out["err"] = err
        return out

    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(one, coins))
    for r in results:
        c = r["coin"]
        if r.get("c1"):
            delta["c1"][c] = r["c1"]
            last_c1[c] = max(int(last_c1.get(c, 0)), int(r["c1"][-1][0]))
        if r.get("snap"):
            delta["snap"][c] = r["snap"]
        if r.get("ser"):
            delta["ser"][c] = r["ser"]
        if r.get("liq_ok"):
            cov.setdefault("liq", {}).setdefault(c, now_ms)
        delta["c5"].update(r.get("c5") or {})
        if r["err"]:
            delta["errors"][c] = r["err"]
    try:
        delta["c5"]["cb:BTC-USD"] = [[r[0], r[4]] for r in venues.candles("coinbase", "BTC-USD", end_open - 3600000, end_open, 300000)]
    except Exception as e:
        delta["errors"]["cb"] = str(e)[:200]
    for cur in sources.get("dvol", []):
        try:
            delta["dvol"][cur] = venues.dvol(cur, now_ms - 12 * 3600000, now_ms)
        except Exception as e:
            delta["errors"]["dvol_" + cur] = str(e)[:200]
    try:
        items, nerr = venues.news()
        last = int(meta.get("last_news_ts", 0))
        delta["news"] = [it for it in items if it[0] > last - 6 * 3600000]
        if items:
            meta["last_news_ts"] = max(last, max(it[0] for it in items))
            cov.setdefault("news", now_ms)
        if nerr:
            delta["errors"]["news"] = nerr
    except Exception as e:
        delta["errors"]["news"] = str(e)[:200]
    today = ymd(now_ms)
    if meta.get("macro_day") != today:
        try:
            ev = venues.macro_live()
            old = read_json(store.p("macro", "live.json"), {"events": []})["events"]
            allev = {int(x[0]): x for x in old + ev}
            write_json(store.p("macro", "live.json"), {"events": [allev[k] for k in sorted(allev)]})
            meta["macro_day"] = today
        except Exception as e:
            delta["errors"]["macro"] = str(e)[:200]
    store.write_delta(delta, now_ms)
    store.save_meta(meta)
    return delta


# ------------------------------------------------------------------ forward test
def _blank_stats():
    return {"n": 0, "k": 0, "ties": 0, "pnl": 0.0, "last": [], "first": None, "bins": {}}


def _upd(st, hit, tie, p, payout, t, keep=50):
    if st["first"] is None:
        st["first"] = t
    if tie:
        st["ties"] += 1
        return
    st["n"] += 1
    st["k"] += int(hit)
    st["pnl"] += payout if hit else -1.0
    st["last"] = (st["last"] + [int(hit)])[-keep:]
    if p is not None:
        b = f"{min(0.95, math.floor(p * 20) / 20):.2f}"
        bb = st["bins"].setdefault(b, [0, 0])
        bb[0] += 1
        bb[1] += int(hit)


def forward(store, cfg, models_doc, now_ms, log=print, notify=None):
    """predictions from every shadow/live model + meta layer, resolve old ones."""
    coins = cfg["coins"]
    payout = cfg["payout"]
    be = breakeven(payout)
    state = read_json(store.p("live", "track_state.json"), None) or {
        "open": [], "models": {}, "meta": {}, "sharp": {}, "cool": {}, "sharp_last": {}, "status": {}, "recent": []}
    models = (models_doc or {}).get("models", [])
    st_over = {k: ("shadow" if v.get("demoted") else None) for k, v in state["status"].items()}
    st_over = {k: v for k, v in st_over.items() if v}
    # models freshly exported as shadow by the trainer are no longer 'demoted'
    for m in models:
        s = state["status"].get(m["id"])
        if s and s.get("demoted") and m["status"] == "shadow":
            state["status"].pop(m["id"], None)
            st_over.pop(m["id"], None)
    since = now_ms - (FT.W + 400) * MIN
    M, ctx = dataset.load_market(store, coins, since_ms=since, cfg=cfg)
    latest = {"t": now_ms, "coins": {}, "calls": {}, "be": be, "payout": payout}
    if not M:
        write_json(store.p("live", "track_state.json"), state)
        return latest
    present = [c for c in coins if c in M]
    T = next(iter(M.values()))["T"]
    psi = (read_json(os.path.join(dataset.ROOT, "stats", "drift.json"), {}) or {}).get("coins", {})
    new_preds = []
    for coin in present:
        C = M[coin]["C"]
        good = np.where(~np.isnan(C))[0]
        if len(good) == 0 or good[-1] < FT.W:
            latest["coins"][coin] = {"ok": False, "why": "yetersiz mum"}
            continue
        i = int(good[-1])
        t = int(T[i]) + MIN
        age = now_ms - t
        x = FT.grid_features(coin, M, np.array([i]), ctx, present, tref=np.array([now_ms]))[0]
        latest["coins"][coin] = {"ok": age < 15 * MIN, "t": t, "age_min": round(age / MIN, 1), "price": float(C[i]),
                                 "x": {n: (None if math.isnan(v) else float(v)) for n, v in zip(FT.NAMES, x)}}
        if age >= 15 * MIN:
            continue
        for m in models:
            if m["coin"] != coin:
                continue
            d, p = IF.signal(m, x)
            if d == 0:
                continue
            if t < state["cool"].get(m["id"], 0) + m["h"] * MIN:
                continue
            state["cool"][m["id"]] = t
            pid = f"{m['id']}@{t}"
            rec = {"id": pid, "model": m["id"], "status": st_over.get(m["id"], m["status"]), "coin": coin, "h": m["h"],
                   "t": t, "dir": int(d), "p": p, "entry": float(C[i]),
                   "x": [None if math.isnan(v) else round(float(v), 7) for v in x]}
            new_preds.append(rec)
        for h in sorted(set(cfg["event_horizons_min"]) | set(cfg["horizons_min"])):
            group = [m for m in models if m["coin"] == coin and m["h"] == h]
            res = IF.meta(group, x, cfg, psi=(psi.get(coin) or {}).get("psi"), status_override=st_over)
            latest["calls"][f"{coin}-{h}"] = {k: v for k, v in res.items() if k != "models"} | {"models": res.get("models", [])}
            if res["call"] in ("UP", "DOWN"):
                key = f"meta:{coin}-{h}"
                if t >= state["cool"].get(key, 0) + h * MIN:
                    state["cool"][key] = t
                    rec = {"id": f"{key}@{t}", "model": key, "status": "meta", "coin": coin, "h": h, "t": t,
                           "dir": 1 if res["call"] == "UP" else -1, "p": res["p"], "entry": float(C[i]), "ev": res["ev"]}
                    new_preds.append(rec)
                    if notify and h in cfg["event_horizons_min"] and cfg["alerts"]["telegram_event_setups"] \
                            and res["p"] >= cfg["alerts"]["min_probability"]:
                        notify(f"Kakacan Signal: {coin} {h} dk {('YUKARI' if rec['dir'] > 0 else 'ASAGI')} "
                               f"olasilik %{res['p'] * 100:.0f}, EV {res['ev']:+.2f}. Fiyat {C[i]:.4g}. "
                               f"(Actions gecikmesi 5-15 dk olabilir)")
        # faithful sinyal.py module on every minute since the last check
        last = int(state["sharp_last"].get(coin, t - 10 * MIN))
        _, _, _, _, best = FT.sharp_all(C)
        for j in range(max(FT.W, i - 300), i + 1):
            tj = int(T[j]) + MIN
            if tj <= last:
                continue
            b = best[j]
            if math.isnan(b) or abs(b) < FT.K_SIGMA:
                continue
            rsi = float(FT.rsi_steps(C, np.array([j]), 5)[0])
            if math.isnan(rsi):
                continue
            d = 1 if (b < 0 and rsi < FT.RSI_E) else (-1 if (b > 0 and rsi > 100 - FT.RSI_E) else 0)
            key = "sharp_rev:" + coin
            if d == 0 or tj < state["cool"].get(key, 0) + 30 * MIN:
                continue
            state["cool"][key] = tj
            rec = {"id": f"{key}@{tj}", "model": key, "status": "module", "coin": coin, "h": 30, "t": tj, "dir": d,
                   "p": None, "entry": float(C[j]), "sigma": round(float(b), 2), "rsi": round(rsi, 1)}
            new_preds.append(rec)
            if notify and cfg["alerts"]["telegram_sharp_reversal"]:
                notify(f"Sert hareket tersine donus kurali: {coin} 30 dk {'LONG' if d > 0 else 'SHORT'} "
                       f"({b:.1f} sigma, RSI {rsi:.0f}). Gecmis kayit uygulamada.")
        state["sharp_last"][coin] = t
    state["open"] += new_preds
    # ---- resolve finished predictions
    still = []
    for p in state["open"]:
        coin = p["coin"]
        if coin not in M:
            still.append(p)
            continue
        Tm = M[coin]["T"]
        j = (p["t"] + p["h"] * MIN - MIN - int(Tm[0])) // MIN
        if j < len(Tm) and j >= 0 and not math.isnan(M[coin]["C"][j]):
            ex = float(M[coin]["C"][j])
            o = (ex > p["entry"]) - (ex < p["entry"])
            hit = o == p["dir"]
            tie = o == 0
            kind = "meta" if p["model"].startswith("meta:") else ("sharp" if p["model"].startswith("sharp_rev:") else "models")
            bucket = state.setdefault(kind, {}) if kind != "models" else state["models"]
            key = p["model"] if kind != "meta" else p["model"][5:]
            st = bucket.setdefault(key, _blank_stats())
            _upd(st, hit, tie, p.get("p"), payout, p["t"])
            state["recent"] = (state["recent"] + [{"id": p["id"], "model": p["model"], "status": p["status"], "coin": coin,
                                                   "h": p["h"], "t": p["t"], "dir": p["dir"], "p": p.get("p"),
                                                   "entry": p["entry"], "exit": ex, "hit": None if tie else bool(hit)}])[-300:]
        elif now_ms - p["t"] > (p["h"] + 360) * MIN:
            continue   # data gap: drop, never guess
        else:
            still.append(p)
    state["open"] = still
    # ---- retirement: live model whose last 50 forward signals fall below break-even
    win = int(cfg["promotion"]["retire_window"])
    for m in models:
        if st_over.get(m["id"], m["status"]) != "live":
            continue
        st = state["models"].get(m["id"])
        if st and len(st["last"]) >= win and sum(st["last"]) / len(st["last"]) < be:
            state["status"][m["id"]] = {"demoted": True, "t": now_ms,
                                        "why": f"son {win} sinyalde %{100 * sum(st['last']) / len(st['last']):.0f} < eşik"}
    store_preds = [{k: v for k, v in p.items()} for p in new_preds]
    write_json(store.p("live", "track_state.json"), state)
    return latest, store_preds, state, M, ctx


def _track_public(state, be):
    def summ(st):
        n, k = st["n"], st["k"]
        lo, hi = wilson(k, n) if n else (None, None)
        return {"n": n, "k": k, "ties": st["ties"], "hit": (k / n) if n else None, "lo": lo, "hi": hi,
                "pnl": round(st["pnl"], 2), "last50": (sum(st["last"]) / len(st["last"])) if st["last"] else None,
                "bins": st["bins"], "first": st["first"]}
    return {"be": be, "models": {k: summ(v) for k, v in state["models"].items()},
            "meta": {k: summ(v) for k, v in state.get("meta", {}).items()},
            "sharp": {k: summ(v) for k, v in state.get("sharp", {}).items()},
            "recent": state["recent"][-120:], "open": len(state["open"])}


def tail(rows, n):
    return rows[-n:] if rows else []


def browser_state(store, cfg, latest, M, ctx, now_ms):
    """series tails the phone needs to compute the same features live."""
    out = latest
    out["series"] = {}
    for coin in cfg["coins"]:
        s = {}
        sn = ctx.get("snap", {}).get(coin)
        if sn is not None and len(sn["ts"]):
            k0 = max(0, len(sn["ts"]) - 8)
            s["snaps"] = [{"ts": int(sn["ts"][i]), **{k: (None if math.isnan(sn[k][i]) else float(sn[k][i])) for k in FT.SNAP_KEYS}}
                          for i in range(k0, len(sn["ts"]))]
        for key, name, ncol in (("tv", "tv", 3), ("fund", "fund", 2), ("oi", "oi", 2), ("ls_acct", "ls_acct", 2), ("ls_top", "ls_top", 2)):
            a = ctx.get(key, {}).get(coin)
            if a is not None and len(a[0]):
                cut = {"tv": 16, "fund": 4, "oi": 30, "ls_acct": 8, "ls_top": 8}[name]
                s[name] = [a[c][-cut:].tolist() for c in range(ncol)]
        lq = ctx.get("liq", {}).get(coin)
        if lq is not None:
            keep = lq[0] >= now_ms - 3600000
            s["liq"] = {"ts": lq[0][keep].tolist(), "side": lq[1][keep].tolist(), "usd": lq[2][keep].tolist(), "first": lq[3]}
        for key in ("okx_spot:" + coin, "okx_swap:" + coin):
            a = ctx.get("aux5", {}).get(key)
            if a is not None:
                s.setdefault("aux5", {})[key] = [a[0][-4:].tolist(), a[1][-4:].tolist()]
        out["series"][coin] = s
    g = {}
    for key in ("cb:BTC-USD", "okx_spot:BTC"):
        a = ctx.get("aux5", {}).get(key)
        if a is not None:
            g[key] = [a[0][-4:].tolist(), a[1][-4:].tolist()]
    out["aux5"] = g
    out["dvol"] = {cur: [a[0][-10:].tolist(), a[1][-10:].tolist()] for cur, a in ctx.get("dvol", {}).items()}
    nw = ctx.get("news")
    if nw is not None:
        keep = np.where(nw[0] >= now_ms - 3 * 3600000)[0]
        out["news"] = {"ts": nw[0][keep].tolist(), "titles": [nw[1][i] for i in keep], "first": nw[2]}
    mac = ctx.get("macro")
    if mac is not None:
        out["macro"] = [int(x) for x in mac if now_ms - 3 * 86400000 <= x <= now_ms + 14 * 86400000]
    return out


def tick(data_dir, now_ms=None, log=print, notify=None):
    cfg = dataset.load_json("config.json")
    sources = dataset.load_json("sources.json")
    now_ms = now_ms or int(time.time() * 1000)
    store = Store(data_dir)
    t0 = time.time()
    delta = collect(store, cfg, sources, now_ms, log=log)
    models_doc = read_json(os.path.join(dataset.ROOT, "models", "live.json"), {"models": []})
    res = forward(store, cfg, models_doc, now_ms, log=log, notify=notify)
    if isinstance(res, dict):
        latest, preds, state, M, ctx = res, [], read_json(store.p("live", "track_state.json")), {}, {}
    else:
        latest, preds, state, M, ctx = res
    if preds:   # predictions go into a second small delta (same tick)
        store.write_delta({"t": now_ms + 1, "preds": preds}, now_ms + 1000)
    be = breakeven(cfg["payout"])
    if M:
        browser_state(store, cfg, latest, M, ctx, now_ms)
    latest["errors"] = delta.get("errors", {})
    write_json(store.p("live", "latest.json"), latest)
    write_json(store.p("live", "track.json"), _track_public(state, be))
    write_json(store.p("live", "status.json"), {"t": now_ms, "models": state.get("status", {})})
    write_json(store.p("live", "health.json"), {"t": now_ms, "endpoints": net.health_snapshot(),
                                                "errors": delta.get("errors", {}), "sec": round(time.time() - t0, 1)})
    # daily housekeeping
    today = ymd(now_ms)
    meta = store.meta()
    squash = False
    if meta.get("last_compact") != today:
        done = store.compact(today)
        store.prune(int(cfg["data"]["keep_raw_days"]), now_ms)
        meta = store.meta()
        meta["last_compact"] = today
        store.save_meta(meta)
        squash = True
        log(f"compacted {len(done)} day(s)")
    log(f"tick done in {time.time() - t0:.1f}s; errors: {len(delta.get('errors', {}))}; new preds {len(preds)}")
    return {"squash": squash}
