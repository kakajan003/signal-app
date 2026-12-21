"""Test every endpoint from where this runs (GitHub runner = US) and pick the
canonical candle venue per coin: the first one that works live AND has deep
history (or, failing that, the first one that works live)."""
import concurrent.futures as cf
import time

from . import net, venues
from .store import write_json

MIN = 60000
DAY = 86400000


def _t(fn):
    t0 = time.time()
    try:
        r = fn()
        return {"ok": True, "ms": int((time.time() - t0) * 1000), "n": (len(r) if hasattr(r, "__len__") else 1)}
    except Exception as e:
        return {"ok": False, "ms": int((time.time() - t0) * 1000), "error": str(e)[:200]}


def probe(cfg, sources, log=print):
    now = int(time.time() * 1000)
    end = (now // MIN) * MIN - MIN
    out = {"t": now, "where": "github-runner", "coins": {}, "global": {}}
    canonical, perp = {}, {}

    def coin_probe(coin):
        sp = sources["coins"][coin]
        res = {"c1": [], "book": {}, "trades": {}, "perp": {}}
        chosen = None
        fallback = None
        for venue, sym in sp["c1"]:
            live = _t(lambda: venues.candles(venue, sym, end - 30 * MIN, end))
            deep = {"ok": False}
            if live["ok"] and live["n"] > 0:
                deep = _t(lambda: venues.candles(venue, sym, end - 45 * DAY, end - 45 * DAY + 60 * MIN))
                deep["ok"] = deep["ok"] and deep.get("n", 0) > 0
                if fallback is None:
                    fallback = [venue, sym]
                if deep["ok"] and chosen is None:
                    chosen = [venue, sym]
            res["c1"].append({"venue": venue, "sym": sym, "live": live, "history_45d": deep})
        pick = chosen or fallback
        if pick:
            res["book"] = _t(lambda: venues.book(pick[0], pick[1]))
            res["trades"] = _t(lambda: venues.trades(pick[0], pick[1]))
        perp_pick = None
        for pv in [sp["perp"]] + [[v, s, s, coin, 1] for v, s in sp.get("perp_fallback", [])]:
            t0 = time.time()
            try:
                b = venues.perp_bundle(pv[0], pv[1], pv[2], pv[3], pv[4])
                r = {"ok": True, "ms": int((time.time() - t0) * 1000)}
                detail = {k: ("ok" if k in b else "yok") for k in ("fund_live", "fund_hist", "oi", "oi_hist", "ls_acct",
                                                                   "ls_top", "taker", "liq", "mark", "index")}
                detail["errors"] = b.get("errors", {})
                if perp_pick is None and "fund_live" in b:
                    perp_pick = pv
            except Exception as e:
                r = {"ok": False, "ms": int((time.time() - t0) * 1000), "error": str(e)[:200]}
                detail = {}
            res["perp"][pv[0]] = dict(r, parts=detail)
        return coin, res, pick, perp_pick

    with cf.ThreadPoolExecutor(max_workers=5) as ex:
        for coin, res, pick, pp in ex.map(coin_probe, cfg["coins"]):
            out["coins"][coin] = res
            if pick:
                canonical[coin] = pick
            if pp:
                perp[coin] = pp
            log(f"{coin}: candles={pick} perp={pp[0] if pp else None}")
    g = out["global"]
    g["deribit_dvol"] = _t(lambda: venues.dvol("BTC", now - 6 * 3600000, now))
    g["news"] = _t(lambda: venues.news()[0])
    g["calendar"] = _t(lambda: venues.macro_live())
    g["coinbase_btc_5m"] = _t(lambda: venues.candles("coinbase", "BTC-USD", end - 3600000, end, 300000))
    g["binance_data_api"] = _t(lambda: venues.candles("binance", "BTCUSDT", end - 30 * MIN, end))
    g["okx_host"] = venues._okx_host["h"]
    out["endpoints"] = net.health_snapshot()
    return out, canonical, perp


def run(cfg, sources, store, stats_path, log=print):
    out, canonical, perp = probe(cfg, sources, log=log)
    meta = store.meta()
    old = meta.get("canonical", {})
    changed = {c: (old.get(c), v) for c, v in canonical.items() if old.get(c) and old.get(c) != v}
    # never silently switch a coin that already has history: keep old unless it is dead
    for c, v in canonical.items():
        if c in old and old[c] != v:
            ok_old = any(x["venue"] == old[c][0] and x["live"]["ok"] for x in out["coins"][c]["c1"])
            if ok_old:
                canonical[c] = old[c]
    meta["canonical"] = canonical
    meta["perp"] = perp
    meta["probe_t"] = out["t"]
    store.save_meta(meta)
    out["canonical"] = canonical
    out["perp_choice"] = perp
    out["switched"] = changed
    write_json(stats_path, out, indent=1)
    return out
