"""Turn stored data into model inputs: features X on a 5-minute grid + labels."""
import json
import os

import numpy as np

from . import features as FT
from .store import Store, read_json

ROOT = FT.ROOT
GRID_MS = 300000


def load_json(name):
    with open(os.path.join(ROOT, name), encoding="utf-8") as f:
        return json.load(f)


def macro_times(store=None):
    ev = [e["ms"] for e in load_json("macro_calendar.json")["events"]]
    if store is not None:
        live = read_json(store.p("macro", "live.json"), {"events": []})
        ev += [int(x[0]) for x in live.get("events", [])]
    return np.array(sorted(set(ev)), dtype=np.int64)


def _arr(rows, cols):
    if not rows:
        return tuple(np.array([], dtype=np.int64 if c == 0 else float) for c in range(cols))
    a = np.array(rows, dtype=float)
    out = [a[:, 0].astype(np.int64)]
    for c in range(1, cols):
        out.append(a[:, c])
    return tuple(out)


def load_market(store, coins, since_ms=0, until_ms=None, sources=None, cfg=None):
    """Returns M (regularized 1m arrays on one shared axis) and ctx (series)."""
    sources = sources or load_json("sources.json")
    cfg = cfg or load_json("config.json")
    meta = store.meta()
    raws = {}
    for c in coins:
        rows = store.load_c1(c, since_ms=since_ms)
        if until_ms is not None:
            rows = [r for r in rows if r[0] <= until_ms]
        if len(rows) >= 10:
            raws[c] = np.array(rows, dtype=float)
    if not raws:
        return {}, {}
    t0 = int(min(r[0, 0] for r in raws.values()))
    t1 = int(max(r[-1, 0] for r in raws.values()))
    ff = int(cfg["data"].get("ffill_max_min", 30))
    M = {c: FT.regularize(r, t0, t1, ff) for c, r in raws.items()}
    ctx = {"snap": {}, "tv": {}, "fund": {}, "oi": {}, "ls_acct": {}, "ls_top": {}, "aux5": {}, "liq": {},
           "dvol": {}, "big_liq_usd": {}, "snap_max_age_ms": int(cfg["data"].get("snap_max_age_min", 10)) * 60000}
    cov = meta.get("coverage", {})
    for c in coins:
        sp = sources["coins"].get(c, {})
        ctx["big_liq_usd"][c] = float(sp.get("big_liq_usd", 1e6))
        snaps = store.load_snaps(c)
        if snaps:
            s = {"ts": np.array([int(x["ts"]) for x in snaps], dtype=np.int64)}
            for k in FT.SNAP_KEYS:
                s[k] = np.array([np.nan if x.get(k) is None else float(x[k]) for x in snaps])
            ctx["snap"][c] = s
        tv = store.load_series(c, "taker")
        if tv:
            ctx["tv"][c] = _arr(tv, 3)
        fd = store.load_series(c, "fund")
        if fd:
            ctx["fund"][c] = _arr(fd, 2)
        oi = store.load_series(c, "oi")
        if oi:
            ctx["oi"][c] = _arr(oi, 2)
        for k in ("ls_acct", "ls_top"):
            s = store.load_series(c, k)
            if s:
                ctx[k][c] = _arr(s, 2)
        lq = store.load_series(c, "liq")
        first = cov.get("liq", {}).get(c)
        if first is not None:
            a = _arr(lq, 3)
            ctx["liq"][c] = (a[0], a[1], a[2], int(first))
        okx_sym = sp.get("spot_okx")
        for key in ("okx_spot:" + c, "okx_swap:" + c):
            rows = store.load_c5(key)
            if rows:
                a = _arr(rows, 2)
                ctx["aux5"][key] = (a[0], a[1])
        del okx_sym
    for key in ("cb:BTC-USD", "okx_spot:BTC"):
        rows = store.load_c5(key)
        if rows:
            a = _arr(rows, 2)
            ctx["aux5"][key] = (a[0], a[1])
    for cur in ("BTC", "ETH"):
        rows = store.load_dvol(cur)
        if rows:
            ctx["dvol"][cur] = _arr(rows, 2)
    ctx["macro"] = macro_times(store)
    nw = store.load_news()
    first = cov.get("news")
    if first is not None:
        ctx["news"] = (np.array([int(x[0]) for x in nw], dtype=np.int64), [x[1] for x in nw], int(first))
    return M, ctx


def grid_index(M, since_ms=None, every_ms=GRID_MS):
    """minute indices i whose decision time T[i]+1min is on the 5-minute grid."""
    T = next(iter(M.values()))["T"]
    t = T + 60000
    ok = (t % every_ms == 0) & (np.arange(len(T)) >= FT.W)
    if since_ms is not None:
        ok &= t >= since_ms
    return np.where(ok)[0]


def labels(M, coin, idx, h):
    """sign of close(t+h) - close(t); NaN when unknown. Also log return."""
    C = M[coin]["C"]
    j = idx + h
    y = np.full(len(idx), np.nan)
    r = np.full(len(idx), np.nan)
    ok = j < len(C)
    a = C[idx[ok]]
    b = C[j[ok]]
    with np.errstate(invalid="ignore", divide="ignore"):
        r[ok] = np.log(b / a)
        y[ok] = np.sign(b - a)
    return y, r


def build(store, coins, since_ms=0, sources=None, cfg=None, grid_since=None):
    """features for all coins on the 5-minute grid. Returns dict coin -> data."""
    M, ctx = load_market(store, coins, since_ms=since_ms, sources=sources, cfg=cfg)
    out = {"M": M, "ctx": ctx, "coins": {}}
    if not M:
        return out
    idx = grid_index(M, since_ms=grid_since)
    present = [c for c in coins if c in M]
    for c in present:
        C = M[c]["C"]
        good = idx[~np.isnan(C[idx])]
        if len(good) == 0:
            continue
        X = FT.grid_features(c, M, good, ctx, present)
        T = M[c]["T"]
        out["coins"][c] = {"idx": good, "t": T[good] + 60000, "X": X}
    return out
