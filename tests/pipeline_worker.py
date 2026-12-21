"""Runs INSIDE a temporary copy of the project (see test_pipeline.py).
Fake exchanges serve synthetic data so the whole server flow runs offline:
backfill -> train -> ticks (collect, predict, resolve) -> compaction -> train again."""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import collect, venues  # noqa: E402
from engine.store import Store, read_json  # noqa: E402
from tests import synth  # noqa: E402

DAY = 86400000
MIN = 60000
cfg = json.load(open(os.path.join(ROOT, "config.json")))
COINS = cfg["coins"]
RAW = synth.make_candles(days=int(sys.argv[2]), seed=21, ou_kappa=0.02, gaps=True)
rng = np.random.default_rng(5)


def fake_candles(venue, sym, start, end, step=MIN):
    coin = FAKE_SYM[sym]
    r = RAW[coin]
    sel = r[(r[:, 0] >= start - step + MIN) & (r[:, 0] <= end + step - MIN)]
    if step == MIN:
        return [list(map(float, x)) for x in sel if start <= x[0] <= end]
    out = {}
    for x in sel:
        b = int(x[0] // step * step)
        if b < start or b > end:
            continue
        o = out.get(b)
        out[b] = [b, x[1], x[2], x[3], x[4], x[5], float("nan")] if o is None else [b, o[1], max(o[2], x[2]), min(o[3], x[3]), x[4], o[5] + x[5], float("nan")]
    return [out[k] for k in sorted(out)]


def fake_book(venue, sym):
    mid = 100 * (1 + 0.01 * rng.standard_normal())
    return {"bids": [[mid * (1 - 1e-4 * (k + 1)), float(rng.lognormal(0, 1))] for k in range(60)],
            "asks": [[mid * (1 + 1e-4 * (k + 1)), float(rng.lognormal(0, 1))] for k in range(60)]}


def fake_trades(venue, sym):
    t = NOW["t"]
    return [[t - int(rng.integers(0, 300000)), 100.0, float(rng.lognormal(0, 1)), int(rng.choice([-1, 1]))] for _ in range(200)]


def fake_perp(venue, inst, fam, ccy, ctval, since_ms=None):
    t = NOW["t"]
    b = t // 300000 * 300000
    return {"venue": venue, "errors": {}, "fund_live": float(rng.normal(1e-4, 1e-4)),
            "fund_hist": [[t // 28800000 * 28800000, float(rng.normal(1e-4, 1e-4))]],
            "oi": float(1e6 * (1 + 0.01 * rng.standard_normal())),
            "oi_hist": [[b - k * 300000, float(1e6 * (1 + 0.01 * rng.standard_normal()))] for k in range(6)],
            "ls_acct": [[b, float(np.exp(rng.normal(0.2, 0.2)))]], "ls_top": [[b, float(np.exp(rng.normal(0.1, 0.2)))]],
            "taker": [[b - 300000 * k, float(rng.lognormal(3, 1)), float(rng.lognormal(3, 1))] for k in range(1, 4)],
            "liq": [[t - int(rng.integers(0, 600000)), int(rng.choice([-1, 1])), float(rng.lognormal(9, 1))] for _ in range(3)],
            "mark": 100.0, "index": 100.0}


def fake_perp5(venue, inst, a, b):
    return fake_candles(venue, inst, a, b, 300000)


NOW = {"t": 0}
FAKE_SYM = {}
src = json.load(open(os.path.join(ROOT, "sources.json")))
for c in COINS:
    for v, s in src["coins"][c]["c1"]:
        FAKE_SYM[s] = c
    FAKE_SYM[src["coins"][c]["perp"][1]] = c
    if src["coins"][c].get("spot_okx"):
        FAKE_SYM[src["coins"][c]["spot_okx"]] = c
FAKE_SYM["BTC-USD"] = "BTC"
venues.candles = fake_candles
venues.book = fake_book
venues.trades = fake_trades
venues.perp_bundle = fake_perp
venues.perp_candles5 = fake_perp5
venues.dvol = lambda cur, a, b: [[h, 50.0 + (h // 3600000) % 7] for h in range(a // 3600000 * 3600000, b - 3600000, 3600000)]
venues.news = lambda: ([[NOW["t"] - 600000, "Bitcoin ETF inflows rise", "x", ""], [NOW["t"] - 1200000, "Exchange hacked", "y", ""]], {})
venues.macro_live = lambda: []


def main():
    stage = sys.argv[1]
    data = os.path.join(ROOT, "..", "data")
    st = Store(data)
    t_end = int(min(r[-1, 0] for r in RAW.values()))
    split = t_end - int(sys.argv[3]) * DAY
    if stage == "backfill":
        m = st.meta()
        m["canonical"] = {c: src["coins"][c]["c1"][0] for c in COINS}
        st.save_meta(m)
        for c in COINS:
            r = RAW[c]
            st.write_c1_bulk(c, r[r[:, 0] <= split].tolist())
            m = st.meta()
            m.setdefault("last_c1", {})[c] = int(r[r[:, 0] <= split][-1, 0])
            st.save_meta(m)
        print("backfilled to", time.strftime("%Y-%m-%d %H:%M", time.gmtime(split / 1000)))
    elif stage == "ticks":
        t = split + 2 * MIN
        n = 0
        while t < t_end - 10 * MIN:
            NOW["t"] = t
            collect.tick(data, now_ms=t, log=lambda *a: None)
            n += 1
            t += int(sys.argv[4]) * MIN
        trk = read_json(st.p("live", "track.json"))
        lat = read_json(st.p("live", "latest.json"))
        sm = trk["sharp"]
        print(f"ticks={n} open={trk['open']} models_tracked={len(trk['models'])} meta={len(trk['meta'])} "
              f"sharp_module={sum(v['n'] for v in sm.values())} resolved")
        print("latest coins ok:", sum(1 for v in lat["coins"].values() if v.get("ok")), "calls:",
              {k: v["call"] for k, v in list(lat["calls"].items())[:6]})
        print("deltas left:", len(st.deltas()), "meta last_compact:", st.meta().get("last_compact"))


if __name__ == "__main__":
    main()
