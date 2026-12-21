"""Synthetic market data for tests (no network). Not used in production."""
import math

import numpy as np

COINS = ["BTC", "ETH", "SOL", "HYPE", "XAUT", "BNB", "LTC", "XMR", "ZEC"]
BASE = {"BTC": 90000, "ETH": 3000, "SOL": 150, "HYPE": 30, "XAUT": 4100, "BNB": 800,
        "LTC": 90, "XMR": 380, "ZEC": 450}
VOL = {"BTC": 0.0007, "ETH": 0.0009, "SOL": 0.0012, "HYPE": 0.0016, "XAUT": 0.0002,
       "BNB": 0.0008, "LTC": 0.0011, "XMR": 0.0012, "ZEC": 0.0018}
T0 = 1780000020000 - (1780000020000 % 86400000)   # a UTC midnight in 2026


def make_candles(days=12, seed=1, planted_reversal=0.0, gaps=True, with_tb=("BTC", "ETH"), ou_kappa=0.0):
    """Returns dict coin -> raw candle array (n,7).
    planted_reversal: price partly reverses after jumps (0 = none).
    ou_kappa: per-minute pull of log price back to a slow mean (a real,
    learnable short-horizon mean reversion; 0 = pure random walk)."""
    rng = np.random.default_rng(seed)
    n = days * 1440
    market = rng.standard_normal(n)
    out = {}
    for ci, coin in enumerate(COINS):
        sig = VOL[coin]
        vol_reg = np.exp(0.5 * np.sin(np.arange(n) / 1440 * 2 * math.pi / 3 + ci))
        eps = 0.6 * market + 0.8 * rng.standard_normal(n)
        jumps = (rng.random(n) < 0.0008) * rng.choice([-1, 1], n) * rng.uniform(6, 14, n)
        r = sig * vol_reg * (eps + jumps)
        if planted_reversal > 0:
            # after a jump, push price back over the next 30 minutes
            jidx = np.where(jumps != 0)[0]
            for j in jidx:
                seg = slice(j + 3, min(n, j + 33))
                r[seg] -= planted_reversal * sig * vol_reg[j] * jumps[j] / 30.0
        if ou_kappa > 0:
            lp = np.empty(n)
            x = np.log(BASE[coin])
            mean = x
            a = 1.0 / 1440
            for i in range(n):
                x = x + r[i] - ou_kappa * (x - mean)
                mean = mean + a * (x - mean)
                lp[i] = x
        else:
            lp = np.log(BASE[coin]) + np.cumsum(r)
        c = np.exp(lp)
        o = np.r_[c[0], c[:-1]]
        wig = np.abs(rng.standard_normal(n)) * sig * c * 0.5
        h = np.maximum(o, c) + wig
        lo = np.minimum(o, c) - np.abs(rng.standard_normal(n)) * sig * c * 0.5
        v = np.abs(rng.lognormal(0, 0.6, n)) * (1 + 30 * np.abs(r) / sig * 0.05)
        tb = v * np.clip(0.5 + 40 * r / max(sig, 1e-9) * 0.01, 0.05, 0.95) if coin in with_tb else np.full(n, np.nan)
        T = T0 + 60000 * np.arange(n)
        raw = np.column_stack([T, o, h, lo, c, v, tb])
        if gaps:
            keep = np.ones(n, bool)
            p_miss = 0.15 if coin in ("XMR", "XAUT") else 0.01
            keep &= rng.random(n) > p_miss
            if coin == "ZEC":   # one long outage
                keep[n // 2: n // 2 + 45] = False
            keep[0] = True
            raw = raw[keep]
        out[coin] = raw
    return out


def make_aux(Tstart, n_minutes, seed=2):
    """auxiliary series: snapshots, taker buckets, funding, oi, ls, aux5, liq, dvol, macro, news"""
    rng = np.random.default_rng(seed)
    tend = Tstart + n_minutes * 60000
    ctx = {"snap": {}, "tv": {}, "fund": {}, "oi": {}, "ls_acct": {}, "ls_top": {}, "aux5": {},
           "liq": {}, "dvol": {}, "big_liq_usd": {}}
    from engine.features import snapshot_metrics, SNAP_KEYS
    for coin in COINS:
        # snapshots every 5-12 minutes in the second half
        ts = []
        t = Tstart + n_minutes * 60000 // 2
        while t < tend:
            ts.append(t)
            t += int(rng.integers(5, 13)) * 60000 + int(rng.integers(0, 59000))
        rows = []
        for t in ts:
            mid = 100.0 * (1 + 0.01 * rng.standard_normal())
            bids = [[mid * (1 - 0.0001 * (k + 1)), float(rng.lognormal(0, 1))] for k in range(60)]
            asks = [[mid * (1 + 0.0001 * (k + 1)), float(rng.lognormal(0, 1))] for k in range(60)]
            trades = [[t - int(rng.integers(0, 400000)), mid, float(rng.lognormal(0, 1.2)),
                       int(rng.choice([-1, 1]))] for _ in range(int(rng.integers(5, 120)))]
            rows.append(snapshot_metrics({"bids": bids, "asks": asks}, trades, t, 500.0,
                                         fund_live=float(rng.normal(0.0001, 0.0001)),
                                         mark=mid * (1 + 1e-4 * rng.standard_normal()), index=mid))
        ctx["snap"][coin] = {"ts": np.array(ts, dtype=np.int64)}
        for k in SNAP_KEYS:
            ctx["snap"][coin][k] = np.array([r[k] for r in rows], dtype=float)
        # taker buckets (5m), with a few holes
        bts = np.arange((Tstart // 300000 + 1) * 300000, tend, 300000, dtype=np.int64)
        keep = rng.random(len(bts)) > 0.05
        bts = bts[keep]
        ctx["tv"][coin] = (bts, rng.lognormal(3, 1, len(bts)), rng.lognormal(3, 1, len(bts)))
        fts = np.arange((Tstart // 28800000 + 1) * 28800000, tend, 28800000, dtype=np.int64)
        ctx["fund"][coin] = (fts, rng.normal(0.0001, 0.0002, len(fts)))
        ots = np.array(sorted(set(int(x) for x in ts) | set(int(x) for x in bts[::2] + 300000)), dtype=np.int64)
        ctx["oi"][coin] = (ots, 1e6 * np.exp(np.cumsum(rng.normal(0, 0.002, len(ots)))))
        ctx["ls_acct"][coin] = (bts + 300000, np.exp(rng.normal(0.2, 0.3, len(bts))))
        ctx["ls_top"][coin] = (bts + 300000, np.exp(rng.normal(0.1, 0.3, len(bts))))
        a5 = np.arange((Tstart // 300000) * 300000, tend, 300000, dtype=np.int64)
        px = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, len(a5))))
        ctx["aux5"]["okx_spot:" + coin] = (a5, px)
        ctx["aux5"]["okx_swap:" + coin] = (a5[1:], px[1:] * (1 + rng.normal(0.0002, 0.0002, len(a5) - 1)))
        nl = int(n_minutes / 20)
        lts = np.sort(rng.integers(Tstart + n_minutes * 60000 // 3, tend, nl)).astype(np.int64)
        ctx["liq"][coin] = (lts, rng.choice([-1, 1], nl).astype(float), rng.lognormal(9, 1.5, nl),
                            Tstart + n_minutes * 60000 // 3)
        ctx["big_liq_usd"][coin] = 50000.0
    a5 = np.arange((Tstart // 300000) * 300000, tend, 300000, dtype=np.int64)
    ctx["aux5"]["cb:BTC-USD"] = (a5, ctx["aux5"]["okx_spot:BTC"][1] * (1 + rng.normal(0.0003, 0.0002, len(a5))))
    hts = np.arange((Tstart // 3600000) * 3600000, tend, 3600000, dtype=np.int64)
    ctx["dvol"]["BTC"] = (hts, 50 + np.cumsum(rng.normal(0, 0.5, len(hts))))
    ctx["dvol"]["ETH"] = (hts, 65 + np.cumsum(rng.normal(0, 0.6, len(hts))))
    ctx["macro"] = np.sort(rng.integers(Tstart, tend, 12)).astype(np.int64)
    words = ["Bitcoin ETF inflows rise", "Fed signals rate cut", "Exchange hacked, funds drained",
             "Solana network outage", "Monero delisted from exchange", "ETH upgrade ships",
             "Gold hits record", "Zcash rallies", "Hyperliquid volume record", "CPI cooler than expected",
             "LTC whales accumulate", "BNB chain update", "markets calm", "SEC sues token issuer"]
    nn = int(n_minutes / 15)
    nts = np.sort(rng.integers(Tstart + n_minutes * 60000 // 4, tend, nn)).astype(np.int64)
    ctx["news"] = (nts, [words[int(k)] for k in rng.integers(0, len(words), nn)],
                   Tstart + n_minutes * 60000 // 4)
    ctx["snap_max_age_ms"] = 600000
    return ctx
