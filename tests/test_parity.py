"""Parity test: Python training features == JS live features (tol 1e-9).

Run:  python tests/test_parity.py      (exit code 1 on any mismatch)
Needs: numpy, node.
"""
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import features as F  # noqa: E402
from tests import synth  # noqa: E402

TOL = 1e-9


def enc(a):
    return [None if (isinstance(x, float) and math.isnan(x)) else (float(x) if not isinstance(x, (int, np.integer)) else int(x)) for x in a]


def series_to_json(ctx, coin):
    snap = ctx["snap"][coin]
    snaps = []
    for i in range(len(snap["ts"])):
        r = {"ts": int(snap["ts"][i])}
        for k in F.SNAP_KEYS:
            v = float(snap[k][i])
            r[k] = None if math.isnan(v) else v
        snaps.append(r)
    tv = ctx["tv"][coin]
    lq = ctx["liq"][coin]
    return {
        "snaps": snaps,
        "tv": {"ts": [int(x) for x in tv[0]], "buy": enc(tv[1]), "sell": enc(tv[2])},
        "fund": {"ts": [int(x) for x in ctx["fund"][coin][0]], "rate": enc(ctx["fund"][coin][1])},
        "oi": {"ts": [int(x) for x in ctx["oi"][coin][0]], "v": enc(ctx["oi"][coin][1])},
        "ls_acct": {"ts": [int(x) for x in ctx["ls_acct"][coin][0]], "v": enc(ctx["ls_acct"][coin][1])},
        "ls_top": {"ts": [int(x) for x in ctx["ls_top"][coin][0]], "v": enc(ctx["ls_top"][coin][1])},
        "liq": {"ts": [int(x) for x in lq[0]], "side": enc(lq[1]), "usd": enc(lq[2]), "first": int(lq[3])},
        "big": ctx["big_liq_usd"][coin],
    }


def main():
    raws = synth.make_candles(days=6, seed=7, planted_reversal=0.6)
    coins = synth.COINS
    t_start = int(min(r[0, 0] for r in raws.values()))
    t_end = int(max(r[-1, 0] for r in raws.values()))
    M = {c: F.regularize(raws[c], t_start, t_end) for c in coins}
    n = len(M["BTC"]["T"])
    ctx = synth.make_aux(t_start, n)
    T = M["BTC"]["T"]
    grid = np.where(((T + 60000) % 300000 == 0) & (np.arange(n) >= F.W))[0]
    rng = np.random.default_rng(3)
    # sample: random grid points + points right after sharp moves (sm_since small)
    pick = sorted(set(rng.choice(grid, 25, replace=False).tolist()))
    _, _, _, _, best = F.sharp_all(M["BTC"]["C"])
    sharp_idx = [int(i) for i in grid if abs(best[i]) >= 2.0][:8]
    pick = sorted(set(pick + sharp_idx + [int(grid[-1])]))
    samples = []
    py_rows = []
    for c in coins:
        X = F.grid_features(c, M, np.array(pick), ctx, coins)
        for k, idx in enumerate(pick):
            samples.append({"coin": c, "idx": int(idx)})
            py_rows.append(X[k])
    # regularize parity: raw with gaps (XMR has many, ZEC a long one)
    raw = raws["ZEC"][: 5000]
    reg_py = F.regularize(raw, int(raw[0, 0]), int(raw[-1, 0]), 30)
    # snapshot metrics parity
    snaps = []
    srng = np.random.default_rng(11)
    for _ in range(25):
        mid = float(srng.uniform(10, 100000))
        nb = int(srng.integers(1, 80))
        book = {"bids": [[mid * (1 - 0.0002 * (k + 1)), float(srng.lognormal(0, 1))] for k in range(nb)],
                "asks": [[mid * (1 + 0.0002 * (k + 1)), float(srng.lognormal(0, 1))] for k in range(int(srng.integers(1, 80)))]}
        ts = 1780000000000 + int(srng.integers(0, 10 ** 9))
        trades = [[ts - int(srng.integers(0, 420000)), mid * (1 + 1e-4 * float(srng.standard_normal())),
                   float(srng.lognormal(0, 1.5)), int(srng.choice([-1, 1]))] for _ in range(int(srng.integers(0, 300)))]
        snaps.append({"book": book, "trades": trades, "ts": ts, "whale": 1000.0,
                      "fund": float(srng.normal(0, 1e-4)), "mark": mid * 1.0001, "index": mid})
    fx = {
        "coins": coins, "snapMaxAgeMs": ctx["snap_max_age_ms"],
        "M": {c: {"T": [int(x) for x in M[c]["T"]], **{k: enc(M[c][k]) for k in ("O", "H", "L", "C", "V", "TB")}} for c in coins},
        "samples": samples,
        "series": {c: series_to_json(ctx, c) for c in coins},
        "aux5": {k: {"ts": [int(x) for x in v[0]], "c": enc(v[1])} for k, v in ctx["aux5"].items()},
        "dvol": {k: {"ts": [int(x) for x in v[0]], "c": enc(v[1])} for k, v in ctx["dvol"].items()},
        "macro": [int(x) for x in ctx["macro"]],
        "news": {"ts": [int(x) for x in ctx["news"][0]], "titles": ctx["news"][1], "first": int(ctx["news"][2])},
        "regularize": {"raw": [enc(r) for r in raw], "t_start": int(raw[0, 0]), "t_end": int(raw[-1, 0]), "ffill": 30},
        "snapshots": snaps,
    }
    with tempfile.TemporaryDirectory() as d:
        fin, fout = os.path.join(d, "fx.json"), os.path.join(d, "out.json")
        with open(fin, "w") as f:
            json.dump(fx, f)
        subprocess.run(["node", os.path.join(ROOT, "tests", "parity_runner.js"), fin, fout], check=True)
        with open(fout) as f:
            js = json.load(f)
    bad = 0
    worst = 0.0
    nan_seen = np.zeros(len(F.NAMES), int)
    for k, (smp, row) in enumerate(zip(samples, js["rows"])):
        pr = py_rows[k]
        for j, name in enumerate(F.NAMES):
            a = pr[j]
            b = row[j]
            b = float("nan") if b is None else (math.inf if b == "inf" else (-math.inf if b == "-inf" else b))
            if math.isnan(a) and math.isnan(b):
                nan_seen[j] += 1
                continue
            if math.isnan(a) != math.isnan(b):
                bad += 1
                if bad <= 15:
                    print(f"NaN mismatch {smp} {name}: py={a} js={b}")
                continue
            diff = abs(a - b)
            tol = TOL * max(1.0, abs(a))
            worst = max(worst, diff / max(1.0, abs(a)))
            if diff > tol:
                bad += 1
                if bad <= 15:
                    print(f"value mismatch {smp} {name}: py={a!r} js={b!r} diff={diff:.3e}")
    # regularize
    for key in ("O", "H", "L", "C", "V", "TB"):
        a = reg_py[key]
        b = np.array([np.nan if x is None else x for x in js["regularize"][key]])
        same = (np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= TOL * np.maximum(1, np.abs(a)))
        if not same.all():
            bad += 1
            print("regularize mismatch", key, int((~same).sum()))
    # snapshot metrics
    for sn, jr in zip(snaps, js["snapshot"]):
        pr = F.snapshot_metrics(sn["book"], sn["trades"], sn["ts"], sn["whale"], sn["fund"], sn["mark"], sn["index"])
        for k, v in pr.items():
            w = jr[k]
            w = float("nan") if w is None else w
            if (math.isnan(v) and math.isnan(w)):
                continue
            if math.isnan(v) != math.isnan(w) or abs(v - w) > TOL * max(1, abs(v)):
                bad += 1
                print("snapshot mismatch", k, v, w)
    always_nan = [F.NAMES[j] for j in range(len(F.NAMES)) if nan_seen[j] == len(samples)]
    print(f"parity: {len(samples)} rows x {len(F.NAMES)} features, worst rel diff {worst:.2e}, "
          f"mismatches {bad}")
    if always_nan:
        print("note: always NaN in this fixture:", ", ".join(always_nan))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
