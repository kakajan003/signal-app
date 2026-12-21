"""Learning engine on synthetic data (no network).
  noise   : pure random walk -> nothing should survive walk-forward + FDR + hold-out
  planted : real reversal after sharp moves -> the engine should find it
Run: python tests/test_learning.py [noise|planted|both]"""
import copy
import json
import os
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine.store import Store  # noqa: E402
from engine.learn import train as TR  # noqa: E402
from tests import synth  # noqa: E402

COINS = ["BTC", "ETH", "SOL"]


def small_cfg():
    cfg = json.load(open(os.path.join(ROOT, "config.json")))
    cfg = copy.deepcopy(cfg)
    cfg["coins"] = COINS
    cfg["horizons_min"] = [10, 30]
    cfg["event_horizons_min"] = [10, 30]
    cfg["walkforward"].update(min_train_days=20, test_days=10, model_refit_days=30, max_rows_model=8000)
    cfg["candidates"]["model_families"] = ["logit_l2", "gbm"]
    cfg["promotion"]["min_signals"] = 60
    return cfg


def run(kind, days=110):
    kappa = 0.0 if kind == "noise" else 0.02
    raws = synth.make_candles(days=days, seed=11 if kind == "noise" else 12, ou_kappa=kappa, gaps=False)
    with tempfile.TemporaryDirectory() as d:
        st = Store(os.path.join(d, "data"))
        for c in COINS:
            st.write_c1_bulk(c, raws[c].tolist())
        cfg = small_cfg()
        t0 = time.time()
        now = int(raws["BTC"][-1, 0]) + 120000
        out = TR.run(st, cfg, json.load(open(os.path.join(ROOT, "sources.json"))),
                     os.path.join(d, "registry.json"), now_ms=now, coins=COINS, log=lambda *a: None)
        rep = out["report"]
        sh = [m for m in out["exported"] if m["status"] == "shadow"]
        print(f"[{kind}] tested={rep['tested']} cheap={rep['cheap_filter']} wf+fdr={rep['wf_fdr_pass']} "
              f"holdout_tested={rep['today']['holdout_tested']} -> shadow={len(sh)}  placebo={rep['placebo']['placebo_pass']}/real={rep['placebo']['real_pass']}  "
              f"({time.time() - t0:.0f}s)")
        for m in sh[:8]:
            print("   ", m["id"], m["type"], m.get("conds") or m.get("family") or m.get("rsi_filter"),
                  "dir", m.get("dir"), "p=%.3f n=%d" % (m["p"], m["n"]))
        return rep, sh


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    bad = 0
    if which in ("noise", "both"):
        rep, sh = run("noise")
        if len(sh) > 0:
            print("FAIL: something survived on pure noise")
            bad = 1
    if which in ("planted", "both"):
        rep, sh = run("planted")
        if len(sh) == 0:
            print("FAIL: planted reversal not found")
            bad = 1
    sys.exit(bad)
