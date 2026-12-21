"""Offline end-to-end test of the server flow in a temporary copy of the project.
python tests/test_pipeline.py   (takes a few minutes)"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(cwd, *args):
    r = subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip().splitlines()
    print("\n".join(l for l in out if "Warning" not in l and "warnings.warn" not in l)[-2500:])
    if r.returncode:
        raise SystemExit(f"FAILED: {args}")
    return r.stdout


def main():
    d = tempfile.mkdtemp(prefix="kk_")
    proj = os.path.join(d, "repo")
    shutil.copytree(ROOT, proj, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "dist", "node_modules"))
    cfgp = os.path.join(proj, "config.json")
    cfg = json.load(open(cfgp))
    cfg["coins"] = ["BTC", "ETH", "SOL", "XAUT", "XMR"]
    cfg["horizons_min"] = [10, 30, 60]
    cfg["event_horizons_min"] = [10, 30]
    cfg["walkforward"].update(min_train_days=20, test_days=10, max_rows_model=6000)
    cfg["candidates"]["model_families"] = ["logit_l2", "gbm", "nb", "knn"]
    cfg["promotion"]["min_signals"] = 60
    json.dump(cfg, open(cfgp, "w"), indent=1)
    days, tick_days, step = "95", "2", "20"
    run(proj, "tests/pipeline_worker.py", "backfill", days, tick_days)
    run(proj, "-m", "engine.cli", "train", "--data", os.path.join(d, "data"))
    live = json.load(open(os.path.join(proj, "models", "live.json")))
    print("exported models:", len(live["models"]), "statuses:", sorted({m["status"] for m in live["models"]}))
    run(proj, "tests/pipeline_worker.py", "ticks", days, tick_days, step)
    run(proj, "-m", "engine.cli", "train", "--data", os.path.join(d, "data"))
    for f in ("report.json", "rapor.md", "drift.json", "calibration.json", "mistakes.json"):
        assert os.path.exists(os.path.join(proj, "stats", f)), f
    print("OK. temp dir:", d)


if __name__ == "__main__":
    main()
