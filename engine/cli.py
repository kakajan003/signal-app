"""Entry point for the GitHub workflow.
  python -m engine.cli probe     --data DATA
  python -m engine.cli backfill  --data DATA
  python -m engine.cli tick      --data DATA
  python -m engine.cli train     --data DATA
  python -m engine.cli test
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

from . import dataset
from .store import Store, read_json, write_json

ROOT = dataset.ROOT


def telegram(text):
    tok, chat = os.environ.get("BOT_TOKEN"), os.environ.get("CHAT_ID")
    if not tok or not chat:
        return
    try:
        data = json.dumps({"chat_id": chat, "text": text}).encode()
        req = urllib.request.Request(f"https://api.telegram.org/bot{tok}/sendMessage", data=data,
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=20).read()
    except Exception as e:
        print("telegram failed:", e)


def cmd_probe(a):
    from . import probe
    cfg, src = dataset.load_json("config.json"), dataset.load_json("sources.json")
    out = probe.run(cfg, src, Store(a.data), os.path.join(ROOT, "stats", "source_health.json"))
    print(json.dumps({"canonical": out["canonical"], "perp": out["perp_choice"]}, indent=1))


def cmd_backfill(a):
    from . import backfill
    cfg, src = dataset.load_json("config.json"), dataset.load_json("sources.json")
    rep = backfill.run(cfg, src, a.data)
    write_json(os.path.join(ROOT, "stats", "backfill.json"), rep, indent=1)
    print(json.dumps(rep, indent=1)[:3000])


def cmd_tick(a):
    from . import collect
    out = collect.tick(a.data, notify=telegram)
    if out.get("squash"):
        print("SQUASH=1")
        with open(os.environ.get("GITHUB_OUTPUT", os.devnull), "a") as f:
            f.write("squash=1\n")


def cmd_train(a):
    import numpy as np
    from .learn import extras as EX
    from .learn import train as TR
    from . import report as RP
    cfg, src = dataset.load_json("config.json"), dataset.load_json("sources.json")
    store = Store(a.data)
    now = int(time.time() * 1000)
    live = {"track": read_json(store.p("live", "track.json"), {}), "status": read_json(store.p("live", "status.json"), {})}
    mk_old = read_json(os.path.join(ROOT, "stats", "mistakes.json"), {})
    out = TR.run(store, cfg, src, os.path.join(ROOT, "models", "registry.json"), now_ms=now, live=live,
                 prune=mk_old.get("prune", {}))
    data, M = out["data"], out["data"]["M"]
    ex = {}
    fs = EX.feature_stats(data)
    ref = read_json(os.path.join(ROOT, "models", "feature_stats.json"), {}).get("coins", {})
    ex["drift"] = EX.drift(data, ref or fs)
    ex["sharp_backtest"] = EX.sharp_backtest(out["sharp"], M, list(data["coins"]))
    try:
        ex["early_warning"] = EX.early_warning(data, M, cfg, list(data["coins"]))
    except Exception as e:
        ex["early_warning"] = {"coins": {}, "error": str(e)[:200]}
    ex["weeks"] = EX.weeks_until_usable(fs, cfg, now)
    track = read_json(store.p("live", "track.json"), {})
    recent = (read_json(store.p("live", "track_state.json"), {}) or {}).get("recent", [])
    preds = {p["id"]: p for p in store.load_preds()[-20000:]}
    for r in recent:
        if r["id"] in preds:
            r["x"] = preds[r["id"]].get("x")
    old_models = {m["id"]: m for m in read_json(os.path.join(ROOT, "models", "live.json"), {"models": []})["models"]}
    ex["mistakes"] = EX.mistakes(recent, old_models, now_ms=now)
    ex["calibration"] = EX.calibration(track)
    from .learn.stats import breakeven
    doc = {"updated": now, "be": breakeven(cfg["payout"]), "payout": cfg["payout"], "names": __import__("engine.features", fromlist=["NAMES"]).NAMES,
           "models": out["exported"]}
    write_json(os.path.join(ROOT, "models", "live.json"), doc)
    write_json(os.path.join(ROOT, "models", "feature_stats.json"), {"updated": now, "coins": fs})
    ew = {c: {k: v for k, v in r.items()} for c, r in ex["early_warning"].get("coins", {}).items()}
    write_json(os.path.join(ROOT, "models", "early_warning.json"), {"updated": now, "coins": ew})
    rep = out["report"]
    write_json(os.path.join(ROOT, "stats", "report.json"), dict(rep, extras={k: v for k, v in ex.items() if k != "early_warning"},
                                                               early_warning={c: {k: v for k, v in r.items() if k != "model"} for c, r in ew.items()}))
    write_json(os.path.join(ROOT, "stats", "drift.json"), ex["drift"])
    write_json(os.path.join(ROOT, "stats", "mistakes.json"), ex["mistakes"])
    write_json(os.path.join(ROOT, "stats", "calibration.json"), ex["calibration"])
    md = RP.build(rep, ex, cfg, now)
    with open(os.path.join(ROOT, "stats", "rapor.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md[:4000])
    if time.gmtime(now / 1000).tm_wday == 0 and cfg["alerts"].get("telegram_weekly_report"):
        telegram(md[:3500])


def cmd_test(a):
    bad = 0
    for t in ("tests/test_parity.py", "tests/test_sinyal.py", "tests/test_infer_parity.py"):
        r = subprocess.run([sys.executable, os.path.join(ROOT, t)], cwd=ROOT)
        bad |= r.returncode
    sys.exit(bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--data", default=os.path.join(ROOT, "..", "data"))
    a = ap.parse_args()
    {"probe": cmd_probe, "backfill": cmd_backfill, "tick": cmd_tick, "train": cmd_train, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    main()
