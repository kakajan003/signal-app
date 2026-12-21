"""Exported-model inference: Python (tick job) == JS (phone)."""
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
from engine.learn import infer as IF  # noqa: E402
from engine.learn import models as MD  # noqa: E402

JS = r"""
const KI = require(process.argv[2] + '/js/infer.js');
const fx = JSON.parse(require('fs').readFileSync(process.argv[3], 'utf8'));
const num = r => r.map(v => v === null ? NaN : v);
const out = { sig: [], meta: [] };
for (const x0 of fx.X) {
  const x = num(x0);
  out.sig.push(fx.models.map(m => { const s = KI.signal(m, x, fx.names); return [s[0], s[1] === undefined ? null : s[1]]; }));
  out.meta.push(KI.meta(fx.models, x, fx.names, fx.cfg, 0.1, {}));
}
console.log(JSON.stringify(out));
"""


def main():
    try:
        import sklearn  # noqa: F401
    except ImportError:
        print("scikit-learn missing: skipped")
        return 0
    rng = np.random.default_rng(4)
    names = F.NAMES
    n = 3000
    X = rng.standard_normal((n, len(names)))
    X[rng.random((n, len(names))) < 0.05] = np.nan
    y = ((X[:, 2] + 0.5 * rng.standard_normal(n)) > 0).astype(int)
    models = []
    for fam in MD.FAMILIES:
        m = MD.fit(fam, X, y, names, seed=1)
        models.append({"id": "m-" + fam, "type": "model", "model": m, "thr": 0.55, "p": 0.6, "n": 300,
                       "status": "live", "coin": "BTC", "h": 30, "p_reg": {}, "trend_q": 0.5})
    models.append({"id": "r1", "type": "pair", "conds": [{"f": "ret_15m", "op": ">", "v": 0.3}, {"f": "rsi_5m", "op": "<", "v": 0.2}],
                   "dir": -1, "p": 0.61, "n": 200, "status": "live", "regime_cond": ["rv_ratio", ">=", -0.5],
                   "p_reg": {"vol_hi": {"n": 40, "k": 25}}, "trend_q": 0.3, "coin": "BTC", "h": 30})
    models.append({"id": "s1", "type": "sharp", "rsi_filter": False, "p": 0.6, "n": 150, "status": "live", "coin": "BTC", "h": 30})
    Xt = rng.standard_normal((300, len(names))) * 2
    Xt[rng.random(Xt.shape) < 0.05] = np.nan
    Xt[:, names.index("sm_best")] *= 2
    Xt[:, names.index("t_session")] = rng.integers(0, 4, len(Xt))
    cfg = json.load(open(os.path.join(ROOT, "config.json")))
    enc = lambda a: [None if (isinstance(v, float) and math.isnan(v)) else float(v) for v in a]
    with tempfile.TemporaryDirectory() as d:
        fp = os.path.join(d, "fx.json")
        json.dump({"names": names, "models": models, "X": [enc(r) for r in Xt], "cfg": cfg}, open(fp, "w"))
        jp = os.path.join(d, "r.js")
        open(jp, "w").write(JS)
        js = json.loads(subprocess.run(["node", jp, ROOT, fp], capture_output=True, text=True, check=True).stdout)
    bad = 0
    for r, x in enumerate(Xt):
        for j, m in enumerate(models):
            dp, pp = IF.signal(m, x)
            dj, pj = js["sig"][r][j]
            if dp != dj or (pp is None) != (pj is None) or (pp is not None and abs(pp - pj) > 1e-12):
                bad += 1
                if bad < 10:
                    print("signal mismatch", m["id"], r, dp, dj, pp, pj)
        mp = IF.meta(models, x, cfg, psi=0.1)
        mj = js["meta"][r]
        if mp["call"] != mj["call"] or (mp.get("p") is not None and abs(mp["p"] - mj["p"]) > 1e-9):
            bad += 1
            if bad < 10:
                print("meta mismatch", r, mp, mj)
    # raw probabilities
    for m in models[:6]:
        pyp = MD.predict(m["model"], Xt, names)
        del pyp
    print(f"inference parity: {len(Xt)} rows x {len(models)} models, mismatches {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
