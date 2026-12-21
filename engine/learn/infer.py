"""Live inference of exported models + the meta layer (server copy).
js/infer.js is the browser copy; tests/test_infer_parity.py keeps them equal."""
import math

import numpy as np

from .. import features as FT
from . import models as MD
from .rules import cond_mask

NAMES = FT.NAMES


def active_regimes(x, trend_q):
    g = lambda n: x[NAMES.index(n)]
    out = []
    rv, eg, ses = g("rv_ratio"), g("ema_gap_1h"), g("t_session")
    if not math.isnan(rv):
        if rv >= 1.25:
            out.append("vol_hi")
        if rv <= 0.8:
            out.append("vol_lo")
    if not math.isnan(eg) and trend_q is not None:
        out.append("trend" if abs(eg) >= trend_q else "range")
    if not math.isnan(ses):
        out.append(["asia", "europe", "us", "night"][int(ses)])
    return out


def signal(m, x):
    """x: feature row (NAMES order). Returns (dir, p_call). dir 0 = no signal."""
    t = m["type"]
    X = np.asarray(x, dtype=float).reshape(1, -1)
    if t == "sharp":
        best = x[NAMES.index("sm_best")]
        rsi = x[NAMES.index("rsi_5m")]
        if math.isnan(best) or abs(best) < FT.K_SIGMA:
            return 0, None
        if m.get("rsi_filter"):
            if math.isnan(rsi):
                return 0, None
            if best < 0 and rsi < FT.RSI_E:
                return 1, m["p"]
            if best > 0 and rsi > 100 - FT.RSI_E:
                return -1, m["p"]
            return 0, None
        return (1 if best < 0 else -1), m["p"]
    if t == "model":
        p = float(MD.predict(m["model"], X, NAMES)[0])
        if p >= m["thr"]:
            return 1, m["p"]
        if p <= 1 - m["thr"]:
            return -1, m["p"]
        return 0, None
    ok = True
    for c in m["conds"]:
        ok &= bool(cond_mask(X, NAMES, [c["f"], c["op"], c["v"]])[0])
    if m.get("regime_cond"):
        ok &= bool(cond_mask(X, NAMES, m["regime_cond"])[0])
    return (m["dir"], m["p"]) if ok else (0, None)


def p_in_regime(m, regs):
    """most conservative regime-specific rate (n>=30), else the overall rate."""
    p = m["p"]
    for r in regs:
        s = (m.get("p_reg") or {}).get(r)
        if s and s["n"] >= 30:
            p = min(p, (s["k"] + 10) / (s["n"] + 20))
    return p


def meta(models, x, cfg, psi=None, status_override=None):
    """combine LIVE models of one coin x horizon. Skipping is the default."""
    from .stats import breakeven
    be = breakeven(cfg["payout"])
    live = [m for m in models if (status_override or {}).get(m["id"], m["status"]) == "live"]
    shadow = [m for m in models if (status_override or {}).get(m["id"], m["status"]) == "shadow"]
    if not live:
        return {"call": "PAS", "why": "promosyonu geçmiş model yok", "p": None, "agree": 0, "disagree": 0,
                "shadow_fired": sum(1 for m in shadow if signal(m, x)[0] != 0)}
    fired = []
    for m in live:
        d, p = signal(m, x)
        if d != 0:
            fired.append((m, d, p_in_regime(m, active_regimes(x, m.get("trend_q")))))
    if not fired:
        return {"call": "PAS", "why": "canlı modeller şu an sinyal vermiyor", "p": None, "agree": 0, "disagree": 0}
    up = [f for f in fired if f[1] > 0]
    dn = [f for f in fired if f[1] < 0]
    if up and dn:
        return {"call": "PAS", "why": "modeller çelişiyor", "p": None, "agree": max(len(up), len(dn)),
                "disagree": min(len(up), len(dn))}
    grp = up or dn
    w = np.array([max(1, f[0].get("n", 1)) ** 0.5 for f in grp])
    p = float(np.sum(w * np.array([f[2] for f in grp])) / np.sum(w))
    drift = False
    if psi is not None and psi > cfg["meta"]["drift_psi_high"]:
        p = 0.5 + (p - 0.5) * cfg["meta"]["drift_shrink"]
        drift = True
    ev = p * cfg["payout"] - (1 - p)
    d = grp[0][1]
    base = {"p": p, "ev": ev, "agree": len(grp), "disagree": 0, "drift": drift, "models": [f[0]["id"] for f in grp],
            "dir": d}
    if p < be or ev <= cfg["meta"]["min_ev"]:
        return dict(base, call="PAS", why="beklenen değer eşik altında")
    return dict(base, call="UP" if d > 0 else "DOWN", why="")
