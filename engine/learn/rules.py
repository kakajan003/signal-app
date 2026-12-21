"""Rule candidates: single thresholds, AND pairs/triples, regime-conditioned.
Thresholds are quantiles of the TRAINING window of each fold (never of test data)."""
import hashlib
import json

import numpy as np

from .fast import greedy


def cid(d):
    s = json.dumps(d, sort_keys=True, separators=(",", ":"))
    return d.get("coin", "") + "-" + str(d.get("h", "")) + "-" + hashlib.sha1(s.encode()).hexdigest()[:10]


def regimes(X, names, trend_q):
    """fixed regime masks. trend_q: |ema_gap_1h| threshold from the discovery window."""
    g = lambda n: X[:, names.index(n)]
    rv = g("rv_ratio")
    eg = np.abs(g("ema_gap_1h"))
    ses = g("t_session")
    with np.errstate(invalid="ignore"):
        R = {
            "vol_hi": rv >= 1.25, "vol_lo": rv <= 0.8,
            "trend": eg >= trend_q, "range": eg < trend_q,
            "asia": ses == 0, "europe": ses == 1, "us": ses == 2, "night": ses == 3,
        }
    return R


REGIME_DEF = {
    "vol_hi": ("rv_ratio", ">=", 1.25), "vol_lo": ("rv_ratio", "<=", 0.8),
    "asia": ("t_session", "==", 0), "europe": ("t_session", "==", 1), "us": ("t_session", "==", 2),
    "night": ("t_session", "==", 3),
}


def regime_cond(name, trend_q):
    if name == "trend":
        return ["ema_gap_1h", "abs>=", float(trend_q)]
    if name == "range":
        return ["ema_gap_1h", "abs<", float(trend_q)]
    f, op, v = REGIME_DEF[name]
    return [f, op, v]


def cond_mask(X, names, cond):
    f, op, v = cond
    x = X[:, names.index(f)]
    with np.errstate(invalid="ignore"):
        if op == ">":
            return x > v
        if op == "<":
            return x < v
        if op == ">=":
            return x >= v
        if op == "<=":
            return x <= v
        if op == "==":
            return x == v
        if op == "abs>=":
            return np.abs(x) >= v
        if op == "abs<":
            return np.abs(x) < v
    raise ValueError(op)


class RuleBank:
    """single conditions: (feature, side, q-level). side 'hi' = x > q, 'lo' = x < q."""

    def __init__(self, names, qlo, qhi, skip=()):
        self.names = names
        self.conds = []
        for j, n in enumerate(names):
            if n in skip:
                continue
            for q in qlo:
                self.conds.append((j, "lo", q))
            for q in qhi:
                self.conds.append((j, "hi", q))

    def thresholds(self, Xtr):
        """per condition threshold from training rows (NaN if feature unusable)."""
        levels = sorted({c[2] for c in self.conds})
        cols = sorted({c[0] for c in self.conds})
        Q = {}
        for j in cols:
            x = Xtr[:, j]
            x = x[~np.isnan(x)]
            if len(x) < 200 or np.nanmax(x) == np.nanmin(x):
                for q in levels:
                    Q[(j, q)] = np.nan
                continue
            vals = np.quantile(x, levels)
            for q, v in zip(levels, vals):
                Q[(j, q)] = v
        return np.array([Q[(j, q)] for (j, s, q) in self.conds])

    def masks(self, X, thr):
        """bool matrix (rows, conds). Degenerate thresholds (equal to min/max) never fire."""
        out = np.zeros((len(X), len(self.conds)), dtype=bool)
        with np.errstate(invalid="ignore"):
            for k, (j, s, q) in enumerate(self.conds):
                v = thr[k]
                if np.isnan(v):
                    continue
                x = X[:, j]
                out[:, k] = (x > v) if s == "hi" else (x < v)
        return out

    def describe(self, k, thr=None):
        j, s, q = self.conds[k]
        d = {"f": self.names[j], "side": s, "q": q}
        if thr is not None:
            d["v"] = float(thr)
        return d


def eval_signals(mask, t, y, gap_ms, blocks=None, want_detail=False, dirs=(1, -1), dir_row=None):
    """non-overlapping signals from a bool mask. Returns per-direction stats.
    dir_row: per-row direction (for model candidates); then dirs ignored."""
    rows = np.where(mask)[0]
    if len(rows) == 0:
        return None
    sel = rows[greedy(t[rows], gap_ms)]
    ys = y[sel]
    res = {}
    if dir_row is not None:
        d = dir_row[sel]
        tie = ys == 0
        hit = (ys == d) & ~tie
        res["m"] = _detail(sel, t, hit, tie, blocks, want_detail)
        return res
    tie = ys == 0
    for dd in dirs:
        hit = (ys == dd) & ~tie
        res[dd] = _detail(sel, t, hit, tie, blocks, want_detail)
    return res


def _detail(sel, t, hit, tie, blocks, want):
    n = int((~tie).sum())
    k = int(hit.sum())
    out = {"n": n, "k": k}
    if want and n > 0:
        ts = t[sel][~tie]
        hv = hit[~tie]
        days = ts // 86400000
        ud, inv = np.unique(days, return_inverse=True)
        per_n = np.bincount(inv)
        per_k = np.bincount(inv, weights=hv.astype(float))
        out["max_day_share"] = float(per_n.max() / n)
        b = int(np.argmax(per_k))
        out["k_wo_best_day"] = int(k - per_k[b])
        out["n_wo_best_day"] = int(n - per_n[b])
        if blocks is not None:
            bi = np.clip(np.searchsorted(blocks, ts, side="right") - 1, 0, len(blocks) - 2)
            out["blocks"] = [[int((bi == q).sum()), int(hv[bi == q].sum())] for q in range(len(blocks) - 1)]
        out["hits"] = hv.astype(np.int8)       # time-ordered 0/1 (for Reality Check)
    return out
