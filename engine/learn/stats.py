"""Honest statistics: Wilson bounds, one-sided binomial p-values, BH-FDR,
White's Reality Check (stationary bootstrap)."""
import math

import numpy as np

try:
    from scipy.stats import binom as _binom
except Exception:   # scipy comes with scikit-learn on the runner; fallback is exact sum
    _binom = None


def breakeven(payout):
    return 1.0 / (1.0 + payout)


def wilson(k, n, z=1.96):
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def p_greater(k, n, p0):
    """P(X >= k) for X ~ Bin(n, p0): small = evidence of hit rate above p0."""
    k = np.asarray(k)
    n = np.asarray(n)
    if _binom is not None:
        return _binom.sf(k - 1, n, p0)
    out = np.ones(np.shape(k))
    for i, (kk, nn) in enumerate(zip(np.ravel(k), np.ravel(n))):
        kk, nn = int(kk), int(nn)
        if nn == 0:
            continue
        s = 0.0
        for j in range(kk, nn + 1):
            s += math.exp(math.lgamma(nn + 1) - math.lgamma(j + 1) - math.lgamma(nn - j + 1)
                          + j * math.log(p0) + (nn - j) * math.log(1 - p0))
        out.flat[i] = min(1.0, s)
    return out


def bh(pvals, q):
    """Benjamini-Hochberg: boolean mask of discoveries at FDR q."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return np.zeros(0, bool)
    order = np.argsort(p)
    thr = q * (np.arange(1, m + 1) / m)
    passed = p[order] <= thr
    keep = np.zeros(m, bool)
    if passed.any():
        kmax = np.max(np.where(passed)[0])
        keep[order[: kmax + 1]] = True
    return keep


def reality_check(series_list, p0, B=500, mean_block=10, seed=0):
    """White's Reality Check for 'best of K candidates beats p0'.
    series_list: list of 0/1 hit arrays (one per candidate, in time order).
    Returns bootstrap p-value of the max standardized excess (stationary bootstrap)."""
    rng = np.random.default_rng(seed)
    if not series_list:
        return 1.0
    stats = []
    for s in series_list:
        s = np.asarray(s, dtype=float)
        stats.append(math.sqrt(len(s)) * (s.mean() - p0) if len(s) else -np.inf)
    v_obs = max(stats)
    cnt = 0
    for _ in range(B):
        vb = -np.inf
        for s in series_list:
            s = np.asarray(s, dtype=float)
            n = len(s)
            if n == 0:
                continue
            idx = np.empty(n, dtype=np.int64)
            i = int(rng.integers(n))
            for k in range(n):
                if k > 0 and rng.random() < 1.0 / mean_block:
                    i = int(rng.integers(n))
                idx[k] = i
                i = (i + 1) % n
            sb = s[idx]
            # recentre on the candidate's own mean (null: no excess over its mean)
            vb = max(vb, math.sqrt(n) * (sb.mean() - s.mean()))
        if vb >= v_obs:
            cnt += 1
    return (cnt + 1) / (B + 1)


def shrunk(hits, n, prior=20.0, center=0.5):
    """posterior-mean hit rate with a Beta prior centred on 0.5 (conservative)."""
    return (hits + prior * center) / (n + prior)
