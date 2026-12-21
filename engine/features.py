"""Feature definitions, training path (vectorized over a grid of time points).

The live path is js/features.js. Both must give the same numbers for the same
inputs (tests/test_parity.py, tolerance 1e-9). Formulas are documented in
FEATURES.md. Rules that keep the two in sync:
  * every feature reads a fixed, finite look-back window (no unbounded recursion);
  * sums over short windows are accumulated in the same order as in JS;
  * missing data gives NaN, never a guess.
"""
import json
import math
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "features.json"), encoding="utf-8") as _f:
    FEAT = json.load(_f)
NAMES = [f["name"] for f in FEAT["features"]]
HIST = {f["name"]: f["hist"] for f in FEAT["features"]}
W = int(FEAT["window_minutes"])          # minutes of 1m history one row needs
MIN = 60000
DAY = 86400000
K_SIGMA, RSI_E, N_SIG = 2.5, 15.0, 2880  # same constants as sinyal.py
SINCE_CAP = 240
RE_RISK = re.compile(FEAT["regex"]["risk"], re.I | re.A)
RE_MACRO = re.compile(FEAT["regex"]["macro"], re.I | re.A)
RE_COIN = {k: re.compile(v, re.I | re.A) for k, v in FEAT["regex"]["coin"].items()}


# --------------------------------------------------------------------------
# 1-minute candles -> regular minute grid (forward fill at most ffill_max min)
# --------------------------------------------------------------------------
def regularize(raw, t_start=None, t_end=None, ffill_max=30):
    """raw: float array (n,7) = [T(open ms), O, H, L, C, V, TB], sorted, unique T.
    Returns dict of arrays on a complete minute grid. Missing minutes are filled
    with the last close (V=0, TB=0 when the source has TB) for up to ffill_max
    minutes after the last real candle, after that NaN."""
    raw = np.asarray(raw, dtype=float)
    if t_start is None:
        t_start = int(raw[0, 0])
    if t_end is None:
        t_end = int(raw[-1, 0])
    n = (t_end - t_start) // MIN + 1
    T = t_start + MIN * np.arange(n, dtype=np.int64)
    out = {k: np.full(n, np.nan) for k in "OHLCV"}
    out["TB"] = np.full(n, np.nan)
    if len(raw):
        pos = ((raw[:, 0].astype(np.int64) - t_start) // MIN)
        ok = (pos >= 0) & (pos < n)
        pos, r = pos[ok], raw[ok]
        for j, k in enumerate("OHLCV"):
            out[k][pos] = r[:, 1 + j]
        out["TB"][pos] = r[:, 6]
    has = ~np.isnan(out["C"])
    last = np.maximum.accumulate(np.where(has, np.arange(n), -1))
    fill = (~has) & (last >= 0) & (np.arange(n) - last <= ffill_max)
    src = last[fill]
    c = out["C"][src]
    for k in "OHL":
        out[k][fill] = c
    out["C"][fill] = c
    out["V"][fill] = 0.0
    tb_known = ~np.isnan(out["TB"][src])
    out["TB"][np.where(fill)[0][tb_known]] = 0.0
    out["T"] = T
    return out


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _lag(a, idx, k):
    return a[idx - k]


def _sum_lags(a, idx, ks):
    """sum of a[idx-k] for k in ks, accumulated in the given order (JS order)."""
    s = np.zeros(len(idx))
    for k in ks:
        s = s + a[idx - k]
    return s


def _asof(ts, t, max_age=None):
    """index of last ts <= t (ts sorted). -1 if none or older than max_age."""
    if ts is None or len(ts) == 0:
        return np.full(np.shape(t), -1, dtype=np.int64)
    j = np.searchsorted(ts, t, side="right") - 1
    if max_age is not None:
        jj = np.clip(j, 0, None)
        j = np.where((j >= 0) & (t - ts[jj] <= max_age), j, -1)
    return j


def _take(arr, j):
    out = np.full(len(j), np.nan)
    ok = j >= 0
    out[ok] = arr[j[ok]]
    return out


def _sign(x):
    return np.where(np.isnan(x), np.nan, np.sign(x))


def r5_all(C):
    """5-min % return at every minute (sinyal.py r5)."""
    r = np.full(len(C), np.nan)
    r[5:] = (C[5:] - C[:-5]) / C[:-5] * 100.0
    return r


def s5_all(r5):
    """sqrt(mean(r5^2) over last N_SIG minutes) at every minute (cumsum)."""
    x = r5 * r5
    nan = np.isnan(x)
    cs = np.concatenate([[0.0], np.cumsum(np.where(nan, 0.0, x))])
    cn = np.concatenate([[0], np.cumsum(nan)])
    out = np.full(len(x), np.nan)
    j = np.arange(N_SIG - 1, len(x))
    s = cs[j + 1] - cs[j + 1 - N_SIG]
    nn = cn[j + 1] - cn[j + 1 - N_SIG]
    out[j] = np.where(nn == 0, np.sqrt(np.maximum(s, 0.0) / N_SIG), np.nan)
    return out


def sharp_all(C):
    """z15, z30, best at every minute, exactly as sinyal.py hesapla()."""
    r5 = r5_all(C)
    s5 = s5_all(r5)
    z15 = np.full(len(C), np.nan)
    z30 = np.full(len(C), np.nan)
    z15[15:] = (C[15:] - C[:-15]) / C[:-15] * 100.0 / (s5[15:] * math.sqrt(3))
    z30[30:] = (C[30:] - C[:-30]) / C[:-30] * 100.0 / (s5[30:] * math.sqrt(6))
    best = np.where(np.abs(z30) > np.abs(z15), z30, z15)
    return r5, s5, z15, z30, best


def rsi_steps(C, idx, step):
    """RSI over 14 non-overlapping 'step'-minute % changes (sinyal.py style)."""
    g = np.zeros(len(idx))
    l = np.zeros(len(idx))
    for k in range(14):
        a = C[idx - step * k]
        b = C[idx - step * k - step]
        r = (a - b) / b * 100.0
        g = g + np.maximum(r, 0.0)
        l = l + np.maximum(-r, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = np.where(l == 0, 100.0, 100.0 - 100.0 / (1.0 + g / l))
    bad = np.isnan(g) | np.isnan(l)
    return np.where(bad, np.nan, rsi)


def ema_trunc(C, idx, step, span, wlen):
    """Exponential weights over exactly wlen points C[idx-step*k], k=0..wlen-1."""
    a = 2.0 / (span + 1.0)
    num = np.zeros(len(idx))
    den = 0.0
    w = 1.0
    for k in range(wlen):
        num = num + w * C[idx - step * k]
        den += w
        w *= (1.0 - a)
    return num / den


def ema_windows():
    return {"15m": (15, [(9, 36), (21, 84)]), "1h": (60, [(9, 36), (21, 42)])}


def session_of_hour(h):
    return np.where(h < 7, 0, np.where(h < 13, 1, np.where(h < 21, 2, 3)))


# --------------------------------------------------------------------------
# main entry: features for one coin at many grid points
# --------------------------------------------------------------------------
def grid_features(coin, M, idx, ctx, coins, tref=None):
    """M: dict coin -> regularized minute arrays on ONE shared T axis.
    idx: int array, index of the last closed minute candle for each row
         (decision time t = T[idx] + 60000).
    ctx: auxiliary series (see engine/dataset.py). tref: time used for
         snapshot-type data (defaults to t).
    Returns float matrix (len(idx), len(NAMES))."""
    idx = np.asarray(idx, dtype=np.int64)
    m = M[coin]
    T, O, H, L, C, V, TB = m["T"], m["O"], m["H"], m["L"], m["C"], m["V"], m["TB"]
    t = T[idx] + MIN
    tr = t if tref is None else np.asarray(tref, dtype=np.int64)
    F = {}
    lc = np.log(C)
    p = C[idx]

    # ---- price / candles
    for name, k in (("ret_1m", 1), ("ret_5m", 5), ("ret_15m", 15), ("ret_30m", 30),
                    ("ret_60m", 60), ("ret_240m", 240)):
        F[name] = lc[idx] - lc[idx - k]
    F["rsi_5m"] = rsi_steps(C, idx, 5)
    F["rsi_1h"] = rsi_steps(C, idx, 60)
    tp = (H + L + C) / 3.0
    pv = np.zeros(len(idx))
    vv = np.zeros(len(idx))
    for k in range(1439, -1, -1):
        j = idx - k
        pv = pv + tp[j] * V[j]
        vv = vv + V[j]
    with np.errstate(divide="ignore", invalid="ignore"):
        vw = np.where(vv > 0, pv / vv, np.nan)
    F["vwap24_dist"] = (p - vw) / vw
    for tag, (step, spans) in ema_windows().items():
        e9 = ema_trunc(C, idx, step, *spans[0])
        e21 = ema_trunc(C, idx, step, *spans[1])
        gap = (e9 - e21) / p
        F["ema_gap_" + tag] = gap
        F["ema_cross_" + tag] = _sign(gap)
    q = [C[idx - 5 * k] for k in range(20)]
    mu = np.zeros(len(idx))
    for x in q:
        mu = mu + x
    mu = mu / 20.0
    var = np.zeros(len(idx))
    for x in q:
        var = var + (x - mu) ** 2
    sd = np.sqrt(var / 20.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        F["bb_pctb"] = np.where(sd > 0, (p - (mu - 2 * sd)) / (4 * sd), np.nan)
    r1 = np.full(len(C), np.nan)
    r1[1:] = lc[1:] - lc[:-1]

    def _std(win):
        s = np.zeros(len(idx))
        for k in range(win - 1, -1, -1):
            s = s + r1[idx - k]
        mean = s / win
        v = np.zeros(len(idx))
        for k in range(win - 1, -1, -1):
            v = v + (r1[idx - k] - mean) ** 2
        return np.sqrt(v / win)
    sd_s, sd_l = _std(60), _std(1440)
    with np.errstate(divide="ignore", invalid="ignore"):
        F["rv_ratio"] = np.where(sd_l > 0, sd_s / sd_l, np.nan)

    # ---- sharp move (sinyal.py)
    sh = ctx.get("_sharp", {}).get(coin)
    if sh is None:
        sh = sharp_all(C)
        ctx.setdefault("_sharp", {})[coin] = sh
    r5, s5, z15a, z30a, besta = sh
    # exact-order s5 at the grid point (same summation order as JS)
    acc = np.zeros(len(idx))
    for k in range(N_SIG - 1, -1, -1):
        x = r5[idx - k]
        acc = acc + x * x
    s5g = np.sqrt(acc / N_SIG)
    z15 = (C[idx] - C[idx - 15]) / C[idx - 15] * 100.0 / (s5g * math.sqrt(3))
    z30 = (C[idx] - C[idx - 30]) / C[idx - 30] * 100.0 / (s5g * math.sqrt(6))
    best = np.where(np.abs(z30) > np.abs(z15), z30, z15)
    F["sm_z15"], F["sm_z30"], F["sm_best"] = z15, z30, best
    sharp = np.abs(besta) >= K_SIGMA
    sharp &= ~np.isnan(besta)
    last = np.maximum.accumulate(np.where(sharp, np.arange(len(C)), -1))
    L0 = last[idx]
    inwin = (L0 >= 0) & (idx - L0 <= SINCE_CAP - 1)
    F["sm_since"] = np.where(inwin, idx - L0, SINCE_CAP).astype(float)
    F["sm_dir_last"] = np.where(inwin, np.sign(besta[np.clip(L0, 0, None)]), 0.0)
    rsi5 = F["rsi_5m"]
    fire = (np.abs(best) >= K_SIGMA)
    long_ok = fire & (best < 0) & (rsi5 < RSI_E)
    short_ok = fire & (best > 0) & (rsi5 > 100 - RSI_E)
    sig = np.where(long_ok, 1.0, np.where(short_ok, -1.0, 0.0))
    F["sm_signal"] = np.where(np.isnan(best) | np.isnan(rsi5), np.nan, sig)

    # ---- candle structure (last 5-minute bar = minutes idx-4..idx)
    def bar(k):
        j0 = idx - 5 * k - 4
        o = O[j0]
        c = C[idx - 5 * k]
        h = H[j0]
        lo = L[j0]
        v = V[j0]
        for d in range(1, 5):
            h = np.maximum(h, H[j0 + d])
            lo = np.minimum(lo, L[j0 + d])
            v = v + V[j0 + d]
        return o, h, lo, c, v
    o0, h0, l0, c0, v0 = bar(0)
    rng = h0 - l0
    up = h0 - np.maximum(o0, c0)
    dn = np.minimum(o0, c0) - l0
    with np.errstate(divide="ignore", invalid="ignore"):
        F["wick_ratio"] = np.where(rng > 0, (up - dn) / rng, 0.0)
        F["body_ratio"] = np.where(rng > 0, (c0 - o0) / rng, 0.0)
    nanbar = np.isnan(rng)
    F["wick_ratio"][nanbar] = np.nan
    F["body_ratio"][nanbar] = np.nan
    col0 = np.sign(c0 - o0)
    run = np.where(col0 != 0, 1.0, 0.0)
    alive = col0 != 0
    vol_hist = np.zeros(len(idx))
    for k in range(1, 49):
        ok_, hk, lk, ck, vk = bar(k)
        if k <= 11:
            ck_col = np.sign(ck - ok_)
            alive = alive & (ck_col == col0)
            run = run + np.where(alive, 1.0, 0.0)
        vol_hist = vol_hist + vk
    run = np.where(np.isnan(col0), np.nan, run * col0)
    F["same_color_run"] = run
    vm = vol_hist / 48.0
    with np.errstate(divide="ignore", invalid="ignore"):
        F["vol_spike"] = np.where(vm > 0, v0 / vm, np.nan)
    dh, dl = day_extremes(T, H, L)
    F["dist_dayhigh"] = (dh[idx] - p) / p
    F["dist_daylow"] = (p - dl[idx]) / p
    for name, win in (("tb_share_5", 5), ("tb_share_15", 15)):
        sb = np.zeros(len(idx))
        sv = np.zeros(len(idx))
        for k in range(win - 1, -1, -1):
            sb = sb + TB[idx - k]
            sv = sv + V[idx - k]
        with np.errstate(divide="ignore", invalid="ignore"):
            F[name] = np.where(sv > 0, sb / sv, np.nan)

    # ---- snapshot-type data (book, trades, funding live, mark)
    snap = ctx.get("snap", {}).get(coin)
    max_age = int(ctx.get("snap_max_age_ms", 600000))
    if snap is not None and len(snap["ts"]):
        j = _asof(snap["ts"], tr, max_age)
        for nm, key in (("ob_imb10", "imb10"), ("ob_imb50", "imb50"), ("ob_spread_bps", "spread_bps"),
                        ("ob_bidwall_bps", "bidwall_bps"), ("ob_askwall_bps", "askwall_bps"),
                        ("ob_depth_ratio", "depth_ratio"), ("tf_buy_share", "buy_share"),
                        ("tf_whale_net", "whale_net"), ("tf_rate_accel", "rate_accel"),
                        ("fund_live", "fund_live"), ("mark_idx_bps", "mark_idx_bps")):
            F[nm] = _take(snap[key], j)
        depth = _take(snap["depth_notional"], j)
        # previous snapshot 3..15 min before the current one
        cur_ts = _take(snap["ts"].astype(float), j)
        jp = _asof(snap["ts"], np.where(j >= 0, cur_ts - 180000, -1).astype(np.int64))
        prev_ts = _take(snap["ts"].astype(float), jp)
        okp = (j >= 0) & (jp >= 0) & (cur_ts - prev_ts <= 900000)
        F["ob_imb10_chg"] = np.where(okp, F["ob_imb10"] - _take(snap["imb10"], jp), np.nan)
    else:
        for nm in ("ob_imb10", "ob_imb50", "ob_spread_bps", "ob_bidwall_bps", "ob_askwall_bps",
                   "ob_depth_ratio", "tf_buy_share", "tf_whale_net", "tf_rate_accel", "fund_live",
                   "mark_idx_bps", "ob_imb10_chg"):
            F[nm] = np.full(len(idx), np.nan)
        depth = np.full(len(idx), np.nan)
    qv = np.zeros(len(idx))
    for k in range(59, -1, -1):
        qv = qv + V[idx - k] * C[idx - k]
    qv_min = qv / 60.0
    with np.errstate(divide="ignore", invalid="ignore"):
        F["ob_depth_rel"] = np.where(qv_min > 0, depth / qv_min, np.nan)

    # ---- taker volume buckets (5m)
    tv = ctx.get("tv", {}).get(coin)
    F.update(taker_features(tv, tr))

    # ---- funding settled
    fd = ctx.get("fund", {}).get(coin)
    if fd is not None and len(fd[0]):
        j = _asof(fd[0], tr)
        F["fund_last"] = _take(fd[1], j) * 1e4
        F["fund_chg"] = np.where(j >= 1, (_take(fd[1], j) - _take(fd[1], j - 1)) * 1e4, np.nan)
    else:
        F["fund_last"] = np.full(len(idx), np.nan)
        F["fund_chg"] = np.full(len(idx), np.nan)

    # ---- open interest
    oi = ctx.get("oi", {}).get(coin)
    if oi is not None and len(oi[0]):
        j0 = _asof(oi[0], tr, max_age)
        cur = _take(oi[1], j0)
        for nm, back in (("oi_chg15", 900000), ("oi_chg60", 3600000)):
            jb = _asof(oi[0], tr - back, max_age)
            prev = _take(oi[1], jb)
            with np.errstate(divide="ignore", invalid="ignore"):
                F[nm] = np.where(prev > 0, cur / prev - 1.0, np.nan)
    else:
        F["oi_chg15"] = np.full(len(idx), np.nan)
        F["oi_chg60"] = np.full(len(idx), np.nan)

    # ---- long/short ratios
    for nm, key in (("ls_acct", "ls_acct"), ("ls_top", "ls_top")):
        s = ctx.get(key, {}).get(coin)
        if s is not None and len(s[0]):
            j = _asof(s[0], tr, 900000)
            v = _take(s[1], j)
            with np.errstate(divide="ignore", invalid="ignore"):
                F[nm] = np.where(v > 0, np.log(v), np.nan)
        else:
            F[nm] = np.full(len(idx), np.nan)

    # ---- basis (OKX perp vs OKX spot, 5m closes of the last closed bar)
    aux = ctx.get("aux5", {})
    F["basis_bps"] = _ratio_bps(aux.get("okx_swap:" + coin), aux.get("okx_spot:" + coin), t)
    F["x_cb_prem_bps"] = _ratio_bps(aux.get("cb:BTC-USD"), aux.get("okx_spot:BTC"), t)

    # ---- liquidations
    F.update(liq_features(ctx.get("liq", {}).get(coin), tr, qv_min,
                          ctx.get("big_liq_usd", {}).get(coin, 1e6)))

    # ---- cross market
    lead = "ETH" if coin == "BTC" else "BTC"
    def cret(cn, k):
        if cn not in M:
            return np.full(len(idx), np.nan)
        lcn = np.log(M[cn]["C"])
        return lcn[idx] - lcn[idx - k]
    F["x_lead_ret15"] = cret(lead, 15)
    F["x_lead_ret60"] = cret(lead, 60)
    F["x_ethbtc_ret60"] = cret("ETH", 60) - cret("BTC", 60)
    F["x_rel60"] = F["ret_60m"] - cret(lead, 60)
    up = np.zeros(len(idx))
    cnt = np.zeros(len(idx))
    for cn in coins:
        r = cret(cn, 15)
        ok = ~np.isnan(r)
        cnt = cnt + ok
        up = up + (ok & (r > 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        F["x_breadth15"] = np.where(cnt > 0, up / cnt, np.nan)
    F["x_gold_ret60"] = cret("BTC" if coin == "XAUT" else "XAUT", 60)

    # ---- DVOL (hourly)
    cur = "ETH" if coin == "ETH" else "BTC"
    dv = ctx.get("dvol", {}).get(cur)
    if dv is not None and len(dv[0]):
        avail = dv[0] + 3600000
        j = _asof(avail, tr)
        F["dvol"] = _take(dv[1], j)
        jb = _asof(avail, tr - 6 * 3600000)
        F["dvol_chg6h"] = F["dvol"] - _take(dv[1], jb)
    else:
        F["dvol"] = np.full(len(idx), np.nan)
        F["dvol_chg6h"] = np.full(len(idx), np.nan)

    # ---- time
    hour = (t % DAY) / 3600000.0
    F["t_hour_sin"] = np.sin(2 * math.pi * hour / 24.0)
    F["t_hour_cos"] = np.cos(2 * math.pi * hour / 24.0)
    F["t_dow"] = ((t // DAY + 3) % 7).astype(float)
    F["t_session"] = session_of_hour(hour).astype(float)
    mac = ctx.get("macro")
    F["t_macro_to"], F["t_macro_since"] = macro_features(mac, t)

    # ---- news
    F.update(news_features(ctx.get("news"), tr, coin))

    X = np.column_stack([np.asarray(F[nm], dtype=float) for nm in NAMES])
    return X


def day_extremes(T, H, L):
    """running max(H) / min(L) since 00:00 UTC (ignores NaN)."""
    n = len(T)
    dh = np.full(n, np.nan)
    dl = np.full(n, np.nan)
    day = T // DAY
    starts = np.r_[0, np.where(np.diff(day) != 0)[0] + 1, n]
    for a, b in zip(starts[:-1], starts[1:]):
        hh = np.where(np.isnan(H[a:b]), -np.inf, H[a:b])
        ll = np.where(np.isnan(L[a:b]), np.inf, L[a:b])
        mh = np.maximum.accumulate(hh)
        ml = np.minimum.accumulate(ll)
        dh[a:b] = np.where(np.isinf(mh), np.nan, mh)
        dl[a:b] = np.where(np.isinf(ml), np.nan, ml)
    return dh, dl


def _ratio_bps(a, b, t):
    """(a/b - 1)*1e4 using 5m bars with open time t-5min."""
    n = len(t)
    if a is None or b is None or len(a[0]) == 0 or len(b[0]) == 0:
        return np.full(n, np.nan)
    key = t - 300000
    ja = np.searchsorted(a[0], key)
    jb = np.searchsorted(b[0], key)
    va = np.full(n, np.nan)
    vb = np.full(n, np.nan)
    oka = (ja < len(a[0])) & (a[0][np.clip(ja, 0, len(a[0]) - 1)] == key)
    okb = (jb < len(b[0])) & (b[0][np.clip(jb, 0, len(b[0]) - 1)] == key)
    va[oka] = a[1][ja[oka]]
    vb[okb] = b[1][jb[okb]]
    with np.errstate(divide="ignore", invalid="ignore"):
        return (va / vb - 1.0) * 1e4


def taker_features(tv, tr):
    n = len(tr)
    out = {k: np.full(n, np.nan) for k in ("tv_buy_share5", "tv_buy_share15", "tv_cvd_slope")}
    if tv is None or len(tv[0]) == 0:
        return out
    ts, buy, sell = tv
    end = ts + 300000
    j = np.searchsorted(end, tr, side="right") - 1   # last complete bucket
    for r in range(n):
        jj = j[r]
        if jj < 0 or tr[r] - end[jj] > 600000:
            continue
        b, s = buy[jj], sell[jj]
        if b + s > 0:
            out["tv_buy_share5"][r] = b / (b + s)
        lo = jj
        while lo - 1 >= 0 and ts[lo - 1] >= ts[jj] - 11 * 300000:
            lo -= 1
        seg = range(lo, jj + 1)
        k3 = [i for i in seg if ts[i] >= ts[jj] - 2 * 300000]
        if len(k3) >= 3:
            bb = sum(buy[i] for i in k3)
            ss = sum(sell[i] for i in k3)
            if bb + ss > 0:
                out["tv_buy_share15"][r] = bb / (bb + ss)
        idxs = list(seg)
        if len(idxs) >= 6:
            out["tv_cvd_slope"][r] = cvd_slope([buy[i] for i in idxs], [sell[i] for i in idxs])
    return out


def cvd_slope(buys, sells):
    """least-squares slope of cumulative (buy-sell) vs bucket number,
    divided by mean bucket volume."""
    n = len(buys)
    cum = 0.0
    ys = []
    tot = 0.0
    for b, s in zip(buys, sells):
        cum += b - s
        ys.append(cum)
        tot += b + s
    if tot <= 0:
        return float("nan")
    xm = (n - 1) / 2.0
    ym = sum(ys) / n
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        num += (i - xm) * (y - ym)
        den += (i - xm) ** 2
    return (num / den) / (tot / n)


def liq_features(lq, tr, qv_min, big_usd):
    n = len(tr)
    out = {"liq_long15": np.full(n, np.nan), "liq_short15": np.full(n, np.nan),
           "liq_imb15": np.full(n, np.nan), "liq_big15": np.full(n, np.nan)}
    if lq is None:
        return out
    ts, side, usd = lq[0], lq[1], lq[2]
    first = lq[3] if len(lq) > 3 else None   # coverage start (ms) of the liquidation log
    for r in range(n):
        t1 = tr[r]
        t0 = t1 - 900000
        if first is not None and first > t0:
            continue
        a = np.searchsorted(ts, t0, side="left")
        b = np.searchsorted(ts, t1, side="left")
        lo = 0.0
        sh = 0.0
        big = 0.0
        for i in range(a, b):
            if side[i] < 0:
                lo += usd[i]
            else:
                sh += usd[i]
            if usd[i] >= big_usd:
                big = 1.0
        base = qv_min[r] * 15.0
        if base > 0:
            out["liq_long15"][r] = lo / base
            out["liq_short15"][r] = sh / base
        out["liq_imb15"][r] = (sh - lo) / (sh + lo) if sh + lo > 0 else 0.0
        out["liq_big15"][r] = big
    return out


def macro_features(mac, t):
    n = len(t)
    if mac is None or len(mac) == 0:
        return np.full(n, np.nan), np.full(n, np.nan)
    mac = np.asarray(mac, dtype=np.int64)
    j = np.searchsorted(mac, t, side="left")          # next event >= t
    to = np.where(j < len(mac), (mac[np.clip(j, 0, len(mac) - 1)] - t) / 60000.0, 1440.0)
    jp = np.searchsorted(mac, t, side="right") - 1    # last event <= t
    since = np.where(jp >= 0, (t - mac[np.clip(jp, 0, None)]) / 60000.0, 1440.0)
    return np.minimum(to, 1440.0), np.minimum(since, 1440.0)


def news_features(news, tr, coin):
    n = len(tr)
    out = {"news_risk30": np.full(n, np.nan), "news_macro30": np.full(n, np.nan),
           "news_coin60": np.full(n, np.nan)}
    if news is None:
        return out
    ts, titles = news[0], news[1]
    first = news[2] if len(news) > 2 else None
    flags = [(1 if RE_RISK.search(x) else 0, 1 if RE_MACRO.search(x) else 0,
              1 if RE_COIN[coin].search(x) else 0) for x in titles]
    for r in range(n):
        t1 = tr[r]
        if first is not None and first > t1 - 3600000:
            continue
        a30 = np.searchsorted(ts, t1 - 1800000, side="left")
        a60 = np.searchsorted(ts, t1 - 3600000, side="left")
        b = np.searchsorted(ts, t1, side="right")
        out["news_risk30"][r] = sum(flags[i][0] for i in range(a30, b))
        out["news_macro30"][r] = sum(flags[i][1] for i in range(a30, b))
        out["news_coin60"][r] = sum(flags[i][2] for i in range(a60, b))
    return out


# --------------------------------------------------------------------------
# snapshot metrics from raw book / trades (stored per collection tick)
# --------------------------------------------------------------------------
def snapshot_metrics(book, trades, snap_ts, whale_min_usd, fund_live=None, mark=None, index=None):
    """book: {'bids': [[px, sz],...] best first, 'asks': [...]}
    trades: [[ts, px, sz, side(+1 taker buy / -1 taker sell)], ...] any order.
    Returns dict of metrics (NaN where not computable)."""
    nan = float("nan")
    out = dict(imb10=nan, imb50=nan, spread_bps=nan, bidwall_bps=nan, askwall_bps=nan,
               depth_ratio=nan, depth_notional=nan, buy_share=nan, whale_net=nan,
               rate_accel=nan, fund_live=nan, mark_idx_bps=nan)
    bids = book.get("bids") if book else None
    asks = book.get("asks") if book else None
    if bids and asks:
        b0, a0 = float(bids[0][0]), float(asks[0][0])
        mid = (b0 + a0) / 2.0
        def side_sum(lv, n):
            s = 0.0
            for x in lv[:n]:
                s += float(x[1])
            return s
        sb, sa = side_sum(bids, 10), side_sum(asks, 10)
        if sb + sa > 0:
            out["imb10"] = (sb - sa) / (sb + sa)
        sb, sa = side_sum(bids, 50), side_sum(asks, 50)
        if sb + sa > 0:
            out["imb50"] = (sb - sa) / (sb + sa)
        out["spread_bps"] = (a0 - b0) / mid * 1e4
        def wall(lv):
            best_px, best_sz = None, -1.0
            for x in lv[:50]:
                sz = float(x[1])
                if sz > best_sz:
                    best_sz, best_px = sz, float(x[0])
            return best_px
        out["bidwall_bps"] = (mid - wall(bids)) / mid * 1e4
        out["askwall_bps"] = (wall(asks) - mid) / mid * 1e4
        nb = 0.0
        na = 0.0
        for x in bids:
            px = float(x[0])
            if px >= mid * 0.995:
                nb += px * float(x[1])
        for x in asks:
            px = float(x[0])
            if px <= mid * 1.005:
                na += px * float(x[1])
        if nb > 0 and na > 0:
            out["depth_ratio"] = math.log(nb / na)
        out["depth_notional"] = nb + na
    if trades:
        tr = sorted(trades, key=lambda x: x[0])
        t_last = float(snap_ts)
        recent = [x for x in tr if x[0] >= t_last - 300000]
        vb = 0.0
        vt = 0.0
        for x in recent:
            vt += float(x[2])
            if x[3] > 0:
                vb += float(x[2])
        if vt > 0:
            out["buy_share"] = vb / vt
        notion = sorted(float(x[1]) * float(x[2]) for x in tr)
        if notion:
            k = int(math.floor(0.9 * (len(notion) - 1)))
            thr = max(notion[k], float(whale_min_usd))
            lb = 0.0
            ls = 0.0
            for x in tr:
                nv = float(x[1]) * float(x[2])
                if nv >= thr:
                    if x[3] > 0:
                        lb += nv
                    else:
                        ls += nv
            out["whale_net"] = (lb - ls) / (lb + ls) if lb + ls > 0 else 0.0
        span = min((t_last - float(tr[0][0])) / 60000.0, 5.0)
        if span >= 2.0:
            n1 = sum(1 for x in tr if x[0] >= t_last - 60000)
            nall = sum(1 for x in tr if x[0] >= t_last - span * 60000)
            rate = nall / span
            if rate > 0:
                out["rate_accel"] = n1 / rate
    if fund_live is not None:
        out["fund_live"] = float(fund_live) * 1e4
    if mark is not None and index is not None and index > 0:
        out["mark_idx_bps"] = (float(mark) / float(index) - 1.0) * 1e4
    return out


SNAP_KEYS = ["imb10", "imb50", "spread_bps", "bidwall_bps", "askwall_bps", "depth_ratio",
             "depth_notional", "buy_share", "whale_net", "rate_accel", "fund_live", "mark_idx_bps"]
