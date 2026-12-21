/* Kakacan Signal - live feature computation (browser + Node).
   Mirror of engine/features.py. Any change here must be made there too;
   tests/test_parity.py fails the build if the two disagree (tol 1e-9).
   Works as a browser global (window.KF) and as a CommonJS module. */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.KF = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  const MIN = 60000, DAY = 86400000, K_SIGMA = 2.5, RSI_E = 15, N_SIG = 2880, SINCE_CAP = 240;
  let SPEC = null, NAMES = [], RE = null;

  function init(spec) {
    SPEC = spec;
    NAMES = spec.features.map(f => f.name);
    const rx = spec.regex;
    RE = { risk: new RegExp(rx.risk, "i"), macro: new RegExp(rx.macro, "i"), coin: {} };
    for (const k of Object.keys(rx.coin)) RE.coin[k] = new RegExp(rx.coin[k], "i");
    return NAMES;
  }

  /* raw: [[T,O,H,L,C,V,TB],...] sorted by T, unique. TB may be NaN/null.
     Returns arrays on a complete minute grid tStart..tEnd (inclusive); a missing
     minute is filled with the last real close for up to ffillMax minutes. */
  function regularizeExact(raw, tStart, tEnd, ffillMax) {
    ffillMax = ffillMax == null ? 30 : ffillMax;
    if (tStart == null) tStart = raw[0][0];
    if (tEnd == null) tEnd = raw[raw.length - 1][0];
    const n = Math.floor((tEnd - tStart) / MIN) + 1;
    const T = new Array(n), O = new Float64Array(n).fill(NaN), H = new Float64Array(n).fill(NaN),
      L = new Float64Array(n).fill(NaN), C = new Float64Array(n).fill(NaN),
      V = new Float64Array(n).fill(NaN), TB = new Float64Array(n).fill(NaN);
    const real = new Uint8Array(n);
    for (let i = 0; i < n; i++) T[i] = tStart + MIN * i;
    for (const r of raw) {
      const p = Math.floor((r[0] - tStart) / MIN);
      if (p < 0 || p >= n) continue;
      O[p] = +r[1]; H[p] = +r[2]; L[p] = +r[3]; C[p] = +r[4]; V[p] = +r[5];
      TB[p] = (r[6] === null || r[6] === undefined) ? NaN : +r[6];
      real[p] = isNaN(C[p]) ? 0 : 1;
    }
    let last = -1;
    for (let i = 0; i < n; i++) {
      if (real[i]) { last = i; continue; }
      if (last >= 0 && i - last <= ffillMax) {
        const c = C[last];
        O[i] = c; H[i] = c; L[i] = c; C[i] = c; V[i] = 0;
        TB[i] = isNaN(TB[last]) ? NaN : 0;
      }
    }
    return { T, O, H, L, C, V, TB };
  }

  const sign = x => (isNaN(x) ? NaN : (x > 0 ? 1 : (x < 0 ? -1 : 0)));

  function rsiSteps(C, i, step) {
    let g = 0, l = 0;
    for (let k = 0; k < 14; k++) {
      const a = C[i - step * k], b = C[i - step * k - step];
      const r = (a - b) / b * 100;
      g = g + Math.max(r, 0); l = l + Math.max(-r, 0);
      if (isNaN(r)) { g = NaN; l = NaN; }
    }
    if (isNaN(g) || isNaN(l)) return NaN;
    return l === 0 ? 100 : 100 - 100 / (1 + g / l);
  }

  function emaTrunc(C, i, step, span, wlen) {
    const a = 2 / (span + 1);
    let num = 0, den = 0, w = 1;
    for (let k = 0; k < wlen; k++) { num = num + w * C[i - step * k]; den += w; w *= (1 - a); }
    return num / den;
  }

  function r5At(C, j) { return (C[j] - C[j - 5]) / C[j - 5] * 100; }

  /* sharp move values at minute j (sinyal.py hesapla) */
  function sharpAt(C, j) {
    let acc = 0;
    for (let u = j - N_SIG + 1; u <= j; u++) { const x = r5At(C, u); acc = acc + x * x; }
    const s5 = Math.sqrt(acc / N_SIG);
    const z15 = (C[j] - C[j - 15]) / C[j - 15] * 100 / (s5 * Math.sqrt(3));
    const z30 = (C[j] - C[j - 30]) / C[j - 30] * 100 / (s5 * Math.sqrt(6));
    const best = Math.abs(z30) > Math.abs(z15) ? z30 : z15;
    return { s5, z15, z30, best };
  }

  function asof(ts, t, maxAge) {   // last index with ts<=t (and age<=maxAge)
    let lo = 0, hi = ts.length - 1, j = -1;
    while (lo <= hi) { const mid = (lo + hi) >> 1; if (ts[mid] <= t) { j = mid; lo = mid + 1; } else hi = mid - 1; }
    if (j >= 0 && maxAge != null && t - ts[j] > maxAge) return -1;
    return j;
  }
  function lowerBound(ts, t) { let lo = 0, hi = ts.length; while (lo < hi) { const m = (lo + hi) >> 1; if (ts[m] < t) lo = m + 1; else hi = m; } return lo; }
  function upperBound(ts, t) { let lo = 0, hi = ts.length; while (lo < hi) { const m = (lo + hi) >> 1; if (ts[m] <= t) lo = m + 1; else hi = m; } return lo; }

  function cvdSlope(buys, sells) {
    const n = buys.length; let cum = 0, tot = 0; const ys = [];
    for (let k = 0; k < n; k++) { cum += buys[k] - sells[k]; ys.push(cum); tot += buys[k] + sells[k]; }
    if (tot <= 0) return NaN;
    const xm = (n - 1) / 2; let ysum = 0; for (const y of ys) ysum += y; const ym = ysum / n;
    let num = 0, den = 0;
    for (let k = 0; k < n; k++) { num += (k - xm) * (ys[k] - ym); den += (k - xm) * (k - xm); }
    return (num / den) / (tot / n);
  }

  /* ctx: see engine/features.py grid_features. Computes one row at the last minute. */
  function compute(ctx) {
    const F = {};
    const m = ctx.m, C = m.C, O = m.O, H = m.H, L = m.L, V = m.V, TB = m.TB, T = m.T;
    const i = C.length - 1;
    const t = T[i] + MIN;
    const tr = ctx.tref == null ? t : ctx.tref;
    const p = C[i];
    const lg = j => Math.log(C[j]);
    for (const [nm, k] of [["ret_1m", 1], ["ret_5m", 5], ["ret_15m", 15], ["ret_30m", 30], ["ret_60m", 60], ["ret_240m", 240]])
      F[nm] = lg(i) - lg(i - k);
    F.rsi_5m = rsiSteps(C, i, 5);
    F.rsi_1h = rsiSteps(C, i, 60);
    let pv = 0, vv = 0;
    for (let j = i - 1439; j <= i; j++) { const tp = (H[j] + L[j] + C[j]) / 3; pv = pv + tp * V[j]; vv = vv + V[j]; }
    const vw = vv > 0 ? pv / vv : NaN;
    F.vwap24_dist = (p - vw) / vw;
    const emaw = { "15m": [15, [[9, 36], [21, 84]]], "1h": [60, [[9, 36], [21, 42]]] };
    for (const tag of ["15m", "1h"]) {
      const [step, sp] = emaw[tag];
      const e9 = emaTrunc(C, i, step, sp[0][0], sp[0][1]), e21 = emaTrunc(C, i, step, sp[1][0], sp[1][1]);
      const gap = (e9 - e21) / p;
      F["ema_gap_" + tag] = gap; F["ema_cross_" + tag] = sign(gap);
    }
    let mu = 0; for (let k = 0; k < 20; k++) mu = mu + C[i - 5 * k]; mu = mu / 20;
    let va = 0; for (let k = 0; k < 20; k++) { const d = C[i - 5 * k] - mu; va = va + d * d; }
    const sd = Math.sqrt(va / 20);
    F.bb_pctb = sd > 0 ? (p - (mu - 2 * sd)) / (4 * sd) : NaN;
    const r1 = j => Math.log(C[j]) - Math.log(C[j - 1]);
    const stdw = win => {
      let s = 0; for (let j = i - win + 1; j <= i; j++) s = s + r1(j);
      const mean = s / win; let v = 0;
      for (let j = i - win + 1; j <= i; j++) { const d = r1(j) - mean; v = v + d * d; }
      return Math.sqrt(v / win);
    };
    const sds = stdw(60), sdl = stdw(1440);
    F.rv_ratio = sdl > 0 ? sds / sdl : NaN;

    // sharp move
    const sh = sharpAt(C, i);
    F.sm_z15 = sh.z15; F.sm_z30 = sh.z30; F.sm_best = sh.best;
    let since = SINCE_CAP, dirLast = 0;
    for (let j = i; j >= i - SINCE_CAP + 1; j--) {
      const b = j === i ? sh.best : sharpAt(C, j).best;
      if (!isNaN(b) && Math.abs(b) >= K_SIGMA) { since = i - j; dirLast = Math.sign(b); break; }
    }
    F.sm_since = since; F.sm_dir_last = dirLast;
    const best = sh.best, rsi5 = F.rsi_5m;
    if (isNaN(best) || isNaN(rsi5)) F.sm_signal = NaN;
    else {
      const fire = Math.abs(best) >= K_SIGMA;
      F.sm_signal = (fire && best < 0 && rsi5 < RSI_E) ? 1 : ((fire && best > 0 && rsi5 > 100 - RSI_E) ? -1 : 0);
    }

    // candle structure
    const bar = k => {
      const j0 = i - 5 * k - 4;
      let h = H[j0], lo = L[j0], v = V[j0];
      for (let d = 1; d < 5; d++) { h = Math.max(h, H[j0 + d]); lo = Math.min(lo, L[j0 + d]); v = v + V[j0 + d]; }
      return [O[j0], h, lo, C[i - 5 * k], v];
    };
    const [o0, h0, l0, c0, v0] = bar(0);
    const rng = h0 - l0;
    if (isNaN(rng)) { F.wick_ratio = NaN; F.body_ratio = NaN; }
    else {
      const up = h0 - Math.max(o0, c0), dn = Math.min(o0, c0) - l0;
      F.wick_ratio = rng > 0 ? (up - dn) / rng : 0;
      F.body_ratio = rng > 0 ? (c0 - o0) / rng : 0;
    }
    const col0 = sign(c0 - o0);
    let run = col0 !== 0 ? 1 : 0, alive = col0 !== 0, volHist = 0;
    for (let k = 1; k <= 48; k++) {
      const b = bar(k);
      if (k <= 11) { alive = alive && (sign(b[3] - b[0]) === col0); if (alive) run += 1; }
      volHist = volHist + b[4];
    }
    F.same_color_run = isNaN(col0) ? NaN : run * col0;
    const vm = volHist / 48;
    F.vol_spike = vm > 0 ? v0 / vm : NaN;
    const dayStart = Math.floor(T[i] / DAY) * DAY;
    let dh = -Infinity, dl = Infinity;
    for (let j = i; j >= 0 && T[j] >= dayStart; j--) {
      if (!isNaN(H[j]) && H[j] > dh) dh = H[j];
      if (!isNaN(L[j]) && L[j] < dl) dl = L[j];
    }
    F.dist_dayhigh = dh === -Infinity ? NaN : (dh - p) / p;
    F.dist_daylow = dl === Infinity ? NaN : (p - dl) / p;
    for (const [nm, win] of [["tb_share_5", 5], ["tb_share_15", 15]]) {
      let sb = 0, sv = 0;
      for (let j = i - win + 1; j <= i; j++) { sb = sb + TB[j]; sv = sv + V[j]; }
      F[nm] = sv > 0 ? sb / sv : NaN;
    }

    // snapshot type
    const snaps = ctx.snaps || [];
    const maxAge = ctx.snapMaxAgeMs == null ? 600000 : ctx.snapMaxAgeMs;
    const sts = snaps.map(s => s.ts);
    const js = asof(sts, tr, maxAge);
    const S = js >= 0 ? snaps[js] : null;
    const pick = k => (S && S[k] !== null && S[k] !== undefined) ? +S[k] : NaN;
    F.ob_imb10 = pick("imb10"); F.ob_imb50 = pick("imb50"); F.ob_spread_bps = pick("spread_bps");
    F.ob_bidwall_bps = pick("bidwall_bps"); F.ob_askwall_bps = pick("askwall_bps"); F.ob_depth_ratio = pick("depth_ratio");
    F.tf_buy_share = pick("buy_share"); F.tf_whale_net = pick("whale_net"); F.tf_rate_accel = pick("rate_accel");
    F.fund_live = pick("fund_live"); F.mark_idx_bps = pick("mark_idx_bps");
    const depth = pick("depth_notional");
    F.ob_imb10_chg = NaN;
    if (S) {
      const jp = asof(sts, S.ts - 180000, null);
      if (jp >= 0 && S.ts - snaps[jp].ts <= 900000) {
        const pi = snaps[jp].imb10;
        F.ob_imb10_chg = F.ob_imb10 - ((pi === null || pi === undefined) ? NaN : +pi);
      }
    }
    let qv = 0; for (let j = i - 59; j <= i; j++) qv = qv + V[j] * C[j];
    const qvMin = qv / 60;
    F.ob_depth_rel = qvMin > 0 ? depth / qvMin : NaN;

    // taker buckets
    F.tv_buy_share5 = NaN; F.tv_buy_share15 = NaN; F.tv_cvd_slope = NaN;
    const tv = ctx.tv;
    if (tv && tv.ts.length) {
      const ends = tv.ts.map(x => x + 300000);
      const jj = upperBound(ends, tr) - 1;
      if (jj >= 0 && tr - ends[jj] <= 600000) {
        const b = tv.buy[jj], s = tv.sell[jj];
        if (b + s > 0) F.tv_buy_share5 = b / (b + s);
        let lo = jj;
        while (lo - 1 >= 0 && tv.ts[lo - 1] >= tv.ts[jj] - 11 * 300000) lo -= 1;
        let bb = 0, ss = 0, n3 = 0;
        for (let k = lo; k <= jj; k++) if (tv.ts[k] >= tv.ts[jj] - 2 * 300000) { bb += tv.buy[k]; ss += tv.sell[k]; n3++; }
        if (n3 >= 3 && bb + ss > 0) F.tv_buy_share15 = bb / (bb + ss);
        if (jj - lo + 1 >= 6) F.tv_cvd_slope = cvdSlope(tv.buy.slice(lo, jj + 1), tv.sell.slice(lo, jj + 1));
      }
    }

    // funding settled
    F.fund_last = NaN; F.fund_chg = NaN;
    if (ctx.fund && ctx.fund.ts.length) {
      const j = asof(ctx.fund.ts, tr, null);
      if (j >= 0) F.fund_last = ctx.fund.rate[j] * 1e4;
      if (j >= 1) F.fund_chg = (ctx.fund.rate[j] - ctx.fund.rate[j - 1]) * 1e4;
    }
    // open interest
    F.oi_chg15 = NaN; F.oi_chg60 = NaN;
    if (ctx.oi && ctx.oi.ts.length) {
      const j0 = asof(ctx.oi.ts, tr, maxAge);
      const cur = j0 >= 0 ? ctx.oi.v[j0] : NaN;
      for (const [nm, back] of [["oi_chg15", 900000], ["oi_chg60", 3600000]]) {
        const jb = asof(ctx.oi.ts, tr - back, maxAge);
        const prev = jb >= 0 ? ctx.oi.v[jb] : NaN;
        F[nm] = prev > 0 ? cur / prev - 1 : NaN;
      }
    }
    for (const nm of ["ls_acct", "ls_top"]) {
      F[nm] = NaN;
      const s = ctx[nm];
      if (s && s.ts.length) { const j = asof(s.ts, tr, 900000); const v = j >= 0 ? s.v[j] : NaN; F[nm] = v > 0 ? Math.log(v) : NaN; }
    }
    const aux = ctx.aux5 || {};
    const bar5 = (s, key) => { if (!s) return NaN; const j = lowerBound(s.ts, key); return (j < s.ts.length && s.ts[j] === key) ? s.c[j] : NaN; };
    const ratioBps = (a, b) => (bar5(a, t - 300000) / bar5(b, t - 300000) - 1) * 1e4;
    F.basis_bps = ratioBps(aux["okx_swap:" + ctx.coin], aux["okx_spot:" + ctx.coin]);
    F.x_cb_prem_bps = ratioBps(aux["cb:BTC-USD"], aux["okx_spot:BTC"]);

    // liquidations
    F.liq_long15 = NaN; F.liq_short15 = NaN; F.liq_imb15 = NaN; F.liq_big15 = NaN;
    const lq = ctx.liq;
    if (lq && !(lq.first != null && lq.first > tr - 900000)) {
      const a = lowerBound(lq.ts, tr - 900000), b = lowerBound(lq.ts, tr);
      let lo = 0, shv = 0, big = 0;
      const bigUsd = ctx.bigLiqUsd == null ? 1e6 : ctx.bigLiqUsd;
      for (let k = a; k < b; k++) { if (lq.side[k] < 0) lo += lq.usd[k]; else shv += lq.usd[k]; if (lq.usd[k] >= bigUsd) big = 1; }
      const base = qvMin * 15;
      if (base > 0) { F.liq_long15 = lo / base; F.liq_short15 = shv / base; }
      F.liq_imb15 = (shv + lo > 0) ? (shv - lo) / (shv + lo) : 0;
      F.liq_big15 = big;
    }

    // cross market
    const coin = ctx.coin, lead = coin === "BTC" ? "ETH" : "BTC";
    const cret = (cn, k) => { const x = ctx.cross && ctx.cross[cn]; if (!x) return NaN; const c = x.C; const ii = c.length - 1; return Math.log(c[ii]) - Math.log(c[ii - k]); };
    F.x_lead_ret15 = cret(lead, 15); F.x_lead_ret60 = cret(lead, 60);
    F.x_ethbtc_ret60 = cret("ETH", 60) - cret("BTC", 60);
    F.x_rel60 = F.ret_60m - cret(lead, 60);
    let up = 0, cnt = 0;
    for (const cn of ctx.coins) { const r = cret(cn, 15); if (!isNaN(r)) { cnt++; if (r > 0) up++; } }
    F.x_breadth15 = cnt > 0 ? up / cnt : NaN;
    F.x_gold_ret60 = cret(coin === "XAUT" ? "BTC" : "XAUT", 60);

    // DVOL
    F.dvol = NaN; F.dvol_chg6h = NaN;
    const dv = ctx.dvol && ctx.dvol[coin === "ETH" ? "ETH" : "BTC"];
    if (dv && dv.ts.length) {
      const avail = dv.ts.map(x => x + 3600000);
      const j = asof(avail, tr, null); if (j >= 0) F.dvol = dv.c[j];
      const jb = asof(avail, tr - 6 * 3600000, null);
      F.dvol_chg6h = F.dvol - (jb >= 0 ? dv.c[jb] : NaN);
    }
    // time
    const hour = (t % DAY) / 3600000;
    F.t_hour_sin = Math.sin(2 * Math.PI * hour / 24); F.t_hour_cos = Math.cos(2 * Math.PI * hour / 24);
    F.t_dow = (Math.floor(t / DAY) + 3) % 7;
    F.t_session = hour < 7 ? 0 : hour < 13 ? 1 : hour < 21 ? 2 : 3;
    F.t_macro_to = NaN; F.t_macro_since = NaN;
    const mac = ctx.macro;
    if (mac && mac.length) {
      const j = lowerBound(mac, t);
      F.t_macro_to = Math.min(j < mac.length ? (mac[j] - t) / 60000 : 1440, 1440);
      const jp = upperBound(mac, t) - 1;
      F.t_macro_since = Math.min(jp >= 0 ? (t - mac[jp]) / 60000 : 1440, 1440);
    }
    // news
    F.news_risk30 = NaN; F.news_macro30 = NaN; F.news_coin60 = NaN;
    const nw = ctx.news;
    if (nw && !(nw.first != null && nw.first > tr - 3600000)) {
      const a30 = lowerBound(nw.ts, tr - 1800000), a60 = lowerBound(nw.ts, tr - 3600000), b = upperBound(nw.ts, tr);
      let r = 0, mm = 0, c = 0;
      for (let k = a30; k < b; k++) { if (RE.risk.test(nw.titles[k])) r++; if (RE.macro.test(nw.titles[k])) mm++; }
      for (let k = a60; k < b; k++) if (RE.coin[coin].test(nw.titles[k])) c++;
      F.news_risk30 = r; F.news_macro30 = mm; F.news_coin60 = c;
    }
    return NAMES.map(nm => (F[nm] === undefined ? NaN : F[nm]));
  }

  /* raw book/trades -> snapshot metrics (mirror of snapshot_metrics) */
  function snapshotMetrics(book, trades, snapTs, whaleMinUsd, fundLive, mark, index) {
    const out = { imb10: NaN, imb50: NaN, spread_bps: NaN, bidwall_bps: NaN, askwall_bps: NaN, depth_ratio: NaN,
      depth_notional: NaN, buy_share: NaN, whale_net: NaN, rate_accel: NaN, fund_live: NaN, mark_idx_bps: NaN };
    const bids = book && book.bids, asks = book && book.asks;
    if (bids && bids.length && asks && asks.length) {
      const b0 = +bids[0][0], a0 = +asks[0][0], mid = (b0 + a0) / 2;
      const sideSum = (lv, n) => { let s = 0; for (const x of lv.slice(0, n)) s += +x[1]; return s; };
      let sb = sideSum(bids, 10), sa = sideSum(asks, 10);
      if (sb + sa > 0) out.imb10 = (sb - sa) / (sb + sa);
      sb = sideSum(bids, 50); sa = sideSum(asks, 50);
      if (sb + sa > 0) out.imb50 = (sb - sa) / (sb + sa);
      out.spread_bps = (a0 - b0) / mid * 1e4;
      const wall = lv => { let bp = null, bs = -1; for (const x of lv.slice(0, 50)) { const s = +x[1]; if (s > bs) { bs = s; bp = +x[0]; } } return bp; };
      out.bidwall_bps = (mid - wall(bids)) / mid * 1e4;
      out.askwall_bps = (wall(asks) - mid) / mid * 1e4;
      let nb = 0, na = 0;
      for (const x of bids) { const px = +x[0]; if (px >= mid * 0.995) nb += px * (+x[1]); }
      for (const x of asks) { const px = +x[0]; if (px <= mid * 1.005) na += px * (+x[1]); }
      if (nb > 0 && na > 0) out.depth_ratio = Math.log(nb / na);
      out.depth_notional = nb + na;
    }
    if (trades && trades.length) {
      const tr = trades.slice().sort((a, b) => a[0] - b[0]);
      const tl = +snapTs;
      let vb = 0, vt = 0;
      for (const x of tr) if (x[0] >= tl - 300000) { vt += +x[2]; if (x[3] > 0) vb += +x[2]; }
      if (vt > 0) out.buy_share = vb / vt;
      const notion = tr.map(x => (+x[1]) * (+x[2])).sort((a, b) => a - b);
      const k = Math.floor(0.9 * (notion.length - 1));
      const thr = Math.max(notion[k], +whaleMinUsd);
      let lb = 0, ls = 0;
      for (const x of tr) { const nv = (+x[1]) * (+x[2]); if (nv >= thr) { if (x[3] > 0) lb += nv; else ls += nv; } }
      out.whale_net = lb + ls > 0 ? (lb - ls) / (lb + ls) : 0;
      const span = Math.min((tl - tr[0][0]) / 60000, 5);
      if (span >= 2) {
        let n1 = 0, nall = 0;
        for (const x of tr) { if (x[0] >= tl - 60000) n1++; if (x[0] >= tl - span * 60000) nall++; }
        const rate = nall / span;
        if (rate > 0) out.rate_accel = n1 / rate;
      }
    }
    if (fundLive !== null && fundLive !== undefined) out.fund_live = (+fundLive) * 1e4;
    if (mark != null && index != null && index > 0) out.mark_idx_bps = ((+mark) / (+index) - 1) * 1e4;
    return out;
  }

  /* sinyal.py rule on a minute series (used for the 'Kırılıma yakınlık' bar) */
  function breakout(C) {
    const i = C.length - 1, sh = sharpAt(C, i), rsi = rsiSteps(C, i, 5);
    return { best: sh.best, z15: sh.z15, z30: sh.z30, rsi, s5: sh.s5 };
  }

  return { init, regularize: regularizeExact, compute, snapshotMetrics, breakout, sharpAt, rsiSteps,
    names: () => NAMES, W: () => (SPEC ? SPEC.window_minutes : 3150) };
});
