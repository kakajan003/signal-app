/* Kakacan Signal - inference of exported models + meta layer (browser + Node).
   Mirror of engine/learn/models.py, infer.py. tests/test_infer_parity.py keeps them equal. */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.KI = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  const sig = z => 1 / (1 + Math.exp(-z));
  const logit = p => { const q = Math.min(Math.max(p, 1e-6), 1 - 1e-6); return Math.log(q / (1 - q)); };
  const isNum = v => typeof v === "number" && !Number.isNaN(v);

  function prep(m, x, names) {
    return m.feats.map((f, i) => { const v = x[names.indexOf(f)]; return isNum(v) ? v : m.med[i]; });
  }
  function treeEval(nodes, z) {
    let i = 0;
    while (nodes[i][2] !== -1) { const n = nodes[i]; i = z[n[0]] <= n[1] ? n[2] : n[3]; }
    return nodes[i][4];
  }
  function predictRaw(m, x, names) {
    const z = prep(m, x, names);
    if (m.kind === "logit") { let s = 0; for (let i = 0; i < z.length; i++) s += m.w[i] * ((z[i] - m.mu[i]) / m.sd[i]); return sig(s + m.b); }
    if (m.kind === "tree") return treeEval(m.nodes, z);
    if (m.kind === "gbm") { let raw = m.init; for (const t of m.trees) raw = raw + m.lr * treeEval(t, z); return sig(raw); }
    if (m.kind === "nb") {
      const ll = [0, 1].map(c => {
        let a = Math.log(m.prior[c]), b = 0, d = 0;
        for (let i = 0; i < z.length; i++) { b += Math.log(2 * Math.PI * m.var[c][i]); d += (z[i] - m.theta[c][i]) ** 2 / m.var[c][i]; }
        return a - 0.5 * b - 0.5 * d;
      });
      return sig(Math.min(50, Math.max(-50, ll[1] - ll[0])));
    }
    if (m.kind === "knn") {
      const zs = z.map((v, i) => (v - m.mu[i]) / m.sd[i]);
      const d = m.X.map((p, j) => { let s = 0; for (let i = 0; i < zs.length; i++) { const q = zs[i] - p[i]; s += q * q; } return [s, j]; });
      d.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]));
      let s = 0; for (let k = 0; k < m.k; k++) s += m.y[d[k][1]];
      return s / m.k;
    }
    throw new Error("kind " + m.kind);
  }
  function predict(m, x, names) {
    const p = predictRaw(m, x, names), c = m.cal || { a: 1, b: 0 };
    return sig(c.a * logit(p) + c.b);
  }
  function cond(x, names, f, op, v) {
    const a = x[names.indexOf(f)];
    if (!isNum(a)) return false;
    switch (op) {
      case ">": return a > v; case "<": return a < v; case ">=": return a >= v; case "<=": return a <= v;
      case "==": return a === v; case "abs>=": return Math.abs(a) >= v; case "abs<": return Math.abs(a) < v;
    }
    throw new Error(op);
  }
  /* returns [dir, p_call, detail] */
  function signal(m, x, names) {
    if (m.type === "sharp") {
      const best = x[names.indexOf("sm_best")], rsi = x[names.indexOf("rsi_5m")];
      if (!isNum(best) || Math.abs(best) < 2.5) return [0, null];
      if (m.rsi_filter) {
        if (!isNum(rsi)) return [0, null];
        if (best < 0 && rsi < 15) return [1, m.p];
        if (best > 0 && rsi > 85) return [-1, m.p];
        return [0, null];
      }
      return [best < 0 ? 1 : -1, m.p];
    }
    if (m.type === "model") {
      const p = predict(m.model, x, names);
      if (p >= m.thr) return [1, m.p, p];
      if (p <= 1 - m.thr) return [-1, m.p, p];
      return [0, null, p];
    }
    for (const c of m.conds) if (!cond(x, names, c.f, c.op, c.v)) return [0, null];
    if (m.regime_cond && !cond(x, names, m.regime_cond[0], m.regime_cond[1], m.regime_cond[2])) return [0, null];
    return [m.dir, m.p];
  }
  function activeRegimes(x, names, trendQ) {
    const g = n => x[names.indexOf(n)], out = [];
    const rv = g("rv_ratio"), eg = g("ema_gap_1h"), ses = g("t_session");
    if (isNum(rv)) { if (rv >= 1.25) out.push("vol_hi"); if (rv <= 0.8) out.push("vol_lo"); }
    if (isNum(eg) && trendQ != null) out.push(Math.abs(eg) >= trendQ ? "trend" : "range");
    if (isNum(ses)) out.push(["asia", "europe", "us", "night"][ses | 0]);
    return out;
  }
  function pInRegime(m, regs) {
    let p = m.p;
    for (const r of regs) { const s = (m.p_reg || {})[r]; if (s && s.n >= 30) p = Math.min(p, (s.k + 10) / (s.n + 20)); }
    return p;
  }
  function breakeven(payout) { return 1 / (1 + payout); }
  function meta(models, x, names, cfg, psi, over) {
    over = over || {};
    const be = breakeven(cfg.payout);
    const st = m => over[m.id] || m.status;
    const live = models.filter(m => st(m) === "live"), shadow = models.filter(m => st(m) === "shadow");
    if (!live.length) return { call: "PAS", why: "promosyonu geçmiş model yok", p: null, agree: 0, disagree: 0,
      shadow_fired: shadow.filter(m => signal(m, x, names)[0] !== 0).length };
    const fired = [];
    for (const m of live) { const [d] = signal(m, x, names); if (d !== 0) fired.push([m, d, pInRegime(m, activeRegimes(x, names, m.trend_q))]); }
    if (!fired.length) return { call: "PAS", why: "canlı modeller şu an sinyal vermiyor", p: null, agree: 0, disagree: 0 };
    const up = fired.filter(f => f[1] > 0), dn = fired.filter(f => f[1] < 0);
    if (up.length && dn.length) return { call: "PAS", why: "modeller çelişiyor", p: null, agree: Math.max(up.length, dn.length), disagree: Math.min(up.length, dn.length) };
    const grp = up.length ? up : dn;
    let sw = 0, sp = 0;
    for (const f of grp) { const w = Math.sqrt(Math.max(1, f[0].n || 1)); sw += w; sp += w * f[2]; }
    let p = sp / sw, drift = false;
    if (psi != null && psi > cfg.meta.drift_psi_high) { p = 0.5 + (p - 0.5) * cfg.meta.drift_shrink; drift = true; }
    const ev = p * cfg.payout - (1 - p), d = grp[0][1];
    const base = { p, ev, agree: grp.length, disagree: 0, drift, models: grp.map(f => f[0].id), dir: d };
    if (p < be || ev <= cfg.meta.min_ev) return Object.assign(base, { call: "PAS", why: "beklenen değer eşik altında" });
    return Object.assign(base, { call: d > 0 ? "UP" : "DOWN", why: "" });
  }
  /* feature contributions toward the call ("Neden?" panel) */
  function contributions(m, x, names) {
    const out = {};
    if (m.type === "sharp") return { sm_best: 1, rsi_5m: 1 };
    if (m.type !== "model") { for (const c of m.conds) out[c.f] = (out[c.f] || 0) + 1; return out; }
    const mm = m.model, z = prep(mm, x, names);
    if (mm.kind === "logit") { mm.feats.forEach((f, i) => { out[f] = mm.w[i] * (z[i] - mm.mu[i]) / mm.sd[i]; }); return out; }
    if (mm.kind === "tree" || mm.kind === "gbm") {
      const trees = mm.kind === "gbm" ? mm.trees : [mm.nodes];
      for (const nodes of trees) {
        let i = 0;
        while (nodes[i][2] !== -1) { const n = nodes[i], nx = z[n[0]] <= n[1] ? n[2] : n[3]; const f = mm.feats[n[0]]; out[f] = (out[f] || 0) + (nodes[nx][4] - n[4]); i = nx; }
      }
    }
    return out;
  }
  return { predict, predictRaw, signal, meta, activeRegimes, pInRegime, contributions, breakeven };
});
