// Node side of the parity test: reads a fixture written by test_parity.py,
// computes features with js/features.js and writes the results back.
"use strict";
const fs = require("fs");
const path = require("path");
const KF = require(path.join(__dirname, "..", "js", "features.js"));
const spec = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "features.json"), "utf8"));
KF.init(spec);

const fx = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const num = a => a.map(x => (x === null ? NaN : x));
const arr = s => (s ? { ts: s.ts, v: num(s.v) } : null);
const W = spec.window_minutes;
const M = {};
for (const c of fx.coins) {
  const m = fx.M[c];
  M[c] = { T: m.T, O: num(m.O), H: num(m.H), L: num(m.L), C: num(m.C), V: num(m.V), TB: num(m.TB) };
}
const out = { rows: [], regularize: null, snapshot: [] };
for (const smp of fx.samples) {
  const c = smp.coin, idx = smp.idx, a = idx - W + 1;
  const sl = x => x.slice(a, idx + 1);
  const m = { T: sl(M[c].T), O: sl(M[c].O), H: sl(M[c].H), L: sl(M[c].L), C: sl(M[c].C), V: sl(M[c].V), TB: sl(M[c].TB) };
  const cross = {};
  for (const cn of fx.coins) cross[cn] = { C: sl(M[cn].C) };
  const s = fx.series[c];
  const ctx = {
    coin: c, coins: fx.coins, m, cross,
    snaps: s.snaps.map(r => { const o = {}; for (const k of Object.keys(r)) o[k] = r[k] === null ? NaN : r[k]; return o; }),
    tv: s.tv ? { ts: s.tv.ts, buy: num(s.tv.buy), sell: num(s.tv.sell) } : null,
    fund: s.fund ? { ts: s.fund.ts, rate: num(s.fund.rate) } : null,
    oi: arr(s.oi), ls_acct: arr(s.ls_acct), ls_top: arr(s.ls_top),
    aux5: {}, liq: s.liq ? { ts: s.liq.ts, side: num(s.liq.side), usd: num(s.liq.usd), first: s.liq.first } : null,
    dvol: {}, macro: fx.macro, news: fx.news, bigLiqUsd: s.big, snapMaxAgeMs: fx.snapMaxAgeMs
  };
  for (const k of Object.keys(fx.aux5)) ctx.aux5[k] = { ts: fx.aux5[k].ts, c: num(fx.aux5[k].c) };
  for (const k of Object.keys(fx.dvol)) ctx.dvol[k] = { ts: fx.dvol[k].ts, c: num(fx.dvol[k].c) };
  const row = KF.compute(ctx);
  out.rows.push(row.map(x => (Number.isFinite(x) ? x : (Number.isNaN(x) ? null : (x > 0 ? "inf" : "-inf")))));
}
if (fx.regularize) {
  const r = fx.regularize;
  const raw = r.raw.map(x => x.map(v => (v === null ? NaN : v)));
  const g = KF.regularize(raw, r.t_start, r.t_end, r.ffill);
  const enc = a => Array.from(a).map(x => (Number.isNaN(x) ? null : x));
  out.regularize = { O: enc(g.O), H: enc(g.H), L: enc(g.L), C: enc(g.C), V: enc(g.V), TB: enc(g.TB) };
}
for (const sn of fx.snapshots || []) {
  const r = KF.snapshotMetrics(sn.book, sn.trades, sn.ts, sn.whale, sn.fund, sn.mark, sn.index);
  const o = {}; for (const k of Object.keys(r)) o[k] = Number.isNaN(r[k]) ? null : r[k];
  out.snapshot.push(o);
}
fs.writeFileSync(process.argv[3], JSON.stringify(out));
