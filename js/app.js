/* Kakacan Signal - phone app. Live data -> same features as training (KF) ->
   exported models + meta layer (KI). Skipping (PAS) is the default answer. */
"use strict";
const OWNER = "kakajan003", REPO = "bot_bot";
const RAW = `https://raw.githubusercontent.com/${OWNER}/${REPO}/data/`;
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const nz = a => (a || []).map(v => (v === null ? NaN : v));
const fmt = (x, d = 2) => (x == null || !isFinite(x)) ? "—" : x.toLocaleString("tr-TR", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (x, d = 1) => (x == null || !isFinite(x)) ? "—" : "%" + fmt(x * 100, d);
const hhmm = ms => new Date(ms).toLocaleTimeString("tr-TR", { hour: "2-digit", minute: "2-digit" });
const DEF = { payout: 0.80, minProb: 0, mode: "rolling", blur: 28, coins: {}, hz: {} };
const SET = Object.assign({}, DEF, JSON.parse(localStorage.getItem("kk_set") || "{}"));
const ST = { coin: "BTC", h: 30, cache: {}, src: {}, x: {}, live: {} };

function haptic() { try { $("hap").click(); } catch (e) { } }
async function j(url, ms = 10000, opt) {
  const c = new AbortController(), t = setTimeout(() => c.abort(), ms);
  try { const r = await fetch(url, Object.assign({ signal: c.signal, cache: "no-store" }, opt || {})); if (!r.ok) throw new Error("HTTP " + r.status); return await r.json(); }
  finally { clearTimeout(t); }
}
async function txt(url) { const r = await fetch(url, { cache: "no-store" }); if (!r.ok) throw new Error(r.status); return r.text(); }
const mark = (g, n, ok) => { ST.src[g + ": " + n] = ok; };
const NOWM = () => Math.floor(Date.now() / 60000) * 60000;

/* ---------------- candles (browser) ---------------- */
const FETCH = {
  async binance(s, n) {
    for (const host of ["https://data-api.binance.vision", "https://api.binance.com"]) {
      try {
        let out = [], end = NOWM() - 1;
        for (let p = 0; p < 6 && out.length < n; p++) {
          const d = await j(`${host}/api/v3/klines?symbol=${s}&interval=1m&limit=1000&endTime=${end}`);
          if (!Array.isArray(d) || !d.length) break;
          out = d.map(k => [k[0], +k[1], +k[2], +k[3], +k[4], +k[5], +k[9]]).concat(out); end = d[0][0] - 1;
          if (d.length < 1000) break;
        }
        if (out.length) return out;
      } catch (e) { }
    }
    throw new Error("binance");
  },
  async coinbase(s, n) {
    const out = {}; let end = NOWM() / 1000;
    for (let p = 0; p < Math.ceil(n / 300) && p < 12; p++) {
      const st = end - 300 * 60;
      const d = await j(`https://api.exchange.coinbase.com/products/${s}/candles?granularity=60&start=${st}&end=${end - 60}`);
      if (!Array.isArray(d)) throw new Error("coinbase");
      for (const [t, lo, hi, op, cl, v] of d) out[t * 1000] = [t * 1000, op, hi, lo, cl, v, NaN];
      end = st;
    }
    return Object.values(out).sort((a, b) => a[0] - b[0]);
  },
  async okx(s, n) {
    let out = [], after = "";
    for (let p = 0; p < 24 && out.length < n; p++) {
      const hist = out.length >= 1200;
      const d = await j(`https://www.okx.com/api/v5/market/${hist ? "history-candles" : "candles"}?instId=${s}&bar=1m&limit=${hist ? 100 : 300}${after ? "&after=" + after : ""}`);
      if (!d || d.code !== "0" || !d.data.length) break;
      out = d.data.filter(k => k[8] !== "0").map(k => [+k[0], +k[1], +k[2], +k[3], +k[4], +k[5], NaN]).reverse().concat(out);
      after = d.data[d.data.length - 1][0];
    }
    return out;
  },
  async kraken(s) {
    const d = await j(`https://api.kraken.com/0/public/OHLC?pair=${s}&interval=1`);
    const k = Object.keys(d.result).find(x => x !== "last");
    return d.result[k].map(r => [r[0] * 1000, +r[1], +r[2], +r[3], +r[4], +r[6], NaN]);
  },
  async hyperliquid(s, n) {
    const now = Date.now();
    const d = await j("https://api.hyperliquid.xyz/info", 10000, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ type: "candleSnapshot", req: { coin: s, interval: "1m", startTime: now - n * 60000, endTime: now } }) });
    return d.map(r => [r.t, +r.o, +r.h, +r.l, +r.c, +r.v, NaN]);
  },
  async gate(s) {
    const d = await j(`https://api.gateio.ws/api/v4/spot/candlesticks?currency_pair=${s}&interval=1m&limit=1000`);
    return d.filter(r => String(r[7]) !== "false").map(r => [r[0] * 1000, +r[5], +r[3], +r[4], +r[2], +r[6], NaN]);
  }
};
const BOOK = {
  async binance(s) { const d = await j(`https://data-api.binance.vision/api/v3/depth?symbol=${s}&limit=100`); const t = await j(`https://data-api.binance.vision/api/v3/trades?symbol=${s}&limit=1000`);
    return [{ bids: d.bids, asks: d.asks }, t.map(x => [x.time, +x.price, +x.qty, x.isBuyerMaker ? -1 : 1])]; },
  async okx(s) { const d = await j(`https://www.okx.com/api/v5/market/books?instId=${s}&sz=100`); const t = await j(`https://www.okx.com/api/v5/market/trades?instId=${s}&limit=500`);
    return [{ bids: d.data[0].bids, asks: d.data[0].asks }, t.data.map(x => [+x.ts, +x.px, +x.sz, x.side === "buy" ? 1 : -1])]; },
  async coinbase(s) { const d = await j(`https://api.exchange.coinbase.com/products/${s}/book?level=2`); const t = await j(`https://api.exchange.coinbase.com/products/${s}/trades?limit=1000`);
    return [{ bids: d.bids, asks: d.asks }, t.map(x => [Date.parse(x.time), +x.price, +x.size, x.side === "buy" ? -1 : 1])]; }
};
function venuesFor(coin) {
  const sp = ST.srcs.coins[coin], can = ((ST.health || {}).canonical || {})[coin];
  const list = (can ? [can] : []).concat(sp.c1, sp.c1_browser_extra || []);
  const seen = new Set();
  return list.filter(([v, s]) => FETCH[v] && !seen.has(v) && seen.add(v));
}
async function getCandles(coin, n) {
  const key = coin + ":" + n, c = ST.cache[key];
  if (c && Date.now() - c.at < 45000) return c;
  for (const [v, s] of venuesFor(coin)) {
    try {
      const raw = (await FETCH[v](s, n)).filter(r => r[0] < NOWM() && isFinite(r[4]));
      const m = new Map(); for (const r of raw) m.set(r[0], r);
      const rows = [...m.values()].sort((a, b) => a[0] - b[0]);
      if (rows.length < Math.min(n, 300)) throw new Error("az");
      mark("Mum", v, true);
      const can = ((ST.health || {}).canonical || {})[coin];
      return ST.cache[key] = { at: Date.now(), rows, src: v, canonical: can ? can[0] === v : null, sym: s };
    } catch (e) { mark("Mum", v, false); }
  }
  throw new Error("mum yok");
}
async function liveSnap(coin, venue) {
  const sp = ST.srcs.coins[coin];
  const order = [venue, "binance", "okx", "coinbase"].filter((v, i, a) => BOOK[v] && a.indexOf(v) === i);
  for (const v of order) {
    const sym = (sp.c1.concat(sp.c1_browser_extra || []).find(x => x[0] === v) || [])[1];
    if (!sym) continue;
    try { const [b, t] = await BOOK[v](sym); mark("Defter", v, true); return { book: b, trades: t, venue: v }; } catch (e) { mark("Defter", v, false); }
  }
  return null;
}

/* ---------------- features ---------------- */
function series(coin) {
  const s = ((ST.latest || {}).series || {})[coin] || {};
  const pair = (a, k) => a ? { ts: a[0], [k]: nz(a[1]) } : null;
  const aux = {};
  for (const [k, v] of Object.entries(Object.assign({}, (ST.latest || {}).aux5 || {}, s.aux5 || {}))) aux[k] = { ts: v[0], c: nz(v[1]) };
  const dv = {}; for (const [k, v] of Object.entries((ST.latest || {}).dvol || {})) dv[k] = { ts: v[0], c: nz(v[1]) };
  return {
    snaps: (s.snaps || []).map(r => { const o = {}; for (const k in r) o[k] = r[k] === null ? NaN : r[k]; return o; }),
    tv: s.tv ? { ts: s.tv[0], buy: nz(s.tv[1]), sell: nz(s.tv[2]) } : null,
    fund: s.fund ? { ts: s.fund[0], rate: nz(s.fund[1]) } : null,
    oi: pair(s.oi, "v"), ls_acct: pair(s.ls_acct, "v"), ls_top: pair(s.ls_top, "v"),
    liq: s.liq ? { ts: s.liq.ts, side: nz(s.liq.side), usd: nz(s.liq.usd), first: s.liq.first } : null,
    aux5: aux, dvol: dv, macro: (ST.latest || {}).macro || [], news: (ST.latest || {}).news || null
  };
}
async function featuresFor(coin) {
  const W = KF.W();
  const c = await getCandles(coin, W + 60);
  if (c.rows.length < W + 31) return { ok: false, why: `yetersiz mum (${c.rows.length}/${W + 31}) – ${c.src}`, src: c.src };
  const lastT = c.rows[c.rows.length - 1][0];
  const reg = KF.regularize(c.rows, null, lastT, ST.cfg.data.ffill_max_min);
  const sl = a => Array.from(a).slice(-W);
  const m = { T: reg.T.slice(-W), O: sl(reg.O), H: sl(reg.H), L: sl(reg.L), C: sl(reg.C), V: sl(reg.V), TB: sl(reg.TB) };
  const cross = {};
  await Promise.all(ST.cfg.coins.map(async cn => {
    try {
      const r = cn === coin ? c : await getCandles(cn, 320);
      const g = KF.regularize(r.rows.filter(x => x[0] <= lastT), lastT - 319 * 60000, lastT, 30);
      cross[cn] = { C: Array.from(g.C) };
    } catch (e) { }
  }));
  const se = series(coin);
  const sp = ST.srcs.coins[coin];
  const ls = await liveSnap(coin, c.src);
  if (ls) {
    const last = se.snaps[se.snaps.length - 1] || {};
    const fresh = last.ts && Date.now() - last.ts < 900000;
    const snap = KF.snapshotMetrics(ls.book, ls.trades, Date.now(), sp.whale_min_usd || 10000, null, null, null);
    snap.ts = Date.now();
    if (fresh) { snap.fund_live = last.fund_live; snap.mark_idx_bps = last.mark_idx_bps; }
    se.snaps.push(snap);
  }
  const ctx = Object.assign({ coin, coins: ST.cfg.coins, m, cross, tref: Date.now(), bigLiqUsd: sp.big_liq_usd, snapMaxAgeMs: ST.cfg.data.snap_max_age_min * 60000 }, se);
  const x = KF.compute(ctx);
  return { ok: true, x, price: m.C[m.C.length - 1], t: lastT + 60000, src: c.src, canonical: c.canonical, C: m.C, rows: c.rows, book: ls && ls.venue };
}
function callFor(coin, h, f) {
  const models = ((ST.models || {}).models || []).filter(m => m.coin === coin && m.h === h);
  const over = {}; for (const [k, v] of Object.entries(((ST.status || {}).models) || {})) if (v.demoted) over[k] = "shadow";
  const cfg = Object.assign({}, ST.cfg, { payout: SET.payout });
  const psi = (((ST.drift || {}).coins || {})[coin] || {}).psi;
  const r = KI.meta(models, f.x, KF.names(), cfg, psi, over);
  if (r.call !== "PAS" && f.canonical === false) { r.warn = "Fiyat kaynağı eğitimdekinden farklı (" + f.src + "): dikkat."; }
  if (r.call !== "PAS" && SET.minProb && r.p < SET.minProb) { r.why = `güven ${pct(r.p)} < ayar ${pct(SET.minProb)}`; r.call = "PAS"; }
  r.nModels = models.length;
  return r;
}
function sampleText(coin, h) {
  const tr = ((ST.track || {}).meta || {})[`${coin}-${h}`];
  const models = ((ST.models || {}).models || []).filter(m => m.coin === coin && m.h === h);
  if (!models.length) {
    const inf = (((ST.report || {}).combos) || {})[`${coin}-${h}`];
    const best = ((((ST.report || {}).best) || {})[`${coin}-${h}`] || [])[0];
    const n = best ? best.n : 0;
    return `Henüz yeterli veri yok (${Math.min(n, ST.cfg.promotion.min_signals)}/${ST.cfg.promotion.min_signals} sinyal)` + (inf && inf.reason ? ` · ${inf.reason}` : "");
  }
  return tr && tr.n ? `Canlı kayıt: ${tr.k}/${tr.n} (${pct(tr.hit)})` : `${models.length} model (canlı/gölge), canlı kayıt henüz yok`;
}

/* ---------------- Genel ---------------- */
const LAB = () => Object.fromEntries(ST.spec.features.map(f => [f.name, f]));
function fv(name, v) {
  const f = LAB()[name]; if (!f || v == null || !isFinite(v)) return "—";
  return f.fmt === "pct" ? pct(v, 2) : f.fmt === "pct0" ? pct(v, 0) : f.fmt === "sign" ? (v > 0 ? "yukarı" : v < 0 ? "aşağı" : "nötr") : f.fmt === "flag" ? (v ? "var" : "yok") : fmt(v, f.fmt === "n0" ? 0 : f.fmt === "n1" ? 1 : 2);
}
function why(coin, f, r) {
  const names = KF.names(), L = LAB();
  if (r.models && r.models.length) {
    const all = {};
    for (const id of r.models) { const m = ST.models.models.find(z => z.id === id); const c = KI.contributions(m, f.x, names); for (const k in c) all[k] = (all[k] || 0) + c[k] * (r.dir || 1); }
    const top = Object.entries(all).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 5);
    return top.map(([k, v]) => `<div class="li"><span>${esc(L[k] ? L[k].tr : k)}</span><span class="${v > 0 ? "UP" : "DOWN"} num">${fv(k, f.x[names.indexOf(k)])} ${v > 0 ? "↑" : "↓"}</span></div>`).join("");
  }
  const fs = (((ST.fstats || {}).coins) || {})[coin] || {};
  const z = [];
  names.forEach((n, i) => { const s = fs[n], v = f.x[i]; if (s && s.sd > 0 && isFinite(v) && !n.startsWith("t_")) z.push([n, (v - s.mean) / s.sd, v]); });
  z.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  if (!z.length) return "Özellik istatistikleri ilk eğitimden sonra gelir.";
  return `<div class="tiny">Model yok; şu an normalden en çok sapan göstergeler (tahmin değildir):</div>` +
    z.slice(0, 5).map(([n, zz, v]) => `<div class="li"><span>${esc(L[n].tr)}</span><span class="num">${fv(n, v)} · ${zz > 0 ? "+" : ""}${fmt(zz, 1)} sd</span></div>`).join("");
}
async function renderGenel() {
  const coin = ST.coin, h = ST.h;
  $("g-title").textContent = `${coin} · ${h >= 60 ? h / 60 + " saat" : h + " dk"}`;
  $("g-call").className = "call PAS pulse"; $("g-call").textContent = "…";
  try {
    const f = await featuresFor(coin); ST.x[coin] = f;
    if (!f.ok) throw new Error(f.why);
    const r = callFor(coin, h, f);
    $("g-call").className = "call " + r.call; $("g-call").textContent = r.call === "UP" ? "YUKARI" : r.call === "DOWN" ? "AŞAĞI" : "PAS";
    $("g-sub").innerHTML = (r.call === "PAS" ? `<b>PAS</b>: ${esc(r.why)}.<br>` : `Olasılık <b>${pct(r.p)}</b> (görünmeyen veride ölçülmüş) · EV ${fmt(r.ev, 2)} · ${r.agree} model aynı yönde, ${r.disagree} karşı.${r.drift ? " Veri kayması: güven düşürüldü." : ""}<br>`)
      + (r.warn ? `<span style="color:var(--warn)">${esc(r.warn)}</span><br>` : "")
      + `<span class="tiny">${esc(sampleText(coin, h))} · fiyat ${fmt(f.price, f.price > 1000 ? 0 : 2)} · ${f.src}${f.canonical === false ? " (eğitim kaynağı değil)" : ""} · son mum ${hhmm(f.t)}${r.shadow_fired ? ` · gölgede ${r.shadow_fired} model sinyal verdi (gösterilmez)` : ""}</span>`;
    logLocal(coin, h, r, f);
    $("g-why").innerHTML = why(coin, f, r);
    const b = KF.breakout(f.C), ratio = Math.min(Math.abs(b.best) / 2.5, 1), up = b.best > 0;
    $("g-bar").style.width = ratio * 100 + "%";
    $("g-bar").style.background = ratio >= 1 ? (up ? "var(--dn)" : "var(--up)") : ratio >= .7 ? "var(--warn)" : "linear-gradient(90deg,#6f7cff,#4fd1ff)";
    const fire = Math.abs(b.best) >= 2.5 && ((b.best < 0 && b.rsi < 15) || (b.best > 0 && b.rsi > 85));
    const sm = (((ST.track || {}).sharp) || {})["sharp_rev:" + coin], bt = ((((ST.report || {}).extras || {}).sharp_backtest || {})[coin] || {})["30"];
    $("g-brk").innerHTML = `Eşiğin <b>%${Math.round(ratio * 100)}</b>'i · ${fmt(Math.abs(b.best), 1)}σ ${up ? "yukarı" : "aşağı"} · RSI ${fmt(b.rsi, 0)}`
      + (fire ? `<div class="chip ${b.best < 0 ? "ok" : "no"}">Bot kuralı sağlandı: 30 dk ${b.best < 0 ? "LONG" : "SHORT"}</div>` : "")
      + `<div class="tiny">Kural kaydı: geçmiş test ${bt && bt.n ? `${bt.k}/${bt.n} (${pct(bt.hit)})` : "—"} · canlı ${sm && sm.n ? `${sm.k}/${sm.n} (${pct(sm.hit)})` : "henüz yok"}</div>`;
    const N = KF.names(), g = k => f.x[N.indexOf(k)];
    const rows = [["Fiyat", fmt(f.price, f.price > 1000 ? 0 : 2)], ["Defter dengesizliği (10)", fv("ob_imb10", g("ob_imb10"))], ["Fonlama", fv("fund_live", g("fund_live")) + " bp"],
      ["Açık pozisyon 1 sa", fv("oi_chg60", g("oi_chg60"))], ["Long/short likidasyon 15 dk", `${fv("liq_long15", g("liq_long15"))} / ${fv("liq_short15", g("liq_short15"))}`],
      ["Riskli haber (30 dk)", fv("news_risk30", g("news_risk30"))], ["Sonraki makro olay", isFinite(g("t_macro_to")) && g("t_macro_to") < 1440 ? fmt(g("t_macro_to") / 60, 1) + " saat" : "24 saatte yok"],
      ["Oynaklık oranı", fv("rv_ratio", g("rv_ratio"))]];
    $("g-mkt").innerHTML = rows.map(([a, b2]) => `<div class="li"><span>${a}</span><span class="num">${b2}</span></div>`).join("");
    const ew = (((ST.ew || {}).coins) || {})[coin];
    if (ew && ew.ok && ew.model) {
      const p = KI.predict(ew.model, f.x, N), t5 = ew.table[1];
      $("g-ew").innerHTML = `Önümüzdeki 15 dk'da ≥2,5σ hareket başlama olasılığı: <b>${pct(p)}</b> (taban ${pct(ew.base_rate)}). Geçmişte en yüksek %5 skorda isabet ${pct(t5.precision)}, olayların ${pct(t5.recall, 0)}'i yakalandı. Yön söylemez.`;
    } else $("g-ew").textContent = "Model henüz yok (ilk eğitimden sonra).";
  } catch (e) {
    $("g-call").className = "call PAS"; $("g-call").textContent = "—";
    $("g-sub").textContent = "Veri alınamadı: " + e.message + ". VPN'i değiştirip Yenile'ye bas.";
  }
  renderSources();
}
function renderSources() {
  const h = ST.health || {};
  const chips = Object.entries(ST.src).map(([k, ok]) => `<span class="chip ${ok ? "ok" : "no"}">${ok ? "✓" : "✗"} ${esc(k)}</span>`).join("");
  const srv = ST.latest ? `<div style="margin-top:6px">Sunucu: son toplama ${hhmm(ST.latest.t)} (${Math.round((Date.now() - ST.latest.t) / 60000)} dk önce)${Object.keys(ST.latest.errors || {}).length ? `, ${Object.keys(ST.latest.errors).length} coinde kaynak hatası` : ""}</div>` : "<div>Sunucu verisi yok (kurulum bitmemiş olabilir)</div>";
  const can = h.canonical ? `<div>Eğitim kaynakları: ${Object.entries(h.canonical).map(([c, v]) => c + "→" + v[0]).join(", ")}</div>` : "";
  $("g-src").innerHTML = chips + srv + can;
}

/* ---------------- Event Futures ---------------- */
async function renderEF() {
  const H = ST.cfg.event_horizons_min.filter(h => SET.hz[h] !== false), coins = ST.cfg.coins.filter(c => SET.coins[c] !== false);
  const be = KI.breakeven(SET.payout);
  $("e-note").innerHTML = `Ödeme %${Math.round(SET.payout * 100)} → başa baş <b>${pct(be)}</b>. Sadece promosyonu geçmiş modeller çağrı verir; gerisi PAS. ${SET.mode === "rolling" ? "Süre giriş anından sayılır." : "Pencereler saat başına hizalı (:00, :10, :30)."}`;
  const g = $("e-grid");
  g.innerHTML = `<div></div>` + H.map(h => `<div class="tiny" style="text-align:center">${h} dk</div>`).join("") + coins.map(c => `<b>${c}</b>` + H.map(h => `<div class="cell" id="ef-${c}-${h}"><span class="tiny pulse">…</span></div>`).join("")).join("");
  const alerts = [];
  for (const c of coins) {
    let f = ST.x[c];
    try { if (!f || Date.now() - (f.at || 0) > 60000) { f = await featuresFor(c); f.at = Date.now(); ST.x[c] = f; } } catch (e) { f = { ok: false, why: e.message }; }
    for (const h of H) {
      const el = $(`ef-${c}-${h}`); if (!el) continue;
      if (!f.ok) { el.innerHTML = `<b class="PAS">PAS</b><span class="tiny">veri yok</span>`; continue; }
      const r = callFor(c, h, f);
      const lbl = r.call === "UP" ? "YUKARI" : r.call === "DOWN" ? "AŞAĞI" : "PAS";
      el.innerHTML = `<b class="${r.call}">${lbl}</b><span class="tiny num">${r.call === "PAS" ? esc(r.why.split(" ").slice(0, 3).join(" ")) : pct(r.p, 0) + " · EV " + fmt(r.ev, 2)}</span>`;
      if (r.call !== "PAS") { logLocal(c, h, r, f); if (r.p >= 0.62) alerts.push(`Yüksek olasılıklı kurulum: ${c} ${h} dk ${lbl} ${pct(r.p)}`); }
    }
    const b = KF.breakout(f.ok ? f.C : [1]);
    if (f.ok && Math.abs(b.best) >= 2.5 && ((b.best < 0 && b.rsi < 15) || (b.best > 0 && b.rsi > 85))) alerts.push(`Sert hareket tersine dönüş kuralı: ${c} 30 dk ${b.best < 0 ? "LONG" : "SHORT"} (${fmt(b.best, 1)}σ)`);
  }
  $("e-alerts").innerHTML = (alerts.length ? alerts.map(a => `<div class="li"><span>${esc(a)}</span></div>`).join("") : "Şu an kurulum yok.")
    + `<div class="tiny" style="margin-top:6px">Telegram bildirimi açılırsa (config.json) GitHub Actions gönderir; 5–15 dk gecikebilir.</div>`;
  const tm = (ST.track || {}).meta || {};
  const rows = Object.entries(tm).filter(([k]) => H.includes(+k.split("-")[1]));
  $("e-track").innerHTML = rows.length ? rows.map(([k, s]) => `<div class="li"><span>${k} dk</span><span class="num">${s.k}/${s.n} · ${pct(s.hit)} · [${pct(s.lo, 0)}–${pct(s.hi, 0)}] · ${s.pnl >= 0 ? "+" : ""}${fmt(s.pnl, 1)} birim</span></div>`).join("")
    : `<div class="small">Henüz canlı çağrı yok. Modeller önce walk-forward + çoklu test + hold-out + 7 gün gölge testini geçmeli.</div>`;
  const cal = ((ST.cal || {}).meta || []).filter(b => b.n);
  $("e-cal").innerHTML = cal.length ? cal.map(b => `<div class="li"><span>Tahmin ~${pct(b.p, 0)}</span><span class="num">gerçekleşen ${pct(b.hit, 0)} (n=${b.n})</span></div>`).join("") : "Kalibrasyon için canlı çağrı birikmesi gerekiyor.";
}
function tickClock() {
  const now = Date.now(), H = ST.cfg ? ST.cfg.event_horizons_min : [10, 30, 60];
  $("e-clock").textContent = H.map(h => { const ms = h * 60000, close = SET.mode === "rolling" ? now + ms : Math.ceil(now / ms) * ms; const left = Math.max(0, close - now);
    return `${h}dk→${hhmm(close)} (${Math.floor(left / 60000)}:${String(Math.floor(left / 1000) % 60).padStart(2, "0")})`; }).join("  ");
  $("g-time").textContent = new Date().toLocaleTimeString("tr-TR");
}

/* ---------------- Kayıt ---------------- */
function logLocal(coin, h, r, f) {
  if (r.call === "PAS") return;
  const L = JSON.parse(localStorage.getItem("kk_log") || "[]"), id = `${coin}-${h}-${Math.floor(f.t / 60000)}`;
  if (L.some(x => x.id === id)) return;
  L.push({ id, coin, h, call: r.call, p: r.p, price: f.price, t: f.t }); localStorage.setItem("kk_log", JSON.stringify(L.slice(-300)));
}
function resolveLocal() {
  const L = JSON.parse(localStorage.getItem("kk_log") || "[]");
  for (const x of L) {
    if (x.hit !== undefined || Date.now() < x.t + x.h * 60000 + 60000) continue;
    const c = Object.values(ST.cache).find(v => v.rows && v.rows.length && v.rows[0][0] <= x.t + x.h * 60000 - 60000 && ST.cache[x.coin + ":" + (KF.W() + 60)] === v);
    if (!c) continue;
    const row = c.rows.find(r => r[0] === x.t + x.h * 60000 - 60000);
    if (row) x.hit = row[4] === x.price ? null : ((row[4] > x.price) === (x.call === "UP"));
  }
  localStorage.setItem("kk_log", JSON.stringify(L));
  return L;
}
async function renderLog() {
  const rec = ((ST.track || {}).recent || []).slice().reverse().slice(0, 40);
  $("l-recent").innerHTML = rec.length ? rec.map(r => `<div class="li"><span>${hhmm(r.t)} ${r.coin} ${r.h}dk ${r.dir > 0 ? "↑" : "↓"} <span class="tiny">${esc(r.status)}</span></span><span class="${r.hit === null ? "PAS" : r.hit ? "UP" : "DOWN"}">${r.hit === null ? "berabere" : r.hit ? "doğru" : "yanlış"}</span></div>`).join("") : "Sunucuda henüz sonuçlanan çağrı yok.";
  const L = resolveLocal().slice().reverse().slice(0, 40);
  $("l-local").innerHTML = L.length ? L.map(x => `<div class="li"><span>${hhmm(x.t)} ${x.coin} ${x.h}dk ${x.call === "UP" ? "YUKARI" : "AŞAĞI"} ${pct(x.p, 0)}</span><span>${x.hit === undefined ? "bekliyor" : x.hit === null ? "berabere" : x.hit ? "doğru" : "yanlış"}</span></div>`).join("") : "Bu telefonda henüz çağrı gösterilmedi.";
  const md = ST.rapor || "Rapor ilk günlük eğitimden sonra gelir.";
  $("l-report").innerHTML = md.split("\n").map(l => l.startsWith("# ") ? `<h1>${esc(l.slice(2))}</h1>` : l.startsWith("## ") ? `<h2>${esc(l.slice(3))}</h2>` : l.startsWith("- ") || l.startsWith("  ") ? `<li>${esc(l.replace(/^\s*-?\s*/, "")).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>")}</li>` : l.trim() ? `<p>${esc(l).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>")}</p>` : "").join("");
}

/* ---------------- Ayarlar ---------------- */
function renderSet() {
  const be = KI.breakeven(SET.payout);
  $("s-form").innerHTML = `<div class="li"><span>Ödeme oranı (%)</span><input id="s-pay" type="number" min="50" max="100" value="${Math.round(SET.payout * 100)}" style="width:90px"></div>
  <div class="li"><span>Başa baş isabet</span><b class="num">${pct(be)}</b></div>
  <div class="li"><span>En düşük güven (0 = kapalı)</span><input id="s-min" type="number" min="0" max="90" value="${Math.round(SET.minProb * 100)}" style="width:90px"></div>
  <div class="li"><span>Pencere</span><select id="s-mode"><option value="rolling"${SET.mode === "rolling" ? " selected" : ""}>Giriş anından</option><option value="aligned"${SET.mode === "aligned" ? " selected" : ""}>Saate hizalı</option></select></div>
  <div class="li"><span>Cam yoğunluğu</span><input id="s-blur" type="range" min="8" max="40" value="${SET.blur}"></div>
  <div class="lbl" style="margin-top:10px">Coinler</div><div class="pills">${ST.cfg.coins.map(c => `<button class="pill ${SET.coins[c] !== false ? "on" : ""}" data-c="${c}">${c}</button>`).join("")}</div>
  <div class="lbl">Event Futures süreleri</div><div class="pills">${ST.cfg.event_horizons_min.map(h => `<button class="pill ${SET.hz[h] !== false ? "on" : ""}" data-hz="${h}">${h} dk</button>`).join("")}</div>
  <div class="tiny">Ayarlar bu telefonda saklanır. Dil: Türkçe.</div>`;
  const save = () => { localStorage.setItem("kk_set", JSON.stringify(SET)); document.documentElement.style.setProperty("--blur", SET.blur + "px"); };
  $("s-pay").onchange = e => { SET.payout = Math.min(1, Math.max(0.5, +e.target.value / 100)); save(); renderSet(); };
  $("s-min").onchange = e => { SET.minProb = Math.max(0, +e.target.value / 100); save(); };
  $("s-mode").onchange = e => { SET.mode = e.target.value; save(); };
  $("s-blur").oninput = e => { SET.blur = +e.target.value; save(); };
  document.querySelectorAll("[data-c]").forEach(b => b.onclick = () => { haptic(); SET.coins[b.dataset.c] = SET.coins[b.dataset.c] === false; save(); renderSet(); });
  document.querySelectorAll("[data-hz]").forEach(b => b.onclick = () => { haptic(); SET.hz[b.dataset.hz] = SET.hz[b.dataset.hz] === false; save(); renderSet(); });
}
async function probePhone() {
  const out = [], sp = ST.srcs.coins.BTC;
  for (const [v, s] of sp.c1.concat(sp.c1_browser_extra || [])) {
    if (!FETCH[v]) continue;
    const t0 = performance.now();
    try { const r = await FETCH[v](s, 10); out.push(`<span class="chip ok">✓ ${v} ${Math.round(performance.now() - t0)} ms (${r.length})</span>`); }
    catch (e) { out.push(`<span class="chip no">✗ ${v} (${esc(e.message)})</span>`); }
    $("s-probe-out").innerHTML = out.join("");
  }
  for (const [n, u] of [["sunucu verisi", RAW + "live/latest.json"], ["Deribit", "https://www.deribit.com/api/v2/public/get_index_price?index_name=btc_usd"], ["haber", "https://min-api.cryptocompare.com/data/v2/news/?lang=EN"]]) {
    try { await j(u); out.push(`<span class="chip ok">✓ ${n}</span>`); } catch (e) { out.push(`<span class="chip no">✗ ${n}</span>`); }
  }
  $("s-probe-out").innerHTML = out.join("") + `<div>✗ olanlar VPN ülkesi ya da tarayıcı (CORS) yüzünden kapalı olabilir; uygulama sıradakine geçer.</div>`;
}

/* ---------------- boot ---------------- */
async function loadAll() {
  const own = async (p, d) => { try { return await j(p + "?v=" + Date.now()); } catch (e) { return d; } };
  const raw = async (p, d) => { try { const r = await j(RAW + p + "?v=" + Math.floor(Date.now() / 60000)); mark("Sunucu", p.replace("live/", ""), true); return r; } catch (e) { mark("Sunucu", p.replace("live/", ""), false); return d; } };
  [ST.spec, ST.cfg, ST.srcs] = await Promise.all([own("features.json"), own("config.json"), own("sources.json")]);
  KF.init(ST.spec);
  if (!localStorage.getItem("kk_set")) SET.payout = ST.cfg.payout;
  [ST.models, ST.fstats, ST.ew, ST.report, ST.health, ST.drift, ST.cal, ST.latest, ST.track, ST.status] = await Promise.all([
    own("models/live.json", { models: [] }), own("models/feature_stats.json", {}), own("models/early_warning.json", {}), own("stats/report.json", {}),
    own("stats/source_health.json", {}), own("stats/drift.json", {}), own("stats/calibration.json", {}),
    raw("live/latest.json", null), raw("live/track.json", {}), raw("live/status.json", {})]);
  try { ST.rapor = await txt("stats/rapor.md?v=" + Date.now()); } catch (e) { ST.rapor = null; }
}
function pills() {
  $("g-coins").innerHTML = ST.cfg.coins.filter(c => SET.coins[c] !== false).map(c => `<button class="pill ${c === ST.coin ? "on" : ""}" data-coin="${c}">${c}</button>`).join("");
  $("g-h").innerHTML = ST.cfg.horizons_min.map(h => `<button class="pill ${h === ST.h ? "on" : ""}" data-h="${h}">${h >= 60 ? h / 60 + " sa" : h + " dk"}</button>`).join("");
  document.querySelectorAll("[data-coin]").forEach(b => b.onclick = () => { haptic(); ST.coin = b.dataset.coin; pills(); renderGenel(); });
  document.querySelectorAll("[data-h]").forEach(b => b.onclick = () => { haptic(); ST.h = +b.dataset.h; pills(); renderGenel(); });
}
let PAGE = "genel";
function show(p) {
  PAGE = p; document.querySelectorAll(".page").forEach(s => s.classList.toggle("on", s.id === "p-" + p));
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("on", t.dataset.p === p));
  ({ genel: renderGenel, ef: renderEF, log: renderLog, set: renderSet })[p]();
}
document.querySelectorAll(".tab").forEach(t => t.onclick = () => { haptic(); show(t.dataset.p); });
$("g-refresh").onclick = () => { haptic(); ST.cache = {}; renderGenel(); };
$("s-probe").onclick = () => { haptic(); probePhone(); };
(async () => {
  document.documentElement.style.setProperty("--blur", SET.blur + "px");
  try { await loadAll(); } catch (e) { $("g-sub").textContent = "Uygulama dosyaları yüklenemedi: " + e.message; return; }
  pills(); show("genel"); setInterval(tickClock, 1000); tickClock();
  setInterval(async () => { if (document.hidden) return; await loadAll(); if (PAGE === "genel" || PAGE === "ef") show(PAGE); }, 90000);
  if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => { });
})();
