"""Daily report: machine JSON for the app + a short Turkish summary."""
import time

from . import features as FT

TYPE_TR = {"single": "tek koşul", "pair": "ikili koşul", "triple": "üçlü koşul", "regime": "rejime bağlı",
           "model": "küçük model", "sharp": "sert hareket kuralı"}


def pct(x, d=1):
    return "—" if x is None else f"%{100 * x:.{d}f}".replace(".", ",")


def describe_def(d):
    t = d["type"]
    if t == "model":
        return f"{d['family']} modeli, eşik {d['thr']}"
    if t == "sharp":
        return "bot kuralı (sert hareket tersine)" + (" + RSI filtresi" if d.get("rsi_filter") else " (filtresiz)")
    lab = {f["name"]: f["tr"] for f in FT.FEAT["features"]}
    parts = []
    for c in d["conds"]:
        q = int(round(c["q"] * 100))
        parts.append(f"{lab.get(c['f'], c['f'])} {'üst %' + str(100 - q) if c['side'] == 'hi' else 'alt %' + str(q)}")
    s = " VE ".join(parts) + " → " + ("YUKARI" if d["dir"] > 0 else "AŞAĞI")
    if d.get("regime"):
        s += f" (sadece {d['regime']})"
    return s


def build(rep, extras, cfg, now_ms):
    be = rep["be"]
    lines = []
    day = time.strftime("%d.%m.%Y", time.gmtime(now_ms / 1000))
    lines.append(f"# Kakacan Signal günlük rapor — {day}")
    lines.append("")
    lines.append(f"Ödeme oranı %{cfg['payout'] * 100:.0f} → başa baş isabet {pct(be)}. "
                 f"Canlıya çıkmak için görünmeyen veride en az {pct(be + cfg['promotion']['edge_points'])} isabet, "
                 f"{cfg['promotion']['min_signals']} sinyal, güven alt sınırı başa başın üstünde ve çoklu test düzeltmesi gerekir.")
    lines.append("")
    lines.append(f"- Bugün test edilen aday: **{rep['tested']:,}**".replace(",", "."))
    bt = ", ".join(f"{TYPE_TR.get(k, k)} {v:,}".replace(",", ".") for k, v in sorted(rep["by_type"].items()))
    lines.append(f"  ({bt})")
    pl = rep.get("placebo", {})
    lines.append(f"- Kaba filtreyi geçen: {rep['cheap_filter']} · walk-forward + FDR geçen: **{rep['wf_fdr_pass']}**")
    lines.append(f"- Şans kontrolü (etiketler kaydırılınca tek koşullu kurallar): gerçek veride {pl.get('real_pass', 0)}, "
                 f"karıştırılmış veride {pl.get('placebo_pass', 0)} kural kaba filtreyi geçti. "
                 + ("İkisi yakınsa bulunanların çoğu şanstır." if pl.get('real_pass', 0) <= 2 * max(1, pl.get('placebo_pass', 0)) else
                    "Gerçek veride belirgin şekilde fazla: incelemeye değer."))
    td = rep["today"]
    lines.append(f"- Hold-out testi: {td['holdout_tested']} aday, geçen {td['holdout_passed']} → gölge moda alındı")
    lines.append(f"- Canlıya terfi: {td['promoted']} · emekli/düşürülen: {td['retired']}")
    lines.append(f"- Canlı model: **{len(rep['live_models'])}** · gölgede bekleyen: {len(rep['shadow_models'])}")
    if not rep["live_models"]:
        lines.append("")
        lines.append("**Henüz hiçbir model dürüst testleri geçmedi. Uygulama bu yüzden 'PAS' gösterir.** "
                     "Bu bir hata değil: başa başı güvenle geçen bir kural bulunana kadar tahmin göstermemek doğru davranış.")
    lines.append("")
    lines.append("## Coin × süre durumu")
    for key, inf in sorted(rep["combos"].items(), key=lambda kv: (kv[0].split("-")[0], int(kv[0].split("-")[1]))):
        if inf.get("reason"):
            lines.append(f"- {key} dk: {inf['reason']} ({inf.get('rows', 0)} satır)")
            continue
        best = (rep["best"].get(key) or [None])[0]
        if best:
            lines.append(f"- {key} dk: {inf.get('candidates', 0)} aday. En iyi: {describe_def(best['def'])} — "
                         f"{best['k']}/{best['n']} ({pct(best['hit'])}), p={best['p']:.2g}"
                         + ("" if best.get("fdr") else " · çoklu testi geçmedi"))
    sb = extras.get("sharp_backtest", {})
    if sb:
        lines.append("")
        lines.append("## Sert hareket kuralı (sinyal.py, her dakika, 30 dk)")
        for coin, r in sb.items():
            x = r.get("30", {})
            if x.get("n"):
                lines.append(f"- {coin}: {x['k']}/{x['n']} = {pct(x['hit'])} (güven aralığı {pct(x['lo'])}–{pct(x['hi'])})")
    ew = extras.get("early_warning", {}).get("coins", {})
    if ew:
        lines.append("")
        lines.append("## Sert hareket erken uyarısı (yön değil, olasılık)")
        for coin, r in ew.items():
            if r.get("ok"):
                t5 = r["table"][1]
                lines.append(f"- {coin}: taban oran {pct(r['base_rate'])}; en yüksek %5 skorda isabet {pct(t5['precision'])}, "
                             f"yakalanan olayların {pct(t5['recall'], 0)}'i")
    wk = extras.get("weeks", {})
    if wk.get("features"):
        f0 = min(wk["features"].values(), key=lambda v: v["days_left_min"])
        lines.append("")
        lines.append(f"## Toplanan veriler (geçmişi olmayanlar)")
        lines.append(f"Defter, işlem akışı, likidasyon, long/short gibi veriler ilk günden toplanıyor. Eğitimde kullanılabilmeleri için "
                     f"yaklaşık {wk['need_days']} gün gerekiyor; şu an en eski toplanan veri {f0['days_collected']} günlük "
                     f"(kalan en az ~{f0['weeks_left']} hafta). Kısa süreler (10–30 dk) daha erken, 4 saat daha geç dolar.")
    mk = extras.get("mistakes", {})
    if mk.get("top"):
        lines.append("")
        lines.append("## En çok yanıltan göstergeler (son 7 gün)")
        for r in [r for r in mk["top"] if r["regime"] == "all"][:6]:
            lines.append(f"- {r['coin']} · {r['feature']}: {r['wrong']} yanlış çağrıda yanlış yöne itti")
    dr = extras.get("drift", {}).get("coins", {})
    if dr:
        hi = [c for c, v in dr.items() if v["psi"] > cfg["meta"]["drift_psi_high"]]
        lines.append("")
        lines.append("## Veri kayması (PSI)")
        lines.append("Yüksek kayma olan coinlerde güven otomatik düşürülür: " + (", ".join(hi) if hi else "şu an yok."))
    lines.append("")
    lines.append("_Geçmiş performans gelecek sonucu garanti etmez. Uygulama işlem açmaz, sadece gösterir._")
    return "\n".join(lines)
