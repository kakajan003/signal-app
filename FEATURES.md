# FEATURES — 74 özellik, kesin formüller

Hepsi 1 dk mumlardan (dakika ızgarası, eksik dakika en çok 30 dk son kapanışla doldurulur) ve sabit pencerelerden hesaplanır. Python `engine/features.py` (eğitim) ve JS `js/features.js` (canlı) aynı sayıyı verir; `tests/test_parity.py` 1e-9 toleransla kontrol eder, farklıysa günlük iş durur. Karar zamanı t = son kapanan 1 dk mumun bitişi. i = o mumun indeksi. Eksik veri → boş (NaN), asla tahmin edilmez.

| # | ad | grup | geçmiş verisi | formül | Türkçe |
|---|---|---|---|---|---|
| 1 | `ret_1m` | fiyat | var (geriye doldurulur) | ln(C[i]/C[i-1]) (1 dk mumlar, C = kapanış) | 1 dk getiri |
| 2 | `ret_5m` | fiyat | var (geriye doldurulur) | ln(C[i]/C[i-5]) | 5 dk getiri |
| 3 | `ret_15m` | fiyat | var (geriye doldurulur) | ln(C[i]/C[i-15]) | 15 dk getiri |
| 4 | `ret_30m` | fiyat | var (geriye doldurulur) | ln(C[i]/C[i-30]) | 30 dk getiri |
| 5 | `ret_60m` | fiyat | var (geriye doldurulur) | ln(C[i]/C[i-60]) | 1 saat getiri |
| 6 | `ret_240m` | fiyat | var (geriye doldurulur) | ln(C[i]/C[i-240]) | 4 saat getiri |
| 7 | `rsi_5m` | fiyat | var (geriye doldurulur) | sinyal.py: r(j)=(C[j]-C[j-5])/C[j-5]*100; g=Σ_{k=0..13} max(r(i-5k),0), l=Σ max(-r,0); 100 if l=0 else 100-100/(1+g/l) | RSI 5 dk (bot formülü) |
| 8 | `rsi_1h` | fiyat | var (geriye doldurulur) | aynı formül, 60 dk adım: r(j)=(C[j]-C[j-60])/C[j-60]*100, k=0..13 | RSI 1 saat |
| 9 | `vwap24_dist` | fiyat | var (geriye doldurulur) | (C[i]-VWAP)/VWAP, VWAP=Σ tp·V/Σ V son 1440 dk, tp=(H+L+C)/3 | 24 saat VWAP'a uzaklık |
| 10 | `ema_gap_15m` | fiyat | var (geriye doldurulur) | (E9-E21)/C[i]; E=Σ w_k q_k/Σ w_k, q_k=C[i-15k], w_k=(1-α)^k, α=2/(span+1), pencere 36 ve 84 nokta | EMA9-EMA21 farkı (15 dk) |
| 11 | `ema_cross_15m` | fiyat | var (geriye doldurulur) | sign(ema_gap_15m) | EMA9/21 yönü (15 dk) |
| 12 | `ema_gap_1h` | fiyat | var (geriye doldurulur) | aynı, q_k=C[i-60k], pencere 36 ve 42 nokta | EMA9-EMA21 farkı (1 saat) |
| 13 | `ema_cross_1h` | fiyat | var (geriye doldurulur) | sign(ema_gap_1h) | EMA9/21 yönü (1 saat) |
| 14 | `bb_pctb` | fiyat | var (geriye doldurulur) | q_k=C[i-5k],k=0..19; m=ortalama, s=std (popülasyon); (C[i]-(m-2s))/(4s) | Bollinger %B (5 dk) |
| 15 | `rv_ratio` | fiyat | var (geriye doldurulur) | std(r1 son 60 dk)/std(r1 son 1440 dk), r1=ln(C[j]/C[j-1]) | Oynaklık oranı (1 sa / 24 sa) |
| 16 | `sm_z15` | sert | var (geriye doldurulur) | sinyal.py: (C[i]-C[i-15])/C[i-15]*100/(s5*√3), s5=√(Σ r5(j)²/2880) son 2880 dk | 15 dk hareket (σ) |
| 17 | `sm_z30` | sert | var (geriye doldurulur) | ... /(s5*√6), 30 dk | 30 dk hareket (σ) |
| 18 | `sm_best` | sert | var (geriye doldurulur) | |z30|>|z15| ise z30 değilse z15 | En güçlü hareket (σ) |
| 19 | `sm_since` | sert | var (geriye doldurulur) | son 240 dk içinde |best|≥2,5 olan en son dakikadan beri dk; yoksa 240 | Son sert hareketten beri (dk) |
| 20 | `sm_dir_last` | sert | var (geriye doldurulur) | o dakikadaki best'in işareti; yoksa 0 | Son sert hareketin yönü |
| 21 | `sm_signal` | sert | var (geriye doldurulur) | +1 (LONG) best≤-2,5 ve RSI<15; -1 (SHORT) best≥2,5 ve RSI>85; yoksa 0 | Bot kuralı sinyali |
| 22 | `wick_ratio` | mum | var (geriye doldurulur) | son 5 dk mum: (üst fitil-alt fitil)/(H-L); H=L ise 0 | Fitil dengesi (son 5 dk mum) |
| 23 | `body_ratio` | mum | var (geriye doldurulur) | (C-O)/(H-L) | Gövde oranı (son 5 dk mum) |
| 24 | `same_color_run` | mum | var (geriye doldurulur) | son 5 dk mumlarda aynı renk sayısı (en çok 12), yeşil +, kırmızı - | Aynı renk mum serisi |
| 25 | `vol_spike` | mum | var (geriye doldurulur) | son 5 dk hacim / önceki 48 adet 5 dk hacmin ortalaması | Hacim patlaması (son 5 dk / 4 sa ort.) |
| 26 | `dist_dayhigh` | mum | var (geriye doldurulur) | (gün zirvesi-C)/C, gün 00:00 UTC | Gün içi zirveye uzaklık |
| 27 | `dist_daylow` | mum | var (geriye doldurulur) | (C-gün dibi)/C | Gün içi dibe uzaklık |
| 28 | `tb_share_5` | islem | var (geriye doldurulur) | Σ taker alış hacmi/Σ hacim son 5 dk (sadece kaynak veriyorsa) | Agresif alıcı payı 5 dk (mum verisi) |
| 29 | `tb_share_15` | islem | var (geriye doldurulur) | aynı, 15 dk | Agresif alıcı payı 15 dk (mum verisi) |
| 30 | `ob_imb10` | defter | yok (1. günden toplanır) | (Σ alış miktarı-Σ satış)/(toplam), ilk 10 kademe | Defter dengesizliği (10 kademe) |
| 31 | `ob_imb50` | defter | yok (1. günden toplanır) | aynı, ilk 50 kademe | Defter dengesizliği (50 kademe) |
| 32 | `ob_spread_bps` | defter | yok (1. günden toplanır) | (ask0-bid0)/mid·1e4 | Alış-satış makası (baz puan) |
| 33 | `ob_bidwall_bps` | defter | yok (1. günden toplanır) | (mid-en büyük alış kademesinin fiyatı)/mid·1e4 (ilk 50) | En büyük alış duvarına uzaklık (bp) |
| 34 | `ob_askwall_bps` | defter | yok (1. günden toplanır) | (en büyük satış kademesi-mid)/mid·1e4 | En büyük satış duvarına uzaklık (bp) |
| 35 | `ob_depth_ratio` | defter | yok (1. günden toplanır) | ln(±%0,5 içindeki alış notional/satış notional) | ±%0,5 derinlik: alış/satış (log) |
| 36 | `ob_depth_rel` | defter | yok (1. günden toplanır) | ±%0,5 toplam notional / son 60 dk dakikalık ort. işlem notional'ı | Defter derinliği / dakikalık hacim |
| 37 | `ob_imb10_chg` | defter | yok (1. günden toplanır) | ob_imb10(şimdi) - ob_imb10(3–15 dk önceki anlık görüntü) | Defter dengesizliği değişimi (~5 dk) |
| 38 | `tf_buy_share` | islem | yok (1. günden toplanır) | son 5 dk taker alış miktarı / toplam (son işlemler) | Agresif alış payı (son işlemler) |
| 39 | `tf_whale_net` | islem | yok (1. günden toplanır) | büyük işlemler (≥ max(Q90, coin eşiği)): (alış-satış)/(toplam) notional | Balina işlemleri net yönü |
| 40 | `tf_rate_accel` | islem | yok (1. günden toplanır) | son 60 sn işlem sayısı / pencere ortalama dakikalık sayı (pencere 2–5 dk) | İşlem hızı ivmesi |
| 41 | `tv_buy_share5` | islem | yok (1. günden toplanır) | vadeli taker alış/(alış+satış) son tamamlanmış 5 dk kova | Vadeli taker alış payı 5 dk |
| 42 | `tv_buy_share15` | islem | yok (1. günden toplanır) | son 3 kova | Vadeli taker alış payı 15 dk |
| 43 | `tv_cvd_slope` | islem | yok (1. günden toplanır) | son 12 kovada kümülatif (alış-satış) EKK eğimi / ortalama kova hacmi | CVD eğimi (1 saat) |
| 44 | `fund_last` | turev | var (geriye doldurulur) | son ödenmiş fonlama oranı ·1e4 | Son fonlama oranı (bp) |
| 45 | `fund_chg` | turev | var (geriye doldurulur) | son - bir önceki ödenmiş fonlama ·1e4 | Fonlama değişimi (bp) |
| 46 | `fund_live` | turev | yok (1. günden toplanır) | anlık tahmini fonlama ·1e4 | Anlık fonlama (bp) |
| 47 | `oi_chg15` | turev | yok (1. günden toplanır) | OI(t)/OI(t-15 dk)-1 (en çok 10 dk eski değerler) | Açık pozisyon değişimi 15 dk |
| 48 | `oi_chg60` | turev | yok (1. günden toplanır) | OI(t)/OI(t-60 dk)-1 | Açık pozisyon değişimi 1 saat |
| 49 | `ls_acct` | turev | yok (1. günden toplanır) | ln(long/short hesap oranı) | Long/short hesap oranı (log) |
| 50 | `ls_top` | turev | yok (1. günden toplanır) | ln(büyük trader long/short oranı) | Büyük trader long/short (log) |
| 51 | `basis_bps` | turev | var (geriye doldurulur) | (OKX vadeli 5 dk kapanış/OKX spot 5 dk kapanış-1)·1e4, son kapanan 5 dk | Vadeli-spot farkı (bp) |
| 52 | `mark_idx_bps` | turev | yok (1. günden toplanır) | (mark/endeks-1)·1e4 | Mark-endeks sapması (bp) |
| 53 | `liq_long15` | likidasyon | yok (1. günden toplanır) | son 15 dk long likidasyon USD / (dakikalık ort. işlem notional·15) | Long likidasyonları 15 dk (göreli) |
| 54 | `liq_short15` | likidasyon | yok (1. günden toplanır) | aynı, short | Short likidasyonları 15 dk (göreli) |
| 55 | `liq_imb15` | likidasyon | yok (1. günden toplanır) | (short-long)/(short+long), yoksa 0 | Likidasyon dengesizliği 15 dk |
| 56 | `liq_big15` | likidasyon | yok (1. günden toplanır) | 15 dk içinde ≥ coin eşiği tek likidasyon varsa 1 | Büyük likidasyon (15 dk) |
| 57 | `x_lead_ret15` | capraz | var (geriye doldurulur) | BTC ret_15m (BTC için ETH) | BTC yönü 15 dk (BTC için ETH) |
| 58 | `x_lead_ret60` | capraz | var (geriye doldurulur) | BTC ret_60m (BTC için ETH) | BTC yönü 1 saat (BTC için ETH) |
| 59 | `x_ethbtc_ret60` | capraz | var (geriye doldurulur) | ret_60m(ETH)-ret_60m(BTC) | ETH/BTC değişimi 1 saat |
| 60 | `x_rel60` | capraz | var (geriye doldurulur) | ret_60m(coin)-ret_60m(lider) | BTC'ye göre güç 1 saat |
| 61 | `x_breadth15` | capraz | var (geriye doldurulur) | 9 coin içinde ret_15m>0 olanların oranı | Yükselen coin oranı (15 dk) |
| 62 | `x_gold_ret60` | capraz | var (geriye doldurulur) | XAUT ret_60m (XAUT için BTC) | Altın (XAUT) yönü 1 saat |
| 63 | `x_cb_prem_bps` | capraz | var (geriye doldurulur) | (Coinbase BTC-USD/OKX BTC-USDT 5 dk kapanış-1)·1e4 | Coinbase primi (bp) |
| 64 | `dvol` | capraz | var (geriye doldurulur) | Deribit DVOL saatlik kapanış (ETH için ETH, diğerleri BTC) | Opsiyon oynaklık endeksi (DVOL) |
| 65 | `dvol_chg6h` | capraz | var (geriye doldurulur) | DVOL - 6 saat önceki DVOL | DVOL değişimi 6 saat |
| 66 | `t_hour_sin` | zaman | var (geriye doldurulur) | sin(2π·saat/24), saat UTC kesirli | Saat (sinüs) |
| 67 | `t_hour_cos` | zaman | var (geriye doldurulur) | cos(2π·saat/24) | Saat (kosinüs) |
| 68 | `t_dow` | zaman | var (geriye doldurulur) | 0=Pazartesi … 6=Pazar (UTC) | Haftanın günü (0=Pzt) |
| 69 | `t_session` | zaman | var (geriye doldurulur) | 0: 00–07, 1: 07–13, 2: 13–21, 3: 21–24 UTC | Seans (0 Asya, 1 Avrupa, 2 ABD, 3 gece) |
| 70 | `t_macro_to` | zaman | var (geriye doldurulur) | sonraki FOMC/CPI/NFP'ye dk (en çok 1440) | Sonraki makro olaya kalan dk |
| 71 | `t_macro_since` | zaman | var (geriye doldurulur) | son olaydan beri dk (en çok 1440) | Son makro olaydan beri dk |
| 72 | `news_risk30` | haber | yok (1. günden toplanır) | son 30 dk başlıklardan 'risk' regex'ine uyan sayısı | Riskli haber sayısı (30 dk) |
| 73 | `news_macro30` | haber | yok (1. günden toplanır) | 'makro' regex'ine uyan sayısı | Makro haber sayısı (30 dk) |
| 74 | `news_coin60` | haber | yok (1. günden toplanır) | son 60 dk coinin adı/kodu geçen başlık sayısı | Bu coinle ilgili haber (60 dk) |

Regex'ler `features.json` içinde. Reddedilen kaynaklar ve nedenleri `sources.json` → `rejected`.
