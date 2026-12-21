# Kakacan Signal — kurulum (sadece iPhone)

1. **Workflow dosyası:** GitHub'da `kakajan003/bot_bot` → `.github` → `workflows` klasörüne gir → **Add file → Upload files** → `kakacan.yml` seç → **Commit changes**.
2. **Paket:** Reponun ana sayfasına dön → **Add file → Upload files** → `kakacan_paket.zip` seç → **Commit changes**.
3. Bu kadar. Yükleme otomatik bir iş başlatır (Actions sekmesinde "kakacan"): paketi açar, eski sayfanı `v1.html` yapar, kaynakları test eder, geçmiş veriyi indirir (30–60 dk) ve ilk eğitimi yapar.
4. Uygulama: `https://kakajan003.github.io/bot_bot/` → Safari Paylaş → **Ana Ekrana Ekle**.

- Her 5 dk veri toplanır, her gün 02:17 UTC eğitim yapılır. GitHub zamanlayıcısı 5–15 dk gecikebilir.
- Ayar değiştirmek: repo → `config.json` → kalem → değiştir → Commit. (Telegram: `"telegram_event_setups": true`)
- Elle çalıştırma: Actions → kakacan → Run workflow → task: `probe`, `backfill`, `tick` veya `train`.
- Mevcut Telegram botun (`sinyal.py`) değiştirilmedi.
