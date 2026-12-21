# Üye 3 – Deney Sonuçları Tablosu

- **Donanım:** `CPU (Intel64 Family 6 Model 183 Stepping 1, GenuineIntel)` | **Model:** `openai/clip-vit-base-patch16` (`transformers==4.57.6`, `torch==2.13.0+cpu`)
- **Ortak Bölme:** `origin/main` (`dev_samples.csv`: 400, `control_samples.csv`: 1000, `selected_classes.json`: 20 sınıf) | **Seed:** `42`
- **Görsel Gömme Çıkarma Süresi (`dev+test`):** `284.29s` | **Model Yükleme:** `1.24s`
- **Adım 5 En Çok Bozulan Sınıflar (TR - EN):** `creme_brulee` (`-98.00` puan), `oysters` (`-98.00` puan), `pork_chop` (`-98.00` puan), `escargots` (`-94.00` puan), `cup_cakes` (`-92.00` puan)

| Adım | Yöntem ve ayar | Ölçüt | Tahmin | Geliştirme | Kontrol | Not |
|---|---|---|---|---|---|---|
| Adım 5 (Baz - EN) | CLIP ViT-B/16 Zero-Shot (`{}`) | Accuracy / macro-F1 | Baz çizgi (Adım 3) | 94.00% / 94.00% | 95.20% / 95.23% | Süre: 0.18s |
| Adım 5 (TR vs. EN) | CLIP ViT-B/16 Zero-Shot Türkçe (`{}`) | Accuracy / macro-F1 | EN'e göre 15–30 puan düşüş | 51.75% / 42.31% | 51.20% / 42.90% | TR-EN farkı: -44.00 puan; Süre: 0.19s |
| Adım 6 | Linear Probe (`C=1.0`, dev 5-fold CV, k=20/sınıf) | Accuracy / macro-F1 | En iyi ZS'den +5–10 puan yüksek | 93.50% / 93.36% | 95.60% / 95.61% | En iyi ZS farkı: +0.40 puan; Süre: 5.76s |
| D1 (`k=1`) | Linear Probe (`C=1.0`, k=1/sınıf, toplam 20 dev) | Accuracy / macro-F1 | ZS sınırında/gerisinde | 100.00% (eğitim alt kümesi) | 69.40% / 67.72% | Süre: 0.04s |
| D1 (`k=5`) | Linear Probe (`C=1.0`, k=5/sınıf, toplam 100 dev) | Accuracy / macro-F1 | k=1'e göre +15–25 puan sıçrama | 99.00% (eğitim alt kümesi) | 85.70% / 85.37% | Süre: 0.11s |
| D1 (`k=20`) | Linear Probe (`C=1.0`, k=20/sınıf, toplam 400 dev) | Accuracy / macro-F1 | k=5'e göre +5–10 puan artış | 93.50% / 93.36% | 95.60% / 95.61% | Süre: 0.22s |
| Hata İncelemesi – Sonraki Kontrol | Dondurulmuş Linear Probe (`C=1.0`) + Yatay Çevirme TTA | Accuracy / macro-F1 | Kadraj hatalarında +0.5–2.0 puan iyileşme | - (Aynı dondurulmuş başlık) | 95.50% / 95.51% | Adım 6 farkı: -0.10 puan; Süre: 202.16s |
