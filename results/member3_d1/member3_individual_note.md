# Üye 3 – Bireysel Çalışma Notu

## 1. Yürütülen Deneyler ve Üretilen Dosyalar
Ortak grup deposundaki (`origin/main`) 20 sınıf (`selected_classes.json`) ve `dev_samples.csv` (400) / `control_samples.csv` (1000) bölmesi `results/member3_d1/splits.json` biçiminde yüklenerek `openai/clip-vit-base-patch16` ile Üye 3'ün tüm deneyleri `results/member3_d1/member3_pipeline.py` altında çalıştırıldı. Çalıştırma öncesi öngörüler `results/member3_d1/predictions_member3.md` dosyasında ayrı commit olarak, ölçülen sonuçlar `results/member3_d1/results_member3.md` ve `results/member3_d1/member3_run_log.json` dosyalarında, hata örnekleri ise `results/member3_d1/errors/` altında kaydedildi. Tüm hiperparametre seçimleri (`LogisticRegression` `C=1.0`) yalnızca `dev` kümesinde 5-katlı çapraz doğrulama ile yapılıp donduruldu.

## 2. Çalıştırma Öncesi Tahminler ve Ölçülen Sonuçlar
- **Donanım ve Süre:** `CPU (Intel64 Family 6 Model 183 Stepping 1, GenuineIntel)` üzerinde model yükleme `1.24s`, `dev+test` L2-normalize görsel gömme çıkarımı `284.29s` sürdü.
- **Adım 5 (TR vs. EN):** Adım 3'ün kazanan İngilizce şablonu (`S1: {}`) kontrol kümesinde `95.20%` Accuracy / `95.23%` macro-F1 (`0.18s`, Üye 2 sonucuyla birebir eşleşti); Türkçe karşılığı (`{}`) ise `51.20%` Accuracy / `42.90%` macro-F1 (`0.19s`) verdi (**-44.00 puan** Accuracy, `-52.33 puan` macro-F1 düşüşü; tahmin edilen 15–30 puandan daha sert). En çok bozulan sınıflar: `creme_brulee` (`98% -> 0%`, `-98.00 puan`), `oysters` (`100% -> 2%`, `-98.00 puan`), `pork_chop` (`98% -> 0%`, `-98.00 puan`), `escargots` (`94% -> 0%`, `-94.00 puan`), `cup_cakes` (`92% -> 0%`, `-92.00 puan`).
- **Adım 6 (Linear Probe, `C=1.0`):** Yalnızca `dev` 5-fold CV ile `C=1.0` seçildi (`dev` CV: `93.50%` Accuracy / `93.36%` macro-F1). Kontrol kümesinde `95.60%` Accuracy / `95.61%` macro-F1 (`5.76s`) elde edildi ve en iyi zero-shot (`95.20%`) üzerinde **+0.40 puan** artış sağlandı (zero-shot tabanı %95.20 ile çok yüksek olduğu için artış marjı tahmin edilenden dar kaldı).
- **D1 (`k = 1, 5, 20`, sabit `C=1.0`, `seed=42`):** Kontrol kümesinde `k=1` için `69.40%` Accuracy / `67.72%` macro-F1 (`0.04s`), `k=5` için `85.70%` Accuracy / `85.37%` macro-F1 (`0.11s`), `k=20` için `95.60%` Accuracy / `95.61%` macro-F1 (`0.22s`) ölçüldü; `k=1 -> 5` (+16.30 puan) ve `k=5 -> 20` (+9.90 puan) geçişleri öngörülen azalan getiri eğrisiyle uyumlu gerçekleşti.

## 3. Yorum, Hata İncelemesi ve Sonraki Kontrol
Türkçe sıfır-atış doğruluğundaki -44.00 puanlık sert düşüş, CLIP metin kodlayıcısının İngilizce alt-metinlerle eğitilmiş olmasından ve Türkçe adlardaki BPE alt-kelime parçalanmasından kaynaklanmaktadır; görsel uzayda eğitilen doğrusal başlık bu dil bağımlılığını ortadan kaldırarak `95.60%` doğruluğa ulaşmıştır.

**Hata İncelemesi ve Sonraki Kontrol:** Kontrol kümesinden `results/member3_d1/errors/` içine kaydedilen iki örnek incelendiğinde, `err_1_linear_probe_true-pho_pred-miso_soup_898135.jpg` (`pho/898135`, gerçek: `pho`, tahmin: `miso_soup`, güven: `0.2197`) görüntüsünün erişte ve etleri kadraj dışında bırakan aşırı yakın et suyu çekimi olması, `err_2_linear_probe_true-miso_soup_pred-hot_and_sour_soup_3798289.jpg` (`miso_soup/3798289`, gerçek: `miso_soup`, tahmin: `hot_and_sour_soup`, güven: `0.2091`) görüntüsünün ise küp tofu ve mantar parçaları nedeniyle `hot_and_sour_soup` ile yüksek görsel doku benzerliği taşıması yüzünden karıştırıldığı görüldü. Kadraj ve sunum açısı kaynaklı sınır hatalarını azaltmak amacıyla dondurulmuş `C=1.0` başlığı üzerinde **Yatay Çevirme TTA** (orijinal + yatay çevrilmiş gömme ortalaması, `202.16s`) sonraki kontrol olarak çalıştırıldı; kontrol kümesinde `95.50%` Accuracy / `95.51%` macro-F1 (`-0.10 puan` fark) ölçülerek kalan hataların yönelimden ziyade yakın kadraj ve çorba sınıfları arasındaki ince görsel doku örtüşmesinden kaynaklandığı doğrulandı.

## 4. Hazır Model Kontrolü (Ders Slaytı 69)
1. **Ön işleme ağırlıkla uyumlu mu?** Evet, `CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")` kullanılmıştır.
2. **Çıktıdaki sınıf kimliği hangi etikete ait?** Ortak 20 sınıflık `selected_classes.json` sırasıyla `0..19` indekslerine eşlidir.
3. **`eval()` ve `inference_mode()` doğru yerde mi?** Evet, tüm görsel/metin çıkarımlarında `model.eval()` ve `with torch.inference_mode():` aktiftir.
4. **Kutu hangi görüntü ölçeğine ait? / 5. Maske sürekli skor mu, sınıf kimliği mi?** Bu görev görüntü sınıflandırma olduğu için sınırlayıcı kutu ve segmentasyon maskesi üretilmez (uygulanmaz).

---

## Yapay Zekâ Beyanı
- **Kullanılan Araç:** Antigravity (Gemini Hydrogen)
- **Kullanım Amacı:** Ortak depo CSV'lerinden `splits.json` oluşturma, `member3_pipeline.py` çalıştırma, `results_member3.md` ve `member3_individual_note.md` dosyalarını gerçek ölçüm ve hata görsellerine göre güncelleme.
- **Etkilenen Dosyalar:** `results/member3_d1/splits.json`, `results/member3_d1/predictions_member3.md`, `results/member3_d1/member3_pipeline.py`, `results/member3_d1/results_member3.md`, `results/member3_d1/member3_individual_note.md`, `results/member3_d1/errors/*`, `results/member3_d1/member3_run_log.json`, `results/member3_d1/README.md`.
- **Doğrulama Yöntemi:** Adım 5 EN baz çizgisi Üye 2'nin `results/member2_d4/sonuc_tablosu.csv` değerleriyle (`dev=94.00%`, `test=95.20%`, `macro-F1=95.23%`) birebir doğrulanmış, tüm metrikler `member3_run_log.json` çıktısından ve `errors/` görselleri incelenerek teyit edilmiştir.
