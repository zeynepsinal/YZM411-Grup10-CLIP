# Üye 3 · Dil Etkisi (Adım 5), Doğrusal Başlık (Adım 6), D1 (Örnek Sayısı) ve Hata İncelemesi

Üye 1'in ortak veri bölmesi ([`dev_samples.csv`](../../dev_samples.csv): 400, [`control_samples.csv`](../../control_samples.csv): 1000, [`selected_classes.json`](../../selected_classes.json): 20 sınıf, `seed=42`) ve Üye 2'nin Adım 3'te seçtiği kazanan İngilizce şablon (`S1: {}`) üzerinde `openai/clip-vit-base-patch16` modeliyle Üye 3 deneyleri yürütüldü.

## Özet Sonuçlar (Kontrol Kümesi, n = 1000)
- **Adım 5 (EN Baz, `{}`):** `95.20%` Accuracy / `95.23%` macro-F1 (Üye 2 sonucuyla birebir eşleşti).
- **Adım 5 (TR, `{}`):** `51.20%` Accuracy / `42.90%` macro-F1 (**-44.00 puan** düşüş; en çok bozulan sınıflar: `creme_brulee`, `oysters`, `pork_chop`, `escargots`, `cup_cakes`).
- **Adım 6 (Linear Probe, `C=1.0` dev 5-fold CV ile seçilip donduruldu, `k=20/sınıf`):** `95.60%` Accuracy / `95.61%` macro-F1 (en iyi zero-shot üzerinde **+0.40 puan**).
- **D1 (Örnek Sayısı, sabit `C=1.0`):** `k=1` → `69.40%` (`macro-F1: 67.72%`), `k=5` → `85.70%` (`85.37%`), `k=20` → `95.60%` (`95.61%`).
- **Hata İncelemesi – Sonraki Kontrol (Yatay Çevirme TTA):** `95.50%` Accuracy / `95.51%` macro-F1 (`-0.10 puan` fark).

## Dosyalar
### Deney Sonuçları (`results/member3_d1/`)
- [Deney sonuçları tablosu (`results_member3.md`)](results_member3.md)
- [Yapılandırılmış deney günlüğü (`member3_run_log.json`)](member3_run_log.json)
- [Kontrol kümesi hata görselleri (`errors/`)](errors/)

### Kod, Bölme ve Bireysel Belgeler (`member 3/`)
- [Çalıştırma öncesi tahminler (ayrı commit)](../../member%203/predictions_member3.md)
- [Bireysel çalışma notu ve Yapay Zekâ Beyanı](../../member%203/member3_individual_note.md)
- [Çalıştırılabilir deney akışı (`member3_pipeline.py`)](../../member%203/member3_pipeline.py)
- [Ortak bölme JSON'ı (`splits.json`)](../../member%203/splits.json)

## Tekrar Çalıştırma (Depo Kökünden)
```powershell
python "member 3/member3_pipeline.py" --splits-path "member 3/splits.json" --data-root data --en-template "{}" --tr-template "{}" --write-results-md
```
