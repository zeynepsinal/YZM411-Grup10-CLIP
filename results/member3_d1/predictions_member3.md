# Üye 3 – Çalıştırma Öncesi Tahminler (Pre-Run Predictions)

> **Önemli Git Kuralı:** Bu dosya, deney kodları (`results/member3_d1/member3_pipeline.py`) çalıştırılmadan ve deney çıktıları üretilmeden **önce ayrı bir commit** olarak depoya eklenmelidir (`git add results/member3_d1/predictions_member3.md && git commit -m "member 3: add pre-experiment predictions"`).

## Adım 5 – Dil Etkisi (Türkçe vs. İngilizce)
`openai/clip-vit-base-patch16` modeli ağırlıklı olarak İngilizce görüntü-metin çiftleriyle ön-eğitildiği için, aynı 20 sınıfın Türkçe adları ve Türkçe istem şablonu kullanıldığında kontrol kümesinde doğruluk (`Accuracy`) ve `macro-F1` skorlarının İngilizce en iyi şablona kıyasla belirgin biçimde (yaklaşık 15–30 puan) düşmesini bekliyorum. Özellikle İngilizcede sık geçmeyen veya Türkçe morfolojik/diyakritik (`ç, ğ, ı, ö, ş, ü`) eklerle token parçalanmasına uğrayan özgün yemek adlarında sınıf bazlı doğruluğun en sert şekilde bozulacağını öngörüyorum.

## Adım 6 – Doğrusal Başlık (Linear Probe)
L2 normalize edilmiş `CLIP ViT-B/16` görsel gömmeleri üzerinde sınıf başına 20 geliştirme görüntüsü (toplam 400 `dev` görüntüsü) ile eğitilen Lojistik Regresyon başlığının, kontrol kümesinde en iyi zero-shot sonucunu en az 5–10 puan geçmesini bekliyorum. Doğrusal başlık sınıf sınırlarını doğrudan Food-101 görsel uzayında öğrendiği için, istem dili kaynaklı belirsizlikleri ortadan kaldırarak daha yüksek ve dengeli `macro-F1` sağlayacağını öngörüyorum.

## Tek Değişkenli Deney D1 – Örnek Sayısı (`k = 1, 5, 20`)
Diğer tüm ayarlar sabitken sınıf başına geliştirme örneği sayısı `1`'den `5`'e çıkarıldığında doğrusal başlığın kontrol kümesi doğruluğunda sert bir sıçrama (ör. +15–25 puan), `5`'ten `20`'ye çıkarıldığında ise azalan getirilerle birlikte daha ılımlı bir artış (+5–10 puan) gerçekleşmesini bekliyorum. `k = 1` durumunda tek örneğin kadraj/aydınlatma gürültüsüne aşırı duyarlı kalacağı ve bu nedenle sıfır-atış İngilizce baz çizgisinin gerisinde veya sınırında kalabileceği öngörülmektedir.
