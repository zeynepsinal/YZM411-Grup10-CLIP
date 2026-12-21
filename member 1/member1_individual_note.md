# Üye 1 – Bireysel Çalışma Notu

## 1. Yürütülen Deneyler ve Üretilen Dosyalar

Grup 10 kapsamında Food-101 veri seti üzerinde CLIP modellerinin model boyutuna bağlı zero-shot sınıflandırma performansını inceleyen D3 deneyini gerçekleştirdim. İlk olarak Seed 42 kullanılarak Food-101 veri setinden 20 sınıf seçilmiş; her sınıftan 20 geliştirme ve 50 kontrol görüntüsü belirlenerek toplam 400 geliştirme ve 1.000 kontrol görüntüsünden oluşan veri bölünmesi hazırlanmıştır.

Deneylerde NVIDIA Tesla T4 GPU üzerinde CLIP ViT-B/32, ViT-B/16 ve ViT-L/14 modelleri kullanılmıştır. Modeller aynı kontrol kümesi ve `a photo of {class name}.` istem şablonuyla değerlendirilmiştir.

Üretilen dosyalar:
- `selected_classes.json`
- `dev_samples.csv`
- `control_samples.csv`
- `results/member1_d3/d3_results_final.csv`
- `results/member1_d3/d3_predictions_vit_b32.csv`
- `results/member1_d3/d3_predictions_vit_b16.csv`
- `results/member1_d3/d3_predictions_vit_l14.csv`
- `results/member1_d3/README.md`

## 2. Deney Öncesi Tahminler ve Ölçülen Sonuçlar

**Deney öncesi tahminim:** Daha büyük model kapasitesine ve daha küçük görüntü yama boyutuna sahip ViT-L/14 modelinin en yüksek sınıflandırma doğruluğunu sağlayacağını; ViT-B/32 modelinin ise daha kısa hesaplama süresine sahip olacağını öngördüm.

**Ölçülen sonuçlar:**

| Model | Accuracy | Doğru Tahmin | GPU Süresi |
|---|---:|---:|---:|
| ViT-B/32 | %92,90 | 929 | 2,8794 sn |
| ViT-B/16 | %94,80 | 948 | 11,1571 sn |
| ViT-L/14 | %97,30 | 973 | 54,7665 sn |

Sonuçlar, iki temel tahminimi de doğrulamıştır. ViT-L/14 en yüksek doğruluğa ulaşırken ViT-B/32 en kısa GPU hesaplama süresini sağlamıştır. Model mimarileri arasında doğruluk ve hesaplama maliyeti açısından bir ödünleşim olduğu gözlemlenmiştir.

## 3. Hata İncelemesi ve Sonraki Kontrol

ViT-L/14 modeli kontrol kümesindeki 1.000 görüntünün 973'ünü doğru, 27'sini yanlış sınıflandırmıştır. Hata incelemesinde Strawberry Shortcake–Cheesecake sınıfları arasında 5, Miso Soup–Hot and Sour Soup arasında 3 ve Pork Chop–Beef Tartare arasında 2 karışıklık tespit edilmiştir.

Bu hataların olası nedenleri arasında yemeklerin benzer görsel sunumları, renkleri, dokuları ve ayırt edici içeriklerinin görüntülerde yeterince belirgin olmaması bulunmaktadır.

**Sonraki kontrol:** Daha açıklayıcı zero-shot istem şablonlarının sınıflandırma başarısına etkisini incelemeyi öneriyorum. Bu çalışmada kullanılan veri bölünmesi, model ağırlıkları ve değerlendirme koşulları sabit tutularak yalnızca istem yapısı değiştirilmelidir.

## 4. Yapay Zekâ Kullanım Beyanı

- **Kullanılan Araç:** ChatGPT
- **Kullanım Amacı:** Özellik çıkarımı sırasında karşılaşılan kod hatalarının giderilmesine yardımcı olunması, teknik dokümantasyonun düzenlenmesi.
- **Doğrulama:** Deney kodları Google Colab ortamında çalıştırılmış; doğruluk, hesaplama süreleri ve model karşılaştırmaları elde edilen gerçek deney çıktıları üzerinden raporlanmıştır.

