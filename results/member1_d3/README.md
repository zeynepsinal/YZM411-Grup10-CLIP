# Üye 1 – D3 Model Boyutu Deneyi

## Deneyin Amacı
CLIP modellerinin farklı Vision Transformer mimarilerinde sınıflandırma doğruluğu ve çıkarım sürelerini karşılaştırmak.

## Deney Koşulları
- Veri seti: Food-101
- Sınıf sayısı: 20
- Kontrol görüntüsü: 1000 (sınıf başına 50)
- GPU: NVIDIA Tesla T4
- Batch Size: 16
- İstem şablonu: a photo of {class name}.

## Karşılaştırılan Modeller

| Model | Yama Boyutu |
|---|---|
| ViT-B/32 | 32x32 |
| ViT-B/16 | 16x16 |
| ViT-L/14 | 14x14 |

## Deney Sonuçları

| Model | Accuracy | Doğru Tahmin | GPU Süresi |
|---|---:|---:|---:|
| ViT-B/32 | 92.90% | 929 | 2.8794 sn |
| ViT-B/16 | 94.80% | 948 | 11.1571 sn |
| ViT-L/14 | 97.30% | 973 | 54.7665 sn |

## Sonuç
ViT-L/14 en yüksek sınıflandırma doğruluğunu sağlamıştır.
ViT-B/32 ise en kısa GPU çıkarım süresine sahiptir.

Deney öncesinde belirlenen iki tahmin de sonuçlarla doğrulanmıştır.

## Hata Analizi

ViT-L/14 modeli, 1.000 kontrol görüntüsünden 973'ünü doğru, 27'sini yanlış sınıflandırmıştır. Yanlış tahminler incelendiğinde bazı sınıf çiftleri arasında belirgin karışıklıklar olduğu görülmüştür.

**1. Strawberry Shortcake – Cheesecake**

Beş görüntü bu iki sınıf arasında karıştırılmıştır. Krema, kek katmanları ve benzer sunum biçimleri modelin sınıfları ayırt etmesini zorlaştırmış olabilir.

**2. Miso Soup – Hot and Sour Soup**

Üç görüntü yanlış sınıflandırılmıştır. Çorbaların benzer renklerde sunulması, ortak garnitürler ve ayırt edici malzemelerin görüntülerde yeterince belirgin olmaması olası hata nedenleridir.

**3. Pork Chop – Beef Tartare**

İki görüntü yanlış sınıflandırılmıştır. Etin rengi, dokusu ve sunum biçimi modelin sınıflandırmasını etkilemiş olabilir. Özellikle görüntülerde etin hazırlanma biçimini açıkça gösteren ayrıntıların sınırlı olması dikkat çekmektedir.

### Geliştirme Önerileri

- Sınıfları daha belirgin tanımlayan açıklayıcı istemler kullanılabilir.
- Yemeklerin ayırt edici içerik ve hazırlanma özellikleri metin açıklamalarına eklenebilir.
- Farklı istem şablonlarıyla yeni zero-shot deneyleri gerçekleştirilebilir.
- Yanlış sınıflandırılan görüntüler üzerinde ayrıntılı görsel inceleme yapılabilir.

### Sonraki Kontrol

Daha açıklayıcı istemlerin sınıflandırma başarısına etkisi, mevcut deney koşulları korunarak ayrı bir deneyde ölçülebilir. Böylece istem tasarımının model performansına katkısı değerlendirilebilir.<img width="1008" height="890" alt="indir (57)" src="https://github.com/user-attachments/assets/ee8edf6a-95b1-476c-bc75-2929213a9ffe" />
<img width="999" height="490" alt="indir (58)" src="https://github.com/user-attachments/assets/187616e8-971b-40e3-b95b-1b3913a142c0" />


## Dosyalar
- d3_results_final.csv
- d3_predictions_vit_b32.csv
- d3_predictions_vit_b16.csv
- d3_predictions_vit_l14.csv
