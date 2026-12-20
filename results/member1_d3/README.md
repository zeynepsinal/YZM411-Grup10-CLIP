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

## Dosyalar
- d3_results_final.csv
- d3_predictions_vit_b32.csv
- d3_predictions_vit_b16.csv
- d3_predictions_vit_l14.csv
