# Üye 2 · Şablon seçimi ve aday listesi

CLIP ViT-B/16 ile dört İngilizce şablon koşulunu 400 geliştirme görüntüsünde karşılaştırdık. Yalnız sınıf adını içeren S1 ve beş şablonun ortalamasını kullanan S4, 376/400 (%94,0) ile birinciliği paylaştı. Önceden belirlenen S1–S4 sırasıyla **S1** seçildi. Aynı 1.000 kontrol görüntüsünde aday listesini değiştirerek Adım 4 ve D4 deneylerini yürüttük.

| Aday listesi | Doğru tahmin | Top-1 doğruluk |
|---|---:|---:|
| 20 hedef | 952 / 1000 | %95,20 |
| 101 Food-101 sınıfı | 865 / 1000 | %86,50 |
| 20 hedef + 20 çeldirici | 935 / 1000 | %93,50 |
| 20 hedef + 80 çeldirici | 883 / 1000 | %88,30 |

20 hedef sınıf için kontrol macro-F1 değeri **0,9523**. D4'te 0, 20 ve 80 çeldirici kullandık. İlk 20 çeldirici, 80 çeldiricili listede de yer alıyor. 101 sınıflı koşulda liste Food-101’in kendi sınıflarından oluşuyor.

## Dosyalar

- [Rapor ve iki hata örneği](Grup10_Uye2_Rapor.pdf)
- [Çalıştırılmış notebook](Grup10_Uye2.ipynb) ve [yedi sütunlu sonuç tablosu](sonuc_tablosu.csv)
- [Her görüntü için tahminler](kontrol_tahminleri.csv) ve [gerçek sınıf–yanlış tahmin çiftleri](hata_ciftleri.csv)
- [80 çeldirici yemek adı](celdiriciler.csv) ve [kullanılan görüntü ID’leri](goruntu_listesi.csv)
- [Tüm deney dosyalarını ZIP olarak indir](Grup10_Uye2_Teslim.zip)

## Tekrar çalıştırma

Notebook’u bu klasörde açıp hücreleri sırayla çalıştırın. Colab’de `goruntu_listesi.csv` dosyasını çalışma klasörüne ekleyin. Sınıflar [Üye 1’in listesiyle](../../selected_classes.json), görüntü ID’leri ve etiketleri ise repodaki [geliştirme](../../dev_samples.csv) ve [kontrol](../../control_samples.csv) dosyalarıyla eşleşir.
