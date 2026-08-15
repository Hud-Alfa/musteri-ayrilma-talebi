# Müşteri Ayrılma (Churn) Tahmini - Makine Öğrenmesi Ara Ödev

Türkiye Yapay Zeka Akademisi, Makine Öğrenmesi ara ödevi için hazırlanmış basit
bir sınıflandırma akışı.

## Amaç

Bir e-ticaret/abonelik senaryosunda müşterinin abonelikten ayrılıp
ayrılmayacağını (`churn`: 0 = kalır, 1 = ayrılır) tahmin etmeye çalışıyorum.
Derste gördüğümüz temel ML akışını - veri inceleme, eksik değer doldurma,
encoding, ölçekleme, öznitelik üretme, train/val/test bölme, model eğitip
karşılaştırma - tek bir dosyada uçtan uca uyguladım.

Derste paylaşılan hazır bir churn veri seti yoktu, o yüzden veriyi kendim
ürettim (aşağıdaki "Veri seti" bölümüne bakabilirsiniz).

## Dosyalar

- `musteri_ayrilma_tahmini.py` - tüm akışın olduğu tek python dosyası
- `musteri_churn_verisi.csv` - script tarafından üretilen ve kullanılan veri seti
- `requirements.txt` - bağımlılıklar
- `README.md` - bu dosya

## Veri seti

`musteri_churn_verisi.csv`, script ilk çalıştığında kendisi tarafından
üretiliyor (400 satır, sabit random seed=42 ile - yani herkes aynı datayı
elde eder). Sütunlar:

| sütun | açıklama |
|---|---|
| yas | müşteri yaşı |
| gelir | aylık gelir (TL) |
| abonelik_suresi | kaç aydır üye olduğu |
| destek_talebi_sayisi | açılan destek talebi sayısı |
| sehir | İstanbul / Ankara / İzmir / Bursa / Antalya |
| uyelik_tipi | Standart / Premium / Öğrenci |
| churn | hedef değişken (0 = kalır, 1 = ayrılır) |

Churn etiketi tamamen rastgele değil; kısa abonelik süresi, yüksek destek
talebi sayısı churn olasılığını artıracak, Premium üyelik azaltacak şekilde
kurgulandı (üzerine biraz gürültü eklendi). Ayrıca gerçek veride olduğu gibi
`gelir` ve `abonelik_suresi` sütunlarına birkaç eksik değer serpiştirildi ki
eksik değer doldurma adımının bir anlamı olsun.

Csv dosyası zaten repo içinde olduğu için script'i tekrar çalıştırdığınızda
veri yeniden üretilmez, doğrudan bu dosyadan okunur.

## Nasıl çalıştırılır

```bash
pip install -r requirements.txt
python musteri_ayrilma_tahmini.py
```

## Akış özeti

1. Veri seti okunur/üretilir, ilk satırlar ve hedef değişken dağılımı yazdırılır.
2. Eksik değerler kontrol edilir, `gelir` ve `abonelik_suresi` medyan ile doldurulur.
3. İki basit öznitelik üretilir: `destek_talebi_var_mi` (0/1) ve `gelir_grubu`
   (düşük/orta/yüksek).
4. Kategorik sütunlar (`sehir`, `uyelik_tipi`, `gelir_grubu`) one-hot encoding
   ile sayısala çevrilir.
5. Veri stratify ile train (%60) / validation (%20) / test (%20) olarak bölünür.
6. Sayısal sütunlar `StandardScaler` ile ölçeklenir (scaler sadece train ile
   fit edilir, sızıntı olmasın diye).
7. Logistic Regression, KNN ve bonus olarak Decision Tree eğitilir.
8. Üç model validation setinde accuracy/precision/recall/f1 ile karşılaştırılır,
   en yüksek f1 skoruna sahip model seçilir.
9. Seçilen model test setinde değerlendirilir, confusion matrix ve metrikler
   yazdırılır.

## Sonuç (güncel çalıştırma)

Validation karşılaştırması (f1 skoruna göre):

| model | accuracy | precision | recall | f1 |
|---|---|---|---|---|
| Logistic Regression | 0.675 | 0.500 | 0.346 | 0.409 |
| KNN | 0.738 | 0.647 | 0.423 | 0.512 |
| **Decision Tree (bonus)** | **0.750** | **0.650** | **0.500** | **0.565** |

Seçilen model: **Decision Tree**. Test seti performansı: accuracy 0.713,
precision 0.579, recall 0.423, f1-score 0.489.

**Yorum:** Decision Tree hem validation'da hem test'te en iyi f1'i aldı ve
aralarında büyük bir fark yok, yani ezberlemiş (overfit) gibi durmuyor. Bence
sebebi şu: veriyi üretirken churn mantığını zaten eşik tabanlı kurmuştum
(abonelik süresi kısa mı, destek talebi çok mu gibi), dolayısıyla ağaç
tabanlı bir model bu tür kesin sınırları doğrusal modellerden daha rahat
yakalıyor. Logistic Regression'ın recall'i en düşük çıktı, yani churn edecek
müşterilerin bir kısmını kaçırıyor - gerçek hayatta bu pahalı bir hata
olurdu (müşteriyi kaybettiğini fark bile edemezsin), o yüzden burada Decision
Tree'yi seçmek daha mantıklı geldi.
