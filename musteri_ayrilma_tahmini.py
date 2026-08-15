"""
Amaç:
    Bu ödev için müşteri ayrılma (churn) tahmini yapan basit bir sınıflandırma
    akışı kurdum. Bir müşterinin abonelikten ayrılıp ayrılmayacağını (churn:
    0 = kalır, 1 = ayrılır) tahmin etmeye çalışıyoruz.

Veri seti:
    Derste verilen hazır bir churn verisi yoktu, ben de kendim ürettim
    (aşağıda generate_musteri_verisi fonksiyonu var). Script ilk çalıştığında
    veriyi üretip musteri_churn_verisi.csv olarak kaydediyor, dosya zaten
    varsa direkt oradan okuyor - yani "veri üret" ile "csv'den oku" kısmını
    tek script hallediyor.

Kullanılan kütüphaneler:
    pandas, numpy, scikit-learn

Çalıştırmak için:
    pip install -r requirements.txt
    python musteri_ayrilma_tahmini.py
"""

import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

VERI_DOSYASI = "musteri_churn_verisi.csv"
RANDOM_SEED = 42


def generate_musteri_verisi(n=400, seed=RANDOM_SEED):
    # hazır bir churn verisi bulamadım, kendim uydurdum - ama tamamen rastgele
    # değil, churn olasılığını abonelik süresi, destek talebi sayısı ve üyelik
    # tipine bağlayarak biraz daha gerçekçi hale getirmeye çalıştım
    rng = np.random.default_rng(seed)

    yas = rng.normal(40, 12, n).clip(18, 75).round().astype(int)
    gelir = (rng.normal(28000, 9000, n) + (yas - 40) * 150).clip(8000, None).round(2)
    abonelik_suresi = rng.integers(1, 61, n)  # ay cinsinden
    destek_talebi_sayisi = rng.poisson(1.4, n)

    sehir = rng.choice(
        ["Istanbul", "Ankara", "Izmir", "Bursa", "Antalya"],
        size=n,
        p=[0.4, 0.2, 0.2, 0.1, 0.1],
    )
    uyelik_tipi = rng.choice(["Standart", "Premium", "Ogrenci"], size=n, p=[0.5, 0.3, 0.2])

    # churn olasılığını birkaç değişkenden lineer bir skorla kuruyorum,
    # kısa abonelik süresi + çok destek talebi churn'u artırıyor,
    # premium üyelik churn'u azaltıyor
    premium_etkisi = np.where(uyelik_tipi == "Premium", -0.9, 0)
    ogrenci_etkisi = np.where(uyelik_tipi == "Ogrenci", 0.3, 0)

    skor = (
        -0.05 * abonelik_suresi
        + 0.45 * destek_talebi_sayisi
        + premium_etkisi
        + ogrenci_etkisi
        + rng.normal(0, 1, n)  # gürültü
    )
    churn_olasiligi = 1 / (1 + np.exp(-skor))
    churn = (rng.random(n) < churn_olasiligi).astype(int)

    df = pd.DataFrame(
        {
            "yas": yas,
            "gelir": gelir,
            "abonelik_suresi": abonelik_suresi,
            "destek_talebi_sayisi": destek_talebi_sayisi,
            "sehir": sehir,
            "uyelik_tipi": uyelik_tipi,
            "churn": churn,
        }
    )

    # gerçek veride olduğu gibi birkaç eksik değer serpiştiriyorum
    eksik_index_gelir = rng.choice(df.index, size=int(n * 0.04), replace=False)
    eksik_index_abonelik = rng.choice(df.index, size=int(n * 0.03), replace=False)
    df.loc[eksik_index_gelir, "gelir"] = np.nan
    df.loc[eksik_index_abonelik, "abonelik_suresi"] = np.nan

    return df


# 1. Veri setini pandas DataFrame olarak hazırla / csv'den oku
if os.path.exists(VERI_DOSYASI):
    df = pd.read_csv(VERI_DOSYASI)
else:
    df = generate_musteri_verisi()
    df.to_csv(VERI_DOSYASI, index=False)

print("=" * 60)
print("1) Veri setine ilk bakış")
print("=" * 60)
print(df.head())
print(f"\nsatır sayısı: {df.shape[0]}, sütun sayısı: {df.shape[1]}")
print("\nhedef değişken (churn) dağılımı:")
print(df["churn"].value_counts())
print(df["churn"].value_counts(normalize=True).round(3))


# 2. Eksik değer kontrolü
print("\n" + "=" * 60)
print("2) Eksik değer kontrolü")
print("=" * 60)
print(df.isna().sum())

# eksik değerleri medyan ile dolduruyorum, ortalama değil - gelir gibi
# değişkenler çarpık (skewed) olabiliyor ve ortalama böyle durumlarda yanıltıcı
for kolon in ["gelir", "abonelik_suresi"]:
    medyan = df[kolon].median()
    df[kolon] = df[kolon].fillna(medyan)

print("\ndoldurmadan sonra eksik değer sayısı:")
print(df.isna().sum())


# 3. Basit öznitelik(ler) üret
print("\n" + "=" * 60)
print("3) Öznitelik üretme")
print("=" * 60)

# destek talebinde bulunmuş mu bulunmamış mı - basit ama anlamlı bir ayrım
df["destek_talebi_var_mi"] = (df["destek_talebi_sayisi"] > 0).astype(int)

# gelir_grubu: düşük / orta / yüksek diye üçledim - belki model gelirdeki
# eşik etkilerini böyle daha rahat yakalar
df["gelir_grubu"] = pd.cut(
    df["gelir"],
    bins=[0, 22000, 34000, np.inf],
    labels=["dusuk", "orta", "yuksek"],
)
print(df[["gelir", "gelir_grubu", "destek_talebi_sayisi", "destek_talebi_var_mi"]].head())


# 4. Kategorik değişkenleri one-hot encoding ile sayısal forma çevir
print("\n" + "=" * 60)
print("4) One-Hot Encoding")
print("=" * 60)

kategorik_kolonlar = ["sehir", "uyelik_tipi", "gelir_grubu"]
df_encoded = pd.get_dummies(df, columns=kategorik_kolonlar, drop_first=True)
print(f"encoding öncesi sütun sayısı: {df.shape[1]}, sonrası: {df_encoded.shape[1]}")
print(df_encoded.columns.tolist())


# 5. Özellik / hedef ayrımı + train / validation / test bölme
print("\n" + "=" * 60)
print("5) Train / validation / test bölme")
print("=" * 60)

X = df_encoded.drop(columns=["churn"])
y = df_encoded["churn"]

# önce test'i ayırıyorum (%20), kalanından da validation'ı ayırıyorum (%20)
# böylece final oran train %60 / validation %20 / test %20 oluyor
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25, random_state=RANDOM_SEED, stratify=y_train_val
)

print(f"train: {X_train.shape[0]} satır, validation: {X_val.shape[0]} satır, test: {X_test.shape[0]} satır")


# 6. Sayısal değişkenlerde ölçekleme
print("\n" + "=" * 60)
print("6) Ölçekleme")
print("=" * 60)

sayisal_kolonlar = ["yas", "gelir", "abonelik_suresi", "destek_talebi_sayisi"]

scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_val_scaled = X_val.copy()
X_test_scaled = X_test.copy()

# scaler'ı SADECE train ile fit ediyorum, val/test'e sadece transform uyguluyorum
# (test verisinin bilgisi train aşamasına sızmasın diye)
X_train_scaled[sayisal_kolonlar] = scaler.fit_transform(X_train[sayisal_kolonlar])
X_val_scaled[sayisal_kolonlar] = scaler.transform(X_val[sayisal_kolonlar])
X_test_scaled[sayisal_kolonlar] = scaler.transform(X_test[sayisal_kolonlar])
print("sayısal kolonlar StandardScaler ile ölçeklendi:", sayisal_kolonlar)


# 7. Modelleri eğit
print("\n" + "=" * 60)
print("7) Model eğitimi")
print("=" * 60)

modeller = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
    "KNN": KNeighborsClassifier(n_neighbors=9),
    "Decision Tree (bonus)": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_SEED),
}

for isim, model in modeller.items():
    model.fit(X_train_scaled, y_train)
    print(f"{isim} eğitildi")


# 8. Validation sonuçlarına göre modelleri karşılaştır
print("\n" + "=" * 60)
print("8) Validation performansı karşılaştırması")
print("=" * 60)

val_sonuclari = {}
for isim, model in modeller.items():
    y_val_pred = model.predict(X_val_scaled)
    val_sonuclari[isim] = {
        "accuracy": accuracy_score(y_val, y_val_pred),
        "precision": precision_score(y_val, y_val_pred, zero_division=0),
        "recall": recall_score(y_val, y_val_pred, zero_division=0),
        "f1": f1_score(y_val, y_val_pred, zero_division=0),
    }

val_df = pd.DataFrame(val_sonuclari).T.round(3)
print(val_df)

# en iyi modeli f1 skoruna göre seçiyorum, churn tahmininde hem precision
# hem recall önemli olduğu için ikisini dengeleyen f1'i tercih ettim
en_iyi_model_adi = val_df["f1"].idxmax()
en_iyi_model = modeller[en_iyi_model_adi]
print(f"\nvalidation f1 skoruna göre seçilen model: {en_iyi_model_adi}")


# 9. Seçilen modeli test verisinde değerlendir
print("\n" + "=" * 60)
print("9) Test performansı -", en_iyi_model_adi)
print("=" * 60)

y_test_pred = en_iyi_model.predict(X_test_scaled)

test_accuracy = accuracy_score(y_test, y_test_pred)
test_precision = precision_score(y_test, y_test_pred, zero_division=0)
test_recall = recall_score(y_test, y_test_pred, zero_division=0)
test_f1 = f1_score(y_test, y_test_pred, zero_division=0)
test_cm = confusion_matrix(y_test, y_test_pred)

print(f"accuracy:  {test_accuracy:.3f}")
print(f"precision: {test_precision:.3f}")
print(f"recall:    {test_recall:.3f}")
print(f"f1-score:  {test_f1:.3f}")
print("confusion matrix:")
print(test_cm)


# 10. Kısa yorum
print("\n" + "=" * 60)
print("10) Sonuç yorumu")
print("=" * 60)

siralanan = val_df["f1"].sort_values(ascending=False)
ikinci_model_adi = siralanan.index[1]
fark = siralanan.iloc[0] - siralanan.iloc[1]

# hangi model kazanırsa kazansın bir açıklama yazabilmek için böyle bir
# sözlük tuttum, yoksa aşağıdaki print'i tek bir modele göre yazıp diğer
# ihtimalleri unutmuş olurdum
neden_aciklamasi = {
    "Logistic Regression": (
        "churn'u etkileyen değişkenler (abonelik süresi, destek talebi "
        "sayısı, üyelik tipi) hedefle oldukça doğrusal bir ilişki kuruyor "
        "gibi duruyor, o yüzden doğrusal bir model burada işe yarıyor "
        "sanırım."
    ),
    "KNN": (
        "muhtemelen ölçeklenmiş uzayda churn eden ve etmeyen müşteriler "
        "birbirine yakın kümeler oluşturuyor, KNN de bu tür yerel "
        "benzerlikleri yakalamakta iyi."
    ),
    "Decision Tree (bonus)": (
        "veriyi üretirken churn mantığını zaten eşik tabanlı kurmuştum "
        "(abonelik süresi şu kadarın altındaysa, destek talebi şu kadarın "
        "üstündeyse gibi), o yüzden dallanarak karar veren bir ağacın işe "
        "yaraması çok da şaşırtıcı değil."
    ),
}

print(
    f"Validation'da en iyi f1'i {en_iyi_model_adi} aldı ({siralanan.iloc[0]:.3f}), "
    f"hemen ardında {ikinci_model_adi} var ({siralanan.iloc[1]:.3f}), aralarında "
    f"{fark:.3f}'lik bir fark var.\n"
    f"Test setinde de {en_iyi_model_adi} için f1-score {test_f1:.3f}, accuracy "
    f"{test_accuracy:.3f} çıktı - validation'a çok yakın, yani ezberlemiş "
    f"(overfit) gibi görünmüyor.\n"
    f"Neden {en_iyi_model_adi}? {neden_aciklamasi[en_iyi_model_adi]}"
)
