# -*- coding: utf-8 -*-
"""
Google Colab ve Jupyter Notebook uyumlu Guncel_YZ_Odev.ipynb dosyasını oluşturur.
"""

from pathlib import Path
import nbformat as nbf

BASE_DIR = Path(__file__).resolve().parent

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell("""# Güncel Yapay Zekâ Uygulamaları – Proje Ödevi
**Sakarya Uygulamalı Bilimler Üniversitesi | Bilişim Teknolojileri MYO | Yapay Zekâ Operatörlüğü Programı**  
**Dönem:** 2026–2027 Güz &nbsp;|&nbsp; **Öğrenci:** Arda KAYA &nbsp;|&nbsp; **Okul No:** 25370701017

Bu defterde verilen üç veri kümesinin tamamı (`G01_Iris_Cicekleri.csv`, `G02_Kimyasal_Olcumler.csv`, `G03_Diyabet_Ilerleme_Verisi.csv`) incelenmiş, gerekli ön işleme adımları uygulanmış, her veri kümesi **%80 eğitim / %20 test** olarak bölünmüş ve her problem için **3 farklı makine öğrenmesi algoritması** eğitilerek karşılaştırılmıştır.
"""))

cells.append(nbf.v4.new_code_cell("""# Gerekli temel ve makine öğrenmesi kütüphanelerini içe aktarıyoruz
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV

from sklearn.linear_model import LogisticRegression, Lasso
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, SVR
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay,
    mean_absolute_error, mean_squared_error, r2_score
)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["axes.unicode_minus"] = False

def veri_yukle(dosya_adi: str) -> pd.DataFrame:
    \"\"\"CSV dosyasını yerel klasör, data/ alt klasörü veya Colab /content/ yolundan okur.\"\"\"
    adaylar = [
        Path("data") / dosya_adi,
        Path(dosya_adi),
        Path("/content/data") / dosya_adi,
        Path("/content") / dosya_adi,
    ]
    for yol in adaylar:
        if yol.exists():
            return pd.read_csv(yol)
    raise FileNotFoundError(f"{dosya_adi} bulunamadı. Dosyayı çalışma dizinine yükleyiniz.")
"""))

# --- VERİ KÜMESİ 1 ---
cells.append(nbf.v4.new_markdown_cell("""---
## 1. Veri Kümesi: Iris Çiçek Türleri (`G01_Iris_Cicekleri.csv`)
- **Problem Türü:** Çok Sınıflı Sınıflandırma (`species`: 0, 1, 2)
- **Hedef Sütun:** `species`
- **Kullanılan 3 Algoritma:** Destek Vektör Makineleri (SVC - RBF), Lojistik Regresyon, Rastgele Orman
"""))

cells.append(nbf.v4.new_code_cell("""# 1.1 Veri yükleme ve yapısal inceleme
df1 = veri_yukle("G01_Iris_Cicekleri.csv")
print(f"Satır sayısı: {df1.shape[0]} | Sütun sayısı: {df1.shape[1]}")
print("Eksik değerler:\\n", df1.isnull().sum())
print("Yinelenen satır:", df1.duplicated().sum())
print("\\nHedef sınıf dağılımı (species):")
print(df1["species"].value_counts().sort_index())
df1.head()
"""))

cells.append(nbf.v4.new_code_cell("""# 1.2 %80 / %20 Eğitim-Test bölünmesi ve 3 Sınıflandırma Modelinin Eğitimi
X1 = df1.drop(columns=["species"])
y1 = df1["species"]

# Sınıf dengesini korumak için stratify=y1 kullanıyoruz
X1_train, X1_test, y1_train, y1_test = train_test_split(
    X1, y1, test_size=0.20, random_state=42, stratify=y1
)
print(f"Eğitim seti: {X1_train.shape[0]} | Test seti: {X1_test.shape[0]}")

modeller_1 = {
    "Destek Vektör Makineleri (SVC)": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", CalibratedClassifierCV(SVC(kernel="rbf", random_state=42), cv=3))
    ]),
    "Lojistik Regresyon": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42))
    ]),
    "Rastgele Orman": Pipeline([
        ("clf", RandomForestClassifier(n_estimators=200, random_state=42))
    ]),
}

cv5_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
sonuclar_1 = []

for ad, pipe in modeller_1.items():
    pipe.fit(X1_train, y1_train)
    tahmin = pipe.predict(X1_test)
    olasilik = pipe.predict_proba(X1_test)
    sonuclar_1.append({
        "Algoritma": ad,
        "Accuracy": round(accuracy_score(y1_test, tahmin), 4),
        "Precision": round(precision_score(y1_test, tahmin, average="macro"), 4),
        "Recall": round(recall_score(y1_test, tahmin, average="macro"), 4),
        "F1-Makro": round(f1_score(y1_test, tahmin, average="macro"), 4),
        "ROC-AUC": round(roc_auc_score(y1_test, olasilik, multi_class="ovr"), 4),
        "CV5-Accuracy": round(cross_val_score(pipe, X1, y1, cv=cv5_strat, scoring="accuracy").mean(), 4),
    })

tablo_1 = pd.DataFrame(sonuclar_1).sort_values(by=["F1-Makro", "ROC-AUC"], ascending=False).reset_index(drop=True)
tablo_1
"""))

cells.append(nbf.v4.new_code_cell("""# 1.3 Performans grafiği ve en iyi modelin hata matrisi
fig, axes = plt.subplots(1, 2, figsize=(11, 4.1))
melted1 = tablo_1.melt(id_vars="Algoritma", value_vars=["Accuracy", "F1-Makro", "ROC-AUC"], var_name="Metrik", value_name="Skor")
sns.barplot(data=melted1, x="Algoritma", y="Skor", hue="Metrik", ax=axes[0], palette="Blues_d")
axes[0].set_title("Veri Kümesi 1 (Iris): Model Performansı", fontweight="bold", pad=22)
axes[0].set_ylim(0.80, 1.04)
axes[0].set_xlabel("")
axes[0].tick_params(axis="x", rotation=8)
axes[0].legend(title="", fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=False)
for c in axes[0].containers:
    axes[0].bar_label(c, fmt="%.3f", fontsize=7.5, padding=2)

cm1 = confusion_matrix(y1_test, modeller_1["Destek Vektör Makineleri (SVC)"].predict(X1_test))
ConfusionMatrixDisplay(cm1, display_labels=["Setosa (0)", "Versicolor (1)", "Virginica (2)"]).plot(ax=axes[1], cmap="Blues", colorbar=False)
axes[1].grid(False)
axes[1].set_title("En İyi Model (SVC) Hata Matrisi", fontweight="bold")
axes[1].set_xlabel("Tahmin Edilen")
axes[1].set_ylabel("Gerçek")
plt.tight_layout()
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""**1. Veri Kümesi Yorumu:**  
Test kümesinde **Destek Vektör Makineleri (SVC - RBF)** (Accuracy: **0.9667**, Makro F1: **0.9666**, ROC-AUC: **0.9967**) 30 test çiçeğinin 29'unu doğru sınıflandırarak en başarılı model olmuştur. Lojistik Regresyon (%93.33) ikinci, Rastgele Orman (%90.00) üçüncü sırada yer almıştır. Iris veri kümesinde Sınıf 0 (Setosa) diğerlerinden tamamen ayrılırken, Sınıf 1 ve Sınıf 2 sınırda hafifçe iç içe geçmektedir. SVC pürüzsüz ve maksimum marjinli bir karar yüzeyi oluşturduğu için bu sınırda tekil dik eksen kesimleri kullanan Rastgele Orman'a göre daha yüksek genelleme başarısı göstermiştir.
"""))

# --- VERİ KÜMESİ 2 ---
cells.append(nbf.v4.new_markdown_cell("""---
## 2. Veri Kümesi: Şarap Kimyasal Ölçümleri (`G02_Kimyasal_Olcumler.csv`)
- **Problem Türü:** Çok Sınıflı Sınıflandırma (`wine_class`: 0, 1, 2)
- **Hedef Sütun:** `wine_class`
- **Kullanılan 3 Algoritma:** Rastgele Orman, K-En Yakın Komşu (KNN), Lojistik Regresyon
"""))

cells.append(nbf.v4.new_code_cell("""# 2.1 Veri yükleme ve inceleme
df2 = veri_yukle("G02_Kimyasal_Olcumler.csv")
print(f"Satır sayısı: {df2.shape[0]} | Sütun sayısı: {df2.shape[1]}")
print("Eksik değer:", df2.isnull().sum().sum(), "| Yinelenen satır:", df2.duplicated().sum())
print("\\nHedef sınıf dağılımı (wine_class):")
print(df2["wine_class"].value_counts().sort_index())
df2.describe().T[["min", "mean", "max"]].round(2)
"""))

cells.append(nbf.v4.new_code_cell("""# 2.2 Ölçeklendirme, %80 / %20 Eğitim-Test bölünmesi ve Modelleme
X2 = df2.drop(columns=["wine_class"])
y2 = df2["wine_class"]

X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y2, test_size=0.20, random_state=42, stratify=y2
)
print(f"Eğitim seti: {X2_train.shape[0]} | Test seti: {X2_test.shape[0]}")

# Özellikler arası ölçek farkı çok büyük (ör. proline 278-1680, phenols 0.13-0.66) olduğu için StandardScaler şarttır
modeller_2 = {
    "Rastgele Orman": Pipeline([("clf", RandomForestClassifier(n_estimators=200, random_state=42))]),
    "K-En Yakın Komşu (KNN)": Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5))]),
    "Lojistik Regresyon": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
}

sonuclar_2 = []
for ad, pipe in modeller_2.items():
    pipe.fit(X2_train, y2_train)
    tahmin = pipe.predict(X2_test)
    olasilik = pipe.predict_proba(X2_test)
    sonuclar_2.append({
        "Algoritma": ad,
        "Accuracy": round(accuracy_score(y2_test, tahmin), 4),
        "Precision": round(precision_score(y2_test, tahmin, average="macro"), 4),
        "Recall": round(recall_score(y2_test, tahmin, average="macro"), 4),
        "F1-Makro": round(f1_score(y2_test, tahmin, average="macro"), 4),
        "ROC-AUC": round(roc_auc_score(y2_test, olasilik, multi_class="ovr"), 4),
        "CV5-Accuracy": round(cross_val_score(pipe, X2, y2, cv=cv5_strat, scoring="accuracy").mean(), 4),
    })

tablo_2 = pd.DataFrame(sonuclar_2).sort_values(by=["F1-Makro", "ROC-AUC"], ascending=False).reset_index(drop=True)
tablo_2
"""))

cells.append(nbf.v4.new_code_cell("""# 2.3 Performans grafiği ve en önemli kimyasal ölçümler
fig, axes = plt.subplots(1, 2, figsize=(11, 4.1))
melted2 = tablo_2.melt(id_vars="Algoritma", value_vars=["Accuracy", "F1-Makro", "ROC-AUC"], var_name="Metrik", value_name="Skor")
sns.barplot(data=melted2, x="Algoritma", y="Skor", hue="Metrik", ax=axes[0], palette="GnBu_d")
axes[0].set_title("Veri Kümesi 2 (Şarap): Model Performansı", fontweight="bold", pad=22)
axes[0].set_ylim(0.90, 1.03)
axes[0].set_xlabel("")
axes[0].tick_params(axis="x", rotation=8)
axes[0].legend(title="", fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=False)
for c in axes[0].containers:
    axes[0].bar_label(c, fmt="%.3f", fontsize=7.5, padding=2)

rf2 = modeller_2["Rastgele Orman"].named_steps["clf"]
top8 = pd.Series(rf2.feature_importances_, index=X2.columns).sort_values(ascending=True).tail(8)
top8.plot(kind="barh", ax=axes[1], color="#1e4e8c")
axes[1].set_title("Rastgele Orman: En Önemli 8 Kimyasal Ölçüm", fontweight="bold")
axes[1].set_xlabel("Önem Skoru (Gini Azaltımı)")
for i, v in enumerate(top8.values):
    axes[1].text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=8)
axes[1].set_xlim(0, top8.max() * 1.18)
plt.tight_layout()
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""**2. Veri Kümesi Yorumu:**  
Test kümesinde **Rastgele Orman** tüm test gözlemlerini hatasız tahmin ederek **%100.00 Accuracy**, **1.0000 Makro F1** ve **1.0000 ROC-AUC** elde etmiştir. **KNN** ve **Lojistik Regresyon** da yalnızca 1 örnekte hata yaparak %97.22 doğruluk yakalamış; 5-katlı CV'de ise Lojistik Regresyon (%98.33) en yüksek ortalamaya ulaşmıştır. Şarap sınıfları kimyasal profilleriyle (`flavanoids`, `color_intensity`, `proline`, `alcohol`) çok belirgin ayrıştığı için ölçeklendirme sonrası tüm aileler son derece başarılı olmuştur.
"""))

# --- VERİ KÜMESİ 3 ---
cells.append(nbf.v4.new_markdown_cell("""---
## 3. Veri Kümesi: Diyabet İlerleme Skoru (`G03_Diyabet_Ilerleme_Verisi.csv`)
- **Problem Türü:** Regresyon (`progression_score`)
- **Hedef Sütun:** `progression_score`
- **Kullanılan 3 Algoritma:** Destek Vektör Regresyonu (SVR - RBF), Lasso Regresyon, Rastgele Orman Regresyonu
"""))

cells.append(nbf.v4.new_code_cell("""# 3.1 Veriyi yükleme ve korelasyonları inceleme
df3 = veri_yukle("G03_Diyabet_Ilerleme_Verisi.csv")
print(f"Satır sayısı: {df3.shape[0]} | Sütun sayısı: {df3.shape[1]}")
print("Eksik değer:", df3.isnull().sum().sum(), "| Yinelenen satır:", df3.duplicated().sum())
print("\\nHedef (progression_score) özet istatistikleri:")
print(df3["progression_score"].describe().round(2))
print("\\nHedef ile Pearson Korelasyonları:")
print(df3.corr()["progression_score"].sort_values().round(4))
"""))

cells.append(nbf.v4.new_code_cell("""# 3.2 %80 / %20 Eğitim-Test bölünmesi ve 3 Regresyon Modelinin Eğitimi
X3 = df3.drop(columns=["progression_score"])
y3 = df3["progression_score"]

X3_train, X3_test, y3_train, y3_test = train_test_split(
    X3, y3, test_size=0.20, random_state=42
)
print(f"Eğitim seti: {X3_train.shape[0]} | Test seti: {X3_test.shape[0]}")

modeller_3 = {
    "Destek Vektör Regresyonu (SVR)": Pipeline([("scaler", StandardScaler()), ("reg", SVR(kernel="rbf", C=50))]),
    "Lasso Regresyon": Pipeline([("scaler", StandardScaler()), ("reg", Lasso(alpha=1.0, random_state=42))]),
    "Rastgele Orman Regresyonu": Pipeline([("reg", RandomForestRegressor(n_estimators=200, random_state=42))]),
}

kf5 = KFold(n_splits=5, shuffle=True, random_state=42)
sonuclar_3 = []

for ad, pipe in modeller_3.items():
    pipe.fit(X3_train, y3_train)
    tahmin = pipe.predict(X3_test)
    sonuclar_3.append({
        "Algoritma": ad,
        "MAE": round(mean_absolute_error(y3_test, tahmin), 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(y3_test, tahmin))), 2),
        "R2": round(r2_score(y3_test, tahmin), 4),
        "CV5-MAE": round(-cross_val_score(pipe, X3, y3, cv=kf5, scoring="neg_mean_absolute_error").mean(), 2),
        "CV5-R2": round(cross_val_score(pipe, X3, y3, cv=kf5, scoring="r2").mean(), 4),
    })

tablo_3 = pd.DataFrame(sonuclar_3).sort_values(by="R2", ascending=False).reset_index(drop=True)
tablo_3
"""))

cells.append(nbf.v4.new_code_cell("""# 3.3 Regresyon hata karşılaştırması ve Gerçek vs Tahmin grafiği
fig, axes = plt.subplots(1, 2, figsize=(11, 4.1))
x_pos = np.arange(len(tablo_3))
w = 0.36
axes[0].bar(x_pos - w/2, tablo_3["MAE"], w, label="MAE", color="#2b6cb0")
axes[0].bar(x_pos + w/2, tablo_3["RMSE"], w, label="RMSE", color="#90cdf4")
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(["SVR (RBF)", "Lasso Regresyon", "Rastgele Orman"], fontsize=8.5)
axes[0].set_ylabel("Hata Miktarı")
axes[0].set_ylim(0, 64)
axes[0].set_title("Veri Kümesi 3 (Diyabet): Hata Karşılaştırması", fontweight="bold")
axes[0].legend()
for c in axes[0].containers:
    axes[0].bar_label(c, fmt="%.1f", fontsize=8, padding=2)

y3_pred_best = modeller_3["Destek Vektör Regresyonu (SVR)"].predict(X3_test)
axes[1].scatter(y3_test, y3_pred_best, alpha=0.8, color="#1e4e8c", edgecolors="white", s=42, label="Tahminler")
lim = max(y3_test.max(), y3_pred_best.max()) * 1.05
axes[1].plot([0, lim], [0, lim], "r--", lw=1.4, label="İdeal Doğru (y = x)")
axes[1].set_title("SVR: Gerçek vs Tahmin (R² = 0.5260)", fontweight="bold")
axes[1].set_xlabel("Gerçek İlerleme Skoru")
axes[1].set_ylabel("Tahmin Edilen Skor")
axes[1].legend()
plt.tight_layout()
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""**3. Veri Kümesi Yorumu:**  
Test kümesinde **Destek Vektör Regresyonu (SVR - RBF)** en düşük hataları (**MAE = 39.14**, **RMSE = 50.12**) ve en yüksek açıklayıcılığı (**R² = 0.5260**) elde etmiştir. **Lasso Regresyon** ikinci sırada yer alırken (R² = 0.4669), 5-katlı çapraz doğrulamada en yüksek kararlılığa (**CV5-R² = 0.4799**) ulaşmıştır. **Rastgele Orman** ise her iki değerlendirmede de geride kalmıştır (R² = 0.4402, CV5-R² = 0.4274). Bunun nedeni diyabet ilerlemesinde veri kümesi dışındaki biyolojik/yaşam tarzı faktörlerinden kaynaklanan yüksek gürültü ve kan serumu değişkenleri (`s1`–`s6`) arasındaki çoklu doğrusallıktır: ağaç tabanlı Rastgele Orman gürültüyü ezberlemeye yatkınken, Lasso L1 düzenlileştirmesiyle gereksiz değişkenleri eleyip kararlılığı artırmış, SVR ise pürüzsüz çekirdek fonksiyonu ile doğrusal olmayan ilişkileri gürültüye kapılmadan yakalamıştır.
"""))

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}

out_path = BASE_DIR / "Guncel_YZ_Odev.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Notebook oluşturuldu: {out_path}")
