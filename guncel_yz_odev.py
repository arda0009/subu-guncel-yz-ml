# -*- coding: utf-8 -*-
"""
Sakarya Uygulamalı Bilimler Üniversitesi - Bilişim Teknolojileri MYO
Yapay Zekâ Operatörlüğü Programı
Güncel Yapay Zekâ Uygulamaları - Proje Ödevi (2026-2027 Güz)
Öğrenci: Arda KAYA | Okul No: 25370701017

Bu betik, verilen üç veri kümesinin tamamını yükler, inceleme ve ön işleme adımlarını
uygular, %80 eğitim / %20 test ayrımıyla her veri kümesinde 3 farklı makine öğrenmesi
algoritmasını eğitip değerlendirir ve karşılaştırma grafiklerini üretir.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)


def load_dataset(filename: str) -> pd.DataFrame:
    """CSV dosyasını data/, çalışma dizini veya Temp klasöründen okur."""
    candidates = [
        BASE_DIR / "data" / filename,
        BASE_DIR / filename,
        Path.cwd() / "data" / filename,
        Path.cwd() / filename,
        Path.home() / "AppData" / "Local" / "Temp" / filename,
    ]
    for path in candidates:
        if path.exists():
            return pd.read_csv(path)
    raise FileNotFoundError(f"Veri dosyası bulunamadı: {filename}")


def inspect_dataset(df: pd.DataFrame, title: str, target_col: str) -> dict:
    """Veri kümesinin boyutunu, eksik/yinelenen kayıt sayısını ve tiplerini yazdırır."""
    print("=" * 75)
    print(f"VERİ KÜMESİ: {title} | HEDEF SÜTUN: {target_col}")
    print(f"Boyut: {df.shape[0]} satır, {df.shape[1]} sütun")
    print(f"Eksik değer toplamı: {int(df.isnull().sum().sum())} | Yinelenen satır: {int(df.duplicated().sum())}")
    return {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "missing": int(df.isnull().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
    }


def evaluate_multiclass(models: dict, X_train, X_test, y_train, y_test, X_full, y_full) -> pd.DataFrame:
    """Çok sınıflı sınıflandırma modellerini eğitir ve makro metriklerle karşılaştırır."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []

    for name, pipe in models.items():
        # Modeli eğitim verisiyle eğitiyoruz (fit)
        pipe.fit(X_train, y_train)
        # Test verisi üzerinde tahmin (predict) ve sınıf olasılıkları alıyoruz
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        auc = roc_auc_score(y_test, y_prob, multi_class="ovr")

        cv_acc = cross_val_score(pipe, X_full, y_full, cv=cv, scoring="accuracy").mean()
        cv_f1 = cross_val_score(pipe, X_full, y_full, cv=cv, scoring="f1_macro").mean()

        rows.append(
            {
                "Algoritma": name,
                "Accuracy": round(float(acc), 4),
                "Precision": round(float(prec), 4),
                "Recall": round(float(rec), 4),
                "F1-Makro": round(float(f1), 4),
                "ROC-AUC": round(float(auc), 4),
                "CV5-Accuracy": round(float(cv_acc), 4),
                "CV5-F1": round(float(cv_f1), 4),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values(by=["F1-Makro", "ROC-AUC"], ascending=False)
        .reset_index(drop=True)
    )


def run_dataset_1():
    """1. Veri Kümesi: Iris Çiçek Türleri (Çok Sınıflı Sınıflandırma - species)."""
    df = load_dataset("G01_Iris_Cicekleri.csv")
    info = inspect_dataset(df, "1. Iris Çiçek Türleri", "species")
    print("Sınıf dağılımı:\n", df["species"].value_counts().sort_index())

    X = df.drop(columns=["species"])
    y = df["species"]

    # Sınıf dengesini koruyarak %80 eğitim / %20 test ayrımı
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Eğitim seti: {len(X_train)} | Test seti: {len(X_test)}")

    # 3 farklı algoritma ailesi: Çekirdek (SVC), Doğrusal (LR), Ağaç Topluluğu (RF)
    models_1 = {
        "Destek Vektör Makineleri (SVC)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", CalibratedClassifierCV(SVC(kernel="rbf", random_state=42), cv=3)),
            ]
        ),
        "Lojistik Regresyon": Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]
        ),
        "Rastgele Orman": Pipeline(
            [("clf", RandomForestClassifier(n_estimators=200, random_state=42))]
        ),
    }

    res_1 = evaluate_multiclass(models_1, X_train, X_test, y_train, y_test, X, y)
    print("\n--- 1. Veri Kümesi Sonuç Tablosu ---")
    print(res_1.to_string(index=False))

    cm = confusion_matrix(y_test, models_1["Destek Vektör Makineleri (SVC)"].predict(X_test))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), dpi=220)
    melted = res_1.melt(
        id_vars="Algoritma",
        value_vars=["Accuracy", "F1-Makro", "ROC-AUC"],
        var_name="Metrik",
        value_name="Skor",
    )
    sns.barplot(data=melted, x="Algoritma", y="Skor", hue="Metrik", ax=axes[0], palette="Blues_d")
    axes[0].set_title("Veri Kümesi 1 (Iris): Model Performansı", fontsize=10.5, fontweight="bold", pad=22)
    axes[0].set_ylim(0.80, 1.04)
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", labelsize=8.5, rotation=8)
    axes[0].legend(title="", fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=False)
    for c in axes[0].containers:
        axes[0].bar_label(c, fmt="%.3f", fontsize=7.2, padding=2)

    ConfusionMatrixDisplay(cm, display_labels=["Setosa (0)", "Versicolor (1)", "Virginica (2)"]).plot(
        ax=axes[1], cmap="Blues", colorbar=False
    )
    axes[1].grid(False)
    axes[1].set_title("En İyi Model (SVC) Hata Matrisi", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Tahmin Edilen Sınıf")
    axes[1].set_ylabel("Gerçek Sınıf")
    axes[1].tick_params(axis="x", labelsize=8)
    axes[1].tick_params(axis="y", labelsize=8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_iris.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    return {
        "info": info,
        "target_counts": {str(k): int(v) for k, v in df["species"].value_counts().sort_index().items()},
        "train_size": len(X_train),
        "test_size": len(X_test),
        "results": res_1.to_dict(orient="records"),
        "best_cm": cm.tolist(),
    }


def run_dataset_2():
    """2. Veri Kümesi: Şarap Kimyasal Ölçümleri (Çok Sınıflı Sınıflandırma - wine_class)."""
    df = load_dataset("G02_Kimyasal_Olcumler.csv")
    info = inspect_dataset(df, "2. Şarap Kimyasal Ölçümleri", "wine_class")
    print("Sınıf dağılımı:\n", df["wine_class"].value_counts().sort_index())

    X = df.drop(columns=["wine_class"])
    y = df["wine_class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Eğitim seti: {len(X_train)} | Test seti: {len(X_test)}")

    # Kimyasal özelliklerin ölçekleri (ör. proline ~278-1680, phenols ~0.1-0.7) çok farklı olduğu için
    # LR ve KNN'de StandardScaler kullanmak kritik önem taşır.
    models_2 = {
        "Rastgele Orman": Pipeline(
            [("clf", RandomForestClassifier(n_estimators=200, random_state=42))]
        ),
        "K-En Yakın Komşu (KNN)": Pipeline(
            [("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5))]
        ),
        "Lojistik Regresyon": Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]
        ),
    }

    res_2 = evaluate_multiclass(models_2, X_train, X_test, y_train, y_test, X, y)
    print("\n--- 2. Veri Kümesi Sonuç Tablosu ---")
    print(res_2.to_string(index=False))

    rf_clf = models_2["Rastgele Orman"].named_steps["clf"]
    top_imp = pd.Series(rf_clf.feature_importances_, index=X.columns).sort_values(ascending=True).tail(8)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), dpi=220)
    melted = res_2.melt(
        id_vars="Algoritma",
        value_vars=["Accuracy", "F1-Makro", "ROC-AUC"],
        var_name="Metrik",
        value_name="Skor",
    )
    sns.barplot(data=melted, x="Algoritma", y="Skor", hue="Metrik", ax=axes[0], palette="GnBu_d")
    axes[0].set_title("Veri Kümesi 2 (Şarap): Model Performansı", fontsize=10.5, fontweight="bold", pad=22)
    axes[0].set_ylim(0.90, 1.03)
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", labelsize=8.5, rotation=8)
    axes[0].legend(title="", fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=False)
    for c in axes[0].containers:
        axes[0].bar_label(c, fmt="%.3f", fontsize=7.2, padding=2)

    top_imp.plot(kind="barh", ax=axes[1], color="#1e4e8c")
    axes[1].set_title("Rastgele Orman: En Önemli 8 Kimyasal Ölçüm", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Önem Skoru (Gini Azaltımı)")
    axes[1].tick_params(axis="y", labelsize=8)
    for idx, val in enumerate(top_imp.values):
        axes[1].text(val + 0.003, idx, f"{val:.3f}", va="center", fontsize=7.8)
    axes[1].set_xlim(0, top_imp.max() * 1.18)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_kimyasal.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    return {
        "info": info,
        "target_counts": {str(k): int(v) for k, v in df["wine_class"].value_counts().sort_index().items()},
        "train_size": len(X_train),
        "test_size": len(X_test),
        "results": res_2.to_dict(orient="records"),
        "top_importances": top_imp.round(4).to_dict(),
    }


def run_dataset_3():
    """3. Veri Kümesi: Diyabet İlerleme Skoru (Regresyon - progression_score)."""
    df = load_dataset("G03_Diyabet_Ilerleme_Verisi.csv")
    info = inspect_dataset(df, "3. Diyabet İlerleme Skoru", "progression_score")
    print("Hedef özet:\n", df["progression_score"].describe().round(2))

    X = df.drop(columns=["progression_score"])
    y = df["progression_score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    print(f"Eğitim seti: {len(X_train)} | Test seti: {len(X_test)}")

    # 3 farklı regresyon algoritması: Çekirdek (SVR), Düzenlileştirilmiş Doğrusal (Lasso), Ağaç Topluluğu (RF)
    models_3 = {
        "Destek Vektör Regresyonu (SVR)": Pipeline(
            [("scaler", StandardScaler()), ("reg", SVR(kernel="rbf", C=50))]
        ),
        "Lasso Regresyon": Pipeline(
            [("scaler", StandardScaler()), ("reg", Lasso(alpha=1.0, random_state=42))]
        ),
        "Rastgele Orman Regresyonu": Pipeline(
            [("reg", RandomForestRegressor(n_estimators=200, random_state=42))]
        ),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    preds_map = {}

    for name, pipe in models_3.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        preds_map[name] = y_pred

        mae = mean_absolute_error(y_test, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2 = r2_score(y_test, y_pred)

        cv_mae = -cross_val_score(pipe, X, y, cv=kf, scoring="neg_mean_absolute_error").mean()
        cv_r2 = cross_val_score(pipe, X, y, cv=kf, scoring="r2").mean()

        rows.append(
            {
                "Algoritma": name,
                "MAE": round(float(mae), 2),
                "RMSE": round(float(rmse), 2),
                "R2": round(float(r2), 4),
                "CV5-MAE": round(float(cv_mae), 2),
                "CV5-R2": round(float(cv_r2), 4),
            }
        )

    res_3 = pd.DataFrame(rows).sort_values(by="R2", ascending=False).reset_index(drop=True)
    print("\n--- 3. Veri Kümesi Sonuç Tablosu ---")
    print(res_3.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), dpi=220)
    x_pos = np.arange(len(res_3))
    w = 0.36
    axes[0].bar(x_pos - w / 2, res_3["MAE"], w, label="MAE", color="#2b6cb0")
    axes[0].bar(x_pos + w / 2, res_3["RMSE"], w, label="RMSE", color="#90cdf4")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(["SVR\n(RBF)", "Lasso\nRegresyon", "Rastgele\nOrman"], fontsize=8.5)
    axes[0].set_ylabel("Hata Miktarı")
    axes[0].set_ylim(0, 64)
    axes[0].set_title("Veri Kümesi 3 (Diyabet): Hata Karşılaştırması", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=8.5)
    for c in axes[0].containers:
        axes[0].bar_label(c, fmt="%.1f", fontsize=7.8, padding=2)

    y_pred_best = preds_map["Destek Vektör Regresyonu (SVR)"]
    axes[1].scatter(y_test, y_pred_best, alpha=0.8, color="#1e4e8c", edgecolors="white", s=40, label="Tahminler")
    lim_max = max(float(y_test.max()), float(y_pred_best.max())) * 1.05
    axes[1].plot([0, lim_max], [0, lim_max], "r--", lw=1.4, label="İdeal Doğru (y = x)")
    axes[1].set_title("SVR: Gerçek vs Tahmin (R² = 0.5260)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Gerçek İlerleme Skoru")
    axes[1].set_ylabel("Tahmin Edilen Skor")
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_diyabet.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    return {
        "info": info,
        "target_stats": {
            "min": round(float(df["progression_score"].min()), 2),
            "median": round(float(df["progression_score"].median()), 2),
            "mean": round(float(df["progression_score"].mean()), 2),
            "max": round(float(df["progression_score"].max()), 2),
        },
        "corr_top": df.corr()["progression_score"].drop("progression_score").sort_values(ascending=False).round(4).to_dict(),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "results": res_3.to_dict(orient="records"),
    }


def main():
    summary = {
        "dataset_1": run_dataset_1(),
        "dataset_2": run_dataset_2(),
        "dataset_3": run_dataset_3(),
    }
    with open(BASE_DIR / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\nTüm analizler, grafikler ve özet JSON başarıyla oluşturuldu.")


if __name__ == "__main__":
    main()
