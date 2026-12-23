# Güncel Yapay Zekâ Uygulamaları — Çoklu Veri Kümesi ML Karşılaştırma Sistemi

Sakarya Uygulamalı Bilimler Üniversitesi (SUBÜ) Yapay Zekâ Operatörlüğü programı kapsamında geliştirilen makine öğrenmesi karşılaştırma ve analiz projesidir.

## Kapsam ve Veri Kümeleri
1. **Iris Çiçek Türleri (`G01_Iris_Cicekleri.csv`):** 150 kayıt, çok sınıflı sınıflandırma — RBF-SVC (%96,67 Accuracy), Lojistik Regresyon, Rastgele Orman.
2. **Şarap Kimyasal Ölçümleri (`G02_Kimyasal_Olcumler.csv`):** 178 kayıt, çok sınıflı sınıflandırma — Rastgele Orman (%100 test doğruluğu, 5-katlı CV: %97,75), KNN, Lojistik Regresyon.
3. **Diyabet İlerleme Verisi (`G03_Diyabet_Ilerleme_Verisi.csv`):** 442 kayıt, regresyon — SVR (R² = 0,5260), Lasso Regresyon, Rastgele Orman Regresyonu.

## Kullanılan Yöntemler
- `StandardScaler` ve `Pipeline` ile veri sızıntısız ön işleme
- %80 eğitim / %20 test ayrımı (`stratify=y` destekli) + 5-katlı çapraz doğrulama (`StratifiedKFold`, `KFold`)
- Otomatik hata matrisi, özellik önem düzeyi ve performans grafikleri (`figures/`)

## Çalıştırma
```bash
pip install -r requirements.txt
python guncel_yz_odev.py
```
