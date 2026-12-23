# -*- coding: utf-8 -*-
"""
results_summary.json, figures/*.png ve cover_clean_bg.png dosyalarından
SUBÜ kapaklı 5 sayfalık PDF raporu üretir (1 kapak + 4 içerik sayfası).
"""

import base64
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"

with open(BASE_DIR / "results_summary.json", "r", encoding="utf-8") as f:
    summary = json.load(f)


def img_to_b64(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


fig1_b64 = img_to_b64(FIG_DIR / "fig1_iris.png")
fig2_b64 = img_to_b64(FIG_DIR / "fig2_kimyasal.png")
fig3_b64 = img_to_b64(FIG_DIR / "fig3_diyabet.png")
cover_b64 = img_to_b64(BASE_DIR / "cover_clean_bg.png")

d1 = summary["dataset_1"]
d2 = summary["dataset_2"]
d3 = summary["dataset_3"]


def fmt_rows_cls(rows):
    html_rows = []
    for idx, r in enumerate(rows):
        cls = ' class="best-row"' if idx == 0 else ""
        html_rows.append(
            f"<tr{cls}>"
            f"<td>{r['Algoritma']}</td>"
            f"<td>{r['Accuracy']:.4f}</td>"
            f"<td>{r['Precision']:.4f}</td>"
            f"<td>{r['Recall']:.4f}</td>"
            f"<td>{r['F1-Makro']:.4f}</td>"
            f"<td>{r['ROC-AUC']:.4f}</td>"
            f"<td>{r['CV5-Accuracy']:.4f}</td>"
            f"</tr>"
        )
    return "\n".join(html_rows)


def fmt_rows_reg(rows):
    html_rows = []
    for idx, r in enumerate(rows):
        cls = ' class="best-row"' if idx == 0 else ""
        html_rows.append(
            f"<tr{cls}>"
            f"<td>{r['Algoritma']}</td>"
            f"<td>{r['MAE']:.2f}</td>"
            f"<td>{r['RMSE']:.2f}</td>"
            f"<td>{r['R2']:.4f}</td>"
            f"<td>{r['CV5-MAE']:.2f}</td>"
            f"<td>{r['CV5-R2']:.4f}</td>"
            f"</tr>"
        )
    return "\n".join(html_rows)


html_content = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>Güncel Yapay Zekâ Uygulamaları - Proje Ödevi Raporu</title>
<style>
  @page {{
    size: A4;
    margin: 10.5mm 13mm 11mm 13mm;
  }}
  @page cover {{
    size: A4;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
  }}
  .cover-page {{
    page: cover;
    page-break-after: always;
    position: relative;
    width: 210mm;
    height: 297mm;
    overflow: hidden;
  }}
  .cover-bg {{
    width: 100%;
    height: 100%;
    object-fit: fill;
    display: block;
  }}
  .cover-term {{
    position: absolute;
    top: 41.8%;
    left: 0;
    right: 0;
    text-align: center;
    font-size: 11.5pt;
    font-weight: 700;
    color: #0b2e6b;
    letter-spacing: 0.6px;
  }}
  .cover-title-wrap {{
    position: absolute;
    top: 47.6%;
    left: 0;
    right: 0;
    text-align: center;
  }}
  .cover-course {{
    font-size: 15pt;
    font-weight: 700;
    color: #0b3b91;
    margin-bottom: 4px;
    letter-spacing: 0.3px;
  }}
  .cover-main {{
    font-size: 29pt;
    font-weight: 800;
    color: #0d47a1;
    letter-spacing: 1px;
    line-height: 1.05;
  }}
  .cover-bar {{
    width: 58px;
    height: 5px;
    background: #0d47a1;
    margin: 8px auto 0 auto;
    border-radius: 2px;
  }}
  .cover-student {{
    position: absolute;
    top: 61.8%;
    left: 11.8%;
    width: 76%;
    color: #0b2e6b;
  }}
  .cover-student-hd {{
    font-size: 11.5pt;
    font-weight: 700;
    margin-bottom: 8px;
  }}
  .cover-info-table {{
    border-collapse: collapse;
    width: auto;
    margin: 0;
    font-size: 11pt;
  }}
  .cover-info-table td {{
    border: none !important;
    background: transparent !important;
    padding: 3px 8px 3px 0;
    color: #0b2e6b;
    font-weight: 500;
  }}
  .cover-info-table td.lbl {{
    width: 115px;
    font-weight: 600;
  }}
  body {{
    font-family: "Segoe UI", "Calibri", Arial, sans-serif;
    font-size: 9.0pt;
    line-height: 1.38;
    color: #1e293b;
    margin: 0;
    padding: 0;
  }}
  .page {{
    page-break-after: always;
  }}
  .page:last-child {{
    page-break-after: auto;
  }}
  .header-banner {{
    background: linear-gradient(135deg, #0f2942 0%, #1d4ed8 100%);
    color: #ffffff;
    padding: 10px 16px;
    border-radius: 7px;
    margin-bottom: 8px;
  }}
  .header-uni {{
    font-size: 8.2pt;
    letter-spacing: 0.4px;
    opacity: 0.92;
    font-weight: 600;
    text-transform: uppercase;
  }}
  .header-title {{
    font-size: 13.6pt;
    font-weight: 700;
    margin: 2px 0 1px 0;
  }}
  .header-sub {{
    font-size: 8.4pt;
    opacity: 0.9;
  }}
  h2 {{
    font-size: 10.9pt;
    color: #0f2942;
    border-bottom: 2px solid #2563eb;
    padding-bottom: 2px;
    margin: 7px 0 5px 0;
  }}
  h3 {{
    font-size: 9.8pt;
    color: #1e3a8a;
    margin: 7px 0 3px 0;
  }}
  p {{
    margin: 0 0 5px 0;
    text-align: left;
  }}
  ul {{
    margin: 2px 0 6px 0;
    padding-left: 17px;
  }}
  li {{
    margin-bottom: 2px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 5px 0 6px 0;
    font-size: 8.3pt;
  }}
  th {{
    background-color: #1e3a8a;
    color: #ffffff;
    font-weight: 600;
    text-align: left;
    padding: 4.5px 6px;
    border: 1px solid #cbd5e1;
  }}
  td {{
    padding: 4px 6px;
    border: 1px solid #cbd5e1;
  }}
  tr:nth-child(even) td {{
    background-color: #f8fafc;
  }}
  tr.best-row td {{
    background-color: #eff6ff;
    font-weight: 600;
    color: #0f2942;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 7px;
    margin: 4px 0 6px 0;
  }}
  .kpi-card {{
    background: #f1f5f9;
    border-left: 3.5px solid #2563eb;
    padding: 4px 7px;
    border-radius: 4px;
  }}
  .kpi-label {{
    font-size: 7.5pt;
    color: #475569;
    text-transform: uppercase;
    font-weight: 600;
  }}
  .kpi-val {{
    font-size: 10.2pt;
    font-weight: 700;
    color: #0f172a;
    margin-top: 1px;
  }}
  .fig-box {{
    text-align: center;
    margin: 5px 0 6px 0;
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 5px;
    padding: 5px;
  }}
  .fig-box img {{
    max-width: 100%;
    max-height: 210px;
    height: auto;
  }}
  .fig-caption {{
    font-size: 7.8pt;
    color: #475569;
    margin-top: 2px;
  }}
  .comment-box {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 4px solid #0284c7;
    padding: 7px 10px;
    border-radius: 4px;
    margin-top: 5px;
  }}
  .comment-title {{
    font-weight: 700;
    color: #0369a1;
    font-size: 9.2pt;
    margin-bottom: 3px;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }}
  code {{
    font-family: Consolas, monospace;
    background: #e2e8f0;
    padding: 0.5px 3.5px;
    border-radius: 3px;
    font-size: 8.3pt;
  }}
  .footer-note {{
    margin-top: 10px;
    font-size: 8pt;
    color: #64748b;
    border-top: 1px solid #e2e8f0;
    padding-top: 5px;
    text-align: center;
  }}
</style>
</head>
<body>

<!-- KAPAK SAYFASI -->
<div class="cover-page">
  <img src="{cover_b64}" class="cover-bg" alt="SUBÜ Kapak">
  <div class="cover-term">2026 - 2027 | GÜZ</div>
  <div class="cover-title-wrap">
    <div class="cover-course">GÜNCEL YAPAY ZEKÂ UYGULAMALARI</div>
    <div class="cover-main">PROJE ÖDEVİ</div>
    <div class="cover-bar"></div>
  </div>
  <div class="cover-student">
    <div class="cover-student-hd">Öğrencinin</div>
    <table class="cover-info-table">
      <tr><td class="lbl">Adı Soyadı</td><td>: Arda KAYA</td></tr>
      <tr><td class="lbl">Programı</td><td>: Yapay Zekâ Operatörlüğü</td></tr>
      <tr><td class="lbl">Dersi</td><td>: Güncel Yapay Zekâ Uygulamaları</td></tr>
      <tr><td class="lbl">Okul No</td><td>: 25370701017</td></tr>
    </table>
  </div>
</div>

<!-- SAYFA 1 (İçerik) -->
<div class="page">
  <div class="header-banner">
    <div class="header-uni">Sakarya Uygulamalı Bilimler Üniversitesi &bull; Bilişim Teknolojileri MYO &bull; Yapay Zekâ Operatörlüğü</div>
    <div class="header-title">Güncel Yapay Zekâ Uygulamaları – Proje Ödevi Raporu</div>
    <div class="header-sub">2026–2027 Güz Dönemi &bull; Arda KAYA (25370701017) &bull; Üç Veri Kümesinde Sınıflandırma ve Regresyon Analizi</div>
  </div>

  <h2>1. Çalışmanın Amacı ve Genel Metodoloji</h2>
  <p>
    Bu çalışmada, verilen üç farklı CSV veri kümesinin tamamı Python (<code>pandas</code>, <code>scikit-learn</code>) ile incelenmiş; ikisi çok sınıflı sınıflandırma ve biri regresyon olmak üzere toplam <strong>9 farklı model denemesi</strong> (her veri kümesinde 3 farklı algoritma ailesi) gerçekleştirilmiştir. Tüm deneylerde tekrarlanabilirlik için <code>random_state=42</code> sabitlenmiş ve veriler <strong>%80 eğitim / %20 test</strong> oranında bölünmüştür.
  </p>
  <ul>
    <li><strong>Veri Hazırlığı ve Sızıntı Önleme:</strong> Eksik değer ve yinelenen kayıt kontrolü yapılmıştır. Değişken ölçeklerinin farklı olduğu veri kümelerinde (özellikle Şarap kimyasal ölçümleri) <code>StandardScaler</code>, <code>Pipeline</code> içine alınarak yalnızca eğitim verisi üzerinden öğrenilmiştir.</li>
    <li><strong>Değerlendirme Yaklaşımı:</strong> Çok sınıflı sınıflandırmalarda sınıf dağılımını korumak için <code>stratify=y</code> kullanılmış; Accuracy, Makro Precision/Recall/F1-Skor ve OvR ROC-AUC hesaplanmıştır. Regresyonda MAE, RMSE ve R² metriklerine ek olarak 5-katlı çapraz doğrulama (CV5) raporlanmıştır.</li>
  </ul>

  <table>
    <thead>
      <tr>
        <th>Veri Kümesi</th>
        <th>Boyut</th>
        <th>Hedef Sütun</th>
        <th>Problem Türü</th>
        <th>En Başarılı Model (Test)</th>
        <th>Öne Çıkan Metrikler</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>1. Iris Çiçek Türleri</td>
        <td>150 &times; 5</td>
        <td><code>species</code></td>
        <td>Sınıflandırma (3 sınıf)</td>
        <td>Destek Vektör Makineleri (SVC)</td>
        <td>Acc: 0.9667 &bull; F1: 0.9666 &bull; AUC: 0.9933</td>
      </tr>
      <tr>
        <td>2. Şarap Kimyasal Ölçümleri</td>
        <td>178 &times; 14</td>
        <td><code>wine_class</code></td>
        <td>Sınıflandırma (3 sınıf)</td>
        <td>Rastgele Orman</td>
        <td>Acc: 1.0000 &bull; F1: 1.0000 &bull; AUC: 1.0000</td>
      </tr>
      <tr>
        <td>3. Diyabet İlerleme Skoru</td>
        <td>442 &times; 11</td>
        <td><code>progression_score</code></td>
        <td>Regresyon</td>
        <td>Destek Vektör Regresyonu (SVR)</td>
        <td>MAE: 39.14 &bull; RMSE: 50.12 &bull; R²: 0.5260</td>
      </tr>
    </tbody>
  </table>

  <h2>2. Veri Kümesi 1: Iris Çiçek Türleri (<code>G01_Iris_Cicekleri.csv</code>)</h2>
  <div class="kpi-grid">
    <div class="kpi-card"><div class="kpi-label">Satır / Sütun</div><div class="kpi-val">{d1['info']['rows']} &times; {d1['info']['cols']}</div></div>
    <div class="kpi-card"><div class="kpi-label">Eksik / Yinelenen</div><div class="kpi-val">{d1['info']['missing']} / {d1['info']['duplicates']}</div></div>
    <div class="kpi-card"><div class="kpi-label">Sınıf Dağılımı (0/1/2)</div><div class="kpi-val">50 / 50 / 50</div></div>
    <div class="kpi-card"><div class="kpi-label">Eğitim / Test</div><div class="kpi-val">{d1['train_size']} / {d1['test_size']}</div></div>
  </div>
  <p>
    Dört sayısal morfolojik özellik (<code>sepal length</code>, <code>sepal width</code>, <code>petal length</code>, <code>petal width</code>) kullanılarak üç Iris türü (<code>species</code>: 0, 1, 2) sınıflandırılmaktadır. Sınıflar tamamen dengelidir (her türden 50'şer örnek). <strong>Destek Vektör Makineleri (SVC - RBF)</strong>, <strong>Lojistik Regresyon</strong> ve <strong>Rastgele Orman</strong> denenmiştir.
  </p>

  <table>
    <thead>
      <tr>
        <th>Algoritma</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1-Makro</th><th>ROC-AUC</th><th>CV5-Acc</th>
      </tr>
    </thead>
    <tbody>
      {fmt_rows_cls(d1['results'])}
    </tbody>
  </table>

  <div class="fig-box">
    <img src="{fig1_b64}" alt="Veri Kümesi 1 Grafiği" style="max-height:132px;">
    <div class="fig-caption">Şekil 1: Iris veri kümesinde 3 algoritmanın metrik karşılaştırması ve en iyi modelin (SVC) hata matrisi.</div>
  </div>

  <div class="comment-box">
    <div class="comment-title">Değerlendirme ve Yorum (1. Veri Kümesi)</div>
    <p style="margin-bottom:0;">
      Test kümesinde <strong>SVC (RBF çekirdeği)</strong> <strong>%96.67 Accuracy</strong> (30 test çiçeğinden 29'u doğru) ve <strong>0.9666 Makro F1</strong> ile birinci olmuştur. Lojistik Regresyon (%93.33) ikinci, Rastgele Orman (%90.00) ise üçüncü sırada kalmıştır. Iris verisinde Sınıf 0 (Setosa) taç yaprak ölçüleriyle diğerlerinden keskin biçimde ayrılırken, Sınıf 1 ve Sınıf 2 sınırda kısmen örtüşmektedir. SVC, maksimum marjinli ve pürüzsüz bir karar sınırı oluşturduğu için bu geçiş bölgesini yalnızca 1 hatayla ayırmıştır. Rastgele Orman'ın dik eksen bölünmeleri 120 eğitim örneğinde sınırda hafif aşırı uyum yaratmış; buna karşın 5-katlı CV'de Rastgele Orman (%96.00) da yüksek ortalamasını korumuştur.
    </p>
  </div>
</div>

<!-- SAYFA 2 (İçerik) -->
<div class="page">
  <h2>3. Veri Kümesi 2: Şarap Kimyasal Ölçümleri (<code>G02_Kimyasal_Olcumler.csv</code>)</h2>
  <div class="kpi-grid">
    <div class="kpi-card"><div class="kpi-label">Satır / Sütun</div><div class="kpi-val">{d2['info']['rows']} &times; {d2['info']['cols']}</div></div>
    <div class="kpi-card"><div class="kpi-label">Eksik / Yinelenen</div><div class="kpi-val">{d2['info']['missing']} / {d2['info']['duplicates']}</div></div>
    <div class="kpi-card"><div class="kpi-label">Sınıf Dağılımı (0/1/2)</div><div class="kpi-val">59 / 71 / 48</div></div>
    <div class="kpi-card"><div class="kpi-label">Eğitim / Test</div><div class="kpi-val">{d2['train_size']} / {d2['test_size']}</div></div>
  </div>
  <p>
    Bu veri kümesinde aynı bölgedeki üç farklı şarap üreticisine ait 13 kimyasal ölçüm (<code>alcohol</code>, <code>flavanoids</code>, <code>color_intensity</code>, <code>proline</code> vb.) üzerinden <code>wine_class</code> tahmin edilmektedir. Eksik veri yoktur; ancak değişken aralıkları çok farklıdır (ör. <code>proline</code> 278–1680 iken <code>nonflavanoid_phenols</code> 0.13–0.66 arasındadır). Bu nedenle mesafe ve doğrusal modellerde <code>StandardScaler</code> uygulanmıştır. <strong>Rastgele Orman</strong>, <strong>K-En Yakın Komşu (KNN)</strong> ve <strong>Lojistik Regresyon</strong> seçilmiştir.
  </p>

  <table>
    <thead>
      <tr>
        <th>Algoritma</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1-Makro</th><th>ROC-AUC</th><th>CV5-Acc</th>
      </tr>
    </thead>
    <tbody>
      {fmt_rows_cls(d2['results'])}
    </tbody>
  </table>

  <div class="fig-box">
    <img src="{fig2_b64}" alt="Veri Kümesi 2 Grafiği" style="max-height:215px;">
    <div class="fig-caption">Şekil 2: Şarap veri kümesi model performansları (sol) ve Rastgele Orman modeline göre en ayırt edici 8 kimyasal ölçüm (sağ).</div>
  </div>

  <div class="comment-box">
    <div class="comment-title">Değerlendirme ve Yorum (2. Veri Kümesi)</div>
    <p>
      Test setindeki 36 örneğin tamamını doğru sınıflandıran <strong>Rastgele Orman</strong>, <strong>%100.00 Accuracy</strong>, <strong>1.0000 Makro F1</strong> ve <strong>1.0000 ROC-AUC</strong> ile test başarısında zirveye çıkmıştır. <strong>KNN</strong> ve <strong>Lojistik Regresyon</strong> da yalnızca tek bir örnekte hata yaparak %97.22 doğruluk elde etmiş; 5-katlı çapraz doğrulamada ise Lojistik Regresyon (%98.33) en yüksek genel ortalamaya ulaşmıştır.
    </p>
    <p style="margin-bottom:0;">
      <strong>Neden böyle oldu?</strong> Sağdaki önem grafiğinde görüldüğü üzere <code>color_intensity</code> (0.187), <code>flavanoids</code> (0.168), <code>proline</code> (0.157) ve <code>alcohol</code> (0.108) değişkenleri üç şarap sınıfını çok güçlü biçimde ayırmaktadır. 13 boyutlu kimyasal uzayda sınıflar arası ayrım net olduğu için ölçeklenmiş KNN/Lojistik Regresyon da mükemmel sınırlar çizmiş, Rastgele Orman ise çoklu karar kurallarını birleştirerek (bagging) test kümesinde sıfır hataya ulaşmıştır.
    </p>
  </div>
</div>

<!-- SAYFA 3 (İçerik) -->
<div class="page">
  <h2>4. Veri Kümesi 3: Diyabet İlerleme Skoru (<code>G03_Diyabet_Ilerleme_Verisi.csv</code>)</h2>
  <div class="kpi-grid">
    <div class="kpi-card"><div class="kpi-label">Satır / Sütun</div><div class="kpi-val">{d3['info']['rows']} &times; {d3['info']['cols']}</div></div>
    <div class="kpi-card"><div class="kpi-label">Eksik / Yinelenen</div><div class="kpi-val">{d3['info']['missing']} / {d3['info']['duplicates']}</div></div>
    <div class="kpi-card"><div class="kpi-label">Hedef (Ort / Maks)</div><div class="kpi-val">{d3['target_stats']['mean']:.1f} / {d3['target_stats']['max']:.0f}</div></div>
    <div class="kpi-card"><div class="kpi-label">Eğitim / Test</div><div class="kpi-val">{d3['train_size']} / {d3['test_size']}</div></div>
  </div>
  <p>
    442 diyabet hastasına ait 10 temel klinik/serum ölçümü (<code>age</code>, <code>sex</code>, <code>bmi</code>, <code>bp</code> ve kan serumları <code>s1</code>–<code>s6</code>) üzerinden bir yıl sonraki hastalık ilerleme skoru (<code>progression_score</code>, 25–346 aralığı) tahmin edilmektedir. Değişkenler önceden standartlaştırılmıştır. Hedefle en güçlü pozitif korelasyonlar <code>bmi</code> (r = +0.5865), <code>s5</code> (r = +0.5659) ve <code>bp</code> (r = +0.4415); en güçlü negatif korelasyon ise <code>s3</code> (r = -0.3948) ile gözlenmiştir. <strong>Destek Vektör Regresyonu (SVR - RBF)</strong>, <strong>Lasso Regresyon</strong> ve <strong>Rastgele Orman Regresyonu</strong> seçilmiştir.
  </p>

  <table>
    <thead>
      <tr>
        <th>Algoritma</th><th>MAE</th><th>RMSE</th><th>R²</th><th>CV5-MAE</th><th>CV5-R²</th>
      </tr>
    </thead>
    <tbody>
      {fmt_rows_reg(d3['results'])}
    </tbody>
  </table>

  <div class="fig-box">
    <img src="{fig3_b64}" alt="Veri Kümesi 3 Grafiği" style="max-height:215px;">
    <div class="fig-caption">Şekil 3: Diyabet veri kümesinde hata metrikleri (sol) ve en iyi modelin (SVR) gerçek-tahmin dağılımı (sağ).</div>
  </div>

  <div class="comment-box">
    <div class="comment-title">Değerlendirme ve Yorum (3. Veri Kümesi)</div>
    <p>
      Test setinde <strong>SVR (RBF çekirdeği)</strong> en düşük hataları (<strong>MAE: 39.14</strong>, <strong>RMSE: 50.12</strong>) ve en yüksek açıklayıcılığı (<strong>R² = 0.5260</strong>) elde etmiştir. <strong>Lasso Regresyon</strong> ikinci sırada yer alırken (R²: 0.4669), 5-katlı çapraz doğrulamada en yüksek kararlılığa (<strong>CV5-R²: 0.4799</strong>) ulaşmıştır. <strong>Rastgele Orman Regresyonu</strong> ise hem testte (R²: 0.4402) hem çapraz doğrulamada (0.4274) en düşük performansı göstermiştir.
    </p>
    <p style="margin-bottom:0;">
      <strong>Neden böyle oldu?</strong> Hastalığın ilerlemesi genetik, beslenme ve tedavi uyumu gibi veri kümesinde bulunmayan etkenlere de bağlı olduğu için biyolojik gürültü yüksektir (bu yüzden R² ~0.45–0.53 bandındadır). Ayrıca <code>s1</code>–<code>s6</code> kan serumları birbirleriyle ilişkilidir (çoklu doğrusallık). Rastgele Orman yüksek gürültüde aşırı öğrenmeye kayarken, Lasso L1 cezasıyla zayıf/tekrarlı değişkenlerin etkisini bastırıp CV'de en kararlı modeli üretmiş; SVR ise pürüzsüz RBF çekirdeği sayesinde doğrusal olmayan yapıyı gürültüye kapılmadan modellemiştir.
    </p>
  </div>
</div>

<!-- SAYFA 4 (İçerik) -->
<div class="page">
  <h2>5. Veri Kümeleri Arası Genel Karşılaştırma ve Çıkarımlar</h2>
  <p>
    Üç farklı problem düzeyinde gerçekleştirilen 9 model denemesi, veri karakteristiğine göre algoritma seçiminin nasıl değiştiğini net biçimde göstermektedir:
  </p>

  <div class="two-col">
    <div class="comment-box" style="margin-top:0;">
      <div class="comment-title">1) Az Boyutlu Temiz Veride Karar Sınırı</div>
      <p style="margin-bottom:0;">
        <strong>Iris</strong> (150 satır) gibi küçük ama iyi ayrışan veri kümelerinde <strong>SVC</strong> maksimum marjin prensibiyle sınır noktalarını pürüzsüz ayırarak %96.67 başarıya ulaşmış, tekil ağaç bölünmelerinin sınır hatalarından kaçınmıştır.
      </p>
    </div>
    <div class="comment-box" style="margin-top:0;">
      <div class="comment-title">2) Çok Boyutlu Kimyasal Veride Ölçekleme</div>
      <p style="margin-bottom:0;">
        <strong>Şarap</strong> verisinde özellik aralıkları binlerce kat farklıdır. <code>StandardScaler</code> ile ölçekleme yapıldığında <strong>KNN</strong> ve <strong>Lojistik Regresyon</strong> %97.22'ye çıkarken, ölçekten bağımsız <strong>Rastgele Orman</strong> testte %100'e ulaşmıştır.
      </p>
    </div>
  </div>

  <div class="two-col" style="margin-top:8px;">
    <div class="comment-box" style="margin-top:0;">
      <div class="comment-title">3) Gürültülü Klinik Regresyonda Aşırı Öğrenme</div>
      <p style="margin-bottom:0;">
        <strong>Diyabet</strong> verisinde (442 satır) açıklanamayan biyolojik varyans yüksektir. Bu koşulda ağaç topluluğu (<strong>Rastgele Orman</strong>) gürültüyü ezberleyip gerilerken, çekirdek tabanlı <strong>SVR</strong> ve düzenlileştirilmiş <strong>Lasso</strong> daha iyi genelleme yapmıştır.
      </p>
    </div>
    <div class="comment-box" style="margin-top:0;">
      <div class="comment-title">4) Çoklu Metrik ve Çapraz Doğrulama</div>
      <p style="margin-bottom:0;">
        Çok sınıflı sınıflandırmalarda yalnızca Accuracy yerine <strong>Makro F1</strong> ve <strong>ROC-AUC</strong>'ye bakmak sınıf dengesini doğrulamıştır. 5-katlı CV ise tek bir %20 test diliminin ötesinde gerçek kararlılığı göstermiştir.
      </p>
    </div>
  </div>

  <h2>6. Kullanılan Yaklaşım, Kod Yapısı ve Teslim Özeti</h2>
  <table>
    <thead>
      <tr>
        <th>Aşama</th>
        <th>Uygulanan Yöntem / Araç</th>
        <th>Amaç ve Ödevdeki Rolü</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>Veri Yükleme &amp; EDA</td>
        <td><code>pandas</code> (<code>shape</code>, <code>isnull</code>, <code>duplicated</code>, <code>corr</code>)</td>
        <td>Satır/sütun sayılarının, sınıf dağılımının ve korelasyonların incelenmesi</td>
      </tr>
      <tr>
        <td>Ön İşleme &amp; Pipeline</td>
        <td><code>StandardScaler</code>, <code>Pipeline</code></td>
        <td>Özellik ölçeklerini eşitleme ve eğitim/test veri sızıntısını önleme</td>
      </tr>
      <tr>
        <td>Eğitim / Test Ayrımı</td>
        <td><code>train_test_split(test_size=0.20, random_state=42)</code></td>
        <td>%80 eğitim / %20 test ayrımı; sınıflandırmada sınıf oranı için <code>stratify=y</code></td>
      </tr>
      <tr>
        <td>Modelleme (9 Model)</td>
        <td>SVC, LR, KNN, RF (Sınıflandırma) &bull; SVR, Lasso, RF (Regresyon)</td>
        <td>Her veri kümesinde 3 farklı algoritma ailesinin <code>fit()</code> ve <code>predict()</code> ile değerlendirilmesi</td>
      </tr>
      <tr>
        <td>Teslim Dosyaları</td>
        <td><code>Guncel_YZ_Odev.ipynb</code>, <code>guncel_yz_odev.py</code>, PDF</td>
        <td>Açıklamalı çalışan Colab/VS Code kodu ve kapaklı 5 sayfalık PDF rapor</td>
      </tr>
    </tbody>
  </table>

  <h3>Sonuç</h3>
  <p>
    Güncel Yapay Zekâ Uygulamaları ödevi kapsamında üç veri kümesinin tamamı incelenmiş, her problem için birbirinden farklı 3 algoritma ailesi eğitilerek çoklu metriklerle karşılaştırılmıştır. Sonuçlar; temiz ve ayırt edici özniteliklere sahip veri kümelerinde %96–%100 sınıflandırma başarısı yakalanabildiğini, yüksek içsel gürültüye sahip klinik regresyon problemlerinde ise çekirdek (SVR) ve düzenlileştirilmiş (Lasso) yöntemlerin ağaç modellerine kıyasla daha dirençli olduğunu ortaya koymuştur.
  </p>

  <div class="footer-note">
    Arda KAYA (25370701017) &bull; Yapay Zekâ Operatörlüğü Programı &bull; Güncel Yapay Zekâ Uygulamaları Proje Ödevi &bull; 2026–2027 Güz
  </div>
</div>

</body>
</html>
"""

html_path = BASE_DIR / "report.html"
html_path.write_text(html_content, encoding="utf-8")
print(f"HTML raporu oluşturuldu: {html_path}")
