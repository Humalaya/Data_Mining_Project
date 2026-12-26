# CENG 464 – Veri Madenciliği Dönem Projesi (RQ1 + E1)

NSCH 2023 verisi üzerinde `flourishing_all4` hedef değişkeni. Ekip **RQ1**'i seçti:
*Daha küçük ve yorumlanabilir değişken setleri, tam set kadar iyi sonuç verir mi?*
Uzantı **E1**: seçilen değişkenlerin Jaccard indeksiyle tutarlılığı.

**Veri:** hocanın paylaştığı son ve zorunlu dosya `data/nsch_2023_ml_ready_strict.csv`:
- 32.934 çocuk (6–17 yaş) × 155 sütun;
- 150 öngörücü (veri setini yayınlayan makalenin MI ile seçtiği değişkenler).

Bütün script'ler bu veriyle çalışır.

Bu README şu işleri özetler:
- **01:** ön işleme;
- **C:** özellik seçimi, RQ1 karşılaştırması, E1;
- **B:** sınıflandırma;
- **D:** kümeleme.

Görev dağılımı: `pdfs/CENG464 Proje Gorev Dagilimi 4 Kisi (1).pdf`.

## Klasör yapısı

> **Repoda olmayan:** `pdfs/` (proje belgeleri) git'e eklenmedi. Repoyu indirdikten sonra proje
> belgelerini `pdfs/` klasörüne koyun; `05_extension.py` `pdfs/Complete Variable Names.pdf` dosyasını okur.

```
pdfs/                             [git dışı] proje belgeleri (görev dağılımı, değişken isimleri, rapor şablonu)
data/
  nsch_2023_ml_ready_strict.csv   hocanın verisi (ham, 32.934 × 155)
  nsch_clean_v3.csv               [01] temiz veri (32.934 × 134: child_id, hedef, 132 öngörücü)
  folds_v3.csv                    [01] sabit 5 katlı tabakalı CV fold'ları (seed 42)
  feature_sets.json               [02] B ve D için seçilen değişken setleri
  nsch_clean_v2.csv, folds.csv    [A] eski 1.978 satırlık veri (artık kullanılmıyor)
scripts/
  preprocess.py                   [A] ortak load_inputs(), cv_splits(), build_preprocessor(), convert_special_codes()
  01_preprocessing.py             ham veriyi temizler, fold'ları üretir
  02_feature_selection.py         [C] özellik seçimi + RQ1 deneyi
  03_classification.py            [B] 12 algoritma, metrikler, ROC, karışıklık matrisi, indirgenmiş setler
  04_clustering.py                [D] 3 kümeleme algoritması, k seçimi, profiller, indirgenmiş setler
  05_extension.py                 [C] E1 Jaccard analizi
tables/
  variable_audit_v3.csv           [01] değişken denetimi (çıkarılanlar, eksik oranı, tek değişkenli AUC)
  special_codes_v3.csv            [01] NaN'a çevrilen özel kodlar
  classification_results.csv      [B] tüm sınıflandırma sonuçları, fold bazında (tam set + 3 teknik × 4 boyut)
  cluster_results.csv             [D] tüm kümeleme sonuçları, fold bazında (tam set + 3 teknik × 4 boyut)
  B_*.csv, C_*.csv, D_*.csv       sonuç tabloları
  variable_audit.csv              [A] eski verinin denetimi (artık kullanılmıyor)
figures/B_*, C_*, D_*.png         şekiller (300 dpi)
report/
  B_sections_draft.md             [B] Abstract, Method/Analysis – Classification, slayt planı
  C_sections_draft.md             [C] Introduction, Method, RQ1, Extension, slayt planı
  D_sections_draft.md             [D] Literature + kaynakça, Method/Analysis – Clustering, slayt planı
```

## Çalıştırma (Windows)

**0. Gerekenler.** Bunlar sadece bir kez kurulur.

- **Python 3:** https://www.python.org/downloads/ adresinden indir. Kurulumun ilk ekranında
  **"Add python.exe to PATH"** kutusunu işaretle.
- **pdftotext:** sadece `05_extension.py` için gerekir.
  1. https://github.com/oschwartz10612/poppler-windows/releases adresinden son `Release-xx.zip` dosyasını indir.
  2. Zip'i örneğin `C:\poppler` klasörüne çıkar.
  3. Başlat menüsünde "ortam değişkenleri" diye ara. **Path** değişkenine `C:\poppler\Library\bin` yolunu ekle.
  4. Yeni bir terminal açıp `pdftotext -v` komutunu yaz. Bir sürüm numarası çıkıyorsa kurulum tamamdır.
- **Proje belgeleri:** repoda `pdfs/` klasörü yok. Proje klasöründe `pdfs` adında bir klasör aç ve
  `Complete Variable Names.pdf` dosyasını içine koy.

**1. Terminali aç.** Proje klasörüne gir, adres çubuğuna `powershell` yaz ve Enter'a bas.

**2. Sanal ortamı (venv) kur.** Bu sadece ilk seferde yapılır:

```powershell
python -m venv .venv
```

Bu komut proje klasöründe `.venv` adında bir klasör açar. Paketler bilgisayarın geneline değil, bu klasörün içine kurulur.

**3. Sanal ortamı aç.** Bunu her yeni terminalde tekrarla:

```powershell
.venv\Scripts\Activate.ps1
```

"running scripts is disabled on this system" hatası çıkarsa önce şu komutu bir kez çalıştır, sonra yukarıdaki satırı tekrarla:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Satırın başında `(.venv)` görünüyorsa sanal ortam açıktır.

**4. Paketleri yükle.** Bu da sadece ilk seferde yapılır:

```powershell
pip install pandas scikit-learn matplotlib
```

**5. Script'leri sırayla çalıştır:**

```powershell
python scripts\01_preprocessing.py         # birkaç saniye
python scripts\02_feature_selection.py     # yaklaşık 11 dk
python scripts\03_classification.py       # yaklaşık 18 dk
python scripts\04_clustering.py           # yaklaşık 7 dk
python scripts\05_extension.py             # birkaç saniye
```

- **Sıra:** 01 temiz veriyi ve fold'ları üretir. 02 bunları kullanıp `data\feature_sets.json` dosyasını üretir. 03, 04 ve 05 de bu dosyayı kullanır.
- **Süreler:** 12 çekirdekli bir bilgisayarda ölçüldü. Daha az çekirdekli bir bilgisayarda daha uzun sürer.
- **Çıktılar:** sonuçlar `tables\` ve `figures\` klasörlerine kaydedilir.

**Linux / macOS kullanıyorsan** aynı adımları şu komutlarla yap
(pdftotext için Ubuntu'da `sudo apt install poppler-utils`, macOS'ta `brew install poppler`):

```bash
python3 -m venv .venv
source .venv/bin/activate        # fish kabuğunda: source .venv/bin/activate.fish
pip install pandas scikit-learn matplotlib
python scripts/01_preprocessing.py
python scripts/02_feature_selection.py
python scripts/03_classification.py
python scripts/04_clustering.py
python scripts/05_extension.py
```

Ya da hepsini tek komutla (ilk seferde `.venv`'i de kurar): `bash start.sh`

## Fonksiyonlar

**`scripts/preprocess.py` (A)**

| Fonksiyon | Ne yapar |
|---|---|
| `load_inputs(data_dir, ...)` | Temiz veriyi ve fold'ları okur; X, y, folds, ftypes döndürür |
| `cv_splits(folds_df)` | Her fold için eğitim ve test satırlarını verir |
| `build_preprocessor(ftypes, encoding, ...)` | Eksik değer doldurma, kodlama ve ölçekleme Pipeline'ını kurar (eğitilmemiş) |
| `convert_special_codes(df)` | Özel cevap kodlarını (90, 95, 96, 99 …) NaN'a çevirir |
| `split_feature_types(X)` | ≤ 12 farklı değeri olan sütunları kategorik, diğerlerini sayısal sayar |

`01_preprocessing.py`'de fonksiyon yok. Adımları sırayla çalıştırır: zorunlu çıkarmalar, özel kodlar, sabit ve kopya sütunlar, sızıntı kontrolü, fold'lar.

**`scripts/02_feature_selection.py` (C)**

| Fonksiyon | Ne yapar |
|---|---|
| `impute(Xtr)` | A'nın preprocessor'ını eğitim fold'una fit edip doldurulmuş veriyi döndürür |
| `rank_mi(Z, ytr)` | Değişkenleri Mutual Information'a göre sıralar |
| `rank_l1(Z, ytr)` | Değişkenleri Lasso yolundaki giriş sırasına göre sıralar |
| `rank_rf(Z, ytr)` | Değişkenleri Random Forest önemine göre sıralar |
| `sub_types(cols)` | `ftypes`'ı seçilen sütunlarla sınırlar |
| `run(cols, tr, te, model_name)` | Verilen değişkenlerle modeli eğitir, test fold'unda F1 ve AUC döndürür |
| `cluster_scores(cols, tr, n_clusters)` | K-Means çalıştırır, Silhouette ve Davies–Bouldin döndürür |

**`scripts/03_classification.py` (B)**

| Fonksiyon | Ne yapar |
|---|---|
| `gps(y_true, y_pred)` | GPS: Recall, Specificity, Precision ve NPV'nin harmonik ortalaması |
| `sub_types(cols)` | `ftypes`'ı seçilen sütunlarla sınırlar |
| `make_pipe(cols, model_name)` | Ön işleme + model Pipeline'ını kurar |
| `evaluate(feature_sets, model_names, ...)` | Her fold'da modelleri eğitir; CA, F1, Precision, Recall, GPS, AUC döndürür |
| `summarise(df)` | Fold sonuçlarının ortalama ± SS özetini çıkarır |

**`scripts/04_clustering.py` (D)**

| Fonksiyon | Ne yapar |
|---|---|
| `sub_types(cols)` | `ftypes`'ı seçilen sütunlarla sınırlar |
| `prepare(cols, rows)` | Verilen satırlarda eksik değerleri doldurur ve standartlaştırır |
| `fit_labels(algo, n, Z)` | Kümeleme algoritmasını çalıştırır, küme etiketlerini döndürür |
| `scores(Z, lab, y_true)` | Silhouette, Davies–Bouldin, Calinski–Harabasz, ARI, NMI hesaplar |

**`scripts/05_extension.py` (C)**

| Fonksiyon | Ne yapar |
|---|---|
| `jaccard(a, b)` | İki değişken setinin Jaccard indeksi |
| `domain(v)` | Değişkenin NSCH alanını ve açıklamasını döndürür |

## `feature_sets.json` formatı (B ve D için)

```json
{ "MI":    { "10": { "0": ["K8Q31", "..."], "1": [...], ... }, "25": {...}, "50": {...}, "100": {...} },
  "L1-LR": { ... },
  "RF":    { ... } }
```

`teknik → set boyutu (k) → fold → değişken listesi`. Fold *f* için yalnızca `fs[teknik][k][f]` kullanılmalı. Bu set,
o fold'un **eğitim** kısmında seçildi. Değişken adları `nsch_clean_v3.csv` sütunlarıyla aynıdır.
Setler iç içedir: top-10 ⊂ top-25 ⊂ top-50 ⊂ top-100.

## Yöntem (kısaca)

- **Ön işleme (01):**
  - Ham veriden `FWC`, `STRATUM`, `FIPSST` çıkarıldı. Plandaki diğer zorunlu çıkarmalar bu dosyada zaten yok.
  - 129 sütundaki 116.233 özel kod (90, 95, 96, 99) NaN'a çevrildi.
  - Birebir aynı olan 18 kopya sütun çıkarıldı.
  - Sızıntı kontrolünde şüpheli değişken çıkmadı. En yüksek tek değişkenli AUC 0.715 (`bother_23`).
  - Geriye **132 aday değişken** kaldı.
- **Seçim her fold'un eğitim kısmında yapıldı.** Eksik değer doldurma A'nın `build_preprocessor` fonksiyonuyla yapıldı (medyan/mod). Sızıntı yok.
- **Teknikler** (her biri tüm değişkenleri sıralar, ilk k alınır):
  - **MI:** `mutual_info_classif`; kategorik kodlar ayrık değişken olarak ele alındı.
  - **L1-LR:** standartlaştırılmış veride Lasso yolu (30 C değeri). Bir değişkenin katsayısının sıfırdan ayrıldığı ilk C ne kadar erkense o değişken o kadar önemli sayılır.
  - **RF:** 500 ağaçlı Random Forest'ın impurity önemi.
- **Sınıflandırma (B):** 12 algoritma. Tam sette en iyi 5 algoritma C'nin 12 setiyle tekrar çalıştırıldı.

  | Algoritma | Girdi | Ayarlar |
  |---|---|---|
  | Logistic Regression | one-hot + ölçekleme | C = 0.1, dengeli sınıf ağırlığı |
  | Decision Tree | sıra kodları | derinlik 6, dengeli |
  | Random Forest | sıra kodları | 500 ağaç, dengeli |
  | Extra Trees | sıra kodları | 500 ağaç, dengeli |
  | Gradient Boosting | sıra kodları | varsayılan |
  | Hist Gradient Boosting | sıra kodları | dengeli |
  | AdaBoost | sıra kodları | 200 öğrenici |
  | k-NN | one-hot + ölçekleme | k = 25 |
  | Gaussian Naive Bayes | one-hot + ölçekleme | varsayılan |
  | SVM (RBF) | one-hot + ölçekleme | dengeli, 5.000 satırla eğitim |
  | MLP | one-hot + ölçekleme | 64 nöron, alpha = 1, early stopping |
  | LDA | one-hot + ölçekleme | lsqr, otomatik shrinkage |

  - *Sıra kodları:* anket cevabı olduğu gibi sayı olarak kalır (1, 2, 3…). Ağaç modelleri için yeterli.
  - *One-hot:* her cevap seçeneği ayrı bir 0/1 sütunu olur. Doğrusal, mesafe tabanlı ve sinir ağı modelleri kodlar arasında sahte bir sıra/mesafe görmesin diye.
  - *Ölçekleme:* sayısal değişkenler ortalama 0, standart sapma 1 olacak şekilde dönüştürülür; büyük ölçekli değişken baskın olmasın diye.
- **Kümeleme (D):** K-Means, Agglomerative (Ward), GMM. k, Silhouette'e göre seçildi (üçünde de k = 2).
- **E1:** fold'lar arası Jaccard, teknikler arası Jaccard (ısı haritası), çekirdek set. Karşılaştırma için rastgele seçimin beklenen Jaccard değeri k/(2p−k) kullanıldı.
- **Büyük veri için yapılan kısaltmalar:**

  | Nerede | Kısaltma | Sebep |
  |---|---|---|
  | 03 | SVM her fold'da 5.000 rastgele eğitim satırıyla eğitildi | eğitim süresi satır sayısının karesiyle artıyor |
  | 03 | Permutation importance her test fold'unun 2.000 satırında hesaplandı | çalışma süresini dakikalar düzeyinde tutmak için |
  | 04 | Kümeleme 8.000 çocukluk rastgele bir örneklemle yapıldı | Agglomerative'in bellek ihtiyacı satır sayısının karesiyle artıyor |
  | 02 | Silhouette 5.000 satırlık bir örneklemde hesaplandı | hesaplama süresi satır sayısının karesiyle artıyor |

## Sonuçlar

**RQ1, sınıflandırma (C)** (`tables/C_rq1_classification_summary.csv`, `figures/C_rq1_performance_vs_k.png`):

| Model | Tam set (132) F1 / AUC | 25 değişken (L1-LR) | 10 değişken (en iyi) |
|---|---|---|---|
| LogReg | 0.809 / 0.854 | 0.807 / 0.853 (%99.7 / %99.8) | 0.796 / 0.836 (%98.5 / %97.9) |
| Random Forest | 0.804 / 0.844 | 0.792 / 0.835 (%98.6 / %98.9) | 0.774 / 0.794 (%96.3 / %94.1) |

- 50 değişkenle iki model de tam setin performansına ulaşıyor (%99.9–100).
- L1-LR küçük setler için en iyi teknik.
- MI en zayıf teknik, çünkü ham maddeleri türetilmiş kopyalarıyla birlikte seçiyor (ör. `K8Q31` ve `DiffCare_23`).

**RQ1, kümeleme (C)** (`tables/C_rq1_clustering_summary.csv`):
- Tam setin Silhouette değeri 0.336, DB değeri 1.85.
- MI setleri daha iyi ayrılmış kümeler veriyor (Silhouette 0.37–0.46).
- L1-LR ve RF setleri tam sete yakın (0.27–0.33).

**E1 (C)** (`tables/C_E1_*.csv`, `figures/C_E1_*.png`):
- **Fold'lar arası Jaccard:** MI k ≤ 50'de her fold'da birebir aynı seti seçiyor (1.00). RF 0.82–1.00. L1-LR en az tutarlı (0.70–0.83).
- **Teknikler arası Jaccard:** k ≤ 50'de 0.11–0.43. k = 100'de 0.60–0.66, ama bu rastgele beklenen değere (0.61) eşit.
- **Çekirdek set (k = 50, 15 setin tamamında seçilen 16 değişken):**
  - ebeveyn stresi ve ebeveyn–çocuk ilişkisi: `DiffCare_23`, `bother_23`, `angry_23`, `K8Q21`, `ShareIdeas_23`, `ParCoping_23`;
  - duygusal ve davranışsal sorunlar: `SC_K2Q22`, `MEDB10ScrQ5_23`, `K7Q70_R`, `MakeFriend_23`, `bullied_23`;
  - okul: `GRADES`, `K7Q04R_R`;
  - sağlık riski sayıları: `MedRiskct_23`, `MedRisk2more_23`;
  - dikkat ve hafıza güçlüğü: `MEMORYCOND`.

**B, sınıflandırma** (`tables/B_*.csv`, `tables/classification_results.csv`, `figures/B_*.png`):
- **Tam set:** altı algoritma neredeyse eşit (AUC 0.851–0.854; aradaki farklar fold'lar arası SS olan 0.005'ten küçük). En iyisi LogReg: AUC 0.854, F1 0.809, CA 0.778, GPS 0.770.
- **k-NN:** F1'i yüksek (0.803), ama çocukların çoğunu "flourishing" diye etiketlediği için (Recall 0.94) GPS'i düşük (0.684).
- **İndirgenmiş setler (en iyi 5 algoritma):** 25 L1-LR değişkeniyle AUC'nin %99.8'i korunuyor. 10 değişkenle %93.5–98 korunuyor. Hangi algoritmanın kullanıldığı neredeyse fark etmiyor, seçim tekniği fark ettiriyor.
- **En önemli öngörücüler (permutation importance):** `GRADES` açık ara en güçlüsü. Sonra `K7Q70_R`, `MakeFriend_23`, `ShareIdeas_23`, `MedRiskct_23` geliyor. İlk 10'un 8'i E1'in kararlı setinde de var.

**D, kümeleme** (`tables/D_*.csv`, `tables/cluster_results.csv`, `figures/D_*.png`):
- **Küme sayısı:** üç algoritmada da Silhouette'e göre k = 2. Silhouette K-Means ve Agglomerative'de ≈ 0.33, GMM'de 0.25.
- **Küçük küme (çocukların ≈ %20'si):** karmaşık özel sağlık ihtiyacı olan çocuklar. Bunların %95'i CSHCN, %69'una DEHB tanısı konmuş, ortalama 3,9 sağlık sorunları var.
- **Flourishing oranı:** küçük kümede %18–31, büyük kümede %66–71. Kümeler etiket kullanılmadan bulunduğu halde flourishing ile ilişkili (ARI 0.14–0.18).
- **İndirgenmiş setler:** MI setleri kümeleri daha net ayırıyor (Silhouette 0.28–0.46). L1-LR ve RF setleri tam sete yakın. Flourishing ile ilişki kaybolmuyor (ARI 0.12–0.24).

## Hata, veri ve sızıntı raporu

Script'ler çalışırken hata vermiyor. Aşağıdakiler çökme hatası değil: sonuçları etkileyebilecek sorunlar ve bilinçli
kısaltmalar. Önem derecesi: **Yüksek** = sonucu değiştirebilir, **Orta** = yorumu etkiler, **Düşük** = kozmetik.

### Sızıntı (leakage) raporu (`01_preprocessing.py`, `tables/variable_audit_v3.csv`)

| Kontrol | Sonuç |
|---|---|
| Plandaki zorunlu çıkarmalar (`K6Q71_R`, `K7Q82_R`–`K7Q85_R`, `FWC`, `STRATUM`, `FIPSST`) | Sadece `FWC`, `STRATUM`, `FIPSST` veride vardı, çıkarıldı. Flourishing maddeleri (`K7Q82_R`–`K7Q85_R`) strict veride zaten yok. |
| Hedeften türetilmiş değişkenler (`flrish*`, `flrsh*`, `nomFlrish*`) | Yok. Eski verideki `flrsh6to17ct` sorunu yeni veride yok. |
| Tek başına hedefi çok iyi tahmin eden değişken (AUC > 0.95 veya < 0.05) | Yok. En güçlüler: `bother_23` / `K8Q32` 0.715, `DiffCare_23` / `K8Q31` 0.710, `MedRiskct_23` 0.698, `MedRisk2more_23` 0.691, `CondCnt_23` 0.691. |
| Fold içinde öğrenme | Eksik değer doldurma, ölçekleme, kodlama ve özellik seçimi sadece eğitim fold'unda fit ediliyor. Test fold'u hiçbir adımda kullanılmıyor. |
| Kavramsal yakınlık (sızıntı değil) | `GRADES` (okul notları) en güçlü öngörücü. Hedefteki "okulda iyi olmayı önemseme" maddesine anlamca yakın, ama aynı soru değil. Raporda belirtilmeli. |

Sonuç: veride sızıntı bulunmadı.

### Veri sorunları

| Önem | Sorun | Etkisi | Öneri |
|---|---|---|---|
| **Yüksek** | **Neredeyse kopya değişken çiftleri.** 01 sadece birebir aynı 18 sütunu çıkarıyor. Ama 72 değişken çifti \|Spearman ρ\| ≥ 0.95 ile neredeyse aynı; bunların 18'inde ρ = 1.00 (aynı soru, farklı kodlama). Örnekler: `K8Q31`–`DiffCare_23`, `K8Q32`–`bother_23`, `K8Q21`–`ShareIdeas_23`, `K8Q34`–`angry_23`, `K8Q30`–`ParCoping_23`, `DailyAct_23`–`HCABILITY`, `K2Q31A`–`ADHDind_23`. | MI aynı bilgiyi iki kez seçiyor ve küçük setlerde zayıf kalıyor. E1 çekirdek setindeki bazı değişkenler aynı bilginin iki kopyası. Permutation importance bu değişkenlerin önemini düşük gösteriyor. | 01'de ρ ≥ 0.99 olan çiftlerden birini (ör. türetilmiş `_23` sürümünü) çıkarmak. Bu bütün sonuçları değiştirir, o yüzden ekip kararı. |
| Orta | `ASDDrType_23` %95.5 eksik (sadece otizm tanısı olanlara soruluyor). `FatherHSt_23` %23, `FatherMH_23` %23 eksik. | Mod ile doldurulunca neredeyse sabit bir sütun oluyor. | Eksik oranı %90'ın üstündekileri çıkarmak ya da "uygulanamaz" diye ayrı kodlamak. |
| Düşük | 116.233 özel kod NaN'a çevrildi: 95 → 40.760, 96 → 31.242, 99 → 44.231 (`tables/special_codes_v3.csv`). | Ortalama eksik oranı %2.6. | Yok. |
| Düşük | 132 öngörücünün 131'i kategorik sayılıyor (≤ 12 farklı değer). Sayılar (ör. `MedRiskct_23`, 0–4) da kategorik oluyor. | Doğrusal modellerde one-hot kodlanıyor, sıralama bilgisi kayboluyor. | Sonuçları anlamlı etkilemiyor. İstenirse sayıları sayısal tipe almak. |

### Fonksiyon ve script sorunları

| Önem | Yer | Sorun |
|---|---|---|
| Orta | `05_extension.py` → `RAW_DOMAIN` / `domain()` | PDF'te olmayan değişkenlerin açıklaması elle yazıldı. `K7Q04R_R`, `MedRiskct_23` ve `MedRisk2more_23` emin olunmayanlar ("check codebook"). Başka değişkenler setlere girerse `(unmapped – check codebook)` çıkar. |
| Orta | `03_classification.py` → `gps()` | Tanım De Diego vd. (2022) makalesinden alındı (Recall, Specificity, Precision, NPV'nin harmonik ortalaması). Ders notlarındaki tanım farklıysa değiştirilmeli. Bileşenlerden biri 0 olursa 0 döndürüyor. |
| Orta | `03_classification.py` → `evaluate()` | SVM sadece 5.000 eğitim satırıyla eğitiliyor. SVM'in skoru diğer modellerden biraz düşük çıkabilir. |
| Orta | `03_classification.py`, permutation importance | Her test fold'unun 2.000 satırında hesaplanıyor. Önem değerleri küçük ve gürültülü, neredeyse kopya değişkenlerin önemi düşük görünüyor (yukarıya bakın). |
| Orta | `04_clustering.py` | Kümeleme bütün veride değil, 8.000 çocukluk bir örneklemde yapılıyor. RQ1 karşılaştırması her fold'un bu örneklemdeki eğitim satırlarıyla yapılıyor (≈ 6.400). |
| Düşük | `02_feature_selection.py` → `rank_l1()` | Eşitlik bozmada döngüden kalan son katsayılar (`coef`) kullanılıyor. Doğru çalışıyor, ama döngü değiştirilirse bozulabilir. |
| Düşük | `02_feature_selection.py` → `cluster_scores()` | Veri iki kez standartlaştırılıyor (`scale=True` + `StandardScaler`). Sonucu değiştirmiyor, gereksiz. |
| Düşük | `02` ve `04`, Silhouette | Satır sayısının karesiyle büyüdüğü için 02'de 5.000 satırlık örneklemde hesaplanıyor. Değer küçük ölçüde örnekleme bağlı. |
| Düşük | `05_extension.py`, rastgele Jaccard referansı | k/(2p−k) yaklaşık bir formül, kesin beklenen değer değil. Karşılaştırma için yeterli. |
| Düşük | `preprocess.py` (A) docstring | Örnekteki `load_inputs("../data")` yolu eski klasör yapısına göre yazılmış. Kod doğru, sadece açıklama eski. |

## Açık konular / ekibe notlar

1. **Veri değişti.** Bütün sonuçlar hocanın strict verisiyle (`nsch_2023_ml_ready_strict.csv`) yeniden üretildi.
   - A'nın eski 1.978 satırlık dosyaları (`nsch_clean_v2.csv`, `folds.csv`, `variable_audit.csv`) artık kullanılmıyor. Silinebilir.
   - `preprocess.py`'de sadece iki satır değişti: `CLEAN_FILE` ve `FOLDS_FILE` artık v3 dosyalarını gösteriyor.
   - A'nın Data bölümü ve Data.xlsx de yeni veriye göre güncellenmeli.
2. **Tam set zaten seçilmiş bir set.** Strict verideki 150 öngörücüyü veri setinin yazarları MI ile seçmiş. Raporda bunu belirtmek gerekiyor (C taslağında var).
3. **B ve D'nin işleri bu repoda yapıldı** (`03`, `04`). İkisi de C ile aynı 132 değişkeni, aynı fold'ları ve aynı ön işlemeyi kullanıyor.
   Bu yüzden LogReg sonuçları C'nin tablosuyla birebir aynı. B ve D kendi kodlarını yazdıysa bu dosyalarla karşılaştırmalı.
4. **GPS tanımı:** `03` GPS'i Recall, Specificity, Precision ve NPV'nin harmonik ortalaması olarak hesaplıyor (De Diego vd., 2022).
   Ders notlarındaki tanımla aynı mı, kontrol edilmeli.
5. **Değişken açıklamaları:** `_23` ile biten değişkenlerin bir kısmının açıklaması `Complete Variable Names.pdf`'ten okundu.
   - PDF'te olmayanların açıklamaları elle yazıldı (`05_extension` içindeki `RAW_DOMAIN`).
   - `K7Q04R_R`, `MedRiskct_23` ve `MedRisk2more_23` "check codebook" diye işaretli. NSCH codebook ile doğrulanmalı.
6. **Şekil/tablo numaraları:** dosyalar geçici `B_`, `C_`, `D_` önekleriyle adlandırıldı. Numaralar rapor birleştirilirken verilecek.
7. **Kaynaklar:** `D_sections_draft.md` içinde 11 kaynak var.
   - Web'de doğrulananlar: Bethell vd., De Diego vd., Arcos-Argudo vd., Kalousis vd.
   - Diğerleri klasik kaynaklar (Guyon, Tibshirani, Breiman, Strobl, Ward, Rousseeuw, Davies–Bouldin), ama sayfa ve cilt bilgileri yine de kontrol edilmeli.
   - Kaynakları tek bir atıf stiline D çevirecek.
