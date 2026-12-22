# CENG 464 – Veri Madenciliği Dönem Projesi (RQ1 + E1)

NSCH 2023 verisi üzerinde `flourishing_all4` hedef değişkeni. Ekip **RQ1**'i seçti:
*Daha küçük ve yorumlanabilir değişken setleri, tam set kadar iyi sonuç verir mi?*
Uzantı **E1**: seçilen değişkenlerin Jaccard indeksiyle tutarlılığı.

Bu README, **Kişi C**'nin (özellik seçimi, RQ1 karşılaştırması, E1) şimdiye kadar yaptıklarını özetler.
Görev dağılımı: `pdfs/CENG464 Proje Gorev Dagilimi 4 Kisi (1).pdf`.

## Klasör yapısı

> **Repoda olmayan:** `pdfs/` (proje belgeleri + ham veri) git'e eklenmedi. Repoyu indirdikten sonra proje
> belgelerini `pdfs/` klasörüne koyun; `05_extension.py` `pdfs/Complete Variable Names.pdf` dosyasını okur.

```
pdfs/                         [git dışı] ham veri ve proje belgeleri (görev dağılımı, değişken isimleri, rapor şablonu)
data/
  nsch_clean_v2.csv           [A] temiz veri (1978 × 784)
  folds.csv                   [A] sabit 5 katlı tabakalı CV fold'ları (seed 42)
  feature_sets.json           [C] B ve D için seçilen değişken setleri
scripts/
  preprocess.py               [A] ortak load_inputs(), cv_splits(), build_preprocessor()
  02_feature_selection.py     [C] özellik seçimi + RQ1 deneyi
  05_extension.py             [C] E1 Jaccard analizi
tables/
  variable_audit.csv          [A] değişken denetimi (exclusion, alt grup, kopya sütunlar)
  C_*.csv                     [C] sonuç tabloları
figures/C_*.png               [C] şekiller (300 dpi)
report/C_sections_draft.md    [C] rapor bölümleri taslağı (İngilizce) + slayt planı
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

**5. Script'leri çalıştır:**

```powershell
python scripts\02_feature_selection.py     # yaklaşık 3 dk
python scripts\05_extension.py             # birkaç saniye
```

- Önce 02'yi, sonra 05'i çalıştır, çünkü 05 02'nin ürettiği dosyayı kullanır.
- Sonuçlar `tables\` ve `figures\` klasörlerine kaydedilir.

**Linux / macOS kullanıyorsan** aynı adımları şu komutlarla yap
(pdftotext için Ubuntu'da `sudo apt install poppler-utils`, macOS'ta `brew install poppler`):

```bash
python3 -m venv .venv
source .venv/bin/activate        # fish kabuğunda: source .venv/bin/activate.fish
pip install pandas scikit-learn matplotlib
python scripts/02_feature_selection.py
python scripts/05_extension.py
```

## Fonksiyonlar

**`scripts/02_feature_selection.py` (c)**

| Fonksiyon | Ne yapar |
|---|---|
| `impute(Xtr)` | A'nın preprocessor'ını eğitim fold'una fit edip doldurulmuş veriyi döndürür |
| `rank_mi(Z, ytr)` | Değişkenleri Mutual Information'a göre sıralar |
| `rank_l1(Z, ytr)` | Değişkenleri Lasso yolundaki giriş sırasına göre sıralar |
| `rank_rf(Z, ytr)` | Değişkenleri Random Forest önemine göre sıralar |
| `sub_types(cols)` | `ftypes`'ı seçilen sütunlarla sınırlar |
| `run(cols, tr, te, model_name)` | Verilen değişkenlerle modeli eğitir, test fold'unda F1 ve AUC döndürür |
| `cluster_scores(cols, tr, n_clusters)` | K-Means çalıştırır, Silhouette ve Davies–Bouldin döndürür |

**`scripts/05_extension.py` (c)**

| Fonksiyon | Ne yapar |
|---|---|
| `jaccard(a, b)` | İki değişken setinin Jaccard indeksi |
| `domain(v)` | Değişkenin NSCH alanını ve açıklamasını döndürür |

## `feature_sets.json` formatı (B ve D için)

```json
{ "MI":    { "10": { "0": ["HCABILITY", "..."], "1": [...], ... }, "25": {...}, "50": {...}, "100": {...} },
  "L1-LR": { ... },
  "RF":    { ... } }
```

`teknik → set boyutu (k) → fold → değişken listesi`. Fold *f* için yalnızca `fs[teknik][k][f]` kullanılmalı. Bu set,
o fold'un **eğitim** kısmında seçildi. Değişken adları `nsch_clean_v2.csv` sütunlarıyla aynıdır.
Setler iç içedir: top-10 ⊂ top-25 ⊂ top-50 ⊂ top-100.

## Yöntem (kısaca)

- **Aday değişkenler: 617.** A'nın 782 öngörücüsünden iki grup çıkarıldı:
  - birebir aynı olan 164 kopya sütun (`drop_identical_duplicates=True`),
  - `flrsh6to17ct` (aşağıdaki "Açık konular" bölümüne bakın).
- **Seçim her fold'un eğitim kısmında yapıldı.** Eksik değer doldurma A'nın `build_preprocessor` fonksiyonuyla yapıldı (medyan/mod). Sızıntı yok.
- **Teknikler** (her biri tüm değişkenleri sıralar, ilk k alınır):
  - **MI:** `mutual_info_classif`; kategorik kodlar ayrık değişken olarak ele alındı.
  - **L1-LR:** standartlaştırılmış veride Lasso yolu (30 C değeri). Bir değişkenin katsayısının sıfırdan ayrıldığı ilk C ne kadar erkense o değişken o kadar önemli sayılır.
  - **RF:** 500 ağaçlı Random Forest'ın impurity önemi.
- **RQ1 sınıflandırma:** LogReg (one-hot + ölçekleme, `class_weight='balanced'`) ve RF; F1 ve ROC AUC raporlandı, ortalama ± SS.
- **RQ1 kümeleme:** K-Means; k, tam sette Silhouette'e göre seçildi (k = 2) ve sabit tutuldu. Silhouette ve Davies–Bouldin raporlandı.
- **E1:** fold'lar arası Jaccard, teknikler arası Jaccard (ısı haritası), çekirdek set. Karşılaştırma için rastgele seçimin beklenen Jaccard değeri k/(2p−k) kullanıldı.

## Sonuçlar

**RQ1, sınıflandırma** (`tables/C_rq1_classification_summary.csv`, `figures/C_rq1_performance_vs_k.png`):

| Model | Tam set (617) F1 / AUC | En iyi indirgenmiş set | Korunan |
|---|---|---|---|
| LogReg | 0.523 / 0.574 | L1-LR, k=10: 0.628 / 0.671 | %120 / %117 |
| Random Forest | 0.579 / 0.653 | L1-LR, k=100: 0.594 / 0.666 | %103 / %102 |

- RF'de 25 değişken (%4) tam setin performansının %99–100'ünü koruyor. k ≥ 50'de üç teknik de tam setin performansına ulaşıyor ya da hafif geçiyor.
- LogReg'de bütün indirgenmiş setler tam setten daha iyi, çünkü tam model aşırı öğreniyor.
- Genel tahmin gücü mütevazı: AUC ≈ 0.65–0.67.

**RQ1, kümeleme** (`tables/C_rq1_clustering_summary.csv`):
- Tam setin Silhouette değeri 0.083, DB değeri 3.85.
- 10–50 değişkenlik setler her iki metrikte de daha iyi (ör. MI-10: 0.228 / 1.77).
- Bunun bir kısmı boyutun küçülmesinden kaynaklanıyor.

**E1** (`tables/C_E1_*.csv`, `figures/C_E1_*.png`):
- **Fold'lar arası Jaccard (k ≥ 25):** RF en tutarlı teknik (≈ 0.81–0.87). MI orta düzeyde (0.51–0.61). L1-LR en tutarsız (≈ 0.32–0.36). Üçü de rastgele seçimden (≤ 0.09) çok daha tutarlı.
- **Teknikler arası Jaccard:** düşük (0.11–0.35). Teknikler farklı değişkenlerle benzer başarıya ulaşıyor.
- **Çekirdek set (k=50, 15 setin tamamında seçilen):**
  - `K2Q30C`: öğrenme güçlüğü şiddeti
  - `HCABILITY`: sağlık sorununun günlük işleri ne sıklıkla kısıtladığı
  - `K4Q22_R`: ruh sağlığı tedavisi
  - `ASDAge_23`: otizm tanı yaşı

  ≥ %80 sette seçilenler bunlara ek olarak `MentHCare_23`, `SpEdAge_23`, `cntdiff`, `K2Q36C`.

  Bu değişkenlerin ortak noktası: özel sağlık bakım ihtiyacı, yani gelişimsel, ruhsal ve işlevsel sorunlar.

## Açık konular / ekibe notlar

1. **A için:** `flrsh6to17ct` (6–17 yaş flourishing madde sayısı) temiz veride kalmış. A bunun 0–5 yaş karşılığını (`flrsh0to5ct`)
   hedefe yakın bir değişken (gizli vekil) diye çıkarmıştı. C bu değişkeni tutarlılık için seçimden çıkardı (tek başına AUC 0.53, etkisi küçük).
   B ve D de çıkarmalı, ya da A v3 veride çıkarmalı.
2. **B ve D için:** `classification_results.csv` ve `cluster_results.csv` henüz yok. RQ1 karşılaştırması şimdilik C'nin kendi
   küçük deneyiyle yapıldı (LogReg + RF, K-Means). Gelirse tablolar güncellenmeli.
3. **Tam setin tanımı:** C, kopya sütunlar çıkarılmış 617 değişkenle çalıştı. B 782 değişken kullanıyorsa iki çalışmanın tam set sonuçları biraz farklı çıkabilir.
4. **Değişken açıklamaları:** `_23` ile biten değişkenlerin alan ve açıklamaları `Complete Variable Names.pdf`'ten okundu. Ham anket maddelerinin
   (ör. `HCABILITY`, `K8Q31`) açıklamaları elle yazıldı (`05_extension` içindeki `RAW_DOMAIN`). NSCH codebook ile doğrulanmalı.
5. `pdfs/Project-description.pdf` şifreli, henüz okunmadı.
6. **Şekil/tablo numaraları:** dosyalar geçici `C_` önekiyle adlandırıldı. Numaralar rapor birleştirilirken verilecek.
