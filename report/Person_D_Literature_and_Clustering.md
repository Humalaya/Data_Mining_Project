# Person D — Report Sections: Literature Review, Clustering Methodology & Unsupervised Analysis

*(Standalone draft of Person D's report sections — Section 2 Literature Review, Section 3.4 Clustering Method, Section 5.3 Analysis – Clustering & RQ1 Clustering, References, and Person D AI Usage Declaration — aligned with both `strict` [N = 32,934, 132 predictors] and `full` [N = 1,978, 608 predictors].)*

---

## 2. Literature Review

Child flourishing has emerged as a cornerstone positive-health construct beyond the mere absence of disease. Bethell et al. [1] established the NSCH flourishing index (curiosity, persistence, emotional regulation, and school engagement) and demonstrated its strong association with family resilience, adverse childhood experiences (ACEs), and special health care needs across U.S. children. Subsequent NSCH population analyses have linked flourishing deficits to mental, emotional, developmental, and behavioral (MEDB) conditions, peer bullying, parental aggravation, and fragmented care coordination [4, 5].

From a data mining perspective, applying supervised and unsupervised learning to national health surveys requires strict adherence to KDD and CRISP-DM workflows [2, 3]. High-dimensional tabular survey datasets routinely exhibit the curse of dimensionality, where redundant and irrelevant features inflate variance in linear and distance-based learners and dilute Euclidean cluster compactness [3, 6]. Guyon and Elisseeff [7] categorized feature selection into filter (e.g., Mutual Information), embedded (e.g., L1-penalized Lasso regularization), and wrapper/tree-based methods, noting that univariate filters struggle when predictors are strongly collinear while multivariate embedded and tree-ensemble methods automatically suppress duplicate twins.

Because feature rankings can fluctuate across data perturbations, Kalousis et al. [8] formalized feature-selection stability using set-overlap metrics such as the Jaccard index, demonstrating that predictive accuracy alone is insufficient for trustworthy domain discovery when unstable selectors pick arbitrary variables per fold. On the supervised evaluation front, binary classifiers trained on moderately imbalanced public-health outcomes require balanced metrics beyond raw accuracy. De Diego et al. [9] introduced the General Performance Score (GPS), defined as the harmonic mean of confusion-matrix rates (Precision, Recall, Specificity, and Negative Predictive Value), proving that GPS conservatively penalizes classifiers that inflate F1 or accuracy by ignoring the minority class. Finally, Lundberg and Lee [10] introduced SHAP (SHapley Additive exPlanations), providing game-theoretically consistent, direction-aware attributions that bridge accurate tree ensembles (such as XGBoost and LightGBM) with transparent public-sector decision support.

---

## 3.4 Unsupervised Clustering Methodology

Before fitting any clustering algorithm, the binary target `flourishing_all4` is **strictly withheld** from imputation, standardization, PCA projection, and cluster assignment, and is revealed exclusively post hoc for external profiling.

1. **Cluster Tendency Verification:** We compute the **Hopkins statistic** (`H`, 5 repeats of `m = 250` points; `H > 0.70` confirms non-uniform clusterable structure).
2. **Cluster Count Selection (`k = 2..8`):** We sweep `k = 2..8` using K-Means Elbow (SSE), Silhouette, and Davies–Bouldin curves (`tables/cluster_k_selection.csv`).
3. **Four Diverse Clustering Families + PCA (85% Variance):**
   - **K-Means** (`n_init=10`, `random_state=42`) on both full standardized features and PCA-compressed features retaining 85% variance (`132 → 36d` on `strict`; `608 → 191d` on `full`).
   - **Agglomerative Hierarchical Clustering (Ward linkage)** — full-N on `full` (`N = 1,978`) and an unsupervised random subsample (`n = 6,000`, `SEED = 42`) on `strict` to avoid O(N²) (~8.7 GB) pairwise-distance memory exhaustion.
   - **Gaussian Mixture Models (GMM)** — diagonal covariance in `float64` with `reg_covar=1e-3` to prevent covariance matrix collapse on discrete binary indicators.
   - **BIRCH (Balanced Iterative Reducing and Clustering using Hierarchies)** — scalable CF-tree hierarchical clustering running natively on all **32,934 rows** in `strict` without subsampling.
4. **Internal & Post Hoc External Evaluation:** Internal cluster compactness and separation are measured via **Silhouette** (↑; 3-seed `n = 5,000` average on `strict`), **Davies–Bouldin (DB)** (↓), **Calinski–Harabasz (CH)** (↑), and the between-to-within variation ratio **`Q = BC / WC`** (↑). Only after clusters are finalized is `flourishing_all4` revealed to compute post hoc flourishing rates per cluster, flourishing spread (percentage points), Adjusted Rand Index (**ARI**), and Normalized Mutual Information (**NMI**).
5. **RQ1 Reduced-Set Clustering:** To evaluate the clustering half of RQ1, K-Means (`k = 2`) is repeated across all 4 feature-selection paradigms (`MI`, `L1-LR`, `RF`, `LGBM`) and all 4 subset sizes (`k ∈ {10, 25, 50, 100}`) using each method's consensus top-k feature subset (`tables/cluster_rq1_strict.csv`, `tables/cluster_rq1_full.csv`). Because these subsets originate from supervised feature selectors, RQ1 reduced-set clustering is **target-guided** and is reported transparently alongside the strictly unsupervised full-feature and PCA baselines.

---

## 5.3 Analysis — Unsupervised Clustering & Post Hoc Child Profiles

### Cluster Tendency, Optimal `k`, and Algorithm Comparison

Hopkins statistics confirm genuine cluster tendency on both `strict` (**H = 0.7434 ± 0.0060**) and `full` (**H = 0.7696 ± 0.0009**). Elbow and Silhouette sweeps (`k = 2..8`, Fig. D-1) peak geometrically at `k = 2`, while `k = 3` on `strict` reveals a highly actionable three-tier child risk segmentation.

![Clustering k selection](../figures/fig_12_clustering_k_selection.png)  
**Fig. D-1 (`fig_12_clustering_k_selection.png`).** Optimal cluster count (`k = 2..8`) diagnostics: K-Means Elbow (SSE), Silhouette, and Davies–Bouldin curves with Hopkins cluster tendency on `strict` (left) and `full` (right).

Table D-1 and Fig. D-2 compare all four unsupervised algorithms plus PCA (85% variance). On `strict`, **K-Means (PCA 85%, 36d)** wins every internal and external metric at `k = 2` (Silhouette = **0.3576**, DB = **1.6672**, CH = **10,286.2**, Q = **0.6309**, post hoc flourishing spread = **49.22 pp**, ARI = **0.1825**). **BIRCH** scales hierarchical clustering natively to all 32,934 rows in 9.2 s and achieves the strongest `k = 3` internal geometry (Silhouette = **0.3365**, DB = **2.0787**). GMM trails centroid and hierarchical methods because discrete ordinal/binary survey items violate Gaussian density assumptions. On `full` (608 dimensions), high-dimensional distance dilution keeps full-feature Silhouette low (`0.0719–0.0848`) and flourishing spread small (`4.45–5.67 pp`).

**Table D-1.** Unsupervised clustering evaluation across 4 algorithm families + PCA (`flourishing_all4` withheld during fitting; revealed post hoc only).

| Dataset | Algorithm | Feature Space | `k` | Silhouette (↑) | Davies–Bouldin (↓) | CH Index (↑) | Q = BC/WC | Spread (pp) | ARI | NMI |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **strict** | **K-Means (PCA 85%)** | PCA (36d) | 2 | **0.3576** | **1.6672** | **10,286.2** | **0.6309** | **49.22** | **0.1825** | **0.1486** |
| **strict** | BIRCH (Hierarchical) | PCA (36d) | 2 | 0.3572 | 1.7127 | 8,098.7 | 0.6033 | 46.18 | 0.1252 | 0.1127 |
| **strict** | Agglomerative (Ward) | Std (n=6,000) | 2 | 0.3559 | 1.8082 | 1,220.9 | 0.5485 | 49.21 | 0.1143 | 0.1196 |
| **strict** | K-Means | Std Full (132d) | 2 | 0.3318 | 1.8470 | 8,403.4 | 0.5186 | 49.21 | 0.1823 | 0.1485 |
| **strict** | GMM (Diagonal) | Std Full (132d) | 2 | 0.2398 | 2.1827 | 6,537.3 | 0.3646 | 40.04 | 0.1674 | 0.1142 |
| **strict** | **BIRCH (Hierarchical)** | PCA (36d) | 3 | **0.3365** | **2.0787** | 5,024.1 | **1.3839** | 51.96 | 0.1162 | 0.1049 |
| **strict** | K-Means (PCA 85%) | PCA (36d) | 3 | 0.2674 | 2.1813 | **6,905.0** | 1.3826 | **62.43** | **0.1572** | **0.1250** |
| **strict** | K-Means | Std Full (132d) | 3 | 0.2395 | 2.4422 | 5,563.1 | 1.1055 | 62.26 | 0.1568 | 0.1246 |
| **full** | **K-Means (PCA 85%)** | PCA (191d) | 2 | **0.0848** | **3.6003** | **119.2** | **0.1477** | 4.56 | 0.0034 | 0.0013 |
| **full** | BIRCH (Hierarchical) | PCA (191d) | 2 | 0.0784 | 3.6211 | 113.6 | 0.1469 | 5.39 | 0.0044 | 0.0018 |
| **full** | K-Means | Std Full (608d) | 2 | 0.0778 | 3.9473 | 100.6 | 0.1238 | 4.56 | 0.0034 | 0.0013 |
| **full** | GMM (Diagonal) | Std Full (608d) | 2 | 0.0774 | 3.9549 | 100.6 | 0.1233 | 4.45 | 0.0033 | 0.0012 |
| **full** | Agglomerative (Ward) | Std Full (608d) | 2 | 0.0719 | 4.0037 | 95.2 | 0.1209 | **5.67** | **0.0047** | **0.0020** |

![Clustering algorithm comparison](../figures/fig_13_clustering_algo_comparison.png)  
**Fig. D-2 (`fig_13_clustering_algo_comparison.png`).** Multi-algorithm clustering comparison (Silhouette, Davies–Bouldin, and post hoc flourishing spread) across K-Means, Ward, GMM, BIRCH, and PCA (85%).

### Discovered Child Risk Profiles & Post Hoc Flourishing Rates

Without ever accessing `flourishing_all4`, K-Means (`k = 3`) on `strict` cleanly partitions all 32,934 children into three clinically interpretable support tiers (Figs. D-3 and D-4; `tables/cluster_profiles_strict.csv`):

- **C0 — High-Risk / Complex Needs** (`n = 3,001`, 9.1%, **8.8% flourishing**): Elevated CSHCN complexity, highest multi-condition counts, developmental/learning delay, memory difficulties, and intensive mental-health and therapy service needs.
- **C1 — Moderate Strain / Emerging Needs** (`n = 7,595`, 23.1%, **37.5% flourishing**): Intermediate behavioral and service-coordination load — representing the highest-leverage early-intervention tier for proactive school counseling and parent support.
- **C2 — Low-Risk / Thriving Majority** (`n = 22,338`, 67.8%, **71.1% flourishing**): Minimal clinical burden, strong peer relationships, low parental aggravation — suited for universal light-touch enrichment.

By contrast, full-608 clustering on `full` (`tables/cluster_profiles_full.csv`) is dominated by age-module survey-form skips (`FORMTYPE`, `SC_AGE_YEARS`, `BIRTH_YR`), yielding only 4.6–11.7 pp flourishing separation — underscoring why high-dimensional survey clustering benefits from feature selection.

![Cluster profiles heatmap](../figures/fig_14_cluster_profiles_heatmap.png)  
**Fig. D-3 (`fig_14_cluster_profiles_heatmap.png`).** Standardized cluster-profile heatmaps (top 14 discriminating features, K-Means `k = 3`) on `strict` (left: clinical/behavioral complexity) and `full` (right: age-module structure).

![Post hoc flourishing rates](../figures/fig_15_cluster_flourishing_rates.png)  
**Fig. D-4 (`fig_15_cluster_flourishing_rates.png`).** Post hoc `flourishing_all4` rates and cluster sizes across the three unsupervised K-Means clusters versus population baselines.

### RQ1 Clustering Comparison: Full vs. Reduced Feature Sets (`k = 10, 25, 50, 100`)

Reduced feature sets improve **both** internal compactness and external flourishing alignment across both datasets (Fig. D-5; `tables/cluster_rq1_strict.csv`, `tables/cluster_rq1_full.csv`):

- **On `strict`:** `LGBM (k = 10)` and `L1-LR (k = 25)` widen post hoc flourishing spread from **49.2 pp → 56.0 pp** (`ARI 0.182 → 0.236`), while `MI (k = 10)` maximizes Silhouette (**0.4558**) and minimizes Davies–Bouldin (**1.0319**).
- **On `full`:** `MI` and `L1-LR` (`k = 10–25`) triple Silhouette (`0.078 → 0.228 / 0.207`), halve Davies–Bouldin (`3.95 → 1.77`), and **multiply post hoc flourishing spread 4.5× (`4.56 pp → 20.4–21.4 pp`)**, proving the improvement reflects genuine elimination of irrelevant age-skip noise rather than merely lower dimensionality.

![RQ1 clustering vs k](../figures/fig_16_rq1_clustering_vs_k.png)  
**Fig. D-5 (`fig_16_rq1_clustering_vs_k.png`).** RQ1 clustering quality (Silhouette and post hoc flourishing spread) across `k = 10, 25, 50, 100` for all four feature selectors versus full-set baselines.

---

## References (Compiled by Person D)

[1] Bethell, C.D., Gombojav, N., Whitaker, R.C.: Family resilience and connection promote flourishing among US children, even amid adversity. Health Affairs 38(5), 729–737 (2019)  
[2] Fayyad, U., Piatetsky-Shapiro, G., Smyth, P.: From data mining to knowledge discovery in databases. AI Magazine 17(3), 37–54 (1996)  
[3] Tan, P.-N., Steinbach, M., Karpatne, A., Kumar, V.: Introduction to Data Mining, 2nd edn. Pearson, Boston (2019)  
[4] Child and Adolescent Health Measurement Initiative (CAHMI): 2023 National Survey of Children's Health (NSCH) Data Query and Variable Directory. Data Resource Center for Child and Adolescent Health (2024)  
[5] Kwong, T.Y., Hayes, D.K.: Adverse family experiences and flourishing amongst children ages 6–17 years: 2011/12 National Survey of Children's Health. Child Abuse & Neglect 70, 240–246 (2017)  
[6] Han, J., Kamber, M., Pei, J.: Data Mining: Concepts and Techniques, 3rd edn. Morgan Kaufmann, Waltham (2011)  
[7] Guyon, I., Elisseeff, A.: An introduction to variable and feature selection. Journal of Machine Learning Research 3, 1157–1182 (2003)  
[8] Kalousis, A., Prados, J., Hilario, M.: Stability of feature selection algorithms: a study on high-dimensional spaces. Knowledge and Information Systems 12(1), 95–116 (2007)  
[9] De Diego, I.M., Redondo, A.R., Fernández, R.R., Navarro, J., Moguerza, J.M.: General Performance Score for classification problems. Applied Intelligence 52(10), 12049–12063 (2022)  
[10] Lundberg, S.M., Lee, S.-I.: A unified approach to interpreting model predictions. In: Advances in Neural Information Processing Systems (NeurIPS), vol. 30, pp. 4765–4774 (2017)

---

## Person D — Notes for Team AI Usage Declaration

- **Scope covered by Person D:** Hopkins tendency analysis, `k = 2..8` selection, 4-algorithm + PCA (85%) unsupervised clustering (`04_clustering.py`), cluster risk profiling, post hoc flourishing / ARI / NMI evaluation, RQ1 reduced-set clustering across all 4 selectors on both `strict` and `full`, Literature Review + References, Figures `fig_12`–`fig_16`, and 5-slide clustering deck (`slides/Person_D_Presentation.pptx`).
- **Verification performed:** Verified zero use of `flourishing_all4` during preprocessing, PCA, and clustering; fixed GMM numerical stability (`float64`, `reg_covar=1e-3`); validated BIRCH native full-N scalability on 32,934 rows; verified exact cluster-size sums (`3,001 + 7,595 + 22,338 = 32,934`); and cross-checked all figures against CSV tables.
