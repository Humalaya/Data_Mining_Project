# Predicting and Profiling Child Flourishing from National Survey Data: Feature Parsimony, Multi-Paradigm Classification, Unsupervised Risk Segmentation, and Selection Stability

PLACEHOLDER¹, PLACEHOLDER¹, PLACEHOLDER¹, PLACEHOLDER¹  
¹Department of Computer Engineering, Çankaya University, Ankara, Türkiye  
PLACEHOLDER@cankaya.edu.tr

---

## Abstract

Public-sector education and child-wellbeing agencies increasingly rely on national health surveys to target family and school support programs, yet comprehensive instruments often contain hundreds of redundant or high-missingness variables. Using two 2023 National Survey of Children's Health (NSCH) analytical releases — a general school-age cohort (`strict`, N = 32,934, 155 raw columns) and a high-dimensional special-needs subcohort (`full`, N = 1,978, 811 raw columns) — we build and evaluate a leak-free data mining prototype predicting binary child flourishing (`flourishing_all4`). Following strict leakage auditing, range-aware special-code cleaning, exact deduplication (132 active predictors in `strict`, 608 in `full`), and a 14-configuration preprocessing ablation, we investigate Core Research Question 1 (RQ1): whether reduced subsets of 10, 25, 50, and 100 predictors selected by four distinct paradigms (Mutual Information, L1 Logistic Regression path, Random Forest impurity, and LightGBM split gain) match full-set classification and clustering performance. Across 10 classification algorithms under fixed 5-fold stratified cross-validation, Linear SVM achieves the highest accuracy on `strict` (CA = 0.7810, ROC AUC = 0.8539), Logistic Regression achieves the highest General Performance Score (GPS = 0.7707, ROC AUC = 0.8542), and tuned XGBoost reaches ROC AUC = 0.8551; on `full`, AdaBoost leads full-set modeling (CA = 0.6319, GPS = 0.6245, ROC AUC = 0.6662). Crucially, 25 LightGBM-selected predictors retain 99.8% of full-set AUC on `strict`, while 10–25 predictors outperform all 608 variables on `full`. Unsupervised clustering (K-Means, Ward Agglomerative, GMM, BIRCH; target withheld) discovers three child risk tiers spanning a 62.3 percentage-point post hoc flourishing gradient (8.8% → 37.5% → 71.1%). Extension E1 (Jaccard stability) identifies compact 9-variable core sets retaining 97.4% AUC on `strict` and achieving a project-best ROC AUC = 0.6833 on `full`.

**Keywords:** Child Flourishing, NSCH 2023, Feature Selection, Classification, Unsupervised Clustering, Jaccard Stability, General Performance Score, SHAP Interpretability.

---

## 1. Introduction

Public-sector education and child-wellbeing agencies face a recurring resource-allocation challenge: identifying children and families who need targeted academic, mental-health, or clinical support early enough for interventions to succeed, without overburdening families with exhaustive questionnaires. The United States National Survey of Children's Health (NSCH) captures rich multi-domain data spanning physical health, developmental difficulties, emotional wellbeing, family resilience, school engagement, and care access [1]. However, translating raw national survey archives into reliable, interpretable analytical prototypes presents classic Knowledge Discovery in Databases (KDD) challenges: complex skip-logic codes, severe dimensionality, redundant raw-and-derived indicator pairs, target-proximal data leakage, and scalability across tens of thousands of records [2, 3].

In this study, we design and evaluate an end-to-end, leak-free analytical prototype predicting `flourishing_all4` — a binary indicator denoting whether a child meets all four survey-based flourishing criteria (curiosity and interest in learning, task persistence, emotional regulation when challenged, and caring about school performance). To ensure rigorous comparability, we investigate **Core Research Question 1 (RQ1)**: *Can a smaller and more interpretable set of predictors (k = 10, 25, 50, and 100) achieve classification and clustering results comparable to the full valid feature set?* We pair RQ1 with **Extension E1**: *Do distinct feature-selection paradigms select the same variables across cross-validation folds and across techniques (measured via the Jaccard index), and what core predictor panel emerges?*

A distinguishing contribution of our work is evaluating both instructor-released NSCH 2023 analytical datasets side by side: the primary 32,934-child `strict` release and the 1,978-child, 811-column `full` release. Our forensic audit demonstrates that these two files represent fundamentally distinct populations — a general school-age cohort versus an autism/special-health-care-needs subcohort — yielding striking contrasts in optimal classifiers, dimensionality sensitivity, cluster geometry, and core screening panels.

---

## 2. Literature Review

Child flourishing has emerged as a cornerstone positive-health construct beyond the mere absence of disease. Bethell et al. [1] established the NSCH flourishing index (curiosity, persistence, emotional regulation, and school engagement) and demonstrated its strong association with family resilience, adverse childhood experiences (ACEs), and special health care needs across U.S. children. Subsequent NSCH population analyses have linked flourishing deficits to mental, emotional, developmental, and behavioral (MEDB) conditions, peer bullying, parental aggravation, and fragmented care coordination [4, 5].

From a data mining perspective, applying supervised and unsupervised learning to national health surveys requires strict adherence to KDD and CRISP-DM workflows [2, 3]. High-dimensional tabular survey datasets routinely exhibit the curse of dimensionality, where redundant and irrelevant features inflate variance in linear and distance-based learners and dilute Euclidean cluster compactness [3, 6]. Guyon and Elisseeff [7] categorized feature selection into filter (e.g., Mutual Information), embedded (e.g., L1-penalized Lasso regularization), and wrapper/tree-based methods, noting that univariate filters struggle when predictors are strongly collinear while multivariate embedded and tree-ensemble methods automatically suppress duplicate twins.

Because feature rankings can fluctuate across data perturbations, Kalousis et al. [8] formalized feature-selection stability using set-overlap metrics such as the Jaccard index, demonstrating that predictive accuracy alone is insufficient for trustworthy domain discovery when unstable selectors pick arbitrary variables per fold. On the supervised evaluation front, binary classifiers trained on moderately imbalanced public-health outcomes require balanced metrics beyond raw accuracy. De Diego et al. [9] introduced the General Performance Score (GPS), defined as the harmonic mean of confusion-matrix rates (Precision, Recall, Specificity, and Negative Predictive Value), proving that GPS conservatively penalizes classifiers that inflate F1 or accuracy by ignoring the minority class. Finally, Lundberg and Lee [10] introduced SHAP (SHapley Additive exPlanations), providing game-theoretically consistent, direction-aware attributions that bridge accurate tree ensembles (such as XGBoost and LightGBM) with transparent public-sector decision support.

---

## 3. Methodology

### 3.1 Analytical Pipeline & Leakage Prevention

Our analytical pipeline follows the KDD / CRISP-DM lifecycle [2, 3] and enforces strict zero-leakage guarantees across all phases (Fig. 1). Every statistical transformation that learns parameters from data — median/mode imputation, z-score standardization (`StandardScaler`), rare-category aggregation (`OneHotEncoder(min_frequency=10)`), and all four feature-selection rankers — is fitted strictly inside each training fold of a fixed 5-fold stratified cross-validation partition (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`). The binary target `flourishing_all4` is never modified or recomputed, and is completely withheld during all unsupervised preprocessing, PCA projection, and clustering steps.

[INSERT_FIGURE: fig_00_pipeline_flowchart.png]
**Fig. 1.** End-to-end leak-free KDD / CRISP-DM analytical pipeline implemented across both NSCH 2023 datasets (`strict` and `full`).

### 3.2 Feature Selection Paradigms (RQ1)

To compare diverse selection mechanisms without leakage, four distinct paradigms rank all active predictors strictly on each training fold, producing nested top-k subsets for `k ∈ {10, 25, 50, 100}`:
1. **Mutual Information (`MI`, Filter):** Non-parametric information-theoretic dependency (`mutual_info_classif`) with an explicit discrete-feature mask for coded survey variables.
2. **L1-Penalized Logistic Regression (`L1-LR`, Embedded):** Regularization path across 25 log-spaced inverse-penalty values anchored via `l1_min_c`, ranking features by entry step with final `|coef|` tie-breaking.
3. **Random Forest (`RF`, Bagged Tree Ensemble):** Mean decrease in Gini impurity across 400 class-balanced trees (`min_samples_leaf=2`).
4. **LightGBM (`LGBM`, Gradient Boosted Trees):** Cumulative split-gain reduction across 300 class-balanced boosted trees (`learning_rate=0.05`, `num_leaves=31`).

To accelerate repeated RQ1 subset evaluations without compromising leak-free rigor, we engineered a `FoldPreprocessor` that fits univariate imputers, scalers, and one-hot encoders once per training fold and slices the exact output columns corresponding to each selected feature subset — mathematically identical to refitting inside `Pipeline` while achieving a 5–10× speedup.

### 3.3 Classification Algorithms & Evaluation Metrics

We evaluate **10 distinct classification algorithms** spanning seven machine learning paradigms using model-appropriate representations (One-Hot + StandardScaler for linear, margin, and neural models; Ordinal + StandardScaler for distance and probabilistic models; compact Ordinal codes for tree ensembles): Logistic Regression (`C=0.1`), Calibrated Linear SVM (`LinearSVC(C=0.05)` with 3-fold Platt sigmoid calibration), Gaussian Naive Bayes, k-Nearest Neighbors (`k=25`, distance-weighted), Multi-Layer Perceptron (`MLP`, 64–32 hidden units with early stopping), Decision Tree (`CART`), Random Forest (300 trees), AdaBoost (150 depth-1 stumps), XGBoost (250 trees, `tree_method="hist"`), and LightGBM (250 trees). We additionally conduct a 13-configuration hyperparameter tuning study across Logistic Regression, LightGBM, and XGBoost, and compute TreeSHAP attributions [10] to interpret predictor effects.

Every model is evaluated across the 5 stratified folds (mean ± SD) using Classification Accuracy (`CA = (TP+TN)/(TP+TN+FP+FN)`), Precision (`PPV = TP/(TP+FP)`), Recall (`TPR = TP/(TP+FN)`), F1-score (`2·PPV·TPR/(PPV+TPR)`), ROC AUC, and **General Performance Score (GPS)** [9], computed as the harmonic mean of Precision, Recall, Specificity (`TNR = TN/(TN+FP)`), and Negative Predictive Value (`NPV = TN/(TN+FN)`):

`GPS = 4 / (1/Precision + 1/Recall + 1/Specificity + 1/NPV)`

### 3.4 Unsupervised Clustering & Extension E1 Stability

Before clustering, we verify cluster tendency using the **Hopkins statistic** (`H`, 5 repeats of `m=250` points; `H > 0.70` indicates strong clusterability) and sweep `k = 2..8` via K-Means Elbow (SSE) and Silhouette curves. We evaluate **four diverse unsupervised algorithms** — K-Means, Agglomerative Hierarchical Clustering (Ward linkage; full-N on `full`, unsupervised random subsample `n=6,000` on `strict` to avoid O(N²) ~8.7 GB RAM allocation), Gaussian Mixture Models (diagonal covariance, `float64`, `reg_covar=1e-3` to prevent covariance collapse on discrete binary indicators), and **BIRCH** (scalable hierarchical CF-tree clustering running natively on all 32,934 rows) — plus a **PCA (85% variance)** dimensionality-reduction ablation. Internal quality is assessed via Silhouette (subsampled `n=5,000`, 3-seed average on `strict`), Davies–Bouldin (DB), Calinski–Harabasz (CH), and the between-to-within variation ratio `Q = BC / WC`. Only after cluster fitting finishes is `flourishing_all4` revealed to compute post hoc flourishing rates, flourishing spread (percentage points), Adjusted Rand Index (ARI), and Normalized Mutual Information (NMI).

In **Extension E1**, using the identical target, folds, and valid feature sets, we compute pairwise Jaccard similarity `J(A, B) = |A ∩ B| / |A ∪ B|` across all 10 CV-fold pairs per technique (compared against random expectation `E[J_rand] = k / (2p − k)`) and across all 6 technique pairs per size `k`, identifying strict core sets (selected in 20/20 technique × fold runs) and stable core sets (≥80%, ≥16/20 runs) and validating their out-of-fold predictive power.

---

## 4. Data

### 4.1 Source, Dimensions, Class Balance & Cohort Structure

Both datasets originate from the 2023 U.S. National Survey of Children's Health (NSCH) [1], where each row represents one child and `flourishing_all4` is the unmodified binary target (0 missing values and 0 duplicate rows in either release). Crucially, forensic cohort inspection revealed that the two releases represent fundamentally different child populations:

- **`nsch_2023_ml_ready_strict.csv` (Primary Dataset, 32,934 rows × 155 columns):** Represents the general U.S. school-age population, with moderate class balance (`0`: 13,944 [42.34%]; `1`: 18,990 [57.66%]; Fig. 2). Consistent with national prevalence, 94.9% (`31,242`) have never been diagnosed with Autism/ASD (`autism_23 = 1`), 4.4% (`1,441`) currently have ASD, 32.6% have an MEDB condition, and 31.0% have Special Health Care Needs (`SC_CSHCN = 1`). All 155 columns form an exact subset of `full`, with mandatory target items and demographic subgroup variables already removed upstream.
- **`nsch_2023_ml_ready_full.csv` (High-Dimensional Companion, 1,978 rows × 811 columns):** Represents an **ASD and special-health-care-needs subcohort** (`0`: 1,064 [53.79%]; `1`: 914 [46.21%]; Fig. 2). Literally 100% of eligible age 3–17 children (`1,894 / 1,894`) currently have Autism/ASD (`autism_23 = 3`) and an MEDB condition (`MEDB10ScrQ5_23 = 1`), while the remaining 84 rows (4.2%) are toddlers under age 3 (`95 = N/A`); 92.8% qualify as CSHCN (`SC_CSHCN = 1`), and zero non-ASD school-age children appear in `full`. Comparing unique survey weights (`FWC`) confirms 1,402 shared school-age ASD records across both files, whereas `full` adds ~542 children aged 0–5 and `strict` adds ~31,500 general-population school-age children.

[INSERT_FIGURE: fig_01_target_balance.png]
**Fig. 2.** Class distribution of the unmodified binary target `flourishing_all4` across the `strict` (N = 32,934) and `full` (N = 1,978) datasets.

### 4.2 Special Response Codes, Data Quality & Leakage Audit

NSCH encodes structural age skips, non-applicability, and refusals as numeric sentinel codes. Using range-aware detection (converting `{90, 95, 96, 99} → NaN` in narrow survey items with max valid < 90, and only `{990, 995, 996, 999, 9990, 9995, 9996, 9999} → NaN` in wide continuous measures such as `FPL_I1`–`I6`, `HEIGHT`, `WEIGHT`, and `BIRTHWT_OZ_S`), we converted **116,233** special-code cells in `strict` and **364,066** cells in `full` (dominated by 282,660 structural age-skip `90` codes; Fig. 3). We also resolved a raw formatting defect in `full`'s `nomObesity6to17_23`, where missing entries were stored as literal whitespace (`' '`).

[INSERT_FIGURE: fig_02_missingness_top20.png]
**Fig. 3.** Top 20 active predictors by missingness rate after range-aware special-code conversion in `strict` (left) and `full` (right).

A comprehensive single-feature univariate ROC AUC audit verified complete removal of leakage-prone columns (Table 1, Fig. 4). In `strict`, removing 4 non-predictor columns (`child_id`, `FWC`, `STRATUM`, `FIPSST`) and 18 exact duplicate columns (e.g., `MAKEFRIEND == MakeFriend_23`, `BULLY == bully_23`, `CareCoor_23 == CareCoorR_23 == npmCareCoorR_23`) yields **132 active unique predictors** (1 numeric, 131 coded categorical ≤12 levels; maximum univariate AUC = 0.7164 on `bother_23` / `K8Q32`). In `full`, we excluded **38 columns**: 1 ID, 3 survey-design, all 5 mandatory target items (`K6Q71_R`, `K7Q82_R`–`K7Q85_R`), 21 target-derived flourishing/engagement variables (including `flrsh6to17ct`, `cares_23`, `homework_23`, `SchlEngage_23`), 7 zero-variance constants (`K6Q13A`, `K6Q13B`, `YEAR`, `FRSTSOLIDS_DAY_S`, `autism_23`, `AutismInd_23`, `MEDB10ScrQ5_23`), and **1 hidden cohort proxy — `ASDDrType_23`**. In `full`, `ASDDrType_23` exhibited an anomalous univariate AUC = 0.9361 because codes 3–5 had 0.00% flourishing (0/856) versus 85–89% on codes 1–2, whereas in `strict` it behaved normally (95.5% missing/N/A; 10.5%–17.1% flourishing across codes 1–5). Removing 164 exact duplicates leaves **608 active unique predictors** in `full` (18 numeric, 590 categorical; max univariate AUC = 0.6218 on `K2Q30C`). Both active counts (`132` and `608`) exceed 100, guaranteeing clean feasibility for `k ∈ {10, 25, 50, 100}`.

**Table 1.** Summary of data attributes, exclusions, leakage audit, and active predictors across both datasets (complete 155-row and 811-row dictionaries and exclusion tables are provided in `Data.xlsx`).

| Audit Category / Attribute Summary | `strict` (32,934 rows) | `full` (1,978 rows) | Example Variables & Rationale |
|---|---:|---:|---|
| Raw Columns | 155 | 811 | Target `flourishing_all4` unmodified (binary 0/1) |
| Excluded: Identifier (`ID`) | 1 | 1 | `child_id` (non-predictive row index) |
| Excluded: Survey Design | 3 | 3 | `FWC`, `STRATUM`, `FIPSST` (mandatory exclusions) |
| Excluded: Mandatory Target Items | 0 | 5 | `K6Q71_R`, `K7Q82_R`, `K7Q83_R`, `K7Q84_R`, `K7Q85_R` |
| Excluded: Target-Derived Leakage | 0 | 21 | `flrish0to5_23`, `flrish6to17_23`, `flrsh6to17ct`, `cares_23`, `SchlEngage_23`, `nomFlrish*` |
| Excluded: Hidden Proxy Leakage | 0 | 1 | `ASDDrType_23` (AUC = 0.9361; 0/856 flourishing on codes 3–5) |
| Excluded: Zero-Variance Constants | 0 | 7 | `YEAR`, `autism_23`, `AutismInd_23`, `MEDB10ScrQ5_23`, `K6Q13A/B`, `FRSTSOLIDS_DAY_S` |
| Exact Identical Duplicate Columns | 18 | 164 | `MAKEFRIEND == MakeFriend_23`, `sex_23 == SC_SEX`, `BornUSA_23 == BORNUSA` |
| **Active Unique Predictors (Numeric / Cat.)** | **132 (1 / 131)** | **608 (18 / 590)** | Max post-audit univariate AUC: **0.7164** (`strict`) / **0.6218** (`full`) |

[INSERT_FIGURE: fig_03_leakage_audit_auc.png]
**Fig. 4.** Single-feature univariate ROC AUC leakage audit confirming zero residual leakage in `strict` (left, max 0.716) and flagging the `ASDDrType_23` hidden proxy (0.936) in `full` (right).

### 4.3 Empirical Preprocessing Ablation Study

Before committing to preprocessing defaults, we tested 14 configurations across Logistic Regression and LightGBM on both datasets (Fig. 5). Four evidence-backed decisions emerged: (1) **exact deduplication** preserved `strict` accuracy (`0.8542`) while improving `full` LightGBM (`0.6376 → 0.6441`), whereas aggressive collinearity pruning (`|r| ≥ 0.99`) degraded `full` LightGBM (`0.6276`) and left zero headroom above `k = 100` in `strict` — hence exact deduplication was chosen; (2) **model-aware encoding** proved essential: One-Hot + StandardScaler improved Logistic Regression on `strict` (`AUC 0.8480 → 0.8542`, `GPS 0.7636 → 0.7703`), while Ordinal encoding excelled for tree ensembles; (3) **fold-internal Median/Mode imputation** matched Mean/Mode and LightGBM's native NaN handling (`0.8526` vs. `0.8531`) while remaining robust to skew; and (4) **`class_weight='balanced'`** consistently beat unweighted models on **GPS** (`0.7703` vs. `0.7663` for LogReg; `0.7685` vs. `0.7662` for LightGBM) by protecting minority-class Specificity.

[INSERT_FIGURE: fig_04_preprocessing_ablation.png]
**Fig. 5.** Empirical 14-configuration preprocessing ablation study comparing ROC AUC and GPS across Logistic Regression and LightGBM on `strict` (left) and `full` (right).

---

## 5. Analysis and Results

### 5.1 Classification Benchmark, Hyperparameter Tuning & SHAP Interpretability

Tables 2 and 3 report 5-fold stratified CV performance for all 10 classification algorithms sorted by decreasing Classification Accuracy (CA), visualized in Fig. 6. A striking **regime reversal** emerges between datasets:

- **Primary `strict` Dataset (N = 32,934, 132 predictors; Table 2):** Regularized linear/margin models and gradient-boosted trees cluster tightly at the top. **Linear SVM (Calibrated)** achieves the highest Classification Accuracy (**CA = 0.7810 ± 0.0065**, F1 = 0.8198, ROC AUC = 0.8539), **Logistic Regression** achieves the highest baseline **ROC AUC (0.8542 ± 0.0048)** and **GPS (0.7707)** in only 3.9 s, followed closely by **XGBoost** (ROC AUC = 0.8541, GPS = 0.7697), **LightGBM** (0.8522), and **MLP Neural Network** (0.8514). By contrast, **Gaussian Naive Bayes** (AUC = 0.7349, GPS = 0.7084) underperforms due to strong inter-item correlation violating conditional independence, while **CART** (0.8152) and **k-NN** (0.8193, GPS = 0.7000) suffer single-tree variance and high-dimensional distance dilution.
- **Companion `full` Dataset (N = 1,978, 608 predictors; Table 3):** Under high `p/n`, unselected linear and SVM models overfit severely (LogReg AUC = 0.5758, Linear SVM = 0.5669). Instead, **AdaBoost** (150 depth-1 decision stumps acting as built-in feature selectors) wins **#1 across CA (0.6319 ± 0.0346), GPS (0.6245), and ROC AUC (0.6662 ± 0.0298)**, followed by **Random Forest** (AUC = 0.6540) and **XGBoost** (0.6477). Notably, **Gaussian Naive Bayes** illustrates the diagnostic power of GPS: it obtains the highest F1 (`0.6263`) merely by predicting class `1` on 92.8% of children, whereas **GPS plummets to `0.2829`**, immediately exposing its collapsed Specificity.

**Table 2.** Classification performance on `strict` (N = 32,934, 132 predictors, 5-fold stratified CV), sorted by decreasing CA.

| Rank | Algorithm | Family | CA (Mean ± SD) | F1 | Precision | Recall | GPS | ROC AUC (Mean ± SD) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | **Linear SVM (Calibrated)** | Margin (SVM) | **0.7810 ± 0.0065** | **0.8198** | 0.7796 | 0.8645 | 0.7670 | 0.8539 ± 0.0048 |
| 2 | **Logistic Regression** | Linear | 0.7783 ± 0.0070 | 0.8089 | 0.8039 | 0.8140 | **0.7707** | **0.8542 ± 0.0048** |
| 3 | **MLP Neural Network** | Neural Network | 0.7774 ± 0.0051 | 0.8151 | 0.7822 | 0.8511 | 0.7647 | 0.8514 ± 0.0053 |
| 4 | **XGBoost** | Gradient Boost | 0.7768 ± 0.0086 | 0.8066 | **0.8059** | 0.8073 | 0.7697 | 0.8541 ± 0.0046 |
| 5 | **LightGBM** | Leaf-wise Boost | 0.7751 ± 0.0083 | 0.8048 | 0.8055 | 0.8042 | 0.7682 | 0.8522 ± 0.0046 |
| 6 | **AdaBoost** | Reweighting Boost | 0.7723 ± 0.0073 | 0.8126 | 0.7732 | 0.8563 | 0.7578 | 0.8481 ± 0.0047 |
| 7 | **Random Forest** | Bagged Ensemble | 0.7692 ± 0.0061 | 0.8015 | 0.7950 | 0.8081 | 0.7610 | 0.8467 ± 0.0056 |
| 8 | **Decision Tree (CART)** | Single Tree | 0.7460 ± 0.0064 | 0.7815 | 0.7753 | 0.7879 | 0.7366 | 0.8152 ± 0.0069 |
| 9 | **k-NN (k=25)** | Instance-Based | 0.7420 ± 0.0060 | 0.8048 | 0.7137 | **0.9226** | 0.7000 | 0.8193 ± 0.0062 |
| 10 | **Gaussian Naive Bayes** | Probabilistic | 0.7345 ± 0.0058 | 0.7886 | 0.7289 | 0.8589 | 0.7084 | 0.7349 ± 0.0046 |

**Table 3.** Classification performance on `full` (N = 1,978, 608 predictors, 5-fold stratified CV), sorted by decreasing CA.

| Rank | Algorithm | Family | CA (Mean ± SD) | F1 | Precision | Recall | GPS | ROC AUC (Mean ± SD) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | **AdaBoost** | Reweighting Boost | **0.6319 ± 0.0346** | 0.5867 | **0.6090** | 0.5666 | **0.6245** | **0.6662 ± 0.0298** |
| 2 | **Random Forest** | Bagged Ensemble | 0.6193 ± 0.0412 | 0.5814 | 0.5904 | 0.5732 | 0.6139 | 0.6540 ± 0.0441 |
| 3 | **XGBoost** | Gradient Boost | 0.6047 ± 0.0233 | 0.5765 | 0.5702 | 0.5831 | 0.6016 | 0.6477 ± 0.0241 |
| 4 | **LightGBM** | Leaf-wise Boost | 0.6026 ± 0.0209 | 0.5732 | 0.5680 | 0.5798 | 0.5988 | 0.6342 ± 0.0268 |
| 5 | **Decision Tree (CART)** | Single Tree | 0.5976 ± 0.0337 | 0.5964 | 0.5564 | 0.6433 | 0.5971 | 0.6068 ± 0.0309 |
| 6 | **MLP Neural Network** | Neural Network | 0.5859 ± 0.0224 | 0.4987 | 0.5706 | 0.4475 | 0.5618 | 0.6138 ± 0.0298 |
| 7 | **k-NN (k=25)** | Instance-Based | 0.5844 ± 0.0237 | 0.5012 | 0.5661 | 0.4519 | 0.5630 | 0.6034 ± 0.0265 |
| 8 | **Logistic Regression** | Linear | 0.5526 ± 0.0185 | 0.5322 | 0.5147 | 0.5525 | 0.5499 | 0.5758 ± 0.0285 |
| 9 | **Linear SVM (Calibrated)** | Margin (SVM) | 0.5450 ± 0.0188 | 0.2960 | 0.5269 | 0.2102 | 0.4067 | 0.5669 ± 0.0286 |
| 10 | **Gaussian Naive Bayes** | Probabilistic | 0.4884 ± 0.0205 | **0.6263** | 0.4729 | **0.9278** | 0.2829 | 0.5280 ± 0.0208 |

[INSERT_FIGURE: fig_07_classification_leaderboard.png]
**Fig. 6.** 10-algorithm 5-fold CV classification leaderboard comparing ROC AUC, CA, and GPS on `strict` (left) and `full` (right).

Figures 7a and 7b plot the ROC curves of the top 5 classifiers in a single chart per dataset, while Figures 8a and 8b display the out-of-fold confusion matrices strictly for the highest-CA algorithm on each dataset (**Linear SVM** on `strict`: TN = 9,304, FP = 4,640, FN = 2,574, TP = 16,416; **AdaBoost** on `full`: TN = 732, FP = 332, FN = 396, TP = 518).

[INSERT_FIGURE: fig_08a_roc_top5_strict.png]
**Fig. 7a.** ROC curves for the top 5 classifiers on `strict` (N = 32,934) in one chart.

[INSERT_FIGURE: fig_08b_roc_top5_full.png]
**Fig. 7b.** ROC curves for the top 5 classifiers on `full` (N = 1,978) in one chart.

[INSERT_FIGURE: fig_09a_cm_best_strict.png]
**Fig. 8a.** Out-of-fold confusion matrix for the highest-CA algorithm on `strict` — Linear SVM (Calibrated, CA = 0.7810).

[INSERT_FIGURE: fig_09b_cm_best_full.png]
**Fig. 8b.** Out-of-fold confusion matrix for the highest-CA algorithm on `full` — AdaBoost (CA = 0.6319).

**Hyperparameter Tuning & TreeSHAP Interpretability:** Across all 13 tuned configurations, shallower trees and stronger L2 regularization consistently outperformed deeper models, reflecting strong bias–variance control on noisy survey responses. On `strict`, **XGBoost (`max_depth=3, lr=0.05, n=350, reg_lambda=5`)** achieved the project-best **ROC AUC = 0.8551** (vs. `depth=7`: 0.8514), **LightGBM (`leaves=15, reg_lambda=5`)** improved from 0.8522 to **0.8543** (`GPS = 0.7703`), and **LogReg (`C=0.01`)** led **`GPS = 0.7709`**. On `full`, strong L2 regularization (`LogReg C=0.01`) boosted AUC by **+0.0468 (`0.5758 → 0.6226`)**. TreeSHAP attributions (Fig. 9) confirm that general-population flourishing (`strict`) is governed by modifiable academic, behavioral, social, and family levers — led by `GRADES` (mean |SHAP| = 0.380), `MEDB10ScrQ5_23` (0.287), parent-child idea sharing `K8Q21` (0.274), parental aggravation `K8Q31`/`K8Q32` (0.232/0.192), `MakeFriend_23` (0.208), `K7Q70_R` (0.173), and `ScreenTime_23` (0.135) — whereas within the ASD/CSHCN subcohort (`full`), clinical severity and care access dominate (`MentHCare_23`, `ASDAge_23`, `K2Q30C`, `K4Q22_R`, `K2Q36C`).

[INSERT_FIGURE: fig_10_shap_importance.png]
**Fig. 9.** Top 15 predictors ranked by mean |TreeSHAP| impact on flourishing log-odds, color-coded by effect direction on `strict` (left) and `full` (right).

### 5.2 Core RQ1 Results: Full Set vs. Reduced Feature Sets (`k = 10, 25, 50, 100`)

Our RQ1 experiments answer decisively **yes** across both classification (Table 4, Figs. 10–11) and clustering (Section 5.3):

- **On `strict` (132 active predictors):** Multivariate selectors (**LightGBM Gain** and **L1-LR**) dramatically outperform univariate **MI** at compact sizes because MI wastes top-10 slots on redundant correlated twins (`K8Q32`/`bother_23`, `K8Q31`/`DiffCare_23`), dropping LogReg AUC to 0.7986 (93.5%). By contrast, **LightGBM Gain** runs 52× faster than L1-LR (6.0 s vs. 312.2 s across 5 folds) and retains **98.7% of full-set ROC AUC at `k = 10` (0.8430)**, **99.8% at `k = 25` (0.8529; GPS 99.7%–99.9%)**, and **100.0% at `k = 50` (0.8543)** — confirmed consistently across all top-5 classifiers (Fig. 11).
- **On `full` (608 active predictors):** Dimensionality reduction actively **outperforms** the 608-variable full set by eliminating noise. Reducing to **`k = 10` via L1-LR** elevates Logistic Regression from AUC = 0.5757 to **0.6715 (116.6% of full; GPS 0.5510 → 0.6359)**, while **`k = 25` via LGBM Gain** elevates LightGBM to **0.6485 (101.4%)**, and AdaBoost improves to **0.672 at `k = 50`**.

**Table 4.** RQ1 classification retention summary comparing full valid sets against best reduced sets (`k = 10, 25, 50, 100`) across 4 feature-selection techniques.

| Dataset | Size `k` (% Full) | Best Selector (LogReg) | LogReg AUC (% Full) | LogReg GPS | Best Selector (LightGBM) | LGBM AUC (% Full) | Weakest Selector (LogReg AUC) |
|---|---|---|---:|---:|---|---:|---|
| **strict** | Full (132, 100%) | Baseline | 0.8542 (100.0%) | 0.7704 | Baseline | 0.8526 (100.0%) | — |
| **strict** | 10 (7.6%) | **LGBM** | **0.8430 (98.7%)** | 0.7581 | **LGBM** | **0.8414 (98.7%)** | MI (0.7986, 93.5%) |
| **strict** | 25 (18.9%) | **LGBM** | **0.8529 (99.8%)** | 0.7680 | **LGBM** | **0.8511 (99.8%)** | MI (0.8366, 97.9%) |
| **strict** | 50 (37.9%) | **LGBM** | **0.8543 (100.0%)** | 0.7703 | **LGBM** | **0.8525 (100.0%)** | MI (0.8456, 99.0%) |
| **strict** | 100 (75.8%) | **RF** | **0.8544 (100.0%)** | 0.7710 | **RF** | **0.8529 (100.0%)** | MI (0.8513, 99.7%) |
| **full** | Full (608, 100%) | Baseline | 0.5757 (100.0%) | 0.5510 | Baseline | 0.6396 (100.0%) | — |
| **full** | 10 (1.6%) | **L1-LR** | **0.6715 (116.6%)** | **0.6359** | **LGBM** | 0.6279 (98.2%) | RF (0.6203, 107.7%) |
| **full** | 25 (4.1%) | **L1-LR** | **0.6645 (115.4%)** | 0.6240 | **LGBM** | **0.6485 (101.4%)** | MI (0.6480, 112.6%) |
| **full** | 50 (8.2%) | **MI** | **0.6556 (113.9%)** | 0.6081 | **LGBM** | 0.6431 (100.5%) | RF (0.6313, 109.6%) |
| **full** | 100 (16.4%) | **L1-LR** | **0.6287 (109.2%)** | 0.5964 | **L1-LR** | **0.6463 (101.0%)** | LGBM (0.6041, 104.9%) |

[INSERT_FIGURE: fig_05_rq1_selection_curves.png]
**Fig. 10.** RQ1 feature-selection curves across all four paradigms (MI, L1-LR, RF, LGBM) versus full-set baselines (±1 SD band) on `strict` (top) and `full` (bottom).

[INSERT_FIGURE: fig_11_rq1_multimodel_curves.png]
**Fig. 11.** RQ1 best-selector ROC AUC curves verified across top-5 classifier families on `strict` (left) and `full` (right).

### 5.3 Unsupervised Clustering & Post Hoc Child Profiles

Hopkins statistics confirm genuine cluster tendency on both `strict` (**H = 0.7434 ± 0.0060**) and `full` (**H = 0.7696 ± 0.0009**). Elbow and Silhouette sweeps (`k = 2..8`, Fig. 12) peak at `k = 2`, while `k = 3` on `strict` provides a highly actionable 3-tier clinical segmentation. Table 5 compares all four unsupervised algorithms plus PCA (85% variance: `132 → 36d` on `strict`, `608 → 191d` on `full`). On `strict`, **K-Means (PCA 85%)** wins every metric at `k = 2` (Silhouette = **0.3576**, DB = **1.6672**, CH = **10,286.2**, Q = **0.6309**, post hoc spread = **49.22 pp**), while **BIRCH** scales hierarchical clustering natively to all 32,934 rows in 9.2 s and wins `k = 3` Silhouette (**0.3365**) and DB (**2.0787**). GMM trails centroid/hierarchical methods because ordinal/binary survey codes are non-Gaussian.

**Table 5.** Unsupervised clustering evaluation across 4 algorithm families + PCA (target `flourishing_all4` withheld during fitting; revealed post hoc only).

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

[INSERT_FIGURE: fig_12_clustering_k_selection.png]
**Fig. 12.** Optimal cluster count (`k = 2..8`) diagnostics: K-Means Elbow (SSE), Silhouette, and Davies–Bouldin curves with Hopkins tendency on `strict` (left) and `full` (right).

**Cluster Profiles & Post Hoc Flourishing (Figs. 13–14):** Without accessing `flourishing_all4`, K-Means (`k = 3`) on `strict` cleanly partitions children into three clinically distinct tiers: **C0: High-Risk / Complex Needs** (`n = 3,001`, 9.1%, **8.8% flourishing** — elevated CSHCN complexity, multi-condition counts, developmental delay, memory difficulty, mental-health and therapy needs); **C1: Moderate Strain / Emerging Needs** (`n = 7,595`, 23.1%, **37.5% flourishing** — intermediate behavioral/service load representing a high-leverage school early-intervention tier); and **C2: Low-Risk / Thriving Majority** (`n = 22,338`, 67.8%, **71.1% flourishing**). By contrast, full-608 clustering on `full` is dominated by age-group survey-form skips (`FORMTYPE`, `SC_AGE_YEARS`, `BIRTH_YR`), yielding only 4.6–11.7 pp flourishing spread.

[INSERT_FIGURE: fig_14_cluster_profiles_heatmap.png]
**Fig. 13.** Standardized cluster-profile heatmaps (top 14 discriminating features, K-Means `k = 3`) on `strict` (left: clinical/behavioral complexity) and `full` (right: age-module structure).

[INSERT_FIGURE: fig_15_cluster_flourishing_rates.png]
**Fig. 14.** Post hoc `flourishing_all4` rates and cluster sizes across the three unsupervised K-Means clusters versus population baselines.

**RQ1 Clustering Comparison (Fig. 15):** Reduced feature sets improve both internal compactness and external flourishing alignment. On `strict`, `LGBM (k = 10)` and `L1-LR (k = 25)` widen post hoc flourishing spread from **49.2 pp → 56.0 pp** (`ARI 0.182 → 0.236`), while `MI (k = 10)` maximizes Silhouette (**0.4558**) and minimizes DB (**1.0319**). On `full`, `MI` and `L1-LR` (`k = 10–25`) triple Silhouette (`0.078 → 0.228 / 0.207`), halve DB (`3.95 → 1.77`), and **multiply post hoc flourishing spread 4.5× (`4.56 pp → 20.4–21.4 pp`)**, proving the improvement reflects genuine removal of irrelevant age-skip noise rather than merely lower dimensionality.

[INSERT_FIGURE: fig_16_rq1_clustering_vs_k.png]
**Fig. 15.** RQ1 unsupervised clustering quality (Silhouette and post hoc flourishing spread) across `k = 10, 25, 50, 100` for all four feature selectors versus full sets.

---

## 6. Extension E1: Feature-Selection Stability & Core Predictors

Using the identical target, 5-fold splits, and valid predictor sets (`p = 132` on `strict`, `p = 608` on `full`), Extension E1 evaluates whether the four selection techniques consistently choose the same predictors across folds and across methods (Table 6, Figs. 16–18).

**Table 6.** Extension E1 mean pairwise Jaccard stability across 5 CV folds (10 fold pairs) versus theoretical random baseline `k / (2p − k)`.

| Dataset | Technique | `k = 10` | `k = 25` | `k = 50` | `k = 100` | Stability Profile |
|---|---|---:|---:|---:|---:|---|
| **strict** (`p=132`) | **MI** | **1.0000** | **1.0000** | **1.0000** | 0.9667 | Deterministic univariate ranks (weaker efficiency at `k=10`) |
| **strict** (`p=132`) | **RF** | 0.8909 | 0.9236 | 0.9345 | **0.9842** | Highest multivariate stability |
| **strict** (`p=132`) | **LGBM** | 0.8364 | 0.8468 | 0.8661 | 0.9456 | Best speed-accuracy-stability trade-off |
| **strict** (`p=132`) | **L1-LR** | 0.8273 | 0.8202 | 0.7430 | 0.7395 | Lowest stability (L1 swaps correlated twins) |
| **strict** (`p=132`) | *Random Baseline* | *0.0394* | *0.1046* | *0.2336* | *0.6098* | All methods exceed random by **1.2×–25.4×** |
| **full** (`p=608`) | **RF** | 0.5678 | **0.8524** | **0.7582** | **0.7576** | Most stable in high-dimensional small-N regime |
| **full** (`p=608`) | **LGBM** | **0.6457** | 0.5492 | 0.5827 | 0.5089 | Strongest at `k=10`, solid at `k=25..100` |
| **full** (`p=608`) | **MI** | 0.4015 | 0.5036 | 0.6142 | 0.5601 | Moderate stability |
| **full** (`p=608`) | **L1-LR** | 0.6195 | 0.3659 | 0.3133 | 0.3483 | Severe collinearity instability beyond `k=10` |
| **full** (`p=608`) | *Random Baseline* | *0.0083* | *0.0210* | *0.0429* | *0.0896* | All methods exceed random by **3.9×–77.8×** |

[INSERT_FIGURE: fig_17_e1_jaccard_across_folds.png]
**Fig. 16.** Extension E1 fold-to-fold Jaccard stability across `k = 10, 25, 50, 100` compared against random selection on `strict` (left) and `full` (right).

Cross-technique agreement (Fig. 17) is highest between the two tree ensembles (`RF vs. LGBM`: 0.44–0.61 on `strict`, 0.47–0.57 on `full`) and lowest between univariate `MI` and multivariate `LGBM`/`L1-LR` (0.19–0.28 at `k ≤ 50`), directly confirming that multivariate selectors deduplicate collinear survey pairs.

[INSERT_FIGURE: fig_18_e1_jaccard_between_techniques.png]
**Fig. 17.** Extension E1 cross-technique pairwise Jaccard heatmaps averaged over 5 folds across `k = 10, 25, 50, 100`.

**Core Predictor Sets & Out-of-Fold Validation (Fig. 18):**
- **`strict` 9-Variable Strict Core (unanimously selected in ALL 20/20 technique × fold sets at `k = 50`):** `MEDB10ScrQ5_23` (only variable in 20/20 even at `k = 10`), `GRADES`, `MakeFriend_23`, `MedRiskct_23` (all four 20/20 at `k = 25`), plus `K7Q70_R`, `K8Q21`, `MEMORYCOND`, `bullied_23`, and `K7Q04R_R`. Evaluated under 5-fold CV, these **9 variables alone (6.8% of 132)** achieve **XGBoost ROC AUC = 0.8325, GPS = 0.7513, CA = 0.7600** (**97.4% of full-set AUC** and **97.7% of full-set GPS**).
- **`full` 9-Variable Stable Core (≥80% of 20 sets at `k = 50`):** `K2Q30C`, `ASDAge_23`, `HCABILITY` (3 strict 20/20 variables), plus `K4Q22_R`, `K2Q36C`, `MentHCare_23`, `A1_SEX`, `cntdiff`, and `SpEdAge_23`. Evaluated under 5-fold CV, these **9 variables (1.5% of 608)** achieve **Logistic Regression ROC AUC = 0.6833, GPS = 0.6304, CA = 0.6309, F1 = 0.6228** — the **highest ROC AUC achieved by any model on `full`**, beating full-set Logistic Regression by +0.0938 AUC and outperforming full-set AdaBoost (0.6662).
- **Zero Cross-Cohort Overlap (`0/9` shared):** General school-age screening (`strict`) relies on academic, peer-social, and parent-child communication indicators, whereas ASD/CSHCN care planning (`full`) relies on clinical severity and mental-health service indicators.

[INSERT_FIGURE: fig_19_e1_core_set_domains.png]
**Fig. 18.** NSCH domain distribution of the 9-variable stable core predictor sets at `k = 50` on `strict` (left) and `full` (right).

---

## 7. Conclusions & Responsible Public-Sector Deployment

This study built and audited a leak-free child-flourishing analytical prototype across two complementary NSCH 2023 cohorts (`strict`, N = 32,934; `full`, N = 1,978). Answering **RQ1**, compact feature subsets of **25 LightGBM-selected predictors** retain **99.8% of full-set ROC AUC (`0.8529`)** on `strict` while sharpening unsupervised flourishing separation (`49.2 → 56.0 pp`), and **9–25 predictors strictly outperform all 608 variables** on `full` (`AUC 0.576 → 0.683`; clustering spread `4.6 → 21.4 pp`). Answering **Extension E1**, Random Forest and LightGBM offer the strongest multivariate selection stability across folds (`Jaccard = 0.84–0.98` on `strict`), yielding validated 9-variable core panels with **0/9 overlap** between general school-age children and ASD/CSHCN cohorts.

**Actionable Agency Recommendations:**
1. **Adopt Dual Short-Form Screening Panels:** Deploy the 9-to-25-item behavioral, school, and family-communication panel (`strict` core) for general school-district needs assessments (cutting survey length by 80–93%), and the 9-item clinical-severity and care-access panel (`full` core) for specialized ASD/IEP service planning.
2. **Budget via Three-Tier Support Allocation:** Use our unsupervised risk profiles to allocate proportional funding across intensive clinical case management (~9% high-risk tier, 8.8% flourishing), proactive school counseling (~23% moderate-strain tier, 37.5% flourishing), and universal light-touch enrichment (~68% thriving tier).
3. **Safeguard Responsible Use:** Because individual yes/no accuracy is ~78.1% on `strict` (~22% error rate) and ~63.2% on `full`, predicted probabilities must **never** be used for punitive student labeling or automated eligibility denial. Models should operate strictly as aggregate planning aids and voluntary early-warning referrals reviewed by qualified educators and clinicians, with routine leakage auditing (as demonstrated by catching `ASDDrType_23`). Future work may apply Association Rule Mining (Apriori/FP-Growth) to discover co-occurring multi-risk combinations and evaluate demographic fairness across income, insurance, and family-structure subgroups.

---

## References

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

## AI Usage Declaration

- **AI tools used:** Antigravity AI coding & analytical assistant (powered by Google DeepMind Gemini).
- **Purpose of use:** Assisting with Python pipeline architecture, exploratory data auditing scripts, visualization generation (matplotlib/seaborn), optimization of cross-validation and clustering routines, structuring of academic report prose, and PowerPoint layout automation.
- **Example prompts or requests:** "Analyze both NSCH 2023 CSVs (strict 32.9k and full 1.98k), audit for leakage and special codes before modeling, run a 14-config preprocessing ablation, compare 4 feature selection paradigms for RQ1, benchmark 10 classification algorithms with 5-fold stratified CV and GPS, run 4 unsupervised clustering algorithms without the target label, and run Extension E1 Jaccard stability."
- **Code or text accepted from AI:** Modular Python scripts (`preprocess.py`, `01a_deep_audit.py`, `01_eda_and_preprocessing.py`, `02_feature_selection.py`, `03_classification_benchmark.py`, `04_clustering.py`, `05_extension_e1_jaccard.py`, `05b_polish_fixes.py`, `06a_trim_to_10_classifiers.py`) and structured draft sections of the report and presentation.
- **Code or text substantially modified by the team:** Project scope decisions (dual-dataset inclusion of `strict` and `full`, RQ1 + Extension E1 selection, trimming the final benchmark from 13 to 10 distinct classifiers, aligning the best-CA confusion matrix to the LNCS template, verifying cohort differences and `ASDDrType_23` exclusion, and refining plain-language explanations and presentation styling against Checklist v14 and Abela's Slide Chooser).
- **How the team verified correctness:** Every script was executed end-to-end in an isolated Python 3.12 virtual environment with deterministic `SEED = 42`; automated assertions verified fold row alignment, zero target modification, nested subset invariants (`top-10 ⊂ top-25 ⊂ top-50 ⊂ top-100`), zero residual univariate AUC > 0.85 after exclusions, and exact OOF confusion-matrix totals (`TN+FP+FN+TP = 32,934` and `1,978`); all 22 generated figures were visually inspected and cross-checked against CSV result tables.
