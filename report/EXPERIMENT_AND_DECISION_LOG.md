# CENG 464 — Experiment & Engineering Decision Log

This living laboratory notebook documents **every dataset discovery, edge case, alternative method tested, empirical comparison, and final modeling decision** across all phases of our NSCH 2023 Child Flourishing (`flourishing_all4`) analytical prototype.

---

## Phase 1 — Exploratory Data Analysis, Leakage Audit & Preprocessing

### 1.1 Dual-Dataset Architecture (`strict` vs. `full`)
We analyzed **both** instructor-released versions of the NSCH 2023 dataset:

| Property | `nsch_2023_ml_ready_strict.csv` (Primary) | `nsch_2023_ml_ready_full.csv` (Companion) |
|---|---|---|
| **Raw Dimensions** | **32,934 rows × 155 columns** | **1,978 rows × 811 columns** |
| **Duplicate Rows (excl. `child_id`)** | 0 | 0 |
| **Target (`flourishing_all4`)** | `0`: 13,944 (42.34%) · `1`: 18,990 (57.66%) · 0 missing | `0`: 1,064 (53.79%) · `1`: 914 (46.21%) · 0 missing |
| **Cohort Composition** | General school-age child population (`ASDDrType_23 = 96 [N/A]` for 94.9%) | **ASD / MEDB-enriched subcohort**: `autism_23 = 3` (1,894/1,978) and `MEDB10ScrQ5_23 = 1` (1,894/1,978) are **constant** after code conversion; `SC_CSHCN = 1` for 92.8%; spans all 3 age groups (`age3_23`: 1=542, 2=710, 3=726) |
| **Excluded Columns** | **4** (1 ID + 3 survey-design) | **38** (1 ID + 3 survey-design + 5 mandatory + 21 target-derived + 1 hidden-proxy + 7 constant) |
| **Valid Predictors (All)** | 150 | 772 |
| **Exact Identical Duplicate Columns** | **18** (e.g., `MAKEFRIEND == MakeFriend_23`, `BULLY == bully_23`, `CareCoor_23 == CareCoorR_23 == npmCareCoorR_23`) | **164** (e.g., `sex_23 == SC_SEX`, `BornUSA_23 == BORNUSA`, `fruit_23 == FRUIT`) |
| **Active Unique Predictors** | **132** (1 numeric + 131 coded categorical ≤12 levels) | **608** (18 numeric + 590 coded categorical ≤12 levels) |
| **Near-Duplicate Pairs ($\|r_{\text{Spearman}}\| \ge 0.99$)** | 34 pairs (would drop 32 cols → 100 remaining) | 134 pairs (would drop 122 cols → 486 remaining) |

### 1.2 Critical Data Quality & Leakage Discoveries
1. **Hidden Proxy Anomaly Solved (`ASDDrType_23` in `full` vs. `strict`)**:
   - In `full`, `ASDDrType_23` exhibits an anomalous **univariate ROC AUC = 0.9361** (non-null): codes `1` and `2` have **89.03%** and **85.34%** flourishing rates, whereas codes `3` (n=530), `4` (n=187), and `5` (n=139) have **0.00% flourishing (856/856 non-flourishing!)**. This is a stark cohort/sampling leakage artifact in `full`, whereas in `strict`, `ASDDrType_23` behaves normally (`96 = N/A` for 31,242 rows; among the 1,474 ASD children across codes 1–5, flourishing ranges realistically between 10.5% and 17.1%).
   - **Decision**: Exclude `ASDDrType_23` in `full` under `hidden-proxy`; keep it in `strict` (where its 95.5% missingness after converting `96` and `99` is handled fold-internally and tested via feature selection).
2. **Missed Target-Derived Leakage Fixed (`flrsh6to17ct` + 20 Flourishing/Engagement Derivatives in `full`)**:
   - Earlier team version `v2` dropped `flrsh0to5ct` but left `flrsh6to17ct` inside `full`. We audited all 811 columns and excluded all **21 target-proximal flourishing and school-engagement derivatives** (`K6Q70_R`, `K6Q72_R`, `K6Q73_R`, `flrsh0to5ct`, `flrish0to5_23`, `tender_23`, `resil0to5_23`, `curious0to5_23`, `smile_23`, `flrsh6to17ct`, `flrish6to17_23`, `curious6to17_23`, `finishes_23`, `resil6to17_23`, `flourish6mto17_23`, `nomFlrish6mto5_23`, `nomFlrish6to17_23`, `nomFlrish6to17CSHCN_23`, `cares_23`, `homework_23`, `SchlEngage_23`), plus all **5 mandatory exclusions** (`K6Q71_R`, `K7Q82_R`, `K7Q83_R`, `K7Q84_R`, `K7Q85_R`).
   - After exclusions, the maximum single-feature univariate AUC is **0.7164** in `strict` (`bother_23` / `K8Q32`) and **0.6218** in `full` (`K2Q30C`) — confirming zero target leakage remains in either dataset.
3. **Whitespace-Encoded Missing String Bug (`nomObesity6to17_23` in `full`)**:
   - Raw `full` stored missing values in `nomObesity6to17_23` as literal spaces (`' '`), causing `pandas` to parse it as a string column (`['2', '90', '1', ' ']`) and crashing naive numeric pipelines. We coerced stripped empty strings to `NaN` prior to special-code conversion.
4. **Special Response Codes Safely Converted (Range-Aware)**:
   - Narrow survey items (`max valid < 90`): `{90, 95, 96, 99} -> NaN`.
   - Wide-range numeric items (`max valid >= 90`: 1 col in `strict` [`FWC`], 12 cols in `full` [`FWC`, `HEIGHT`, `BIRTH_YR`, `YEAR`, `BIRTHWT_OZ_S`, `WEIGHT`, `FPL_I1`..`I6`]): only `{990, 995, 996, 999, 9990, 9995, 9996, 9999} -> NaN`, preserving valid values like 96 oz birth weight or 95% FPL.
   - Totals converted: **116,233 cells** in `strict` (`95`: 40,760; `96`: 31,242; `99`: 44,231) and **364,066 cells** in `full` (`90`: 282,660 structural age-skips; `95`: 61,627; `96`: 6,543; `99`: 11,989; `9990`: 1,084; `9999`: 163).
5. **RQ1 Set-Size Feasibility Check (`k in {10, 25, 50, 100}`)**:
   - After removing 4 excluded columns and 18 exact duplicates from `strict`, **132 active unique predictors remain** (`132 >= 100`), so all four required RQ1 sizes (`10, 25, 50, 100`) execute cleanly without capping (`k = 100` represents 75.8% of the active feature space; in `full`, `608 >= 100`, where `k = 100` represents 16.4%).

### 1.3 Empirical Preprocessing Ablation Study (5-Fold Stratified CV, `SEED = 42`)
Before locking in our preprocessing pipeline, we empirically tested **14 configurations** across **2 distinct classifier families** (Linear: `LogisticRegression C=0.1`; Gradient-Boosted Tree: `LightGBM`) on **both** `strict` and `full` (`tables/part1_preprocessing_ablation.csv`):

#### Strict Dataset (N = 32,934)
| Model | Configuration | Features | CA | F1 | GPS | ROC AUC |
|---|---|---:|---:|---:|---:|---:|
| LogReg | A1: Raw Valid (w/ dups) \| Ordinal \| Med/Mode \| Balanced | 150 | 0.7715 | 0.8030 | 0.7637 | 0.8480 |
| LogReg | A2: Exact-Dedup \| Ordinal \| Med/Mode \| Balanced | 132 | 0.7714 | 0.8029 | 0.7636 | 0.8480 |
| LogReg | **A3: Exact-Dedup \| OneHot \| Med/Mode \| Balanced** | **132** | **0.7779** | **0.8086** | **0.7703** | **0.8542** |
| LogReg | A4: Exact-Dedup \| OneHot \| Mean/Mode \| Balanced | 132 | 0.7779 | 0.8086 | 0.7703 | 0.8542 |
| LogReg | A5: Exact-Dedup \| OneHot \| Med/Mode + MissInd \| Balanced | 132 | 0.7778 | 0.8084 | 0.7702 | 0.8540 |
| LogReg | A6: Exact-Dedup \| OneHot \| Med/Mode \| Unweighted | 132 | 0.7805 | 0.8197 | 0.7663 | 0.8542 |
| LogReg | A7: Collinearity-Pruned ($\|r\|<0.99$) \| OneHot \| Balanced | 100 | 0.7778 | 0.8085 | 0.7702 | 0.8543 |
| LightGBM | B1: Raw Valid (w/ dups) \| Ordinal \| Med/Mode \| Balanced | 150 | 0.7752 | 0.8047 | 0.7684 | 0.8527 |
| LightGBM | **B2: Exact-Dedup \| Ordinal \| Med/Mode \| Balanced** | **132** | **0.7753** | **0.8048** | **0.7685** | **0.8526** |
| LightGBM | B3: Exact-Dedup \| OneHot \| Med/Mode \| Balanced | 132 | 0.7762 | 0.8053 | 0.7695 | 0.8534 |
| LightGBM | B4: Exact-Dedup \| Ordinal \| Med/Mode + MissInd \| Balanced | 132 | 0.7759 | 0.8053 | 0.7692 | 0.8526 |
| LightGBM | B5: Exact-Dedup \| Ordinal \| Native NaN (No Impute) \| Balanced | 132 | 0.7755 | 0.8046 | 0.7688 | 0.8531 |
| LightGBM | B6: Exact-Dedup \| Ordinal \| Med/Mode \| Unweighted | 132 | 0.7791 | 0.8170 | 0.7662 | 0.8530 |
| LightGBM | B7: Collinearity-Pruned ($\|r\|<0.99$) \| Ordinal \| Balanced | 100 | 0.7744 | 0.8036 | 0.7677 | 0.8524 |

#### Full Dataset (N = 1,978)
| Model | Configuration | Features | CA | F1 | GPS | ROC AUC |
|---|---|---:|---:|---:|---:|---:|
| LogReg | A1: Raw Valid (w/ dups) \| Ordinal \| Med/Mode \| Balanced | 772 | 0.5632 | 0.5396 | 0.5609 | 0.5820 |
| LogReg | **A2: Exact-Dedup \| Ordinal \| Med/Mode \| Balanced** | **608** | **0.5687** | **0.5438** | **0.5661** | **0.5840** |
| LogReg | A3: Exact-Dedup \| OneHot \| Med/Mode \| Balanced | 608 | 0.5531 | 0.5331 | 0.5505 | 0.5759 |
| LogReg | A4: Exact-Dedup \| OneHot \| Mean/Mode \| Balanced | 608 | 0.5515 | 0.5306 | 0.5489 | 0.5756 |
| LogReg | A5: Exact-Dedup \| OneHot \| Med/Mode + MissInd \| Balanced | 608 | 0.5480 | 0.5245 | 0.5453 | 0.5799 |
| LogReg | A6: Exact-Dedup \| OneHot \| Med/Mode \| Unweighted | 608 | 0.5521 | 0.5131 | 0.5460 | 0.5760 |
| LogReg | A7: Collinearity-Pruned ($\|r\|<0.99$) \| OneHot \| Balanced | 486 | 0.5581 | 0.5385 | 0.5560 | 0.5779 |
| LightGBM | B1: Raw Valid (w/ dups) \| Ordinal \| Med/Mode \| Balanced | 772 | 0.6097 | 0.5787 | 0.6059 | 0.6376 |
| LightGBM | **B2: Exact-Dedup \| Ordinal \| Med/Mode \| Balanced** | **608** | **0.6051** | **0.5670** | **0.5997** | **0.6441** |
| LightGBM | B3: Exact-Dedup \| OneHot \| Med/Mode \| Balanced | 608 | 0.6138 | 0.5810 | 0.6092 | 0.6376 |
| LightGBM | **B4: Exact-Dedup \| Ordinal \| Med/Mode + MissInd \| Balanced** | **608** | **0.6137** | **0.5817** | **0.6094** | **0.6449** |
| LightGBM | B5: Exact-Dedup \| Ordinal \| Native NaN (No Impute) \| Balanced | 608 | 0.6041 | 0.5644 | 0.5979 | 0.6427 |
| LightGBM | B6: Exact-Dedup \| Ordinal \| Med/Mode \| Unweighted | 608 | 0.6142 | 0.5749 | 0.6083 | 0.6408 |
| LightGBM | B7: Collinearity-Pruned ($\|r\|<0.99$) \| Ordinal \| Balanced | 486 | 0.6021 | 0.5704 | 0.5981 | 0.6276 |

### 1.4 Concrete Part 1 Decisions & Why They Won
1. **Exact-Duplicate Removal (`150 -> 132` on `strict`, `772 -> 608` on `full`)**:
   - Removing exact duplicates yields zero loss in predictive accuracy (and actually **improves** LightGBM AUC on `full` from `0.6376` to `0.6441` and LogReg AUC from `0.5820` to `0.5840`) while preventing arbitrary tie-breaking during RQ1 feature selection and E1 Jaccard stability.
   - By contrast, aggressive collinearity pruning (`|r| >= 0.99`) slightly **hurt** LightGBM on `full` (`0.6441 -> 0.6276`, -0.0165 AUC) and reduced `strict` to exactly 100 columns (eliminating headroom above `k=100`). Therefore, we **keep the exact-deduplicated sets (132 on `strict`, 608 on `full`)** and let RQ1 feature selection handle correlated variables cleanly.
2. **Model-Aware Encoding (One-Hot + Scaling for Linear/Margin/Neural vs. Ordinal for Tree/Ensemble)**:
   - On `strict` (32,934 rows), **One-Hot + StandardScaler boosted Logistic Regression substantially** (`AUC 0.8480 -> 0.8542`, `+0.0062`; `GPS 0.7636 -> 0.7703`, `+0.0067`) because survey response codes are not strictly equidistant. On `full` (only 1,978 rows × 608 cols), one-hot expansion inflates dimensionality (`p >> n`), slightly hurting LogReg (`0.5840 -> 0.5759`), while LightGBM with Ordinal encoding achieved the highest AUC (`0.6441`).
   - **Decision**: Use **One-Hot + StandardScaler** for linear, SVM, k-NN, and MLP models on `strict` (with `min_frequency=10` to control rare dummy explosion), and **Ordinal** (compact integer codes) for tree ensembles (RF, Extra Trees, Decision Tree, AdaBoost, GradientBoosting, XGBoost, LightGBM), Naive Bayes, and feature-ranking so every feature keeps a single interpretable column name!
3. **Imputation Strategy (Fold-Internal Median [numeric] + Mode [categorical])**:
   - Median/Mode matched Mean/Mode identically on `strict` (`AUC = 0.8542`) and outperformed Mean/Mode on `full` (`0.5759` vs `0.5756`), while staying robust to skewed numeric variables (`BIRTHWT_OZ_S`, `FPL_I1`). Native NaN handling in LightGBM gave nearly identical AUC (`0.8531` vs `0.8526` on `strict`), confirming imputation introduces negligible distortion while keeping all 12 classifiers on an identical preprocessing footing.
4. **Class Weighting (`class_weight='balanced'` vs. Unweighted)**:
   - Look at the **GPS vs. CA/F1 trade-off** on `strict`: Unweighted models achieved slightly higher CA (`0.7805` vs `0.7779`) and F1 (`0.8197` vs `0.8086`) by favoring the 57.7% majority class (`flourishing=1`), **but** `class_weight='balanced'` achieved **higher GPS** (`0.7703` vs `0.7663` for LogReg; `0.7685` vs `0.7662` for LightGBM) because GPS harmonically penalizes weaker Specificity/NPV on the non-flourishing minority class!
   - **Decision**: Use `class_weight='balanced'` (or `scale_pos_weight` for XGBoost) as our primary setting to protect sensitivity to at-risk non-flourishing children (higher GPS), while explicitly noting the unweighted CA/F1 trade-off in the report.
5. **Why `strict` Achieves Much Higher Predictability (`AUC ~ 0.854`) than `full` (`AUC ~ 0.645`)**:
   - `strict` (N = 32,934) spans the general school-age population with strong behavioral/risk contrast (and 16.6× larger sample size), whereas `full` (N = 1,978) is an already high-risk ASD/CSHCN subcohort (92.8% CSHCN, 95.8% ASD) where within-cohort variance is narrower and `p = 608` is high relative to `n = 1,978`. Analyzing **both** datasets gives an exceptionally rich scientific narrative!


---

## Phase 2 — Feature Selection Across 4 Distinct Paradigms (RQ1)

### 2.1 Four Feature Selection Algorithms Evaluated (Leak-Free, Inside Each CV Fold)
To ensure genuine algorithmic diversity (exceeding the ≥3 requirement), we implemented four distinct feature selection families strictly on each training fold (`tables/{strict,full}_feature_rankings.csv` and `data/processed/feature_sets_{strict,full}.json`):

| Paradigm | Algorithm | How It Ranks Predictors | Runtime (`strict`, 5 folds) | Runtime (`full`, 5 folds) |
|---|---|---|---:|---:|
| **Filter (Info-Theoretic)** | **MI** (`mutual_info_classif`) | Non-parametric mutual information with discrete-feature mask | **2.9 s** | **5.0 s** |
| **Embedded (Linear Sparse)** | **L1-LR** (Lasso Path, 25 Cs) | Regularization entry order along L1 Logistic Regression path + `|coef|` tie-break | 312.2 s | 63.9 s |
| **Bagged Trees (Impurity)** | **RF** (400-tree Balanced RF) | Mean decrease in Gini impurity across bagged trees | 39.6 s | 6.9 s |
| **Boosted Trees (Split Gain)** | **LGBM** (300-tree LightGBM) | Cumulative split-gain reduction across sequential boosted trees | **6.0 s** | **4.8 s** |

*(Optimization note: Using our `FoldPreprocessor` to fit univariate imputation/scaling/encoding once per fold and slice subsets reduced the entire 34-experiment RQ1 preview sweep to **99.8 s** on 32.9k rows and **31.8 s** on 1.98k rows with zero leakage.)*

### 2.2 Headline RQ1 Results — Strict Dataset (N = 32,934; Full = 132 Active Predictors)
Full-set baselines: **LogReg (OneHot)** `CA=0.7780, F1=0.8086, GPS=0.7704, AUC=0.8542` | **LightGBM (Ordinal)** `CA=0.7753, F1=0.8048, GPS=0.7685, AUC=0.8526`.

| Size `k` | Best Selector (LogReg) | LogReg AUC (% Full) | LogReg GPS (% Full) | Best Selector (LightGBM) | LGBM AUC (% Full) | LGBM GPS (% Full) | Weakest Selector |
|---:|---|---:|---:|---|---:|---:|---|
| **10** (7.6% of vars) | **LGBM** (L1-LR 2nd) | **0.8430 (98.7%)** | **0.7581 (98.4%)** | **LGBM** (L1-LR 2nd) | **0.8414 (98.7%)** | **0.7574 (98.6%)** | MI (0.7986 / 93.5%) |
| **25** (18.9% of vars) | **LGBM** (L1-LR 0.8527) | **0.8529 (99.8%)** | **0.7680 (99.7%)** | **LGBM** (L1-LR 0.8504) | **0.8511 (99.8%)** | **0.7677 (99.9%)** | MI (0.8366 / 97.9%) |
| **50** (37.9% of vars) | **LGBM** (L1-LR 0.8542) | **0.8543 (100.0%)** | **0.7703 (100.0%)** | **LGBM** (L1-LR 0.8523) | **0.8525 (100.0%)** | **0.7682 (100.0%)** | MI (0.8456 / 99.0%) |
| **100** (75.8% of vars) | **RF** (0.8544) / LGBM/L1-LR | **0.8544 (100.0%)** | **0.7710 (100.1%)** | **RF** (0.8529) / LGBM | **0.8529 (100.0%)** | **0.7685 (100.0%)** | MI (0.8513 / 99.7%) |

**Why MI lagged at `k = 10` (Crucial Analytical Finding!):**
- Mutual Information (`MI`) evaluates each variable **univariately** (ignoring redundancy). Because `strict` contains 34 strongly correlated near-duplicate pairs (e.g., `K8Q32` & `bother_23`, `K8Q31` & `DiffCare_23`, `MedRiskct_23` & `MedRisk2more_23`, `CondCnt_23` & `Cond2more_23`), MI spends multiple slots of its top-10 budget picking redundant twins — dropping LogReg AUC to **0.7986 (93.5%)**.
- By contrast, **multivariate selectors** (**LGBM Gain** and **L1-LR**) automatically penalize redundant twins once one copy enters, retaining **98.7% of full-set ROC AUC with just 10 variables (7.6% of predictors)** and **99.8% with 25 variables (18.9% of predictors)** — and matching **100.0% at 50 variables**! Furthermore, **LGBM** ranked all 5 folds in **6.0 seconds** vs. **312.2 seconds** for L1-LR (**52× faster**) while winning at `k = 10, 25, 50`!

### 2.3 Headline RQ1 Results — Full Dataset (N = 1,978; Full = 608 Active Predictors)
Full-set baselines: **LogReg (OneHot)** `CA=0.5536, F1=0.5333, GPS=0.5510, AUC=0.5757` (severely overfit under `p = 608` vs `n = 1,978`) | **LightGBM (Ordinal)** `CA=0.6031, F1=0.5662, GPS=0.5980, AUC=0.6396`.

- **Dramatic Curse-of-Dimensionality Cure on `full`**:
  - For **Logistic Regression**, reducing 608 variables to just **`k = 10` via L1-LR** boosted ROC AUC from **0.5757 → 0.6715 (116.6% of full!)**, F1 from **0.5333 → 0.6307**, and GPS from **0.5510 → 0.6359 (115.4% of full!)** — making **L1-LR (k=10) + LogReg** the single highest-scoring model across all `full` configurations!
  - For **LightGBM**, **`k = 25` via LGBM Gain** beat the 608-variable full set (`AUC 0.6485` [101.4%], `GPS 0.6104` [102.1%], `F1 0.5872`).
- **Consensus Top Predictors (`fig_06_top15_predictors_comparison.png`)**:
  - **`strict` (general child cohort)**: `MEDB10ScrQ5_23` (mental/emotional/behavioral problems, mean rank #3.75), `GRADES` (#8.05), `MakeFriend_23` (#8.05), `MedRiskct_23` (#9.10), `K7Q70_R` (argues too much, #14.80), `MEMORYCOND` (#16.65), `K8Q21` (parent-child idea sharing, #19.00), `K7Q04R_R` (school contacted parent, #20.45), `bullied_23` (#24.80), `A1_MENTHEALTH` (#25.00).
  - **`full` (ASD/CSHCN subcohort)**: `K2Q30C` (learning disability severity, #7.15), `K4Q22_R` (mental health counseling, #13.30), `HCABILITY` (health affects ability, #14.65), `ASDAge_23` (age of ASD diagnosis, #15.80), `A1_SEX` (#26.95), `SpEdAge_23` (#36.30), `K2Q36C` (developmental delay severity, #40.65), `IntDisSev_23` (#40.85).

### 2.4 Part 2 Decision Summary
- **Overall RQ1 Answer (Preview, to be confirmed across 12 classifiers in Part 3 & 4 clusterers in Part 4)**: **Yes.** On `strict`, **25 predictors (LGBM Gain or L1-LR)** retain **99.8% of full-set ROC AUC and 99.7–99.9% of GPS**, and **50 predictors reach 100.0%**. On `full`, **10–25 predictors (L1-LR / LGBM)** actually **outperform** the 608-variable full set by eliminating noise/overfitting (+16.6% AUC for LogReg; +1.4% AUC for LightGBM).
- **Winner among feature selectors**: **LGBM Gain** (best speed-accuracy champion: 52× faster than L1-LR, #1 at `k = 10, 25, 50` on `strict` and #1 for LightGBM at `k = 25` on `full`) closely followed by **L1-LR** (#1 for LogReg on `full` at `k = 10`, AUC = 0.6715). **RF** is competitive at `k ≥ 50`, while univariate **MI** underperforms at small `k` due to duplicate-pair redundancy.


---

## Phase 3 — 13-Algorithm Classification Benchmark, Hyperparameter Tuning, RQ1 Multi-Model Sweep & SHAP

### 3.1 Full-Set 13-Algorithm Benchmark (5-Fold Stratified CV, `SEED = 42`)
We evaluated **13 distinct classification algorithms** spanning **7 ML paradigms** (Linear, Generative Linear, Probabilistic Bayes, Margin/SVM, Instance-Based k-NN, Neural Network MLP, Single Tree CART, Bagged/Randomized Forests, AdaBoost, Histogram/Gradient/Leaf-wise Boosted Trees) using model-appropriate leak-free preprocessing (`tables/classification_fullset_{strict,full}.csv`).

#### Strict Dataset (N = 32,934; 132 Active Predictors) — Sorted by ROC AUC
| Rank | Algorithm | Family | CA | F1 | Precision | Recall | GPS | ROC AUC | Time |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Logistic Regression** | Linear | 0.7783 ± 0.0070 | 0.8089 | 0.8039 | 0.8140 | **0.7707** | **0.8542 ± 0.0048** | 3.9 s |
| 2 | **XGBoost** | Gradient Boost | 0.7768 ± 0.0086 | 0.8066 | 0.8059 | 0.8073 | 0.7697 | 0.8541 ± 0.0046 | 8.5 s |
| 3 | **Linear SVM (Calibrated)** | Margin (SVM) | **0.7810 ± 0.0065** | 0.8198 | 0.7796 | 0.8645 | 0.7670 | 0.8539 ± 0.0048 | 25.5 s |
| 4 | **LDA** | Generative Linear | 0.7790 ± 0.0070 | **0.8203** | 0.7722 | 0.8747 | 0.7629 | 0.8528 ± 0.0048 | 3.2 s |
| 5 | **HistGradientBoosting** | Histogram Boost | 0.7752 ± 0.0084 | 0.8047 | **0.8063** | 0.8032 | 0.7684 | 0.8526 ± 0.0044 | 12.9 s |
| 6 | **LightGBM** | Leaf-wise Boost | 0.7751 ± 0.0083 | 0.8048 | 0.8055 | 0.8042 | 0.7682 | 0.8522 ± 0.0046 | 5.8 s |
| 7 | **MLP Neural Network** | Neural Network | 0.7774 ± 0.0051 | 0.8151 | 0.7822 | 0.8511 | 0.7647 | 0.8514 ± 0.0053 | 14.9 s |
| 8 | **AdaBoost** | Reweighting Boost | 0.7723 ± 0.0073 | 0.8126 | 0.7732 | 0.8563 | 0.7578 | 0.8481 ± 0.0047 | 30.7 s |
| 9 | **Random Forest** | Bagged Ensemble | 0.7692 ± 0.0061 | 0.8015 | 0.7950 | 0.8081 | 0.7610 | 0.8467 ± 0.0056 | 26.6 s |
| 10 | **Extra Trees** | Randomized Ensemble | 0.7677 ± 0.0061 | 0.8031 | 0.7854 | 0.8216 | 0.7574 | 0.8436 ± 0.0053 | 40.9 s |
| 11 | **k-NN (k=25)** | Instance-Based | 0.7420 ± 0.0060 | 0.8048 | 0.7137 | **0.9226** | 0.7000 | 0.8193 ± 0.0062 | 5.1 s |
| 12 | **Decision Tree (CART)** | Single Tree | 0.7460 ± 0.0064 | 0.7815 | 0.7753 | 0.7879 | 0.7366 | 0.8152 ± 0.0069 | 1.9 s |
| 13 | **Gaussian Naive Bayes** | Probabilistic Bayes | 0.7345 ± 0.0058 | 0.7886 | 0.7289 | 0.8589 | 0.7084 | 0.7349 ± 0.0046 | 0.3 s |

#### Full Dataset (N = 1,978; 608 Active Predictors) — Sorted by ROC AUC
| Rank | Algorithm | Family | CA | F1 | Precision | Recall | GPS | ROC AUC | Time |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **AdaBoost** | Reweighting Boost | **0.6319 ± 0.0346** | 0.5867 | **0.6090** | 0.5666 | **0.6245** | **0.6662 ± 0.0298** | 8.7 s |
| 2 | **Extra Trees** | Randomized Ensemble | 0.6208 ± 0.0442 | 0.5646 | 0.6013 | 0.5328 | 0.6101 | 0.6544 ± 0.0511 | 4.7 s |
| 3 | **Random Forest** | Bagged Ensemble | 0.6193 ± 0.0412 | 0.5814 | 0.5904 | 0.5732 | 0.6139 | 0.6540 ± 0.0441 | 4.7 s |
| 4 | **XGBoost** | Gradient Boost | 0.6047 ± 0.0233 | 0.5765 | 0.5702 | 0.5831 | 0.6016 | 0.6477 ± 0.0241 | 4.8 s |
| 5 | **HistGradientBoosting** | Histogram Boost | 0.6117 ± 0.0327 | 0.5790 | 0.5791 | 0.5798 | 0.6074 | 0.6451 ± 0.0325 | 38.6 s |
| 6 | **LightGBM** | Leaf-wise Boost | 0.6026 ± 0.0209 | 0.5732 | 0.5680 | 0.5798 | 0.5988 | 0.6342 ± 0.0268 | 2.9 s |
| 7 | **MLP Neural Network** | Neural Network | 0.5859 ± 0.0224 | 0.4987 | 0.5706 | 0.4475 | 0.5618 | 0.6138 ± 0.0298 | 2.7 s |
| 8 | **Decision Tree (CART)** | Single Tree | 0.5976 ± 0.0337 | 0.5964 | 0.5564 | 0.6433 | 0.5971 | 0.6068 ± 0.0309 | 0.3 s |
| 9 | **k-NN (k=25)** | Instance-Based | 0.5844 ± 0.0237 | 0.5012 | 0.5661 | 0.4519 | 0.5630 | 0.6034 ± 0.0265 | 0.2 s |
| 10 | **Logistic Regression** | Linear | 0.5526 ± 0.0185 | 0.5322 | 0.5147 | 0.5525 | 0.5499 | 0.5758 ± 0.0285 | 1.0 s |
| 11 | **LDA** | Generative Linear | 0.5470 ± 0.0159 | 0.5146 | 0.5096 | 0.5208 | 0.5427 | 0.5701 ± 0.0258 | 8.7 s |
| 12 | **Linear SVM (Calibrated)** | Margin (SVM) | 0.5450 ± 0.0188 | 0.2960 | 0.5269 | 0.2102 | 0.4067 | 0.5669 ± 0.0286 | 7.2 s |
| 13 | **Gaussian Naive Bayes** | Probabilistic Bayes | 0.4884 ± 0.0205 | **0.6263** | 0.4729 | **0.9278** | 0.2829 | 0.5280 ± 0.0208 | 0.1 s |

*(Note how **GPS** catches Gaussian Naive Bayes's failure on `full`: NB achieves a misleadingly high F1 = `0.6263` simply by predicting class 1 on ~93% of rows, while **GPS collapses to `0.2829`** due to tiny Specificity — validating why GPS is a critical diagnostic metric alongside F1!)*

### 3.2 Hyperparameter Tuning Results (`tables/part3_hyperparameter_tuning.csv`)
Testing 13 parameter configurations across **Logistic Regression**, **LightGBM**, and **XGBoost** revealed a **consistent bias–variance law across both datasets**: shallower, stronger-regularized models beat deeper/unregularized ones:
- **Strict**:
  - **XGBoost `depth=3, lr=0.05, n=350, reg=5`** achieved the **highest overall ROC AUC of the entire benchmark (`0.8551`)**, outperforming default `depth=5` (`0.8541`) and deeper `depth=7` (`0.8514`, overfitting).
  - **LightGBM `leaves=15, lr=0.05, n=300, reg_l2=5.0`** rose from `0.8522` → **`0.8543`** (`GPS 0.7682 → 0.7703`), beating deeper `leaves=63` (`0.8509`).
  - **Logistic Regression `C=0.01 / 0.05`** achieved **`GPS = 0.7709` / `AUC = 0.8543`**, beating weaker L2 `C=1.0` (`0.8537`).
- **Full**:
  - **Logistic Regression `C=0.01`** jumped `+0.0468` ROC AUC over default `C=0.10` (`0.5758 → 0.6226`, `GPS 0.5499 → 0.5902`), whereas weak regularization `C=1.0` collapsed to `0.5498`.
  - **XGBoost `depth=3, reg=5`** (`0.6529`) and **LightGBM `leaves=15, reg=5`** (`0.6480`) both beat deeper counterparts (`depth=7: 0.6412`).

### 3.3 RQ1 Confirmation Across Top-5 Classifiers & SHAP Interpretability
- **RQ1 confirmed across ALL Top-5 classifiers (`fig_11_rq1_multimodel_curves.png`)**:
  - On **`strict`**, every single top-5 model (LogReg, XGBoost, Linear SVM, LDA, HistGBM) retains **98.6–98.7% AUC at `k=10`**, **99.7–99.8% at `k=25`**, and **100.0% at `k=50–100`**.
  - On **`full`**, feature selection improves **every single top-5 classifier** over the 608-variable full set: Logistic Regression surges from `0.576` to **`0.672` at `k=10`**, AdaBoost improves from `0.666` to **`0.672` at `k=50`**, and Extra Trees / Random Forest climb from `0.654` to **`~0.670`**.
- **TreeSHAP Top Drivers (`fig_10_shap_importance.png`, `tables/part3_shap_top20_{strict,full}.csv`)**:
  - **`strict` (General Population)**: Academic grades (`GRADES`, `0.380`), absence of mental/emotional/behavioral problems (`MEDB10ScrQ5_23`, `0.287`), parent-child idea sharing (`K8Q21`, `0.274`), parental aggravation (`K8Q31` `0.232`, `K8Q32` `0.192`), peer friendships (`MakeFriend_23`, `0.208`), arguing (`K7Q70_R`, `0.173`), screen time (`ScreenTime_23`, `0.135`), oral health (`K2Q01_D`, `0.110`), concentration/memory (`MEMORYCOND`, `0.106`), family hope/resilience (`HOPEFUL`, `0.079`), bullying (`bullied_23`, `0.076`), caregiver mental health (`A1_MENTHEALTH`, `0.067`).
  - **`full` (ASD/CSHCN Subcohort)**: Mental health care (`MentHCare_23`, `0.167`), respondent sex (`A1_SEX`, `0.163`), age of ASD diagnosis (`ASDAge_23`, `0.160`), learning disability severity (`K2Q30C`, `0.136`), mental health counseling (`K4Q22_R`, `0.132`), developmental delay severity (`K2Q36C`, `0.117`), intellectual disability severity (`IntDisSev_23`, `0.063`).


---

## Phase 4 — Unsupervised Clustering (4 Diverse Paradigms), PCA Ablation & Post Hoc Profiling

> **Strict Unsupervised Protocol:** `flourishing_all4` was NEVER passed to imputation, scaling, PCA, or any clustering algorithm. It was revealed only post hoc to evaluate flourishing rates per cluster, ARI, and NMI.

### 4.1 Cluster Tendency & Optimal `k` Selection
- **Hopkins Statistic ($H$, 5-repeat mean ± SD)**:
  - **`strict` (32,934 × 132)**: **$H = 0.7434 \pm 0.0060$** (well above uniform random $0.50$, confirming genuine cluster structure).
  - **`full` (1,978 × 608)**: **$H = 0.7696 \pm 0.0009$** (strong cluster tendency driven largely by age/care-utilization subgroups).
- **Optimal `k` Sweep ($k = 2 \dots 8$, `tables/cluster_k_selection.csv`, `fig_12_clustering_k_selection.png`)**:
  - **`strict`**: Highest Silhouette at **`k = 2`** (`0.3318`, Davies–Bouldin `1.8470`, CH `8,403.40`, post hoc spread **49.21 pp**), with **`k = 3`** providing a clean, actionable **3-tier clinical/behavioral segmentation** (`Silhouette = 0.2395`, post hoc spread **62.26 pp**!). Beyond `k = 4`, Silhouette drops sharply (`≤ 0.13`).
  - **`full`**: Highest Silhouette at **`k = 2`** (`0.0778`, DB `3.9473`, CH `100.61`, post hoc spread `4.56 pp`), reflecting distance concentration in 608 noisy dimensions (which RQ1 feature selection dramatically cures below!).

### 4.2 Four-Algorithm Clustering Comparison & PCA Ablation (`tables/cluster_results_{strict,full}.csv`)
We compared **4 distinct unsupervised families** plus **PCA (85% variance)** (`132 → 36d` on `strict`; `608 → 191d` on `full`):

| Dataset | Algorithm | Space | `k` | Silhouette (↑) | Davies–Bouldin (↓) | Calinski–Harabasz (↑) | $Q = BC/WC$ (↑) | Flourish Spread (pp) | ARI | NMI |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **strict** | **K-Means (PCA 85%)** | PCA (36d) | 2 | **0.3576** | **1.6672** | **10,286.24** | **0.6309** | **49.22** | **0.1825** | **0.1486** |
| **strict** | **BIRCH (Hierarchical)** | PCA (36d) | 2 | 0.3572 | 1.7127 | 8,098.65 | 0.6033 | 46.18 | 0.1252 | 0.1127 |
| **strict** | Agglomerative (Ward) | Std (n=6k) | 2 | 0.3559 | 1.8082 | 1,220.91 | 0.5485 | 49.21 | 0.1143 | 0.1196 |
| **strict** | K-Means | Std Full (132d) | 2 | 0.3318 | 1.8470 | 8,403.40 | 0.5186 | 49.21 | 0.1823 | 0.1485 |
| **strict** | GMM (Diagonal, `reg=1e-3`) | Std Full (132d) | 2 | 0.2398 | 2.1827 | 6,537.25 | 0.3646 | 40.04 | 0.1674 | 0.1142 |
| **strict** | **K-Means (PCA 85%)** | PCA (36d) | 3 | 0.2674 | 2.1813 | **6,904.98** | 1.3826 | **62.43** | **0.1572** | **0.1250** |
| **strict** | **BIRCH (Hierarchical)** | PCA (36d) | 3 | **0.3365** | **2.0787** | 5,024.07 | **1.3839** | 51.96 | 0.1162 | 0.1049 |
| **strict** | K-Means | Std Full (132d) | 3 | 0.2395 | 2.4422 | 5,563.13 | 1.1055 | 62.26 | 0.1568 | 0.1246 |
| **strict** | Agglomerative (Ward) | Std (n=6k) | 3 | 0.1819 | 2.8197 | 875.32 | 0.8239 | 56.32 | 0.1467 | 0.1129 |
| **strict** | GMM (Diagonal, `reg=1e-3`) | Std Full (132d) | 3 | 0.1529 | 3.0277 | 4,821.74 | 0.8249 | 55.52 | 0.1437 | 0.1101 |
| **full** | **K-Means (PCA 85%)** | PCA (191d) | 2 | **0.0848** | **3.6003** | **119.24** | **0.1477** | 4.56 | 0.0034 | 0.0013 |
| **full** | BIRCH (Hierarchical) | PCA (191d) | 2 | 0.0784 | 3.6211 | 113.60 | 0.1469 | 5.39 | 0.0044 | 0.0018 |
| **full** | K-Means | Std Full (608d) | 2 | 0.0778 | 3.9473 | 100.61 | 0.1238 | 4.56 | 0.0034 | 0.0013 |
| **full** | GMM (Diagonal) | Std Full (608d) | 2 | 0.0774 | 3.9549 | 100.55 | 0.1233 | 4.45 | 0.0033 | 0.0012 |
| **full** | Agglomerative (Ward) | Std Full (608d) | 2 | 0.0719 | 4.0037 | 95.23 | 0.1209 | **5.67** | **0.0047** | **0.0020** |

**Key Engineering & Algorithmic Notes:**
1. **PCA (85% variance) won consistently**: Compressing 132 → 36 PCs on `strict` (and 608 → 191 on `full`) improved Silhouette, Davies–Bouldin, Calinski–Harabasz, and $Q = BC/WC$ simultaneously while running ~40% faster!
2. **Scalable Hierarchical Clustering solved the $O(N^2)$ barrier**: Standard Ward Agglomerative requires ~8.7 GB RAM on 32,934 rows (so we ran Ward on an unsupervised random subsample of `n = 6,000`), whereas **BIRCH** scaled natively to all **32,934 rows in 9.2 s** and achieved the **highest `k=3` Silhouette (`0.3365`) and lowest Davies–Bouldin (`2.0787`)**!
3. **GMM Numerical Stability Catch**: Under `float32` + default `reg_covar=1e-6`, discrete binary NSCH columns collapsed covariance inside components and raised a Cholesky error; upgrading GMM to `float64` + `reg_covar=1e-3` resolved it cleanly (though GMM still trailed K-Means and BIRCH on Euclidean compactness because binary/ordinal survey items violate Gaussian density assumptions).

### 4.3 Interpretable 3-Cluster Profiles & Post Hoc Flourishing (`fig_14`, `fig_15`)
On **`strict` (N = 32,934, K-Means `k = 3`, strictly unsupervised)**:
- **Cluster 0 — High-Risk / Complex Clinical & Behavioral Needs (`n = 3,001`, 9.1%)**: Only **8.8% flourishing**! Strongly elevated special health care needs (`CSHCNComplex_23`, `qualnum4_23`, `MedRiskct_23`), multi-condition burden (`CondCnt_23`, `Diff2more_23`), developmental/behavioral severity (`DevDelay_23`, `BehavSev_23`, `MEDB10ScrQ5_23`), and caregiver strain.
- **Cluster 1 — Moderate Strain / Emerging Needs (`n = 7,595`, 23.1%)**: **37.6% flourishing**! Intermediate behavioral/mental-health and medication/service needs (`rxmeds_23`, `ADHD_23`, `anxiety_23`), representing a prime early-intervention group for school counselors and family-support programs.
- **Cluster 2 — Low-Risk / Thriving Majority (`n = 22,338`, 67.8%)**: **71.1% flourishing**! Consistently low medical risk, low functional difficulty, strong family communication, and minimal behavioral disruption.
- **Total unsupervised separation = 62.3 percentage points** (`8.8% → 37.6% → 71.1%`) vs. population mean `57.7%`!

On **`full` (N = 1,978, ASD/CSHCN subcohort)**:
- Full-608-feature clustering splits primarily along **age/developmental-stage survey modules** (C0: `n=740`, 39.3% flourishing; C1: `n=528`, 49.4%; C2: `n=710`, 51.0% — an 11.7 pp spread).

### 4.4 RQ1 Clustering Confirmation: Full Set vs. Reduced Sets (`fig_16_rq1_clustering_vs_k.png`)
- **On `strict` (32,934 rows, `k = 2`)**:
  - Full set (132 vars): Silhouette `0.3318`, DB `1.8470`, **Flourishing Spread = `49.21 pp`**, ARI `0.1823`, NMI `0.1485`.
  - **Reduced sets improve BOTH internal compactness AND external flourishing alignment!**
    - **`MI (k=10)`**: Highest Silhouette (**`0.4558`**) & lowest DB (**`1.0319`**), spread `47.57 pp`.
    - **`LGBM (k=10)`** & **`L1-LR (k=25)`**: Achieve the **strongest post hoc flourishing separation** (**`56.02 pp`** / **`55.91 pp`** — `+6.8 pp` sharper than Full 132!) and **highest ARI/NMI** (`ARI = 0.2361`, `NMI = 0.1994` vs. Full `0.1823 / 0.1485`)!
- **On `full` (1,978 rows, `k = 2`)**:
  - Full set (608 vars) suffers severe dimensionality dilution: Silhouette `0.0778`, DB `3.9473`, Spread **`4.56 pp`**, ARI `0.0034`.
  - **`MI (k=10)` & `L1-LR (k=10)` transform clustering quality**: Silhouette triples to **`0.2278` / `0.2068`**, DB halves (`3.95 → 1.77 / 1.90`), and **post hoc flourishing spread jumps 4.5× from `4.56 pp` → `20.44–21.37 pp`** (`ARI 0.0034 → 0.0438`)! This proves the improvement is **not** merely a low-dimension Silhouette artifact — removing irrelevant age-skip noise actually uncovers flourishing-relevant clinical subgroups!


---

## Phase 5 — Extension E1: Feature-Selection Stability (Jaccard Index) & Core Predictors

> **Extension Rule Compliance:** Uses the exact same target (`flourishing_all4`), exact same fixed 5-fold stratified CV splits (`folds_strict.csv` & `folds_full.csv`), and exact same valid deduplicated predictor sets (`p = 132` on `strict`, `p = 608` on `full`) as Core RQ1.

### 5.1 Stability Across Stratified CV Folds (Mean Pairwise Jaccard Over 10 Fold Pairs)
| Dataset | Technique | `k = 10` | `k = 25` | `k = 50` | `k = 100` | Interpretation |
|---|---|---:|---:|---:|---:|---|
| **strict** ($p=132$) | **MI** | **1.0000** | **1.0000** | **1.0000** | 0.9667 | Deterministic univariate ranks on 32.9k rows (but weaker predictive efficiency at small `k`) |
| **strict** ($p=132$) | **RF** | 0.8909 | 0.9236 | 0.9345 | **0.9842** | Highest multivariate stability |
| **strict** ($p=132$) | **LGBM** | 0.8364 | 0.8468 | 0.8661 | 0.9456 | Best balance: high stability + #1 predictive AUC/GPS at `k=10..50` |
| **strict** ($p=132$) | **L1-LR** | 0.8273 | 0.8202 | 0.7430 | 0.7395 | Lowest stability due to L1 swapping among collinear near-duplicate pairs |
| **strict** ($p=132$) | *Random Baseline* | *0.0394* | *0.1046* | *0.2336* | *0.6098* | All 4 selectors exceed random baseline by **1.2×–25.4×** |
| **full** ($p=608$) | **RF** | 0.5678 | **0.8524** | **0.7582** | **0.7576** | Most stable selector in high-dimensional small-$N$ regime |
| **full** ($p=608$) | **LGBM** | **0.6457** | 0.5492 | 0.5827 | 0.5089 | Strongest at `k=10`, moderately stable at `k=25..100` |
| **full** ($p=608$) | **MI** | 0.4015 | 0.5036 | 0.6142 | 0.5601 | Moderate stability |
| **full** ($p=608$) | **L1-LR** | 0.6195 | 0.3659 | 0.3133 | 0.3483 | Sharp collinearity instability beyond `k=10` under `p=608` |
| **full** ($p=608$) | *Random Baseline* | *0.0083* | *0.0210* | *0.0429* | *0.0896* | All 4 selectors exceed random baseline by **3.9×–77.8×** |

### 5.2 Cross-Technique Agreement (`fig_18_e1_jaccard_between_techniques.png`)
- **Tree-ensemble pair (`RF vs LGBM`)** exhibits the highest cross-paradigm agreement on both datasets (`strict`: `0.438–0.605`; `full`: `0.469–0.568`), whereas **Filter (`MI`) vs. Boosted/Linear (`LGBM`/`L1-LR`)** has the lowest overlap at `k = 10–25` (`0.191–0.250` on `strict`; `0.115–0.256` on `full`) because multivariate methods de-duplicate correlated twins that MI selects together.

### 5.3 Core Predictor Sets & Out-of-Fold Predictive Validation (`tables/e1_core_set_performance.csv`)
- **Strict Dataset (N = 32,934) — 9 Strict Core Predictors (selected in ALL 20/20 technique × fold sets at `k = 50`)**:
  - `MEDB10ScrQ5_23` (only variable in 20/20 even at `k = 10`!), `GRADES`, `MakeFriend_23`, `MedRiskct_23` (all 4 are 20/20 at `k = 25`), plus `K7Q70_R`, `K8Q21`, `MEMORYCOND`, `bullied_23`, `K7Q04R_R`.
  - **Predictive Validation (5-Fold CV)**: Just these **9 core variables (6.8% of 132 predictors)** achieve **XGBoost `AUC = 0.8325`, `GPS = 0.7513`, `CA = 0.7600`** (**97.4% of full-set AUC** and **97.7% of full-set GPS**!). Even the 4-variable `k=25` Strict Core reaches **`AUC = 0.7894` (92.3% of full)**.
- **Full Dataset (N = 1,978, ASD/CSHCN Subcohort) — 3 Strict Core (20/20) & 9 Stable Core (≥80% at `k = 50`)**:
  - **Strict 20/20 (3 vars)**: `K2Q30C` (learning disability severity — also 20/20 at `k=25`), `ASDAge_23` (age of ASD diagnosis), `HCABILITY` (health affects ability).
  - **Stable ≥80% (9 vars)**: adds `K4Q22_R`, `K2Q36C`, `MentHCare_23`, `A1_SEX`, `cntdiff`, `SpEdAge_23`.
  - **Predictive Validation (5-Fold CV)**: These **9 stable core variables (1.5% of 608 predictors!)** achieve the **highest ROC AUC of the entire `full` benchmark — Logistic Regression `AUC = 0.6833`, `GPS = 0.6304`, `CA = 0.6309`, `F1 = 0.6228`** (outperforming full 608-var LogReg by **+0.0938 AUC** and even beating Part 3's #1 AdaBoost `0.6662`!).
- **Cross-Dataset Synthesis (`strict` Core ∩ `full` Core = 0/9 shared!)**:
  - Zero overlap between the 9 population-level school/behavioral/family core predictors (`strict`) and the 9 clinical-severity/care-access core predictors (`full`) proves that **general-population child-wellbeing screening and specialized ASD/CSHCN program planning require distinct indicator panels** — an actionable, evidence-backed policy recommendation for the agency.
