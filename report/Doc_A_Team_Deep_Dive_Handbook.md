# CENG 464 — Complete Project Study Guide & Deep-Dive Handbook (Team Internal)

**Course:** CENG 464 — Data Mining (Fall 2026–2027), Çankaya University  
**Team:** PLACEHOLDER (Group ID: PLACEHOLDER, Group Name: PLACEHOLDER)  
**Purpose of This Document:** This is our internal, comprehensive explainer handbook so every team member understands **100% of the pipeline, every algorithm, every formula, every bug we caught, every rejected experiment, and every answer needed for the instructor Q&A**. Do NOT submit this document to WebOnline — submit **Doc B** (the Formal Research Paper) instead.

---

## 1. Big Picture: What Problem Are We Solving & What Did We Achieve?

Imagine we are an engineering team hired by a **public-sector education and child-wellbeing agency**. The agency collects massive national child-health surveys (the **2023 U.S. National Survey of Children's Health — NSCH**) and wants to know if data mining can help plan better school and family-support programs.

Specifically, our analytical prototype answers four practical questions:
1. **Prediction (Classification):** Can we accurately predict **`flourishing_all4`** — a binary indicator (`1` = flourishing, `0` = not flourishing) showing whether a child meets all four flourishing criteria (curiosity/interest in learning, persisting to finish tasks, staying calm/in control when challenged, and caring about school performance)?
2. **Parsimony & Interpretability (Core RQ1):** Do we really need a massive 132-to-608-question survey, or can a smaller set of **10, 25, 50, or 100** interpretable variables match the full survey in both classification and clustering?
3. **Child Profiling (Unsupervised Clustering):** Without ever looking at the flourishing label, can we automatically discover natural groups (profiles) of children so the agency can tailor tiered budgets and interventions?
4. **Reliability & Stability (Extension E1 + Leakage/Ethics Audit):** Do different feature-selection methods consistently pick the same core variables across cross-validation folds (measured by the **Jaccard Index**), and are our results free from data leakage and safe for responsible public-sector use?

### Headline Achievements in Plain English
- **Cut survey burden by 80%–93% with near-zero accuracy loss:** On the main 32,934-child dataset (`strict`), just **25 predictors (18.9% of 132)** retain **99.8% of full-set ROC AUC (0.8529 vs. 0.8542)**, **50 predictors reach 100.0%**, and even **9 unanimous core predictors (6.8%)** retain **97.4% (ROC AUC = 0.8325)**!
- **Strong population-level prediction:** On `strict`, **Linear SVM (Calibrated)** achieves **78.10% individual yes/no accuracy (CA)**, **Logistic Regression** achieves the highest balanced **GPS = 0.7707**, and **tuned XGBoost (`max_depth=3, reg_lambda=5`)** achieves our highest pairwise ranking score (**ROC AUC = 0.8551**).
- **Cured the curse of dimensionality on the high-dimensional cohort:** On the 1,978-child × 608-feature `full` dataset, reducing 608 noisy variables down to our **9 stable core variables (1.5% of the columns)** boosted Logistic Regression from **0.5758 → 0.6833 ROC AUC**, outperforming every single 608-variable model in the entire project!
- **Uncovered 3 actionable risk tiers completely unsupervised:** Without ever seeing `flourishing_all4`, K-Means (`k = 3`) on `strict` separated 32,934 children into **High-Risk / Complex Needs (9.1% of kids → 8.8% flourishing)**, **Moderate Strain (23.1% → 37.5% flourishing)**, and **Low-Risk / Thriving (67.8% → 71.1% flourishing)** — a **62.3 percentage-point gradient**!
- **Prevented two huge real-world policy errors:** We caught a hidden data-leakage artifact (**`ASDDrType_23`**, ROC AUC = 0.9361 in `full`) that would have fooled an uncareful team into deploying a fake 94% model, AND proved that general-population school screening (`strict`) and specialized ASD/special-needs planning (`full`) share **0 out of 9 core predictors** — proving one questionnaire cannot serve both populations.

---

## 2. Understanding the Two Datasets (`strict` vs. `full`) — Crucial Discovery!

Our instructor initially released **`nsch_2023_ml_ready_full.csv`** (1,978 rows × 811 columns) and later released **`nsch_2023_ml_ready_strict.csv`** (32,934 rows × 155 columns). Most teams might assume `full` is just a random 2,000-row sample of `strict` — **it is NOT!** Here is what our Part 1 forensic audit proved:

- **`nsch_2023_ml_ready_strict.csv` (Primary Dataset — 32,934 rows × 155 cols):**
  - Represents the **general U.S. school-age child population** (`0` = 13,944 [42.34%], `1` = 18,990 [57.66%], zero missing targets, zero duplicate rows).
  - Normal national prevalence of autism and special needs: `94.9%` (`31,242`) have never been told they have ASD (`autism_23 = 1`), only `4.4%` (`1,441`) currently have ASD (`autism_23 = 3`), `32.6%` have a mental/emotional/developmental/behavioral problem (`MEDB10ScrQ5_23 = 1`), and `31.0%` have Special Health Care Needs (`SC_CSHCN = 1`).
  - All 155 columns are an exact subset of `full`'s 811 columns. The instructor already stripped the 5 direct target items (`K6Q71_R`, `K7Q82_R`–`K7Q85_R`), flourishing derivatives (`flrish*`), and demographic subgroup columns (`SC_AGE_YEARS`, `FOODSIT`, `FPL_I1`, race, income, insurance).
- **`nsch_2023_ml_ready_full.csv` (High-Dimensional Companion — 1,978 rows × 811 cols):**
  - Represents an **ASD / special-needs-enriched subcohort** (`0` = 1,064 [53.79%], `1` = 914 [46.21%], zero missing targets, zero duplicate rows).
  - Literally **100% of eligible age 3–17 children (`1,894 / 1,894`) currently have Autism/ASD (`autism_23 = 3`) AND a MEDB condition (`MEDB10ScrQ5_23 = 1`)**, while the remaining `84` rows (`4.2%`) are toddlers under age 3 (`95 = Not applicable`); `92.8%` (`1,835 / 1,978`) qualify as CSHCN (`SC_CSHCN = 1`), and **zero** non-ASD school-age children exist in `full`!
  - Comparing unique survey weights (`FWC`), **1,402 rows** overlap with `strict` (the school-age 6–17 ASD children present in both files), while `full` also contains ~542 younger children (ages 0–5, `age3_23 = 1`) absent from `strict`.
  - **Why `full` is harder to predict (AUC ~0.65–0.68 vs. ~0.855 on `strict`):** First, all children in `full` already share high baseline clinical risk (narrower within-cohort contrast). Second, `full` has **608 active predictors for only 1,978 rows** (`p/n = 0.31`), causing severe **curse-of-dimensionality overfitting** unless regularized or feature-selected.

---

## 3. Every Metric Explained (Formula + Plain-English Intuition)

Before looking at results, every teammate must be able to explain every single number in our tables:

### 3.1 Classification Metrics (From the 2×2 Confusion Matrix)
Every binary classifier compares its predicted label (`0` or `1`) against the true label (`0` or `1`), producing four counts:
- **TP (True Positive):** Truly flourishing (`1`), predicted flourishing (`1`).
- **TN (True Negative):** Truly NOT flourishing (`0`), predicted NOT flourishing (`0`).
- **FP (False Positive / False Alarm):** Truly NOT flourishing (`0`), wrongly predicted flourishing (`1`).
- **FN (False Negative / Missed Case):** Truly flourishing (`1`), wrongly predicted NOT flourishing (`0`).

From these four counts, we compute:
1. **CA (Classification Accuracy):** `CA = (TP + TN) / (TP + TN + FP + FN)` — Overall % of children guessed right at the 50% probability cutoff.
2. **Precision (Positive Predictive Value, PPV):** `Precision = TP / (TP + FP)` — Out of everyone predicted as flourishing, what % actually are?
3. **Recall (Sensitivity / True Positive Rate, TPR):** `Recall = TP / (TP + FN)` — Out of all truly flourishing children, what % did the model catch?
4. **Specificity (True Negative Rate, TNR):** `Specificity = TN / (TN + FP)` — Out of all truly non-flourishing children, what % did the model correctly flag?
5. **NPV (Negative Predictive Value):** `NPV = TN / (TN + FN)` — Out of everyone flagged as NOT flourishing, what % truly are not flourishing?
6. **F1-Score:** `F1 = 2 * (Precision * Recall) / (Precision + Recall)` — Harmonic mean of Precision and Recall (ignores TN!).
7. **GPS (General Performance Score — De Diego et al., 2022):**
   `GPS = 4 / (1/Precision + 1/Recall + 1/Specificity + 1/NPV)`
   - **Why GPS is awesome:** Because it uses the harmonic mean of ALL FOUR confusion-matrix rates (including Specificity and NPV!), if a lazy classifier cheats by predicting class `1` on almost everyone, its Specificity collapses toward 0 and **GPS crashes immediately**! We saw this live in Part 3: on `full`, Gaussian Naive Bayes got a deceptively high `F1 = 0.6263` by predicting `1` on 92.8% of children — while **GPS plummeted to `0.2829`**, exposing the cheat instantly!
8. **ROC AUC (Area Under the Receiver Operating Characteristic Curve, 0.50 to 1.00):**
   - **Plain-English meaning (CRITICAL FOR Q&A!):** Every classifier outputs a predicted flourishing probability (0% to 100%) for each child. **ROC AUC is the probability that a randomly chosen flourishing child receives a higher predicted probability than a randomly chosen non-flourishing child.**
   - **Never confuse AUC (`85.5%`) with Accuracy (`78.1%`)!** Accuracy forces one hard cutoff at 50% (so a flourishing child scored at 48% counts as a complete mistake). ROC AUC checks *every* possible cutoff from 0% to 100% and measures pure ranking quality.

### 3.2 Clustering Metrics (Strictly Unsupervised — Target Label Hidden!)
1. **Hopkins Statistic (`H` in [0, 1], Week 5 slides):** Compares nearest-neighbor distances of real data points against synthetic uniform random points: `H = sum(u_i) / (sum(u_i) + sum(w_i))`. `H ≈ 0.50` means random scatter (no clusters); `H > 0.70` confirms genuine cluster tendency (`strict`: `0.743`, `full`: `0.770`).
2. **Silhouette Score ([-1, +1], higher = better):** Measures how close each child is to their own cluster vs. the nearest neighboring cluster.
3. **Davies–Bouldin Index (DB, ≥ 0, lower = better):** Average ratio of within-cluster scatter to between-cluster centroid distance (lower means tighter, better-separated clusters).
4. **Calinski–Harabasz Index (CH, higher = better):** Ratio of between-cluster variance to within-cluster variance adjusted for degrees of freedom.
5. **Q = BC / WC (Week 5 Slide 7):** Between-cluster squared centroid separation (`BC`) divided by sum of within-cluster mean squared variation (`WC`). Higher means cleaner separation.
6. **Post Hoc Flourishing Spread (percentage points, pp), ARI & NMI:** Computed ONLY *after* clustering finishes by revealing `flourishing_all4`. Spread = `max(cluster flourishing %) − min(cluster flourishing %)`. **ARI** (Adjusted Rand Index) and **NMI** (Normalized Mutual Information) quantify how well unsupervised cluster tags align with the hidden target.

### 3.3 Extension E1 Stability Metric (Week 3 Slides)
- **Jaccard Index:** `J(A, B) = |A ∩ B| / |A ∪ B|` (ranges from `0` = zero overlap to `1` = identical sets). As taught in Week 3 slides, Jaccard ignores shared zeros ("variables neither method picked"), which is essential in sparse high-dimensional feature selection. The expected overlap of two random `k`-subsets out of `p` candidates is `E[J_rand] = k / (2p − k)`.

---

## 4. Deep Dive Into Every Phase — What We Tried, Caught, Rejected & Selected

### Phase 1 — Forensic EDA, Bugs Caught, Leakage Audit & 14-Config Ablation
**Every Bug & Anomaly Caught (Great Material for Presentation & Defense):**
1. **Mandatory Exclusions (100% Enforced):** Dropped `child_id`, `FWC`, `STRATUM`, `FIPSST` in both datasets, plus `K6Q71_R`, `K7Q82_R`, `K7Q83_R`, `K7Q84_R`, `K7Q85_R` in `full`.
2. **Missed Target-Derived Leakage Fixed (`flrsh6to17ct` + 20 Proximal Items):** An earlier draft (`v2`) dropped `flrsh0to5ct` but left `flrsh6to17ct` inside `full`. We audited all 811 columns and removed **all 21 flourishing and school-engagement derivatives** (`K6Q70_R`, `K6Q72_R`, `K6Q73_R`, `flrsh0to5ct`, `flrish0to5_23`, `tender_23`, `resil0to5_23`, `curious0to5_23`, `smile_23`, `flrsh6to17ct`, `flrish6to17_23`, `curious6to17_23`, `finishes_23`, `resil6to17_23`, `flourish6mto17_23`, `nomFlrish6mto5_23`, `nomFlrish6to17_23`, `nomFlrish6to17CSHCN_23`, `cares_23`, `homework_23`, `SchlEngage_23`).
3. **Hidden Proxy Artifact Discovered (`ASDDrType_23` in `full`):** Our univariate ROC AUC scan flagged `ASDDrType_23` at **0.9361 AUC** in `full`! Inspecting its crosstab showed codes `1` and `2` had `89.0%` and `85.3%` flourishing, while codes `3` (`n=530`), `4` (`n=187`), and `5` (`n=139`) had **0.00% flourishing (856/856 = 0)** — a severe cohort-sampling artifact. By contrast, in `strict`, `ASDDrType_23` is `94.9%` not-applicable (`96`) and normal (`10.5%–17.1%` flourishing across codes `1–5`). **Decision:** Excluded `ASDDrType_23` in `full`; kept in `strict`. Post-exclusion single-feature AUC ceiling dropped cleanly to **0.7164** (`strict`) and **0.6218** (`full`) — proving zero leakage remains.
4. **Whitespace String Bug (`nomObesity6to17_23` in `full`):** Raw `full` contained literal space strings `' '` that crashed numeric parsers. Fixed by stripping/coercing empty strings to `NaN` prior to special-code conversion.
5. **Range-Aware Special-Code Cleaning:** Narrow survey columns (`max valid < 90`) convert `{90, 95, 96, 99} → NaN`; wide numeric columns (`FPL_I1`–`I6`, `HEIGHT`, `WEIGHT`, `BIRTHWT_OZ_S`, `BIRTH_YR`, `YEAR`) convert only `{990, 995, 996, 999, 9990, 9995, 9996, 9999} → NaN`, preventing accidental erasure of valid values like `96 oz` birth weight or `95% FPL`. Converted **116,233 cells** (`strict`) and **364,066 cells** (`full`).
6. **Constants & Exact Duplicates:** Dropped **7 constant columns** in `full` (`K6Q13A`, `K6Q13B`, `YEAR`, `FRSTSOLIDS_DAY_S`, `autism_23`, `AutismInd_23`, `MEDB10ScrQ5_23`; 0 in `strict`), and flagged/removed **18 exact duplicate columns** in `strict` (`150 → 132` active predictors) and **164** in `full` (`772 → 608` active predictors). Confirmed `132 ≥ 100` so all four RQ1 sizes (`10, 25, 50, 100`) run cleanly without capping.

**Why We Ran a 14-Config Preprocessing Ablation (And What Lost vs. Won):**
Instead of guessing preprocessing settings, we tested **7 settings on Logistic Regression + 7 settings on LightGBM = 14 configs** using fixed 5-fold stratified CV (`SEED = 42`):
- **Exact Deduplication WON:** Kept identical AUC on `strict` (`0.8542`) and *improved* `full` LightGBM (`0.6376 → 0.6441`) and LogReg (`0.5820 → 0.5840`) while preventing arbitrary duplicate tie-breaking in feature selection.
- **Aggressive Collinearity Pruning (`|r| ≥ 0.99`) REJECTED:** Hurt `full` LightGBM (`0.6441 → 0.6276`, -0.0165 AUC) and shrank `strict` to exactly `100` features (removing headroom above `k = 100`).
- **Model-Aware Encoding WON:** **One-Hot + StandardScaler** boosted Logistic Regression on `strict` (`AUC 0.8480 → 0.8542`, `GPS 0.7636 → 0.7703`) because survey codes are not equidistant. **Ordinal** kept single-column interpretability and peak tree AUC (`0.6441` on `full`).
- **Median/Mode Fold-Internal Imputation WON:** Matched Mean/Mode and LightGBM's native NaN handling (`0.8526` vs `0.8531` on `strict`) while remaining robust to skewed continuous measures (Week 2 robust statistics). Adding missingness indicators helped marginally only on `full` LightGBM (`0.6441 → 0.6449`) and added noise to linear models.
- **`class_weight='balanced'` WON on GPS:** Unweighted models edged CA (`0.7805` vs `0.7779`) by favoring the 57.7% majority class, but **`class_weight='balanced'`** consistently achieved higher **GPS** (`0.7703` vs `0.7663` for LogReg; `0.7685` vs `0.7662` for LightGBM) by protecting Specificity on at-risk non-flourishing children.

---

### Phase 2 — Feature Selection Across 4 Distinct Paradigms (RQ1)
We compared **4 distinct families** inside every training fold (zero leakage) for nested sets `k ∈ {10, 25, 50, 100}`:
1. **MI (Filter — Mutual Information):** Fastest (`2.9s` on `strict`), **weakest at small `k`** (`k = 10` LogReg AUC = `0.7986`, 93.5% of full) because it evaluates variables one-by-one and wastes multiple top-10 slots on correlated near-duplicate twins (`K8Q32` + `bother_23`, `K8Q31` + `DiffCare_23`).
2. **L1-LR (Embedded — 25-step Lasso Regularization Path):** Slowest (`312.2s` on `strict`, `63.9s` on `full`), but **#1 for Logistic Regression on `full` (`k = 10`: AUC = `0.6715`, 116.6% of full!)** and tight #2 on `strict`.
3. **RF (Bagged Trees — 400-Tree Gini Impurity):** `39.6s` on `strict`, strong stability (Phase 5 winner on `full`), ties #1 at `k = 100` (`0.8544`).
4. **LGBM (Boosted Trees — 300-Tree Split Gain):** **Overall speed-accuracy champion!** Ran in **`6.0s`** on `strict` (**52× faster than L1-LR**) and won **#1 at `k = 10` (`0.8430`, 98.7%), `k = 25` (`0.8529`, 99.8%), and `k = 50` (`0.8543`, 100.0%)** on `strict`, plus **#1 for LightGBM on `full` (`k = 25`: `0.6485`, 101.4%)**.

**Engineering Optimization Worth Knowing:** Fitting univariate imputers/encoders once per fold (`FoldPreprocessor`) and slicing subsets ran all 34 RQ1 preview sweeps in `99.8s` (`strict`) and `31.8s` (`full`) while remaining mathematically identical to refitting inside `Pipeline`.

---

### Phase 3 — 10-Algorithm Classification Benchmark, Hyperparameter Tuning & TreeSHAP
We originally tested 13 algorithms and **trimmed 3 overlapping variants** (`LDA`, `Extra Trees`, `HistGradientBoosting`) to present **10 distinct, iconic classifiers** spanning every Week 4 syllabus paradigm plus modern gradient boosters:

#### 10-Algorithm Summary on `strict` (32,934 × 132, Sorted by Decreasing CA)
| Rank (CA) | Algorithm | Family | CA | F1 | Precision | Recall | GPS | ROC AUC |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | **Linear SVM (Calibrated)** | Margin (SVM) | **0.7810** | **0.8198** | 0.7796 | 0.8645 | 0.7670 | 0.8539 |
| 2 | **Logistic Regression** | Linear | 0.7783 | 0.8089 | 0.8039 | 0.8140 | **0.7707** | **0.8542** |
| 3 | **MLP Neural Network** | Neural Network | 0.7774 | 0.8151 | 0.7822 | 0.8511 | 0.7647 | 0.8514 |
| 4 | **XGBoost** | Gradient Boost | 0.7768 | 0.8066 | **0.8059** | 0.8073 | 0.7697 | 0.8541 |
| 5 | **LightGBM** | Leaf-wise Boost | 0.7751 | 0.8048 | 0.8055 | 0.8042 | 0.7682 | 0.8522 |
| 6 | **AdaBoost** | Reweighting Boost | 0.7723 | 0.8126 | 0.7732 | 0.8563 | 0.7578 | 0.8481 |
| 7 | **Random Forest** | Bagged Ensemble | 0.7692 | 0.8015 | 0.7950 | 0.8081 | 0.7610 | 0.8467 |
| 8 | **Decision Tree (CART)** | Single Tree | 0.7460 | 0.7815 | 0.7753 | 0.7879 | 0.7366 | 0.8152 |
| 9 | **k-NN (k=25)** | Instance-Based | 0.7420 | 0.8048 | 0.7137 | **0.9226** | 0.7000 | 0.8193 |
| 10 | **Gaussian Naive Bayes** | Probabilistic | 0.7345 | 0.7886 | 0.7289 | 0.8589 | 0.7084 | 0.7349 |

#### 10-Algorithm Summary on `full` (1,978 × 608, Sorted by Decreasing CA)
| Rank (CA) | Algorithm | Family | CA | F1 | Precision | Recall | GPS | ROC AUC |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | **AdaBoost** | Reweighting Boost | **0.6319** | 0.5867 | **0.6090** | 0.5666 | **0.6245** | **0.6662** |
| 2 | **Random Forest** | Bagged Ensemble | 0.6193 | 0.5814 | 0.5904 | 0.5732 | 0.6139 | 0.6540 |
| 3 | **XGBoost** | Gradient Boost | 0.6047 | 0.5765 | 0.5702 | 0.5831 | 0.6016 | 0.6477 |
| 4 | **LightGBM** | Leaf-wise Boost | 0.6026 | 0.5732 | 0.5680 | 0.5798 | 0.5988 | 0.6342 |
| 5 | **Decision Tree (CART)** | Single Tree | 0.5976 | 0.5964 | 0.5564 | 0.6433 | 0.5971 | 0.6068 |
| 6 | **MLP Neural Network** | Neural Network | 0.5859 | 0.4987 | 0.5706 | 0.4475 | 0.5618 | 0.6138 |
| 7 | **k-NN (k=25)** | Instance-Based | 0.5844 | 0.5012 | 0.5661 | 0.4519 | 0.5630 | 0.6034 |
| 8 | **Logistic Regression** | Linear | 0.5526 | 0.5322 | 0.5147 | 0.5525 | 0.5499 | 0.5758 |
| 9 | **Linear SVM (Calibrated)** | Margin (SVM) | 0.5450 | 0.2960 | 0.5269 | 0.2102 | 0.4067 | 0.5669 |
| 10 | **Gaussian Naive Bayes** | Probabilistic | 0.4884 | **0.6263** | 0.4729 | **0.9278** | 0.2829 | 0.5280 |

**Why the Winners Flipped Between `strict` and `full`:**
- Under `strict` (`n = 32,934 >> p = 132`), smooth regularized linear/margin boundaries (**Logistic Regression**, **Linear SVM**) and shallow gradient boosters (**XGBoost**, **LightGBM**) shine, while **Gaussian NB** fails because survey indicators are strongly correlated (violating conditional independence) and **k-NN** suffers distance dilution in 132 dimensions.
- Under `full` (`n = 1,978, p = 608`), unselected linear/SVM models overfit noise — whereas **AdaBoost** (150 depth-1 decision stumps) acts as an implicit feature selector, winning **#1 across CA, GPS, and ROC AUC**!

**Hyperparameter Tuning Proof (13 Configurations Tested):**
- Across ALL three tuned families on BOTH datasets, **shallower trees + stronger L2 regularization beat deeper/unregularized models**:
  - `strict`: **XGBoost `depth=3, reg=5`** reached **#1 overall ROC AUC = `0.8551`** (vs. `depth=7`: `0.8514`); **LightGBM `leaves=15, reg=5`** rose to **`0.8543`** (vs. `leaves=63`: `0.8509`); **LogReg `C=0.05/0.01`** led **`GPS = 0.7709`** (vs. `C=1.0`: `0.7697`).
  - `full`: **LogReg `C=0.01`** jumped **+0.0468 AUC (`0.5758 → 0.6226`)** over default `C=0.10`!

**TreeSHAP Interpretability:**
- Top population drivers (`strict`): **`GRADES`** (`0.380`), **`MEDB10ScrQ5_23`** (`0.287`), **`K8Q21`** (parent-child idea sharing, `0.274`), **`K8Q31`/`K8Q32`** (parental aggravation, `0.232`/`0.192`), **`MakeFriend_23`** (`0.208`), **`K7Q70_R`** (`0.173`), **`ScreenTime_23`** (`0.135`), **`K2Q01_D`** (`0.110`), **`MEMORYCOND`** (`0.106`).
- Top ASD/CSHCN drivers (`full`): **`MentHCare_23`** (`0.167`), **`A1_SEX`** (`0.163`), **`ASDAge_23`** (`0.160`), **`K2Q30C`** (`0.136`), **`K4Q22_R`** (`0.132`), **`K2Q36C`** (`0.117`).

---

### Phase 4 — Unsupervised Clustering (4 Families + PCA Ablation + Post Hoc Profiling)
- **Cluster Tendency Confirmed:** Hopkins **$H = 0.7434 \pm 0.0060$** (`strict`) and **$0.7696 \pm 0.0009$** (`full`).
- **Algorithms & Engineering Fixes:**
  - **PCA (85% variance)** compressed `132 → 36d` (`strict`) and `608 → 191d` (`full`), boosting K-Means Silhouette (`0.3318 → 0.3576`), Davies–Bouldin (`1.847 → 1.667`), CH (`8,403 → 10,286`), and $Q = BC/WC$ (`0.519 → 0.631`) simultaneously!
  - **Scalable Hierarchical Fix:** Standard Ward Agglomerative requires $O(N^2)$ RAM (~8.7 GB on 32,934 rows), so we ran Ward on a random unsupervised subsample (`n = 6,000`) AND ran **BIRCH** natively on all **32,934 rows in 9.2s** (achieving the **highest `k = 3` Silhouette = `0.3365`** and lowest **DB = `2.0787`**!).
  - **GMM Numerical Fix:** Under `float32` + default `reg_covar=1e-6`, discrete binary columns caused Cholesky failure; switching to `float64` + `reg_covar=1e-3` stabilized GMM cleanly (though it trailed K-Means/BIRCH because ordinal survey codes are non-Gaussian).
- **Actionable 3-Tier Child Profiles (`strict`, K-Means `k = 3`, Target Hidden):**
  - **C0 — High-Risk / Complex Needs (`n = 3,001`, 9.1%):** **8.8% flourishing** (severe CSHCN/multi-condition/developmental burden).
  - **C1 — Moderate Strain / Emerging Needs (`n = 7,595`, 23.1%):** **37.5% flourishing** (highest-leverage school early-intervention tier).
  - **C2 — Low-Risk / Thriving Majority (`n = 22,338`, 67.8%):** **71.1% flourishing**.
- **RQ1 Clustering Breakthrough:** On `strict`, reducing to **`LGBM (k = 10)`** or **`L1-LR (k = 25)`** sharpened flourishing spread from **`49.2 pp → 56.0 pp`** (`ARI 0.182 → 0.236`). On `full`, 608-variable clustering was hijacked by age-group skip modules (`4.6 pp` spread), whereas **MI/L1-LR (`k = 10–25`)** tripled Silhouette (`0.078 → 0.228`) and **multiplied flourishing spread 4.5× (`4.6 pp → 21.4 pp`)**!

---

### Phase 5 — Extension E1: Jaccard Stability & Core Predictors
- **Fold Stability (`strict`):** `MI` (`1.000` at `k = 10..50`), `RF` (`0.891–0.984`), `LGBM` (`0.836–0.946`), `L1-LR` (`0.740–0.827`, lowest because L1 swaps correlated twins across folds). All exceed random baseline by `1.2×–25.4×`.
- **Fold Stability (`full`):** `RF` (`0.758–0.852` at `k ≥ 25`) leads stability; `L1-LR` drops to `0.313–0.366` under `p = 608` collinearity (still `3.9×–77.8×` above random).
- **Cross-Technique Agreement:** Tree ensembles (`RF vs. LGBM`) agree most strongly (`0.44–0.61` on `strict`, `0.47–0.57` on `full`).
- **Validated 9-Variable Cores:**
  - **`strict` 9-Var Strict Core (selected in ALL 20/20 technique × fold sets at `k = 50`):** `MEDB10ScrQ5_23`, `GRADES`, `MakeFriend_23`, `MedRiskct_23`, `K7Q70_R`, `K8Q21`, `MEMORYCOND`, `bullied_23`, `K7Q04R_R`. Just these **9 vars (6.8%)** reach **XGBoost AUC = `0.8325` (97.4% of full!)** and **GPS = `0.7513` (97.7% of full!)**.
  - **`full` 9-Var Stable Core (≥80% of 20 sets at `k = 50`):** `K2Q30C`, `ASDAge_23`, `HCABILITY` (20/20 strict), plus `K4Q22_R`, `K2Q36C`, `MentHCare_23`, `A1_SEX`, `cntdiff`, `SpEdAge_23`. Just these **9 vars (1.5%)** reach **Logistic Regression AUC = `0.6833`, GPS = `0.6304`, CA = `0.6309`** — **the highest AUC of ANY model on `full`!**
  - **0/9 Overlap Across Cohorts:** Proves general-school screening and specialized ASD/CSHCN planning require tailored questionnaires.

---

## 5. Likely Instructor Q&A — Ready-to-Use Answers

1. **Q: "Does 85.5% AUC mean you predict a child's flourishing correctly 85.5% of the time?"**
   - **A:** No! Individual yes/no accuracy (CA) at the 50% threshold is **78.10%** (`Linear SVM`). **85.5% (ROC AUC)** is the pairwise ranking probability: given one flourishing and one non-flourishing child at random, our tuned XGBoost scores the flourishing child higher 85.5% of the time across all thresholds.
2. **Q: "Why did you drop `ASDDrType_23` in `full` but keep it in `strict`?"**
   - **A:** In `full`, codes 3–5 had 0/856 flourishing (`AUC = 0.9361`), proving a severe cohort/sampling leakage artifact. In `strict`, 94.9% of rows are `96` (no ASD) and codes 1–5 have realistic 10.5%–17.1% flourishing rates with no leakage.
3. **Q: "Why did you define GPS as the harmonic mean of Precision, Recall, Specificity, and NPV?"**
   - **A:** That is De Diego et al. (2022)'s General Performance Score (GPS), published in *Applied Intelligence*. Unlike Accuracy or F1, GPS harmonically penalizes poor performance on *either* class — for instance, on `full`, Gaussian NB had `F1 = 0.626` by guessing positive 93% of the time, while GPS immediately caught it at `0.283`.
4. **Q: "Why didn't you leak test data during imputation or feature selection?"**
   - **A:** Every imputer (median/mode), scaler, one-hot encoder, and all 4 feature selectors were fitted strictly inside each training fold of the fixed 5-fold stratified `folds_*.csv` splits (`SEED = 42`), never touching the held-out validation fold.
5. **Q: "Isn't higher Silhouette on `k = 10` features just a low-dimension artifact?"**
   - **A:** We explicitly checked for that! Because Silhouette tends to rise in lower dimensions, we ALSO measured **post hoc flourishing spread** and **ARI/NMI** — and on `full`, flourishing spread jumped **4.5× (`4.6 pp → 21.4 pp`)**, while on `strict` it rose from **`49.2 pp → 56.0 pp`** (`ARI 0.182 → 0.236`), proving the reduced feature sets genuinely uncover sharper flourishing-relevant child profiles.
6. **Q: "Could this model unfairly label children in schools?"**
   - **A:** With ~22% individual classification error (`CA = 78.1%`), predictive probabilities must **never** be used for punitive tracking or individual eligibility cutoffs. Instead, they should support **aggregate school-level budgeting, early-warning voluntary outreach, and tiered resource allocation** (our 3 unsupervised tiers), paired with human counselor review.
