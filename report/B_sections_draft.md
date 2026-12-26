# Person B – report sections (draft)

Temporary labels (B-Fig…, B-Tab…) are renumbered when the report is merged.
Code: `scripts/03_classification.py`. Tables: `tables/B_*.csv`, `tables/classification_results.csv`.
Figures: `figures/B_*.png`. Data: strict NSCH extract, cleaned by `scripts/01_preprocessing.py`.

---

## Abstract (draft – finalise last)

Only about four in ten US school-age children are reported as flourishing, i.e. curious, persistent, self-regulated
and engaged in school [Bethell et al., 2019]. A child-health agency would need a short, explainable list of survey
questions to find children at risk. We use the strict NSCH-Flourishing-ML extract of the 2023 National Survey of
Children's Health: 32,934 children aged 6–17, with 132 valid predictors after removing survey-design and duplicate
variables. We ask whether reduced variable sets of 10, 25, 50 and 100 predictors give classification and clustering
results comparable to the full set (RQ1). Three feature-selection techniques were applied inside every training fold
of a shared 5-fold stratified cross-validation: mutual information, L1-penalised logistic regression and
random-forest importance. Twelve classifiers and three clustering algorithms were evaluated on the full and reduced
sets. With the full set, the best classifiers (logistic regression, gradient boosting) reach ROC AUC 0.854 and F1
0.81–0.82. With 25 variables selected by the L1 method, the five best algorithms keep 99.8 % of their full-set AUC, and
10 variables still keep 93.5–98 %. Clustering separates a group of about one fifth of the children with complex
special health-care needs, of whom only 18 % are flourishing, against 66–69 % in the other cluster (K-Means and
Agglomerative). Reduced sets keep this structure. Selection is highly stable across folds (Jaccard 0.70–1.00), and
all techniques agree on a core of 16 variables on parenting stress, the parent–child relationship, emotional and
behavioural problems and school functioning. A 25-variable set therefore matches the full set and is far easier to
collect and explain.

*Keywords:* child flourishing, NSCH, feature selection, classification, clustering, Jaccard stability

---

## 3.x Method – Classification

Twelve algorithms are evaluated with the shared 5-fold stratified cross-validation (`folds_v3.csv`,
`random_state = 42`):
- logistic regression (C = 0.1) and linear discriminant analysis (shrinkage);
- decision tree (max depth 6), random forest (500 trees) and extra trees (500 trees);
- gradient boosting, histogram gradient boosting and AdaBoost (200 estimators);
- k-nearest neighbours (k = 25) and Gaussian naive Bayes;
- support vector machine (RBF kernel) and a multilayer perceptron (one hidden layer of 64 units, early stopping).

Linear, distance-based and neural models receive one-hot encoded and standardised inputs; tree models receive the
ordinal survey codes. Imputation, encoding and scaling are fitted on the training fold only (scikit-learn `Pipeline`).
57.7 % of the children are flourishing, and `class_weight='balanced'` is used wherever an algorithm supports it. Default
hyperparameters are used otherwise, without a grid search. The kernel SVM is fitted on a random sample of 5,000
training rows per fold, because its training time grows with the square of the number of rows. It is still evaluated
on the full test fold.

For each fold we compute classification accuracy (CA), F1, Precision, Recall (positive class = flourishing,
threshold 0.5), ROC AUC and the General Performance Score (GPS). GPS combines several metrics so that a low value in
any one of them lowers the score [De Diego et al., 2022]. We use the variant built from four rates:
GPS = 4 / (1/Recall + 1/Specificity + 1/Precision + 1/NPV), i.e. the harmonic mean of the true positive rate, true
negative rate, positive predictive value and negative predictive value. *(Check against the lecture-note definition.)*

Results are reported as mean ± SD over the 5 folds. The confusion matrix of the best algorithm and the ROC curves of
the five best algorithms are built from the out-of-fold predictions of all 32,934 children. Feature importance of the
best algorithm is measured by permutation importance: the mean drop in ROC AUC when one variable is shuffled
(5 repeats, on 2,000 random rows of each test fold), averaged over folds.

For RQ1, the evaluation function takes a variable list per fold (`evaluate(feature_sets, models)`), so the reduced sets
of Person C are run with exactly the same code, folds and preprocessing. The five best algorithms (by full-set AUC)
are run on all 3 techniques × 4 set sizes.

---

## 4.x Analysis – Classification

**Table B-Tab1.** Full set (132 variables), mean ± SD over 5 folds, sorted by ROC AUC.

| Algorithm | CA | F1 | Precision | Recall | GPS | ROC AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.778 ± 0.007 | 0.809 ± 0.007 | 0.804 ± 0.005 | 0.814 ± 0.010 | **0.770 ± 0.007** | **0.854 ± 0.005** |
| Gradient Boosting | 0.778 ± 0.008 | 0.817 ± 0.007 | 0.779 ± 0.006 | 0.860 ± 0.009 | 0.765 ± 0.009 | **0.854 ± 0.005** |
| MLP | **0.779 ± 0.008** | 0.815 ± 0.008 | 0.788 ± 0.011 | 0.844 ± 0.018 | 0.768 ± 0.009 | 0.853 ± 0.005 |
| LDA | **0.779 ± 0.007** | **0.820 ± 0.006** | 0.772 ± 0.005 | 0.875 ± 0.009 | 0.763 ± 0.007 | 0.853 ± 0.005 |
| Hist. Gradient Boosting | 0.774 ± 0.009 | 0.804 ± 0.008 | **0.804 ± 0.007** | 0.803 ± 0.011 | 0.767 ± 0.009 | 0.852 ± 0.005 |
| AdaBoost | 0.776 ± 0.008 | 0.815 ± 0.007 | 0.778 ± 0.005 | 0.856 ± 0.011 | 0.762 ± 0.008 | 0.851 ± 0.005 |
| Random Forest | 0.770 ± 0.006 | 0.804 ± 0.006 | 0.790 ± 0.005 | 0.818 ± 0.009 | 0.760 ± 0.006 | 0.844 ± 0.002 |
| SVM (RBF, 5,000 rows) | 0.772 ± 0.005 | 0.809 ± 0.005 | 0.782 ± 0.003 | 0.838 ± 0.010 | 0.760 ± 0.005 | 0.844 ± 0.003 |
| Extra Trees | 0.767 ± 0.007 | 0.808 ± 0.006 | 0.769 ± 0.005 | 0.851 ± 0.009 | 0.752 ± 0.007 | 0.840 ± 0.003 |
| Decision Tree | 0.750 ± 0.007 | 0.783 ± 0.006 | 0.784 ± 0.006 | 0.782 ± 0.007 | 0.742 ± 0.007 | 0.818 ± 0.006 |
| k-NN | 0.735 ± 0.009 | 0.803 ± 0.006 | 0.703 ± 0.007 | **0.937 ± 0.003** | 0.684 ± 0.013 | 0.814 ± 0.004 |
| Naive Bayes | 0.740 ± 0.008 | 0.794 ± 0.007 | 0.730 ± 0.006 | 0.872 ± 0.009 | 0.712 ± 0.009 | 0.738 ± 0.008 |

Six algorithms are practically tied: logistic regression, gradient boosting, MLP, LDA, histogram gradient boosting and
AdaBoost reach ROC AUC 0.851–0.854. Their differences (≤ 0.003) are smaller than the fold-to-fold SD (0.005).
Logistic regression has the highest AUC (0.8542; gradient boosting 0.8539) and GPS, so we report it as the best
algorithm. This simple model is as good as the boosting and neural models, which suggests that the signal is
mostly additive over the coded survey answers.

k-NN shows why a combined metric is useful. Its F1 (0.803) is close to the best models because it labels most
children as flourishing (Recall 0.94), but its Precision (0.70) and GPS (0.684) are clearly lower. Naive Bayes is the
weakest model (AUC 0.738) because it assumes independent predictors, which is far from true for this survey. The best
model is right for 78 % of the children, against a 58 % majority-class baseline.

**Figure B-Fig1.** ROC curves of the five best algorithms on the full set, from the out-of-fold predicted
probabilities of all children; the legend gives the mean AUC over folds (`figures/B_roc_top5.png`).

The five ROC curves overlap almost completely.

**Figure B-Fig2.** Confusion matrix of logistic regression (out-of-fold, threshold 0.5)
(`figures/B_confusion_matrix_best.png`).

| | Predicted not flourishing | Predicted flourishing |
|---|---|---|
| **Not flourishing (13,944)** | 10,174 | 3,770 |
| **Flourishing (18,990)** | 3,541 | 15,449 |

27 % of non-flourishing children (3,770 of 13,944) are predicted as flourishing, and 19 % of flourishing children
(3,541 of 18,990) are missed. For screening, the agency could lower the threshold to find more non-flourishing
children, at the cost of more false alarms.

**Important predictors.** **Figure B-Fig3** (`figures/B_feature_importance_best.png`) shows the 15 variables whose
permutation lowers the logistic-regression AUC most:
- **Child's school grades** (`GRADES`) is by far the strongest single predictor (AUC drop 0.027).
- Next come, in order:
  - arguing too much (`K7Q70_R`);
  - making and keeping friends (`MakeFriend_23`);
  - parent–child sharing of ideas (`ShareIdeas_23`);
  - the number of medical risks (`MedRiskct_23`);
  - screen time (`ScreenTime_23`);
  - two or more medical risks (`MedRisk2more_23`);
  - `RiskCombo_23`;
  - `K8Q21`;
  - difficulty concentrating or remembering (`MEMORYCOND`).
- Eight of these ten variables are in the stable set of Extension E1 (chosen in ≥ 80 % of the 15 technique × fold
  sets).

The parental-aggravation items that E1 finds in every set (`DiffCare_23`, `bother_23`) are not at the top here. Each
of them has a near copy in the data (`K8Q31`, `K8Q32`), so shuffling one of them loses little information. Permutation
importance measures what a variable adds *on top of* the others, while feature selection measures how much it carries
on its own. Full list: `tables/B_feature_importance_best.csv`.

### RQ1 – classification with the reduced sets

**Table B-Tab2.** ROC AUC (mean over 5 folds) of the five best algorithms with Person C's reduced sets; the last column
is the full set. F1, GPS and the retained-% columns: `tables/B_classification_summary.csv`; per fold:
`tables/classification_results.csv`.

| Algorithm | Technique | k = 10 | 25 | 50 | 100 | Full (132) |
|---|---|---|---|---|---|---|
| Logistic Regression | MI | 0.799 | 0.837 | 0.846 | 0.851 | 0.854 |
|  | L1-LR | 0.836 | 0.853 | **0.854** | **0.854** |  |
|  | RF | 0.834 | 0.849 | 0.852 | **0.854** |  |
| Gradient Boosting | MI | 0.799 | 0.836 | 0.845 | 0.851 | 0.854 |
|  | L1-LR | 0.837 | 0.853 | **0.854** | **0.854** |  |
|  | RF | 0.834 | 0.849 | 0.852 | **0.854** |  |
| MLP | MI | 0.798 | 0.835 | 0.844 | 0.849 | 0.853 |
|  | L1-LR | 0.835 | 0.852 | **0.852** | **0.853** |  |
|  | RF | 0.833 | 0.849 | 0.851 | **0.853** |  |
| LDA | MI | 0.799 | 0.836 | 0.844 | 0.850 | 0.853 |
|  | L1-LR | 0.835 | 0.851 | **0.852** | **0.853** |  |
|  | RF | 0.833 | 0.848 | 0.851 | **0.853** |  |
| Hist. Gradient Boosting | MI | 0.798 | 0.835 | 0.843 | 0.849 | 0.852 |
|  | L1-LR | 0.835 | 0.850 | **0.852** | **0.852** |  |
|  | RF | 0.832 | 0.847 | 0.850 | **0.852** |  |

Bold: within 0.001 AUC of the full set (one fifth of the fold SD of 0.005).

Over all 15 algorithm × technique combinations, the share of full-set AUC that is retained is:

| k | 10 | 25 | 50 | 100 |
|---|---|---|---|---|
| AUC retained | 93.5–98.0 % | 97.9–99.8 % | 99.0–100 % | 99.6–100 % |
| F1 retained | 96.6–99.2 % | 98.7–100 % | 99.3–100.3 % | 99.6–100.3 % |

Three patterns stand out:
* **The algorithm hardly matters, the technique does.** For a given technique and size, the five algorithms are within
  0.003 AUC of each other.
* **L1-LR is the best technique at every size.** With L1-LR, 25 variables keep 99.8 % of the AUC and 50 variables keep
  99.9–100 %. RF is close behind (99.4–99.5 % at k = 25).
* **MI is the weakest technique for small sets.** It keeps 93.5 % of the AUC at k = 10 and 98 % at k = 25, because its
  top ranks contain near-duplicate pairs of items (see Method 3.3 and Extension E1).

These results agree with Person C's analysis (C-Tab1); the logistic-regression numbers are identical, because both
use the same pipeline. For the five best algorithms they confirm the answer to RQ1: **25 variables chosen by L1-LR (19 %
of the full set) keep practically all of the full-set performance**, and 10 variables keep about 98 %.

---

## Slides (Person B, ~5)

1. Algorithms and evaluation setup: 12 algorithms, shared folds, metrics including the GPS definition.
2. Results table (B-Tab1): six algorithms tied at AUC ≈ 0.85; k-NN as an example of F1 vs. GPS.
3. ROC curves of the top 5 (B-Fig1).
4. Confusion matrix (B-Fig2) and important predictors (B-Fig3); grades dominate; link to E1's core set.
5. Reduced sets (B-Tab2): 25 L1-LR variables keep 99.8 % of the AUC for all five algorithms.
