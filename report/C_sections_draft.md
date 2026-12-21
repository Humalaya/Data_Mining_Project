# Person C – report sections (draft)

Temporary labels (C-Fig…, C-Tab…) are renumbered when the report is merged.

---

## 1. Introduction (draft – everyone checks)

A public child-health agency wants to identify, from routinely collected survey answers, which children are
unlikely to be *flourishing* – i.e. not showing curiosity, resilience, self-control and engagement at the same
time (`flourishing_all4`). The 2023 National Survey of Children's Health (NSCH) records hundreds of questions per
child, but an agency cannot use a screening tool that requires 600+ answers, and it needs to explain to case
workers *why* a child is flagged. This raises a practical question: is all this information necessary?

**RQ1.** *Do smaller and interpretable sets of variables give classification and clustering results as good as the
full variable set?*

We answer RQ1 by selecting 10, 25, 50 and 100 variables with three different feature-selection techniques
(filter, embedded and tree-based), training the same classifiers and clustering algorithms on each reduced set and
on the full set, and comparing them on identical cross-validation folds. Because a short list is only useful if it
is reproducible, the **extension (E1)** measures how stable the selected sets are – across cross-validation folds
and across techniques – with the Jaccard index, and identifies a core of variables that every technique agrees on.

Contributions: (i) a leakage-safe pipeline in which imputation and selection are fitted only on training folds;
(ii) a comparison of full vs. reduced sets for both supervised and unsupervised analysis; (iii) a stability
analysis that shows which selected variables can be trusted.

---

## 3. Method

### 3.1 Overall pipeline

C-Fig1 (`figures/C_fig1_pipeline.png`) summarises the pipeline. The raw NSCH extract (1978 children × 811
columns) is cleaned once (Section Data): special response codes are set to missing, and identifiers,
survey-design variables, mandatory exclusions and target-derived variables are removed. One set of five
stratified cross-validation folds (`folds.csv`, `random_state = 42`) is created and reused by every experiment,
so all classification, clustering and feature-selection results are computed on exactly the same splits.
Everything that learns from data – imputation (median for numeric, mode for categorical variables), scaling,
encoding and feature selection – is fitted inside a scikit-learn `Pipeline` on the training part of each fold only.

**Figure 1.** Overall analysis pipeline. Feature selection is repeated inside every training fold; the selected
sets feed the classification and clustering experiments, which are compared with the full set (RQ1) and checked
for stability (E1).

### 3.2 Candidate variables

Feature selection starts from the 782 predictors of the cleaned data. Exact duplicate columns (164 variables that
are identical to another column, flagged in the variable audit) are removed because they carry no additional
information and would make the choice between copies arbitrary. `flrsh6to17ct` (number of flourishing items met,
age 6–17) is also removed because it is computed from the same items as the target, consistent with the exclusion
of its 0–5 counterpart. This leaves **p = 617 candidate variables**, which we call the *full set*.

### 3.3 Feature-selection techniques

Each technique produces a full ranking of the 617 variables on a training fold; the top *k* of the ranking forms
the reduced set, for k ∈ {10, 25, 50, 100}. The sets are therefore nested (top-10 ⊂ top-25 ⊂ …).

* **Mutual Information (filter).** The mutual information between each (imputed) variable and the target, with
  coded survey answers treated as discrete. It is model-free and captures non-linear dependence, but scores each
  variable separately and therefore does not remove redundant variables.
* **L1-penalised logistic regression (embedded).** Variables are standardised and an L1 logistic regression is
  fitted for 30 values of the inverse penalty C (10⁻³ … 1). Variables are ranked by the strength of
  penalty at which their coefficient first becomes non-zero (the order of entry on the Lasso path), ties broken
  by the absolute coefficient at the weakest penalty. The L1 penalty tends to keep one variable from a group of
  correlated variables.
* **Random Forest importance (tree-based).** Mean decrease in impurity of a 500-tree random forest. It captures
  interactions, but is known to favour variables with many distinct values (e.g. weight, birth month).

### 3.4 Evaluation of RQ1

*Classification.* For every fold, technique and k, a classifier is trained on the training rows using only the
variables selected on that same training fold, and evaluated on the held-out fold. Two representative models are
used here – logistic regression (one-hot encoding, standardisation, `class_weight='balanced'`, C = 0.1) and random
forest (500 trees, `class_weight='balanced'`); the full list of algorithms is reported in Analysis – Classification.
We report F1 and ROC AUC (mean ± SD over the 5 folds) and the share of full-set performance that is retained:
retained % = 100 × metric(reduced) / metric(full).

*Clustering.* K-Means is run on the standardised, imputed variables of each set (training rows of each fold, the
label is not used). The number of clusters is chosen once by the Silhouette coefficient on the full set (k = 2 … 8)
and kept fixed, so all sets are compared at the same number of clusters. We report the Silhouette coefficient
(higher is better) and the Davies–Bouldin index (lower is better).

### 3.5 Extension E1 – selection stability

The Jaccard index J(A, B) = |A ∩ B| / |A ∪ B| measures the overlap of two variable sets (1 = identical, 0 = disjoint).
(i) *Across folds:* for each technique and k, the mean of the 10 pairwise Jaccard indices between the five fold-wise
sets. (ii) *Across techniques:* for each k and each pair of techniques, the Jaccard index of their sets on the same
fold, averaged over folds. As a reference, two random k-subsets of p variables have an expected Jaccard index of
about k / (2p − k). (iii) *Core set:* the variables selected by all three techniques in all five folds (strict core),
and those selected in at least 80 % of the 15 technique × fold sets (stable set), labelled with their NSCH domain.

---

## 4.x Analysis – RQ1: full set vs. reduced sets

**Table C-Tab1.** F1 and ROC AUC (mean ± SD over 5 folds) of the full set (617 variables) and of the best reduced
set for each size; "retained" = reduced / full × 100. Full table: `tables/C_rq1_classification_summary.csv`.

| Model | Set | Technique | F1 | AUC | F1 retained | AUC retained |
|---|---|---|---|---|---|---|
| Logistic Regression | Full (617) | – | 0.523 ± 0.028 | 0.574 ± 0.026 | 100 % | 100 % |
| | k = 10 | L1-LR | **0.628 ± 0.037** | **0.671 ± 0.040** | 120 % | 117 % |
| | k = 25 | L1-LR | 0.608 ± 0.030 | 0.663 ± 0.036 | 116 % | 115 % |
| | k = 50 | MI | 0.597 ± 0.022 | 0.657 ± 0.032 | 114 % | 114 % |
| | k = 100 | MI | 0.583 ± 0.025 | 0.628 ± 0.022 | 111 % | 109 % |
| Random Forest | Full (617) | – | 0.579 ± 0.039 | 0.653 ± 0.046 | 100 % | 100 % |
| | k = 10 | L1-LR | 0.557 ± 0.018 | 0.601 ± 0.016 | 96 % | 92 % |
| | k = 25 | RF | 0.578 ± 0.017 | 0.648 ± 0.016 | 100 % | 99 % |
| | k = 50 | MI | 0.586 ± 0.043 | 0.663 ± 0.038 | 101 % | 102 % |
| | k = 100 | L1-LR | **0.594 ± 0.038** | **0.666 ± 0.031** | 103 % | 102 % |

C-Fig2 (`figures/C_rq1_performance_vs_k.png`) plots F1 and AUC against k for each technique, with the full set as
a horizontal reference line.

**Figure 2.** Classification performance against the number of selected variables (mean ± SD over 5 folds). Dashed
line and grey band: full set (617 variables) mean ± SD.

*Classification.* For **logistic regression** every reduced set of every technique is at least as good as the full
set, and the smallest sets are the best: the 10 variables chosen by L1-LR reach F1 = 0.628 and AUC = 0.671, i.e.
120 % of the full-set F1 and 117 % of its AUC. With 617 mostly categorical variables (several thousand one-hot
columns) and only ~1,580 training children per fold, the full linear model overfits; removing variables acts as
regularisation. For the **random forest**, which handles many weak variables well, the full set is a strong
baseline: 10 variables retain 92–96 % of the full-set AUC/F1, 25 variables retain 97–100 %, and from **50 variables
on every technique matches or slightly exceeds the full set** (100–103 %). For the random forest, all reduced sets
from k = 25 upward are within one standard deviation of the full set.

**Table C-Tab2.** K-Means (k = 2) on the full and reduced sets, mean over folds. Full table:
`tables/C_rq1_clustering_summary.csv`.

| Set | Silhouette ↑ (MI / L1-LR / RF) | Davies–Bouldin ↓ (MI / L1-LR / RF) |
|---|---|---|
| Full (617) | 0.083 | 3.85 |
| k = 10 | 0.228 / 0.208 / 0.184 | 1.77 / 1.90 / 2.10 |
| k = 25 | 0.154 / 0.105 / 0.177 | 2.22 / 2.95 / 2.02 |
| k = 50 | 0.118 / 0.101 / 0.103 | 2.53 / 3.52 / 2.85 |
| k = 100 | 0.093 / 0.064 / 0.069 | 2.99 / 4.14 / 3.67 |

**Figure 3.** Silhouette and Davies–Bouldin index of K-Means (k = 2) on the full set and on the reduced sets
(`figures/C_rq1_clustering_vs_k.png`).

*Clustering.* The full set has almost no cluster structure (Silhouette 0.083, Davies–Bouldin 3.85). All sets with
10–50 variables give better-separated clusters on both metrics (e.g. MI-10: Silhouette 0.228, DB 1.77); at 100
variables the scores return to the full-set level. Part of this gain is a known effect of lower dimension (distances
are less "flattened" in 10 dimensions than in 617), so the comparison shows that reduced sets do **not lose**
cluster structure rather than proving that they find "truer" clusters.

**Answer to RQ1.** Yes. With 25 variables (4 % of the 617), the random forest keeps 99–100 % of its full-set F1 and
AUC, and with 50 variables (8 %) every technique keeps ≥ 100 %. For logistic regression a 10-variable L1-LR set is
the best configuration overall (F1 0.628, AUC 0.671). Clustering quality is also maintained or improved. Our
recommendation for the agency is a **25–50 variable set**: it matches the full model, and it is short enough to be
collected and explained. Among the techniques, **L1-LR** is best for very small sets (k = 10) and for linear models,
while from k = 50 the three techniques differ by less than one standard deviation. However, the absolute performance
is modest (AUC ≈ 0.65–0.67 at best), so neither the full nor the reduced sets give a precise individual screening
tool; the reduced sets make the same, modest signal cheaper and more interpretable.

*Which variables are selected?* The most frequently chosen variables (see Extension) come from children's
**emotional, developmental and mental health** (learning-disability and developmental-delay severity, autism
diagnosis age, mental-health care), from **functional limitations** (how often health conditions limit daily
activities, number of functional difficulties) and from **special education** – i.e. indicators of special health
care needs. Several of these are age-restricted or condition-restricted questions (e.g. "age of autism diagnosis"),
so their information is largely *whether* the condition exists at all. The random-forest ranking additionally
favours continuous variables (birth weight, parents' age, height, weight, birth month, income ratio), consistent
with the known bias of impurity importance towards variables with many distinct values; these are rarely chosen
by MI or L1-LR.

---

## 5. Extension E1 – Stability of the selected variables

**Table C-Tab3.** Mean pairwise Jaccard index of the 5 fold-wise sets (random selection: 0.008 / 0.021 / 0.042 / 0.088
for k = 10 / 25 / 50 / 100).

| Technique | k = 10 | k = 25 | k = 50 | k = 100 |
|---|---|---|---|---|
| MI | 0.40 | 0.51 | 0.61 | 0.56 |
| L1-LR | 0.57 | 0.35 | 0.32 | 0.36 |
| RF | 0.55 | **0.87** | 0.81 | 0.81 |

**Figure 4.** Selection stability across CV folds (`figures/C_E1_jaccard_across_folds.png`).

**Figure 5.** Mean Jaccard index between techniques for each set size (`figures/C_E1_jaccard_between_techniques.png`).

*Stability across folds.* All techniques are far more stable than random selection (Jaccard 0.32–0.87 vs. ≤ 0.09).
The **random forest** ranking is the most stable (≈ 0.81–0.87 for k ≥ 25), MI is intermediate (0.40–0.61) and
**L1-LR is the least stable** beyond k = 10 (≈ 0.32–0.36): many survey items are strongly correlated, and the Lasso
picks one of a group of correlated items almost arbitrarily, so different training folds choose different
representatives of the same information. L1-LR's top 10 is fairly stable (0.57), which explains why its very small
sets perform well.

*Agreement between techniques.* Different techniques choose largely different variables: mean Jaccard 0.11–0.35.
MI and RF agree more as k grows (0.18 → 0.35); MI and L1-LR agree most for the smallest sets (0.34 at k = 10);
L1-LR and RF agree least (0.11–0.16). Since the three techniques reach similar accuracy with different variables,
the predictive information is spread over many interchangeable, correlated items – there is no single "true" short
list, and a reported variable list should be read as one of several equivalent ones.

*Core set.* At k = 50, four variables are selected by **all three techniques in all five folds**: `K2Q30C`
(learning-disability severity), `HCABILITY` (how often health conditions affect the child's abilities), `K4Q22_R`
(received mental-health treatment/counselling) and `ASDAge_23` (age of autism diagnosis). Four more are selected
in ≥ 80 % of the 15 technique × fold sets: `MentHCare_23` (received mental-health care), `SpEdAge_23` (age at
start of special education), `cntdiff` (number of functional difficulties) and `K2Q36C` (developmental-delay
severity). By domain: 3 emotional/mental health, 2 physical and functional status, 2 health-care access,
1 community and school activities (`tables/C_E1_core_set.csv`, `figures/C_E1_core_domains.png`). `K2Q30C` is the only variable in the strict core at every k ≥ 25.
The robust signal is therefore **children's special health-care needs – developmental, learning, mental-health
and functional problems and the services used for them**, while socioeconomic and family variables appear in the
reduced sets but not consistently.

**Figure 6.** NSCH domains of the stable variable set (k = 50).

*Implication.* For the agency, the core variables are the part of any short list that can be trusted to stay the
same on new data; the remaining slots of a 25–50 variable set can be filled with any of several correlated items
without changing accuracy. If a single fixed list is needed, the random-forest or MI ranking is preferable because
it is the most reproducible.

---

## Slides (Person C, ~5)

1. **Pipeline** – Figure 1; "selection inside every training fold, same 5 folds for everyone".
2. **Feature-selection methods** – MI (filter) / L1-LR (embedded) / RF importance (tree); k = 10, 25, 50, 100; 617 candidates.
3. **RQ1 – classification** – Figure 2 + one line: "25 variables (4 %) keep 99–100 % of RF performance; 10 L1-LR variables beat the full logistic model (F1 0.63 vs 0.52)".
4. **RQ1 – clustering** – Figure 3: reduced sets keep (and sharpen) cluster structure; caveat on dimensionality.
5. **E1 – stability** – Figure 4 + Figure 5 heatmap + the 4-variable core (learning disability, functional limitation, mental-health treatment, autism) → "RF/MI lists are reproducible, Lasso lists are not; techniques agree only on special-health-care-needs core".
