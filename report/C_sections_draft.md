# Person C – report sections (draft)

Temporary labels (C-Fig…, C-Tab…) are renumbered when the report is merged.
Data: strict NSCH extract (`data/nsch_2023_ml_ready_strict.csv`), cleaned by `scripts/01_preprocessing.py`.

---

## 1. Introduction (draft – everyone checks)

A public child-health agency wants to use routinely collected survey answers to identify children who are unlikely to
be *flourishing*, i.e. who do not show curiosity, persistence, self-regulation and care about school at the same time
(`flourishing_all4`). The 2023 National Survey of Children's Health (NSCH) records hundreds of questions per child.
Even the machine-learning extract used here keeps 150 predictors, yet an agency cannot use a screening tool that
requires 150 answers, and it must be able to explain to case workers *why* a child is flagged. This raises a practical
question: is all this information necessary?

**RQ1.** *Do smaller and interpretable sets of variables give classification and clustering results as good as the
full variable set?*

We answer RQ1 by selecting 10, 25, 50 and 100 variables with three different feature-selection techniques (filter,
embedded and tree-based). We train the same classifiers and clustering algorithms on each reduced set and on the full
set, and compare them on identical cross-validation folds. A short list is only useful if it is reproducible, so the
**extension (E1)** measures how stable the selected sets are, across cross-validation folds and across techniques,
with the Jaccard index. It also identifies a core of variables that every technique agrees on.

Contributions: (i) a leakage-safe pipeline in which imputation and selection are fitted only on training folds;
(ii) a comparison of full vs. reduced sets for both supervised and unsupervised analysis; (iii) a stability analysis
that shows which selected variables can be trusted.

---

## 3. Method

### 3.1 Overall pipeline

C-Fig1 (`figures/C_fig1_pipeline.png`) summarises the pipeline. The strict NSCH-Flourishing-ML extract
(32,934 children aged 6–17 × 155 columns) is cleaned once (Section Data, `01_preprocessing.py`):
- 116,233 special response codes (90, 95, 96, 99) in 129 columns are set to missing;
- the survey-design variables `FWC`, `STRATUM` and `FIPSST` are removed (the other mandatory exclusions are not in the
  extract);
- 18 columns that are exact copies of another column are removed.

A leakage check found no suspicious variable: the highest univariate ROC AUC is 0.715 (`bother_23`).
One set of five stratified cross-validation folds (`folds_v3.csv`, `random_state = 42`) is created and reused by every
experiment, so all classification, clustering and feature-selection results are computed on exactly the same splits.
Everything that learns from data is fitted inside a scikit-learn `Pipeline` on the training part of each fold only:
imputation (median for numeric, mode for categorical variables), scaling, encoding and feature selection.

**Figure 1.** Overall analysis pipeline. Feature selection is repeated inside every training fold; the selected
sets feed the classification and clustering experiments, which are compared with the full set (RQ1) and checked
for stability (E1).

### 3.2 Candidate variables

After cleaning, **p = 132 candidate variables** remain (131 coded survey answers and one count). We call these the
*full set*. Note that the 150 predictors of the strict extract were already chosen by the dataset authors with mutual
information [Arcos-Argudo et al., 2026]. Our "full set" is therefore itself a pre-selected subset of the survey, and a
100-variable set contains 76 % of it.

### 3.3 Feature-selection techniques

Each technique produces a full ranking of the 132 variables on a training fold; the top *k* of the ranking forms
the reduced set, for k ∈ {10, 25, 50, 100}. The sets are therefore nested (top-10 ⊂ top-25 ⊂ …).

* **Mutual Information (filter).** The mutual information between each (imputed) variable and the target, with
  coded survey answers treated as discrete. It is model-free and captures non-linear dependence. It scores each
  variable separately, however, so it does not remove redundant variables.
* **L1-penalised logistic regression (embedded).** Variables are standardised and an L1 logistic regression is
  fitted for 30 values of the inverse penalty C (10⁻³ … 1). Variables are ranked by the order of entry on the Lasso
  path, i.e. by the strength of penalty at which their coefficient first becomes non-zero. Ties are broken by the
  absolute coefficient at the weakest penalty. The L1 penalty tends to keep only one variable from a group of
  correlated variables.
* **Random Forest importance (tree-based).** Mean decrease in impurity of a 500-tree random forest. It captures
  interactions, but is known to favour variables with many distinct values [Strobl et al., 2007].

### 3.4 Evaluation of RQ1

*Classification.* For every fold, technique and k, a classifier is trained on the training rows using only the
variables selected on that same training fold, and evaluated on the held-out fold. Two representative models are
used here:
- logistic regression (one-hot encoding, standardisation, `class_weight='balanced'`, C = 0.1);
- random forest (500 trees, `class_weight='balanced'`).

The top-5 algorithms of Analysis – Classification are compared in the same way there. We report F1 and ROC AUC
(mean ± SD over the 5 folds) and the share of full-set performance that is retained:
retained % = 100 × metric(reduced) / metric(full).

*Clustering.* K-Means is run on the standardised, imputed variables of each set, using the training rows of each fold;
the label is not used. The number of clusters is chosen once by the Silhouette coefficient on the full set
(k = 2 … 8) and kept fixed, so all sets are compared at the same number of clusters. We report the Silhouette
coefficient (computed on a random sample of 5,000 rows, higher is better) and the Davies–Bouldin index (lower is
better).

### 3.5 Extension E1 – selection stability

The Jaccard index J(A, B) = |A ∩ B| / |A ∪ B| measures the overlap of two variable sets (1 = identical,
0 = disjoint). We compute it in three ways:
- *Across folds:* for each technique and k, the mean of the 10 pairwise Jaccard indices between the five fold-wise
  sets.
- *Across techniques:* for each k and each pair of techniques, the Jaccard index of their sets on the same fold,
  averaged over folds.
- *Core set:* the variables selected by all three techniques in all five folds (strict core), and those selected in
  at least 80 % of the 15 technique × fold sets (stable set), labelled with their NSCH domain.

As a reference, two random k-subsets of p variables have an expected Jaccard index of about k / (2p − k). With
p = 132 this is 0.04, 0.10, 0.23 and 0.61 for k = 10, 25, 50 and 100. At k = 100, high overlap is therefore expected
even by chance.

---

## 4.x Analysis – RQ1: full set vs. reduced sets

**Table C-Tab1.** F1 and ROC AUC (mean ± SD over 5 folds) of the full set (132 variables) and of the best reduced
set for each size (best by F1); "retained" = reduced / full × 100. Full table:
`tables/C_rq1_classification_summary.csv`.

| Model | Set | Technique | F1 | AUC | F1 retained | AUC retained |
|---|---|---|---|---|---|---|
| Logistic Regression | Full (132) | – | 0.809 ± 0.007 | 0.854 ± 0.005 | 100 % | 100 % |
| | k = 10 | L1-LR | 0.796 ± 0.005 | 0.836 ± 0.003 | 98.5 % | 97.9 % |
| | k = 25 | L1-LR | 0.807 ± 0.007 | 0.853 ± 0.004 | 99.7 % | 99.8 % |
| | k = 50 | L1-LR | 0.808 ± 0.007 | 0.854 ± 0.005 | 100.0 % | 100.0 % |
| | k = 100 | RF | 0.809 ± 0.007 | 0.854 ± 0.005 | 100.1 % | 100.0 % |
| Random Forest | Full (132) | – | 0.804 ± 0.006 | 0.844 ± 0.002 | 100 % | 100 % |
| | k = 10 | RF | 0.774 ± 0.007 | 0.794 ± 0.004 | 96.3 % | 94.1 % |
| | k = 25 | L1-LR | 0.792 ± 0.006 | 0.835 ± 0.004 | 98.6 % | 98.9 % |
| | k = 50 | L1-LR | 0.803 ± 0.006 | 0.844 ± 0.004 | 99.9 % | 100.0 % |
| | k = 100 | L1-LR | 0.804 ± 0.006 | 0.846 ± 0.003 | 100.0 % | 100.2 % |

C-Fig2 (`figures/C_rq1_performance_vs_k.png`) plots F1 and AUC against k for each technique, with the full set as
a horizontal reference line.

**Figure 2.** Classification performance against the number of selected variables (mean ± SD over 5 folds). Dashed
line and grey band: full set (132 variables) mean ± SD.

*Classification.* With the strict extract the full set reaches ROC AUC 0.854 (logistic regression) and 0.844
(random forest). The reduced sets lose very little:
- **10 variables** keep 94–98 % of the full-set AUC;
- **25 variables** chosen by L1-LR keep 99–100 % of F1 and AUC for both models;
- from **50 variables** on, the best reduced set equals the full set (99.9–100.2 %).

The fold-to-fold SD is small (≤ 0.007) because each test fold has about 6,600 children. The differences between the
full set and the 50- and 100-variable sets are therefore below one SD, while the 2–6 % loss in AUC at k = 10 is
clearly larger than the SD.

The techniques differ for the smaller sets. **L1-LR** is the best or close to the best technique at every size,
because the L1 penalty selects one variable per group of correlated items. **MI** is clearly the weakest for the random
forest (k = 50: AUC 0.812, 96 % of full). Its ranking puts raw items and their derived copies side by side (e.g.
`K8Q31` and `DiffCare_23`, `K8Q32` and `bother_23`), so part of each MI set is redundant.

**Table C-Tab2.** K-Means (k = 2) on the full and reduced sets, mean over folds. Full table:
`tables/C_rq1_clustering_summary.csv`.

| Set | Silhouette ↑ (MI / L1-LR / RF) | Davies–Bouldin ↓ (MI / L1-LR / RF) |
|---|---|---|
| Full (132) | 0.336 | 1.85 |
| k = 10 | 0.460 / 0.329 / 0.330 | 1.03 / 1.61 / 1.40 |
| k = 25 | 0.457 / 0.307 / 0.274 | 1.08 / 1.75 / 1.72 |
| k = 50 | 0.421 / 0.289 / 0.290 | 1.28 / 1.97 / 1.69 |
| k = 100 | 0.366 / 0.321 / 0.289 | 1.64 / 1.91 / 1.85 |

**Figure 3.** Silhouette and Davies–Bouldin index of K-Means (k = 2) on the full set and on the reduced sets
(`figures/C_rq1_clustering_vs_k.png`).

*Clustering.* The full set already has a clear two-cluster structure (Silhouette 0.336, Davies–Bouldin 1.85). The MI
sets give better-separated clusters at every size (Silhouette 0.37–0.46, DB 1.03–1.64). The L1-LR and RF sets give
about the same or slightly lower Silhouette (0.27–0.33), and a Davies–Bouldin index close to the full set (1.40–1.97). MI collects
groups of strongly related items (health-condition counts, parental aggravation), and these groups form compact
clusters. Part of any gain at small k is also a known effect of lower dimension. So the comparison shows that reduced
sets **keep** the cluster structure, but it does not prove that they find "truer" clusters. Person D's analysis with
three algorithms gives the same picture (Analysis – Clustering).

**Answer to RQ1.** Yes:
- With **25 variables (19 % of the 132)** chosen by L1-LR, logistic regression keeps 99.7 % of its F1 and 99.8 % of
  its AUC, and the random forest keeps 98.6 % and 98.9 %.
- With **50 variables**, both models match the full set.
- Even **10 variables** keep 94–98 % of the AUC.
- Clustering quality is maintained, and with MI sets it is improved.

Our recommendation for the agency is the **25-variable L1-LR set**: it is within 1–2 % of the full model, and short
enough to be collected and explained. Among the techniques, **L1-LR** gives the best small sets; MI should be used only
after near-duplicate items are removed. The absolute performance is good for a survey-based screen (AUC ≈ 0.85),
but about one in five children is still misclassified (Analysis – Classification).

*Which variables are selected?* The variables chosen most often (see Extension) come from four groups:
- **parenting stress and the parent–child relationship:** the child is harder to care for, does things that bother
  the parent, the parent feels angry with the child, the parent copes with the demands of parenting, parent and child
  share ideas;
- **the child's emotional and behavioural health:** the CSHCN screener for emotional or behavioural problems, mental,
  emotional or behavioural problems, arguing too much, making friends, being bullied;
- **school:** grades, the school contacting the family about problems;
- **health risk counts** (Whole Child Risk Index) and difficulty concentrating or remembering.

The strict extract contains almost no socioeconomic variables (income, insurance, family structure), so this analysis
cannot compare them with the selected domains. The family-relationship findings agree
with Bethell et al. (2019), who found parent–child connection to be strongly associated with flourishing.

---

## 5. Extension E1 – Stability of the selected variables

**Table C-Tab3.** Mean pairwise Jaccard index of the 5 fold-wise sets (random selection: 0.04 / 0.10 / 0.23 / 0.61
for k = 10 / 25 / 50 / 100).

| Technique | k = 10 | k = 25 | k = 50 | k = 100 |
|---|---|---|---|---|
| MI | **1.00** | **1.00** | **1.00** | 0.97 |
| L1-LR | 0.70 | 0.83 | 0.72 | 0.73 |
| RF | 0.82 | 0.91 | 0.97 | **1.00** |

**Figure 4.** Selection stability across CV folds (`figures/C_E1_jaccard_across_folds.png`).

**Figure 5.** Mean Jaccard index between techniques for each set size (`figures/C_E1_jaccard_between_techniques.png`).

*Stability across folds.* With about 26,000 training children per fold, all techniques are very stable and far above
random selection.
- **MI** selects exactly the same top-10, top-25 and top-50 variables in all five folds (Jaccard 1.00).
- **RF** is almost as stable (0.82–1.00).
- **L1-LR** is the least stable (0.70–0.83). Many survey items are strongly correlated, and the Lasso keeps one item of
  a correlated group almost arbitrarily, so different folds can choose different representatives of the same
  information.

L1-LR therefore gives the best-performing small sets but the least reproducible ones.

*Agreement between techniques.* Up to k = 50 the techniques choose largely different variables: mean Jaccard
0.11–0.43. MI and L1-LR agree least (0.11 at k = 10, 0.31 at k = 50), because MI keeps the redundant pairs that the
Lasso avoids. At k = 100 the agreement (0.60–0.66) is no higher than the 0.61 expected by chance. The three
techniques reach similar accuracy with partly different variables, so the predictive information is spread over
many correlated items. There is no single "true" short list.

*Core set.* At k = 50, **16 variables** are selected by **all three techniques in all five folds**, and 2 more are
selected in ≥ 80 % of the 15 technique × fold sets (`tables/C_E1_core_set.csv`, `figures/C_E1_core_domains.png`).
By domain, the 18 variables split as follows:
- **7 family health and activities:** child harder to care for (`DiffCare_23`), child bothers the parent
  (`bother_23`), parent angry with the child (`angry_23`, `K8Q34`), parent–child sharing ideas (`K8Q21`,
  `ShareIdeas_23`), parental coping (`ParCoping_23`);
- **5 emotional and mental health:** `SC_K2Q22`, `MEDB10ScrQ5_23`, argues too much (`K7Q70_R`), making friends
  (`MakeFriend_23`), bullied (`bullied_23`);
- **3 Whole Child Risk Index:** `MedRiskct_23`, `MedRisk2more_23`, `WCRIdomains_23`;
- **2 school:** `GRADES`, `K7Q04R_R`;
- **1 functional status:** `MEMORYCOND`.

Two variables are in the strict core at every k: `DiffCare_23` and `bother_23`, both items of the parental
aggravation scale. Some core variables are a raw item together with its derived version (`K8Q21` / `ShareIdeas_23`,
`K8Q34` / `angry_23`), so the core contains about 15 distinct pieces of information.

**Figure 6.** NSCH domains of the stable variable set (k = 50).

*Implication.* The robust signal for flourishing is the **parent–child relationship and parenting stress**, together
with the child's **emotional and behavioural problems** and **school functioning**. For the agency, the core variables
are the part of any short list that can be trusted to stay the same on new data. If a single fixed list is needed, the
MI or RF ranking is the most reproducible; L1-LR's list is slightly more accurate at k = 10–25 but changes more between
samples.

---

## Slides (Person C, ~5)

1. **Pipeline:** Figure 1, with the message "selection inside every training fold, same 5 folds for everyone".
2. **Feature-selection methods:** MI (filter), L1-LR (embedded), RF importance (tree-based); k = 10, 25, 50, 100;
   132 candidates.
3. **RQ1 – classification:** Figure 2 with one line: "25 L1-LR variables (19 %) keep 99–100 % of the full-set F1 and
   AUC; 10 variables keep 94–98 % of the AUC".
4. **RQ1 – clustering:** Figure 3. Reduced sets keep the cluster structure, and MI sets sharpen it; add the caveat on
   dimensionality.
5. **E1 – stability:** Figure 4, the Figure 5 heatmap and the 16-variable core (parenting stress, parent–child
   communication, emotional and behavioural problems, school). Message: "MI and RF lists are reproducible, Lasso lists
   less so; techniques agree on a family and mental-health core".
