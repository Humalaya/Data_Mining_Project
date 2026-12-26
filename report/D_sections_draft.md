# Person D – report sections (draft)

Temporary labels (D-Fig…, D-Tab…) are renumbered when the report is merged.
Code: `scripts/04_clustering.py`. Tables: `tables/D_*.csv`, `tables/cluster_results.csv`. Figures: `figures/D_*.png`.

---

## 2. Literature (draft – 10 sources)

**Child flourishing and the NSCH.** The National Survey of Children's Health (NSCH) is an annual, parent-reported
survey of US children aged 0–17, run by the US Census Bureau for the Maternal and Child Health Bureau; its data and
derived indicators are distributed by the Child and Adolescent Health Measurement Initiative [3]. Flourishing is
measured with age-specific items: curiosity, resilience (persistence), self-regulation and, for school-age children,
interest in learning. Using the 2016–2017 NSCH, Bethell, Gombojav and Whitaker [2] found that only about four in ten
school-age children were flourishing and that flourishing rose steadily with family resilience and connection, even
among children with adverse childhood experiences. Their work points to family functioning, parent–child connection and
health conditions as the main correlates, which gives us a domain-level expectation for the variables a
data-driven selection should find. The dataset used in this project, NSCH-Flourishing-ML [1], is a curated,
machine-learning-ready extract of the 2023 NSCH with a binary flourishing target built from four items. It is
restricted to children aged 6–17 with valid answers on all four items (32,934 children). The authors selected
150 predictors with mutual information and cross-validated subset sizes, and their baseline logistic regression and
random forest models reach moderate accuracy. We use their strict extract.

**Feature selection.** Guyon and Elisseeff [4] distinguish filter, wrapper and embedded methods. We use one filter
method (mutual information), one embedded method (the L1 penalty, or lasso, of Tibshirani [5]) and one tree-based
importance (random forests, Breiman [6]). Strobl et al. [7] showed that impurity-based random forest importance is
biased towards variables with many categories or continuous values, which matters when we interpret the RF ranking.
Kalousis, Prados and Hilario [8] argued that a feature-selection method should also be judged by its stability, i.e.
how much the selected set changes when the training data change, and used set-overlap measures such as the Jaccard
index. This is the basis of our extension E1.

**Clustering and its evaluation.** We use K-Means, agglomerative clustering with Ward's minimum-variance criterion [9]
and Gaussian mixture models. Without labels, a partition is evaluated by internal indices. The Silhouette
coefficient [10] compares each point's distance to its own cluster with its distance to the nearest other cluster.
The Davies–Bouldin index [11] is the average worst-case ratio of within-cluster scatter to between-cluster separation.
Agreement with the flourishing label is measured afterwards only, with the adjusted Rand index and normalised mutual
information.

**References (draft; D collects all references in one style)**

1. Arcos-Argudo, M., Bojorque, R., Pesántez, F., Nieto-Andrade, K., et al. (2026). NSCH-Flourishing-ML: A curated
   dataset and reproducible pipeline for machine learning analysis of child flourishing. *Data*, 11(5), 103.
   https://doi.org/10.3390/data11050103
2. Bethell, C. D., Gombojav, N., & Whitaker, R. C. (2019). Family resilience and connection promote flourishing among
   US children, even amid adversity. *Health Affairs*, 38(5), 729–737. https://doi.org/10.1377/hlthaff.2018.05425
3. Child and Adolescent Health Measurement Initiative (CAHMI). *2023 National Survey of Children's Health* (data and
   codebook). Data Resource Center for Child and Adolescent Health. https://www.childhealthdata.org
4. Guyon, I., & Elisseeff, A. (2003). An introduction to variable and feature selection. *Journal of Machine Learning
   Research*, 3, 1157–1182.
5. Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society:
   Series B*, 58(1), 267–288.
6. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
7. Strobl, C., Boulesteix, A.-L., Zeileis, A., & Hothorn, T. (2007). Bias in random forest variable importance
   measures: Illustrations, sources and a solution. *BMC Bioinformatics*, 8, 25.
8. Kalousis, A., Prados, J., & Hilario, M. (2007). Stability of feature selection algorithms: A study on
   high-dimensional spaces. *Knowledge and Information Systems*, 12(1), 95–116. https://doi.org/10.1007/s10115-006-0040-8
9. Ward, J. H. (1963). Hierarchical grouping to optimize an objective function. *Journal of the American Statistical
   Association*, 58(301), 236–244.
10. Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis.
    *Journal of Computational and Applied Mathematics*, 20, 53–65.
11. Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure. *IEEE Transactions on Pattern Analysis and
    Machine Intelligence*, PAMI-1(2), 224–227.

(GPS metric for B: De Diego, I. M., Redondo, A. R., Fernández, R. R., Navarro, J., & Moguerza, J. M. (2022). General
Performance Score for classification problems. *Applied Intelligence*, 52(10), 12049–12063.
https://doi.org/10.1007/s10489-021-03041-7)

---

## 3.x Method – Clustering

The 132 variables of the full set are imputed (median for numeric, mode for categorical variables) and standardised.
The flourishing label is not used to fit the clusters. Agglomerative clustering needs memory that grows with the square
of the number of rows, so all clustering is done on one random sample of **8,000 children** (`random_state = 42`;
flourishing rate 56.9 % vs. 57.7 % in all 32,934). The plan allows sampling for large data.

Three algorithms are compared:
- K-Means (10 initialisations);
- agglomerative clustering with Ward linkage;
- a Gaussian mixture model with diagonal covariance.

For k = 2 … 8 we plot the K-Means inertia (elbow) and the Silhouette coefficient of each algorithm, and choose k by
the highest Silhouette. Internal metrics: Silhouette, Davies–Bouldin and Calinski–Harabasz. After clustering, we report
the flourishing rate of each cluster, and the adjusted Rand index (ARI) and normalised mutual information (NMI) between
the clusters and the label.

For RQ1, the clustering is repeated with every reduced set of Person C. For each fold, the clustering uses that fold's
training rows within the sample (about 6,400 children) and the variables selected on that fold, at the same number of
clusters as the full set.

---

## 4.x Analysis – Clustering

**Number of clusters.** For all three algorithms the Silhouette is highest at k = 2 (Agglomerative 0.335,
K-Means 0.333, GMM 0.250). It falls to 0.15–0.24 at k = 3 and below 0.10 from k = 7 on (D-Fig1). We therefore use k = 2
for all three algorithms.

**Figure D-Fig1.** Elbow (K-Means inertia) and Silhouette by number of clusters (`figures/D_k_selection.png`).

**Table D-Tab1.** Internal and external metrics of the final clusterings (8,000-child sample, full set).

| Algorithm | k | Cluster sizes | Silhouette ↑ | Davies–Bouldin ↓ | Calinski–Harabasz ↑ | ARI | NMI |
|---|---|---|---|---|---|---|---|
| K-Means | 2 | 6121 / 1879 | 0.333 | **1.84** | **2056** | **0.183** | **0.155** |
| Agglomerative (Ward) | 2 | 6497 / 1503 | **0.335** | 1.88 | 1731 | 0.135 | 0.124 |
| GMM (diagonal) | 2 | 5277 / 2723 | 0.250 | 2.15 | 1629 | 0.160 | 0.111 |

K-Means and Agglomerative find similar partitions (ARI 0.68 between their labels). The GMM puts more children in the
smaller cluster (ARI 0.58 with K-Means, 0.46 with Agglomerative). The Silhouette of about 0.33 shows a moderate
structure.

**Cluster profiles.** D-Fig3 shows the standardised cluster means of the 20 variables whose means differ most between
the two Agglomerative clusters (the algorithm with the best Silhouette). Almost all of them describe health conditions
and special health-care needs: the number of conditions (`CondCnt_23`), medical risks (`MedRiskct_23`) and CSHCN
criteria (`qualnum4_23`), ADHD (`K2Q31A`, `ADHDSev_23`, `ADHDMed_23`), mental-health needs (`mhneeds_23`,
`mhealth_23`), emotional or behavioural problems (`SC_K2Q22`, `MEDB10ScrQ5_23`) and difficulty concentrating or
remembering (`MEMORYCOND`). In the smaller cluster (n = 1503):
- 95 % of children have special health-care needs (vs. 16 % in the larger cluster);
- 69 % have been told they have ADHD (vs. 4 %);
- 72 % screen positive for an emotional or behavioural problem (vs. 6 %);
- 57 % have difficulty concentrating or remembering (vs. 3 %);
- on average they have 3.9 health conditions (vs. 0.6).

The smaller cluster is therefore a profile of **children with complex, mainly mental-health and behavioural,
special health-care needs**. The larger cluster contains children with few or no conditions.

**Figure D-Fig3.** Cluster profile heatmap, Agglomerative k = 2, top-20 variables
(`figures/D_cluster_profiles_heatmap.png`). Most indicators are coded 1 = yes, 2 = no, so a negative standardised mean
means "more often yes".

**Flourishing by cluster (post hoc).** The flourishing rate is very different between the clusters (D-Fig2):

| Algorithm | Large cluster | Small cluster |
|---|---|---|
| K-Means | 68.7 % | 18.6 % |
| Agglomerative | 65.8 % | 18.4 % |
| GMM | 70.5 % | 30.6 % |

The overall rate is 56.9 %. The clusters were found without the label, so this shows that the main structure in the
data is strongly related to flourishing (ARI 0.14–0.18, NMI 0.11–0.16). With K-Means and Agglomerative, children in the
special-needs cluster are about 3.5 times less likely to be flourishing (GMM: 2.3 times).

**Figure D-Fig2.** Flourishing rate by cluster for each algorithm; bar labels give cluster size, the dashed line is the
overall rate (`figures/D_flourishing_by_cluster.png`).

**Implication.** For an agency, the special-health-care-needs cluster is a natural target group: it is about one fifth
of children, and fewer than one in five of them are flourishing. However, the clusters do not separate flourishing
children perfectly. Many non-flourishing children are in the large cluster, because it contains most of the children.

### RQ1 – clustering with the reduced sets

**Table D-Tab2.** Silhouette (mean over 5 folds, training rows of the sample, k = 2) by algorithm, technique and set
size. The full set gives 0.333 (K-Means), 0.245 (Agglomerative) and 0.249 (GMM). Full table with Davies–Bouldin,
Calinski–Harabasz, ARI and NMI: `tables/D_cluster_results_summary.csv`; per fold: `tables/cluster_results.csv`.

| Algorithm | Technique | k = 10 | 25 | 50 | 100 |
|---|---|---|---|---|---|
| K-Means | MI | 0.457 | 0.457 | 0.420 | 0.365 |
| | L1-LR | 0.331 | 0.305 | 0.287 | 0.319 |
| | RF | 0.328 | 0.273 | 0.285 | 0.284 |
| Agglomerative | MI | 0.407 | 0.464 | 0.406 | 0.299 |
| | L1-LR | 0.352 | 0.289 | 0.294 | 0.288 |
| | RF | 0.336 | 0.228 | 0.296 | 0.258 |
| GMM | MI | 0.331 | 0.420 | 0.347 | 0.279 |
| | L1-LR | 0.321 | 0.268 | 0.218 | 0.247 |
| | RF | 0.251 | 0.267 | 0.255 | 0.221 |

The results by technique:
- **MI sets:** all three algorithms give clearly better-separated clusters than with the full set (Silhouette
  0.28–0.46, Davies–Bouldin 1.01–1.92 vs. 1.84–2.15).
- **L1-LR and RF sets:** the Silhouette stays close to the full set (0.22–0.35).

The agreement with flourishing does not get worse with fewer variables: the ARI of the reduced sets is 0.12–0.24, vs.
0.13–0.18 for the full set. A reduced set of 25–50 variables therefore keeps the cluster structure and its link to
flourishing. As in C's analysis, part of the higher Silhouette of small sets is a dimensionality effect.

**Figure D-Fig4.** Silhouette and Davies–Bouldin vs. number of selected variables, per algorithm; the dashed line is
the full set (`figures/D_rq1_clustering_vs_k.png`).

---

## Slides (Person D, ~5)

1. Clustering setup: 3 algorithms, standardised data, 8,000-child sample, label used only afterwards; k selection
   (D-Fig1).
2. Metric table (D-Tab1): k = 2, Silhouette ≈ 0.33, K-Means and Agglomerative agree.
3. Cluster profiles (D-Fig3): a special-health-care-needs / ADHD / mental-health cluster (≈ 20 %).
4. Flourishing rate by cluster (D-Fig2): about 67 % vs. 18 %.
5. RQ1 clustering: reduced sets vs. full set (D-Fig4); MI sets sharpen the clusters, link to flourishing kept.
