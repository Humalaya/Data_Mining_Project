# CENG 464 Term Project — Unified Multi-Contributor Pipeline (A + B + C + D)

End-to-end, leak-free Data Mining analytical prototype predicting child flourishing (`flourishing_all4`) on the 2023 National Survey of Children's Health (NSCH) across **Core Research Question 1 (RQ1)** and **Extension E1 (Jaccard Selection Stability)**.

This branch (`CENG464_full_project`) integrates all four team members' harmonized scripts on a single shared interface (`SEED = 42`, fixed 5-fold stratified CV, identical 132 active unique predictors on `strict`, plus companion `full` cohort audit & clustering):

| Role | Scripts | Key Outputs |
|---|---|---|
| **Person A** (Data, Leakage & Preprocessing) | `scripts/preprocess.py`, `scripts/01a_deep_audit.py`, `scripts/01_eda_and_preprocessing.py` | `data/processed/nsch_{strict,full}_clean.csv`, `folds_{strict,full}.csv`, `Data.xlsx`, `tables/{strict,full}_*.csv`, `tables/part1_preprocessing_ablation.csv`, `figures/fig_01`–`fig_04` |
| **Person C** (Feature Selection, RQ1 & E1) | `scripts/02_feature_selection.py`, `scripts/05_extension.py` | `data/processed/feature_sets_strict.json` (4 selectors: `MI`, `L1-LR`, `RF`, `LGBM`), `tables/C_*.csv`, `figures/C_fig1_pipeline.png`, `figures/C_rq1_*.png`, `figures/C_E1_*.png` |
| **Person B** (Classification & Audit) | `scripts/B_strict.py`, `scripts/audit.py`, `scripts/roc_check.py`, `scripts/B_figures.py` | `tables/rerun_folds.csv`, `rerun_results.csv`, `Mac_full.csv`, `B_RQ1_strict_3models.csv`, `confusion_counts.csv`, `roc_check.csv`, `figures/B_*.png` |
| **Person D** (Unsupervised Clustering) | `scripts/04_clustering.py` | `tables/cluster_*.csv`, `figures/fig_12`–`fig_16` |

## Reproduction Steps

### 1. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Pipeline in Dependency Order
```bash
# Person A — Deep audit, cleaning, fixed 5-fold CV splits, ablation & Data.xlsx
python scripts/01a_deep_audit.py
python scripts/01_eda_and_preprocessing.py

# Person C — Fold-internal 4-selector feature selection (MI, L1-LR, RF, LGBM) & RQ1 curves
python scripts/02_feature_selection.py

# Person B — 10-model benchmark, RQ1 sweep, audit verification, ROC curves & figures
python scripts/B_strict.py --all
python scripts/audit.py
python scripts/roc_check.py
python scripts/B_figures.py

# Person D — Unsupervised clustering (K-Means, Ward, GMM, BIRCH + PCA) & RQ1 clustering
python scripts/04_clustering.py

# Person C — Extension E1 Jaccard stability & core predictor domain analysis
python scripts/05_extension.py
```

## Deliverables
- **Report:** `report/PLACEHOLDER - CENG464 Project - Report.{docx,pdf}` (partitioned & merged from A, B, C, and D's harmonized sections and figures)
- **Presentation:** `slides/PLACEHOLDER - CENG464 Project - Presentation.pptx` (22 unified non-overlapping slides with speaker notes)
- **Data Workbook:** `data/processed/Data.xlsx` (8 sheets: Overview, Data Dictionaries, Exclusion Tables, Preprocessing Ablation, Clean Datasets)
- **WebOnline Submission Package:** `submission/PLACEHOLDER - CENG464-Course Project/` and `.zip`
