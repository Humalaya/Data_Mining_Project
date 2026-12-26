# CENG 464 — Reproducibility Guide (NSCH 2023 Child Flourishing)

All experiments are deterministic (`SEED = 42`) and run end-to-end in Python 3.12 on both NSCH 2023 releases (`strict`: 32,934 rows × 155 cols; `full`: 1,978 rows × 811 cols).

## 1. Environment Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

## 2. Required Input Files

Place the original course files in these paths relative to the project root before running:

```text
data/raw/nsch_2023_ml_ready_strict.csv
data/raw/nsch_2023_ml_ready_full.csv
docs/Complete Variable Names.pdf
```

All output directories (`data/processed/`, `tables/`, `figures/`) are created automatically.

## 3. Execution Order

Run the scripts from the project root directory in order:

| Step | Command | Purpose |
|---:|---|---|
| 1 | `python scripts/01_eda_and_preprocessing.py` | Cleans both datasets, removes mandatory/proximal/constant/hidden-proxy leakage, builds data dictionaries & exclusion tables, generates fixed 5-fold stratified `folds_*.csv`, runs 14-config preprocessing ablation, plots `fig_01`–`fig_04`, exports `data/processed/Data.xlsx` |
| 2 | `python scripts/02_feature_selection.py` | Leak-free feature selection inside each training fold across 4 paradigms (`MI`, `L1-LR`, `RF`, `LGBM`) for `k = 10, 25, 50, 100`; writes `feature_sets_*.json` & plots `fig_05`–`fig_06` |
| 3 | `python scripts/03_classification_benchmark.py` | 5-fold stratified CV classification benchmark (CA, F1, Precision, Recall, GPS, ROC AUC), 13-config hyperparameter tuning, RQ1 Top-5 subset sweep, TreeSHAP interpretability, plots `fig_07`–`fig_11` |
| 4 | `python scripts/04_clustering.py` | Strictly unsupervised clustering (target withheld): Hopkins statistic, `k = 2..8` sweep, 4 algorithms (`K-Means`, `Ward Agglomerative`, `GMM`, `BIRCH`) + PCA (85%), 3-cluster profiles, post hoc flourishing rates, RQ1 clustering, plots `fig_12`–`fig_16` |
| 5 | `python scripts/05_extension_e1_jaccard.py` | Extension E1: fold-to-fold & cross-technique Jaccard stability, 9-variable strict/stable core sets, 5-fold CV core validation, plots `fig_00` & `fig_17`–`fig_19` |
| 6 | `python scripts/05b_polish_fixes.py` | Generates the highest-CA (`Linear SVM`) confusion matrix (`fig_09a_cm_best_strict.png`) and refreshes `Data.xlsx` |
| 7 | `python scripts/06a_trim_to_10_classifiers.py` | Filters final benchmark tables & Top-5 ROC charts (`fig_07`, `fig_08a`, `fig_08b`) to the 10 distinct reported classifiers |

## 4. Supporting Scripts & Reproducibility Notes

- `scripts/preprocess.py` is the shared utility module imported by all pipeline scripts (special-code cleaning, leak-free `build_preprocessor` & `FoldPreprocessor`, fixed `cv_splits`, and `compute_gps`).
- `scripts/01a_deep_audit.py` is an optional read-only pre-audit script that prints raw dataset diagnostics (`ASDDrType_23` crosstabs, special codes, duplicate counts, and univariate AUC checks) without writing files.
- `flourishing_all4` is never modified or recomputed and is never passed to unsupervised clustering or PCA.
- All report tables trace directly to `tables/*.csv` and `data/processed/Data.xlsx`.
