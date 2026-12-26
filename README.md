# CENG 464 Term Project — Person D (Unsupervised Clustering, Child Risk Profiles & Literature)

This standalone branch (`Project-D`) contains the **cleaned-up, up-to-date Person D deliverables** for the CENG 464 NSCH 2023 Child Flourishing project, aligned with Person A's clean datasets (`nsch_strict_clean.csv`, `nsch_full_clean.csv`), fixed 5-fold splits (`SEED = 42`), and the 4-selector RQ1 feature sets (`feature_sets_strict.json`, `feature_sets_full.json`).

## What Was Cleaned Up & Upgraded vs. Earlier `full`-Only Clustering

1. **Added the primary `strict` dataset (N = 32,934, 132 active predictors):** Earlier clustering ran only on the 1,978-row `full` ASD/CSHCN subcohort. Adding `strict` uncovers three clinically interpretable risk tiers spanning a **62.3 percentage-point post hoc flourishing gradient** (`8.8% → 37.5% → 71.1%`, Silhouette up to `0.3576` with PCA).
2. **Upgraded to 4 diverse clustering families + PCA (85% variance):** K-Means, Agglomerative Hierarchical (Ward linkage; full-N on `full`, `n = 6,000` unsupervised subsample on `strict`), Gaussian Mixture Models (`float64`, `reg_covar=1e-3` to prevent covariance collapse), and **BIRCH** (scalable hierarchical CF-tree running natively on all 32,934 rows in 9.2 s).
3. **Resolved earlier methodological issues:**
   - Uses exact deduplicated predictors from Person A (eliminating duplicate-column distance overweighting such as redundant `INSTYPE`/`instype_23` twins and guaranteeing zero target/proxy leakage).
   - Evaluates unified full-cohort cluster profiles rather than averaging unaligned raw fold cluster labels (`0`/`1` label swaps).
   - Evaluates RQ1 reduced-set clustering across **all 4 selectors** (`MI`, `L1-LR`, `RF`, `LGBM`) × 4 sizes (`k ∈ {10, 25, 50, 100}`) with zero missing features (`MI/100` clean).
   - Explicitly documents that `flourishing_all4` is strictly withheld during all clustering steps, and notes transparently that RQ1 reduced-set clustering operates on target-guided feature subsets.

## Folder Contents

| Path | Description |
|---|---|
| `data/processed/` | Shared inputs required to run clustering standalone (`nsch_{strict,full}_clean.csv`, `folds_{strict,full}.csv`, `feature_sets_{strict,full}.json`). |
| `scripts/preprocess.py` | Shared leak-free preprocessing utilities (imported by `04_clustering.py`). |
| `scripts/04_clustering.py` | Complete Person D clustering pipeline: Hopkins tendency, `k = 2..8` Elbow/Silhouette/DB selection, 4 algorithms + PCA (85%), cluster profiling, post hoc flourishing / ARI / NMI evaluation, and RQ1 reduced-set clustering on both datasets. |
| `tables/` | 7 CSV outputs: `cluster_k_selection.csv`, `cluster_results_{strict,full}.csv`, `cluster_profiles_{strict,full}.csv`, `cluster_rq1_{strict,full}.csv`. |
| `figures/` | 5 publication-ready 300-dpi PNGs: `fig_12_clustering_k_selection.png` through `fig_16_rq1_clustering_vs_k.png`. |
| `report/Person_D_Literature_and_Clustering.md` | Standalone draft of **Section 2 (Literature Review + References)**, **Section 3.4 (Clustering Method)**, **Section 5.3 (Analysis – Clustering & RQ1 Clustering)**, and Person D AI usage notes. |
| `slides/Person_D_Presentation.pptx` | Standalone 5-slide presentation deck with speaker notes for Person D's portion. |

## Reproducing Person D Outputs

From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install -r requirements.txt

python scripts/04_clustering.py
```
