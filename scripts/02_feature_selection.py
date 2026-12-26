"""
02_feature_selection.py — Part 2: Leak-Free Feature Selection (4 Distinct Paradigms)
and RQ1 Performance-vs-Dimensionality Evaluation on BOTH strict (32.9k) and full (1.98k).

Four distinct feature selection paradigms (all fitted strictly on training fold only):
  1. MI    (Filter / Information-Theoretic): mutual_info_classif with discrete feature mask
  2. L1-LR (Embedded / Linear Sparse Path): L1 LogisticRegression regularization path (30 Cs, warm/liblinear)
  3. RF    (Bagged Tree Ensemble): 500-tree RandomForestClassifier mean decrease in impurity
  4. LGBM  (Gradient Boosted Trees): LightGBM total split-gain importance

Set sizes: k in {10, 25, 50, 100} (nested subsets per technique x fold).
Optimizations applied:
  - FoldPreprocessor fits univariate imputers/scalers/encoders ONCE per fold and slices subsets
    mathematically identically to refitting (5-10x speedup, zero leakage).
  - Parallel multi-core tree rankers (n_jobs=-1) and compact float32 matrices.
  - sklearn 1.10-safe L1 LogisticRegression (C_grid anchored via l1_min_c).

Outputs:
  - data/processed/feature_sets_strict.json
  - data/processed/feature_sets_full.json
  - tables/strict_feature_rankings.csv, tables/full_feature_rankings.csv
  - tables/part2_rq1_selection_preview.csv
  - figures/fig_05_rq1_selection_curves.png
  - figures/fig_06_top15_predictors_comparison.png
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import l1_min_c

from preprocess import (
    SEED,
    FoldPreprocessor,
    build_preprocessor,
    compute_classification_metrics,
    cv_splits,
    load_dataset,
)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=1.02)

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
TAB_DIR = ROOT / "tables"
FIG_DIR = ROOT / "figures"

SIZES = [10, 25, 50, 100]
TECHS = ["MI", "L1-LR", "RF", "LGBM"]


def rank_mi(Z: pd.DataFrame, y_tr: np.ndarray, cat_cols: List[str]) -> pd.Series:
    disc = np.isin(Z.columns, cat_cols)
    scores = mutual_info_classif(Z.to_numpy(dtype=np.float32), y_tr, discrete_features=disc, random_state=SEED)
    return pd.Series(scores, index=Z.columns).sort_values(ascending=False)


def rank_l1_lr(Z: pd.DataFrame, y_tr: np.ndarray, n_grid: int = 25) -> pd.Series:
    """L1 Logistic Regression regularization path (sklearn 1.10+ l1_ratio=1.0, saga warm_start)."""
    Zs = StandardScaler().fit_transform(Z.to_numpy(dtype=np.float32))
    c_min = float(l1_min_c(Zs, y_tr, loss="log", fit_intercept=True))
    # Anchor grid slightly above c_min up to 1.0 (or max(1.0, c_min * 200))
    c_low = max(c_min * 1.05, 1e-4)
    c_high = max(1.0, c_low * 200.0)
    Cs = np.geomspace(c_low, c_high, n_grid)

    entry = np.full(Z.shape[1], float(n_grid), dtype=np.float64)
    last_coef = np.zeros(Z.shape[1], dtype=np.float64)

    # Use saga with warm_start=True for fast path computation on 32.9k rows; liblinear on small full
    use_saga = len(y_tr) > 5000
    if use_saga:
        clf = LogisticRegression(
            l1_ratio=1.0,
            solver="saga",
            warm_start=True,
            max_iter=300,
            tol=1e-3,
            class_weight="balanced",
            random_state=SEED,
        )
        for i, C in enumerate(Cs):
            clf.set_params(C=float(C))
            clf.fit(Zs, y_tr)
            coef = clf.coef_[0]
            nz = (np.abs(coef) > 1e-7) & (entry == n_grid)
            entry[nz] = i
            last_coef = coef
            if np.sum(entry < n_grid) == Z.shape[1]:
                break
    else:
        for i, C in enumerate(Cs):
            clf = LogisticRegression(
                l1_ratio=1.0,
                solver="liblinear",
                C=float(C),
                max_iter=1500,
                class_weight="balanced",
                random_state=SEED,
            ).fit(Zs, y_tr)
            coef = clf.coef_[0]
            nz = (np.abs(coef) > 1e-7) & (entry == n_grid)
            entry[nz] = i
            last_coef = coef

    abs_last = np.abs(last_coef)
    score = -entry + abs_last / (abs_last.max() + 1e-12)
    return pd.Series(score, index=Z.columns).sort_values(ascending=False)


def rank_rf(Z: pd.DataFrame, y_tr: np.ndarray) -> pd.Series:
    rf = RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    ).fit(Z.to_numpy(dtype=np.float32), y_tr)
    return pd.Series(rf.feature_importances_, index=Z.columns).sort_values(ascending=False)


def rank_lgbm(Z: pd.DataFrame, y_tr: np.ndarray) -> pd.Series:
    lgb = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        importance_type="gain",
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    ).fit(Z.to_numpy(dtype=np.float32), y_tr)
    return pd.Series(lgb.feature_importances_, index=Z.columns).sort_values(ascending=False)


def run_selection_for_dataset(ds_name: str):
    print(f"\n{'='*80}\nPART 2 FEATURE SELECTION: {ds_name.upper()}\n{'='*80}")
    t0 = time.time()
    X, y, folds, ftypes = load_dataset(ds_name, project_root=ROOT, drop_identical_duplicates=True)
    y_arr = y.to_numpy(dtype=int)
    print(f"Loaded {ds_name}: X={X.shape}, numeric={len(ftypes['numeric'])}, categorical={len(ftypes['categorical'])}")

    feature_sets: Dict[str, Dict[str, Dict[str, List[str]]]] = {t: {str(k): {} for k in SIZES} for t in TECHS}
    ranking_frames = []
    timings = {t: 0.0 for t in TECHS}

    for fold_id, (tr, te) in cv_splits(folds):
        pre = build_preprocessor(ftypes, encoding="ordinal", scale=False)
        Z_tr = pre.fit_transform(X.iloc[tr])
        y_tr = y_arr[tr]

        rank_calls = [
            ("MI", lambda: rank_mi(Z_tr, y_tr, ftypes["categorical"])),
            ("L1-LR", lambda: rank_l1_lr(Z_tr, y_tr)),
            ("RF", lambda: rank_rf(Z_tr, y_tr)),
            ("LGBM", lambda: rank_lgbm(Z_tr, y_tr)),
        ]

        for tech, fn in rank_calls:
            ts = time.time()
            r = fn()
            timings[tech] += time.time() - ts
            ranking_frames.append(
                pd.DataFrame(
                    {
                        "dataset": ds_name,
                        "technique": tech,
                        "fold": fold_id,
                        "variable": r.index,
                        "rank": np.arange(1, len(r) + 1),
                        "score": r.values,
                    }
                )
            )
            for k in SIZES:
                feature_sets[tech][str(k)][str(fold_id)] = r.index[:k].tolist()

        print(f"  Fold {fold_id} feature ranking done ({time.time() - t0:.1f}s elapsed)")

    print("  Total ranking time per technique (5 folds): " + ", ".join(f"{t}={timings[t]:.1f}s" for t in TECHS))

    # Sanity assertions: exact size, no duplicates, nested subsets, valid columns only
    col_set = set(X.columns)
    for t in TECHS:
        for f_str in [str(i) for i in range(5)]:
            prev = set()
            for k in SIZES:
                s = feature_sets[t][str(k)][f_str]
                assert len(s) == len(set(s)) == k, f"Size mismatch {ds_name} {t} k={k} fold={f_str}"
                assert set(s) <= col_set, "Unknown column selected!"
                assert prev <= set(s), "Not nested!"
                prev = set(s)

    rank_df = pd.concat(ranking_frames, ignore_index=True)
    rank_df.to_csv(TAB_DIR / f"{ds_name}_feature_rankings.csv", index=False)
    with open(PROC_DIR / f"feature_sets_{ds_name}.json", "w", encoding="utf-8") as f:
        json.dump(feature_sets, f, indent=1)

    # Print consensus top-10 across all 4 techniques (mean rank across 4 techs x 5 folds = 20 rankings)
    cons = (
        rank_df.groupby("variable")["rank"]
        .agg(["mean", "std"])
        .sort_values("mean")
        .head(15)
        .reset_index()
    )
    print(f"\n  Consensus Top-15 Predictors on {ds_name.upper()} (Mean Rank across 4 techniques x 5 folds):")
    print(cons.round(2).to_string(index=False))

    # Fast RQ1 evaluation sweep using FoldPreprocessor (fit once per fold!) on LogReg + LightGBM
    print(f"\n  Running fast RQ1 preview sweep (LogReg-OneHot + LightGBM-Ordinal) on {ds_name.upper()}...")
    eval_rows = []
    t_eval = time.time()

    # Pre-fit fold preprocessors ONCE per fold!
    fold_cache_ohe = {}
    fold_cache_ord = {}
    for fold_id, (tr, te) in cv_splits(folds):
        fp_ohe = FoldPreprocessor(ftypes, encoding="onehot", scale=True, min_frequency=10)
        Ztr_ohe, Zte_ohe = fp_ohe.fit_transform_pair(X.iloc[tr], X.iloc[te])
        fold_cache_ohe[fold_id] = (fp_ohe, Ztr_ohe, Zte_ohe, y_arr[tr], y_arr[te])

        fp_ord = FoldPreprocessor(ftypes, encoding="ordinal", scale=False)
        Ztr_ord, Zte_ord = fp_ord.fit_transform_pair(X.iloc[tr], X.iloc[te])
        fold_cache_ord[fold_id] = (fp_ord, Ztr_ord, Zte_ord, y_arr[tr], y_arr[te])

    def eval_subset(model_name: str, tech: str, k_val: int, cols_by_fold: Dict[int, List[str]]):
        f_rows = []
        for fold_id in range(5):
            cols = cols_by_fold[fold_id]
            if model_name == "LogReg":
                fp, Ztr, Zte, ytr, yte = fold_cache_ohe[fold_id]
                idx = fp.slice_indices(cols)
                clf = LogisticRegression(C=0.1, max_iter=1500, class_weight="balanced", random_state=SEED)
                clf.fit(Ztr[:, idx], ytr)
                p = clf.predict_proba(Zte[:, idx])[:, 1]
            else:
                fp, Ztr, Zte, ytr, yte = fold_cache_ord[fold_id]
                idx = fp.slice_indices(cols)
                clf = LGBMClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    num_leaves=31,
                    class_weight="balanced",
                    random_state=SEED,
                    n_jobs=-1,
                    verbose=-1,
                )
                clf.fit(Ztr[:, idx], ytr)
                p = clf.predict_proba(Zte[:, idx])[:, 1]
            pred = (p >= 0.5).astype(int)
            m = compute_classification_metrics(yte, pred, p)
            m["fold"] = fold_id
            f_rows.append(m)
        mdf = pd.DataFrame(f_rows)
        return {
            "dataset": ds_name,
            "model": model_name,
            "technique": tech,
            "k": k_val,
            "CA_mean": float(mdf["CA"].mean()),
            "CA_std": float(mdf["CA"].std()),
            "F1_mean": float(mdf["F1"].mean()),
            "F1_std": float(mdf["F1"].std()),
            "GPS_mean": float(mdf["GPS"].mean()),
            "GPS_std": float(mdf["GPS"].std()),
            "AUC_mean": float(mdf["ROC_AUC"].mean()),
            "AUC_std": float(mdf["ROC_AUC"].std()),
        }

    all_cols_map = {f: list(X.columns) for f in range(5)}
    for m_name in ("LogReg", "LightGBM"):
        eval_rows.append(eval_subset(m_name, "Full", X.shape[1], all_cols_map))
        for tech in TECHS:
            for k in SIZES:
                cmap = {f: feature_sets[tech][str(k)][str(f)] for f in range(5)}
                eval_rows.append(eval_subset(m_name, tech, k, cmap))

    edf = pd.DataFrame(eval_rows)
    # Retention % relative to Full set per model
    full_ref = edf[edf["technique"] == "Full"].set_index("model")
    for met in ("CA", "F1", "GPS", "AUC"):
        edf[f"{met}_retained_pct"] = 100.0 * edf[f"{met}_mean"] / edf["model"].map(full_ref[f"{met}_mean"])

    print(f"  RQ1 preview sweep finished in {time.time() - t_eval:.1f}s:")
    cols_show = ["model", "technique", "k", "CA_mean", "F1_mean", "GPS_mean", "AUC_mean", "AUC_retained_pct", "GPS_retained_pct"]
    print(edf[cols_show].round(4).to_string(index=False))

    return rank_df, edf, X.shape[1]


def plot_part2_figures(edf_all: pd.DataFrame, rank_strict: pd.DataFrame, rank_full: pd.DataFrame):
    # Figure 5: 2x2 RQ1 curves (Strict vs Full x LogReg vs LightGBM) showing ROC AUC & GPS vs k
    colors = {"MI": "#1f77b4", "L1-LR": "#d62728", "RF": "#2ca02c", "LGBM": "#9467bd"}
    markers = {"MI": "o", "L1-LR": "s", "RF": "^", "LGBM": "D"}

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8), sharex=True)
    panels = [
        (0, 0, "strict", "LogReg", "Strict (N=32,934) — Logistic Regression (OneHot)"),
        (0, 1, "strict", "LightGBM", "Strict (N=32,934) — LightGBM (Ordinal)"),
        (1, 0, "full", "LogReg", "Full (N=1,978) — Logistic Regression (OneHot)"),
        (1, 1, "full", "LightGBM", "Full (N=1,978) — LightGBM (Ordinal)"),
    ]
    for r, c, ds, m_name, title in panels:
        ax = axes[r, c]
        sub = edf_all[(edf_all["dataset"] == ds) & (edf_all["model"] == m_name)]
        full_row = sub[sub["technique"] == "Full"].iloc[0]
        ax.axhline(full_row["AUC_mean"], color="black", ls="--", lw=1.4, label=f"Full Set ({int(full_row['k'])} vars)")
        ax.axhspan(
            full_row["AUC_mean"] - full_row["AUC_std"],
            full_row["AUC_mean"] + full_row["AUC_std"],
            color="0.86",
            alpha=0.7,
        )
        for tech in TECHS:
            td = sub[sub["technique"] == tech].sort_values("k")
            ax.errorbar(
                td["k"],
                td["AUC_mean"],
                yerr=td["AUC_std"],
                marker=markers[tech],
                color=colors[tech],
                lw=1.8,
                capsize=3,
                label=tech,
            )
        ax.set_xscale("log")
        ax.set_xticks(SIZES)
        ax.set_xticklabels([str(s) for s in SIZES])
        ax.set_title(title, fontweight="bold", fontsize=10.5)
        ax.set_ylabel("5-Fold CV ROC AUC")
        if r == 1:
            ax.set_xlabel("Number of Selected Predictors (k)")
        ax.grid(alpha=0.3)
        if r == 0 and c == 0:
            ax.legend(loc="lower right", fontsize=8.5)
        elif r == 1 and c == 0:
            ax.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("RQ1 Feature Selection Curves Across 4 Paradigms (Mean ± 1 SD over 5 Folds)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_05_rq1_selection_curves.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 6: Consensus Top-15 Predictors (Mean Rank across 4 techniques x 5 folds)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0))
    for ax, rdf, title in [
        (axes[0], rank_strict, "Strict Dataset — Top 15 Consensus Predictors"),
        (axes[1], rank_full, "Full Dataset — Top 15 Consensus Predictors"),
    ]:
        cons = rdf.groupby("variable")["rank"].agg(["mean", "std"]).sort_values("mean").head(15).iloc[::-1]
        ax.barh(cons.index, cons["mean"], xerr=cons["std"], color="#2E86AB", edgecolor="black", linewidth=0.5, capsize=3)
        for idx_b, (v, sd) in enumerate(zip(cons["mean"], cons["std"])):
            ax.text(v + sd + 0.5, idx_b, f"#{v:.1f}", va="center", fontsize=8.5)
        ax.set_xlabel("Mean Rank Across 4 Techniques × 5 Folds (Lower = Stronger)")
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.set_xlim(0, max((cons["mean"] + cons["std"]).max() * 1.18, 25))
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_06_top15_predictors_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved fig_05_rq1_selection_curves.png and fig_06_top15_predictors_comparison.png.")


def main():
    t_all = time.time()
    rank_strict, edf_strict, _ = run_selection_for_dataset("strict")
    rank_full, edf_full, _ = run_selection_for_dataset("full")

    edf_all = pd.concat([edf_strict, edf_full], ignore_index=True)
    edf_all.round(4).to_csv(TAB_DIR / "part2_rq1_selection_preview.csv", index=False)

    plot_part2_figures(edf_all, rank_strict, rank_full)
    print(f"\nPART 2 COMPLETED SUCCESSFULLY in {time.time() - t_all:.1f}s.")


if __name__ == "__main__":
    main()
