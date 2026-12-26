"""
05_extension_e1_jaccard.py — Part 5: Extension E1 (Feature-Selection Stability via Jaccard Index,
Cross-Technique Agreement, Core Predictor Set Identification, Domain Mapping, and
Core-Set Predictive Validation) on BOTH strict (32.9k) and full (1.98k).

Strictly obeys the Extension Rule:
  Uses the exact same target (flourishing_all4), exact same 5-fold stratified splits,
  and exact same valid deduplicated feature sets (p=132 on strict, p=608 on full) as RQ1.

Outputs:
  - tables/e1_jaccard_across_folds.csv
  - tables/e1_jaccard_between_techniques.csv
  - tables/e1_core_set_strict.csv, tables/e1_core_set_full.csv
  - tables/e1_core_set_performance.csv
  - figures/fig_00_pipeline_flowchart.png
  - figures/fig_17_e1_jaccard_across_folds.png
  - figures/fig_18_e1_jaccard_between_techniques.png
  - figures/fig_19_e1_core_set_domains.png
"""

from __future__ import annotations

import json
import time
import warnings
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from preprocess import (
    SEED,
    FoldPreprocessor,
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
FOLDS = ["0", "1", "2", "3", "4"]


def jaccard(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    return float(len(sa & sb) / len(sa | sb)) if (sa | sb) else 0.0


def analyze_dataset_e1(ds_name: str):
    print(f"\n{'='*85}\nPART 5 EXTENSION E1 (JACCARD STABILITY): {ds_name.upper()}\n{'='*85}")
    fs = json.load(open(PROC_DIR / f"feature_sets_{ds_name}.json", encoding="utf-8"))
    dict_df = pd.read_csv(TAB_DIR / f"{ds_name}_data_dictionary.csv").set_index("variable")
    X, y, folds, ftypes = load_dataset(ds_name, project_root=ROOT, drop_identical_duplicates=True)
    y_arr = y.to_numpy(dtype=int)
    p = X.shape[1]
    print(f"Dataset={ds_name} | p={p} active predictors | 4 techniques x 5 folds = 20 sets per k")

    # 1. Across-fold stability (10 pairs per technique x size)
    fold_rows = []
    for t in TECHS:
        for k in SIZES:
            js = [jaccard(fs[t][str(k)][fa], fs[t][str(k)][fb]) for fa, fb in combinations(FOLDS, 2)]
            rand_j = k / (2 * p - k)
            fold_rows.append(
                {
                    "dataset": ds_name,
                    "technique": t,
                    "k": k,
                    "p_candidates": p,
                    "jaccard_mean": round(float(np.mean(js)), 4),
                    "jaccard_std": round(float(np.std(js)), 4),
                    "jaccard_min": round(float(np.min(js)), 4),
                    "jaccard_max": round(float(np.max(js)), 4),
                    "random_baseline": round(float(rand_j), 4),
                    "ratio_vs_random": round(float(np.mean(js) / rand_j), 2),
                }
            )
    fold_df = pd.DataFrame(fold_rows)
    print("\n  Mean Pairwise Jaccard Across 5 CV Folds:")
    print(fold_df.pivot(index="technique", columns="k", values="jaccard_mean").round(4).to_string())
    print("  Random baseline k/(2p-k): " + ", ".join(f"k={k}: {k/(2*p-k):.4f}" for k in SIZES))

    # 2. Between-technique agreement (6 pairs x 4 sizes, averaged over 5 folds)
    between_rows = []
    matrices: Dict[int, pd.DataFrame] = {}
    for k in SIZES:
        M = pd.DataFrame(1.0, index=TECHS, columns=TECHS)
        for ta, tb in combinations(TECHS, 2):
            js = [jaccard(fs[ta][str(k)][f], fs[tb][str(k)][f]) for f in FOLDS]
            M.loc[ta, tb] = M.loc[tb, ta] = float(np.mean(js))
            between_rows.append(
                {
                    "dataset": ds_name,
                    "k": k,
                    "pair": f"{ta} vs {tb}",
                    "jaccard_mean": round(float(np.mean(js)), 4),
                    "jaccard_std": round(float(np.std(js)), 4),
                }
            )
        matrices[k] = M
    between_df = pd.DataFrame(between_rows)
    print("\n  Mean Pairwise Jaccard Between Techniques (Over 5 Folds):")
    print(between_df.pivot(index="pair", columns="k", values="jaccard_mean").round(4).to_string())

    # 3. Strict Core (20/20 sets) & Stable Core (>= 80% = >= 16/20 sets) at every k
    n_sets = len(TECHS) * len(FOLDS)
    print(f"\n  Strict Core (selected in ALL {n_sets}/{n_sets} technique x fold sets):")
    strict_cores: Dict[int, List[str]] = {}
    for k in SIZES:
        inter = sorted(set.intersection(*[set(fs[t][str(k)][f]) for t in TECHS for f in FOLDS]))
        strict_cores[k] = inter
        print(f"    k={k:3d}: {len(inter):2d} vars -> {inter}")

    # Build detailed core table at k=50 (and flag whether also in k=25 stable core!)
    counts_50 = Counter(v for t in TECHS for f in FOLDS for v in fs[t]["50"][f])
    counts_25 = Counter(v for t in TECHS for f in FOLDS for v in fs[t]["25"][f])
    core_rows = []
    for v, cnt in counts_50.items():
        share = cnt / n_sets
        if share >= 0.75:  # include >=75% (15/20) so we see both strict 100% and stable >=80% clearly
            dom = str(dict_df.loc[v, "domain"]) if v in dict_df.index else "Unknown"
            lab = str(dict_df.loc[v, "full_measure_label"]) if v in dict_df.index else ""
            # Per-technique selection count (out of 5 folds) at k=50
            per_t = {t: sum(1 for f in FOLDS if v in fs[t]["50"][f]) for t in TECHS}
            core_rows.append(
                {
                    "variable": v,
                    "times_selected_k50": cnt,
                    "share_k50": round(share, 3),
                    "in_all_20_k50": cnt == n_sets,
                    "in_stable_80_k50": share >= 0.80,
                    "times_selected_k25": counts_25.get(v, 0),
                    "MI_folds": per_t["MI"],
                    "L1LR_folds": per_t["L1-LR"],
                    "RF_folds": per_t["RF"],
                    "LGBM_folds": per_t["LGBM"],
                    "domain": dom,
                    "label": lab,
                }
            )
    core_df = pd.DataFrame(core_rows).sort_values(
        ["times_selected_k50", "times_selected_k25", "variable"], ascending=[False, False, True]
    ).reset_index(drop=True)
    core_df.to_csv(TAB_DIR / f"e1_core_set_{ds_name}.csv", index=False)

    stable_80 = core_df[core_df["in_stable_80_k50"]]
    print(f"\n  k=50 Core Summary on {ds_name.upper()}: {int(core_df['in_all_20_k50'].sum())} strict (20/20), {len(stable_80)} stable (>=80% = >=16/20):")
    print(stable_80[["variable", "times_selected_k50", "times_selected_k25", "MI_folds", "L1LR_folds", "RF_folds", "LGBM_folds", "domain"]].head(25).to_string(index=False))

    # 4. Validate Predictive Power of the Discovered Core Sets (Strict Core & Stable >=80% Core at k=25 and k=50)
    print(f"\n  Validating Predictive Power of Core Sets on {ds_name.upper()} (5-Fold CV):")
    core_eval_rows = []
    pos_weight = float((y_arr == 0).sum() / max((y_arr == 1).sum(), 1))

    candidate_sets = [
        ("Full Valid Set", list(X.columns)),
        ("k=25 Strict Core (20/20)", strict_cores[25]),
        ("k=50 Strict Core (20/20)", strict_cores[50]),
        ("k=50 Stable Core (>=80%)", stable_80["variable"].tolist()),
    ]
    # Pre-fit fold caches once
    cache_ohe, cache_ord = {}, {}
    for fold_id, (tr, te) in cv_splits(folds):
        fp1 = FoldPreprocessor(ftypes, encoding="onehot", scale=True, min_frequency=10)
        Ztr1, Zte1 = fp1.fit_transform_pair(X.iloc[tr], X.iloc[te])
        cache_ohe[fold_id] = (fp1, Ztr1, Zte1, y_arr[tr], y_arr[te])
        fp2 = FoldPreprocessor(ftypes, encoding="ordinal", scale=False)
        Ztr2, Zte2 = fp2.fit_transform_pair(X.iloc[tr], X.iloc[te])
        cache_ord[fold_id] = (fp2, Ztr2, Zte2, y_arr[tr], y_arr[te])

    for set_lbl, cols in candidate_sets:
        if len(cols) < 2:
            continue
        for m_name in ("Logistic Regression", "XGBoost (depth=3)", "LightGBM (leaves=15)"):
            fm = []
            for fold_id in range(5):
                if m_name == "Logistic Regression":
                    fp, Ztr, Zte, ytr, yte = cache_ohe[fold_id]
                    idx = fp.slice_indices(cols)
                    clf = LogisticRegression(C=0.05, max_iter=1500, class_weight="balanced", random_state=SEED)
                elif m_name == "XGBoost (depth=3)":
                    fp, Ztr, Zte, ytr, yte = cache_ord[fold_id]
                    idx = fp.slice_indices(cols)
                    clf = XGBClassifier(
                        n_estimators=350, learning_rate=0.05, max_depth=3, reg_lambda=5.0,
                        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=pos_weight,
                        eval_metric="logloss", random_state=SEED, n_jobs=-1, tree_method="hist",
                    )
                else:
                    fp, Ztr, Zte, ytr, yte = cache_ord[fold_id]
                    idx = fp.slice_indices(cols)
                    clf = LGBMClassifier(
                        n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=30,
                        reg_lambda=5.0, subsample=0.8, colsample_bytree=0.7,
                        class_weight="balanced", random_state=SEED, n_jobs=-1, verbose=-1,
                    )
                clf.fit(Ztr[:, idx], ytr)
                p_hat = clf.predict_proba(Zte[:, idx])[:, 1]
                pred = (p_hat >= 0.5).astype(int)
                fm.append(compute_classification_metrics(yte, pred, p_hat))
            mdf = pd.DataFrame(fm)
            core_eval_rows.append(
                {
                    "dataset": ds_name,
                    "feature_set": set_lbl,
                    "n_features": len(cols),
                    "algorithm": m_name,
                    "CA_mean": round(float(mdf["CA"].mean()), 4),
                    "F1_mean": round(float(mdf["F1"].mean()), 4),
                    "GPS_mean": round(float(mdf["GPS"].mean()), 4),
                    "AUC_mean": round(float(mdf["ROC_AUC"].mean()), 4),
                }
            )
    ce_df = pd.DataFrame(core_eval_rows)
    print(ce_df.to_string(index=False))

    return {
        "name": ds_name,
        "p": p,
        "fold_df": fold_df,
        "between_df": between_df,
        "matrices": matrices,
        "core_df": core_df,
        "strict_cores": strict_cores,
        "core_eval_df": ce_df,
    }


def plot_pipeline_flowchart():
    """Create Figure 1 (fig_00_pipeline_flowchart.png) — clean methodology pipeline diagram."""
    fig, ax = plt.subplots(figsize=(13.5, 4.6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    boxes = [
        (0.25, 2.55, 2.15, 1.55, "#E8F1F8", "#2E86AB", "1. Data Ingestion\n& Audit",
         "NSCH 2023 Datasets\n• Strict: 32,934 × 155\n• Full: 1,978 × 811\n• Target: flourishing_all4"),
        (2.85, 2.55, 2.35, 1.55, "#FDF2E9", "#D35400", "2. Leakage Removal\n& Cleaning",
         "• Special codes → NaN\n• Excl. ID, survey, target\n• Hidden proxy (ASDDrType)\n• Exact dedup: 132 / 608"),
        (5.65, 2.55, 2.35, 1.55, "#EAF6EE", "#27AE60", "3. Stratified 5-Fold\n& Leak-Free Prep",
         "• Fixed folds (SEED=42)\n• Fold-internal Median/Mode\n• OneHot+Scale (Linear)\n• Ordinal (Tree/Ensemble)"),
        (8.45, 2.55, 2.45, 1.55, "#F4ECF7", "#8E44AD", "4. Feature Selection\n(RQ1, 4 Paradigms)",
         "• Filter: Mutual Info (MI)\n• Embedded: L1-LR Path\n• Bagged: RF Impurity\n• Boosted: LGBM Gain\n• k = 10, 25, 50, 100"),
        (11.35, 2.55, 2.40, 1.55, "#FDEDEC", "#C0392B", "5. Evaluation &\nInterpretability",
         "• 13 Classifiers + Tuning\n• CA, F1, P, R, GPS, AUC\n• Top-5 ROC, Best CM\n• TreeSHAP Drivers"),
    ]

    bottom_boxes = [
        (3.60, 0.35, 4.30, 1.45, "#EBF5FB", "#1F618D", "6. Unsupervised Clustering (Target Withheld)",
         "• Hopkins H + Elbow/Silhouette (k=2..8) + PCA (85%)\n• 4 Algorithms: K-Means, Ward, GMM, BIRCH\n• Internal (Sil, DB, CH, Q) + Post Hoc Flourishing"),
        (8.60, 0.35, 4.50, 1.45, "#FEF9E7", "#B7950B", "7. Extension E1 — Selection Stability (Jaccard)",
         "• Same Target, Folds & Valid Features as RQ1\n• Across-Fold & Cross-Technique Jaccard Heatmaps\n• Strict (20/20) & Stable (≥80%) Core Predictor Sets"),
    ]

    for x, y, w, h, fc, ec, title, body in boxes + bottom_boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=2.0
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color=ec)
        ax.text(x + 0.10, y + h - 0.62, body, ha="left", va="top", fontsize=7.6, color="#222222", linespacing=1.28)

    # Horizontal arrows across top row
    arrow_kw = dict(arrowstyle="-|>,head_width=0.25,head_length=0.35", lw=1.8, color="#444444")
    for x1, x2 in [(2.48, 2.77), (5.28, 5.57), (8.08, 8.37), (10.98, 11.27)]:
        ax.annotate("", xy=(x2, 3.32), xytext=(x1, 3.32), arrowprops=arrow_kw)

    # Arrows down to Clustering (from Step 3 & Step 4) and Extension E1 (from Step 4)
    ax.annotate("", xy=(5.75, 1.88), xytext=(6.82, 2.47), arrowprops=arrow_kw)
    ax.annotate("", xy=(7.30, 1.88), xytext=(9.20, 2.47), arrowprops=arrow_kw)
    ax.annotate("", xy=(10.50, 1.88), xytext=(9.90, 2.47), arrowprops=arrow_kw)

    ax.text(7.0, 4.55, "End-to-End Leak-Free KDD / CRISP-DM Analytical Pipeline (NSCH 2023 Child Flourishing)",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color="#1A252F")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_00_pipeline_flowchart.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_e1_figures(s_res: Dict, f_res: Dict):
    colors = {"MI": "#1f77b4", "L1-LR": "#d62728", "RF": "#2ca02c", "LGBM": "#9467bd"}
    markers = {"MI": "o", "L1-LR": "s", "RF": "^", "LGBM": "D"}

    # Fig 17: Stability Across Folds (Strict vs Full)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    for ax, res in zip(axes, (s_res, f_res)):
        fdf = res["fold_df"]
        p = res["p"]
        for t in TECHS:
            sub = fdf[fdf["technique"] == t].sort_values("k")
            ax.errorbar(
                sub["k"], sub["jaccard_mean"], yerr=sub["jaccard_std"],
                marker=markers[t], color=colors[t], lw=2.0, capsize=3, label=t
            )
        ax.plot(SIZES, [k / (2 * p - k) for k in SIZES], "k:", lw=1.5, label="Random Baseline k/(2p−k)")
        ax.set_xscale("log")
        ax.set_xticks(SIZES)
        ax.set_xticklabels([str(s) for s in SIZES])
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("Number of Selected Variables (k)")
        ax.set_title(f"{res['name'].capitalize()} (p = {p}) — Stability Across 5 CV Folds", fontweight="bold")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8.5)
    axes[0].set_ylabel("Mean Pairwise Jaccard Index (± 1 SD)")
    fig.suptitle("Extension E1: Feature-Selection Stability Across Stratified CV Folds", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_17_e1_jaccard_across_folds.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Fig 18: 2x4 Heatmap Grid (Between-Technique Jaccard Agreement across k=10,25,50,100)
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 6.8))
    for row_i, res in enumerate((s_res, f_res)):
        for col_i, k in enumerate(SIZES):
            ax = axes[row_i, col_i]
            M = res["matrices"][k]
            im = ax.imshow(M.values, vmin=0, vmax=1, cmap="Blues")
            ax.grid(False)
            ax.set_xticks(range(len(TECHS)))
            ax.set_xticklabels(TECHS, fontsize=8.5, rotation=25)
            ax.set_yticks(range(len(TECHS)))
            ax.set_yticklabels(TECHS if col_i == 0 else [], fontsize=8.5)
            for i in range(len(TECHS)):
                for j in range(len(TECHS)):
                    val = M.values[i, j]
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8.5,
                            fontweight="bold" if i != j else "normal",
                            color="white" if val > 0.58 else "black")
            if row_i == 0:
                ax.set_title(f"k = {k}", fontweight="bold", fontsize=11)
            if col_i == 0:
                ax.set_ylabel(f"{res['name'].capitalize()} (p={res['p']})", fontweight="bold", fontsize=10)
    cbar = fig.colorbar(im, ax=axes, shrink=0.82, pad=0.02)
    cbar.set_label("Mean Pairwise Jaccard (Across 5 Folds)", fontsize=10)
    fig.suptitle("Extension E1: Cross-Technique Agreement (Pairwise Jaccard Heatmaps)", fontsize=13, fontweight="bold", y=1.01)
    plt.savefig(FIG_DIR / "fig_18_e1_jaccard_between_techniques.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Fig 19: Domain Distribution of Stable Core Set (>=80% at k=50)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    for ax, res in zip(axes, (s_res, f_res)):
        st = res["core_df"][res["core_df"]["in_stable_80_k50"]]
        dc = st["domain"].value_counts().sort_values()
        bars = ax.barh(dc.index, dc.values, color="#2E86AB", edgecolor="black", lw=0.6)
        for idx_b, v in enumerate(dc.values):
            ax.text(v + 0.15, idx_b, str(int(v)), va="center", fontsize=9.5, fontweight="bold")
        ax.set_xlim(0, max(dc.values.max() + 2, 5))
        ax.set_xlabel("Number of Stable Core Predictors (≥80% of 20 Sets)")
        ax.set_title(f"{res['name'].capitalize()} — Stable Core Domains (k = 50, n = {len(st)} vars)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_19_e1_core_set_domains.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved fig_00_pipeline_flowchart.png and fig_17..19.")


def main():
    t0 = time.time()
    s_res = analyze_dataset_e1("strict")
    f_res = analyze_dataset_e1("full")

    # Cross-dataset core overlap
    s_stable = set(s_res["core_df"][s_res["core_df"]["in_stable_80_k50"]]["variable"])
    f_stable = set(f_res["core_df"][f_res["core_df"]["in_stable_80_k50"]]["variable"])
    shared = sorted(s_stable & f_stable)
    print(f"\n--- Cross-Dataset Stable Core Overlap (k=50, >=80%) ---")
    print(f"  Strict stable core ({len(s_stable)}) ∩ Full stable core ({len(f_stable)}) = {len(shared)} shared vars: {shared}")

    pd.concat([s_res["fold_df"], f_res["fold_df"]], ignore_index=True).to_csv(TAB_DIR / "e1_jaccard_across_folds.csv", index=False)
    pd.concat([s_res["between_df"], f_res["between_df"]], ignore_index=True).to_csv(TAB_DIR / "e1_jaccard_between_techniques.csv", index=False)
    pd.concat([s_res["core_eval_df"], f_res["core_eval_df"]], ignore_index=True).to_csv(TAB_DIR / "e1_core_set_performance.csv", index=False)

    plot_pipeline_flowchart()
    plot_e1_figures(s_res, f_res)
    print(f"\nPART 5 COMPLETED SUCCESSFULLY in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
