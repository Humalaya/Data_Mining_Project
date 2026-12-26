"""
03_classification_benchmark.py — Part 3: Comprehensive 13-Algorithm Classification Benchmark,
Hyperparameter Tuning of Top Models, RQ1 Multi-Model Evaluation, Top-5 ROC Curves,
Best-Model Confusion Matrix, and SHAP Interpretability on BOTH strict (32.9k) and full (1.98k).

13 Diverse Classification Algorithms (covering 7 distinct ML paradigms):
  Linear / Generative:
    1. Logistic Regression (L2, OneHot+Scaled)
    2. Linear Discriminant Analysis (LDA, shrinkage='auto', OneHot+Scaled)
    3. Gaussian Naive Bayes (Ordinal+Scaled)
  Margin / Instance / Neural:
    4. Linear SVM (Calibrated LinearSVC, OneHot+Scaled)
    5. k-Nearest Neighbors (k=25, distance-weighted, Ordinal+Scaled)
    6. MLP Neural Network (64-32 hidden layers, early stopping, OneHot+Scaled)
  Tree & Ensemble Methods:
    7. Decision Tree (CART, depth=10, min_leaf=20, Ordinal)
    8. Random Forest (300 trees, Ordinal)
    9. Extra Trees (300 trees, Ordinal)
   10. AdaBoost (150 stumps, Ordinal)
   11. HistGradientBoosting (200 iter, Ordinal)
   12. XGBoost (250 trees, Ordinal)
   13. LightGBM (250 trees, Ordinal)

Metrics (5-fold stratified CV, fixed folds CSV, SEED=42):
  CA, F1, Precision, Recall, Specificity, NPV, GPS (De Diego et al., 2022), ROC AUC.

Outputs:
  - tables/classification_fullset_strict.csv, tables/classification_fullset_full.csv
  - tables/classification_rq1_strict.csv,     tables/classification_rq1_full.csv
  - tables/part3_hyperparameter_tuning.csv
  - tables/part3_shap_top20_strict.csv,       tables/part3_shap_top20_full.csv
  - figures/fig_07_classification_leaderboard.png
  - figures/fig_08a_roc_top5_strict.png,      figures/fig_08b_roc_top5_full.png
  - figures/fig_09a_cm_best_strict.png,       figures/fig_09b_cm_best_full.png
  - figures/fig_10_shap_importance.png
  - figures/fig_11_rq1_multimodel_curves.png
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_auc_score, roc_curve
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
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


def make_models(pos_weight: float, is_large: bool) -> Dict[str, Tuple[str, str, object]]:
    """Return {name: (family_label, prep_mode, unfitted_estimator)}.

    prep_mode in {'onehot_scaled', 'ordinal_scaled', 'ordinal_raw'}
    """
    return {
        "Logistic Regression": (
            "Linear",
            "onehot_scaled",
            LogisticRegression(C=0.1, max_iter=1500, class_weight="balanced", random_state=SEED),
        ),
        "LDA": (
            "Generative Linear",
            "onehot_scaled",
            LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        ),
        "Gaussian Naive Bayes": (
            "Probabilistic Bayes",
            "ordinal_scaled",
            GaussianNB(),
        ),
        "Linear SVM (Calibrated)": (
            "Margin (SVM)",
            "onehot_scaled",
            CalibratedClassifierCV(
                LinearSVC(C=0.05, class_weight="balanced", max_iter=3000, random_state=SEED),
                cv=3,
                method="sigmoid",
            ),
        ),
        "k-NN (k=25)": (
            "Instance-Based",
            "ordinal_scaled",
            KNeighborsClassifier(n_neighbors=25, weights="distance", n_jobs=-1),
        ),
        "MLP Neural Network": (
            "Neural Network",
            "onehot_scaled",
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                alpha=1e-3,
                learning_rate_init=1e-3,
                max_iter=120,
                early_stopping=True,
                n_iter_no_change=10,
                random_state=SEED,
            ),
        ),
        "Decision Tree (CART)": (
            "Single Tree",
            "ordinal_raw",
            DecisionTreeClassifier(
                max_depth=10 if is_large else 6,
                min_samples_leaf=20 if is_large else 10,
                class_weight="balanced",
                random_state=SEED,
            ),
        ),
        "Random Forest": (
            "Bagged Ensemble",
            "ordinal_raw",
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=3 if is_large else 2,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1,
            ),
        ),
        "Extra Trees": (
            "Randomized Ensemble",
            "ordinal_raw",
            ExtraTreesClassifier(
                n_estimators=300,
                min_samples_leaf=3 if is_large else 2,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1,
            ),
        ),
        "AdaBoost": (
            "Reweighting Boost",
            "ordinal_raw",
            AdaBoostClassifier(
                n_estimators=150,
                learning_rate=0.5,
                random_state=SEED,
            ),
        ),
        "HistGradientBoosting": (
            "Histogram Boost",
            "ordinal_raw",
            HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.05,
                max_leaf_nodes=31,
                min_samples_leaf=20,
                class_weight="balanced",
                random_state=SEED,
            ),
        ),
        "XGBoost": (
            "Gradient Boost",
            "ordinal_raw",
            XGBClassifier(
                n_estimators=250,
                learning_rate=0.05,
                max_depth=5 if is_large else 4,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=pos_weight,
                eval_metric="logloss",
                random_state=SEED,
                n_jobs=-1,
                tree_method="hist",
            ),
        ),
        "LightGBM": (
            "Leaf-wise Boost",
            "ordinal_raw",
            LGBMClassifier(
                n_estimators=250,
                learning_rate=0.05,
                num_leaves=31 if is_large else 15,
                min_child_samples=20,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1,
                verbose=-1,
            ),
        ),
    }


def build_fold_caches(X: pd.DataFrame, y_arr: np.ndarray, folds: pd.DataFrame, ftypes: Dict[str, List[str]]):
    """Fit leak-free preprocessors ONCE per fold across all 3 representation modes."""
    caches = {"onehot_scaled": {}, "ordinal_scaled": {}, "ordinal_raw": {}}
    for fold_id, (tr, te) in cv_splits(folds):
        for mode, enc, sc in [
            ("onehot_scaled", "onehot", True),
            ("ordinal_scaled", "ordinal", True),
            ("ordinal_raw", "ordinal", False),
        ]:
            fp = FoldPreprocessor(ftypes, encoding=enc, scale=sc, min_frequency=10)
            Ztr, Zte = fp.fit_transform_pair(X.iloc[tr], X.iloc[te])
            caches[mode][fold_id] = (fp, Ztr, Zte, y_arr[tr], y_arr[te], te)
    return caches


def eval_estimator_cv(
    est,
    mode: str,
    caches: Dict,
    n_samples: int,
    cols_by_fold: Dict[int, List[str]] | None = None,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Run 5-fold CV returning summary mean/std dict, out-of-fold probabilities, and OOF predictions."""
    oof_proba = np.zeros(n_samples, dtype=np.float64)
    oof_pred = np.zeros(n_samples, dtype=int)
    fold_mets = []

    for fold_id in range(5):
        fp, Ztr, Zte, ytr, yte, te_idx = caches[mode][fold_id]
        if cols_by_fold is not None:
            idx = fp.slice_indices(cols_by_fold[fold_id])
            Xtr_f, Xte_f = Ztr[:, idx], Zte[:, idx]
        else:
            Xtr_f, Xte_f = Ztr, Zte

        clf = clone(est)
        clf.fit(Xtr_f, ytr)
        if hasattr(clf, "predict_proba"):
            proba = clf.predict_proba(Xte_f)[:, 1]
        else:
            dec = clf.decision_function(Xte_f)
            proba = 1.0 / (1.0 + np.exp(-dec))
        pred = (proba >= 0.5).astype(int)

        oof_proba[te_idx] = proba
        oof_pred[te_idx] = pred
        fold_mets.append(compute_classification_metrics(yte, pred, proba))

    mdf = pd.DataFrame(fold_mets)
    summary = {}
    for col in ("CA", "F1", "Precision", "Recall", "Specificity", "NPV", "GPS", "ROC_AUC"):
        summary[f"{col}_mean"] = float(mdf[col].mean())
        summary[f"{col}_std"] = float(mdf[col].std())
    return summary, oof_proba, oof_pred


def run_hyperparameter_tuning(ds_name: str, caches: Dict, n_samples: int, pos_weight: float) -> pd.DataFrame:
    """Explicit hyperparameter exploration across top 3 diverse families (Linear, XGBoost, LightGBM)."""
    print(f"\n--- Hyperparameter Tuning Experiment on {ds_name.upper()} ---")
    grid = [
        # Logistic Regression C sweep
        ("Logistic Regression", "C=0.01 (strong L2)", "onehot_scaled", LogisticRegression(C=0.01, max_iter=1500, class_weight="balanced", random_state=SEED)),
        ("Logistic Regression", "C=0.05", "onehot_scaled", LogisticRegression(C=0.05, max_iter=1500, class_weight="balanced", random_state=SEED)),
        ("Logistic Regression", "C=0.10 (default)", "onehot_scaled", LogisticRegression(C=0.10, max_iter=1500, class_weight="balanced", random_state=SEED)),
        ("Logistic Regression", "C=0.50", "onehot_scaled", LogisticRegression(C=0.50, max_iter=1500, class_weight="balanced", random_state=SEED)),
        ("Logistic Regression", "C=1.00 (weak L2)", "onehot_scaled", LogisticRegression(C=1.00, max_iter=1500, class_weight="balanced", random_state=SEED)),
        # LightGBM regularization & complexity sweep
        ("LightGBM", "leaves=15, lr=0.03, n=350, min_child=40", "ordinal_raw", LGBMClassifier(n_estimators=350, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, class_weight="balanced", random_state=SEED, n_jobs=-1, verbose=-1)),
        ("LightGBM", "leaves=31, lr=0.05, n=250 (default)", "ordinal_raw", LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=31, min_child_samples=20, class_weight="balanced", random_state=SEED, n_jobs=-1, verbose=-1)),
        ("LightGBM", "leaves=63, lr=0.05, n=250 (deeper)", "ordinal_raw", LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=63, min_child_samples=20, class_weight="balanced", random_state=SEED, n_jobs=-1, verbose=-1)),
        ("LightGBM", "leaves=15, lr=0.05, n=300, reg_l2=5.0", "ordinal_raw", LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=30, reg_lambda=5.0, subsample=0.8, colsample_bytree=0.7, class_weight="balanced", random_state=SEED, n_jobs=-1, verbose=-1)),
        # XGBoost depth & regularization sweep
        ("XGBoost", "depth=3, lr=0.05, n=350, reg=5", "ordinal_raw", XGBClassifier(n_estimators=350, learning_rate=0.05, max_depth=3, reg_lambda=5.0, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="logloss", random_state=SEED, n_jobs=-1, tree_method="hist")),
        ("XGBoost", "depth=4, lr=0.04, n=350, reg=3", "ordinal_raw", XGBClassifier(n_estimators=350, learning_rate=0.04, max_depth=4, reg_lambda=3.0, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="logloss", random_state=SEED, n_jobs=-1, tree_method="hist")),
        ("XGBoost", "depth=5, lr=0.05, n=250 (default)", "ordinal_raw", XGBClassifier(n_estimators=250, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="logloss", random_state=SEED, n_jobs=-1, tree_method="hist")),
        ("XGBoost", "depth=7, lr=0.05, n=250 (deeper)", "ordinal_raw", XGBClassifier(n_estimators=250, learning_rate=0.05, max_depth=7, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="logloss", random_state=SEED, n_jobs=-1, tree_method="hist")),
    ]

    rows = []
    for m_name, param_lbl, mode, est in grid:
        t0 = time.time()
        summ, _, _ = eval_estimator_cv(est, mode, caches, n_samples)
        row = {"dataset": ds_name, "algorithm": m_name, "params": param_lbl, **summ, "runtime_s": round(time.time() - t0, 2)}
        rows.append(row)
        print(
            f"  [{m_name:19s}] {param_lbl:40s} | CA={summ['CA_mean']:.4f} F1={summ['F1_mean']:.4f} "
            f"GPS={summ['GPS_mean']:.4f} AUC={summ['ROC_AUC_mean']:.4f} ({row['runtime_s']:.1f}s)"
        )
    return pd.DataFrame(rows)


def compute_shap_top20(ds_name: str, X: pd.DataFrame, y_arr: np.ndarray, ftypes: Dict[str, List[str]]) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Fit LightGBM on full cleaned dataset (ordinal imputed) and compute TreeSHAP values on a sample."""
    fp = FoldPreprocessor(ftypes, encoding="ordinal", scale=False)
    Z_all, _ = fp.fit_transform_pair(X, X.iloc[:5])
    col_names = fp.out_names_
    clf = LGBMClassifier(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31 if len(X) > 5000 else 15,
        min_child_samples=20,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(Z_all, y_arr)

    rng = np.random.default_rng(SEED)
    n_sub = min(3000, len(Z_all))
    sub_idx = rng.choice(len(Z_all), size=n_sub, replace=False)
    Z_sub = Z_all[sub_idx]

    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(Z_sub)
    if isinstance(sv, list):
        sv = sv[1]
    elif sv.ndim == 3:
        sv = sv[:, :, 1]

    mean_abs = np.abs(sv).mean(axis=0)
    # Also compute mean signed correlation between feature value and SHAP value (direction of effect!)
    dirs = []
    for j in range(Z_sub.shape[1]):
        if np.std(Z_sub[:, j]) > 0 and np.std(sv[:, j]) > 0:
            r = float(np.corrcoef(Z_sub[:, j], sv[:, j])[0, 1])
        else:
            r = 0.0
        dirs.append(r)

    sdf = pd.DataFrame(
        {
            "variable": col_names,
            "mean_abs_shap": mean_abs,
            "direction_corr": dirs,
        }
    ).sort_values("mean_abs_shap", ascending=False)

    # Merge domain/label from data dictionary
    dict_df = pd.read_csv(TAB_DIR / f"{ds_name}_data_dictionary.csv")[["variable", "domain", "full_measure_label"]]
    sdf = sdf.merge(dict_df, on="variable", how="left")
    sdf.head(25).round(5).to_csv(TAB_DIR / f"part3_shap_top20_{ds_name}.csv", index=False)
    return sdf, sv, pd.DataFrame(Z_sub, columns=col_names)


def run_benchmark_for_dataset(ds_name: str):
    print(f"\n{'='*85}\nPART 3 CLASSIFICATION BENCHMARK (13 ALGORITHMS): {ds_name.upper()}\n{'='*85}")
    t_ds = time.time()
    X, y, folds, ftypes = load_dataset(ds_name, project_root=ROOT, drop_identical_duplicates=True)
    y_arr = y.to_numpy(dtype=int)
    n_samples = len(y_arr)
    pos_weight = float((y_arr == 0).sum() / max((y_arr == 1).sum(), 1))
    is_large = n_samples > 5000
    print(f"Dataset={ds_name} | X={X.shape} | pos_weight={pos_weight:.3f}")

    caches = build_fold_caches(X, y_arr, folds, ftypes)
    models = make_models(pos_weight, is_large)

    full_rows = []
    oof_probas: Dict[str, np.ndarray] = {}
    oof_preds: Dict[str, np.ndarray] = {}

    for m_name, (fam, mode, est) in models.items():
        t0 = time.time()
        summ, proba, pred = eval_estimator_cv(est, mode, caches, n_samples)
        oof_probas[m_name] = proba
        oof_preds[m_name] = pred
        row = {
            "dataset": ds_name,
            "algorithm": m_name,
            "family": fam,
            "prep_mode": mode,
            **summ,
            "runtime_s": round(time.time() - t0, 2),
        }
        full_rows.append(row)
        print(
            f"  {m_name:24s} [{fam:19s}] | CA={summ['CA_mean']:.4f}±{summ['CA_std']:.4f} "
            f"F1={summ['F1_mean']:.4f} P={summ['Precision_mean']:.4f} R={summ['Recall_mean']:.4f} "
            f"GPS={summ['GPS_mean']:.4f} AUC={summ['ROC_AUC_mean']:.4f} ({row['runtime_s']:.1f}s)"
        )

    full_df = pd.DataFrame(full_rows).sort_values("CA_mean", ascending=False).reset_index(drop=True)
    full_df.round(4).to_csv(TAB_DIR / f"classification_fullset_{ds_name}.csv", index=False)

    # Identify Top 5 by ROC AUC (and Best by CA & ROC AUC)
    top5_by_auc = full_df.sort_values("ROC_AUC_mean", ascending=False)["algorithm"].head(5).tolist()
    best_by_ca = full_df.iloc[0]["algorithm"]
    best_by_auc = top5_by_auc[0]
    print(f"\n  Best by CA: {best_by_ca} (CA={full_df.iloc[0]['CA_mean']:.4f})")
    print(f"  Best by ROC AUC: {best_by_auc} (AUC={full_df.sort_values('ROC_AUC_mean', ascending=False).iloc[0]['ROC_AUC_mean']:.4f})")
    print(f"  Top 5 by ROC AUC: {top5_by_auc}")

    # Plot Top-5 ROC AUC curves in ONE chart
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    roc_colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
    for idx_m, m_name in enumerate(top5_by_auc):
        fpr, tpr, _ = roc_curve(y_arr, oof_probas[m_name])
        auc_oof = roc_auc_score(y_arr, oof_probas[m_name])
        row_m = full_df[full_df["algorithm"] == m_name].iloc[0]
        ax.plot(
            fpr,
            tpr,
            color=roc_colors[idx_m],
            lw=2.2,
            label=f"{m_name} (CV AUC = {row_m['ROC_AUC_mean']:.4f} ± {row_m['ROC_AUC_std']:.4f})",
        )
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Random Classifier (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate (1 − Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
    ax.set_title(f"ROC Curves — Top 5 Classifiers ({ds_name.capitalize()} Dataset, N = {n_samples:,})", fontweight="bold", fontsize=12)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    suffix = "a" if ds_name == "strict" else "b"
    plt.savefig(FIG_DIR / f"fig_08{suffix}_roc_top5_{ds_name}.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Plot Confusion Matrix ONLY for the Best Algorithm (by ROC AUC / CA)
    best_cm_algo = best_by_auc
    cm = confusion_matrix(y_arr, oof_preds[best_cm_algo], labels=[0, 1])
    cm_pct = 100.0 * cm / cm.sum()
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm,
        annot=False,
        cmap="Blues",
        cbar=True,
        square=True,
        linewidths=1.0,
        linecolor="black",
        xticklabels=["Not Flourishing (0)", "Flourishing (1)"],
        yticklabels=["Not Flourishing (0)", "Flourishing (1)"],
        ax=ax,
    )
    for i in range(2):
        for j in range(2):
            txt = f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)"
            ax.text(
                j + 0.5,
                i + 0.5,
                txt,
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color="white" if cm[i, j] > cm.max() * 0.55 else "black",
            )
    bm_row = full_df[full_df["algorithm"] == best_cm_algo].iloc[0]
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
    ax.set_title(
        f"Confusion Matrix — Best Algorithm: {best_cm_algo}\n"
        f"({ds_name.capitalize()}, 5-Fold OOF | CA={bm_row['CA_mean']:.4f}, F1={bm_row['F1_mean']:.4f}, GPS={bm_row['GPS_mean']:.4f}, AUC={bm_row['ROC_AUC_mean']:.4f})",
        fontweight="bold",
        fontsize=10.5,
    )
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"fig_09{suffix}_cm_best_{ds_name}.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Hyperparameter tuning on top 3 diverse models
    tune_df = run_hyperparameter_tuning(ds_name, caches, n_samples, pos_weight)

    # RQ1 Reduced-Set Sweep on Top 5 diverse models (using feature_sets_{ds_name}.json)
    print(f"\n--- RQ1 Multi-Model Sweep (Top 5 Algorithms x 4 Selectors x 4 Sizes) on {ds_name.upper()} ---")
    fs = json.load(open(PROC_DIR / f"feature_sets_{ds_name}.json", encoding="utf-8"))
    # Select 5 diverse top models (ensure at least Logistic Regression + top tree/boost/neural)
    rq1_models = []
    for cand in top5_by_auc:
        if cand not in rq1_models:
            rq1_models.append(cand)
    if "Logistic Regression" not in rq1_models:
        rq1_models[-1] = "Logistic Regression"

    rq1_rows = []
    t_rq = time.time()
    for m_name in rq1_models:
        fam, mode, est = models[m_name]
        # Full-set reference row
        ref = full_df[full_df["algorithm"] == m_name].iloc[0]
        rq1_rows.append(
            {
                "dataset": ds_name,
                "algorithm": m_name,
                "technique": "Full",
                "k": X.shape[1],
                "CA_mean": ref["CA_mean"],
                "CA_std": ref["CA_std"],
                "F1_mean": ref["F1_mean"],
                "F1_std": ref["F1_std"],
                "Precision_mean": ref["Precision_mean"],
                "Recall_mean": ref["Recall_mean"],
                "GPS_mean": ref["GPS_mean"],
                "GPS_std": ref["GPS_std"],
                "ROC_AUC_mean": ref["ROC_AUC_mean"],
                "ROC_AUC_std": ref["ROC_AUC_std"],
            }
        )
        for tech in TECHS:
            for k in SIZES:
                cmap = {f: fs[tech][str(k)][str(f)] for f in range(5)}
                summ, _, _ = eval_estimator_cv(est, mode, caches, n_samples, cols_by_fold=cmap)
                rq1_rows.append(
                    {
                        "dataset": ds_name,
                        "algorithm": m_name,
                        "technique": tech,
                        "k": k,
                        "CA_mean": summ["CA_mean"],
                        "CA_std": summ["CA_std"],
                        "F1_mean": summ["F1_mean"],
                        "F1_std": summ["F1_std"],
                        "Precision_mean": summ["Precision_mean"],
                        "Recall_mean": summ["Recall_mean"],
                        "GPS_mean": summ["GPS_mean"],
                        "GPS_std": summ["GPS_std"],
                        "ROC_AUC_mean": summ["ROC_AUC_mean"],
                        "ROC_AUC_std": summ["ROC_AUC_std"],
                    }
                )
        print(f"  Finished RQ1 16-subset sweep for {m_name} ({time.time() - t_rq:.1f}s elapsed)")

    rq1_df = pd.DataFrame(rq1_rows)
    full_map = rq1_df[rq1_df["technique"] == "Full"].set_index("algorithm")
    for met in ("CA", "F1", "GPS", "ROC_AUC"):
        rq1_df[f"{met}_retained_pct"] = 100.0 * rq1_df[f"{met}_mean"] / rq1_df["algorithm"].map(full_map[f"{met}_mean"])
    rq1_df.round(4).to_csv(TAB_DIR / f"classification_rq1_{ds_name}.csv", index=False)

    # SHAP interpretability
    print(f"\n--- Computing TreeSHAP Interpretability on {ds_name.upper()} ---")
    shap_df, _, _ = compute_shap_top20(ds_name, X, y_arr, ftypes)
    print(shap_df[["variable", "mean_abs_shap", "direction_corr", "domain"]].head(12).to_string(index=False))

    print(f"Finished {ds_name.upper()} in {time.time() - t_ds:.1f}s.")
    return full_df, rq1_df, tune_df, shap_df


def plot_summary_figures(
    full_s: pd.DataFrame,
    full_f: pd.DataFrame,
    rq1_s: pd.DataFrame,
    rq1_f: pd.DataFrame,
    shap_s: pd.DataFrame,
    shap_f: pd.DataFrame,
):
    # Fig 07: 13-Algorithm Leaderboard side-by-side (Strict vs Full)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.4))
    for ax, df, title in [
        (axes[0], full_s.sort_values("ROC_AUC_mean", ascending=True), "Strict Dataset (N=32,934) — 13 Classifiers (5-Fold CV)"),
        (axes[1], full_f.sort_values("ROC_AUC_mean", ascending=True), "Full Dataset (N=1,978) — 13 Classifiers (5-Fold CV)"),
    ]:
        y_pos = np.arange(len(df))
        h = 0.26
        ax.barh(y_pos + h, df["ROC_AUC_mean"], height=h, label="ROC AUC", color="#2E86AB", edgecolor="black", lw=0.4)
        ax.barh(y_pos, df["CA_mean"], height=h, label="CA (Accuracy)", color="#55A868", edgecolor="black", lw=0.4)
        ax.barh(y_pos - h, df["GPS_mean"], height=h, label="GPS", color="#E67E22", edgecolor="black", lw=0.4)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df["algorithm"], fontsize=9)
        xmin = max(0.35, float(df[["ROC_AUC_mean", "CA_mean", "GPS_mean"]].min().min()) - 0.06)
        xmax = min(1.0, float(df[["ROC_AUC_mean", "CA_mean", "GPS_mean"]].max().max()) + 0.06)
        ax.set_xlim(xmin, xmax)
        ax.set_xlabel("5-Fold Stratified CV Score")
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_07_classification_leaderboard.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Fig 10: SHAP Top-15 Feature Importance (color-coded by effect direction)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 6.2))
    for ax, sdf, title in [
        (axes[0], shap_s.head(15).iloc[::-1], "Strict (N=32,934) — Top 15 Predictors by Mean |SHAP|"),
        (axes[1], shap_f.head(15).iloc[::-1], "Full (N=1,978) — Top 15 Predictors by Mean |SHAP|"),
    ]:
        colors = ["#2ca02c" if d >= 0 else "#d62728" for d in sdf["direction_corr"]]
        ax.barh(sdf["variable"], sdf["mean_abs_shap"], color=colors, edgecolor="black", lw=0.5)
        for idx_b, v in enumerate(sdf["mean_abs_shap"]):
            ax.text(v + sdf["mean_abs_shap"].max() * 0.015, idx_b, f"{v:.3f}", va="center", fontsize=8.5)
        ax.set_xlim(0, sdf["mean_abs_shap"].max() * 1.18)
        ax.set_xlabel("Mean |SHAP Value| (Impact on Log-Odds of Flourishing)")
        ax.set_title(title, fontweight="bold", fontsize=11)
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#2ca02c", edgecolor="black", label="Higher Value → Higher Flourishing"),
        Patch(facecolor="#d62728", edgecolor="black", label="Higher Value → Lower Flourishing"),
    ]
    axes[1].legend(handles=handles, loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_10_shap_importance.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Fig 11: Multi-Model RQ1 Retention (Best Selector at Each k Across All Top 5 Models)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    m_colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
    for ax, rq_df, title in [
        (axes[0], rq1_s, "Strict (32.9k) — Top 5 Models: Best Selector ROC AUC vs. k"),
        (axes[1], rq1_f, "Full (1.98k) — Top 5 Models: Best Selector ROC AUC vs. k"),
    ]:
        algos = rq_df["algorithm"].unique().tolist()
        for idx_a, algo in enumerate(algos):
            sub = rq_df[(rq_df["algorithm"] == algo) & (rq_df["technique"] != "Full")]
            best_k = sub.loc[sub.groupby("k")["ROC_AUC_mean"].idxmax()].sort_values("k")
            full_v = rq_df[(rq_df["algorithm"] == algo) & (rq_df["technique"] == "Full")].iloc[0]["ROC_AUC_mean"]
            ax.plot(best_k["k"], best_k["ROC_AUC_mean"], marker="o", lw=2.0, color=m_colors[idx_a], label=f"{algo} (Full={full_v:.3f})")
            ax.axhline(full_v, color=m_colors[idx_a], ls=":", lw=1.0, alpha=0.55)
        ax.set_xscale("log")
        ax.set_xticks(SIZES)
        ax.set_xticklabels([str(s) for s in SIZES])
        ax.set_xlabel("Number of Selected Predictors (k)")
        ax.set_ylabel("5-Fold CV ROC AUC (Best Feature Selector)")
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_11_rq1_multimodel_curves.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved fig_07, fig_10, and fig_11.")


def main():
    t0 = time.time()
    full_s, rq1_s, tune_s, shap_s = run_benchmark_for_dataset("strict")
    full_f, rq1_f, tune_f, shap_f = run_benchmark_for_dataset("full")

    tune_all = pd.concat([tune_s, tune_f], ignore_index=True)
    tune_all.round(4).to_csv(TAB_DIR / "part3_hyperparameter_tuning.csv", index=False)

    plot_summary_figures(full_s, full_f, rq1_s, rq1_f, shap_s, shap_f)
    print(f"\nPART 3 COMPLETED SUCCESSFULLY in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
