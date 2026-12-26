"""
06a_trim_to_10_classifiers.py — Trim the 13-classifier tables & charts to 10 distinct,
non-redundant classifiers (removing LDA, Extra Trees, and HistGradientBoosting while keeping
every distinct Week 4/modern family and every #1 winner on both strict and full):

Kept 10 Classifiers:
  1. Logistic Regression       (Linear)
  2. Linear SVM (Calibrated)   (Margin — #1 CA on strict: 0.7810)
  3. Gaussian Naive Bayes      (Probabilistic Bayes)
  4. k-NN (k=25)               (Instance-Based)
  5. MLP Neural Network        (Neural Network)
  6. Decision Tree (CART)      (Single Tree)
  7. Random Forest             (Bagged Ensemble)
  8. AdaBoost                  (Reweighting Boost — #1 CA/GPS/AUC on full: 0.6319/0.6245/0.6662)
  9. XGBoost                   (Regularized Gradient Boost — #1 tuned AUC on strict: 0.8551)
 10. LightGBM                  (Leaf-wise Gradient Boost — #1 RQ1 selector & tuned 0.8543)

Updates:
  - tables/classification_fullset_strict_10.csv
  - tables/classification_fullset_full_10.csv
  - figures/fig_07_classification_leaderboard.png (10 classifiers)
  - figures/fig_08a_roc_top5_strict.png (Top 5 of 10: LogReg, XGBoost, Linear SVM, LightGBM, MLP)
  - figures/fig_08b_roc_top5_full.png   (Top 5 of 10: AdaBoost, Random Forest, XGBoost, LightGBM, MLP)
"""

from pathlib import Path
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from preprocess import SEED, FoldPreprocessor, cv_splits, load_dataset

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=1.02)

ROOT = Path(__file__).resolve().parent.parent
TAB_DIR = ROOT / "tables"
FIG_DIR = ROOT / "figures"

DROP_ALGOS = {"LDA", "Extra Trees", "HistGradientBoosting"}

full_s = pd.read_csv(TAB_DIR / "classification_fullset_strict.csv")
full_f = pd.read_csv(TAB_DIR / "classification_fullset_full.csv")

s10 = full_s[~full_s["algorithm"].isin(DROP_ALGOS)].sort_values("CA_mean", ascending=False).reset_index(drop=True)
f10 = full_f[~full_f["algorithm"].isin(DROP_ALGOS)].sort_values("CA_mean", ascending=False).reset_index(drop=True)
assert len(s10) == 10 and len(f10) == 10

s10.to_csv(TAB_DIR / "classification_fullset_strict_10.csv", index=False)
f10.to_csv(TAB_DIR / "classification_fullset_full_10.csv", index=False)

print("=== STRICT 10 CLASSIFIERS (Sorted by Decreasing CA) ===")
print(s10[["algorithm", "family", "CA_mean", "F1_mean", "Precision_mean", "Recall_mean", "GPS_mean", "ROC_AUC_mean"]].to_string(index=False))
print("\n=== FULL 10 CLASSIFIERS (Sorted by Decreasing CA) ===")
print(f10[["algorithm", "family", "CA_mean", "F1_mean", "Precision_mean", "Recall_mean", "GPS_mean", "ROC_AUC_mean"]].to_string(index=False))

# Update Fig 07: 10-Algorithm Leaderboard
fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.6))
for ax, df, title in [
    (axes[0], s10.sort_values("ROC_AUC_mean", ascending=True), "Strict Dataset (N=32,934) — 10 Classifiers (5-Fold CV)"),
    (axes[1], f10.sort_values("ROC_AUC_mean", ascending=True), "Full Dataset (N=1,978) — 10 Classifiers (5-Fold CV)"),
]:
    y_pos = np.arange(len(df))
    h = 0.26
    ax.barh(y_pos + h, df["ROC_AUC_mean"], height=h, label="ROC AUC", color="#2E86AB", edgecolor="black", lw=0.4)
    ax.barh(y_pos, df["CA_mean"], height=h, label="CA (Accuracy)", color="#55A868", edgecolor="black", lw=0.4)
    ax.barh(y_pos - h, df["GPS_mean"], height=h, label="GPS", color="#E67E22", edgecolor="black", lw=0.4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["algorithm"], fontsize=9.5)
    xmin = max(0.35, float(df[["ROC_AUC_mean", "CA_mean", "GPS_mean"]].min().min()) - 0.06)
    xmax = min(1.0, float(df[["ROC_AUC_mean", "CA_mean", "GPS_mean"]].max().max()) + 0.06)
    ax.set_xlim(xmin, xmax)
    ax.set_xlabel("5-Fold Stratified CV Score")
    ax.set_title(title, fontweight="bold", fontsize=11)
    ax.legend(loc="lower right", fontsize=8.5)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_07_classification_leaderboard.png", dpi=300, bbox_inches="tight")
plt.close()


def regenerate_top5_roc(ds_name: str, df10: pd.DataFrame, suffix: str):
    X, y, folds, ftypes = load_dataset(ds_name, project_root=ROOT, drop_identical_duplicates=True)
    y_arr = y.to_numpy(dtype=int)
    pos_weight = float((y_arr == 0).sum() / max((y_arr == 1).sum(), 1))
    is_large = len(y_arr) > 5000

    top5 = df10.sort_values("ROC_AUC_mean", ascending=False)["algorithm"].head(5).tolist()
    print(f"\nTop 5 of 10 on {ds_name.upper()} by ROC AUC: {top5}")

    est_map = {
        "Logistic Regression": ("onehot", True, LogisticRegression(C=0.1, max_iter=1500, class_weight="balanced", random_state=SEED)),
        "Linear SVM (Calibrated)": ("onehot", True, CalibratedClassifierCV(LinearSVC(C=0.05, class_weight="balanced", max_iter=3000, random_state=SEED), cv=3, method="sigmoid")),
        "MLP Neural Network": ("onehot", True, MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-3, learning_rate_init=1e-3, max_iter=120, early_stopping=True, n_iter_no_change=10, random_state=SEED)),
        "Random Forest": ("ordinal", False, RandomForestClassifier(n_estimators=300, min_samples_leaf=3 if is_large else 2, class_weight="balanced", random_state=SEED, n_jobs=-1)),
        "AdaBoost": ("ordinal", False, AdaBoostClassifier(n_estimators=150, learning_rate=0.5, random_state=SEED)),
        "XGBoost": ("ordinal", False, XGBClassifier(n_estimators=250, learning_rate=0.05, max_depth=5 if is_large else 4, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="logloss", random_state=SEED, n_jobs=-1, tree_method="hist")),
        "LightGBM": ("ordinal", False, LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=31 if is_large else 15, min_child_samples=20, class_weight="balanced", random_state=SEED, n_jobs=-1, verbose=-1)),
    }

    # Pre-fit fold caches
    cache = {}
    for mode, enc, sc in [("onehot", "onehot", True), ("ordinal", "ordinal", False)]:
        cache[mode] = {}
        for fid, (tr, te) in cv_splits(folds):
            fp = FoldPreprocessor(ftypes, encoding=enc, scale=sc, min_frequency=10)
            Ztr, Zte = fp.fit_transform_pair(X.iloc[tr], X.iloc[te])
            cache[mode][fid] = (Ztr, Zte, y_arr[tr], te)

    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    roc_colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
    for idx_m, m_name in enumerate(top5):
        enc_mode, _, base_est = est_map[m_name]
        oof_p = np.zeros(len(y_arr), dtype=float)
        from sklearn.base import clone
        for fid in range(5):
            Ztr, Zte, ytr, te = cache[enc_mode][fid]
            clf = clone(base_est).fit(Ztr, ytr)
            oof_p[te] = clf.predict_proba(Zte)[:, 1]
        fpr, tpr, _ = roc_curve(y_arr, oof_p)
        row_m = df10[df10["algorithm"] == m_name].iloc[0]
        ax.plot(fpr, tpr, color=roc_colors[idx_m], lw=2.2,
                label=f"{m_name} (CV AUC = {row_m['ROC_AUC_mean']:.4f} ± {row_m['ROC_AUC_std']:.4f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Random Classifier (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate (1 − Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
    ax.set_title(f"ROC Curves — Top 5 of 10 Classifiers ({ds_name.capitalize()}, N = {len(y_arr):,})", fontweight="bold", fontsize=12)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"fig_08{suffix}_roc_top5_{ds_name}.png", dpi=300, bbox_inches="tight")
    plt.close()


regenerate_top5_roc("strict", s10, "a")
regenerate_top5_roc("full", f10, "b")
print("\nTrimmed cleanly to 10 classifiers and updated fig_07, fig_08a, fig_08b.")
