"""
05b_polish_fixes.py — Apply 2 minor verification polish fixes before Part 6:
  1. Generate fig_09a_cm_best_strict.png for Linear SVM (Calibrated), which holds the
     highest Classification Accuracy (CA = 0.7810) on strict, aligning 1:1 with the
     Course Project - Report - v00g template ("highest CA value").
  2. Fix the single domain label typo for excluded column `smile_23`
     ("Standardized Measures" -> "Emotional and Mental Health") in full_data_dictionary.csv,
     full_exclusion_table.csv, and Data.xlsx.
"""

from pathlib import Path
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import confusion_matrix
from sklearn.svm import LinearSVC

from preprocess import ID_COL, SEED, TARGET, FoldPreprocessor, compute_classification_metrics, cv_splits, load_dataset

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
TAB_DIR = ROOT / "tables"
FIG_DIR = ROOT / "figures"

# ---- Fix 1: Linear SVM (Calibrated) 5-fold OOF Confusion Matrix on strict ----
X, y, folds, ftypes = load_dataset("strict", project_root=ROOT, drop_identical_duplicates=True)
y_arr = y.to_numpy(dtype=int)
oof_pred = np.zeros(len(y_arr), dtype=int)
oof_proba = np.zeros(len(y_arr), dtype=float)
fold_mets = []

for fold_id, (tr, te) in cv_splits(folds):
    fp = FoldPreprocessor(ftypes, encoding="onehot", scale=True, min_frequency=10)
    Ztr, Zte = fp.fit_transform_pair(X.iloc[tr], X.iloc[te])
    clf = CalibratedClassifierCV(
        LinearSVC(C=0.05, class_weight="balanced", max_iter=3000, random_state=SEED),
        cv=3,
        method="sigmoid",
    )
    clf.fit(Ztr, y_arr[tr])
    p = clf.predict_proba(Zte)[:, 1]
    pred = (p >= 0.5).astype(int)
    oof_proba[te] = p
    oof_pred[te] = pred
    fold_mets.append(compute_classification_metrics(y_arr[te], pred, p))

mdf = pd.DataFrame(fold_mets)
ca_m, f1_m, gps_m, auc_m = mdf["CA"].mean(), mdf["F1"].mean(), mdf["GPS"].mean(), mdf["ROC_AUC"].mean()
cm = confusion_matrix(y_arr, oof_pred, labels=[0, 1])
cm_pct = 100.0 * cm / cm.sum()
print(f"Linear SVM (Calibrated) OOF CM on strict: TN={cm[0,0]}, FP={cm[0,1]}, FN={cm[1,0]}, TP={cm[1,1]}")
print(f"Metrics: CA={ca_m:.4f}, F1={f1_m:.4f}, GPS={gps_m:.4f}, AUC={auc_m:.4f}")

fig, ax = plt.subplots(figsize=(6.3, 5.2))
sns.heatmap(
    cm, annot=False, cmap="Blues", cbar=True, square=True, linewidths=1.0, linecolor="black",
    xticklabels=["Not Flourishing (0)", "Flourishing (1)"],
    yticklabels=["Not Flourishing (0)", "Flourishing (1)"], ax=ax,
)
for i in range(2):
    for j in range(2):
        txt = f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)"
        ax.text(
            j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=12, fontweight="bold",
            color="white" if cm[i, j] > cm.max() * 0.55 else "black",
        )
ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
ax.set_title(
    f"Confusion Matrix — Highest-CA Algorithm: Linear SVM (Calibrated)\n"
    f"(Strict, 5-Fold OOF | CA={ca_m:.4f}, F1={f1_m:.4f}, GPS={gps_m:.4f}, AUC={auc_m:.4f})",
    fontweight="bold", fontsize=10.3,
)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_09a_cm_best_strict.png", dpi=300, bbox_inches="tight")
plt.close()
print("Updated fig_09a_cm_best_strict.png -> Linear SVM (Calibrated).")

# ---- Fix 2: Correct smile_23 domain label in full CSVs + Data.xlsx ----
for csv_name in ("full_data_dictionary.csv", "full_exclusion_table.csv"):
    p_csv = TAB_DIR / csv_name
    df = pd.read_csv(p_csv)
    mask = df["variable"] == "smile_23"
    df.loc[mask, "domain"] = "Emotional and Mental Health"
    if "full_measure_label" in df.columns:
        df.loc[mask, "full_measure_label"] = "NSCH 2023 flourishing item/count derivative (smile_23)"
    if "label" in df.columns:
        df.loc[mask, "label"] = "NSCH 2023 flourishing item/count derivative (smile_23)"
    df.to_csv(p_csv, index=False)
    print(f"Fixed smile_23 domain label in {csv_name}.")

# Refresh Data.xlsx cleanly with fixed dictionaries/exclusions
strict_dict = pd.read_csv(TAB_DIR / "strict_data_dictionary.csv")
strict_excl = pd.read_csv(TAB_DIR / "strict_exclusion_table.csv")
full_dict = pd.read_csv(TAB_DIR / "full_data_dictionary.csv")
full_excl = pd.read_csv(TAB_DIR / "full_exclusion_table.csv")
abl_df = pd.read_csv(TAB_DIR / "part1_preprocessing_ablation.csv")
Xs, ys, _, _ = load_dataset("strict", project_root=ROOT, drop_identical_duplicates=True)
Xf, yf, _, _ = load_dataset("full", project_root=ROOT, drop_identical_duplicates=True)
strict_clean_raw = pd.read_csv(PROC_DIR / "nsch_strict_clean.csv")[[ID_COL, TARGET] + list(Xs.columns)]
full_clean_raw = pd.read_csv(PROC_DIR / "nsch_full_clean.csv")[[ID_COL, TARGET] + list(Xf.columns)]
overview = pd.read_excel(PROC_DIR / "Data.xlsx", sheet_name="Overview")

with pd.ExcelWriter(PROC_DIR / "Data.xlsx", engine="xlsxwriter") as writer:
    overview.to_excel(writer, sheet_name="Overview", index=False)
    strict_dict.to_excel(writer, sheet_name="Strict_Data_Dictionary", index=False)
    strict_excl.to_excel(writer, sheet_name="Strict_Exclusion_Table", index=False)
    full_dict.to_excel(writer, sheet_name="Full_Data_Dictionary", index=False)
    full_excl.to_excel(writer, sheet_name="Full_Exclusion_Table", index=False)
    abl_df.to_excel(writer, sheet_name="Preprocessing_Ablation", index=False)
    strict_clean_raw.to_excel(writer, sheet_name="Strict_Clean_Data", index=False)
    full_clean_raw.to_excel(writer, sheet_name="Full_Clean_Data", index=False)

print("Refreshed Data.xlsx cleanly with updated smile_23 label.")
