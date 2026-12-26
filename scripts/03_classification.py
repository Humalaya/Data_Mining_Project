import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
    HistGradientBoostingClassifier, AdaBoostClassifier
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
    confusion_matrix, roc_curve, ConfusionMatrixDisplay
)

from preprocess import load_inputs, cv_splits, build_preprocessor, SEED

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
TAB_DIR = ROOT / "tables"
DATA_DIR = ROOT / "data"
FIG_DIR.mkdir(exist_ok=True)
TAB_DIR.mkdir(exist_ok=True)

X, y, folds, ftypes = load_inputs(str(DATA_DIR))
print("X:", X.shape, "positive rate:", round(y.mean(), 3))

models = {
    "LogReg": ("onehot", LogisticRegression(max_iter=5000, C=0.1, class_weight="balanced", random_state=SEED)),
    "DecisionTree": ("ordinal", DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=SEED)),
    "RandomForest": ("ordinal", RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=SEED, n_jobs=-1)),
    "ExtraTrees": ("ordinal", ExtraTreesClassifier(n_estimators=500, class_weight="balanced", random_state=SEED, n_jobs=-1)),
    "GradBoost": ("ordinal", GradientBoostingClassifier(random_state=SEED)),
    "HistGradBoost": ("ordinal", HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED)),
    "AdaBoost": ("ordinal", AdaBoostClassifier(n_estimators=200, random_state=SEED)),
    "kNN": ("onehot", KNeighborsClassifier(n_neighbors=25)),
    "NaiveBayes": ("onehot", GaussianNB()),
    "SVM": ("onehot", SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=SEED)),
    "MLP": ("onehot", MLPClassifier(hidden_layer_sizes=(64,), alpha=1.0, early_stopping=True, max_iter=500, random_state=SEED)),
    "LDA": ("onehot", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
}

def calc_gps(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    if tpr == 0 or tnr == 0 or ppv == 0 or npv == 0:
        return 0.0
    return 4.0 / (1/tpr + 1/tnr + 1/ppv + 1/npv)

def get_types(cols):
    c_set = set(cols)
    return {
        "numeric": [c for c in ftypes["numeric"] if c in c_set],
        "categorical": [c for c in ftypes["categorical"] if c in c_set],
    }

def evaluate_models(feature_sets, model_list, label="Full", k=None, save_oof=False):
    rows = []
    oof = {m: np.zeros(len(y)) for m in model_list}

    for fold_id, (tr, te) in cv_splits(folds):
        cols = feature_sets[str(fold_id)] if isinstance(feature_sets, dict) else feature_sets
        k_val = len(cols) if k is None else k

        for m in model_list:
            enc, base_m = models[m]
            pipe = Pipeline([
                ("prep", build_preprocessor(get_types(cols), encoding=enc)),
                ("clf", clone(base_m))
            ])
            # subsample SVM so it doesn't take forever
            if m == "SVM" and len(tr) > 5000:
                rng = np.random.default_rng(SEED)
                tr_use = rng.choice(tr, 5000, replace=False)
            else:
                tr_use = tr

            pipe.fit(X.iloc[tr_use], y.iloc[tr_use])
            probs = pipe.predict_proba(X.iloc[te])[:, 1]
            preds = (probs >= 0.5).astype(int)
            yt = y.iloc[te]
            oof[m][te] = probs

            rows.append({
                "technique": label,
                "k": k_val,
                "model": m,
                "fold": fold_id,
                "CA": accuracy_score(yt, preds),
                "F1": f1_score(yt, preds),
                "Precision": precision_score(yt, preds, zero_division=0),
                "Recall": recall_score(yt, preds),
                "GPS": calc_gps(yt, preds),
                "AUC": roc_auc_score(yt, probs)
            })

    df = pd.DataFrame(rows)
    if save_oof:
        return df, oof
    return df

metrics_list = ["CA", "F1", "Precision", "Recall", "GPS", "AUC"]

# --- 1. Full set all 12 models ---
t0 = time.time()
full_rows, oof = evaluate_models(list(X.columns), list(models.keys()), save_oof=True)
print(f"Full set finished in {time.time() - t0:.0f}s")

full_sum = full_rows.groupby(["technique", "k", "model"])[metrics_list].agg(["mean", "std"]).reset_index()
full_sum.columns = ["technique", "k", "model"] + [f"{m}_{s}" for m in metrics_list for s in ["mean", "std"]]
full_sum = full_sum.sort_values("AUC_mean", ascending=False)
full_sum.round(3).to_csv(TAB_DIR / "B_classification_full_summary.csv", index=False)

top5 = full_sum["model"].head(5).tolist()
best_model = top5[0]
print("Top 5:", top5, "| Best:", best_model)

# ROC curve plot
fig, ax = plt.subplots(figsize=(6, 5.5))
for m in top5:
    fpr, tpr, _ = roc_curve(y, oof[m])
    auc_val = full_sum.set_index("model").loc[m, "AUC_mean"]
    ax.plot(fpr, tpr, label=f"{m} (AUC {auc_val:.3f})")
ax.plot([0, 1], [0, 1], "k:", lw=1, label="Chance")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("ROC curves - top 5")
ax.legend(fontsize=8, loc="lower right")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "B_roc_top5.png", dpi=300)
plt.close()

# Confusion matrix for best
cm = confusion_matrix(y, (oof[best_model] >= 0.5).astype(int))
ConfusionMatrixDisplay(cm, display_labels=["Not flourishing (0)", "Flourishing (1)"]).plot(cmap="Blues", colorbar=False)
plt.title(f"Confusion matrix - {best_model}")
plt.tight_layout()
plt.savefig(FIG_DIR / "B_confusion_matrix_best.png", dpi=300)
plt.close()

# --- 2. Permutation importance for best model ---
imp_list = []
for fold_id, (tr, te) in cv_splits(folds):
    enc, base_m = models[best_model]
    pipe = Pipeline([
        ("prep", build_preprocessor(get_types(X.columns), encoding=enc)),
        ("clf", clone(base_m))
    ])
    pipe.fit(X.iloc[tr], y.iloc[tr])
    rng = np.random.default_rng(SEED)
    te_sample = rng.choice(te, min(2000, len(te)), replace=False)
    r = permutation_importance(pipe, X.iloc[te_sample], y.iloc[te_sample], scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=-1)
    imp_list.append(pd.Series(r.importances_mean, index=X.columns))

imp_df = pd.concat(imp_list, axis=1)
imp_out = pd.DataFrame({"importance_mean": imp_df.mean(axis=1), "importance_std": imp_df.std(axis=1)})
imp_out = imp_out.sort_values("importance_mean", ascending=False)
imp_out.round(5).to_csv(TAB_DIR / "B_feature_importance_best.csv", index_label="variable")

top15 = imp_out.head(15)[::-1]
plt.figure(figsize=(6.5, 5))
plt.barh(top15.index, top15["importance_mean"], xerr=top15["importance_std"], color="#1f77b4", capsize=2)
plt.xlabel("Mean drop in ROC AUC")
plt.title(f"Top 15 features - {best_model}")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "B_feature_importance_best.png", dpi=300)
plt.close()

# --- 3. Reduced feature sets (RQ1) ---
with open(DATA_DIR / "feature_sets.json") as f:
    fs = json.load(f)

all_dfs = [full_rows]
for t in fs:
    for k in fs[t]:
        res_k = evaluate_models(fs[t][k], top5, label=t, k=int(k))
        all_dfs.append(res_k)
    print(f"Finished reduced sets for {t} ({time.time() - t0:.0f}s)")

final_res = pd.concat(all_dfs, ignore_index=True)
final_res.to_csv(TAB_DIR / "classification_results.csv", index=False)

summ = final_res.groupby(["technique", "k", "model"])[metrics_list].agg(["mean", "std"]).reset_index()
summ.columns = ["technique", "k", "model"] + [f"{m}_{s}" for m in metrics_list for s in ["mean", "std"]]
ref = summ[summ["technique"] == "Full"].set_index("model")
for m in ["F1", "AUC", "GPS"]:
    summ[f"{m}_retained_%"] = 100 * summ[f"{m}_mean"] / summ["model"].map(ref[f"{m}_mean"])
summ.round(3).to_csv(TAB_DIR / "B_classification_summary.csv", index=False)
print("Done 03_classification.py")
