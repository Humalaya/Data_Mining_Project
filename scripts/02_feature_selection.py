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
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.svm import l1_min_c
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score, roc_auc_score, silhouette_score, davies_bouldin_score
from lightgbm import LGBMClassifier

from preprocess import load_inputs, cv_splits, build_preprocessor, SEED

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
TAB_DIR = ROOT / "tables"
DATA_DIR = ROOT / "data" / "processed"
FIG_DIR.mkdir(exist_ok=True)
TAB_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

sizes = [10, 25, 50, 100]
techs = ["MI", "L1-LR", "RF", "LGBM"]

X, y, folds, ftypes = load_inputs(str(DATA_DIR))
print("Loaded X:", X.shape, "positive rate:", round(y.mean(), 3))

# helper to keep only numeric/cat cols that are in our selected list
def get_types(cols):
    c_set = set(cols)
    return {
        "numeric": [c for c in ftypes["numeric"] if c in c_set],
        "categorical": [c for c in ftypes["categorical"] if c in c_set],
    }

def rank_mi(Z, ytr):
    is_disc = np.isin(Z.columns, ftypes["categorical"])
    scores = mutual_info_classif(Z, ytr, discrete_features=is_disc, random_state=SEED)
    return pd.Series(scores, index=Z.columns).sort_values(ascending=False)

def rank_l1(Z, ytr):
    scaler = StandardScaler()
    Zs = scaler.fit_transform(Z)
    c_min = l1_min_c(Zs, ytr, loss="log") * 1.05
    Cs = np.geomspace(c_min, 1.0, 25)
    entered = np.full(Z.shape[1], len(Cs), dtype=float)
    last_coef = None

    for i, c_val in enumerate(Cs):
        lr = LogisticRegression(
            penalty="l1", solver="liblinear", C=float(c_val),
            class_weight="balanced", random_state=SEED, max_iter=1000
        )
        lr.fit(Zs, ytr)
        last_coef = lr.coef_[0]
        # mark variables that just became non-zero
        mask = (last_coef != 0) & (entered == len(Cs))
        entered[mask] = i

    print("  L1 entered:", int((entered < len(Cs)).sum()), "vars")
    tie = np.abs(last_coef) / (np.abs(last_coef).max() + 1e-12)
    final_score = -entered + tie
    return pd.Series(final_score, index=Z.columns).sort_values(ascending=False)

def rank_rf(Z, ytr):
    rf = RandomForestClassifier(
        n_estimators=400, min_samples_leaf=2, class_weight="balanced",
        random_state=SEED, n_jobs=-1
    )
    rf.fit(Z, ytr)
    return pd.Series(rf.feature_importances_, index=Z.columns).sort_values(ascending=False)

def rank_lgbm(Z, ytr):
    lgbm = LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=31,
        subsample_for_bin=50000, class_weight="balanced",
        random_state=SEED, n_jobs=-1, verbose=-1
    )
    lgbm.fit(Z, ytr)
    gains = lgbm.booster_.feature_importance(importance_type="gain")
    return pd.Series(gains, index=Z.columns).sort_values(ascending=False)

# --- 1. Feature Selection per fold ---
feature_sets = {t: {str(k): {} for k in sizes} for t in techs}
rank_rows = []
t0 = time.time()

for fold_id, (tr, te) in cv_splits(folds):
    pre = build_preprocessor(ftypes, encoding="ordinal").fit(X.iloc[tr])
    Z = pre.transform(X.iloc[tr])
    ytr = y.iloc[tr]

    for t in techs:
        if t == "MI":
            r = rank_mi(Z, ytr)
        elif t == "L1-LR":
            r = rank_l1(Z, ytr)
        elif t == "RF":
            r = rank_rf(Z, ytr)
        else:
            r = rank_lgbm(Z, ytr)

        for rank_idx, (var_name, val) in enumerate(r.items(), start=1):
            rank_rows.append({
                "technique": t,
                "fold": fold_id,
                "variable": var_name,
                "rank": rank_idx,
                "score": val
            })

        for k in sizes:
            feature_sets[t][str(k)][str(fold_id)] = r.index[:k].tolist()

    print(f"Selection fold {fold_id} done ({time.time() - t0:.0f}s)")

pd.DataFrame(rank_rows).to_csv(TAB_DIR / "C_feature_rankings.csv", index=False)
with open(DATA_DIR / "feature_sets_strict.json", "w") as f:
    json.dump(feature_sets, f, indent=1)
print("Saved feature_sets_strict.json")

# GEREKSIZ (yorum satırına alındı): sadece ekrana yazdırıyor, hiçbir çıktı dosyası bunu kullanmıyor.
# # quick look at fold 0 top 10
# print(pd.DataFrame({t: feature_sets[t]["10"]["0"] for t in techs}))

# --- 2. RQ1 Classification ---
models = {
    "LogReg": ("onehot", LogisticRegression(max_iter=5000, C=0.1, class_weight="balanced", random_state=SEED)),
    "RandomForest": ("ordinal", RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=SEED, n_jobs=-1)),
}

def eval_clf(cols, tr, te, m_name):
    enc, base_m = models[m_name]
    pipe = Pipeline([
        ("prep", build_preprocessor(get_types(cols), encoding=enc)),
        ("clf", clone(base_m))
    ])
    pipe.fit(X.iloc[tr], y.iloc[tr])
    probs = pipe.predict_proba(X.iloc[te])[:, 1]
    preds = (probs >= 0.5).astype(int)
    return f1_score(y.iloc[te], preds), roc_auc_score(y.iloc[te], probs)

rows = []
for fold_id, (tr, te) in cv_splits(folds):
    for m_name in models:
        f1, auc = eval_clf(X.columns, tr, te, m_name)
        rows.append({"technique": "Full", "k": X.shape[1], "fold": fold_id, "model": m_name, "F1": f1, "AUC": auc})
        for t in techs:
            for k in sizes:
                cols = feature_sets[t][str(k)][str(fold_id)]
                f1, auc = eval_clf(cols, tr, te, m_name)
                rows.append({"technique": t, "k": k, "fold": fold_id, "model": m_name, "F1": f1, "AUC": auc})
    print(f"Clf fold {fold_id} done ({time.time() - t0:.0f}s)")

res_df = pd.DataFrame(rows)
res_df.to_csv(TAB_DIR / "C_rq1_classification_per_fold.csv", index=False)

summ = res_df.groupby(["model", "technique", "k"])[["F1", "AUC"]].agg(["mean", "std"]).reset_index()
summ.columns = ["model", "technique", "k", "F1_mean", "F1_std", "AUC_mean", "AUC_std"]
full_ref = summ[summ["technique"] == "Full"].set_index("model")
summ["F1_retained_%"] = 100 * summ["F1_mean"] / summ["model"].map(full_ref["F1_mean"])
summ["AUC_retained_%"] = 100 * summ["AUC_mean"] / summ["model"].map(full_ref["AUC_mean"])
summ.round(3).to_csv(TAB_DIR / "C_rq1_classification_summary.csv", index=False)
print(summ.round(3))

# plot classification vs k
colors = {"MI": "#1f77b4", "L1-LR": "#d62728", "RF": "#2ca02c", "LGBM": "#ff7f0e"}
fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
for i, m_name in enumerate(models):
    for j, met in enumerate(["F1", "AUC"]):
        ax = axes[j, i]
        fr = full_ref.loc[m_name]
        ax.axhline(fr[f"{met}_mean"], color="k", ls="--", lw=1.2, label="Full set")
        ax.axhspan(fr[f"{met}_mean"] - fr[f"{met}_std"], fr[f"{met}_mean"] + fr[f"{met}_std"], color="0.85")
        for t in techs:
            d = summ[(summ["model"] == m_name) & (summ["technique"] == t)]
            ax.errorbar(d["k"], d[f"{met}_mean"], yerr=d[f"{met}_std"], marker="o", capsize=3, color=colors[t], label=t)
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels(sizes)
        ax.set_title(f"{m_name} - {met}")
        ax.set_ylabel(met)
        ax.grid(alpha=0.3)
        if j == 1:
            ax.set_xlabel("k")
axes[0, 0].legend(loc="lower right", fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR / "C_rq1_performance_vs_k.png", dpi=300)
plt.close()

# --- 3. RQ1 Clustering ---
def eval_cluster(cols, tr, n_clust):
    pre = build_preprocessor(get_types(cols), encoding="ordinal", scale=True)
    Z = pre.fit_transform(X.iloc[tr])
    km = KMeans(n_clusters=n_clust, n_init=10, random_state=SEED)
    labels = km.fit_predict(Z)
    sil = silhouette_score(Z, labels, sample_size=5000, random_state=SEED)
    db = davies_bouldin_score(Z, labels)
    return sil, db

_, (tr0, _) = next(cv_splits(folds))
k_sil = {}
for n_c in range(2, 9):
    k_sil[n_c] = eval_cluster(X.columns, tr0, n_c)[0]
best_k_clust = max(k_sil, key=k_sil.get)
print("Chosen K_CLUST:", best_k_clust)

c_rows = []
for fold_id, (tr, te) in cv_splits(folds):
    sil, db = eval_cluster(X.columns, tr, best_k_clust)
    c_rows.append({"technique": "Full", "k": X.shape[1], "fold": fold_id, "Silhouette": sil, "DaviesBouldin": db})
    for t in techs:
        for k in sizes:
            cols = feature_sets[t][str(k)][str(fold_id)]
            sil, db = eval_cluster(cols, tr, best_k_clust)
            c_rows.append({"technique": t, "k": k, "fold": fold_id, "Silhouette": sil, "DaviesBouldin": db})

clus_df = pd.DataFrame(c_rows)
clus_sum = clus_df.groupby(["technique", "k"])[["Silhouette", "DaviesBouldin"]].agg(["mean", "std"]).reset_index()
clus_sum.columns = ["technique", "k", "Silhouette_mean", "Silhouette_std", "DaviesBouldin_mean", "DaviesBouldin_std"]
clus_sum.round(3).to_csv(TAB_DIR / "C_rq1_clustering_summary.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
cf = clus_sum[clus_sum["technique"] == "Full"].iloc[0]
for ax, met in zip(axes, ["Silhouette", "DaviesBouldin"]):
    ax.axhline(cf[f"{met}_mean"], color="k", ls="--", lw=1.2, label="Full set")
    for t in techs:
        d = clus_sum[clus_sum["technique"] == t]
        ax.errorbar(d["k"], d[f"{met}_mean"], yerr=d[f"{met}_std"], marker="o", capsize=3, color=colors[t], label=t)
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels(sizes)
    ax.set_title(f"K-Means (k={best_k_clust}) - {met}")
    ax.set_xlabel("k")
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR / "C_rq1_clustering_vs_k.png", dpi=300)
plt.close()

print("Done 02_feature_selection.py")
