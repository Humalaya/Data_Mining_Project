# %% [markdown]
# # 02 – Feature selection and RQ1 experiment (Person C)
#
# **RQ1:** Do smaller, interpretable feature sets perform as well as the full feature set?
#
# * 3 selection techniques: **Mutual Information** (filter), **L1-penalised Logistic Regression** (embedded),
#   **Random Forest impurity importance** (tree-based).
# * Set sizes k = 10, 25, 50, 100.
# * Selection is done **separately on the training part of every CV fold** (shared `folds.csv`), inside the same
#   preprocessing that Person A defined (`preprocess.py`: median / mode imputation fitted on the training fold only).
# * Output: `data/feature_sets.json` → `{technique: {k: {fold: [variables]}}}` for Persons B and D.
# * Then: full set vs. reduced sets with the same folds (classification F1 / ROC AUC, clustering Silhouette / Davies–Bouldin).
#
# random_state = 42 everywhere.

# %%
import sys, json, time, warnings
warnings.filterwarnings("ignore", category=FutureWarning)   # sklearn 1.10 deprecation notices (C, liblinear)
warnings.filterwarnings("ignore", message="Found unknown categories")   # rare test-fold levels -> infrequent / zeros (expected)
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")   # script: save figures to files, no windows
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score, roc_auc_score, silhouette_score, davies_bouldin_score

ROOT = Path(__file__).resolve().parent.parent   # project root, wherever the script is run from
from preprocess import load_inputs, cv_splits, build_preprocessor, SEED

FIG, TAB, DATA = ROOT / "figures", ROOT / "tables", ROOT / "data"
for d in (FIG, TAB, DATA):
    d.mkdir(exist_ok=True)
SIZES = [10, 25, 50, 100]
TECHS = ["MI", "L1-LR", "RF"]

# Exact duplicate columns (A's variable_audit 'identical_to') are dropped: they carry no extra information and
# would make the selection (and the Jaccard stability in E1) arbitrary between interchangeable copies.
X, y, folds, ftypes = load_inputs(str(ROOT / "data"), drop_identical_duplicates=True)
# flrsh6to17ct = count of flourishing items (age 6-17). A excluded its 0-5 twin (flrsh0to5ct) as a hidden proxy
# of the target but kept this one; it is dropped here for consistency (univariate AUC only 0.53, so impact is small).
X = X.drop(columns=["flrsh6to17ct"])
ftypes = {t: [c for c in cols if c in X.columns] for t, cols in ftypes.items()}
print("X:", X.shape, "| numeric:", len(ftypes["numeric"]), "| categorical:", len(ftypes["categorical"]),
      "| flourishing rate:", round(y.mean(), 3))

# %% [markdown]
# ## 1. Selection techniques
# Every technique returns a full **ranking** of the variables, fitted on the training fold only; the top-k of
# that ranking is the set of size k (so the sets are nested: top-10 ⊂ top-25 ⊂ …).
#
# * **MI** – `mutual_info_classif` between each imputed variable and the target (categorical survey codes treated as discrete).
# * **L1-LR** – Lasso path: L1 logistic regression on standardised variables over 30 values of C (weak → strong);
#   variables are ranked by the C at which they first get a non-zero coefficient (earlier = more important),
#   ties broken by |coefficient| at the largest C.
# * **RF** – mean decrease in impurity of a 500-tree Random Forest.

# %%
def impute(Xtr):
    """A's preprocessor (ordinal encoding keeps one column per variable, so names stay the original codes)."""
    pre = build_preprocessor(ftypes, encoding="ordinal").fit(Xtr)
    return pre, pre.transform(Xtr)


def rank_mi(Z, ytr):
    disc = np.isin(Z.columns, ftypes["categorical"])
    s = mutual_info_classif(Z, ytr, discrete_features=disc, random_state=SEED)
    return pd.Series(s, index=Z.columns).sort_values(ascending=False)


def rank_l1(Z, ytr, Cs=np.logspace(-3, 0, 30)):
    Zs = StandardScaler().fit_transform(Z)
    entry = pd.Series(len(Cs), index=Z.columns, dtype=float)          # never entered -> last
    for i, C in enumerate(Cs):
        coef = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=C, random_state=SEED,
                                  max_iter=2000).fit(Zs, ytr).coef_[0]
        nz = (coef != 0) & (entry == len(Cs)).values
        entry[nz] = i
    print(f"  L1 path: {(entry < len(Cs)).sum()} variables entered by C={Cs[-1]}")
    last = np.abs(coef)
    score = -entry + last / (last.max() + 1e-12)                       # entry order first, |coef| tie-break
    return pd.Series(score, index=Z.columns).sort_values(ascending=False)


def rank_rf(Z, ytr):
    rf = RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1).fit(Z, ytr)
    return pd.Series(rf.feature_importances_, index=Z.columns).sort_values(ascending=False)


RANKERS = {"MI": rank_mi, "L1-LR": rank_l1, "RF": rank_rf}

# %%
feature_sets = {t: {str(k): {} for k in SIZES} for t in TECHS}
rankings = []
t0 = time.time()
for k_fold, (tr, te) in cv_splits(folds):
    _, Z = impute(X.iloc[tr])
    for t, fn in RANKERS.items():
        r = fn(Z, y.iloc[tr])
        rankings.append(pd.DataFrame({"technique": t, "fold": k_fold, "variable": r.index,
                                      "rank": np.arange(1, len(r) + 1), "score": r.values}))
        for k in SIZES:
            feature_sets[t][str(k)][str(k_fold)] = r.index[:k].tolist()
    print(f"fold {k_fold} done ({time.time() - t0:.0f}s)")

rankings = pd.concat(rankings, ignore_index=True)
rankings.to_csv(TAB / "C_feature_rankings.csv", index=False)
with open(DATA / "feature_sets.json", "w") as f:
    json.dump(feature_sets, f, indent=1)

# self-check: every set has the right size, no duplicates, only existing columns, nested sizes
for t in TECHS:
    for k_fold in map(str, sorted(folds.fold.unique())):
        prev = set()
        for k in SIZES:
            s = feature_sets[t][str(k)][k_fold]
            assert len(s) == len(set(s)) == k and set(s) <= set(X.columns) and prev <= set(s)
            prev = set(s)
print("feature_sets.json written and checked")

# %% [markdown]
# Top-10 variables per technique (fold 0), for a first look:

# %%
print(pd.DataFrame({t: feature_sets[t]["10"]["0"] for t in TECHS}).to_string())

# %% [markdown]
# ## 2. RQ1 – classification: full set vs. reduced sets
# Same folds, same preprocessing, two representative models (B runs the full algorithm list with
# `evaluate(feature_list)`; these two are enough to draw the RQ1 curve):
#
# * Logistic Regression (one-hot + scaling, `class_weight='balanced'`)
# * Random Forest (ordinal codes, 500 trees, `class_weight='balanced'`)
#
# For a reduced set in fold *f*, only the variables selected on fold *f*'s training part are used.

# %%
MODELS = {
    "LogReg": ("onehot", LogisticRegression(max_iter=5000, C=0.1, class_weight="balanced", random_state=SEED)),
    "RandomForest": ("ordinal", RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                                       random_state=SEED, n_jobs=-1)),
}


def sub_types(cols):
    return {"numeric": [c for c in ftypes["numeric"] if c in cols],
            "categorical": [c for c in ftypes["categorical"] if c in cols]}


def run(cols, tr, te, model_name):
    enc, model = MODELS[model_name]
    pipe = Pipeline([("prep", build_preprocessor(sub_types(set(cols)), encoding=enc)), ("clf", clone(model))])
    pipe.fit(X.iloc[tr], y.iloc[tr])
    p = pipe.predict_proba(X.iloc[te])[:, 1]
    return f1_score(y.iloc[te], p >= 0.5), roc_auc_score(y.iloc[te], p)


rows = []
for k_fold, (tr, te) in cv_splits(folds):
    for m in MODELS:
        f1, auc = run(X.columns, tr, te, m)
        rows.append(dict(technique="Full", k=X.shape[1], fold=k_fold, model=m, F1=f1, AUC=auc))
        for t in TECHS:
            for k in SIZES:
                f1, auc = run(feature_sets[t][str(k)][str(k_fold)], tr, te, m)
                rows.append(dict(technique=t, k=k, fold=k_fold, model=m, F1=f1, AUC=auc))
    print(f"fold {k_fold} done ({time.time() - t0:.0f}s)")
res = pd.DataFrame(rows)
res.to_csv(TAB / "C_rq1_classification_per_fold.csv", index=False)

# %%
summ = res.groupby(["model", "technique", "k"])[["F1", "AUC"]].agg(["mean", "std"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ = summ.reset_index()
full = summ[summ.technique == "Full"].set_index("model")
for m_ in ["F1", "AUC"]:
    summ[f"{m_}_retained_%"] = 100 * summ[f"{m_}_mean"] / summ.model.map(full[f"{m_}_mean"])
summ.round(3).to_csv(TAB / "C_rq1_classification_summary.csv", index=False)
print(summ.round(3).to_string())

# %% [markdown]
# **Figure (C-Fig RQ1-a).** F1 and ROC AUC against the number of variables; one line per technique,
# the dashed horizontal line is the full set (± 1 SD band over the 5 folds).

# %%
fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
colors = {"MI": "#1f77b4", "L1-LR": "#d62728", "RF": "#2ca02c"}
for i, m in enumerate(MODELS):
    for j, met in enumerate(["F1", "AUC"]):
        ax = axes[j, i]
        fr = full.loc[m]
        ax.axhline(fr[f"{met}_mean"], color="k", ls="--", lw=1.2, label=f"Full set ({X.shape[1]} vars)")
        ax.axhspan(fr[f"{met}_mean"] - fr[f"{met}_std"], fr[f"{met}_mean"] + fr[f"{met}_std"], color="0.85")
        for t in TECHS:
            d = summ[(summ.model == m) & (summ.technique == t)]
            ax.errorbar(d.k, d[f"{met}_mean"], yerr=d[f"{met}_std"], marker="o", capsize=3, color=colors[t], label=t)
        ax.set_xscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels(SIZES)
        ax.set_title(f"{m} – {met}"); ax.set_ylabel(met); ax.grid(alpha=.3)
        if j == 1: ax.set_xlabel("Number of selected variables (k)")
axes[0, 0].legend(loc="lower right", fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "C_rq1_performance_vs_k.png", dpi=300); plt.close()

# %% [markdown]
# ## 3. RQ1 – clustering: full set vs. reduced sets
# K-Means on standardised, imputed variables (label not used). k chosen once by Silhouette on the full set
# (k = 2…8) and then kept fixed so the sets are compared at the same number of clusters. For each fold the
# clustering uses that fold's training rows and that fold's selected variables; metrics are averaged over folds.
#
# *Caveat:* Silhouette tends to rise as the dimension falls, so a better Silhouette on a small set partly reflects
# fewer dimensions, not only "better" clusters. Person D's `cluster_results.csv` (more algorithms) can replace this table.

# %%
def cluster_scores(cols, tr, n_clusters):
    pre = build_preprocessor(sub_types(set(cols)), encoding="ordinal", scale=True)
    Z = StandardScaler().fit_transform(pre.fit_transform(X.iloc[tr]))
    lab = KMeans(n_clusters=n_clusters, n_init=10, random_state=SEED).fit_predict(Z)
    return silhouette_score(Z, lab, random_state=SEED), davies_bouldin_score(Z, lab)

tr0 = next(cv_splits(folds))[1][0]
k_sil = {n: cluster_scores(X.columns, tr0, n)[0] for n in range(2, 9)}
K_CLUST = max(k_sil, key=k_sil.get)
print("Silhouette on full set by k:", {n: round(v, 3) for n, v in k_sil.items()}, "-> k =", K_CLUST)

crow = []
for k_fold, (tr, te) in cv_splits(folds):
    sil, db = cluster_scores(X.columns, tr, K_CLUST)
    crow.append(dict(technique="Full", k=X.shape[1], fold=k_fold, Silhouette=sil, DaviesBouldin=db))
    for t in TECHS:
        for k in SIZES:
            sil, db = cluster_scores(feature_sets[t][str(k)][str(k_fold)], tr, K_CLUST)
            crow.append(dict(technique=t, k=k, fold=k_fold, Silhouette=sil, DaviesBouldin=db))
clus = pd.DataFrame(crow).groupby(["technique", "k"])[["Silhouette", "DaviesBouldin"]].agg(["mean", "std"])
clus.columns = [f"{a}_{b}" for a, b in clus.columns]
clus = clus.reset_index()
clus.round(3).to_csv(TAB / "C_rq1_clustering_summary.csv", index=False)
print(clus.round(3).to_string())

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
cf = clus[clus.technique == "Full"].iloc[0]
for ax, met, better in zip(axes, ["Silhouette", "DaviesBouldin"], ["higher = better", "lower = better"]):
    ax.axhline(cf[f"{met}_mean"], color="k", ls="--", lw=1.2, label="Full set")
    for t in TECHS:
        d = clus[clus.technique == t]
        ax.errorbar(d.k, d[f"{met}_mean"], yerr=d[f"{met}_std"], marker="o", capsize=3, color=colors[t], label=t)
    ax.set_xscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels(SIZES)
    ax.set_title(f"K-Means (k={K_CLUST}) – {met} ({better})"); ax.set_xlabel("Number of selected variables"); ax.grid(alpha=.3)
axes[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "C_rq1_clustering_vs_k.png", dpi=300); plt.close()

# %% [markdown]
# ## 4. RQ1 answer (numbers used in the report)

# %%
best = (summ[summ.technique != "Full"].sort_values("F1_mean", ascending=False)
        .groupby("model").head(1)[["model", "technique", "k", "F1_mean", "AUC_mean", "F1_retained_%", "AUC_retained_%"]])
print("Best reduced set per model:\n", best.round(3).to_string(index=False))
for m in MODELS:
    for k in SIZES:
        d = summ[(summ.model == m) & (summ.k == k) & (summ.technique != "Full")]
        b = d.loc[d.F1_mean.idxmax()]
        print(f"{m:12s} k={k:3d}: best={b.technique:5s} F1 {b.F1_mean:.3f} ({b['F1_retained_%']:.1f}% of full), "
              f"AUC {b.AUC_mean:.3f} ({b['AUC_retained_%']:.1f}% of full)")
