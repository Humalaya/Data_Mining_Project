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

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, calinski_harabasz_score,
    adjusted_rand_score, normalized_mutual_info_score
)

from preprocess import load_inputs, cv_splits, build_preprocessor, SEED

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
TAB_DIR = ROOT / "tables"
DATA_DIR = ROOT / "data"
FIG_DIR.mkdir(exist_ok=True)
TAB_DIR.mkdir(exist_ok=True)

X, y, folds, ftypes = load_inputs(str(DATA_DIR))

# sample 8000 rows so Agglomerative doesn't blow up RAM
rng = np.random.default_rng(SEED)
idx = np.sort(rng.choice(len(X), min(8000, len(X)), replace=False))
X = X.iloc[idx].reset_index(drop=True)
y = y.iloc[idx].reset_index(drop=True)
folds = folds.iloc[idx].reset_index(drop=True)
print("Sampled X:", X.shape)

def get_types(cols):
    c_set = set(cols)
    return {
        "numeric": [c for c in ftypes["numeric"] if c in c_set],
        "categorical": [c for c in ftypes["categorical"] if c in c_set],
    }

def prep_data(cols, rows):
    pre = build_preprocessor(get_types(cols), encoding="ordinal").fit(X.iloc[rows])
    Zdf = pre.transform(X.iloc[rows])
    Z = StandardScaler().fit_transform(Zdf)
    return Zdf, Z

def run_algo(algo, n, Z):
    if algo == "KMeans":
        m = KMeans(n_clusters=n, n_init=10, random_state=SEED)
        return m.fit_predict(Z), m.inertia_
    elif algo == "Agglomerative":
        m = AgglomerativeClustering(n_clusters=n, linkage="ward")
        return m.fit_predict(Z), np.nan
    else:
        m = GaussianMixture(n_components=n, covariance_type="diag", n_init=3, random_state=SEED)
        return m.fit_predict(Z), np.nan

def get_scores(Z, labels, y_true):
    return {
        "Silhouette": silhouette_score(Z, labels, random_state=SEED),
        "DaviesBouldin": davies_bouldin_score(Z, labels),
        "CalinskiHarabasz": calinski_harabasz_score(Z, labels),
        "ARI": adjusted_rand_score(y_true, labels),
        "NMI": normalized_mutual_info_score(y_true, labels),
    }

algos = ["KMeans", "Agglomerative", "GMM"]

# --- 1. Pick k per algorithm ---
Zdf_all, Z_all = prep_data(X.columns, np.arange(len(X)))
sel_rows = []
for algo in algos:
    for n in range(2, 9):
        lab, inertia = run_algo(algo, n, Z_all)
        sel_rows.append({
            "algorithm": algo,
            "n_clusters": n,
            "Silhouette": silhouette_score(Z_all, lab, random_state=SEED),
            "inertia": inertia
        })

sel_df = pd.DataFrame(sel_rows)
sel_df.round(4).to_csv(TAB_DIR / "D_k_selection.csv", index=False)

n_clust = {}
for algo in algos:
    sub = sel_df[sel_df["algorithm"] == algo]
    best_n = int(sub.loc[sub["Silhouette"].idxmax(), "n_clusters"])
    n_clust[algo] = best_n
print("Chosen k:", n_clust)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
km = sel_df[sel_df["algorithm"] == "KMeans"]
axes[0].plot(km["n_clusters"], km["inertia"], "o-", color="k")
axes[0].set_title("Elbow - KMeans inertia")
axes[0].set_ylabel("Inertia")
for algo in algos:
    d = sel_df[sel_df["algorithm"] == algo]
    axes[1].plot(d["n_clusters"], d["Silhouette"], "o-", label=algo)
axes[1].set_title("Silhouette")
axes[1].legend(fontsize=8)
for ax in axes:
    ax.set_xlabel("n_clusters")
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "D_k_selection.png", dpi=300)
plt.close()

# --- 2. Final full clustering ---
all_labels = {}
metric_rows = []
size_rows = []
for algo in algos:
    n = n_clust[algo]
    lab, _ = run_algo(algo, n, Z_all)
    all_labels[algo] = lab
    row = {"algorithm": algo, "n_clusters": n}
    row.update(get_scores(Z_all, lab, y))
    metric_rows.append(row)
    for c in range(n):
        mask = (lab == c)
        size_rows.append({
            "algorithm": algo,
            "cluster": c,
            "size": int(mask.sum()),
            "share": float(mask.mean()),
            "flourishing_rate": float(y[mask].mean())
        })

metrics_df = pd.DataFrame(metric_rows)
sizes_df = pd.DataFrame(size_rows)
metrics_df.round(4).to_csv(TAB_DIR / "D_cluster_metrics_full.csv", index=False)
sizes_df.round(4).to_csv(TAB_DIR / "D_cluster_sizes_flourishing.csv", index=False)

fig, axes = plt.subplots(1, len(algos), figsize=(4 * len(algos), 3.8), sharey=True)
for ax, algo in zip(axes, algos):
    d = sizes_df[sizes_df["algorithm"] == algo]
    bars = ax.bar(d["cluster"].astype(str), d["flourishing_rate"], color="#2ca02c")
    ax.bar_label(bars, labels=[f"n={s}" for s in d["size"]], fontsize=8)
    ax.axhline(y.mean(), color="k", ls="--", lw=1)
    ax.set_title(f"{algo} (k={n_clust[algo]})")
    ax.set_xlabel("Cluster")
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("Flourishing rate")
axes[0].set_ylim(0, 1)
plt.tight_layout()
plt.savefig(FIG_DIR / "D_flourishing_by_cluster.png", dpi=300)
plt.close()

# --- 3. Cluster profiles for best Silhouette algo ---
best_algo = metrics_df.sort_values("Silhouette", ascending=False)["algorithm"].iloc[0]
zdf_temp = pd.DataFrame(Z_all, columns=Zdf_all.columns)
prof = zdf_temp.groupby(all_labels[best_algo]).mean().T
prof.columns = [f"Cluster {c} (n={(all_labels[best_algo] == c).sum()})" for c in prof.columns]
prof["spread"] = prof.max(axis=1) - prof.min(axis=1)
prof = prof.sort_values("spread", ascending=False)
prof.round(3).to_csv(TAB_DIR / "D_cluster_profiles.csv", index_label="variable")

top20 = prof.head(20).drop(columns="spread")
fig, ax = plt.subplots(figsize=(1.6 * top20.shape[1] + 3, 7))
lim = np.abs(top20.values).max()
im = ax.imshow(top20.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
ax.set_xticks(range(top20.shape[1]))
ax.set_xticklabels(top20.columns, fontsize=8)
ax.set_yticks(range(len(top20)))
ax.set_yticklabels(top20.index, fontsize=8)
for i in range(top20.shape[0]):
    for j in range(top20.shape[1]):
        ax.text(j, i, f"{top20.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
plt.colorbar(im, ax=ax, label="Mean standardised value")
ax.set_title(f"Cluster profiles - {best_algo}")
plt.tight_layout()
plt.savefig(FIG_DIR / "D_cluster_profiles_heatmap.png", dpi=300)
plt.close()

# --- 4. RQ1 reduced sets ---
with open(DATA_DIR / "feature_sets.json") as f:
    fs = json.load(f)

t0 = time.time()
out = []
for fold_id, (tr, te) in cv_splits(folds):
    sets = [("Full", X.shape[1], list(X.columns))]
    for t in fs:
        for k in fs[t]:
            sets.append((t, int(k), fs[t][k][str(fold_id)]))

    for tech, k, cols in sets:
        _, Zf = prep_data(cols, tr)
        for algo in algos:
            lab, _ = run_algo(algo, n_clust[algo], Zf)
            row = {"algorithm": algo, "n_clusters": n_clust[algo], "technique": tech, "k": k, "fold": fold_id}
            row.update(get_scores(Zf, lab, y.iloc[tr]))
            out.append(row)
    print(f"Clustering fold {fold_id} done ({time.time() - t0:.0f}s)")

res_df = pd.DataFrame(out)
res_df.to_csv(TAB_DIR / "cluster_results.csv", index=False)

s_cols = ["Silhouette", "DaviesBouldin", "CalinskiHarabasz", "ARI", "NMI"]
summ = res_df.groupby(["algorithm", "technique", "k"])[s_cols].agg(["mean", "std"]).reset_index()
summ.columns = ["algorithm", "technique", "k"] + [f"{c}_{s}" for c in s_cols for s in ["mean", "std"]]
summ.round(4).to_csv(TAB_DIR / "D_cluster_results_summary.csv", index=False)

colors = {"MI": "#1f77b4", "L1-LR": "#d62728", "RF": "#2ca02c"}
sizes = sorted({int(k) for t in fs for k in fs[t]})
fig, axes = plt.subplots(2, len(algos), figsize=(4.2 * len(algos), 7), sharex=True)
for i, algo in enumerate(algos):
    for j, met in enumerate(["Silhouette", "DaviesBouldin"]):
        ax = axes[j, i]
        d = summ[summ["algorithm"] == algo]
        ax.axhline(d[d["technique"] == "Full"][f"{met}_mean"].iloc[0], color="k", ls="--", lw=1.2, label="Full set")
        for t in fs:
            e = d[d["technique"] == t]
            ax.errorbar(e["k"], e[f"{met}_mean"], yerr=e[f"{met}_std"], marker="o", capsize=3, color=colors.get(t), label=t)
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels(sizes)
        ax.grid(alpha=0.3)
        ax.set_title(f"{algo} (k={n_clust[algo]}) - {met}")
        if j == 1:
            ax.set_xlabel("k")
axes[0, 0].legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR / "D_rq1_clustering_vs_k.png", dpi=300)
plt.close()

print("Done 04_clustering.py")
