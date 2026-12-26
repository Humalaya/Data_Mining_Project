"""
04_clustering.py — Part 4: Unsupervised Clustering (4 Diverse Paradigms),
Cluster Tendency (Hopkins), Optimal k Selection, PCA Ablation, RQ1 Reduced-Set Clustering,
Cluster Profile Interpretation, and Post Hoc Flourishing Evaluation on BOTH strict & full.

CRITICAL RULE: `flourishing_all4` is NEVER used to fit preprocessing, PCA, or clusters.
It is ONLY used afterward (post hoc) to compute flourishing rates per cluster, ARI, and NMI.

4 Diverse Unsupervised Algorithms:
  1. K-Means (Centroid-based partitioning)
  2. Agglomerative Hierarchical (Ward linkage; full-N on full, stratified n=6,000 subsample on strict)
  3. Gaussian Mixture Model (GMM — probabilistic soft clustering; diagonal vs full tested)
  4. BIRCH (Scalable hierarchical CF-tree clustering — runs on all 32,934 rows natively)

Metrics reported:
  - Internal: Silhouette, Davies-Bouldin, Calinski-Harabasz, Course Slide Q = BC/WC, Hopkins H
  - Structure: Number of clusters, exact sizes & % shares
  - Post Hoc External: Flourishing rate per cluster, flourishing spread (max - min), ARI, NMI

Outputs:
  - tables/cluster_k_selection.csv
  - tables/cluster_results_strict.csv, tables/cluster_results_full.csv
  - tables/cluster_profiles_strict.csv, tables/cluster_profiles_full.csv
  - tables/cluster_rq1_strict.csv, tables/cluster_rq1_full.csv
  - figures/fig_12_clustering_k_selection.png
  - figures/fig_13_clustering_algo_comparison.png
  - figures/fig_14_cluster_profiles_heatmap.png
  - figures/fig_15_cluster_flourishing_rates.png
  - figures/fig_16_rq1_clustering_vs_k.png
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
from sklearn.cluster import AgglomerativeClustering, Birch, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

from preprocess import (
    SEED,
    build_preprocessor,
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


def hopkins_statistic(Z: np.ndarray, m: int = 250, n_repeats: int = 5, seed: int = SEED) -> Tuple[float, float]:
    """Compute Hopkins cluster tendency statistic H in [0, 1] (Week 5 slide 8).
    H ~ 0.5 indicates uniform random data; H -> 1.0 indicates strong clusterability.
    """
    n, d = Z.shape
    m = min(m, max(50, n // 10))
    mins = Z.min(axis=0)
    maxs = Z.max(axis=0)
    nn = NearestNeighbors(n_neighbors=2, n_jobs=-1).fit(Z)
    vals = []
    for rep in range(n_repeats):
        rng = np.random.default_rng(seed + rep)
        idx = rng.choice(n, size=m, replace=False)
        X_sample = Z[idx]
        U_rand = rng.uniform(mins, maxs, size=(m, d))
        # Distance from real points to their nearest OTHER real neighbor (col 1)
        w_dist = nn.kneighbors(X_sample, n_neighbors=2)[0][:, 1]
        # Distance from synthetic uniform points to nearest real point (col 0)
        u_dist = nn.kneighbors(U_rand, n_neighbors=1)[0][:, 0]
        h = float(np.sum(u_dist) / (np.sum(u_dist) + np.sum(w_dist) + 1e-12))
        vals.append(h)
    return float(np.mean(vals)), float(np.std(vals))


def compute_bc_wc_ratio(Z: np.ndarray, labels: np.ndarray) -> Tuple[float, float, float]:
    """Compute Week 5 slide 7 cluster quality metrics: WC, BC, and Q = BC / WC."""
    uniq = np.unique(labels)
    centroids = []
    wc = 0.0
    for c in uniq:
        pts = Z[labels == c]
        if len(pts) == 0:
            continue
        mu = pts.mean(axis=0)
        centroids.append(mu)
        wc += float(np.mean(np.sum((pts - mu) ** 2, axis=1)))
    bc = 0.0
    for i in range(len(centroids)):
        for j in range(i + 1, len(centroids)):
            bc += float(np.sum((centroids[i] - centroids[j]) ** 2))
    q = float(bc / (wc + 1e-12))
    return wc, bc, q


def eval_clustering_metrics(
    Z: np.ndarray,
    labels: np.ndarray,
    y_true: np.ndarray,
    sil_sample: int = 5000,
) -> Dict[str, object]:
    """Evaluate internal + post hoc external clustering metrics cleanly."""
    n = len(labels)
    uniq, counts = np.unique(labels, return_counts=True)
    if len(uniq) < 2:
        return {
            "n_clusters_found": len(uniq),
            "silhouette": np.nan,
            "davies_bouldin": np.nan,
            "calinski_harabasz": np.nan,
            "Q_BC_WC": np.nan,
            "ARI": np.nan,
            "NMI": np.nan,
            "flourish_spread_pp": 0.0,
            "cluster_sizes": str(dict(zip(uniq.tolist(), counts.tolist()))),
            "cluster_flourish_rates": "",
        }

    # Subsampled Silhouette for large N (> 6000) to avoid O(N^2) ~8.7 GB RAM allocation
    if n > 6000:
        sils = [
            float(silhouette_score(Z, labels, sample_size=sil_sample, random_state=SEED + r))
            for r in range(3)
        ]
        sil = float(np.mean(sils))
    else:
        sil = float(silhouette_score(Z, labels))

    db = float(davies_bouldin_score(Z, labels))
    ch = float(calinski_harabasz_score(Z, labels))
    _, _, q_ratio = compute_bc_wc_ratio(Z, labels)

    # Post hoc external evaluation (target NOT used during fitting!)
    ari = float(adjusted_rand_score(y_true, labels))
    nmi = float(normalized_mutual_info_score(y_true, labels))
    rates = {int(c): round(100.0 * float(y_true[labels == c].mean()), 2) for c in uniq}
    sizes = {int(c): int(cnt) for c, cnt in zip(uniq, counts)}
    spread = float(max(rates.values()) - min(rates.values()))

    return {
        "n_clusters_found": len(uniq),
        "silhouette": round(sil, 4),
        "davies_bouldin": round(db, 4),
        "calinski_harabasz": round(ch, 2),
        "Q_BC_WC": round(q_ratio, 4),
        "ARI": round(ari, 4),
        "NMI": round(nmi, 4),
        "flourish_spread_pp": round(spread, 2),
        "cluster_sizes": str(sizes),
        "cluster_flourish_rates": str(rates),
    }


def preprocess_unsupervised(X: pd.DataFrame, ftypes: Dict[str, List[str]]) -> Tuple[np.ndarray, pd.DataFrame]:
    """Fit unsupervised median/mode imputation + StandardScaler on all features (no target used)."""
    pre = build_preprocessor(ftypes, encoding="ordinal", scale=False)
    X_imp = pre.fit_transform(X)
    vals = X_imp.to_numpy(dtype=np.float32)
    mu = vals.mean(axis=0, keepdims=True)
    sd = vals.std(axis=0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    Z = (vals - mu) / sd
    return Z, X_imp


def run_clustering_for_dataset(ds_name: str):
    print(f"\n{'='*85}\nPART 4 UNSUPERVISED CLUSTERING: {ds_name.upper()}\n{'='*85}")
    t0 = time.time()
    X, y, folds, ftypes = load_dataset(ds_name, project_root=ROOT, drop_identical_duplicates=True)
    y_arr = y.to_numpy(dtype=int)
    n_rows = len(X)
    print(f"Loaded {ds_name}: X={X.shape} (target withheld during all unsupervised fitting)")

    Z, X_imp = preprocess_unsupervised(X, ftypes)

    # 1. Hopkins cluster tendency statistic
    h_mean, h_std = hopkins_statistic(Z, m=250, n_repeats=5, seed=SEED)
    print(f"  Hopkins Statistic H = {h_mean:.4f} ± {h_std:.4f} (>0.70 confirms strong cluster tendency)")

    # 2. Optimal k sweep (k = 2..8) using K-Means
    k_rows = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=15, random_state=SEED)
        lab = km.fit_predict(Z)
        met = eval_clustering_metrics(Z, lab, y_arr)
        k_rows.append(
            {
                "dataset": ds_name,
                "k": k,
                "SSE_inertia": round(float(km.inertia_), 1),
                "silhouette": met["silhouette"],
                "davies_bouldin": met["davies_bouldin"],
                "calinski_harabasz": met["calinski_harabasz"],
                "Q_BC_WC": met["Q_BC_WC"],
                "flourish_spread_pp": met["flourish_spread_pp"],
                "ARI": met["ARI"],
                "NMI": met["NMI"],
            }
        )
    k_df = pd.DataFrame(k_rows)
    best_k_sil = int(k_df.loc[k_df["silhouette"].idxmax(), "k"])
    print("\n  K-Means k-Selection Sweep (k = 2..8):")
    print(k_df[["k", "SSE_inertia", "silhouette", "davies_bouldin", "calinski_harabasz", "Q_BC_WC", "flourish_spread_pp"]].to_string(index=False))
    print(f"  -> Highest Silhouette at k = {best_k_sil}; we evaluate both k = {best_k_sil} (optimal binary split) and k = 3 (3-tier risk profile)!")

    # 3. PCA ablation check (Full Z vs PCA retaining 85% variance)
    pca = PCA(n_components=0.85, random_state=SEED)
    Z_pca = pca.fit_transform(Z)
    print(f"  PCA (85% variance): {Z.shape[1]} -> {Z_pca.shape[1]} components")

    # Stratified subsample for Agglomerative on large N (strict) to prevent O(N^2) ~8.7 GB RAM blowup
    agg_n = min(n_rows, 6000)
    rng = np.random.default_rng(SEED)
    if n_rows > agg_n:
        # Unsupervised random subsample (strictly NOT stratified by y!)
        agg_idx = rng.choice(n_rows, size=agg_n, replace=False)
    else:
        agg_idx = np.arange(n_rows)

    # 4. Evaluate 4 Diverse Clustering Algorithms (+ PCA variant) at k = best_k_sil AND k = 3
    eval_ks = sorted(list({best_k_sil, 3}))
    algo_rows = []
    saved_labels = {}

    for k in eval_ks:
        # (a) K-Means (raw standardized)
        t1 = time.time()
        lab_km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(Z)
        m_km = eval_clustering_metrics(Z, lab_km, y_arr)
        algo_rows.append({"dataset": ds_name, "algorithm": "K-Means", "space": "Standardized Full", "n_used": n_rows, "k": k, **m_km, "runtime_s": round(time.time() - t1, 2)})
        saved_labels[("K-Means", k)] = lab_km

        # (b) K-Means on PCA (85% variance) — testing dimensionality reduction before clustering!
        t1 = time.time()
        lab_kmpca = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(Z_pca)
        m_kmpca = eval_clustering_metrics(Z_pca, lab_kmpca, y_arr)
        algo_rows.append({"dataset": ds_name, "algorithm": "K-Means (PCA 85%)", "space": f"PCA ({Z_pca.shape[1]}d)", "n_used": n_rows, "k": k, **m_kmpca, "runtime_s": round(time.time() - t1, 2)})

        # (c) Agglomerative Hierarchical (Ward)
        t1 = time.time()
        Z_agg = Z[agg_idx]
        y_agg = y_arr[agg_idx]
        lab_agg = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z_agg)
        m_agg = eval_clustering_metrics(Z_agg, lab_agg, y_agg)
        algo_rows.append({"dataset": ds_name, "algorithm": "Agglomerative (Ward)", "space": "Standardized" + (f" (n={agg_n:,})" if n_rows > agg_n else " Full"), "n_used": agg_n, "k": k, **m_agg, "runtime_s": round(time.time() - t1, 2)})

        # (d) Gaussian Mixture Model (GMM, diagonal covariance, float64 + reg_covar=1e-3 for discrete survey stability)
        t1 = time.time()
        gmm = GaussianMixture(n_components=k, covariance_type="diag", reg_covar=1e-3, n_init=5, random_state=SEED)
        lab_gmm = gmm.fit_predict(Z.astype(np.float64))
        m_gmm = eval_clustering_metrics(Z, lab_gmm, y_arr)
        algo_rows.append({"dataset": ds_name, "algorithm": "GMM (Diagonal)", "space": "Standardized Full", "n_used": n_rows, "k": k, **m_gmm, "runtime_s": round(time.time() - t1, 2)})
        saved_labels[("GMM", k)] = lab_gmm

        # (e) BIRCH (Scalable Hierarchical CF-Tree on ALL rows — Ward on subclusters)
        t1 = time.time()
        # Use PCA-85% space or threshold tuned for standardized d-dim radius
        thr = float(np.sqrt(Z_pca.shape[1]) * 0.75)
        birch = Birch(n_clusters=k, threshold=thr, branching_factor=50)
        lab_birch = birch.fit_predict(Z_pca)
        m_birch = eval_clustering_metrics(Z_pca, lab_birch, y_arr)
        algo_rows.append({"dataset": ds_name, "algorithm": "BIRCH (Hierarchical)", "space": f"PCA ({Z_pca.shape[1]}d)", "n_used": n_rows, "k": k, **m_birch, "runtime_s": round(time.time() - t1, 2)})

    algo_df = pd.DataFrame(algo_rows)
    algo_df.to_csv(TAB_DIR / f"cluster_results_{ds_name}.csv", index=False)
    print(f"\n  4-Algorithm Clustering Comparison on {ds_name.upper()}:")
    show_c = ["algorithm", "space", "k", "silhouette", "davies_bouldin", "calinski_harabasz", "Q_BC_WC", "flourish_spread_pp", "ARI", "NMI", "runtime_s"]
    print(algo_df[show_c].to_string(index=False))

    # 5. Cluster Profile Interpretation (using K-Means k=3 for rich 3-tier clinical/school profiles!)
    lab_prof = saved_labels[("K-Means", 3)]
    # Sort cluster IDs by ascending post hoc flourishing rate -> Cluster 0 = Highest Risk, Cluster 2 = Thriving!
    rate_order = sorted(range(3), key=lambda c: float(y_arr[lab_prof == c].mean()))
    remap = {old_c: new_c for new_c, old_c in enumerate(rate_order)}
    lab_ordered = np.array([remap[c] for c in lab_prof])

    # Build z-score profile table across ALL predictors, ordered by between-cluster variance
    Z_df = pd.DataFrame(Z, columns=X_imp.columns)
    Z_df["cluster"] = lab_ordered
    prof_z = Z_df.groupby("cluster").mean()
    prof_raw = X_imp.copy()
    prof_raw["cluster"] = lab_ordered
    prof_raw_mean = prof_raw.groupby("cluster").mean()

    # Select top 14 most discriminating profile features (largest max-min z-score spread across the 3 clusters)
    z_spread = (prof_z.max(axis=0) - prof_z.min(axis=0)).sort_values(ascending=False)
    top_prof_cols = z_spread.head(14).index.tolist()

    # Save full cluster profile summary table
    prof_summary = pd.DataFrame(
        {
            "cluster": [0, 1, 2],
            "profile_label": [
                "C0: High-Risk / Complex Needs",
                "C1: Moderate Strain / Mixed Profile",
                "C2: Low-Risk / Thriving Profile",
            ],
            "size": [int((lab_ordered == c).sum()) for c in range(3)],
            "pct_of_sample": [round(100.0 * float((lab_ordered == c).mean()), 2) for c in range(3)],
            "flourishing_rate_pct": [round(100.0 * float(y_arr[lab_ordered == c].mean()), 2) for c in range(3)],
        }
    )
    for col in top_prof_cols:
        prof_summary[f"z_{col}"] = [round(float(prof_z.loc[c, col]), 3) for c in range(3)]
    prof_summary.to_csv(TAB_DIR / f"cluster_profiles_{ds_name}.csv", index=False)

    print(f"\n  3-Cluster Profile Summary (K-Means k=3, ordered by Post Hoc Flourishing Rate) on {ds_name.upper()}:")
    print(prof_summary[["cluster", "profile_label", "size", "pct_of_sample", "flourishing_rate_pct"]].to_string(index=False))

    # 6. RQ1 Clustering Evaluation: Full Set vs. Reduced Sets (4 Selectors x k in {10, 25, 50, 100})
    print(f"\n  Running RQ1 Clustering Comparison (Full vs. 4 Selectors x 4 Sizes) on {ds_name.upper()}...")
    fs = json.load(open(PROC_DIR / f"feature_sets_{ds_name}.json", encoding="utf-8"))
    col_to_idx = {c: i for i, c in enumerate(X_imp.columns)}

    rq_rows = []
    # Full set reference (K-Means & GMM at optimal binary k=best_k_sil and k=3)
    for alg_name in ("K-Means", "GMM"):
        ref_row = algo_df[(algo_df["algorithm"].str.startswith(alg_name)) & (algo_df["space"] == "Standardized Full") & (algo_df["k"] == best_k_sil)].iloc[0]
        rq_rows.append(
            {
                "dataset": ds_name,
                "algorithm": alg_name,
                "technique": "Full",
                "n_features": X.shape[1],
                "k_clusters": best_k_sil,
                "silhouette": ref_row["silhouette"],
                "davies_bouldin": ref_row["davies_bouldin"],
                "calinski_harabasz": ref_row["calinski_harabasz"],
                "flourish_spread_pp": ref_row["flourish_spread_pp"],
                "ARI": ref_row["ARI"],
                "NMI": ref_row["NMI"],
            }
        )

    # Reduced sets: evaluate consensus top-k across folds (fold 0..4 averaged to match RQ1 fold rigor!)
    for tech in TECHS:
        for k_feat in SIZES:
            km_mets, gmm_mets = [], []
            for f_str in [str(i) for i in range(5)]:
                cols_f = fs[tech][str(k_feat)][f_str]
                idxs = [col_to_idx[c] for c in cols_f]
                Z_sub = Z[:, idxs]
                lab_k = KMeans(n_clusters=best_k_sil, n_init=10, random_state=SEED).fit_predict(Z_sub)
                km_mets.append(eval_clustering_metrics(Z_sub, lab_k, y_arr, sil_sample=4000))
                lab_g = GaussianMixture(n_components=best_k_sil, covariance_type="diag", reg_covar=1e-3, n_init=3, random_state=SEED).fit_predict(Z_sub.astype(np.float64))
                gmm_mets.append(eval_clustering_metrics(Z_sub, lab_g, y_arr, sil_sample=4000))

            for alg_name, mlist in (("K-Means", km_mets), ("GMM", gmm_mets)):
                mdf = pd.DataFrame(mlist)
                rq_rows.append(
                    {
                        "dataset": ds_name,
                        "algorithm": alg_name,
                        "technique": tech,
                        "n_features": k_feat,
                        "k_clusters": best_k_sil,
                        "silhouette": round(float(mdf["silhouette"].mean()), 4),
                        "davies_bouldin": round(float(mdf["davies_bouldin"].mean()), 4),
                        "calinski_harabasz": round(float(mdf["calinski_harabasz"].mean()), 2),
                        "flourish_spread_pp": round(float(mdf["flourish_spread_pp"].mean()), 2),
                        "ARI": round(float(mdf["ARI"].mean()), 4),
                        "NMI": round(float(mdf["NMI"].mean()), 4),
                    }
                )

    rq_df = pd.DataFrame(rq_rows)
    rq_df.to_csv(TAB_DIR / f"cluster_rq1_{ds_name}.csv", index=False)
    print(rq_df[rq_df["algorithm"] == "K-Means"][["technique", "n_features", "silhouette", "davies_bouldin", "flourish_spread_pp", "ARI", "NMI"]].to_string(index=False))

    print(f"Finished {ds_name.upper()} clustering in {time.time() - t0:.1f}s.")
    return {
        "name": ds_name,
        "hopkins": (h_mean, h_std),
        "best_k": best_k_sil,
        "k_df": k_df,
        "algo_df": algo_df,
        "prof_summary": prof_summary,
        "prof_z": prof_z[top_prof_cols],
        "rq_df": rq_df,
        "overall_rate": round(100.0 * float(y_arr.mean()), 2),
    }


def plot_clustering_figures(s_res: Dict, f_res: Dict):
    # Fig 12: Elbow (SSE) + Silhouette across k = 2..8
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), sharex=True)
    for col_i, res in enumerate((s_res, f_res)):
        kdf = res["k_df"]
        ds_lbl = f"{res['name'].capitalize()} (Hopkins H = {res['hopkins'][0]:.3f})"
        axes[0, col_i].plot(kdf["k"], kdf["SSE_inertia"], marker="o", lw=2.0, color="#2E86AB")
        axes[0, col_i].set_title(f"{ds_lbl} — Elbow Curve (SSE)", fontweight="bold")
        axes[0, col_i].set_ylabel("Within-Cluster SSE (Inertia)")
        axes[0, col_i].grid(alpha=0.3)

        axes[1, col_i].plot(kdf["k"], kdf["silhouette"], marker="s", lw=2.0, color="#2ca02c", label="Silhouette (higher=better)")
        ax2 = axes[1, col_i].twinx()
        ax2.plot(kdf["k"], kdf["davies_bouldin"], marker="^", lw=1.8, ls="--", color="#d62728", label="Davies–Bouldin (lower=better)")
        axes[1, col_i].set_title(f"{ds_lbl} — Silhouette & Davies–Bouldin", fontweight="bold")
        axes[1, col_i].set_xlabel("Number of Clusters (k)")
        axes[1, col_i].set_ylabel("Silhouette Score", color="#2ca02c")
        ax2.set_ylabel("Davies–Bouldin Index", color="#d62728")
        axes[1, col_i].set_xticks(range(2, 9))
        axes[1, col_i].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_12_clustering_k_selection.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Fig 13: 4-Algorithm Comparison at k = 2 and k = 3
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    for ax, res in zip(axes, (s_res, f_res)):
        sub = res["algo_df"][res["algo_df"]["k"] == res["best_k"]].copy()
        y_pos = np.arange(len(sub))
        h = 0.36
        ax.barh(y_pos - h / 2, sub["silhouette"], height=h, label="Silhouette (higher=better)", color="#2E86AB", edgecolor="black", lw=0.4)
        ax.barh(y_pos + h / 2, sub["flourish_spread_pp"] / 100.0, height=h, label="Post Hoc Flourishing Spread (Δ / 100)", color="#55A868", edgecolor="black", lw=0.4)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["algorithm"], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, max(0.65, float(max(sub["silhouette"].max(), (sub["flourish_spread_pp"] / 100.0).max())) * 1.18))
        ax.set_xlabel("Score (0 to 1 Scale)")
        ax.set_title(f"{res['name'].capitalize()} — Clustering Algorithms (k = {res['best_k']})", fontweight="bold")
        ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_13_clustering_algo_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Fig 14: Cluster Profile Heatmaps (K-Means k=3 standardized means across top 14 discriminating features)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.4))
    for ax, res in zip(axes, (s_res, f_res)):
        mat = res["prof_z"].T
        mat.columns = ["C0: High-Risk", "C1: Moderate", "C2: Thriving"]
        sns.heatmap(
            mat,
            cmap="RdBu_r",
            center=0.0,
            vmin=-1.5,
            vmax=1.5,
            annot=True,
            fmt=".2f",
            linewidths=0.5,
            ax=ax,
            cbar_kws={"label": "Cluster Mean (z-score)"},
        )
        ax.set_title(f"{res['name'].capitalize()} — 3-Cluster Behavioral & Health Profiles", fontweight="bold", fontsize=11)
        ax.set_xlabel("Unsupervised Cluster (Ordered by Post Hoc Flourishing)")
        ax.set_ylabel("Most Discriminating Features")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_14_cluster_profiles_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Fig 15: Post Hoc Flourishing Rates & Cluster Sizes (K-Means k=3)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    bar_colors = ["#C44E52", "#DD8452", "#55A868"]
    for ax, res in zip(axes, (s_res, f_res)):
        ps = res["prof_summary"]
        bars = ax.bar(
            ["C0: High-Risk", "C1: Moderate", "C2: Thriving"],
            ps["flourishing_rate_pct"],
            color=bar_colors,
            width=0.55,
            edgecolor="black",
        )
        ax.axhline(res["overall_rate"], color="black", ls="--", lw=1.3, label=f"Population Mean ({res['overall_rate']:.1f}%)")
        for b, rate, sz, pct in zip(bars, ps["flourishing_rate_pct"], ps["size"], ps["pct_of_sample"]):
            ax.text(
                b.get_x() + b.get_width() / 2,
                rate + 2.0,
                f"{rate:.1f}%\n(n={sz:,}, {pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_ylim(0, 100)
        ax.set_ylabel("Post Hoc Flourishing Rate (%)")
        ax.set_title(f"{res['name'].capitalize()} — Post Hoc Flourishing by Cluster (k = 3)", fontweight="bold")
        ax.legend(loc="upper left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_15_cluster_flourishing_rates.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Fig 16: RQ1 Clustering Quality vs k (Silhouette & Post Hoc Flourishing Spread for K-Means)
    colors = {"MI": "#1f77b4", "L1-LR": "#d62728", "RF": "#2ca02c", "LGBM": "#9467bd"}
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), sharex=True)
    for col_i, res in enumerate((s_res, f_res)):
        rq = res["rq_df"][res["rq_df"]["algorithm"] == "K-Means"]
        full_r = rq[rq["technique"] == "Full"].iloc[0]
        for row_i, (met, ylbl) in enumerate([("silhouette", "Silhouette Score (Higher=Better)"), ("flourish_spread_pp", "Post Hoc Flourishing Spread (pp)")]):
            ax = axes[row_i, col_i]
            ax.axhline(full_r[met], color="black", ls="--", lw=1.4, label=f"Full Set ({int(full_r['n_features'])} vars)")
            for tech in TECHS:
                sub = rq[rq["technique"] == tech].sort_values("n_features")
                ax.plot(sub["n_features"], sub[met], marker="o", lw=1.9, color=colors[tech], label=tech)
            ax.set_xscale("log")
            ax.set_xticks(SIZES)
            ax.set_xticklabels([str(s) for s in SIZES])
            ax.set_ylabel(ylbl)
            ax.set_title(f"{res['name'].capitalize()} (K-Means, k={res['best_k']}) — {ylbl.split(' (')[0]}", fontweight="bold", fontsize=10.5)
            ax.grid(alpha=0.3)
            if row_i == 1:
                ax.set_xlabel("Number of Selected Predictors (k)")
            if row_i == 0 and col_i == 0:
                ax.legend(loc="upper right", fontsize=8.5)
    fig.suptitle("RQ1 Unsupervised Clustering: Full vs. Reduced Feature Sets Across 4 Selectors", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_16_rq1_clustering_vs_k.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved 5 clustering figures (fig_12 through fig_16).")


def main():
    t0 = time.time()
    s_res = run_clustering_for_dataset("strict")
    f_res = run_clustering_for_dataset("full")

    k_all = pd.concat([s_res["k_df"], f_res["k_df"]], ignore_index=True)
    k_all.to_csv(TAB_DIR / "cluster_k_selection.csv", index=False)

    plot_clustering_figures(s_res, f_res)
    print(f"\nPART 4 COMPLETED SUCCESSFULLY in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
