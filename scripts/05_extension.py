# %% [markdown]
# # 05 – Extension E1: Feature-selection stability (Jaccard index)
#
# Input: `data/feature_sets.json` from `02_feature_selection` (same target, same folds, same valid variables).
#
# 1. **Across folds:** for each technique and set size, the mean pairwise Jaccard index of the 5 fold-wise sets
#    (10 pairs). High = the technique picks the same variables whatever the training data.
# 2. **Across techniques:** for each set size, the mean (over folds) Jaccard index between every pair of techniques → heatmap.
# 3. **Core set:** variables selected by every technique in every fold, plus a looser "stable" set
#    (selected in ≥ 80 % of the 15 technique × fold sets), with their domain.
#
# Reference: the expected Jaccard of two *random* k-subsets of p variables is ≈ k / (2p − k).
# J(A, B) = |A ∩ B| / |A ∪ B|

# %%
import json, re, subprocess
from itertools import combinations
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")   # script: save figures to files, no windows
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent   # project root, wherever the script is run from
FIG, TAB = ROOT / "figures", ROOT / "tables"
fs = json.load(open(ROOT / "data" / "feature_sets.json"))
TECHS = list(fs)
SIZES = [int(k) for k in fs[TECHS[0]]]
FOLDS = list(fs[TECHS[0]][str(SIZES[0])])
P = len(pd.read_csv(ROOT / "tables" / "C_feature_rankings.csv").variable.unique())   # candidate variables


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


assert jaccard("ab", "ab") == 1 and jaccard("ab", "cd") == 0 and jaccard("abc", "bcd") == 0.5
print("techniques:", TECHS, "| sizes:", SIZES, "| folds:", FOLDS, "| candidate variables p =", P)

# %% [markdown]
# ## 1. Stability across folds

# %%
rows = []
for t in TECHS:
    for k in SIZES:
        js = [jaccard(fs[t][str(k)][a], fs[t][str(k)][b]) for a, b in combinations(FOLDS, 2)]
        rows.append(dict(technique=t, k=k, jaccard_mean=np.mean(js), jaccard_std=np.std(js),
                         random_baseline=k / (2 * P - k)))
stab = pd.DataFrame(rows)
stab.round(3).to_csv(TAB / "C_E1_jaccard_across_folds.csv", index=False)
print(stab.pivot(index="technique", columns="k", values="jaccard_mean").round(3).to_string())

# %% [markdown]
# **Figure (C-Fig E1-a).** Mean pairwise Jaccard index across the 5 folds; dotted line = random selection.

# %%
colors = {"MI": "#1f77b4", "L1-LR": "#d62728", "RF": "#2ca02c"}
fig, ax = plt.subplots(figsize=(6, 4))
for t in TECHS:
    d = stab[stab.technique == t]
    ax.errorbar(d.k, d.jaccard_mean, yerr=d.jaccard_std, marker="o", capsize=3, color=colors.get(t), label=t)
ax.plot(SIZES, [k / (2 * P - k) for k in SIZES], "k:", label="Random selection")
ax.set_xscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels(SIZES); ax.set_ylim(0, 1)
ax.set_xlabel("Number of selected variables (k)"); ax.set_ylabel("Mean Jaccard across folds")
ax.set_title("Selection stability across CV folds"); ax.grid(alpha=.3); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "C_E1_jaccard_across_folds.png", dpi=300); plt.close()

# %% [markdown]
# ## 2. Agreement between techniques

# %%
fig, axes = plt.subplots(1, len(SIZES), figsize=(4 * len(SIZES), 3.6))
between = []
for ax, k in zip(axes, SIZES):
    M = pd.DataFrame(1.0, index=TECHS, columns=TECHS)
    for a, b in combinations(TECHS, 2):
        M.loc[a, b] = M.loc[b, a] = np.mean([jaccard(fs[a][str(k)][f], fs[b][str(k)][f]) for f in FOLDS])
        between.append(dict(k=k, pair=f"{a} vs {b}", jaccard_mean=M.loc[a, b]))
    im = ax.imshow(M.values, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(TECHS))); ax.set_xticklabels(TECHS); ax.set_yticks(range(len(TECHS))); ax.set_yticklabels(TECHS)
    for i in range(len(TECHS)):
        for j in range(len(TECHS)):
            ax.text(j, i, f"{M.values[i, j]:.2f}", ha="center", va="center",
                    color="white" if M.values[i, j] > .6 else "black")
    ax.set_title(f"k = {k}")
    if k != SIZES[0]:
        ax.set_yticklabels([])
fig.colorbar(im, ax=axes, shrink=.8, label="Mean Jaccard (over folds)")
plt.savefig(FIG / "C_E1_jaccard_between_techniques.png", dpi=300, bbox_inches="tight"); plt.close()
between = pd.DataFrame(between)
between.round(3).to_csv(TAB / "C_E1_jaccard_between_techniques.csv", index=False)
print(between.pivot(index="pair", columns="k", values="jaccard_mean").round(3).to_string())

# %% [markdown]
# ## 3. Core variable set and its domains
# Domain of the derived NSCH indicators (`*_23`) is read from *Complete Variable Names.pdf*;
# raw questionnaire items are labelled by hand from the NSCH 2023 codebook (`RAW_DOMAIN` below).

# %%
txt = subprocess.run(["pdftotext", "-layout", str(ROOT / "pdfs" / "Complete Variable Names.pdf"), "-"],
                     capture_output=True, text=True, encoding="utf-8").stdout
DOMAIN, cur = {}, None
for line in txt.splitlines():
    m = re.match(r"\s*(.+?)\s{2,}(\w+_23)\s{2,}(.*)", line)
    if m:
        cur = m.group(2)
        DOMAIN[cur] = [m.group(1).strip(), m.group(3).strip()]
    elif cur and line.strip() and len(line) - len(line.lstrip()) > 40:   # wrapped label continues in column 3
        DOMAIN[cur][1] += " " + line.strip()
    elif not line.strip():
        cur = None
DOMAIN_FIX = {"Physical, Oral Health and Functional": "Physical, Oral Health and Functional Status",
              "Parental concern about their children's": "Physical, Oral Health and Functional Status"}

# shortcut: hand labels only for raw items that reach the stable set; extend if the sets change.
RAW_DOMAIN = {
    "HCABILITY": ("Physical, Oral Health and Functional Status", "How often health conditions affect ability to do things"),
    "HCEXTENT": ("Physical, Oral Health and Functional Status", "Extent health conditions affect ability to do things"),
    "cntdiff": ("Physical, Oral Health and Functional Status", "Count of functional difficulties"),
    "K2Q01": ("Physical, Oral Health and Functional Status", "General health of the child"),
    "K2Q30C": ("Emotional and Mental Health", "Learning disability – severity"),
    "K2Q36C": ("Emotional and Mental Health", "Developmental delay – severity"),
    "SC_K2Q22": ("Emotional and Mental Health", "CSHCN screener: needs treatment/counselling for emotional, developmental or behavioural problem"),
    "K4Q22_R": ("Health Care Access and Activities", "Received treatment or counselling from a mental health professional"),
    "C4Q04": ("Health Care Access and Activities", "Frustration in getting services for the child"),
    "A1_SEX": ("Child and Family Demographics", "Sex of adult 1 (respondent)"),
    "A1_GRADE": ("Child and Family Demographics", "Education of adult 1"),
    "FAMILY_R": ("Child and Family Demographics", "Family structure"),
    "FPL_I6": ("Child and Family Demographics", "Family poverty ratio (imputed, implicate 6)"),
    "BIRTH_MO": ("Child and Family Demographics", "Birth month of the child"),
    "K8Q21": ("Family Health and Activities", "How well parent and child share ideas / talk about things"),
    "K8Q31": ("Family Health and Activities", "Child is much harder to care for than most children (parental aggravation item)"),
    "K8Q32": ("Family Health and Activities", "Child does things that really bother the parent (parental aggravation item)"),
}


def domain(v):
    if v in DOMAIN:
        d, lab = DOMAIN[v]
        return DOMAIN_FIX.get(d, d), lab
    return RAW_DOMAIN.get(v, ("(unmapped – check codebook)", ""))


K_CORE = 50
counts = Counter(v for t in TECHS for f in FOLDS for v in fs[t][str(K_CORE)][f])
n_sets = len(TECHS) * len(FOLDS)
core = pd.DataFrame([(v, n, round(n / n_sets, 2), *domain(v)) for v, n in counts.items()],
                    columns=["variable", "times_selected", "share_of_sets", "domain", "label"])
core["in_all_sets"] = core.times_selected == n_sets
core = core[core.share_of_sets >= 0.8].sort_values(["times_selected", "variable"], ascending=[False, True])
core.to_csv(TAB / "C_E1_core_set.csv", index=False)
print(f"k={K_CORE}: {core.in_all_sets.sum()} variables in all {n_sets} sets (strict core), "
      f"{len(core)} in >= 80% of sets (stable set)")
print(core.to_string())

# %%
for k in SIZES:
    strict = set.intersection(*[set(fs[t][str(k)][f]) for t in TECHS for f in FOLDS])
    print(f"k={k:3d}: strict core ({len(strict)}): {sorted(strict)}")

# %% [markdown]
# **Figure (C-Fig E1-b).** Domains of the stable variable set (k = 50, selected in ≥ 80 % of technique × fold sets).

# %%
dc = core.domain.value_counts().sort_values()
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.barh(dc.index, dc.values, color="#1f77b4")
ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True)); ax.set_xlabel("Number of stable variables"); ax.set_title(f"Domains of the stable set (k = {K_CORE})")
plt.tight_layout(); plt.savefig(FIG / "C_E1_core_domains.png", dpi=300); plt.close()
