import json
import re
import subprocess
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
TAB_DIR = ROOT / "tables"

with open(ROOT / "data" / "processed" / "feature_sets_strict.json") as f:
    fs = json.load(f)

techs = list(fs.keys())
sizes = [int(k) for k in fs[techs[0]].keys()]
folds = list(fs[techs[0]][str(sizes[0])].keys())
rank_file = TAB_DIR / "C_feature_rankings.csv"
if rank_file.exists():
    p_total = len(pd.read_csv(rank_file)["variable"].unique())
else:
    p_total = 132

def jaccard(a, b):
    sa, sb = set(a), set(b)
    if len(sa | sb) == 0:
        return 0.0
    return len(sa & sb) / len(sa | sb)

# --- 1. Stability across folds ---
rows = []
for t in techs:
    for k in sizes:
        vals = []
        for f1, f2 in combinations(folds, 2):
            vals.append(jaccard(fs[t][str(k)][f1], fs[t][str(k)][f2]))
        rows.append({
            "technique": t,
            "k": k,
            "jaccard_mean": float(np.mean(vals)),
            "jaccard_std": float(np.std(vals)),
            "random_baseline": k / (2 * p_total - k)
        })

stab_df = pd.DataFrame(rows)
stab_df.round(3).to_csv(TAB_DIR / "C_E1_jaccard_across_folds.csv", index=False)
print(stab_df.pivot(index="technique", columns="k", values="jaccard_mean").round(3))

colors = {"MI": "#1f77b4", "L1-LR": "#d62728", "RF": "#2ca02c", "LGBM": "#ff7f0e"}
fig, ax = plt.subplots(figsize=(6, 4))
for t in techs:
    d = stab_df[stab_df["technique"] == t]
    ax.errorbar(d["k"], d["jaccard_mean"], yerr=d["jaccard_std"], marker="o", capsize=3, color=colors.get(t), label=t)
ax.plot(sizes, [k / (2 * p_total - k) for k in sizes], "k:", label="Random")
ax.set_xscale("log")
ax.set_xticks(sizes)
ax.set_xticklabels(sizes)
ax.set_ylim(0, 1)
ax.set_xlabel("k")
ax.set_ylabel("Mean Jaccard across folds")
ax.set_title("Stability across CV folds")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR / "C_E1_jaccard_across_folds.png", dpi=300)
plt.close()

# --- 2. Agreement between techniques ---
fig, axes = plt.subplots(1, len(sizes), figsize=(4 * len(sizes), 3.6))
between_rows = []
for ax, k in zip(axes, sizes):
    mat = pd.DataFrame(1.0, index=techs, columns=techs)
    for a, b in combinations(techs, 2):
        vals = [jaccard(fs[a][str(k)][f], fs[b][str(k)][f]) for f in folds]
        mean_j = float(np.mean(vals))
        mat.loc[a, b] = mean_j
        mat.loc[b, a] = mean_j
        between_rows.append({"k": k, "pair": f"{a} vs {b}", "jaccard_mean": mean_j})

    im = ax.imshow(mat.values, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(techs)))
    ax.set_xticklabels(techs)
    ax.set_yticks(range(len(techs)))
    ax.set_yticklabels(techs)
    for i in range(len(techs)):
        for j in range(len(techs)):
            ax.text(j, i, f"{mat.values[i, j]:.2f}", ha="center", va="center",
                    color="white" if mat.values[i, j] > 0.6 else "black")
    ax.set_title(f"k = {k}")
    if k != sizes[0]:
        ax.set_yticklabels([])

fig.colorbar(im, ax=axes, shrink=0.8, label="Mean Jaccard")
plt.savefig(FIG_DIR / "C_E1_jaccard_between_techniques.png", dpi=300, bbox_inches="tight")
plt.close()

pd.DataFrame(between_rows).round(3).to_csv(TAB_DIR / "C_E1_jaccard_between_techniques.csv", index=False)

# --- 3. Core variable set and domains ---
pdf_path = ROOT / "docs" / "Complete Variable Names.pdf"
txt = ""
try:
    p = subprocess.run(["pdftotext", "-layout", str(pdf_path), "-"], capture_output=True, text=True, encoding="utf-8")
    if p.returncode == 0:
        txt = p.stdout
except Exception:
    pass
if not txt and pdf_path.exists():
    try:
        from pypdf import PdfReader
        txt = "\n".join((pg.extract_text() or "") for pg in PdfReader(str(pdf_path)).pages)
    except Exception as e:
        print("Could not read PDF:", e)

domain_map = {}
cur = None
for line in txt.splitlines():
    m = re.match(r"\s*(.+?)\s{2,}(\w+_23)\s{2,}(.*)", line)
    if m:
        cur = m.group(2)
        domain_map[cur] = [m.group(1).strip(), m.group(3).strip()]
    elif cur and line.strip() and len(line) - len(line.lstrip()) > 40:
        domain_map[cur][1] += " " + line.strip()
    elif not line.strip():
        cur = None

domain_fix = {
    "Physical, Oral Health and Functional": "Physical, Oral Health and Functional Status",
    "Parental concern about their children's": "Physical, Oral Health and Functional Status",
}

raw_domain = {
    "HCABILITY": ("Physical, Oral Health and Functional Status", "How often health conditions affect ability to do things"),
    "HCEXTENT": ("Physical, Oral Health and Functional Status", "Extent health conditions affect ability to do things"),
    "cntdiff": ("Physical, Oral Health and Functional Status", "Count of functional difficulties"),
    "K2Q01": ("Physical, Oral Health and Functional Status", "General health of the child"),
    "K2Q30C": ("Emotional and Mental Health", "Learning disability - severity"),
    "K2Q36C": ("Emotional and Mental Health", "Developmental delay - severity"),
    "SC_K2Q22": ("Emotional and Mental Health", "CSHCN screener: emotional/developmental/behavioural problem"),
    "K4Q22_R": ("Health Care Access and Activities", "Received treatment from mental health professional"),
    "C4Q04": ("Health Care Access and Activities", "Frustration in getting services for the child"),
    "A1_SEX": ("Child and Family Demographics", "Sex of adult 1"),
    "A1_GRADE": ("Child and Family Demographics", "Education of adult 1"),
    "FAMILY_R": ("Child and Family Demographics", "Family structure"),
    "FPL_I6": ("Child and Family Demographics", "Family poverty ratio"),
    "BIRTH_MO": ("Child and Family Demographics", "Birth month of the child"),
    "K8Q21": ("Family Health and Activities", "Parent-child share ideas"),
    "K8Q31": ("Family Health and Activities", "Child is harder to care for"),
    "K8Q32": ("Family Health and Activities", "Child does things that bother parent"),
    "K8Q34": ("Family Health and Activities", "Parent felt angry with child"),
    "DiffCare_23": ("Family Health and Activities", "Child is harder to care for (from K8Q31)"),
    "bother_23": ("Family Health and Activities", "Child does things that bother parent (from K8Q32)"),
    "angry_23": ("Family Health and Activities", "Parent felt angry with child (from K8Q34)"),
    "ShareIdeas_23": ("Family Health and Activities", "Parent-child share ideas (from K8Q21)"),
    "GRADES": ("Community and School Activities", "Child's grades in school"),
    "K7Q04R_R": ("Community and School Activities", "Times school contacted family about problems"),
    "K7Q70_R": ("Emotional and Mental Health", "Child argues too much"),
    "MEMORYCOND": ("Physical, Oral Health and Functional Status", "Difficulty concentrating/remembering/deciding"),
    "MedRiskct_23": ("Whole Child Risk Index", "Count of medical/health risks"),
    "MedRisk2more_23": ("Whole Child Risk Index", "Two or more medical/health risks"),
    "MEDB10ScrQ5_23": ("Emotional and Mental Health", "Mental, emotional, developmental or behavioral (MEDB) problem"),
    "MakeFriend_23": ("Emotional and Mental Health", "Difficulty making or keeping friends compared to peers"),
    "bullied_23": ("Emotional and Mental Health", "Child was bullied, picked on, or excluded by other children"),
    "ParCoping_23": ("Family Health and Activities", "How well parent handles day-to-day demands of raising children"),
    "WCRIdomains_23": ("Whole Child Risk Index", "Number of Whole Child Risk Index domains with risk"),
}

def lookup_domain(v):
    if v in domain_map:
        d, lab = domain_map[v]
        return domain_fix.get(d, d), lab
    return raw_domain.get(v, ("(unmapped - check codebook)", ""))

k_core = 50
counts = Counter()
for t in techs:
    for f in folds:
        for v in fs[t][str(k_core)][f]:
            counts[v] += 1

total_sets = len(techs) * len(folds)
core_rows = []
for v, n in counts.items():
    share = round(n / total_sets, 2)
    dom, lab = lookup_domain(v)
    core_rows.append({
        "variable": v,
        "times_selected": n,
        "share_of_sets": share,
        "domain": dom,
        "label": lab,
        "in_all_sets": (n == total_sets)
    })

core_df = pd.DataFrame(core_rows)
core_df = core_df[core_df["share_of_sets"] >= 0.8].sort_values(["times_selected", "variable"], ascending=[False, True])
core_df.to_csv(TAB_DIR / "C_E1_core_set.csv", index=False)
print(core_df.to_string(index=False))

dc = core_df["domain"].value_counts().sort_values()
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.barh(dc.index, dc.values, color="#1f77b4")
ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.set_xlabel("Number of stable variables")
ax.set_title(f"Domains of the stable set (k = {k_core})")
plt.tight_layout()
plt.savefig(FIG_DIR / "C_E1_core_domains.png", dpi=300)
plt.close()

print("Done 05_extension.py")
