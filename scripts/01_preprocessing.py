# %% [markdown]
# # 01 – Preprocessing of the strict NSCH extract (v3)
#
# Input: `data/nsch_2023_ml_ready_strict.csv` (instructor's final file: 32,934 children aged 6–17, 150 predictors).
# Uses Person A's shared functions in `preprocess.py`. Steps:
#
# 1. Drop the mandatory exclusions (survey design / identifiers and the items named in the project plan).
# 2. Special response codes (90, 95, 96, 99; 990+ in wide-range columns) → missing (`convert_special_codes`).
# 3. Drop constant columns and exact duplicate columns.
# 4. Leakage check: univariate ROC AUC of every variable; |AUC − 0.5| > 0.45 (AUC > 0.95 or < 0.05) is excluded.
# 5. Write `data/nsch_clean_v3.csv`, 5-fold stratified `data/folds_v3.csv` (random_state = 42) and the audit tables.
#
# Imputation is NOT done here: it is fitted inside every training fold by `build_preprocessor`.

# %%
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
from preprocess import convert_special_codes, split_feature_types, SEED, TARGET, ID_COL, CLEAN_FILE, FOLDS_FILE

DATA, TAB = ROOT / "data", ROOT / "tables"
TAB.mkdir(exist_ok=True)
raw = pd.read_csv(DATA / "nsch_2023_ml_ready_strict.csv")
assert raw[ID_COL].is_unique and set(raw[TARGET].unique()) == {0, 1}
print("raw:", raw.shape, "| flourishing rate:", round(raw[TARGET].mean(), 3))

# %% [markdown]
# ## 1. Mandatory exclusions and special codes

# %%
MANDATORY = ["K6Q71_R", "K7Q82_R", "K7Q83_R", "K7Q84_R", "K7Q85_R", "FWC", "STRATUM", "FIPSST"]
audit = pd.DataFrame(index=[c for c in raw.columns if c not in (ID_COL, TARGET)])
audit["excluded"], audit["exclusion_category"] = False, ""
present = [c for c in MANDATORY if c in raw.columns]
audit.loc[present, ["excluded", "exclusion_category"]] = [True, "mandatory / survey-design"]
print("mandatory exclusions present:", present)

df, code_log, wide_cols = convert_special_codes(raw.drop(columns=present))
code_log.to_csv(TAB / "special_codes_v3.csv", index=False)
print(f"special codes -> NaN: {int(code_log.n_rows.sum())} values in {code_log.variable.nunique()} columns "
      f"({len(wide_cols)} wide-range columns)")

# %% [markdown]
# ## 2. Constant and duplicate columns

# %%
X = df.drop(columns=[ID_COL, TARGET])
const = X.columns[X.nunique(dropna=True) <= 1].tolist()
audit.loc[const, ["excluded", "exclusion_category"]] = [True, "constant"]
X = X.drop(columns=const)
dup = X.columns[X.T.duplicated()].tolist()          # later members of an identical group
audit.loc[dup, ["excluded", "exclusion_category"]] = [True, "identical duplicate"]
X = X.drop(columns=dup)
print("constant:", const, "| identical duplicates:", dup)

# %% [markdown]
# ## 3. Leakage check (univariate ROC AUC, missing values filled with the median only for this check)

# %%
y = df[TARGET]
auc = {c: roc_auc_score(y, X[c].fillna(X[c].median())) for c in X.columns}
audit["univariate_auc"] = pd.Series(auc)
leak = [c for c, a in auc.items() if abs(a - 0.5) > 0.45]
audit.loc[leak, ["excluded", "exclusion_category"]] = [True, "leakage (univariate AUC)"]
X = X.drop(columns=leak)
print("leakage suspects:", leak, "| highest univariate AUC:",
      audit.univariate_auc.sub(0.5).abs().sort_values(ascending=False).head(5).add(0.5).round(3).to_dict())

# %% [markdown]
# ## 4. Write the clean data, folds and audit

# %%
audit["n_unique"] = df.drop(columns=[ID_COL, TARGET]).nunique(dropna=True)
audit["missing_rate"] = df.drop(columns=[ID_COL, TARGET]).isna().mean()
ft = split_feature_types(X)
audit["type"] = np.where(audit.index.isin(ft["numeric"]), "numeric",
                         np.where(audit.index.isin(ft["categorical"]), "categorical", ""))
audit.round(4).to_csv(TAB / "variable_audit_v3.csv", index_label="variable")

clean = pd.concat([df[[ID_COL, TARGET]], X], axis=1)
clean.to_csv(DATA / CLEAN_FILE, index=False)

folds = pd.DataFrame({"row_index": np.arange(len(clean)), ID_COL: clean[ID_COL], TARGET: y, "fold": -1})
for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(clean, y)):
    folds.loc[te, "fold"] = k
folds.to_csv(DATA / FOLDS_FILE, index=False)

assert (folds.fold >= 0).all() and clean.shape[0] == raw.shape[0]
print(f"{CLEAN_FILE}: {clean.shape} | predictors: {X.shape[1]} ({len(ft['numeric'])} numeric, "
      f"{len(ft['categorical'])} categorical) | mean missing rate {X.isna().mean().mean():.3f}")
print(folds.groupby("fold")[TARGET].agg(["size", "mean"]).round(3).to_string())
print("most missing:", X.isna().mean().sort_values(ascending=False).head(5).round(3).to_dict())
