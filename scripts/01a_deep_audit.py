"""
01a_deep_audit.py — Read-only diagnostic audit of BOTH raw datasets (strict & full)
before finalizing cleaning/exclusion decisions.

Investigates:
  1. Exact dimensions, duplicate rows, constant columns, special codes
  2. Exact ASDDrType_23 anomaly (why it had AUC=0.9309 in earlier full audit!)
  3. Top 30 highest univariate ROC AUC variables in BOTH strict and full
     (both before and after special-code conversion, and non-missing only)
  4. Exact duplicate columns AND near-duplicate pairs (|Spearman r| >= 0.98)
  5. Remaining valid predictor count in strict & full vs. k in {10, 25, 50, 100}
  6. Parsing check on docs/Complete Variable Names.pdf via pypdf
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd
from pypdf import PdfReader
from sklearn.metrics import roc_auc_score

from preprocess import (
    FLOURISHING_PROXIMAL_COLS,
    ID_COL,
    MANDATORY_TARGET_ITEMS,
    SURVEY_DESIGN_COLS,
    TARGET,
    convert_special_codes,
)

ROOT = Path(__file__).resolve().parent.parent


def univariate_auc_raw_and_nonnull(s: pd.Series, y: pd.Series):
    """Compute univariate ROC AUC (folded to >= 0.5) on non-null rows and on median-imputed rows."""
    valid = s.notna()
    auc_nonnull = np.nan
    n_valid = int(valid.sum())
    if n_valid >= 20 and y[valid].nunique() == 2 and s[valid].nunique() >= 2:
        a = roc_auc_score(y[valid], s[valid])
        auc_nonnull = max(a, 1.0 - a)

    s_imp = s.fillna(s.median()) if s.notna().any() else s.fillna(0)
    auc_imp = np.nan
    if s_imp.nunique() >= 2:
        a2 = roc_auc_score(y, s_imp)
        auc_imp = max(a2, 1.0 - a2)
    return auc_nonnull, auc_imp, n_valid


def audit_one(name: str, path: Path):
    print("=" * 80)
    print(f"DEEP DIAGNOSTIC AUDIT: {name.upper()} ({path.name})")
    print("=" * 80)
    raw = pd.read_csv(path)
    y = raw[TARGET].astype(int)
    print(f"Raw shape: {raw.shape} | Duplicate rows (excl child_id): {raw.drop(columns=[ID_COL]).duplicated().sum()}")
    print(f"Target balance: 0={(y==0).sum()} ({100*(y==0).mean():.2f}%), 1={(y==1).sum()} ({100*(y==1).mean():.2f}%), missing={raw[TARGET].isna().sum()}")

    # Check ASDDrType_23 specifically
    if "ASDDrType_23" in raw.columns:
        print("\n--- ASDDrType_23 RAW value counts & flourishing rate ---")
        ct = pd.crosstab(raw["ASDDrType_23"], y, margins=True)
        ct["flourish_rate"] = (ct[1] / ct["All"]).round(4)
        print(ct.to_string())

    # Identify any non-numeric / whitespace-string columns in raw
    obj_cols = [c for c in raw.columns if not pd.api.types.is_numeric_dtype(raw[c])]
    if obj_cols:
        print(f"Non-numeric (object/string) columns in raw ({len(obj_cols)}): {obj_cols}")
        for oc in obj_cols:
            print(f"  {oc} sample unique values: {raw[oc].unique()[:10]}")

    # Convert special codes
    conv, code_log, wide_cols = convert_special_codes(raw)
    print(f"\nWide-range columns ({len(wide_cols)}): {wide_cols[:25]}{'...' if len(wide_cols)>25 else ''}")
    if len(code_log) > 0:
        print("Special codes converted summary:")
        print(code_log.groupby("code")["n_rows"].agg(["count", "sum"]).to_string())

    # Check constant columns after code conversion
    pred_cols = [c for c in conv.columns if c not in [ID_COL, TARGET]]
    nun = conv[pred_cols].nunique(dropna=True)
    const_cols = nun[nun <= 1].index.tolist()
    print(f"\nConstant / all-NaN columns after special-code conversion ({len(const_cols)}): {const_cols}")

    # Mandatory + survey-design + flourishing proximal present
    mand_present = [c for c in MANDATORY_TARGET_ITEMS if c in conv.columns]
    surv_present = [c for c in SURVEY_DESIGN_COLS if c in conv.columns]
    prox_present = [c for c in FLOURISHING_PROXIMAL_COLS if c in conv.columns]
    print(f"Mandatory target items present ({len(mand_present)}): {mand_present}")
    print(f"Survey-design cols present ({len(surv_present)}): {surv_present}")
    print(f"Flourishing-proximal cols present ({len(prox_present)}): {prox_present}")

    # Univariate AUC across ALL predictors (after special codes -> NaN)
    rows = []
    for c in pred_cols:
        if not pd.api.types.is_numeric_dtype(conv[c]):
            continue
        auc_nn, auc_imp, n_val = univariate_auc_raw_and_nonnull(conv[c], y)
        auc_raw = np.nan
        if pd.api.types.is_numeric_dtype(raw[c]) and raw[c].notna().all() and raw[c].nunique() >= 2:
            a0 = roc_auc_score(y, raw[c])
            auc_raw = max(a0, 1.0 - a0)
        rows.append(
            {
                "variable": c,
                "n_unique": int(nun[c]),
                "miss_pct": round(100.0 * conv[c].isna().mean(), 2),
                "auc_raw": round(auc_raw, 4) if pd.notna(auc_raw) else np.nan,
                "auc_nonnull": round(auc_nn, 4) if pd.notna(auc_nn) else np.nan,
                "auc_imputed": round(auc_imp, 4) if pd.notna(auc_imp) else np.nan,
                "n_valid": n_val,
                "in_mand_or_prox": c in set(mand_present + surv_present + prox_present),
            }
        )
    auc_df = pd.DataFrame(rows)
    print("\n--- TOP 25 HIGHEST UNIVARIATE AUC (non-null, AFTER special codes -> NaN) ---")
    print(auc_df.sort_values("auc_nonnull", ascending=False).head(25).to_string(index=False))

    print("\n--- TOP 20 HIGHEST UNIVARIATE AUC (EXCLUDING known mandatory/proximal) ---")
    clean_cand = auc_df[~auc_df["in_mand_or_prox"]].sort_values("auc_nonnull", ascending=False)
    print(clean_cand.head(20).to_string(index=False))

    # Candidate valid columns after dropping mandatory + survey + proximal + constants
    drop_set = set(mand_present + surv_present + prox_present + const_cols)
    cand_cols = [c for c in pred_cols if c not in drop_set]

    # Exact duplicate columns check (identical values including NaN positions)
    sig_to_first = {}
    exact_dups = []
    for c in cand_cols:
        arr = conv[c].to_numpy()
        # Hashable representation preserving NaNs
        key = (arr.dtype.str, pd.util.hash_array(arr, categorize=False).tobytes())
        if key in sig_to_first:
            first_c = sig_to_first[key]
            # Verify exact equality
            if conv[c].equals(conv[first_c]):
                exact_dups.append((c, first_c))
                continue
        sig_to_first[key] = c

    dedup_cols = [c for c in cand_cols if c not in {d[0] for d in exact_dups}]
    print(f"\nCandidate predictors after mandatory/proximal/constant removal: {len(cand_cols)}")
    print(f"Exact identical duplicate columns: {len(exact_dups)}")
    print(f"Remaining unique predictors after exact-dup removal: {len(dedup_cols)}")
    if exact_dups:
        print(f"Sample exact duplicate pairs (first 20): {exact_dups[:20]}")

    # Check high collinearity / near-duplicate pairs (|Spearman r| >= 0.98) on dedup_cols (for strict or top subset)
    if len(dedup_cols) <= 200:
        # Rank once then Pearson correlation (~500x faster than pairwise Spearman on 33k rows)
        corr = conv[dedup_cols].rank().corr().abs()
        near_pairs = []
        cols_list = list(corr.columns)
        for i in range(len(cols_list)):
            for j in range(i + 1, len(cols_list)):
                v = corr.iloc[i, j]
                if pd.notna(v) and v >= 0.98:
                    near_pairs.append((cols_list[i], cols_list[j], round(float(v), 4)))
        print(f"Near-duplicate pairs (|Spearman r| >= 0.98) among {len(dedup_cols)} cols: {len(near_pairs)}")
        for a, b, v in near_pairs[:30]:
            print(f"  {a:22s} <-> {b:22s} | |r|={v}")


def test_pdf_parser():
    print("\n" + "=" * 80)
    print("TESTING pypdf PARSER ON docs/Complete Variable Names.pdf")
    print("=" * 80)
    reader = PdfReader(str(ROOT / "docs" / "Complete Variable Names.pdf"))
    full_txt = "\n".join(page.extract_text() or "" for page in reader.pages)
    # Count *_23 or *_2122 matches
    vars_found = re.findall(r"\b([A-Za-z0-9]+(?: [A-Za-z0-9]+)?_(?:23|2122))\b", full_txt)
    print(f"Pages: {len(reader.pages)} | Variable codes detected via pypdf: {len(set(vars_found))}")
    print("Sample extracted lines:")
    for line in full_txt.splitlines()[:20]:
        print(" ", line)


if __name__ == "__main__":
    audit_one("strict", ROOT / "data" / "raw" / "nsch_2023_ml_ready_strict.csv")
    audit_one("full", ROOT / "data" / "raw" / "nsch_2023_ml_ready_full.csv")
    test_pdf_parser()
