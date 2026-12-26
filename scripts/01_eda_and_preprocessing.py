"""
01_eda_and_preprocessing.py — Part 1: Deep EDA, Leakage Audit, Data Dictionary,
Preprocessing Ablation Study, Fixed 5-Fold Stratified Splits, and Data.xlsx Export.

Processes BOTH datasets cleanly and reproducibly (SEED = 42):
  1. strict : nsch_2023_ml_ready_strict.csv (32,934 rows x 155 cols) — Primary dataset
  2. full   : nsch_2023_ml_ready_full.csv   (1,978 rows x 811 cols)  — High-dimensional companion

Outputs:
  - data/processed/nsch_strict_clean.csv, folds_strict.csv
  - data/processed/nsch_full_clean.csv,   folds_full.csv
  - data/processed/Data.xlsx
  - tables/{strict,full}_variable_audit.csv
  - tables/{strict,full}_data_dictionary.csv
  - tables/{strict,full}_exclusion_table.csv
  - tables/{strict,full}_special_codes_log.csv
  - tables/part1_preprocessing_ablation.csv
  - figures/fig_01_target_balance.png
  - figures/fig_02_missingness_top20.png
  - figures/fig_03_leakage_audit_auc.png
  - figures/fig_04_preprocessing_ablation.png
"""

from __future__ import annotations

import re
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
from lightgbm import LGBMClassifier
from pypdf import PdfReader
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from preprocess import (
    FLOURISHING_PROXIMAL_COLS,
    ID_COL,
    MANDATORY_TARGET_ITEMS,
    SEED,
    SURVEY_DESIGN_COLS,
    TARGET,
    build_preprocessor,
    compute_classification_metrics,
    convert_special_codes,
    cv_splits,
    split_feature_types,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
TAB_DIR = ROOT / "tables"
FIG_DIR = ROOT / "figures"
DOCS_DIR = ROOT / "docs"

for d in (PROC_DIR, TAB_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.05)

# Comprehensive hand-verified NSCH 2023 codebook map for raw items (especially all raw items in strict + key items in full)
RAW_CODEBOOK: Dict[str, Tuple[str, str]] = {
    "child_id": ("Identifier", "Unique child record identifier (row index)"),
    "flourishing_all4": ("Target Variable", "Binary child flourishing indicator (meets all 4 flourishing criteria)"),
    "FWC": ("Survey Design", "Final child-level survey weight (NSCH complex sampling)"),
    "STRATUM": ("Survey Design", "Sampling stratum identifier"),
    "FIPSST": ("Survey Design", "State FIPS geographic code"),
    "K8Q31": ("Family Health and Activities", "Child is much harder to care for than most children same age"),
    "K8Q32": ("Family Health and Activities", "Child does things that really bother parent a lot"),
    "K8Q34": ("Family Health and Activities", "How often parent felt angry with child in past month"),
    "K8Q30": ("Family Health and Activities", "How well parent feels they are handling day-to-day demands of raising children"),
    "K8Q21": ("Family Health and Activities", "How well parent and child can share ideas or talk about things that really matter"),
    "K7Q70_R": ("Emotional and Mental Health", "Child argues too much"),
    "K7Q02R_R": ("Community and School Activities", "Days child missed school due to illness or injury, past 12 months"),
    "K7Q04R_R": ("Community and School Activities", "Times school contacted parent about problems child was having"),
    "GRADES": ("Community and School Activities", "Child's overall academic grades in school"),
    "MAKEFRIEND": ("Emotional and Mental Health", "Difficulty making or keeping friends compared to peers"),
    "BULLIED_R": ("Emotional and Mental Health", "How often child was bullied, picked on, or excluded by other children"),
    "BULLY": ("Emotional and Mental Health", "How often child bullied others, picked on them, or excluded them"),
    "MEMORYCOND": ("Physical, Oral Health and Functional Status", "Serious difficulty concentrating, remembering, or making decisions"),
    "HCABILITY": ("Physical, Oral Health and Functional Status", "How often health conditions affect child's ability to do things"),
    "HCEXTENT": ("Physical, Oral Health and Functional Status", "Extent health conditions affect child's ability to do things"),
    "K2Q01": ("Physical, Oral Health and Functional Status", "General physical health of the child"),
    "K2Q01_D": ("Physical, Oral Health and Functional Status", "Condition of child's teeth"),
    "K2Q30A": ("Emotional and Mental Health", "Ever told child has a learning disability"),
    "K2Q30C": ("Emotional and Mental Health", "Learning disability severity"),
    "K2Q31A": ("Emotional and Mental Health", "Ever told child has ADD or ADHD"),
    "K2Q32A": ("Emotional and Mental Health", "Ever told child has depression"),
    "K2Q33A": ("Emotional and Mental Health", "Ever told child has anxiety problems"),
    "K2Q34A": ("Emotional and Mental Health", "Ever told child has behavioral or conduct problems"),
    "K2Q36A": ("Emotional and Mental Health", "Ever told child has developmental delay"),
    "K2Q36C": ("Emotional and Mental Health", "Developmental delay severity"),
    "K4Q22_R": ("Health Care Access and Activities", "Received treatment or counseling from a mental health professional"),
    "K4Q23": ("Emotional and Mental Health", "Took medication for difficulties with emotions, concentration, or behavior"),
    "K4Q36": ("Health Care Access and Activities", "Ever received special services to meet developmental needs"),
    "K6Q15": ("Community and School Activities", "Ever had a special education or early intervention plan (IEP/IFSP)"),
    "C4Q04": ("Health Care Access and Activities", "How often parent felt frustrated in efforts to get services for child"),
    "SC_CSHCN": ("Physical, Oral Health and Functional Status", "CSHCN Screener status (Special Health Care Needs)"),
    "SC_K2Q10": ("Physical, Oral Health and Functional Status", "CSHCN Screener: currently needs or uses prescription medication"),
    "SC_K2Q13": ("Physical, Oral Health and Functional Status", "CSHCN Screener: needs/uses more medical, mental health, or educational services"),
    "SC_K2Q16": ("Physical, Oral Health and Functional Status", "CSHCN Screener: limited in ability to do things most children same age can do"),
    "SC_K2Q19": ("Physical, Oral Health and Functional Status", "CSHCN Screener: needs or gets special therapy (PT/OT/speech)"),
    "SC_K2Q22": ("Emotional and Mental Health", "CSHCN Screener: has emotional/developmental/behavioral problem needing treatment"),
    "TOTCSHCN": ("Child and Family Demographics", "Number of children in household with special health care needs"),
    "TOTNONSHCN": ("Child and Family Demographics", "Number of children in household without special health care needs"),
    "cntdiff": ("Physical, Oral Health and Functional Status", "Count of child functional difficulties"),
    "A1_MENTHEALTH": ("Family Health and Activities", "Mental or emotional health status of Adult 1"),
    "A1_PHYSHEALTH": ("Family Health and Activities", "Physical health status of Adult 1"),
    "A2_MENTHEALTH": ("Family Health and Activities", "Mental or emotional health status of Adult 2"),
    "A2_PHYSHEALTH": ("Family Health and Activities", "Physical health status of Adult 2"),
    "HOPEFUL": ("Family Health and Activities", "Family resilience: stays hopeful even in difficult times"),
    "STRENGTHS": ("Family Health and Activities", "Family resilience: knows family has strengths to draw on"),
    "WKTOSOLVE": ("Family Health and Activities", "Family resilience: works together to solve problems"),
    "TALKABOUT": ("Family Health and Activities", "Family resilience: talks together about what to do"),
    "ENGAGE_PICKY": ("Physical, Oral Health and Functional Status", "Eating concern: child is a picky eater / limited variety"),
    "ENGAGE_INTEREST": ("Physical, Oral Health and Functional Status", "Eating concern: child shows little interest in eating"),
    "SCREENTIME": ("Family Health and Activities", "Hours per weekday spent in front of TV, computer, phone, or electronic device"),
    "BEDTIME": ("Family Health and Activities", "How often child goes to bed at about the same time on weeknights"),
    "ARRANGEHC": ("Family Health and Activities", "Hours per week family spent arranging or coordinating child's health care"),
    "ATHOMEHC": ("Family Health and Activities", "Hours per week family spent providing at-home health care for child"),
    "ACE1": ("Family Health and Activities", "Hard to cover basics like food or housing on family's income (ACE 1)"),
    "K6Q71_R": ("Mandatory Exclusion (Target Item)", "Child shows interest and curiosity in learning new things (target component)"),
    "K7Q82_R": ("Mandatory Exclusion (Target Item)", "Child cares about doing well in school (target component)"),
    "K7Q83_R": ("Mandatory Exclusion (Target Item)", "Child does all required homework (target-proximal mandatory exclusion)"),
    "K7Q84_R": ("Mandatory Exclusion (Target Item)", "Child works to finish tasks they start (target component)"),
    "K7Q85_R": ("Mandatory Exclusion (Target Item)", "Child stays calm and in control when faced with a challenge (target component)"),
    "SC_AGE_YEARS": ("Child and Family Demographics", "Age of selected child in years"),
    "SC_SEX": ("Child and Family Demographics", "Sex of selected child"),
    "SC_RACE_R": ("Child and Family Demographics", "Race of selected child (recoded)"),
    "SC_HISPANIC_R": ("Child and Family Demographics", "Hispanic or Latino origin of selected child"),
    "FOODSIT": ("Family Health and Activities", "Household food situation in past 12 months"),
    "FPL_I1": ("Child and Family Demographics", "Federal Poverty Level ratio (multiply imputed implicate 1)"),
    "FAMILY_R": ("Child and Family Demographics", "Household family structure"),
    "CURRINS": ("Health Insurance Coverage", "Current health insurance coverage status"),
}

# Subgroup tagging rules (for full dataset documentation / E2/E3 awareness)
SUBGROUP_MAP = {
    "income": {"FPL_I1", "FPL_I2", "FPL_I3", "FPL_I4", "FPL_I5", "FPL_I6", "FPL_IF", "povlev4_23", "povSCHIP_23"},
    "insurance": {"CURRINS", "CurrIns_23", "INSGAP", "InsGap_23", "INSTYPE", "instype_23", "InsAdeq_23", "insurance_23", "smAdeqIns_23", "CURRCOV"},
    "race_ethnicity": {"SC_RACE_R", "SC_RACER", "SC_HISPANIC_R", "hispanic_23", "race4_23", "raceASIA_23", "race7_23", "SC_ASIAN", "SC_AIAN", "SC_NHPI"},
    "family_type": {"FAMILY_R", "famstruct5_23"},
    "at_risk_E3": {"FOODSIT", "FoodSit_23", "npmFoodSit0to11_23", "FPL_I1"},
}


def parse_pdf_variable_directory(pdf_path: Path) -> Dict[str, Tuple[str, str]]:
    """Parse docs/Complete Variable Names.pdf in pure Python (pypdf) -> {var_code: (domain, label)}."""
    reader = PdfReader(str(pdf_path))
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    lines = [ln.strip() for ln in full_text.splitlines() if ln.strip()]

    known_domains = [
        "Physical, Oral Health and Functional Status",
        "Parental concern about their children's weight",
        "Emotional and Mental Health",
        "Health Insurance Coverage",
        "Health Care Access and Activities",
        "Community and School Activities",
        "Family Health and Activities",
        "Neighborhood Safety and Support",
        "Whole Child Risk Index",
        "Child and Family Demographics",
        "National Performance Measures",
        "National Outcome Measures",
        "Standardized Measures",
    ]

    # Join wrapped lines into a single token stream and split on variable code patterns
    text = re.sub(r"\s+", " ", " ".join(lines))
    # Fix known PDF spacing typos in variable names
    text = text.replace("ADHDBeh Treat_23", "ADHDBehTreat_23")
    text = text.replace("nomSchool Readiness2_23", "nomSchoolReadiness2_23")
    text = text.replace("nomAnxiety Dep12to17_23", "nomAnxietyDep12to17_23")

    pattern = re.compile(r"\b([A-Za-z][A-Za-z0-9]*_(?:23|2122))\b")
    matches = list(pattern.finditer(text))
    catalog: Dict[str, Tuple[str, str]] = {}

    for idx, m in enumerate(matches):
        var = m.group(1)
        prev_end = matches[idx - 1].end() if idx > 0 else 0
        before = text[prev_end : m.start()].strip()
        after_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        after = text[m.end() : after_end].strip()

        # Find domain closest to the end of `before`
        domain = "NSCH 2023 Derived Indicator"
        best_pos = -1
        for dom in known_domains:
            p = before.rfind(dom)
            if p > best_pos:
                best_pos = p
                domain = dom
        if domain == "Parental concern about their children's weight":
            domain = "Physical, Oral Health and Functional Status"

        # Trim trailing next-domain name from `after`
        label = after
        for dom in known_domains:
            pos = label.find(dom)
            if pos != -1:
                label = label[:pos].strip()
        label = label.strip(" •-")
        if var not in catalog or len(label) > len(catalog[var][1]):
            catalog[var] = (domain, label)

    # Case-insensitive lookup helper map
    return catalog


def get_domain_and_label(var: str, pdf_catalog: Dict[str, Tuple[str, str]]) -> Tuple[str, str]:
    if var in RAW_CODEBOOK:
        return RAW_CODEBOOK[var]
    if var in pdf_catalog:
        return pdf_catalog[var]
    # Case-insensitive match against PDF catalog
    low = var.lower()
    for k, v in pdf_catalog.items():
        if k.lower() == low:
            return v
    # Clean domain inference for remaining NSCH derived indicators not in summary PDF
    if var.startswith(("MedRisk", "SocRisk", "RelHlthRisk", "WCRI", "RiskCombo")):
        return ("Whole Child Risk Index", f"NSCH 2023 risk index indicator ({var})")
    if var.startswith(("CSHCN", "qualnum", "mhneeds", "mhealth", "rxmeds", "serve_", "func_", "therapy_")):
        return ("Physical, Oral Health and Functional Status", f"NSCH 2023 CSHCN / health complexity indicator ({var})")
    if var.startswith(("ACE",)):
        return ("Family Health and Activities", f"Adverse childhood experiences indicator ({var})")
    if var.startswith(("Diff",)):
        return ("Physical, Oral Health and Functional Status", f"Functional difficulty indicator ({var})")
    if var.startswith(("npm",)):
        return ("National Performance Measures", f"NSCH 2023 National Performance Measure ({var})")
    if var.startswith(("nom",)):
        return ("National Outcome Measures", f"NSCH 2023 National Outcome Measure ({var})")
    if re.match(r"^sm[A-Z]", var):
        return ("Standardized Measures", f"NSCH 2023 Standardized Measure ({var})")
    if var in ("smile_23", "tender_23", "curious0to5_23", "curious6to17_23", "finishes_23", "resil0to5_23", "resil6to17_23", "flrsh0to5ct", "flrsh6to17ct", "flourish6mto17_23"):
        return ("Emotional and Mental Health", f"NSCH 2023 flourishing item/count derivative ({var})")
    if var.endswith("Sev_23") or var.endswith("SevInd_23") or var in (
        "behavior_23", "anxiety_23", "depress_23", "learning_23", "DevDelay_23", "autism_23", "ADHD_23",
    ):
        return ("Emotional and Mental Health", f"NSCH 2023 mental/behavioral condition or severity ({var})")
    if var in ("DiffCare_23", "bother_23", "angry_23", "hopeful_23", "strengths_23", "WrkToSolve_23", "TalkAbout_23", "CtFamRes_23"):
        return ("Family Health and Activities", f"NSCH 2023 family resilience / parenting indicator ({var})")
    if var in ("PickyEat_23", "LowInterest_23", "CondCnt_23"):
        return ("Physical, Oral Health and Functional Status", f"NSCH 2023 physical health / eating indicator ({var})")
    if var in ("RaiseConc_23", "BestChoice_23", "DiscussOpt_23", "DrCommR_23"):
        return ("Health Care Access and Activities", f"NSCH 2023 shared decision-making / provider communication ({var})")
    return ("NSCH 2023 Survey Item", f"NSCH 2023 questionnaire variable ({var})")


def subgroup_tags_for(var: str) -> str:
    tags = [tag for tag, members in SUBGROUP_MAP.items() if var in members]
    return "|".join(sorted(tags))


def univariate_auc_pair(s: pd.Series, y: pd.Series) -> Tuple[float, float]:
    """Folded univariate ROC AUC (>= 0.5) on non-null rows and median-imputed rows."""
    if not pd.api.types.is_numeric_dtype(s):
        return np.nan, np.nan
    valid = s.notna()
    auc_nn = np.nan
    if int(valid.sum()) >= 20 and y[valid].nunique() == 2 and s[valid].nunique() >= 2:
        a = roc_auc_score(y[valid], s[valid])
        auc_nn = float(max(a, 1.0 - a))
    s_imp = s.fillna(s.median()) if s.notna().any() else s.fillna(0.0)
    auc_imp = np.nan
    if s_imp.nunique() >= 2:
        a2 = roc_auc_score(y, s_imp)
        auc_imp = float(max(a2, 1.0 - a2))
    return auc_nn, auc_imp


def process_dataset(
    name: str,
    raw_path: Path,
    pdf_catalog: Dict[str, Tuple[str, str]],
    extra_hidden_proxies: Dict[str, str],
) -> Dict:
    """Full Part 1 audit, cleaning, exclusion table, data dictionary, and stratified 5-fold split."""
    print(f"\n{'='*80}\nPROCESSING DATASET: {name.upper()} ({raw_path.name})\n{'='*80}")
    raw = pd.read_csv(raw_path)
    y = raw[TARGET].astype(int)
    n_rows, n_cols = raw.shape
    dup_rows = int(raw.drop(columns=[ID_COL]).duplicated().sum())

    # Convert special codes & coerce whitespace string cols
    conv, code_log, wide_cols = convert_special_codes(raw)
    code_log.to_csv(TAB_DIR / f"{name}_special_codes_log.csv", index=False)

    # Identify constant columns after code conversion
    pred_cols = [c for c in conv.columns if c not in (ID_COL, TARGET)]
    nun = conv[pred_cols].nunique(dropna=True)
    const_set = set(nun[nun <= 1].index.tolist())

    mand_set = set(MANDATORY_TARGET_ITEMS)
    surv_set = set(SURVEY_DESIGN_COLS)
    prox_set = set(FLOURISHING_PROXIMAL_COLS)

    # Compute univariate AUC for EVERY predictor before exclusion
    auc_nonnull_map: Dict[str, float] = {}
    auc_imp_map: Dict[str, float] = {}
    for c in pred_cols:
        a_nn, a_imp = univariate_auc_pair(conv[c], y)
        auc_nonnull_map[c] = a_nn
        auc_imp_map[c] = a_imp

    # Check if any remaining non-excluded predictor has anomalous univariate AUC > 0.85
    auto_proxies: Dict[str, str] = dict(extra_hidden_proxies)
    for c in pred_cols:
        if c in mand_set | surv_set | prox_set | const_set or c in auto_proxies:
            continue
        if pd.notna(auc_nonnull_map[c]) and auc_nonnull_map[c] > 0.85:
            auto_proxies[c] = f"Anomalous single-feature univariate AUC={auc_nonnull_map[c]:.4f} (>0.85 leakage threshold)"

    # Determine exclusions for every column
    excl_rows = []
    excluded_set = set()
    for c in conv.columns:
        if c == TARGET:
            continue
        cat, reason = "", ""
        if c == ID_COL:
            cat, reason = "ID", "Row identifier (child_id); non-predictive"
        elif c in surv_set:
            cat, reason = "survey-design", "Mandatory exclusion: survey weight / sampling design / geographic code"
        elif c in mand_set:
            cat, reason = "mandatory", "Mandatory exclusion: direct target component or explicitly excluded item"
        elif c in prox_set:
            cat, reason = "target-derived", "Target-proximal flourishing or school-engagement derived variable (leakage)"
        elif c in auto_proxies:
            cat, reason = "hidden-proxy", auto_proxies[c]
        elif c in const_set:
            cat, reason = "constant", f"Zero-variance / constant column after special-code conversion (n_unique={int(nun[c])})"

        if cat:
            excluded_set.add(c)
            dom, lab = get_domain_and_label(c, pdf_catalog)
            excl_rows.append(
                {
                    "variable": c,
                    "domain": dom,
                    "label": lab,
                    "exclusion_category": cat,
                    "reason": reason,
                    "missing_pct_after_codes": round(100.0 * conv[c].isna().mean(), 2),
                    "univariate_auc_nonnull": round(auc_nonnull_map.get(c, np.nan), 4)
                    if pd.notna(auc_nonnull_map.get(c, np.nan))
                    else np.nan,
                }
            )

    valid_cols = [c for c in pred_cols if c not in excluded_set]

    # Exact duplicate column detection among valid predictors
    sig_to_first: Dict[Tuple, str] = {}
    identical_to: Dict[str, str] = {}
    for c in valid_cols:
        arr = conv[c].to_numpy()
        key = (arr.dtype.str, pd.util.hash_array(arr, categorize=False).tobytes())
        if key in sig_to_first:
            first_c = sig_to_first[key]
            if conv[c].equals(conv[first_c]):
                identical_to[c] = first_c
                continue
        sig_to_first[key] = c

    dedup_cols = [c for c in valid_cols if c not in identical_to]

    # Age-restricted structural missingness check (only on full where SC_AGE_YEARS exists)
    age_restricted_set = set()
    if "SC_AGE_YEARS" in conv.columns:
        age = conv["SC_AGE_YEARS"]
        for c in pred_cols:
            obs_age = age[conv[c].notna()]
            if len(obs_age) > 0 and (obs_age.min() > 0 or obs_age.max() < 17) and conv[c].isna().mean() > 0.10:
                age_restricted_set.add(c)

    # Feature types on deduplicated valid cols
    ftypes_dedup = split_feature_types(conv[dedup_cols])
    num_set = set(ftypes_dedup["numeric"])

    # Build variable audit & comprehensive data dictionary
    audit_rows = []
    dict_rows = []
    for c in conv.columns:
        dom, lab = get_domain_and_label(c, pdf_catalog)
        miss_pct = round(100.0 * conv[c].isna().mean(), 2)
        n_uniq = int(conv[c].nunique(dropna=True))
        is_excl = c in excluded_set
        excl_cat = next((r["exclusion_category"] for r in excl_rows if r["variable"] == c), "")
        ident = identical_to.get(c, "")

        if c == TARGET:
            role = "Target (Binary)"
            ftype = "Binary (0/1)"
        elif is_excl:
            role = f"Excluded ({excl_cat})"
            ftype = "Excluded"
        elif ident:
            role = f"Exact Duplicate of {ident}"
            ftype = "Categorical (coded)" if n_uniq <= 12 else "Numeric"
        else:
            role = "Valid Predictor (Active)"
            ftype = "Numeric" if c in num_set else "Categorical (coded)"

        # Concise observed range / coding summary
        s_valid = conv[c].dropna()
        if len(s_valid) == 0:
            coding = "All missing after special-code conversion"
        elif n_uniq <= 8:
            vals = sorted(s_valid.unique().tolist())
            vals_str = ", ".join(str(int(v)) if float(v).is_integer() else f"{v:.2f}" for v in vals)
            coding = f"Discrete codes: {{{vals_str}}}"
        else:
            vmin, vmax = float(s_valid.min()), float(s_valid.max())
            coding = f"Range [{vmin:.2f}, {vmax:.2f}] ({n_uniq} unique)"

        audit_rows.append(
            {
                "variable": c,
                "dtype": str(conv[c].dtype),
                "n_unique": n_uniq,
                "missing_rate_after_codes": round(float(conv[c].isna().mean()), 4),
                "age_restricted": c in age_restricted_set,
                "subgroup_tag": subgroup_tags_for(c),
                "excluded": is_excl,
                "exclusion_category": excl_cat,
                "identical_to": ident,
                "univariate_auc": round(auc_nonnull_map.get(c, np.nan), 4)
                if pd.notna(auc_nonnull_map.get(c, np.nan))
                else np.nan,
            }
        )
        dict_rows.append(
            {
                "variable": c,
                "full_measure_label": lab,
                "domain": dom,
                "data_type": ftype,
                "coding_observed": coding,
                "missing_pct": miss_pct,
                "n_unique": n_uniq,
                "status": role,
                "subgroup_tag": subgroup_tags_for(c),
            }
        )

    audit_df = pd.DataFrame(audit_rows)
    dict_df = pd.DataFrame(dict_rows)
    excl_df = pd.DataFrame(excl_rows).sort_values(["exclusion_category", "variable"])

    audit_df.to_csv(TAB_DIR / f"{name}_variable_audit.csv", index=False)
    dict_df.to_csv(TAB_DIR / f"{name}_data_dictionary.csv", index=False)
    excl_df.to_csv(TAB_DIR / f"{name}_exclusion_table.csv", index=False)

    # Save cleaned dataset (child_id + target + all non-excluded predictors; duplicates tagged in variable_audit.csv)
    clean_cols = [ID_COL, TARGET] + valid_cols
    clean_df = conv[clean_cols].copy()
    clean_df[ID_COL] = raw[ID_COL].astype(int)
    clean_df[TARGET] = y
    clean_df.to_csv(PROC_DIR / f"nsch_{name}_clean.csv", index=False)

    # Fixed 5-fold stratified CV splits (SEED = 42)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_arr = np.zeros(len(clean_df), dtype=int)
    for f_id, (_, te_idx) in enumerate(skf.split(clean_df[dedup_cols], y)):
        fold_arr[te_idx] = f_id
    folds_df = pd.DataFrame({ID_COL: clean_df[ID_COL].values, "fold": fold_arr, TARGET: y.values})
    folds_df.to_csv(PROC_DIR / f"folds_{name}.csv", index=False)

    # Verify fold stratification
    fold_rates = folds_df.groupby("fold")[TARGET].agg(["count", "mean"])
    print(f"Rows: {n_rows:,} | Raw Cols: {n_cols} | Duplicate Rows: {dup_rows}")
    print(f"Excluded Cols: {len(excluded_set)} | Valid Cols: {len(valid_cols)} | Exact Dups: {len(identical_to)} | Active Unique Predictors: {len(dedup_cols)}")
    print(f"Active Types -> Numeric: {len(ftypes_dedup['numeric'])}, Categorical (<=12 levels): {len(ftypes_dedup['categorical'])}")
    print("5-Fold Stratification Check:")
    print(fold_rates.round(4).to_string())

    # Check collinear near-duplicate pairs (|Spearman r| >= 0.99) on dedup_cols
    corr_abs = conv[dedup_cols].rank().corr().abs()
    near_dup_drop = set()
    near_pairs = []
    cols_list = list(corr_abs.columns)
    for i in range(len(cols_list)):
        for j in range(i + 1, len(cols_list)):
            v = corr_abs.iloc[i, j]
            if pd.notna(v) and v >= 0.99:
                c1, c2 = cols_list[i], cols_list[j]
                near_pairs.append((c1, c2, round(float(v), 4)))
                # Drop the one with fewer unique levels (or second one)
                if conv[c1].nunique(dropna=True) >= conv[c2].nunique(dropna=True):
                    near_dup_drop.add(c2)
                else:
                    near_dup_drop.add(c1)

    print(f"Near-duplicate pairs (|Spearman r| >= 0.99): {len(near_pairs)} -> would drop {len(near_dup_drop)} cols (leaving {len(dedup_cols) - len(near_dup_drop)})")

    return {
        "name": name,
        "raw_shape": (n_rows, n_cols),
        "target_counts": y.value_counts().sort_index().to_dict(),
        "target_rate": float(y.mean()),
        "dup_rows": dup_rows,
        "excluded_count": len(excluded_set),
        "valid_cols": valid_cols,
        "dedup_cols": dedup_cols,
        "near_dup_drop": near_dup_drop,
        "near_pairs": near_pairs,
        "ftypes_dedup": ftypes_dedup,
        "conv": conv,
        "clean_df": clean_df,
        "folds_df": folds_df,
        "audit_df": audit_df,
        "dict_df": dict_df,
        "excl_df": excl_df,
        "code_log": code_log,
        "y": y,
    }


def run_preprocessing_ablation(info: Dict) -> pd.DataFrame:
    """Empirical 5-fold CV comparison of preprocessing decisions using 2 distinct model families
    (Logistic Regression [linear] and HistGradientBoosting [tree]) on strict & full.
    """
    name = info["name"]
    clean_df = info["clean_df"]
    folds_df = info["folds_df"]
    y = info["y"]
    valid_cols = info["valid_cols"]
    dedup_cols = info["dedup_cols"]
    pruned_cols = [c for c in dedup_cols if c not in info["near_dup_drop"]]

    print(f"\n--- Running Part 1 Preprocessing Ablation Study on {name.upper()} ---")
    configs = [
        # (config_name, feature_subset_label, cols, encoding, scale, num_imp, add_ind, balanced, model_family)
        ("A1: Raw Valid (w/ dups) | Ordinal | Med/Mode | Balanced", "All Valid", valid_cols, "ordinal", True, "median", False, True, "LogReg"),
        ("A2: Exact-Dedup | Ordinal | Med/Mode | Balanced", "Exact-Dedup", dedup_cols, "ordinal", True, "median", False, True, "LogReg"),
        ("A3: Exact-Dedup | OneHot | Med/Mode | Balanced", "Exact-Dedup", dedup_cols, "onehot", True, "median", False, True, "LogReg"),
        ("A4: Exact-Dedup | OneHot | Mean/Mode | Balanced", "Exact-Dedup", dedup_cols, "onehot", True, "mean", False, True, "LogReg"),
        ("A5: Exact-Dedup | OneHot | Med/Mode + MissInd | Balanced", "Exact-Dedup", dedup_cols, "onehot", True, "median", True, True, "LogReg"),
        ("A6: Exact-Dedup | OneHot | Med/Mode | Unweighted", "Exact-Dedup", dedup_cols, "onehot", True, "median", False, False, "LogReg"),
        ("A7: Collinearity-Pruned (|r|<0.99) | OneHot | Med/Mode | Balanced", "Pruned |r|<0.99", pruned_cols, "onehot", True, "median", False, True, "LogReg"),
        ("B1: Raw Valid (w/ dups) | Ordinal | Med/Mode | Balanced", "All Valid", valid_cols, "ordinal", False, "median", False, True, "LightGBM"),
        ("B2: Exact-Dedup | Ordinal | Med/Mode | Balanced", "Exact-Dedup", dedup_cols, "ordinal", False, "median", False, True, "LightGBM"),
        ("B3: Exact-Dedup | OneHot | Med/Mode | Balanced", "Exact-Dedup", dedup_cols, "onehot", False, "median", False, True, "LightGBM"),
        ("B4: Exact-Dedup | Ordinal | Med/Mode + MissInd | Balanced", "Exact-Dedup", dedup_cols, "ordinal", False, "median", True, True, "LightGBM"),
        ("B5: Exact-Dedup | Ordinal | Native NaN (No Impute) | Balanced", "Exact-Dedup", dedup_cols, "native_nan", False, "none", False, True, "LightGBM"),
        ("B6: Exact-Dedup | Ordinal | Med/Mode | Unweighted", "Exact-Dedup", dedup_cols, "ordinal", False, "median", False, False, "LightGBM"),
        ("B7: Collinearity-Pruned (|r|<0.99) | Ordinal | Med/Mode | Balanced", "Pruned |r|<0.99", pruned_cols, "ordinal", False, "median", False, True, "LightGBM"),
    ]

    rows = []
    for cfg_name, subset_lbl, cols, enc, scale, num_imp, add_ind, balanced, fam in configs:
        t0 = time.time()
        X_sub = clean_df[cols]
        ft = split_feature_types(X_sub)
        fold_metrics = []

        for _, (tr, te) in cv_splits(folds_df):
            X_tr, X_te = X_sub.iloc[tr], X_sub.iloc[te]
            y_tr, y_te = y.iloc[tr].to_numpy(), y.iloc[te].to_numpy()

            cw = "balanced" if balanced else None
            if fam == "LogReg":
                clf = LogisticRegression(C=0.1, max_iter=1500, class_weight=cw, random_state=SEED)
            else:
                clf = LGBMClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    num_leaves=31,
                    class_weight=cw,
                    random_state=SEED,
                    n_jobs=-1,
                    verbose=-1,
                )

            if enc == "native_nan":
                clf.fit(X_tr, y_tr)
                p = clf.predict_proba(X_te)[:, 1]
            else:
                pre = build_preprocessor(
                    ft,
                    encoding=enc,
                    scale=scale,
                    add_missing_indicator=add_ind,
                    num_imputer=num_imp,
                    sparse_output=(enc == "onehot" and fam == "LogReg"),
                )
                pipe = Pipeline([("prep", pre), ("clf", clf)])
                pipe.fit(X_tr, y_tr)
                p = pipe.predict_proba(X_te)[:, 1]

            pred = (p >= 0.5).astype(int)
            fold_metrics.append(compute_classification_metrics(y_te, pred, p))

        mdf = pd.DataFrame(fold_metrics)
        elapsed = time.time() - t0
        rec = {
            "dataset": name,
            "model_family": fam,
            "config": cfg_name,
            "feature_set": subset_lbl,
            "n_features": len(cols),
            "encoding": enc,
            "imputation": num_imp + ("+Ind" if add_ind else ""),
            "class_weight": "balanced" if balanced else "none",
            "CA_mean": round(float(mdf["CA"].mean()), 4),
            "CA_std": round(float(mdf["CA"].std()), 4),
            "F1_mean": round(float(mdf["F1"].mean()), 4),
            "F1_std": round(float(mdf["F1"].std()), 4),
            "GPS_mean": round(float(mdf["GPS"].mean()), 4),
            "GPS_std": round(float(mdf["GPS"].std()), 4),
            "AUC_mean": round(float(mdf["ROC_AUC"].mean()), 4),
            "AUC_std": round(float(mdf["ROC_AUC"].std()), 4),
            "runtime_s": round(elapsed, 2),
        }
        rows.append(rec)
        print(
            f"  [{fam:8s}] {cfg_name:64s} | n={len(cols):3d} | "
            f"CA={rec['CA_mean']:.4f} F1={rec['F1_mean']:.4f} GPS={rec['GPS_mean']:.4f} AUC={rec['AUC_mean']:.4f} ({elapsed:.1f}s)"
        )

    return pd.DataFrame(rows)


def generate_eda_figures(strict_info: Dict, full_info: Dict, abl_df: pd.DataFrame):
    """Generate 4 high-resolution (300 dpi) Part 1 EDA & Preprocessing figures."""
    # 1. Target Balance Comparison
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    palette = ["#4C72B0", "#55A868"]
    for ax, info, title in [
        (axes[0], strict_info, f"Strict Dataset (N = {strict_info['raw_shape'][0]:,})"),
        (axes[1], full_info, f"Full Dataset (N = {full_info['raw_shape'][0]:,})"),
    ]:
        counts = [info["target_counts"].get(0, 0), info["target_counts"].get(1, 0)]
        total = sum(counts)
        bars = ax.bar(["Not Flourishing (0)", "Flourishing (1)"], counts, color=palette, width=0.55, edgecolor="black")
        for b, cnt in zip(bars, counts):
            ax.text(
                b.get_x() + b.get_width() / 2,
                cnt + total * 0.02,
                f"{cnt:,}\n({100*cnt/total:.2f}%)",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
        ax.set_ylim(0, max(counts) * 1.22)
        ax.set_ylabel("Number of Children")
        ax.set_title(title, fontweight="bold")
    fig.suptitle("Target Variable (flourishing_all4) Class Distribution", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_01_target_balance.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Top-20 Missingness After Special Code Conversion
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    for ax, info, title in [
        (axes[0], strict_info, "Strict Dataset — Top 20 Missingness (Active Predictors)"),
        (axes[1], full_info, "Full Dataset — Top 20 Missingness (Active Predictors)"),
    ]:
        adf = info["audit_df"]
        sub = adf[(~adf["excluded"]) & (adf["identical_to"] == "") & (adf["variable"] != TARGET)]
        top20 = sub.sort_values("missing_rate_after_codes", ascending=False).head(20).iloc[::-1]
        vals = top20["missing_rate_after_codes"] * 100.0
        colors = ["#C44E52" if v >= 50 else ("#DD8452" if v >= 10 else "#4C72B0") for v in vals]
        ax.barh(top20["variable"], vals, color=colors, edgecolor="black", linewidth=0.5)
        for idx_b, (v, var) in enumerate(zip(vals, top20["variable"])):
            ax.text(v + 0.8, idx_b, f"{v:.1f}%", va="center", fontsize=8.5)
        ax.set_xlim(0, min(115, max(vals.max() * 1.18, 12)))
        ax.set_xlabel("Missing Rate After Special-Code Conversion (%)")
        ax.set_title(title, fontweight="bold", fontsize=11)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_02_missingness_top20.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Leakage Audit: Univariate ROC AUC (Top 18 predictors per dataset, color-coded by status)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0))
    for ax, info, title in [
        (axes[0], strict_info, "Strict Dataset — Top 18 Univariate ROC AUC (No Leakage)"),
        (axes[1], full_info, "Full Dataset — Top 18 Univariate ROC AUC (Leakage Audit)"),
    ]:
        adf = info["audit_df"].copy()
        adf = adf[(adf["variable"] != TARGET) & (adf["variable"] != ID_COL) & (adf["univariate_auc"].notna())]
        adf = adf[adf["identical_to"] == ""]
        top18 = adf.sort_values("univariate_auc", ascending=False).head(18).iloc[::-1]
        col_map = {
            "mandatory": "#B22222",
            "target-derived": "#E67E22",
            "hidden-proxy": "#8E44AD",
            "survey-design": "#7F8C8D",
            "": "#2E86AB",
        }
        bar_colors = [col_map.get(cat, "#2E86AB") for cat in top18["exclusion_category"]]
        ax.barh(top18["variable"], top18["univariate_auc"], color=bar_colors, edgecolor="black", linewidth=0.5)
        ax.axvline(0.85, color="#B22222", ls="--", lw=1.2, label="Leakage Flag (0.85)")
        for idx_b, v in enumerate(top18["univariate_auc"]):
            ax.text(v + 0.008, idx_b, f"{v:.3f}", va="center", fontsize=8.5)
        ax.set_xlim(0.45, 1.07)
        ax.set_xlabel("Single-Feature Univariate ROC AUC (Non-Null)")
        ax.set_title(title, fontweight="bold", fontsize=11)
    # Custom legend on right plot
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#2E86AB", edgecolor="black", label="Valid Predictor (Kept)"),
        Patch(facecolor="#B22222", edgecolor="black", label="Mandatory Exclusion"),
        Patch(facecolor="#E67E22", edgecolor="black", label="Target-Derived Leakage"),
        Patch(facecolor="#8E44AD", edgecolor="black", label="Hidden Proxy (ASDDrType_23)"),
    ]
    axes[1].legend(handles=legend_handles, loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_03_leakage_audit_auc.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 4. Preprocessing Ablation Comparison (ROC AUC & GPS across strict & full)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))
    for ax, ds_name, title in [
        (axes[0], "strict", "Strict Dataset (N = 32,934) — Preprocessing Ablation"),
        (axes[1], "full", "Full Dataset (N = 1,978) — Preprocessing Ablation"),
    ]:
        sub = abl_df[abl_df["dataset"] == ds_name].copy()
        short_lbl = sub["config"].str.replace(" | ", "\n", regex=False)
        y_pos = np.arange(len(sub))
        h = 0.36
        ax.barh(y_pos - h / 2, sub["AUC_mean"], height=h, label="ROC AUC", color="#2E86AB", edgecolor="black", lw=0.4)
        ax.barh(y_pos + h / 2, sub["GPS_mean"], height=h, label="GPS", color="#55A868", edgecolor="black", lw=0.4)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([c.split(" | ")[0] + " (" + c.split(" | ")[1] + ", " + c.split(" | ")[2] + ")" for c in sub["config"]], fontsize=7.8)
        ax.invert_yaxis()
        xmin = max(0.4, float(min(sub["AUC_mean"].min(), sub["GPS_mean"].min())) - 0.06)
        xmax = min(1.0, float(max(sub["AUC_mean"].max(), sub["GPS_mean"].max())) + 0.06)
        ax.set_xlim(xmin, xmax)
        ax.set_xlabel("5-Fold Stratified CV Score")
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_04_preprocessing_ablation.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved 4 EDA & Preprocessing figures to figures/.")


def export_data_xlsx(strict_info: Dict, full_info: Dict, abl_df: pd.DataFrame):
    """Export clean multi-sheet Data.xlsx using fast xlsxwriter engine."""
    out_path = PROC_DIR / "Data.xlsx"
    print(f"\nExporting multi-sheet Excel workbook: {out_path} ...")
    t0 = time.time()

    overview = pd.DataFrame(
        [
            {
                "Dataset": "Strict (Primary)",
                "Raw_File": "nsch_2023_ml_ready_strict.csv",
                "Rows": strict_info["raw_shape"][0],
                "Raw_Columns": strict_info["raw_shape"][1],
                "Duplicate_Rows": strict_info["dup_rows"],
                "Target_0_Count": strict_info["target_counts"][0],
                "Target_1_Count": strict_info["target_counts"][1],
                "Flourishing_Rate_%": round(100.0 * strict_info["target_rate"], 2),
                "Excluded_Columns": strict_info["excluded_count"],
                "Valid_Predictors_All": len(strict_info["valid_cols"]),
                "Exact_Duplicate_Cols": len(strict_info["valid_cols"]) - len(strict_info["dedup_cols"]),
                "Active_Unique_Predictors": len(strict_info["dedup_cols"]),
                "Numeric_Predictors": len(strict_info["ftypes_dedup"]["numeric"]),
                "Categorical_Predictors": len(strict_info["ftypes_dedup"]["categorical"]),
                "CV_Splits": "5-Fold Stratified (SEED=42)",
            },
            {
                "Dataset": "Full (High-Dim Companion)",
                "Raw_File": "nsch_2023_ml_ready_full.csv",
                "Rows": full_info["raw_shape"][0],
                "Raw_Columns": full_info["raw_shape"][1],
                "Duplicate_Rows": full_info["dup_rows"],
                "Target_0_Count": full_info["target_counts"][0],
                "Target_1_Count": full_info["target_counts"][1],
                "Flourishing_Rate_%": round(100.0 * full_info["target_rate"], 2),
                "Excluded_Columns": full_info["excluded_count"],
                "Valid_Predictors_All": len(full_info["valid_cols"]),
                "Exact_Duplicate_Cols": len(full_info["valid_cols"]) - len(full_info["dedup_cols"]),
                "Active_Unique_Predictors": len(full_info["dedup_cols"]),
                "Numeric_Predictors": len(full_info["ftypes_dedup"]["numeric"]),
                "Categorical_Predictors": len(full_info["ftypes_dedup"]["categorical"]),
                "CV_Splits": "5-Fold Stratified (SEED=42)",
            },
        ]
    )

    strict_active_df = strict_info["clean_df"][[ID_COL, TARGET] + strict_info["dedup_cols"]]
    full_active_df = full_info["clean_df"][[ID_COL, TARGET] + full_info["dedup_cols"]]

    with pd.ExcelWriter(out_path, engine="xlsxwriter") as writer:
        overview.to_excel(writer, sheet_name="Overview", index=False)
        strict_info["dict_df"].to_excel(writer, sheet_name="Strict_Data_Dictionary", index=False)
        strict_info["excl_df"].to_excel(writer, sheet_name="Strict_Exclusion_Table", index=False)
        full_info["dict_df"].to_excel(writer, sheet_name="Full_Data_Dictionary", index=False)
        full_info["excl_df"].to_excel(writer, sheet_name="Full_Exclusion_Table", index=False)
        abl_df.to_excel(writer, sheet_name="Preprocessing_Ablation", index=False)
        strict_active_df.to_excel(writer, sheet_name="Strict_Clean_Data", index=False)
        full_active_df.to_excel(writer, sheet_name="Full_Clean_Data", index=False)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported Data.xlsx ({size_mb:.2f} MB) in {time.time() - t0:.1f}s.")


def main():
    t_start = time.time()
    pdf_catalog = parse_pdf_variable_directory(DOCS_DIR / "Complete Variable Names.pdf")
    print(f"Parsed {len(pdf_catalog)} derived NSCH variable definitions from Complete Variable Names.pdf.")

    # Extra verified hidden-proxy exclusions (full dataset only — ASDDrType_23 has 0% flourishing on codes 3/4/5 -> AUC=0.9361)
    full_extra_proxies = {
        "ASDDrType_23": (
            "Hidden target-proxy / cohort artifact in full dataset: codes 3/4/5 have 0.00% flourishing "
            "(856/856 non-flourishing) vs. 85-89% on codes 1/2 -> univariate AUC=0.9361"
        )
    }

    strict_info = process_dataset("strict", RAW_DIR / "nsch_2023_ml_ready_strict.csv", pdf_catalog, {})
    full_info = process_dataset("full", RAW_DIR / "nsch_2023_ml_ready_full.csv", pdf_catalog, full_extra_proxies)

    # Quick cohort composition diagnostic on full (why autism_23 is constant)
    full_raw = pd.read_csv(RAW_DIR / "nsch_2023_ml_ready_full.csv")
    print("\n--- Cohort Composition Diagnostic on FULL (1,978 rows) ---")
    for col in ("autism_23", "AutismInd_23", "MEDB10ScrQ5_23", "age3_23", "SC_CSHCN"):
        if col in full_raw.columns:
            print(f"  {col}: {full_raw[col].value_counts(dropna=False).to_dict()}")

    # Run Part 1 empirical preprocessing ablation on BOTH datasets
    abl_strict = run_preprocessing_ablation(strict_info)
    abl_full = run_preprocessing_ablation(full_info)
    abl_df = pd.concat([abl_strict, abl_full], ignore_index=True)
    abl_df.to_csv(TAB_DIR / "part1_preprocessing_ablation.csv", index=False)

    # Generate figures & Data.xlsx
    generate_eda_figures(strict_info, full_info, abl_df)
    export_data_xlsx(strict_info, full_info, abl_df)

    print(f"\nPART 1 COMPLETED SUCCESSFULLY in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
