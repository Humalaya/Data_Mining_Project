"""
preprocess.py  --  shared preprocessing for CENG 464

import this module: 

    import sys
    from preprocess import load_inputs, cv_splits, build_preprocessor

    X, y, folds, ftypes = load_inputs("../data")
    pre = build_preprocessor(ftypes)             # unfitted sklearn ColumnTransformer
    for k, (tr, te) in cv_splits(folds):
        pipe = Pipeline([("prep", clone(pre)), ("clf", model)])
        pipe.fit(X.iloc[tr], y.iloc[tr]); pipe.predict_proba(X.iloc[te])

Everything that learns from data (imputation statistics, scaling, encoder levels)
is fitted inside the Pipeline, i.e. only on the training fold.
All randomness: random_state = 42.
"""
import json, os, re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TARGET = "flourishing_all4"
ID_COL = "child_id"
AGE_COL = "SC_AGE_YEARS"
CLEAN_FILE = "nsch_clean_v3.csv"   # v3 = strict NSCH extract, written by 01_preprocessing.py (v2: 1978-row extract)
FOLDS_FILE = "folds_v3.csv"

# ---- special response codes -------------------------------------------------
NARROW_CODES = {90, 95, 96, 99}                       # valid answers are small integers
WIDE_CODES = {990, 995, 996, 999, 9990, 9995, 9996, 9999}   # only outside the valid range


def convert_special_codes(df, skip=(ID_COL, TARGET)):
    """Convert special/missing/not-applicable codes to NaN.

    Narrow columns (largest valid value < 90): 90, 95, 96, 99 -> NaN.
    Wide columns (valid values reach >= 90, e.g. FPL 50-400, birth weight in oz,
    height/weight, parent age): only codes outside the valid range (990+, 9990, 9999 ...)
    are converted, otherwise real values such as 96 oz would be destroyed.
    Returns (converted_df, log_df, wide_columns).
    """
    df = df.copy()
    rows, wide_cols = [], []
    for c in df.columns:
        if c in skip:
            continue
        s = df[c]
        vmax = s[~s.isin(NARROW_CODES | WIDE_CODES)].max()
        wide = bool(vmax >= 90)
        codes = WIDE_CODES if wide else NARROW_CODES
        if wide:
            wide_cols.append(c)
        m = s.isin(codes)
        if m.any():
            for code, n in s[m].value_counts().items():
                rows.append({"variable": c, "code": float(code), "n_rows": int(n), "wide_range_col": wide})
            df.loc[m, c] = np.nan
    return df, pd.DataFrame(rows), wide_cols


# ---- feature typing ---------------------------------------------------------
def split_feature_types(X, max_cat_levels=12):
    """Label-free typing: <= 12 distinct observed values -> categorical (coded survey answer),
    otherwise numeric (counts, ages, FPL %, height, weight ...)."""
    nun = X.nunique(dropna=True)
    cat = [c for c in X.columns if nun[c] <= max_cat_levels]
    num = [c for c in X.columns if nun[c] > max_cat_levels]
    return {"numeric": num, "categorical": cat}


# ---- optional rule-based fill for structural (age-restricted) missingness -----
class StructuralNAFiller(BaseEstimator, TransformerMixin):
    """Sets NaN -> `fill` (default -1 = 'not applicable') when the child's age lies outside
    the age band in which the question was asked. Rule-based (no statistics are learned
    from the training labels). Only genuine in-band missing values are left for the imputer."""

    def __init__(self, bands=None, age_col=AGE_COL, fill=-1):
        self.bands, self.age_col, self.fill = bands, age_col, fill

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        age = X[self.age_col]
        for c, (lo, hi) in (self.bands or {}).items():
            if c in X.columns:
                out = ((age < lo) | (age > hi)) & X[c].isna()
                X.loc[out, c] = self.fill
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features)


def build_preprocessor(ftypes, encoding="ordinal", scale=None, add_missing_indicator=False,
                       structural_bands=None):
    """Unfitted preprocessing ColumnTransformer (wrap it in a Pipeline with your model).

    encoding : 'ordinal' -> keep the integer survey codes (tree models, NB, k-NN after scaling)
               'onehot'  -> one-hot the categorical columns (linear / SVM / MLP)
    scale    : standardise numeric columns; default True for 'onehot', False for 'ordinal'
    add_missing_indicator : append 0/1 'was missing' columns (RQ2-E1)
    structural_bands : dict {col: (age_min, age_max)} -> 'not applicable' fill (see StructuralNAFiller)

    Imputation: numeric -> median, categorical -> most frequent (mode); fitted on the training fold only.
    """
    if scale is None:
        scale = encoding == "onehot"
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=add_missing_indicator))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_steps = [("impute", SimpleImputer(strategy="most_frequent", add_indicator=add_missing_indicator))]
    if encoding == "onehot":
        cat_steps.append(("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", drop="if_binary",
                                                  min_frequency=10, sparse_output=False)))
    elif encoding != "ordinal":
        raise ValueError("encoding must be 'ordinal' or 'onehot'")
    ct = ColumnTransformer(
        [("num", Pipeline(num_steps), ftypes["numeric"]),
         ("cat", Pipeline(cat_steps), ftypes["categorical"])],
        remainder="drop", verbose_feature_names_out=False)
    ct.set_output(transform="pandas")
    steps = []
    if structural_bands:
        steps.append(("structural_na", StructuralNAFiller(bands=structural_bands)))
    steps.append(("columns", ct))
    return Pipeline(steps)


# ---- loading helpers --------------------------------------------------------
def load_inputs(data_dir="data", drop_subgroup=False, drop_identical_duplicates=False,
                meta_dir=None):
    """Return X (clean predictors), y, folds_df, ftypes.

    drop_subgroup : remove income/insurance/family-type/race variables from X
                    (use for E2 where they are evaluation-only; they stay in `meta`).
    drop_identical_duplicates : keep one column from each group of exactly identical columns.
    """
    clean = pd.read_csv(os.path.join(data_dir, CLEAN_FILE))
    folds = pd.read_csv(os.path.join(data_dir, FOLDS_FILE))
    assert (clean[ID_COL].values == folds[ID_COL].values).all(), "row order mismatch"
    y = clean[TARGET]
    X = clean.drop(columns=[ID_COL, TARGET])
    meta_dir = meta_dir or os.path.join(os.path.dirname(os.path.abspath(data_dir)), "tables")
    audit_path = os.path.join(meta_dir, "variable_audit.csv")
    if (drop_subgroup or drop_identical_duplicates) and os.path.exists(audit_path):
        a = pd.read_csv(audit_path).set_index("variable")
        if drop_subgroup:
            sub = a.index[a["subgroup_tag"].fillna("") != ""]
            X = X.drop(columns=[c for c in sub if c in X.columns])
        if drop_identical_duplicates:
            dup = a.index[a["identical_to"].fillna("") != ""]   # later members of an identical group
            X = X.drop(columns=[c for c in dup if c in X.columns])
    return X, y, folds, split_feature_types(X)


def cv_splits(folds_df):
    """Yield (fold, (train_idx, test_idx)) using the shared folds.csv (row position based)."""
    f = folds_df["fold"].values
    for k in sorted(np.unique(f)):
        yield int(k), (np.where(f != k)[0], np.where(f == k)[0])
