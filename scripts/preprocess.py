"""
preprocess.py — Shared, leak-free preprocessing and evaluation utilities for CENG 464.

Supports both datasets:
  - strict : nsch_strict_clean.csv (32,934 rows, narrower ML-ready schema)
  - full   : nsch_full_clean.csv   (1,978 rows, complete NSCH 2023 raw+derived schema)

Key design guarantees:
  1. All statistics (imputation medians/modes, scalers, encoders) are fitted strictly
     on training folds only — zero data leakage.
  2. Supports both standard sklearn Pipelines (build_preprocessor) and an optimized
     FoldPreprocessor that fits once per fold and slices feature subsets cleanly
     (5-10x speedup across repeated RQ1 subset experiments while mathematically identical).
  3. Includes General Performance Score (GPS; De Diego et al., 2022) alongside CA, F1,
     Precision, Recall, Specificity, NPV, and ROC AUC.
  4. Reproducible randomness: SEED = 42 everywhere.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TARGET = "flourishing_all4"
ID_COL = "child_id"
AGE_COL = "SC_AGE_YEARS"

# NSCH 2023 special / skip / missing response codes
NARROW_CODES = {90, 95, 96, 99}
WIDE_CODES = {990, 995, 996, 999, 9990, 9995, 9996, 9999}

# Mandatory exclusions specified in CENG 464 Project Description
MANDATORY_TARGET_ITEMS = ["K6Q71_R", "K7Q82_R", "K7Q83_R", "K7Q84_R", "K7Q85_R"]
SURVEY_DESIGN_COLS = ["FWC", "STRATUM", "FIPSST"]

# Target-proximal flourishing / school-engagement derivatives (NSCH 2023)
FLOURISHING_PROXIMAL_COLS = [
    "K6Q70_R", "K6Q72_R", "K6Q73_R",
    "flrsh0to5ct", "flrish0to5_23", "tender_23", "resil0to5_23", "curious0to5_23", "smile_23",
    "flrsh6to17ct", "flrish6to17_23", "curious6to17_23", "finishes_23", "resil6to17_23",
    "flourish6mto17_23",
    "nomFlrish6mto5_23", "nomFlrish6to17_23", "nomFlrish6to17CSHCN_23",
    "cares_23", "homework_23", "SchlEngage_23",
]


def convert_special_codes(
    df: pd.DataFrame,
    skip: Sequence[str] = (ID_COL, TARGET),
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Convert NSCH special/skip/missing codes to NaN without corrupting valid numeric values.

    - Narrow columns (max valid value outside special codes < 90): convert {90, 95, 96, 99} -> NaN.
    - Wide columns (valid values reach >= 90, e.g. FPL 50-400, height, weight, birth_yr,
      birth weight in oz): convert only {990, 995, 996, 999, 9990, 9995, 9996, 9999} -> NaN.
      (Special safeguard: for BIRTH_YR, valid years are ~2005-2023 so 9999 is converted.)
    """
    out = df.copy()
    log_rows = []
    wide_cols = []
    all_special = NARROW_CODES | WIDE_CODES

    for c in out.columns:
        if c in skip:
            continue
        s = out[c]
        if not pd.api.types.is_numeric_dtype(s):
            s_num = pd.to_numeric(s.astype(str).str.strip().replace("", np.nan), errors="coerce")
            if s_num.notna().sum() > 0 or s.astype(str).str.strip().eq("").all():
                out[c] = s_num
                s = s_num
            else:
                continue
        valid_vals = s[~s.isin(all_special)].dropna()
        vmax = float(valid_vals.max()) if len(valid_vals) > 0 else 0.0
        is_wide = vmax >= 90.0
        codes = WIDE_CODES if is_wide else NARROW_CODES
        if is_wide:
            wide_cols.append(c)
        mask = s.isin(codes)
        if mask.any():
            for code, cnt in s[mask].value_counts().items():
                log_rows.append(
                    {
                        "variable": c,
                        "code": float(code),
                        "n_rows": int(cnt),
                        "pct_rows": round(100.0 * int(cnt) / len(out), 4),
                        "wide_range_col": is_wide,
                    }
                )
            out[c] = out[c].astype("float64")
            out.loc[mask, c] = np.nan

    log_df = pd.DataFrame(log_rows)
    return out, log_df, wide_cols


def split_feature_types(X: pd.DataFrame, max_cat_levels: int = 12) -> Dict[str, List[str]]:
    """Label-free feature typing: <= max_cat_levels unique non-null values -> categorical; else numeric."""
    nun = X.nunique(dropna=True)
    cat = [c for c in X.columns if nun[c] <= max_cat_levels]
    num = [c for c in X.columns if nun[c] > max_cat_levels]
    return {"numeric": num, "categorical": cat}


def subset_feature_types(ftypes: Dict[str, List[str]], cols: Iterable[str]) -> Dict[str, List[str]]:
    col_set = set(cols)
    return {
        "numeric": [c for c in ftypes["numeric"] if c in col_set],
        "categorical": [c for c in ftypes["categorical"] if c in col_set],
    }


def build_preprocessor(
    ftypes: Dict[str, List[str]],
    encoding: str = "ordinal",
    scale: Optional[bool] = None,
    add_missing_indicator: bool = False,
    num_imputer: str = "median",
    sparse_output: bool = False,
    min_frequency: int = 10,
) -> ColumnTransformer:
    """Build an unfitted scikit-learn ColumnTransformer for use inside a Pipeline.

    Parameters
    ----------
    ftypes : dict with keys 'numeric' and 'categorical'
    encoding : 'ordinal' (integer survey codes) or 'onehot' (OneHotEncoder for linear/SVM/MLP)
    scale : whether to apply StandardScaler to numeric (and ordinal-encoded if desired)
    add_missing_indicator : append binary missingness indicators
    num_imputer : 'median', 'mean', or 'knn'
    sparse_output : if True and encoding=='onehot', returns sparse matrix (faster/less RAM)
    """
    if scale is None:
        scale = encoding == "onehot"

    transformers = []

    if ftypes["numeric"]:
        if num_imputer == "knn":
            imp = KNNImputer(n_neighbors=5, add_indicator=add_missing_indicator)
        elif num_imputer in ("median", "mean"):
            imp = SimpleImputer(strategy=num_imputer, add_indicator=add_missing_indicator)
        else:
            raise ValueError(f"Unsupported num_imputer: {num_imputer}")
        num_steps = [("impute", imp)]
        if scale:
            num_steps.append(("scale", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), list(ftypes["numeric"])))

    if ftypes["categorical"]:
        cat_steps = [
            ("impute", SimpleImputer(strategy="most_frequent", add_indicator=add_missing_indicator))
        ]
        if encoding == "onehot":
            cat_steps.append(
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        drop="if_binary",
                        min_frequency=min_frequency,
                        sparse_output=sparse_output,
                    ),
                )
            )
        elif encoding == "ordinal":
            if scale:
                cat_steps.append(("scale", StandardScaler()))
        else:
            raise ValueError("encoding must be 'ordinal' or 'onehot'")
        transformers.append(("cat", Pipeline(cat_steps), list(ftypes["categorical"])))

    ct = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
        sparse_threshold=0.3 if sparse_output else 0.0,
    )
    if not sparse_output:
        ct.set_output(transform="pandas")
    return ct


class FoldPreprocessor:
    """Leak-free, fit-once-per-fold preprocessor that supports fast column-subset slicing.

    Fits univariate imputers, scalers, and one-hot encoders strictly on X_train once per CV fold.
    Because SimpleImputer, StandardScaler, and OneHotEncoder act independently per input column,
    transforming once and slicing the resulting columns for any feature subset `cols` is
    mathematically identical to refitting ColumnTransformer on `X[cols]`, while avoiding
    100+ redundant fits during RQ1 subset sweeps.
    """

    def __init__(
        self,
        ftypes: Dict[str, List[str]],
        encoding: str = "ordinal",
        scale: Optional[bool] = None,
        min_frequency: int = 10,
    ):
        self.ftypes = ftypes
        self.encoding = encoding
        self.scale = (encoding == "onehot") if scale is None else scale
        self.min_frequency = min_frequency
        self.col_to_out_idx_: Dict[str, List[int]] = {}
        self.out_names_: List[str] = []
        self._num_imp = None
        self._num_scaler = None
        self._cat_imp = None
        self._cat_ohe = None
        self._cat_scaler = None

    def fit_transform_pair(
        self, X_tr: pd.DataFrame, X_te: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray]:
        tr_blocks, te_blocks = [], []
        self.col_to_out_idx_ = {}
        self.out_names_ = []
        cursor = 0

        num_cols = [c for c in self.ftypes["numeric"] if c in X_tr.columns]
        cat_cols = [c for c in self.ftypes["categorical"] if c in X_tr.columns]

        if num_cols:
            self._num_imp = SimpleImputer(strategy="median")
            tr_num = self._num_imp.fit_transform(X_tr[num_cols].to_numpy(dtype=np.float32))
            te_num = self._num_imp.transform(X_te[num_cols].to_numpy(dtype=np.float32))
            if self.scale:
                self._num_scaler = StandardScaler()
                tr_num = self._num_scaler.fit_transform(tr_num)
                te_num = self._num_scaler.transform(te_num)
            for j, c in enumerate(num_cols):
                self.col_to_out_idx_[c] = [cursor + j]
                self.out_names_.append(c)
            cursor += len(num_cols)
            tr_blocks.append(tr_num.astype(np.float32, copy=False))
            te_blocks.append(te_num.astype(np.float32, copy=False))

        if cat_cols:
            self._cat_imp = SimpleImputer(strategy="most_frequent")
            tr_cat = self._cat_imp.fit_transform(X_tr[cat_cols].to_numpy(dtype=np.float32))
            te_cat = self._cat_imp.transform(X_te[cat_cols].to_numpy(dtype=np.float32))

            if self.encoding == "onehot":
                self._cat_ohe = OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    drop="if_binary",
                    min_frequency=self.min_frequency,
                    sparse_output=False,
                    dtype=np.float32,
                )
                tr_ohe = self._cat_ohe.fit_transform(tr_cat)
                te_ohe = self._cat_ohe.transform(te_cat)
                ohe_names = self._cat_ohe.get_feature_names_out(cat_cols)
                # Map each original categorical column to its exact one-hot column indices
                for idx_c, c in enumerate(cat_cols):
                    prefix = f"{c}_"
                    # Count how many output columns belong to feature idx_c
                    # Use categories_ / drop_idx_ / infrequent_categories_ accurately via prefix match
                    # To avoid ambiguity when one col name is prefix of another, compute exact counts
                    pass
                # Exact count per feature using OneHotEncoder internal metadata
                for idx_c, c in enumerate(cat_cols):
                    cats = self._cat_ohe.categories_[idx_c]
                    infreq = (
                        self._cat_ohe.infrequent_categories_[idx_c]
                        if self._cat_ohe.infrequent_categories_ is not None
                        else None
                    )
                    if infreq is not None and len(infreq) > 0:
                        n_out = len(cats) - len(infreq) + 1
                    else:
                        n_out = len(cats)
                    if self._cat_ohe.drop_idx_ is not None and self._cat_ohe.drop_idx_[idx_c] is not None:
                        n_out -= 1
                    self.col_to_out_idx_[c] = list(range(cursor, cursor + n_out))
                    cursor += n_out
                self.out_names_.extend(ohe_names.tolist())
                assert cursor == tr_ohe.shape[1] + (len(num_cols) if num_cols else 0), (
                    f"Cursor mismatch: {cursor} vs {tr_ohe.shape[1] + len(num_cols)}"
                )
                tr_blocks.append(tr_ohe.astype(np.float32, copy=False))
                te_blocks.append(te_ohe.astype(np.float32, copy=False))
            else:
                if self.scale:
                    self._cat_scaler = StandardScaler()
                    tr_cat = self._cat_scaler.fit_transform(tr_cat)
                    te_cat = self._cat_scaler.transform(te_cat)
                for j, c in enumerate(cat_cols):
                    self.col_to_out_idx_[c] = [cursor + j]
                    self.out_names_.append(c)
                cursor += len(cat_cols)
                tr_blocks.append(tr_cat.astype(np.float32, copy=False))
                te_blocks.append(te_cat.astype(np.float32, copy=False))

        Z_tr = np.hstack(tr_blocks) if len(tr_blocks) > 1 else tr_blocks[0]
        Z_te = np.hstack(te_blocks) if len(te_blocks) > 1 else te_blocks[0]
        return Z_tr, Z_te

    def slice_indices(self, cols: Sequence[str]) -> List[int]:
        idxs: List[int] = []
        for c in cols:
            if c in self.col_to_out_idx_:
                idxs.extend(self.col_to_out_idx_[c])
        return idxs


def compute_gps(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    """Compute General Performance Score (GPS; De Diego et al., 2022) and Specificity / NPV.

    GPS = harmonic mean of Precision (PPV), Recall (Sensitivity), Specificity (TNR), and NPV:
        GPS = 4 / (1/PPV + 1/TPR + 1/TNR + 1/NPV)
    Returns (gps, specificity, npv).
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0

    rates = [ppv, tpr, tnr, npv]
    if any(r <= 0.0 for r in rates):
        gps = 0.0
    else:
        gps = float(4.0 / sum(1.0 / r for r in rates))
    return gps, float(tnr), float(npv)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Return full CENG 464 required classification metrics: CA, F1, Precision, Recall, GPS, ROC_AUC."""
    gps, spec, npv = compute_gps(y_true, y_pred)
    out = {
        "CA": float(accuracy_score(y_true, y_pred)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "Specificity": spec,
        "NPV": npv,
        "GPS": gps,
        "ROC_AUC": float(roc_auc_score(y_true, y_score)) if y_score is not None else np.nan,
    }
    return out


def load_dataset(
    dataset: str = "strict",
    project_root: Optional[Path] = None,
    drop_identical_duplicates: bool = True,
    drop_subgroup: bool = False,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, Dict[str, List[str]]]:
    """Load cleaned dataset ('strict' or 'full') and its fixed 5-fold stratified CV splits."""
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
    data_dir = root / "data" / "processed"
    tab_dir = root / "tables"

    if dataset not in ("strict", "full"):
        raise ValueError("dataset must be 'strict' or 'full'")

    clean = pd.read_csv(data_dir / f"nsch_{dataset}_clean.csv")
    folds = pd.read_csv(data_dir / f"folds_{dataset}.csv")
    assert (clean[ID_COL].values == folds[ID_COL].values).all(), "Row order mismatch between clean CSV and folds!"

    y = clean[TARGET].astype(int)
    X = clean.drop(columns=[ID_COL, TARGET])

    audit_path = tab_dir / f"{dataset}_variable_audit.csv"
    if (drop_identical_duplicates or drop_subgroup) and audit_path.exists():
        audit = pd.read_csv(audit_path).set_index("variable")
        if drop_identical_duplicates and "identical_to" in audit.columns:
            dups = audit.index[audit["identical_to"].fillna("") != ""]
            X = X.drop(columns=[c for c in dups if c in X.columns])
        if drop_subgroup and "subgroup_tag" in audit.columns:
            subs = audit.index[audit["subgroup_tag"].fillna("") != ""]
            X = X.drop(columns=[c for c in subs if c in X.columns])

    return X, y, folds, split_feature_types(X)


def cv_splits(folds_df: pd.DataFrame):
    """Yield (fold_id, (train_idx, test_idx)) using fixed folds CSV."""
    f = folds_df["fold"].to_numpy()
    for k in sorted(np.unique(f)):
        yield int(k), (np.where(f != k)[0], np.where(f == k)[0])


def load_inputs(
    data_dir: str = "data/processed",
    dataset: str = "strict",
    drop_subgroup: bool = False,
    drop_identical_duplicates: bool = True,
    meta_dir: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, Dict[str, List[str]]]:
    """Compatibility wrapper for scripts importing load_inputs() on the shared processed dataset."""
    p = Path(data_dir).resolve()
    project_root = p.parent.parent if p.name == "processed" else p.parent
    return load_dataset(
        dataset=dataset,
        project_root=project_root,
        drop_identical_duplicates=drop_identical_duplicates,
        drop_subgroup=drop_subgroup,
    )
