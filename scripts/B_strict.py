"""Strict classification. Adapted from project_full scripts/03 and 06a."""
import os
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[name]='1'
import json
from pathlib import Path
from typing import Dict, Tuple
import pandas as pd
import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_auc_score, roc_curve
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from preprocess import (
    SEED,
    FoldPreprocessor,
    compute_classification_metrics,
    cv_splits,
    load_dataset,
)

def make_models(pos_weight: float, is_large: bool) -> Dict[str, Tuple[str, str, object]]:
    """Return {name: (family_label, prep_mode, unfitted_estimator)}.

    prep_mode in {'onehot_scaled', 'ordinal_scaled', 'ordinal_raw'}
    """
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier
    return {
        "Logistic Regression": (
            "Linear",
            "onehot_scaled",
            LogisticRegression(C=0.1, max_iter=1500, class_weight="balanced", random_state=SEED),
        ),
        "LDA": (
            "Generative Linear",
            "onehot_scaled",
            LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        ),
        "Gaussian Naive Bayes": (
            "Probabilistic Bayes",
            "ordinal_scaled",
            GaussianNB(),
        ),
        "Linear SVM (Calibrated)": (
            "Margin (SVM)",
            "onehot_scaled",
            CalibratedClassifierCV(
                LinearSVC(C=0.05, class_weight="balanced", max_iter=3000, random_state=SEED),
                cv=3,
                method="sigmoid",
            ),
        ),
        "k-NN (k=25)": (
            "Instance-Based",
            "ordinal_scaled",
            KNeighborsClassifier(n_neighbors=25, weights="distance", n_jobs=2),
        ),
        "MLP Neural Network": (
            "Neural Network",
            "onehot_scaled",
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                alpha=1e-3,
                learning_rate_init=1e-3,
                max_iter=120,
                early_stopping=True,
                n_iter_no_change=10,
                random_state=SEED,
            ),
        ),
        "Decision Tree (CART)": (
            "Single Tree",
            "ordinal_raw",
            DecisionTreeClassifier(
                max_depth=10 if is_large else 6,
                min_samples_leaf=20 if is_large else 10,
                class_weight="balanced",
                random_state=SEED,
            ),
        ),
        "Random Forest": (
            "Bagged Ensemble",
            "ordinal_raw",
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=3 if is_large else 2,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=2,
            ),
        ),
        "Extra Trees": (
            "Randomized Ensemble",
            "ordinal_raw",
            ExtraTreesClassifier(
                n_estimators=300,
                min_samples_leaf=3 if is_large else 2,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=2,
            ),
        ),
        "AdaBoost": (
            "Reweighting Boost",
            "ordinal_raw",
            AdaBoostClassifier(
                n_estimators=150,
                learning_rate=0.5,
                random_state=SEED,
            ),
        ),
        "HistGradientBoosting": (
            "Histogram Boost",
            "ordinal_raw",
            HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.05,
                max_leaf_nodes=31,
                min_samples_leaf=20,
                class_weight="balanced",
                random_state=SEED,
            ),
        ),
        "XGBoost": (
            "Gradient Boost",
            "ordinal_raw",
            XGBClassifier(
                n_estimators=250,
                learning_rate=0.05,
                max_depth=5 if is_large else 4,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=pos_weight,
                eval_metric="logloss",
                random_state=SEED,
                n_jobs=2,
                tree_method="hist",
            ),
        ),
        "LightGBM": (
            "Leaf-wise Boost",
            "ordinal_raw",
            LGBMClassifier(
                n_estimators=250,
                learning_rate=0.05,
                num_leaves=31 if is_large else 15,
                min_child_samples=20,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=2,
                verbose=-1,
            ),
        ),
    }

ROOT=Path(__file__).resolve().parents[1]
T=ROOT/'tables'
SVM='Linear SVM (Calibrated)'
def inputs():
    X,y,f,t=load_dataset('strict',ROOT)
    fs=json.loads((ROOT/'data/processed/feature_sets_strict.json').read_text())
    assert X.shape==(32934,132) and f.child_id.is_unique and y.equals(f.flourishing_all4)
    assert set(f.fold)==set(range(5)) and y.sum()==18990
    assert set(fs)=={'LGBM','MI','L1-LR','RF'}
    for method in fs:
        for k in [10,25,50,100]:
            for i in range(5):
                cols=fs[method][str(k)][str(i)]
                assert len(cols)==len(set(cols))==k and set(cols)<=set(X)
    return X,y,f,t,fs

def references():
    a=pd.read_csv(T/'classification_fullset_strict_10.csv')
    b=pd.read_csv(T/'classification_rq1_strict.csv')
    b=b[b.algorithm.isin(a.algorithm)].copy()
    assert len(a)==a.algorithm.nunique()==10 and len(b)==51 and b.algorithm.nunique()==3
    assert not b.duplicated(['algorithm','technique','k']).any()
    return a,b

def train(all_models=False):
    X,y,f,t,fs=inputs()
    a,b=references()
    models=make_models((y==0).sum()/y.sum(),True)
    jobs=[(SVM,'Full',132),(SVM,'LGBM',50),('Logistic Regression','Full',132)]
    if all_models:
        jobs=[(m,'Full',132) for m in a.algorithm]+list(b.loc[b.technique!='Full',['algorithm','technique','k']].itertuples(index=False,name=None))
    rows=[]
    for i,(tr,te) in cv_splits(f):
        for mode in sorted({models[m][1] for m,_,_ in jobs}):
            fp=FoldPreprocessor(t,encoding='onehot' if mode=='onehot_scaled' else 'ordinal',scale=mode!='ordinal_raw',min_frequency=10)
            A,B=fp.fit_transform_pair(X.iloc[tr],X.iloc[te])
            for m,tech,k in jobs:
                if models[m][1]!=mode: continue
                ix=slice(None) if tech=='Full' else fp.slice_indices(fs[tech][str(k)][str(i)])
                clf=clone(models[m][2])
                clf.fit(A[:,ix],y.iloc[tr].to_numpy())
                prob=clf.predict_proba(B[:,ix])[:,1]
                pred=(prob>=0.5).astype(int)
                scores=compute_classification_metrics(y.iloc[te].to_numpy(),pred,prob)
                rows.append(dict(algorithm=m,technique=tech,k=k,fold=i,**scores))
                print(i,m,tech,k,round(scores['CA'],5),flush=True)
    d=pd.DataFrame(rows)
    assert len(d)==5*len(jobs) and not d.isna().any().any()
    prefix='new_run' if all_models else 'verification'
    d.to_csv(T/f'{prefix}_folds.csv',index=False)
    s=d.groupby(['algorithm','technique','k'])[list(scores)].agg(['mean','std'])
    s.columns=['_'.join(c) for c in s.columns]
    s.reset_index().to_csv(T/f'{prefix}_results.csv',index=False)
    return s
if __name__=='__main__':
    import sys
    print(train('--all' in sys.argv))
