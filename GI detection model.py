# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'model_deploy')
os.makedirs(OUT, exist_ok=True)

RNG = 42
META = ['sample_name', 'Cohort', 'label', 'age', 'sex', 'stage']
CANCER = ['EC', 'GC', 'CRC', 'HCC', 'PC', 'BTC']
CAP = 1500
N_FOLDS = 5
BASE = ['RF', 'LGB', 'SVM']


def make_learners():
    return {
        'RF': RandomForestClassifier(n_estimators=300, max_features='sqrt',
                                     min_samples_leaf=3,
                                     class_weight='balanced_subsample',
                                     random_state=RNG, n_jobs=-1),
        'LGB': lgb.LGBMClassifier(n_estimators=150, learning_rate=0.08, num_leaves=31,
                                  min_child_samples=20, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.4, reg_alpha=0.1, reg_lambda=0.2,
                                  class_weight='balanced', random_state=RNG,
                                  n_jobs=-1, verbose=-1),
        'SVM': SVC(kernel='linear', C=1.0, probability=True,
                   class_weight='balanced', random_state=RNG),
    }


def impute(Xtr, Xva):
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    return (np.where(np.isnan(Xtr), med, Xtr),
            np.where(np.isnan(Xva), med, Xva))


def bh(p):
    n = len(p)
    o = np.argsort(p)
    q = p[o] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    fdr = np.empty(n)
    fdr[o] = np.clip(q, 0, 1)
    return fdr


def cohens_d_core(a, b):
    va, vb = a.var(ddof=1), b.var(ddof=1)
    sp = np.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / max(len(a) + len(b) - 2, 1))
    return (a.mean() - b.mean()) / sp


def select_feats(Xtr, ytr, cap=CAP):
    X1, X0 = Xtr[ytr == 1], Xtr[ytr == 0]
    p = mannwhitneyu(X1, X0, axis=0, alternative='two-sided',
                     method='asymptotic').pvalue
    p = np.where(np.isfinite(np.asarray(p, float)), np.asarray(p, float), 1.0)
    fdr = bh(p)
    keep = np.where(fdr < 0.05)[0]
    if len(keep) == 0:
        keep = np.argsort(p)[:min(cap, Xtr.shape[1])]
    if len(keep) > cap:
        d = np.array([cohens_d_core(X1[:, j], X0[:, j]) for j in keep])
        keep = keep[np.argsort(-np.abs(d))][:cap]
    return np.sort(keep)


def load():
    tr = pd.read_pickle(f'{HERE}/v4_combined.pkl')
    feats = [c for c in tr.columns if c not in META]
    y = tr['label'].astype(str).isin(CANCER).astype(int).to_numpy()
    X = tr[feats].astype(float).to_numpy()
    sn = tr['sample_name'].astype(str).to_numpy()

    merged = pd.read_pickle(f'{HERE}/cohort_merged.pkl')
    cohorts = {}
    for coh in ['Internal validation', 'External validation 1', 'External validation 2']:
        s = merged[merged.file_cohort == coh].reset_index(drop=True)
        cohorts[coh] = dict(
            name=s['sample_name'].astype(str).to_numpy(),
            grp=s['Group'].astype(str).to_numpy(),
            X=s[feats].astype(float).to_numpy(),
        )
    return X, y, sn, feats, cohorts


def main():
    X, y, sn, feats, cohorts = load()

    Ximp, _ = impute(X, X[:1])
    sel = select_feats(Ximp, y)

    sc_full = StandardScaler().fit(Ximp[:, sel])
    Zfull = sc_full.transform(Ximp[:, sel])

    oof = np.zeros((len(y), 3))
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RNG)
    for tr_i, te_i in skf.split(Zfull, y):
        sc = StandardScaler().fit(Zfull[tr_i])
        Ztr, Zte = sc.transform(Zfull[tr_i]), sc.transform(Zfull[te_i])
        for bi, b in enumerate(BASE):
            mdl = make_learners()[b].fit(Ztr, y[tr_i])
            oof[te_i, bi] = mdl.predict_proba(Zte)[:, 1]

    meta = LogisticRegression(max_iter=2000).fit(oof, y)

    base_full = {b: make_learners()[b].fit(Zfull, y) for b in BASE}

    med_full = np.nanmedian(Ximp, axis=0)
    med_full = np.where(np.isfinite(med_full), med_full, 0.0)

    def score_X(Xq):
        Xq_imp = np.where(np.isnan(Xq), med_full, Xq)
        Zq = sc_full.transform(Xq_imp[:, sel])
        P = np.column_stack([base_full[b].predict_proba(Zq)[:, 1] for b in BASE])
        return meta.predict_proba(P)[:, 1], P

    tr_score = meta.predict_proba(oof)[:, 1]
    tr_df = pd.DataFrame({'sample_name': sn, 'score': tr_score,
                          'bRF': oof[:, 0], 'bLGB': oof[:, 1], 'bSVM': oof[:, 2]})
    tr_df.to_csv(f'{OUT}/train_oof_scores.csv', index=False, encoding='utf-8-sig')

    all_scores = []
    for coh, d in cohorts.items():
        score, P = score_X(d['X'])
        for i in range(len(d['grp'])):
            all_scores.append(dict(
                cohort=coh, sample_name=d['name'][i], group=d['grp'][i],
                score=score[i], bRF=P[i, 0], bLGB=P[i, 1], bSVM=P[i, 2]))

    sco_df = pd.DataFrame(all_scores)
    sco_df.to_csv(f'{OUT}/validation_scores.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
