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
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'tissue_deploy')
os.makedirs(OUT, exist_ok=True)

RNG = 42
META = ['sample_name', 'Cohort', 'label', 'age', 'sex', 'stage']
CANCER = ['EC', 'GC', 'CRC', 'HCC', 'PC', 'BTC']
CCA_MAP = {'CCA': 'BTC'}
CAP = 1500
N_FOLDS = 5
BASE = ['RF', 'LGB', 'SVM']


def make_learners(K):
    return {
        'RF': RandomForestClassifier(n_estimators=300, max_features='sqrt',
                                     min_samples_leaf=2,
                                     class_weight='balanced_subsample',
                                     random_state=RNG, n_jobs=-1),
        'LGB': lgb.LGBMClassifier(objective='multiclass', num_class=K, n_estimators=150,
                                  learning_rate=0.08, num_leaves=31, min_child_samples=20,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.4,
                                  reg_alpha=0.1, reg_lambda=0.2, class_weight='balanced',
                                  random_state=RNG, n_jobs=-1, verbose=-1),
        'SVM': SVC(kernel='linear', C=1.0, probability=True,
                   class_weight='balanced', random_state=RNG),
    }


def impute(Xtr, Xte):
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    return (np.where(np.isnan(Xtr), med, Xtr),
            np.where(np.isnan(Xte), med, Xte))


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = p[o] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    fdr = np.empty(n)
    fdr[o] = np.clip(q, 0, 1)
    return fdr


def select_feats_multiclass(Xtr, ytr, cap=CAP, alpha=0.05):
    K = int(ytr.max()) + 1
    fdr_mat = np.ones((K, Xtr.shape[1]))
    d_mat = np.zeros((K, Xtr.shape[1]))
    for c in range(K):
        X1, X0 = Xtr[ytr == c], Xtr[ytr != c]
        if len(X1) < 3 or len(X0) < 3:
            continue
        p = mannwhitneyu(X1, X0, axis=0, alternative='two-sided',
                         method='asymptotic').pvalue
        p = np.where(np.isfinite(np.asarray(p, float)), np.asarray(p, float), 1.0)
        fdr_mat[c] = bh(p)
        d_mat[c] = (X1.mean(0) - X0.mean(0)) / np.maximum(X0.std(0), 1e-12)
    sig = np.where((fdr_mat < alpha).any(axis=0))[0]
    if len(sig) == 0:
        stat = np.abs(d_mat).max(axis=0)
        return np.sort(np.argsort(-stat)[:min(cap, Xtr.shape[1])])
    score = np.abs(d_mat[:, sig]).max(axis=0)
    if len(sig) > cap:
        sig = sig[np.argsort(-score)[:cap]]
    return np.sort(sig)


def load_train():
    tr = pd.read_pickle(f'{HERE}/v4_combined.pkl')
    lab = tr['label'].astype(str).str.replace('CCA', 'BTC')
    ca = tr[lab.isin(CANCER)].reset_index(drop=True)
    y_raw = ca['label'].astype(str).str.replace('CCA', 'BTC').to_numpy()
    classes, y = np.unique(y_raw, return_inverse=True)
    sn = ca['sample_name'].astype(str).to_numpy()
    feats = [c for c in ca.columns if c not in META]
    X = ca[feats].astype(float).to_numpy()
    return X, y, y_raw, classes, sn, feats


def load_val(feats):
    merged = pd.read_pickle(f'{HERE}/cohort_merged.pkl')
    out = {}
    for coh in ['Internal validation', 'External validation 1', 'External validation 2']:
        s = merged[merged.file_cohort == coh].reset_index(drop=True)
        X = s[feats].astype(float).to_numpy()
        grp = s['group'].astype(str).str.replace('CCA', 'BTC').to_numpy()
        Group = s['Group'].astype(str).to_numpy()
        name = s['sample_name'].astype(str).to_numpy()
        out[coh] = dict(X=X, grp=grp, Group=Group, name=name)
    return out


def main():
    X, y, y_raw, classes, sn, feats = load_train()
    K = len(classes)
    n = len(y)

    Ximp, _ = impute(X, X[:1])
    sel = select_feats_multiclass(Ximp, y, CAP)

    sc_full = StandardScaler().fit(Ximp[:, sel])
    Zfull = sc_full.transform(Ximp[:, sel])

    oof = np.zeros((n, K, len(BASE)))
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RNG)
    for tr_i, te_i in skf.split(Zfull, y):
        for bi, nm in enumerate(BASE):
            m = make_learners(K)[nm].fit(Zfull[tr_i], y[tr_i])
            oof[te_i, :, bi] = m.predict_proba(Zfull[te_i])

    meta_in = np.hstack([oof[:, :, i] for i in range(len(BASE))])
    meta = LogisticRegression(max_iter=2000).fit(meta_in, y)

    base_full = {nm: make_learners(K)[nm].fit(Zfull, y) for nm in BASE}

    med_full = np.nanmedian(Ximp, axis=0)
    med_full = np.where(np.isfinite(med_full), med_full, 0.0)

    def score_X(Xq):
        Xq_imp = np.where(np.isnan(Xq), med_full, Xq)
        Zq = sc_full.transform(Xq_imp[:, sel])
        Pbase = np.zeros((Xq.shape[0], K, len(BASE)))
        for bi, nm in enumerate(BASE):
            Pbase[:, :, bi] = base_full[nm].predict_proba(Zq)
        Pmeta = np.hstack([Pbase[:, :, i] for i in range(len(BASE))])
        return meta.predict_proba(Pmeta)

    tr_p = meta.predict_proba(meta_in)
    tr_srt = np.argsort(-tr_p, axis=1)
    tr_rows = []
    for i in range(n):
        row = {'sample_name': sn[i], 'true_label': y_raw[i],
               'pred_top1': classes[tr_srt[i, 0]],
               'prob_top1': tr_p[i, tr_srt[i, 0]],
               'pred_top2': classes[tr_srt[i, 1]],
               'prob_top2': tr_p[i, tr_srt[i, 1]],
               'is_correct': int(tr_p[i].argmax() == y[i])}
        for ci, cn in enumerate(classes):
            row[f'prob_{cn}'] = tr_p[i, ci]
        tr_rows.append(row)
    pd.DataFrame(tr_rows).to_csv(f'{OUT}/train_oof_scores.csv',
                                 index=False, encoding='utf-8-sig')

    val_cohorts = load_val(feats)
    COH_SHORT = {'Internal validation': 'Internal',
                 'External validation 1': 'External 1',
                 'External validation 2': 'External 2'}

    val_rows = []
    for coh, short in COH_SHORT.items():
        d = val_cohorts[coh]
        P = score_X(d['X'])
        srt = np.argsort(-P, axis=1)
        grp = d['grp']
        Group = d['Group']
        is_ca = np.isin(grp, CANCER)
        for i in range(len(grp)):
            row = {'cohort': short, 'sample_name': d['name'][i],
                   'Group': Group[i], 'group': grp[i], 'is_cancer': int(is_ca[i]),
                   'pred_top1': classes[srt[i, 0]], 'prob_top1': P[i, srt[i, 0]],
                   'pred_top2': classes[srt[i, 1]], 'prob_top2': P[i, srt[i, 1]],
                   'correct': int(grp[i] == classes[srt[i, 0]]) if is_ca[i] else -1}
            for ci, cn in enumerate(classes):
                row[f'prob_{cn}'] = P[i, ci]
            val_rows.append(row)

    pd.DataFrame(val_rows).to_csv(f'{OUT}/validation_tissue_predictions.csv',
                                  index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
