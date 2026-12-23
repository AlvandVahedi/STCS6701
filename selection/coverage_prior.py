#!/usr/bin/env python
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))

RADII = (.25, .5, .75, 1.0, 1.5)
KNN = (1, 2, 4, 8, 16, 32)
FEATURES = ([f'log_dens_{r}' for r in RADII] + [f'frac_dens_{r}' for r in RADII]
            + ['log_n', 'n_heavy', 'dE', 'dE_pct', 'nb_best_dE', 'nb_mean_dE', 'has_energy'])
FEATURES_SF = ([f'frac_dens_{r}' for r in RADII] + [f'pct_dens_{r}' for r in RADII]
               + [f'log_knn_{k}' for k in KNN] + ['knn_ratio_8_1', 'knn_ratio_32_8']
               + ['n_heavy', 'dE', 'dE_pct', 'nb_best_dE', 'nb_mean_dE', 'has_energy'])
FEATURES_SP = ['sp_dE', 'sp_dE_pct', 'log_fmax', 'log_frms', 'nb_min_fmax', 'nb_mean_fmax', 'nb_best_sp_dE',
               'fmax_pct']
FEATURES_SRC = ['src_id', 'nb_other_src_frac', 'nb_n_src', 'd_other_src', 'n_src_03', 'n_src_05', 'other_src_03']


def scores_for(blob, key, cand, n_pool):
    full = np.full(n_pool, np.nan)
    if blob is not None and key in blob['scores']:
        full[np.asarray(blob['index_map'][key], int)] = np.asarray(blob['scores'][key], float)
    return full[cand]


def sp_for(sp, key, cand, n_pool):
    cols = {}
    for name in ('energy', 'fmax', 'frms'):
        full = np.full(n_pool, np.nan)
        full[np.asarray(sp['index_map'][key], int)] = np.asarray(sp[name][key], float)
        cols[name] = full[cand]
    return cols


@torch.inference_mode()
def neighbour_agg(nb, v, how):
    vt = torch.as_tensor(np.nan_to_num(v, nan=np.nanmax(v) if np.isfinite(v).any() else 0.0),
                         device=nb.device, dtype=torch.float32)
    if how == 'mean':
        return ((nb.float() @ vt) / nb.float().sum(1)).cpu().numpy()
    big = torch.full(nb.shape, 1e9, device=nb.device)
    return torch.where(nb, vt[None, :].expand(nb.shape), big).min(1).values.cpu().numpy()


@torch.inference_mode()
def extra_features(D, sp_cols=None, src=None):
    nb = D < .75
    cols = {}
    if sp_cols is not None:
        e, fm, fr = sp_cols['energy'], sp_cols['fmax'], sp_cols['frms']
        cols['sp_dE'] = e - np.nanmin(e)
        cols['sp_dE_pct'] = pd.Series(cols['sp_dE']).rank(pct=True).values
        cols['log_fmax'] = np.log(fm)
        cols['log_frms'] = np.log(fr)
        cols['fmax_pct'] = pd.Series(fm).rank(pct=True).values
        cols['nb_min_fmax'] = np.log(neighbour_agg(nb, fm, 'min'))
        cols['nb_mean_fmax'] = np.log(neighbour_agg(nb, fm, 'mean'))
        cols['nb_best_sp_dE'] = neighbour_agg(nb, cols['sp_dE'], 'min')
    if src is not None:
        st = torch.as_tensor(src, device=D.device)
        same = (st[:, None] == st[None, :]) & nb
        cols['src_id'] = src.astype(float)
        cols['nb_other_src_frac'] = (1 - same.float().sum(1) / nb.float().sum(1)).cpu().numpy()
        onehot = torch.nn.functional.one_hot(st.long()).float()
        cols['nb_n_src'] = ((nb.float() @ onehot) > 0).float().sum(1).cpu().numpy()
        other = st[:, None] != st[None, :]
        cols['d_other_src'] = torch.where(other, D, torch.full_like(D, 9.0)).min(1).values.cpu().numpy()
        for r, name in ((.3, '03'), (.5, '05')):
            close = (D < r).float()
            cols['n_src_' + name] = ((close @ onehot) > 0).float().sum(1).cpu().numpy()
        cols['other_src_03'] = ((D < .3) & other).float().sum(1).cpu().numpy()
    return pd.DataFrame(cols)


@torch.inference_mode()
def molecule_features(D, s, n_heavy):
    N = D.shape[0]
    cols = {}
    for r in RADII:
        c = (D < r).float().sum(1).cpu().numpy()
        cols[f'log_dens_{r}'] = np.log(c)
        cols[f'frac_dens_{r}'] = c / N
    for r in RADII:
        cols[f'frac_dens_{r}'] = cols[f'frac_dens_{r}']
        cols[f'pct_dens_{r}'] = pd.Series(cols[f'frac_dens_{r}']).rank(pct=True).values
    kmax = min(max(KNN), max(N - 1, 1))
    knn = torch.topk(D, min(kmax + 1, N), dim=1, largest=False).values
    for k in KNN:
        col = knn[:, min(k, knn.shape[1] - 1)].cpu().numpy()
        cols[f'log_knn_{k}'] = np.log(np.clip(col, 1e-3, None))
    cols['knn_ratio_8_1'] = cols['log_knn_8'] - cols['log_knn_1']
    cols['knn_ratio_32_8'] = cols['log_knn_32'] - cols['log_knn_8']
    cols['log_n'] = np.full(N, np.log(N))
    cols['n_heavy'] = np.full(N, n_heavy, float)
    has = np.isfinite(s)
    dE = np.where(has, np.nanmax(s) - s, np.nan) if has.any() else np.full(N, np.nan)
    cols['dE'] = dE
    cols['dE_pct'] = pd.Series(dE).rank(pct=True).values
    nb = (D < .75)
    dE_t = torch.as_tensor(np.nan_to_num(dE, nan=1e3), device=D.device, dtype=torch.float32)
    big = torch.full_like(D, 1e3)
    cols['nb_best_dE'] = torch.where(nb, dE_t[None, :].expand_as(D), big).min(1).values.cpu().numpy()
    cols['nb_mean_dE'] = ((nb.float() @ dE_t) / nb.float().sum(1)).cpu().numpy()
    cols['has_energy'] = has.astype(float)
    return pd.DataFrame(cols)


def source_labels(pool, source_paths):
    key = lambda m: np.round(m.GetConformer().GetPositions(), 3).tobytes()
    lab = {}
    for i, path in enumerate(source_paths):
        with open(path, 'rb') as f:
            src = pickle.load(f)
        for k, mols in src.items():
            if k in pool:
                lab.setdefault(k, {}).update({key(m): i for m in mols})
    return {k: np.asarray([lab.get(k, {}).get(key(m), -1) for m in mols]) for k, mols in pool.items()}


def cohort_frame(cache_dir, pool_path, score_path, device, with_labels=True, sp_path=None,
                 source_paths=()):
    idx = pd.read_csv(Path(cache_dir) / 'index.csv')
    with open(pool_path, 'rb') as f:
        pool = pickle.load(f)
    blob = None
    if score_path:
        with open(score_path, 'rb') as f:
            blob = pickle.load(f)
    sp = None
    if sp_path:
        with open(sp_path, 'rb') as f:
            sp = pickle.load(f)
    src = source_labels(pool, source_paths) if source_paths else None
    frames = []
    for _, r in idx.iterrows():
        z = np.load(Path(cache_dir) / r.file)
        cand = z['cand']
        D = torch.as_tensor(z['Dpp'].astype(np.float32), device=device)
        mols = pool[r.corrected_smiles]
        n_heavy = sum(a.GetAtomicNum() > 1 for a in mols[0].GetAtoms())
        f = molecule_features(D, scores_for(blob, r.corrected_smiles, cand, len(mols)), n_heavy)
        if sp is not None or src is not None:
            ex = extra_features(D, sp_for(sp, r.corrected_smiles, cand, len(mols)) if sp else None,
                                (src[r.corrected_smiles][cand] + 1) if src else None)
            f = pd.concat([f, ex], axis=1)
        f['mol'] = r.corrected_smiles
        f['j'] = np.arange(len(cand))
        if with_labels:
            Dgp = z['Dgp']
            ok = np.isfinite(Dgp).all(1)
            f['y'] = ((Dgp[ok].min(0) < .75) if ok.any() else np.zeros(len(cand), bool)).astype(int)
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def model():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=.06, max_leaf_nodes=31,
                                          l2_regularization=1.0, early_stopping=True,
                                          validation_fraction=.1, random_state=0)


def to_weights(df, p):
    out = {}
    for mol, g in df.assign(p=p).groupby('mol', sort=False):
        out[mol] = g.sort_values('j')['p'].values.astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dir', required=True)
    ap.add_argument('--pool', required=True)
    ap.add_argument('--scores', default=None)
    ap.add_argument('--out-weights', required=True, help='pickle {mol: p(real) per cached candidate}')
    ap.add_argument('--oof', action='store_true', help='5-fold molecule-grouped out-of-fold on this cohort')
    ap.add_argument('--save-model', default=None)
    ap.add_argument('--apply', default=None, help='fitted model (joblib) to apply instead of training')
    ap.add_argument('--sp', default=None, help='aimnet_single_points.py blob (adds physics features)')
    ap.add_argument('--source', action='append', default=[], help='source pickle(s) for cross-generator features')
    ap.add_argument('--labels', default=None,
                    help='replace the GEOM label by {mol: bool per candidate} (e.g. crest_expanded_labels.py); '
                         'molecules absent from it are dropped from training/prediction')
    a = ap.parse_args()
    dev = torch.device('cuda')
    df = cohort_frame(a.cache_dir, a.pool, a.scores, dev, with_labels=not bool(a.apply),
                      sp_path=a.sp, source_paths=a.source)
    if a.labels:
        with open(a.labels, 'rb') as f:
            lab = pickle.load(f)
        df = df[df.mol.isin(lab)].reset_index(drop=True)
        df['y'] = np.concatenate([lab[m][g.j.values].astype(int) for m, g in df.groupby('mol', sort=False)])
    feats = FEATURES + (FEATURES_SP if a.sp else []) + (FEATURES_SRC if a.source else [])
    X = df[feats].values
    if a.apply:
        clf = joblib.load(a.apply)
        p = clf.predict_proba(X)[:, 1]
    else:
        y = df['y'].values
        p = np.zeros(len(df))
        if a.oof:
            for tr, te in GroupKFold(5).split(X, y, df['mol']):
                p[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        clf = model().fit(X, y)
        if not a.oof:
            p = clf.predict_proba(X)[:, 1]
        if a.save_model:
            joblib.dump(clf, a.save_model)
    if 'y' in df:
        print(f"n={len(df)} pos={df.y.mean():.3f} AUC={roc_auc_score(df.y, p):.3f} "
              f"AP={average_precision_score(df.y, p):.3f}")
    with open(a.out_weights, 'wb') as f:
        pickle.dump(to_weights(df, p), f)


if __name__ == '__main__':
    main()
