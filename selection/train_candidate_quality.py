import argparse
import json
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
from coverage_prior import cohort_frame, FEATURES, FEATURES_SF, FEATURES_SP, model, to_weights
from embedding_features import add_embeddings, EMBED_FEATURES


def identity(s):
    return Chem.MolToInchiKey(Chem.MolFromSmiles(s)).split('-')[0]


def main():
    p = argparse.ArgumentParser()
    for name in ('train-cache', 'train-pool', 'train-scores', 'apply-cache', 'apply-pool', 'apply-scores', 'out'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--train-sp'); p.add_argument('--apply-sp')
    p.add_argument('--scale-free', action='store_true',
                   help='use FEATURES_SF (no absolute neighbour counts, no bank size)')
    p.add_argument('--train-embedding'); p.add_argument('--apply-embedding')
    p.add_argument('--extra-train-embedding')
    for name in ('cache', 'pool', 'scores', 'sp'):
        p.add_argument('--extra-train-' + name)
    a = p.parse_args()
    if bool(a.train_sp) != bool(a.apply_sp): p.error('both train/apply SP files required')
    if bool(a.train_embedding) != bool(a.apply_embedding): p.error('both train/apply embeddings required')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda')
    tr = cohort_frame(a.train_cache, a.train_pool, a.train_scores, dev, with_labels=True, sp_path=a.train_sp)
    if a.train_embedding: tr = add_embeddings(tr,a.train_cache,a.train_embedding)
    if a.extra_train_cache:
        if not a.extra_train_pool or (a.train_sp and not a.extra_train_sp):
            p.error('extra train pool and compatible SP features required')
        extra = cohort_frame(a.extra_train_cache, a.extra_train_pool, a.extra_train_scores,
                             dev, with_labels=True, sp_path=a.extra_train_sp)
        if a.train_embedding:
            if not a.extra_train_embedding: p.error('extra train embedding required')
            extra = add_embeddings(extra,a.extra_train_cache,a.extra_train_embedding)
        tr = pd.concat([tr, extra], ignore_index=True)
    te = cohort_frame(a.apply_cache, a.apply_pool, a.apply_scores, dev, with_labels=False, sp_path=a.apply_sp)
    if a.apply_embedding: te = add_embeddings(te,a.apply_cache,a.apply_embedding)
    assert not ({identity(s) for s in tr.mol.unique()} & {identity(s) for s in te.mol.unique()}), 'train/test connectivity overlap'
    base = FEATURES_SF if a.scale_free else FEATURES
    features = base + (FEATURES_SP if a.train_sp else []) + (EMBED_FEATURES if a.train_embedding else [])
    x, y = tr[features].values, tr.y.values
    oof = np.zeros(len(tr))
    for fit, hold in GroupKFold(5).split(x, y, tr.mol):
        clf = model().set_params(early_stopping=False)
        oof[hold] = clf.fit(x[fit], y[fit]).predict_proba(x[hold])[:, 1]
    clf = model().set_params(early_stopping=False).fit(x, y)
    joblib.dump({'model': clf, 'features': features, 'train_keys': tr.mol.unique().tolist()}, out / 'model.joblib')
    pred = clf.predict_proba(te[features].values)[:, 1]
    pickle.dump(to_weights(te, pred), open(out / 'weights.pkl', 'wb'))
    report = dict(scale_free=bool(a.scale_free), features=features,
                  train_molecules=int(tr.mol.nunique()), apply_molecules=int(te.mol.nunique()),
                  train_candidates=len(tr), train_oof_auc=roc_auc_score(y, oof),
                  train_oof_ap=average_precision_score(y, oof), connectivity_overlap=0,
                  apply_labels_read=False, args=vars(a))
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
