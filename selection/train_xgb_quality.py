import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

from coverage_prior import FEATURES, FEATURES_SP, cohort_frame, to_weights


def identity(s):
    return Chem.MolToInchiKey(Chem.MolFromSmiles(s)).split('-')[0]


def fit_one(x, y, depth, n_estimators):
    clf = XGBClassifier(n_estimators=n_estimators, max_depth=depth, learning_rate=.04,
                        min_child_weight=20, reg_lambda=5, subsample=.85,
                        colsample_bytree=.9, tree_method='hist', n_jobs=8,
                        objective='binary:logistic', eval_metric='logloss', random_state=20260922)
    return clf.fit(x, y)


def main():
    p = argparse.ArgumentParser()
    for name in ('train-cache','train-pool','train-scores','train-sp','extra-train-cache',
                 'extra-train-pool','extra-train-scores','extra-train-sp','apply-cache',
                 'apply-pool','apply-scores','apply-sp','out'):
        p.add_argument('--' + name, required=True)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda')
    tr1 = cohort_frame(a.train_cache,a.train_pool,a.train_scores,dev,with_labels=True,sp_path=a.train_sp)
    tr2 = cohort_frame(a.extra_train_cache,a.extra_train_pool,a.extra_train_scores,dev,with_labels=True,
                       sp_path=a.extra_train_sp)
    tr = pd.concat([tr1,tr2], ignore_index=True)
    te = cohort_frame(a.apply_cache,a.apply_pool,a.apply_scores,dev,with_labels=False,sp_path=a.apply_sp)
    assert not ({identity(s) for s in tr.mol.unique()} & {identity(s) for s in te.mol.unique()})
    features = FEATURES + FEATURES_SP
    x = tr[features].to_numpy(dtype=np.float32); y = tr.y.to_numpy(dtype=np.uint8)
    xt = te[features].to_numpy(dtype=np.float32)
    folds = list(GroupKFold(5).split(x,y,tr.mol))
    report = {'train_molecules':int(tr.mol.nunique()), 'train_candidates':len(tr),
              'apply_molecules':int(te.mol.nunique()),'features':features,'arms':{}}
    pred_all = []
    for depth, n_estimators in [(4,400),(6,600)]:
        name = f'd{depth}t{n_estimators}'
        oof = np.empty(len(tr), np.float32)
        for i,(fit,hold) in enumerate(folds):
            m=fit_one(x[fit],y[fit],depth,n_estimators)
            oof[hold]=m.predict_proba(x[hold])[:,1]
            print(name,'fold',i+1,'done',flush=True)
        m=fit_one(x,y,depth,n_estimators)
        pred=m.predict_proba(xt)[:,1]
        pickle.dump(to_weights(te,pred),open(out/f'{name}.pkl','wb'))
        m.save_model(out/f'{name}.json')
        pred_all.append(pred)
        report['arms'][name]={'oof_auc':float(roc_auc_score(y,oof)),
                              'oof_ap':float(average_precision_score(y,oof)),
                              'oof_brier':float(brier_score_loss(y,oof))}
    ensemble=np.mean(pred_all,axis=0)
    pickle.dump(to_weights(te,ensemble),open(out/'ensemble.pkl','wb'))
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
