import argparse
import pickle
from pathlib import Path

import torch
from xgboost import XGBClassifier

from coverage_prior import FEATURES, FEATURES_SP, cohort_frame, to_weights


def main():
    ap=argparse.ArgumentParser()
    for name in ('model','cache','pool','scores','sp','out'):
        ap.add_argument('--'+name,required=True)
    a=ap.parse_args()
    model=XGBClassifier()
    model.load_model(a.model)
    frame=cohort_frame(a.cache,a.pool,a.scores,torch.device('cuda'),with_labels=False,sp_path=a.sp)
    pred=model.predict_proba(frame[FEATURES+FEATURES_SP].to_numpy(dtype='float32'))[:,1]
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    pickle.dump(to_weights(frame,pred),open(out,'wb'))
    print('applied',len(frame),'candidates',frame.mol.nunique(),'molecules; no reference labels read',flush=True)


if __name__=='__main__':
    main()
