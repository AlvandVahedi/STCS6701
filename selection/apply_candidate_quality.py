import argparse
import json
import pickle
from pathlib import Path
import joblib
import torch
from coverage_prior import cohort_frame, to_weights
from train_candidate_quality import identity
from embedding_features import add_embeddings


def main():
    p = argparse.ArgumentParser()
    for name in ('model', 'cache', 'pool', 'scores', 'out'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--sp')
    p.add_argument('--embedding')
    a = p.parse_args()
    saved = joblib.load(a.model)
    df = cohort_frame(a.cache, a.pool, a.scores, torch.device('cuda'), with_labels=False, sp_path=a.sp)
    if a.embedding: df = add_embeddings(df,a.cache,a.embedding)
    assert not ({identity(s) for s in saved['train_keys']} & {identity(s) for s in df.mol.unique()})
    pred = saved['model'].predict_proba(df[saved['features']].values)[:, 1]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(to_weights(df, pred), open(a.out, 'wb'))
    Path(a.out + '.json').write_text(json.dumps(dict(args=vars(a), apply_labels_read=False,
                    connectivity_overlap=0, n_molecules=int(df.mol.nunique())), indent=2)+'\n')


if __name__ == '__main__':
    main()
