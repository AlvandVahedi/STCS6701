import pickle
from pathlib import Path
import numpy as np
import pandas as pd

EMBED_FEATURES = [f'emb_{kind}_{j}' for kind in ('raw','centered') for j in range(64)]


def add_embeddings(frame, cache, path):
    blob = pickle.load(open(path,'rb'))
    rows = []; projection = None
    for row in pd.read_csv(Path(cache)/'index.csv').itertuples(index=False):
        smi = row.corrected_smiles
        with np.load(Path(cache)/row.file) as z: cand = z['cand']
        pos = {int(c):i for i,c in enumerate(blob['index_map'][smi])}
        X = blob['features'][smi][[pos[int(c)] for c in cand]]
        if projection is None:
            projection = np.random.default_rng(20260922).normal(size=(X.shape[1],64)).astype(np.float32)/8
        reduced = X @ projection
        features = np.concatenate([reduced,reduced-reduced.mean(0,keepdims=True)],1)
        if not np.isfinite(features).all(): raise ValueError('nonfinite embedding')
        expected = frame.loc[frame.mol==smi,'j'].values
        assert np.array_equal(expected,np.arange(len(cand)))
        rows.append(features)
    extra = pd.DataFrame(np.concatenate(rows),columns=EMBED_FEATURES)
    assert len(extra)==len(frame)
    return pd.concat([frame.reset_index(drop=True),extra],axis=1)
