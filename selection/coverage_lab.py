#!/usr/bin/env python
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_rmsd import RMSDEngine


def clean_confs(smi, confs):
    ref = Chem.MolToSmiles(Chem.MolFromSmiles(smi, sanitize=False), isomericSmiles=False)
    return [c for c in confs
            if Chem.MolToSmiles(Chem.RemoveHs(c, sanitize=False), isomericSmiles=False) == ref]


def cohort(test_csv, true_mols_path, pool_keys):
    df = pd.read_csv(test_csv)
    with open(true_mols_path, 'rb') as f:
        true = pickle.load(f)
    rows = []
    for smi, csmi in zip(df.smiles.values, df.corrected_smiles.values):
        if csmi not in pool_keys:
            continue
        gt = clean_confs(csmi, true[smi])
        if gt:
            rows.append((smi, csmi, gt))
    return rows


def build_cache(a):
    with open(a.pool, 'rb') as f:
        pool = pickle.load(f)
    rows = cohort(a.test_csv, a.true_mols, set(pool))
    out = Path(a.cache_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    index = []
    for k, (smi, csmi, gt) in enumerate(rows, 1):
        path = out / f'mol{k - 1:04d}.npz'
        index.append({'i': k - 1, 'smiles': smi, 'corrected_smiles': csmi, 'file': path.name})
        if path.exists() and not a.overwrite:
            continue
        t0 = time.time()
        mols = pool[csmi]
        eng = RMSDEngine(mols[0])
        X, ok = eng.coords(mols)
        G, okg = eng.coords(gt, strict=True)
        cand = np.flatnonzero(ok)
        Xc = X[torch.as_tensor(cand, device=X.device)]
        Dgp = torch.full((len(gt), len(cand)), float('nan'), dtype=torch.float64, device=X.device)
        if okg.any():
            rows_ok = torch.as_tensor(np.flatnonzero(okg), device=G.device)
            Dgp[rows_ok] = eng.pairwise(G[rows_ok], Xc, dtype=torch.float32).double()
        Dpp = eng.pairwise(Xc, Xc, dtype=torch.float16) if a.with_pp else None
        np.savez(path, cand=cand, n_pool=len(mols), n_gt=len(gt), n_gt_unmatched=int((~okg).sum()),
                 Dgp=Dgp.float().cpu().numpy(),
                 Dpp=(Dpp.half().cpu().numpy() if Dpp is not None else np.zeros((0, 0), np.float16)),
                 n_perm=len(eng.perms))
        dt = time.time() - t0
        el = time.time() - t_start
        print(f'[{k}/{len(rows)}] N={len(cand)} nGT={len(gt)} perms={len(eng.perms)} '
              f'{dt:.1f}s  elapsed {el / 60:.1f} min  ETA {el / k * (len(rows) - k) / 60:.1f} min',
              flush=True)
    pd.DataFrame(index).to_csv(out / 'index.csv', index=False)


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--pool', required=True)
    p.add_argument('--test-csv', required=True)
    p.add_argument('--true-mols', default='workdir/drugs_default/test_mols.pkl')
    p.add_argument('--cache-dir', required=True)
    p.add_argument('--no-pp', dest='with_pp', action='store_false',
                   help='Skip the candidate x candidate matrix (scoring-only cache).')
    p.add_argument('--overwrite', action='store_true')
    build_cache(p.parse_args())


if __name__ == '__main__':
    main()
