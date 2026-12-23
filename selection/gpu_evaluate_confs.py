#!/usr/bin/env python
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coverage_lab import clean_confs
from gpu_rmsd import RMSDEngine


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--confs', required=True)
    p.add_argument('--test_csv', default='./workdir/drugs_default/test_smiles.csv')
    p.add_argument('--true_mols', default='./workdir/drugs_default/test_mols.pkl')
    p.add_argument('--limit_mols', type=int, default=0)
    p.add_argument('--threshold', type=float, default=0.75)
    p.add_argument('--dump_permol', default=None)
    a = p.parse_args()
    with open(a.confs, 'rb') as f:
        preds = pickle.load(f)
    with open(a.true_mols, 'rb') as f:
        true = pickle.load(f)
    df = pd.read_csv(a.test_csv)
    if a.limit_mols:
        df = df.iloc[:a.limit_mols]
    failures, stats = 0, []
    for smi, csmi in zip(df.smiles.values, df.corrected_smiles.values):
        if csmi not in preds:
            failures += 1
            continue
        gt = clean_confs(csmi, true[smi])
        if not gt:
            continue
        model = preds[csmi]
        eng = RMSDEngine(model[0])
        G, okg = eng.coords(gt, strict=True)
        X, okx = eng.coords(model, strict=True)
        R = np.full((len(gt), len(model)), np.nan)
        rg, rx = np.flatnonzero(okg), np.flatnonzero(okx)
        if len(rg) and len(rx):
            R[np.ix_(rg, rx)] = eng.pairwise(G[torch.as_tensor(rg, device=G.device)],
                                             X[torch.as_tensor(rx, device=X.device)]).cpu().numpy()
        R[~okg] = np.nan
        with np.errstate(invalid='ignore'):
            cr = float(np.mean(R.min(1) < a.threshold))
            cp = float(np.mean(R.min(0) < a.threshold))
        stats.append(dict(smi=smi, corrected_smi=csmi, n_true=len(gt), n_model=len(model),
                          cov_recall=cr, amr_recall=float(R.min(1).mean()),
                          cov_precision=cp, amr_precision=float(R.min(0).mean())))
    cr = [s['cov_recall'] for s in stats] + [0] * failures
    cp = [s['cov_precision'] for s in stats] + [0] * failures
    print(f'threshold {a.threshold}')
    print(f'Recall Coverage: Mean = {100 * np.mean(cr):.2f}, Median = {100 * np.median(cr):.2f}')
    print(f"Recall AMR: Mean = {np.nanmean([s['amr_recall'] for s in stats]):.4f}")
    print(f'Precision Coverage: Mean = {100 * np.mean(cp):.2f}, Median = {100 * np.median(cp):.2f}')
    print(f"Precision AMR: Mean = {np.nanmean([s['amr_precision'] for s in stats]):.4f}")
    print(len(stats), 'conformer sets compared', failures, 'model failures')
    if a.dump_permol:
        with open(a.dump_permol, 'wb') as f:
            pickle.dump(stats, f)
        print(f'wrote per-molecule stats for {len(stats)} molecules -> {a.dump_permol}')


if __name__ == '__main__':
    main()
