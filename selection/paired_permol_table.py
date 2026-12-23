#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', action='append', required=True, help='name=permol.pkl')
    p.add_argument('--baseline', action='append', required=True)
    p.add_argument('--draws', type=int, default=20000)
    p.add_argument('--out', default=None)
    a = p.parse_args()
    arms = {}
    for spec in a.arm:
        name, path = spec.split('=', 1)
        with open(path, 'rb') as f:
            arms[name] = {d['corrected_smi']: d for d in pickle.load(f)}
    mols = sorted(set.intersection(*(set(v) for v in arms.values())))
    rng = np.random.default_rng(20260918)
    idx = rng.integers(0, len(mols), size=(a.draws, len(mols)))
    get = lambda n, k: np.asarray([arms[n][m][k] for m in mols], float)
    res = {'n_molecules': len(mols), 'arms': {}, 'paired': {}}
    for n in arms:
        res['arms'][n] = {'recall': 100 * get(n, 'cov_recall').mean(), 'precision': 100 * get(n, 'cov_precision').mean()}
    print(f'n = {len(mols)} molecules')
    for n, v in sorted(res['arms'].items(), key=lambda x: -x[1]['recall']):
        print(f"{n:28s} R {v['recall']:6.2f}  P {v['precision']:6.2f}")
    for base in a.baseline:
        for n in arms:
            if n == base:
                continue
            row = {}
            for k, lab in (('cov_recall', 'R'), ('cov_precision', 'P')):
                d = get(n, k) - get(base, k)
                bm = d[idx].mean(1)
                row[lab] = [100 * d.mean(), 100 * np.quantile(bm, .025), 100 * np.quantile(bm, .975)]
            res['paired'][f'{n} - {base}'] = row
            print(f"{n + ' - ' + base:44s} dR {row['R'][0]:+6.2f} [{row['R'][1]:+.2f},{row['R'][2]:+.2f}]"
                  f"  dP {row['P'][0]:+6.2f} [{row['P'][1]:+.2f},{row['P'][2]:+.2f}]")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2) + '\n')


if __name__ == '__main__':
    main()
