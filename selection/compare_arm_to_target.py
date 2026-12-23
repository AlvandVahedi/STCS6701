#!/usr/bin/env python
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = [('R', 'cov_recall', 100.0, '+.2f'), ('P', 'cov_precision', 100.0, '+.2f'),
           ('rAMR', 'amr_recall', 1.0, '+.4f'), ('pAMR', 'amr_precision', 1.0, '+.4f')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grid', action='append', default=[], help='grid .csv (repeatable)')
    ap.add_argument('--arm', action='append', default=[],
                    help='name=per-molecule.pkl (repeatable); for runs that dump pickles '
                         'rather than a grid table, e.g. the full-cohort selector')
    ap.add_argument('--target', required=True, help='per-molecule pickle of the arm to beat')
    ap.add_argument('--target-name', default='DMT-L+Refiner')
    ap.add_argument('--draws', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    if not a.grid and not a.arm:
        raise SystemExit('give at least one --grid or --arm')
    tgt = {x['corrected_smi']: x for x in pickle.load(open(a.target, 'rb'))}
    frames, sources = [], []
    for f in a.grid:
        frames.append(pd.read_csv(f))
        sources.append(f)
    for spec in a.arm:
        name, _, path = spec.partition('=')
        rows_ = pickle.load(open(path, 'rb'))
        frames.append(pd.DataFrame({
            'mol': [x['corrected_smi'] for x in rows_],
            f'{name}_R': [x['cov_recall'] for x in rows_],
            f'{name}_P': [x['cov_precision'] for x in rows_],
            f'{name}_rAMR': [x['amr_recall'] for x in rows_],
            f'{name}_pAMR': [x['amr_precision'] for x in rows_]}))
        sources.append(path)
    rng = np.random.default_rng(a.seed)
    rows = []
    for df, src in zip(frames, sources):
        arms = sorted({c.rsplit('_', 1)[0] for c in df.columns
                       if c.endswith(('_R', '_P', '_rAMR', '_pAMR'))})
        keep = df[df.mol.isin(tgt)].reset_index(drop=True)
        if keep.empty:
            continue
        T = np.array([[tgt[m]['cov_recall'], tgt[m]['cov_precision'],
                       tgt[m]['amr_recall'], tgt[m]['amr_precision']] for m in keep.mol])
        idx = rng.integers(0, len(keep), (a.draws, len(keep)))
        for arm in arms:
            cols = [f'{arm}_R', f'{arm}_P', f'{arm}_rAMR', f'{arm}_pAMR']
            if not all(c in keep for c in cols):
                continue
            A = keep[cols].to_numpy(float)
            d = A - T
            rec = {'arm': arm, 'grid': Path(src).stem, 'n': len(keep)}
            beats = True
            for i, (nm, _, sc, _) in enumerate(METRICS):
                b = d[:, i][idx].mean(1)
                lo, hi = np.percentile(b, [2.5, 97.5])
                rec[nm] = A[:, i].mean() * sc
                rec[f'd{nm}'] = d[:, i].mean() * sc
                rec[f'{nm}_lo'], rec[f'{nm}_hi'] = lo * sc, hi * sc
                better = (lo > 0) if nm in ('R', 'P') else (hi < 0)
                rec[f'{nm}_sig'] = bool(better)
                if not (d[:, i].mean() > 0 if nm in ('R', 'P') else d[:, i].mean() < 0):
                    beats = False
            rec['beats_all_four'] = beats
            rec['all_four_significant'] = all(rec[f'{n}_sig'] for n, *_ in METRICS)
            rows.append(rec)
    out = pd.DataFrame(rows).sort_values('R', ascending=False)
    print(f'paired against {a.target_name}, n = {out.n.iloc[0]} molecules, '
          f'{a.draws} molecule-bootstrap draws\n')
    for _, r in out.iterrows():
        marks = []
        for nm, _, _, f in METRICS:
            star = '*' if r[f'{nm}_sig'] else ' '
            marks.append(f'd{nm} {r["d"+nm]:{f}} [{r[nm+"_lo"]:{f}},{r[nm+"_hi"]:{f}}]{star}')
        tag = ('BEATS ALL FOUR' + (' (all significant)' if r.all_four_significant else
                                   ' (not all significant)')) if r.beats_all_four else ''
        print(f'{r.arm:18s} ' + '  '.join(marks) + f'   {tag}')
    print('\n* = 95% interval excludes zero in the favourable direction')
    if a.out:
        out.to_csv(a.out, index=False)


if __name__ == '__main__':
    main()
