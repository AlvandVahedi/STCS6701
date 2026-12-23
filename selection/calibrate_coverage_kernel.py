#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from reference_field import THETA, CoverageKernel


@torch.inference_mode()
def accumulate(cache_dir: str, step: float, nbin: int, device, max_mol: int | None = None,
               coverable_only: bool = False):
    idx = pd.read_csv(Path(cache_dir) / 'index.csv')
    if max_mol:
        idx = idx.iloc[:max_mol]
    hit = torch.zeros(nbin + 1, device=device, dtype=torch.float64)
    tot = torch.zeros(nbin + 1, device=device, dtype=torch.float64)
    n_ref = n_mol = 0
    for _, r in idx.iterrows():
        z = np.load(Path(cache_dir) / r.file)
        if z['Dpp'].size == 0:
            continue
        D = torch.as_tensor(z['Dpp'].astype(np.float32), device=device)
        G = torch.as_tensor(z['Dgp'].astype(np.float32), device=device)
        keep = torch.isfinite(G).all(1)
        if not bool(keep.any()):
            continue
        G = G[keep]
        nearest, j = G.min(1)
        if coverable_only:
            keep2 = nearest < THETA
            if not bool(keep2.any()):
                continue
            G, j = G[keep2], j[keep2]
        U = D[j]
        Y = (G < THETA).to(torch.float64)
        b = torch.clamp((U / step).floor().long(), min=0, max=nbin)
        hit.scatter_add_(0, b.reshape(-1), Y.reshape(-1))
        tot.scatter_add_(0, b.reshape(-1), torch.ones_like(Y).reshape(-1))
        n_ref += int(G.shape[0])
        n_mol += 1
        del D, G, U, Y, b
    return hit.cpu().numpy(), tot.cpu().numpy(), n_mol, n_ref


def monotone_decreasing(v):
    v = list(map(float, v))
    stack = []
    for x in v:
        cur, w = x, 1.0
        while stack and stack[-1][0] < cur:
            pv, pw = stack.pop()
            cur = (cur * w + pv * pw) / (w + pw)
            w += pw
        stack.append((cur, w))
    out = []
    for val, w in stack:
        out.extend([val] * int(w))
    return np.asarray(out)


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--cache', action='append', required=True, help='GEOM-train coverage-lab cache dir')
    ap.add_argument('--out', required=True)
    ap.add_argument('--step', type=float, default=.05)
    ap.add_argument('--cutoff', type=float, default=2.0)
    ap.add_argument('--min-count', type=float, default=200.)
    ap.add_argument('--max-mol', type=int, default=None)
    ap.add_argument('--coverable-only', action='store_true',
                    help='condition on d(reference, nearest candidate) < theta, so kappa is pure geometric '
                         'decay (kappa(0)=1) and all coverability information stays in lambda')
    a = ap.parse_args()
    dev = torch.device('cuda')
    nbin = int(round(a.cutoff / a.step))
    hit = np.zeros(nbin + 1)
    tot = np.zeros(nbin + 1)
    meta = {'caches': [], 'step': a.step, 'cutoff': a.cutoff, 'theta': THETA,
            'coverable_only': bool(a.coverable_only)}
    for c in a.cache:
        h, t, nm, nr = accumulate(c, a.step, nbin, dev, a.max_mol, a.coverable_only)
        hit += h
        tot += t
        meta['caches'].append({'cache': c, 'molecules': nm, 'references': nr, 'pairs': float(t.sum())})
        print(f'{c}: {nm} molecules, {nr} references, {t.sum():.3g} (reference, candidate) pairs', flush=True)
    raw = np.where(tot > 0, hit / np.maximum(tot, 1), 0.0)[:nbin]
    counts = tot[:nbin]
    fit = monotone_decreasing(raw)
    fit = np.where(counts >= a.min_count, fit, 0.0)
    last = int(np.max(np.flatnonzero(fit > 1e-3)) + 1) if (fit > 1e-3).any() else 1
    fit = fit[:last]
    meta['raw'] = [float(x) for x in raw]
    meta['counts'] = [float(x) for x in counts]
    meta['n_bins_kept'] = last
    CoverageKernel(a.step, fit, meta).save(a.out)
    grid = np.arange(len(fit)) * a.step
    print('kappa(u):')
    for u, v, c in zip(grid, fit, counts):
        print(f'  [{u:.2f},{u + a.step:.2f})  kappa={v:.4f}   n={c:.3g}')
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
