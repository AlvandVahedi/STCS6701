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
def accumulate(cache_dir, ustep, unb, vstep, vnb, device, max_mol=None):
    idx = pd.read_csv(Path(cache_dir) / 'index.csv')
    if max_mol:
        idx = idx.iloc[:max_mol]
    num = torch.zeros((vnb + 1, unb + 1), device=device, dtype=torch.float64)
    den = torch.zeros((vnb + 1, unb + 1), device=device, dtype=torch.float64)
    k_hit = torch.zeros(unb + 1, device=device, dtype=torch.float64)
    k_tot = torch.zeros(unb + 1, device=device, dtype=torch.float64)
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
        j = G.argmin(1)
        U = D[j]
        Y = (G < THETA).to(torch.float64)
        M = 1.0 - Y
        bu = torch.clamp((U / ustep).floor().long(), 0, unb)
        k_hit.scatter_add_(0, bu.reshape(-1), Y.reshape(-1))
        k_tot.scatter_add_(0, bu.reshape(-1), torch.ones_like(Y).reshape(-1))
        bv = torch.clamp((D / vstep).floor().long(), 0, vnb)
        for b in range(vnb + 1):
            Sv = (bv == b).to(torch.float64)
            A = M @ Sv
            if float(A.sum()) == 0:
                continue
            den[b].scatter_add_(0, bu.reshape(-1), A.reshape(-1))
            num[b].scatter_add_(0, bu.reshape(-1), (A * Y).reshape(-1))
        del D, G, U, Y, M, bu, bv
    return num.cpu().numpy(), den.cpu().numpy(), k_hit.cpu().numpy(), k_tot.cpu().numpy()


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--cache', action='append', required=True)
    ap.add_argument('--kernel', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ustep', type=float, default=.05)
    ap.add_argument('--ucut', type=float, default=1.2)
    ap.add_argument('--vstep', type=float, default=.25)
    ap.add_argument('--vcut', type=float, default=3.0)
    ap.add_argument('--min-count', type=float, default=500.)
    ap.add_argument('--max-mol', type=int, default=None)
    a = ap.parse_args()
    dev = torch.device('cuda')
    unb, vnb = int(round(a.ucut / a.ustep)), int(round(a.vcut / a.vstep))
    num = np.zeros((vnb + 1, unb + 1)); den = np.zeros((vnb + 1, unb + 1))
    kh = np.zeros(unb + 1); kt = np.zeros(unb + 1)
    for c in a.cache:
        n_, d_, h_, t_ = accumulate(c, a.ustep, unb, a.vstep, vnb, dev, a.max_mol)
        num += n_; den += d_; kh += h_; kt += t_
        print(f'{c}: accumulated {d_.sum():.3g} (reference, missing-witness, candidate) triples', flush=True)
    kappa_emp = np.where(kt > 0, kh / np.maximum(kt, 1), 0.)
    gamma = np.where(den > 0, num / np.maximum(den, 1), 0.)
    with np.errstate(divide='ignore', invalid='ignore'):
        rho = np.where((kappa_emp[None, :] > 1e-3) & (den >= a.min_count), gamma / kappa_emp[None, :], np.nan)
    wnum = np.nansum(np.where(np.isnan(rho), 0, num), axis=1)
    wden = np.nansum(np.where(np.isnan(rho), 0, den * kappa_emp[None, :]), axis=1)
    rho_v = np.where(wden > 0, wnum / np.maximum(wden, 1e-9), np.nan)
    tot_num = float(np.nansum(np.where(np.isnan(rho), 0, num)))
    tot_den = float(np.nansum(np.where(np.isnan(rho), 0, den * kappa_emp[None, :])))
    rho_global = tot_num / max(tot_den, 1e-9)
    print(f'\nGLOBAL independence fraction rho = {rho_global:.4f}  '
          f'(0 = facility location, 1 = independent witnesses)')
    print('rho by witness separation v = d(s1, s2):')
    for b, val in enumerate(rho_v):
        if np.isfinite(val) and den[b].sum() >= a.min_count:
            print(f'  v in [{b * a.vstep:.2f},{(b + 1) * a.vstep:.2f})  rho={val:.4f}  n={den[b].sum():.3g}')
    Path(a.out).write_text(json.dumps({
        'rho_global': float(rho_global), 'vstep': a.vstep, 'vcut': a.vcut, 'ustep': a.ustep,
        'rho_by_separation': [None if not np.isfinite(x) else float(x) for x in rho_v],
        'kappa_empirical': [float(x) for x in kappa_emp],
        'counts_by_separation': [float(x) for x in den.sum(1)],
        'caches': a.cache, 'theta': THETA}, indent=2) + '\n')
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
