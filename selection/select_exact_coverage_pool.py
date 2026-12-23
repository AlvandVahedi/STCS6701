#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coverage_select import energy_weight, softcov
from posthoc_precision import basins_then_split
from gpu_rmsd import RMSDEngine


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--pool', required=True)
    p.add_argument('--budget-ref', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--radius', type=float, default=.75)
    p.add_argument('--alpha', type=float, default=0.0)
    p.add_argument('--tau', type=float, default=0.0)
    p.add_argument('--scores', default=None, help='ranker score blob for the soft energy prior')
    p.add_argument('--energy-window', type=float, default=6.0)
    p.add_argument('--energy-soft', type=float, default=1.0)
    p.add_argument('--prior', default=None,
                   help='coverage_prior.py weights pickle {mol: p(real) per finite candidate}')
    p.add_argument('--prior-power', type=float, default=1.0)
    p.add_argument('--posthoc-theta', type=float, default=None,
                   help='post-hoc precision mode (posthoc_precision.basins_then_split); needs --prior')
    p.add_argument('--posthoc-beta', type=float, default=3.0)
    p.add_argument('--posthoc-lam', type=float, default=0.0)
    p.add_argument('--posthoc-kT', type=float, default=None,
                   help='Boltzmann-allocated fill (kcal/mol) using --scores as predicted energies')
    p.add_argument('--keys', default=None, help='optional text file restricting molecules')
    p.add_argument('--gpu-mem-fraction', type=float, default=0.0,
                   help='cap this process to a fraction of GPU memory (0 = uncapped)')
    a = p.parse_args()
    if a.gpu_mem_fraction:
        torch.cuda.set_per_process_memory_fraction(a.gpu_mem_fraction, 0)
    with open(a.pool, 'rb') as f:
        pool = pickle.load(f)
    with open(a.budget_ref, 'rb') as f:
        budgets = {k: len(v) for k, v in pickle.load(f).items()}
    prior = None
    if a.prior:
        with open(a.prior, 'rb') as f:
            prior = pickle.load(f)
    blob = None
    if a.scores:
        with open(a.scores, 'rb') as f:
            blob = pickle.load(f)
    keys = [k for k in pool if k in budgets]
    if a.keys:
        wanted = set(Path(a.keys).read_text().split())
        keys = [k for k in keys if k in wanted]
    missing = set(budgets) - set(pool)
    if missing:
        print(f'warning: {len(missing)} budget keys absent from pool', flush=True)
    out, audit = {}, {'selector': 'exact_coverage', 'args': vars(a), 'per_molecule': {}}
    t_start = time.time()
    for k, key in enumerate(keys, 1):
        t0 = time.time()
        mols = pool[key]
        eng = RMSDEngine(mols[0])
        X, ok = eng.coords(mols)
        cand = np.flatnonzero(ok)
        Xc = X[torch.as_tensor(cand, device=X.device)]
        D = eng.pairwise(Xc, Xc, dtype=torch.float32)
        B = min(budgets[key], len(cand))
        kw = dict(r=a.radius, alpha=a.alpha, tau=a.tau)
        extra = np.ones(len(cand))
        if blob is not None and a.posthoc_theta is None:
            extra = extra * energy_weight(blob, key, cand, len(mols), a.energy_window, a.energy_soft)
        if prior is not None and key in prior and a.posthoc_theta is None:
            w = np.asarray(prior[key], float)
            if len(w) != len(cand):
                raise ValueError(f'{key}: prior has {len(w)} weights for {len(cand)} candidates')
            extra = extra * np.clip(w, 1e-4, 1) ** a.prior_power
        if (blob is not None and a.posthoc_theta is None) or (prior is not None and key in prior and a.posthoc_theta is None):
            kw['extra_weight'] = torch.as_tensor(extra, device=D.device, dtype=torch.float32)
        if a.posthoc_theta is not None:
            pw = torch.as_tensor(np.clip(prior[key], 1e-4, 1) if key in prior else np.full(len(cand), .5),
                                 device=D.device, dtype=torch.float32)
            energy = None
            if a.posthoc_kT and blob is not None:
                full = np.full(len(mols), np.nan)
                full[np.asarray(blob['index_map'][key], int)] = np.asarray(blob['scores'][key], float)
                sc = full[cand]
                energy = torch.as_tensor(np.nan_to_num(np.nanmax(sc) - sc, nan=50.0), device=D.device,
                                         dtype=torch.float32)
            sel, _ = basins_then_split(D, B, pw, r=a.radius, lam=a.posthoc_lam, beta=a.posthoc_beta,
                                       theta=a.posthoc_theta, energy=energy, kT=a.posthoc_kT)
        else:
            sel = softcov(D, B, **kw)
        out[key] = [mols[cand[i]] for i in sel]
        audit['per_molecule'][key] = {'n_pool': len(mols), 'n_finite': int(len(cand)),
                                      'budget': int(budgets[key]), 'selected': len(sel),
                                      'n_perm': int(len(eng.perms))}
        del D
        el = time.time() - t_start
        print(f'[{k}/{len(keys)}] N={len(cand)} B={B} perms={len(eng.perms)} {time.time() - t0:.1f}s '
              f'elapsed {el / 60:.1f} min ETA {el / k * (len(keys) - k) / 60:.1f} min', flush=True)
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'wb') as f:
        pickle.dump(out, f)
    tmp.replace(path)
    Path(str(path) + '.audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(f'wrote {sum(map(len, out.values()))} conformers for {len(out)} molecules -> {path}')


if __name__ == '__main__':
    main()
