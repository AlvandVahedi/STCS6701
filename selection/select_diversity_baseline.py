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

torch.backends.cuda.matmul.allow_tf32 = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_rmsd import RMSDEngine


def fps_dense(D: torch.Tensor, B: int, seed: int = 0) -> list[int]:
    n = D.shape[0]
    if B >= n:
        return list(range(n))
    sel = [seed % n]
    min_dist = D[sel[0]].clone()
    min_dist[sel[0]] = -1
    for _ in range(B - 1):
        j = int(torch.argmax(min_dist).item())
        sel.append(j)
        min_dist = torch.minimum(min_dist, D[j])
        min_dist[sel] = -1
    return sel


def fps_rows(eng: RMSDEngine, X: torch.Tensor, B: int, seed: int = 0) -> list[int]:
    n = len(X)
    if B >= n:
        return list(range(n))
    sel = [seed % n]
    min_dist = eng.pairwise(X[sel[0]:sel[0] + 1], X, dtype=torch.float32)[0].clone()
    min_dist[sel[0]] = -1
    for _ in range(B - 1):
        j = int(torch.argmax(min_dist).item())
        sel.append(j)
        row = eng.pairwise(X[j:j + 1], X, dtype=torch.float32)[0].clone()
        min_dist = torch.minimum(min_dist, row)
        min_dist[sel] = -1
    return sel


def kmedoids(D: torch.Tensor, B: int, seed: int = 0, iters: int = 10) -> list[int]:
    n = D.shape[0]
    if B >= n:
        return list(range(n))
    g = torch.Generator(device='cpu').manual_seed(seed)
    med = torch.randperm(n, generator=g)[:B].to(D.device)
    ar = torch.arange(B, device=D.device)
    for _ in range(iters):
        assign = D[:, med].argmin(1)
        assign[med] = ar
        onehot = torch.zeros((n, B), device=D.device, dtype=D.dtype)
        onehot[torch.arange(n, device=D.device), assign] = 1
        S = D @ onehot
        cost = S[torch.arange(n, device=D.device), assign]
        best = torch.full((B,), float('inf'), device=D.device, dtype=D.dtype)
        best = best.scatter_reduce(0, assign, cost, reduce='amin', include_self=True)
        is_best = cost <= best[assign]
        cand = torch.where(is_best, torch.arange(n, device=D.device), torch.full_like(assign, n))
        new = torch.full((B,), n, device=D.device, dtype=torch.long)
        new = new.scatter_reduce(0, assign, cand, reduce='amin', include_self=True)
        new = torch.where(new < n, new, med)
        if torch.equal(new, med):
            break
        med = new
    out = med.tolist()
    if len(set(out)) < B:
        chosen = list(dict.fromkeys(out))
        md = D[chosen].min(0).values
        md[chosen] = -1
        while len(chosen) < B:
            j = int(torch.argmax(md).item())
            chosen.append(j)
            md = torch.minimum(md, D[j])
            md[chosen] = -1
        out = chosen
    return out


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--pool', required=True)
    p.add_argument('--budget-ref', required=True)
    p.add_argument('--out', required=True, help='output stem; writes <stem>_<arm>.pkl per arm')
    p.add_argument('--arms', default='fps,kmed')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--dense-max', type=int, default=20000)
    p.add_argument('--keys', default=None, help='optional text file restricting molecules')
    p.add_argument('--gpu-mem-fraction', type=float, default=0.0)
    a = p.parse_args()
    if a.gpu_mem_fraction:
        torch.cuda.set_per_process_memory_fraction(a.gpu_mem_fraction, 0)
    arms = a.arms.split(',')
    with open(a.pool, 'rb') as f:
        pool = pickle.load(f)
    with open(a.budget_ref, 'rb') as f:
        budgets = {k: len(v) for k, v in pickle.load(f).items()}
    keys = [k for k in pool if k in budgets]
    if a.keys:
        wanted = set(Path(a.keys).read_text().split())
        keys = [k for k in keys if k in wanted]
    missing = set(budgets) - set(pool)
    if missing:
        print(f'warning: {len(missing)} budget keys absent from pool', flush=True)
    out = {arm: {} for arm in arms}
    audit = {'selector': 'diversity_baselines', 'args': vars(a), 'per_molecule': {}}
    t_start = time.time()
    for k, key in enumerate(keys, 1):
        t0 = time.time()
        mols = pool[key]
        eng = RMSDEngine(mols[0])
        X, ok = eng.coords(mols)
        cand = np.flatnonzero(ok)
        Xc = X[torch.as_tensor(cand, device=X.device)]
        B = min(budgets[key], len(cand))
        dense = len(cand) <= a.dense_max
        D = eng.pairwise(Xc, Xc, dtype=torch.float32) if dense else None
        skipped = []
        for arm in arms:
            if arm == 'fps':
                sel = fps_dense(D, B, a.seed) if dense else fps_rows(eng, Xc, B, a.seed)
            elif arm == 'kmed' and dense:
                sel = kmedoids(D, B, a.seed)
            else:
                skipped.append(arm)
                continue
            assert len(set(sel)) == len(sel) == B
            out[arm][key] = [mols[cand[i]] for i in sel]
        audit['per_molecule'][key] = {'n_pool': len(mols), 'n_finite': int(len(cand)),
                                      'budget': int(budgets[key]), 'n_perm': int(len(eng.perms)),
                                      'dense': dense, 'skipped_arms': skipped}
        del D
        el = time.time() - t_start
        print(f'[{k}/{len(keys)}] N={len(cand)} B={B} perms={len(eng.perms)} dense={dense} '
              f'{time.time() - t0:.1f}s elapsed {el / 60:.1f} min ETA {el / k * (len(keys) - k) / 60:.1f} min',
              flush=True)
    stem = Path(a.out)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        path = stem.with_name(f'{stem.name}_{arm}.pkl')
        tmp = path.with_suffix('.pkl.tmp')
        with open(tmp, 'wb') as f:
            pickle.dump(out[arm], f)
        tmp.replace(path)
        print(f'wrote {sum(map(len, out[arm].values()))} conformers for {len(out[arm])} molecules -> {path}')
    Path(str(stem) + '.audit.json').write_text(json.dumps(audit, indent=2) + '\n')


if __name__ == '__main__':
    main()
