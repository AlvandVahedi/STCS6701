#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_rmsd import RMSDEngine
from reference_field import (CoverageKernel, RedundancyModel, SparseCoverage, deconvolve,
                             deconvolve_sparse, expected_greedy, expected_greedy_sparse, kmv,
                             expected_nearest_distance, expected_nearest_distance_sparse)


def write_arms(out, specs, arm_path):
    def _write(name):
        path = arm_path(name)
        tmp = path.with_suffix(path.suffix + '.tmp')
        with open(tmp, 'wb') as f:
            pickle.dump(out[name], f)
        tmp.replace(path)

    pids = {}
    for name, *_ in specs:
        try:
            pid = os.fork()
        except OSError:
            pid = -1
        if pid == 0:
            try:
                _write(name)
            finally:
                os._exit(0)
        if pid > 0:
            pids[pid] = name
        else:
            _write(name)
    for _ in range(len(pids)):
        pid, status = os.wait()
        name = pids.pop(pid, None)
        if name is not None and status != 0:
            print(f'warning: writer for {name} exited with status {status}; rewriting inline',
                  flush=True)
            _write(name)
    for name, *_ in specs:
        path = arm_path(name)
        print(f'wrote {sum(map(len, out[name].values()))} conformers for '
              f'{len(out[name])} molecules -> {path}', flush=True)


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--pool', required=True)
    p.add_argument('--budget-ref', required=True)
    p.add_argument('--prior', required=True, help='frozen train-only candidate quality weights pickle')
    p.add_argument('--kernel', required=True)
    p.add_argument('--redundancy', default=None, help='witness-redundancy json; arms opt in with red=1')
    p.add_argument('--out', required=True)
    p.add_argument('--mu', type=float, default=0.2)
    p.add_argument('--iters', type=int, default=30)
    p.add_argument('--rho', type=float, default=0.0,
                   help='witness-redundancy independence fraction (calibrate_witness_redundancy.py)')
    p.add_argument('--uniform-lam', action='store_true', help='control: drop the classifier from lambda')
    p.add_argument('--shuffle-prior', type=int, default=0, help='control: within-molecule shuffle seed')
    p.add_argument('--arm', action='append', default=[],
                   help='name:mu=..[,shuffle=seed][,uniform=1] -- several arms share one RMSD pass; '
                        'each writes <out stem>_<name>.pkl')
    p.add_argument('--half', action='store_true', help='fp16 kernel (large banks)')
    p.add_argument('--sparse-above', type=int, default=10000,
                   help='use the exact sparse kernel backend for banks at least this large')
    p.add_argument('--checkpoint-every', type=int, default=25,
                   help='flush partial results every N molecules so a kill loses little work')
    p.add_argument('--keys', default=None)
    p.add_argument('--gpu-mem-fraction', type=float, default=0.0,
                   help='cap this process at a fraction of the card (0 = uncapped), so a '
                        'co-tenant job on the same GPU cannot be OOMed')
    a = p.parse_args()

    with open(a.pool, 'rb') as f:
        pool = pickle.load(f)
    budgets = {k: len(v) for k, v in pickle.load(open(a.budget_ref, 'rb')).items()}
    prior = pickle.load(open(a.prior, 'rb'))
    kernel = CoverageKernel.load(a.kernel)
    redundancy = RedundancyModel.load(a.redundancy) if a.redundancy else None
    keys = [k for k in pool if k in budgets and k in prior]
    if a.keys:
        wanted = set(Path(a.keys).read_text().split())
        keys = [k for k in keys if k in wanted]
    missing = (set(budgets) - set(pool)) | (set(budgets) & set(pool) - set(prior))
    if missing:
        print(f'warning: {len(missing)} budget keys without pool or prior', flush=True)
    specs = []
    for spec in (a.arm or []):
        name, _, rest = spec.partition(':')
        cfg = dict(part.split('=') for part in filter(None, rest.split(',')))
        specs.append((name, float(cfg.get('mu', a.mu)), int(cfg.get('shuffle', 0)),
                      bool(int(cfg.get('uniform', 0))), float(cfg.get('rho', a.rho)),
                      bool(int(cfg.get('red', 0))), float(cfg.get('nu', 0.0)),
                      float(cfg.get('eta', 0.0)), float(cfg.get('dfloor', 0.0)),
                      float(cfg.get('s2', 0.0)), float(cfg.get('fsep', 0.0)),
                      float(cfg.get('nfloor', 0.0))))
    if not specs:
        specs = [(None, a.mu, a.shuffle_prior, a.uniform_lam, a.rho, bool(a.redundancy),
                  0.0, 0.0, 0.0, 0.0, 0.0, 0.0)]
    dev = torch.device('cuda')
    if a.gpu_mem_fraction:
        torch.cuda.set_per_process_memory_fraction(a.gpu_mem_fraction, 0)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)

    def arm_path(name):
        b = Path(a.out)
        return b if name is None else b.with_name(f'{b.stem}_{name}{b.suffix}')

    out, done = {}, None
    for name, *_ in specs:
        pth = arm_path(name)
        if pth.exists():
            with open(pth, 'rb') as f:
                out[name] = pickle.load(f)
            done = set(out[name]) if done is None else (done & set(out[name]))
        else:
            out[name] = {}
            done = set()
    if done:
        print(f'resuming: {len(done)} molecules already selected for every arm', flush=True)
        keys = [k for k in keys if k not in done]
    audit = {'selector': 'reference_field', 'args': vars(a), 'arms': [
        {'name': n, 'mu': m, 'shuffle_seed': sh, 'uniform_lam': u, 'rho': rh, 'redundancy': rd,
         'nu': nv, 'eta_p': ep, 'dist_floor': df, 'stage2_frac': s2, 'fill_sep': fs,
         'nu_floor': nf}
        for n, m, sh, u, rh, rd, nv, ep, df, s2, fs, nf in specs],
        'kernel': kernel.meta, 'per_molecule': {}}
    t_start = time.time()
    for k, key in enumerate(keys, 1):
        t0 = time.time()
        mols = pool[key]
        eng = RMSDEngine(mols[0])
        X, ok = eng.coords(mols)
        cand = np.flatnonzero(ok)
        Xc = X[torch.as_tensor(cand, device=X.device)]
        D = eng.pairwise(Xc, Xc, dtype=torch.float16 if a.half else torch.float32)
        if a.half:
            D = D.half()
        pr0 = np.asarray(prior[key], np.float32)
        if len(pr0) != len(cand):
            raise ValueError(f'{key}: prior has {len(pr0)} weights for {len(cand)} candidates')
        B = min(budgets[key], len(cand))
        n_ref = B / 2.
        rec = {'n_pool': len(mols), 'n_finite': int(len(cand)), 'budget': int(budgets[key]),
               'n_perm': int(len(eng.perms)), 'arms': {}}
        use_sparse = len(cand) >= a.sparse_above
        S = SparseCoverage(D, kernel) if use_sparse else None
        K = None if use_sparse else kernel.apply(D, out_dtype=D.dtype)
        field, dist = {}, {}
        for name, mu, shuf, uni, rho, red, nv, ep, df, s2, fs, nf in specs:
            fk = (shuf, uni)
            if fk not in field:
                pr = pr0[np.random.default_rng(shuf).permutation(len(pr0))] if shuf else pr0
                prt = torch.as_tensor(pr, device=dev)
                if uni:
                    lam = torch.full((len(cand),), n_ref / len(cand), device=dev)
                elif use_sparse:
                    lam = deconvolve_sparse(S, prt, n_ref, iters=a.iters)
                else:
                    lam = deconvolve(K, prt, n_ref, iters=a.iters)
                eta = S.matvec(lam) if use_sparse else kmv(K, lam)
                field[fk] = (lam, -torch.expm1(-eta))
            lam, q = field[fk]
            hq = None
            if ep > 0 or s2 > 0:
                dk = (shuf, uni, df)
                if dk not in dist:
                    lam_d = lam if df <= 0 else (1 - df) * lam + df * (n_ref / len(cand))
                    dist[dk] = (expected_nearest_distance_sparse(S, lam_d, kernel.cutoff)
                                if use_sparse else
                                expected_nearest_distance(D, lam_d, kernel.cutoff))
                dv = dist[dk]
                hq = (1.0 - dv / kernel.cutoff).clamp(0, 1)
            b1 = B if s2 <= 0 else max(1, B - int(round(s2 * B)))
            lam_nu = None if nf <= 0 else (1 - nf) * lam + nf * (n_ref / len(cand))
            if use_sparse:
                sel, info = expected_greedy_sparse(S, lam, q, b1, mu, n_ref,
                                                   redundancy=redundancy if red else None,
                                                   nu=nv, amr_cut=kernel.cutoff,
                                                   hq=hq, eta_p=ep, lam_nu=lam_nu)
            else:
                sel, info = expected_greedy(K, lam, q, b1, mu, n_ref, rho=rho,
                                            D=D if (red or nv > 0) else None,
                                            redundancy=redundancy if red else None,
                                            sep_cutoff=kernel.cutoff if red else None,
                                            nu=nv, amr_cut=kernel.cutoff, hq=hq, eta_p=ep,
                                            lam_nu=lam_nu)
            if s2 > 0 and len(sel) < B:
                dv = dist[(shuf, uni, df)]
                taken = torch.zeros(len(cand), dtype=torch.bool, device=dev)
                taken[torch.as_tensor(sel, device=dev, dtype=torch.long)] = True
                fills = []
                blocked = taken.clone()
                order = torch.argsort(dv).tolist()
                for j in order:
                    if len(sel) + len(fills) >= B:
                        break
                    if blocked[j]:
                        continue
                    fills.append(j)
                    if fs > 0:
                        blocked |= D[j].float() < fs
                    else:
                        blocked[j] = True
                if fs > 0 and len(sel) + len(fills) < B:
                    chosen = taken.clone()
                    chosen[torch.as_tensor(fills, device=dev, dtype=torch.long)] = True
                    for j in order:
                        if len(sel) + len(fills) >= B:
                            break
                        if not chosen[j]:
                            fills.append(j)
                            chosen[j] = True
                sel = list(sel) + fills
                info.update(stage1=b1, stage2=len(fills))
            assert len(sel) == B and len(set(sel)) == B
            out[name][key] = [mols[cand[i]] for i in sel]
            rec['arms'][str(name)] = {kk: float(vv) for kk, vv in info.items()}
        audit['per_molecule'][key] = rec
        del K, field, dist, D, S
        del Xc, X
        torch.cuda.empty_cache()
        if a.checkpoint_every and k % a.checkpoint_every == 0:
            for name, *_ in specs:
                pth = arm_path(name)
                tmp = pth.with_suffix(pth.suffix + '.tmp')
                with open(tmp, 'wb') as f:
                    pickle.dump(out[name], f)
                tmp.replace(pth)
            print(f'checkpointed {len(out[specs[0][0]])} molecules', flush=True)
        el = time.time() - t_start
        print(f'[{k}/{len(keys)}] N={len(cand)} B={B} perms={len(eng.perms)} '
              f'{time.time() - t0:.1f}s elapsed {el / 60:.1f} min '
              f'ETA {el / k * (len(keys) - k) / 60:.1f} min', flush=True)
    base = Path(a.out)
    base.parent.mkdir(parents=True, exist_ok=True)
    write_arms(out, specs, arm_path)
    Path(str(base) + '.audit.json').write_text(json.dumps(audit, indent=2) + '\n')


if __name__ == '__main__':
    main()
