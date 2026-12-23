#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coverage_select import energy_weight, softcov
from posthoc_precision import basins_then_split
from reference_field import THETA, CoverageKernel, RedundancyModel, select_molecule


def score(Dgp: np.ndarray, sel, thr=THETA):
    if len(sel) == 0:
        return 0.0, 0.0, float('nan'), float('nan')
    sub = np.nan_to_num(Dgp, nan=9.0)[:, np.asarray(sel, int)]
    return (float((sub.min(1) < thr).mean()), float((sub.min(0) < thr).mean()),
            float(sub.min(1).mean()), float(sub.min(0).mean()))


def boot(delta, draws=20000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(draws, len(delta)))
    m = delta[idx].mean(1)
    return [float(delta.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def parse_arm(spec: str) -> tuple[str, dict]:
    name, _, rest = spec.partition(':')
    cfg = {}
    for part in filter(None, rest.split(',')):
        k, v = part.split('=')
        cfg[k.strip()] = v.strip()
    return name, cfg


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--cache-dir', required=True)
    ap.add_argument('--pool', required=True)
    ap.add_argument('--budget-ref', required=True)
    ap.add_argument('--prior', required=True, help='frozen train-only candidate quality weights')
    ap.add_argument('--scores', default=None, help='ranker score blob (E2 baseline / energy weighting)')
    ap.add_argument('--kernel', required=True)
    ap.add_argument('--distance-prior', default=None,
                    help='train_candidate_distance.py distance.pkl; arms opt in with dist=1')
    ap.add_argument('--redundancy', default=None,
                    help='calibrate_witness_redundancy.py json; arms opt in with red=1')
    ap.add_argument('--arm', action='append', required=True,
                    help="name:kind=rf,mu=1[,shuffle=1,uniform=1,hard=1,rawq=1,hardcore=0.5,iters=120] "
                         "| name:kind=e2 | name:kind=alloc,lam=0.75,beta=3,theta=0 | name:kind=cov")
    ap.add_argument('--baseline', action='append', default=[])
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=20260922)
    ap.add_argument('--save-index', default=None, help='write {mol: [pool indices]} per arm')
    a = ap.parse_args()

    dev = torch.device('cuda')
    idx = pd.read_csv(Path(a.cache_dir) / 'index.csv')
    with open(a.pool, 'rb') as f:
        pool = pickle.load(f)
    budgets = {k: len(v) for k, v in pickle.load(open(a.budget_ref, 'rb')).items()}
    prior = pickle.load(open(a.prior, 'rb'))
    blob = pickle.load(open(a.scores, 'rb')) if a.scores else None
    kernel = CoverageKernel.load(a.kernel)
    kernel_hard = CoverageKernel.hard()
    redundancy = RedundancyModel.load(a.redundancy) if a.redundancy else None
    dist_prior = pickle.load(open(a.distance_prior, 'rb')) if a.distance_prior else None
    arms = [parse_arm(s) for s in a.arm]
    rng = np.random.default_rng(a.seed)

    rows, infos = [], []
    picks = {name: {} for name, _ in arms}
    t0 = time.time()
    for mi, r in idx.iterrows():
        key = r.corrected_smiles
        z = np.load(Path(a.cache_dir) / r.file)
        cand = z['cand']
        D = torch.as_tensor(z['Dpp'].astype(np.float32), device=dev)
        N = D.shape[0]
        B = min(budgets[key], N)
        p = np.asarray(prior[key], np.float32)
        assert len(p) == N, f'{key}: prior {len(p)} vs {N} candidates'
        p_shuf = p[rng.permutation(N)]
        row = {'mol': key, 'N': N, 'B': B}
        local = {}
        for name, cfg in arms:
            kind = cfg.get('kind', 'rf')
            if kind == 'e2':
                w = energy_weight(blob, key, cand, int(z['n_pool']), 6.0, 1.0)
                sel = softcov(D, B, r=float(cfg.get('r', .6)), alpha=float(cfg.get('alpha', .5)),
                              extra_weight=torch.as_tensor(w, device=dev, dtype=torch.float32))
                info = {}
            elif kind == 'cov':
                sel = softcov(D, B, r=float(cfg.get('r', .75)), alpha=float(cfg.get('alpha', 0.)))
                info = {}
            elif kind == 'alloc':
                pw = torch.as_tensor(np.clip(p, 1e-4, 1), device=dev, dtype=torch.float32)
                sel, K = basins_then_split(D, B, pw, r=.75, lam=float(cfg.get('lam', .75)),
                                           beta=float(cfg.get('beta', 3)), theta=float(cfg.get('theta', 0)))
                info = {'K': K}
            elif kind == 'prune':
                tau = float(cfg.get('tau', .2))
                keep = np.argsort(-p)[:max(B, int(round((1 - tau) * N)))]
                keep = np.sort(keep)
                sub = D[torch.as_tensor(keep, device=dev)][:, torch.as_tensor(keep, device=dev)]
                w = energy_weight(blob, key, cand, int(z['n_pool']), 6.0, 1.0)[keep]
                loc = softcov(sub, B, r=float(cfg.get('r', .6)), alpha=float(cfg.get('alpha', .5)),
                              extra_weight=torch.as_tensor(w, device=dev, dtype=torch.float32))
                sel = [int(keep[i]) for i in loc]
                info = {'n_kept': len(keep)}
            elif kind == 'prefix':
                f = float(cfg.get('f', .5))
                w = energy_weight(blob, key, cand, int(z['n_pool']), 6.0, 1.0)
                order = softcov(D, B, r=float(cfg.get('r', .6)), alpha=float(cfg.get('alpha', .5)),
                                extra_weight=torch.as_tensor(w, device=dev, dtype=torch.float32))
                k = max(1, int(round(f * B)))
                sel = list(order[:k])
                rest = [int(i) for i in np.argsort(-p) if i not in set(sel)]
                sel += rest[:B - len(sel)]
                info = {'n_cover': k}
            elif kind == 'tilt':
                floor = float(cfg.get('floor', .4))
                w = floor + (1 - floor) * np.clip(p, 0, 1)
                if blob is not None and cfg.get('e2', '1') == '1':
                    w = w * energy_weight(blob, key, cand, int(z['n_pool']), 6.0, 1.0)
                sel = softcov(D, B, r=float(cfg.get('r', .6)), alpha=float(cfg.get('alpha', .5)),
                              extra_weight=torch.as_tensor(w, device=dev, dtype=torch.float32))
                info = {}
            elif kind == 'rf':
                pp = p_shuf if cfg.get('shuffle') else p
                ker = kernel_hard if cfg.get('hard') else kernel
                q_offset = None
                if 'cross' in cfg:
                    src = torch.as_tensor(cand < 8 * (B // 2), device=dev)
                    other = torch.where(src[:, None] != src[None, :], D, 9.)
                    d_other = other.min(1).values
                    q_offset = float(cfg['cross']) * (.5 - d_other).clamp(-.5, .5)
                sel, info = select_molecule(
                    D, pp, B, ker, mu=float(cfg.get('mu', 1.0)),
                    iters=int(cfg.get('iters', 120)),
                    hardcore_radius=float(cfg.get('hardcore', 0.0)), rho=float(cfg.get('rho', 0.0)),
                    redundancy=(RedundancyModel.constant(float(cfg['rhoc'])) if cfg.get('rhoc')
                                else (redundancy if cfg.get('red') else None)),
                    uniform_lam=bool(cfg.get('uniform')), raw_q=bool(cfg.get('rawq')),
                    lam_floor=float(cfg.get('floor', 0.0)), q_offset=q_offset,
                    nu=float(cfg.get('nu', 0.0)), eta_p=float(cfg.get('eta', 0.0)),
                    d_pred=(dist_prior[key] if cfg.get('dist') and dist_prior else None),
                    stage2_frac=float(cfg.get('s2', 0.0)),
                    fill_sep=float(cfg.get('fsep', 0.0)),
                    dist_floor=float(cfg.get('dfloor', 0.0)),
                    nu_floor=float(cfg.get('nfloor', 0.0)))
            else:
                raise SystemExit(f'unknown kind {kind}')
            assert len(sel) == B and len(set(sel)) == B, f'{name}/{key}: {len(sel)} picks, B={B}'
            local[name] = list(sel)
            picks[name][key] = [int(cand[i]) for i in sel]
            if info:
                infos.append(dict(arm=name, mol=key, **info))
        Dgp = z['Dgp']
        row['n_gt'] = int(Dgp.shape[0])
        for name, sel in local.items():
            (row[f'{name}_R'], row[f'{name}_P'],
             row[f'{name}_rAMR'], row[f'{name}_pAMR']) = score(Dgp, sel)
        rows.append(row)
        del D
        torch.cuda.empty_cache()
        if (mi + 1) % 10 == 0 or mi + 1 == len(idx):
            el = time.time() - t0
            print(f'[{mi + 1}/{len(idx)}] N={N} B={B} elapsed {el / 60:.1f} min '
                  f'ETA {el / (mi + 1) * (len(idx) - mi - 1) / 60:.1f} min', flush=True)

    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(str(out) + '.csv', index=False)
    if infos:
        pd.DataFrame(infos).to_csv(str(out) + '.info.csv', index=False)
    if a.save_index:
        pickle.dump(picks, open(a.save_index, 'wb'))

    names = [n for n, _ in arms]
    summary = {n: {'recall': float(df[f'{n}_R'].mean() * 100),
                   'precision': float(df[f'{n}_P'].mean() * 100),
                   'recall_amr': float(df[f'{n}_rAMR'].mean()),
                   'precision_amr': float(df[f'{n}_pAMR'].mean())} for n in names}
    lines = [f'n = {len(df)} molecules  (cache {a.cache_dir})', '']
    for n in names:
        lines.append(f'{n:38s} R {summary[n]["recall"]:6.2f}  P {summary[n]["precision"]:6.2f}'
                     f'  rAMR {summary[n]["recall_amr"]:.4f}  pAMR {summary[n]["precision_amr"]:.4f}')
    lines.append('')
    deltas = {}
    for b in (a.baseline or []):
        for n in names:
            if n == b:
                continue
            dR = boot((df[f'{n}_R'] - df[f'{b}_R']).values * 100)
            dP = boot((df[f'{n}_P'] - df[f'{b}_P']).values * 100)
            dRA = boot((df[f'{n}_rAMR'] - df[f'{b}_rAMR']).values)
            dPA = boot((df[f'{n}_pAMR'] - df[f'{b}_pAMR']).values)
            deltas[f'{n} - {b}'] = {'dR': dR, 'dP': dP, 'drAMR': dRA, 'dpAMR': dPA}
            lines.append(f'{n + " - " + b:38s} dR {dR[0]:+6.2f} [{dR[1]:+.2f},{dR[2]:+.2f}]   '
                         f'dP {dP[0]:+6.2f} [{dP[1]:+.2f},{dP[2]:+.2f}]   '
                         f'drAMR {dRA[0]:+.4f} [{dRA[1]:+.4f},{dRA[2]:+.4f}]   '
                         f'dpAMR {dPA[0]:+.4f} [{dPA[1]:+.4f},{dPA[2]:+.4f}]')
    txt = '\n'.join(lines)
    Path(str(out) + '.txt').write_text(txt + '\n')
    Path(str(out) + '.json').write_text(json.dumps(
        {'summary': summary, 'deltas': deltas, 'args': vars(a), 'n_molecules': len(df)}, indent=2) + '\n')
    print(txt)


if __name__ == '__main__':
    main()
