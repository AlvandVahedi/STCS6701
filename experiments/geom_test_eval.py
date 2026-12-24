#!/usr/bin/env python
"""The density ratio on the standard GEOM-DRUGS test set, from an already-cached union pool.

The rot >= 10 experiment answers whether the witness weight beats CovSelect on hard molecules. This
answers the same question on the ordinary benchmark set, which is the column the published
point-estimate table reports and the one this repository could not previously fill in.

No conformers are generated. An existing cache on this machine holds, for 995 GEOM-DRUGS test
molecules, two generators' samples at 2x each (DMT-L and ET-Flow), with every candidate's
symmetry-corrected RMSD to every reference already computed. Taking the union of the two generators
gives a ~4x pool against a 2n budget, so selecting is a real choice rather than a formality, and 491
molecules have both generators with enough surviving candidates to pose it.

Two honest differences from the published column, neither of which touches the comparison this
script is for:

  * the pool is ~4x, not the 24x the paper selects from, so every arm's absolute recall is lower
    here than a 24x number -- less to choose from caps what any selector can reach;
  * the cache carries no energies or forces, so the reference-likelihood classifier is fitted on
    geometry alone (pool densities, kNN distances, size). ``dmtl_shard_eval.py --geometry-only``
    refits the rot >= 10 classifier the same way, which is what rules the omission out as the
    explanation for anything found here.

Protocol is the same as the shard experiment: molecules are split by graph, the coverage kernel and
the classifier are fitted on one half, and every arm is scored on the other half, which neither has
seen. CovSelect is given the oracle count, as it is everywhere else here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

TAU = .75
GENS = ('dmtl', 'etflow')


def say(*a):
    print(f'[{time.strftime("%H:%M:%S")}]', *a, flush=True)


class CachedRMSD:
    """``RMSDEngine.pairwise`` over coordinates and automorphisms the cache already holds.

    The engine normally derives its permutations from an RDKit template; here the cache stores them,
    so the template is never rebuilt and the molecule's own atom order is taken as given.
    """

    def __init__(self, perms, n_atoms, device):
        import torch
        from gpu_rmsd import RMSDEngine
        self._engine = RMSDEngine.__new__(RMSDEngine)
        self._engine.device = torch.device(device)
        self._engine.perms = torch.as_tensor(np.asarray(perms), device=device, dtype=torch.long)
        self._engine.n = int(n_atoms)
        self._engine.heavy = None
        self._engine.template = None

    def pairwise(self, A, B, chunk_pairs=1 << 21):
        return self._engine.pairwise(A, B, chunk_pairs=chunk_pairs)


def load_pool(cache: Path, i: int, *, max_refs: int, device: str, chunk_pairs: int):
    """One molecule's union pool: coordinates, candidate-candidate P, candidate-reference D."""
    import torch
    f = cache / f'{i}.npz'
    if not f.exists():
        return None
    d = np.load(f, allow_pickle=False)
    have = [g for g in GENS if f'{g}__xyz' in d.files]
    if len(have) < 2:
        return None
    n_ref = int(d['n_ref'])
    if n_ref < 10 or n_ref > max_refs:
        return None
    xyz, dref, origin = [], [], []
    for g in have:
        keep = d[f'{g}__ok'] & d[f'{g}__sane'] & d[f'{g}__stereo']
        if not keep.any():
            continue
        xyz.append(d[f'{g}__xyz'][keep])
        dref.append(d[f'{g}__dref'][keep])
        origin.append(np.full(int(keep.sum()), g == 'dmtl', dtype=bool))
    if len(xyz) < 2:
        return None
    X = np.concatenate(xyz).astype(np.float64)
    D = np.concatenate(dref).astype(np.float32)
    is_dmtl = np.concatenate(origin)
    N = len(X)
    if N < int(2.5 * n_ref):          # the budget is 2n; below ~2.5n there is nothing to choose
        return None
    A = torch.as_tensor(X, device=device)
    A = A - A.mean(1, keepdim=True)
    eng = CachedRMSD(d['perms'], X.shape[1], device)
    P = eng.pairwise(A, A, chunk_pairs=chunk_pairs).to(torch.float32).cpu().numpy()
    np.fill_diagonal(P, 0.0)
    del A
    torch.cuda.empty_cache()
    return {'idx': i, 'n_ref': n_ref, 'n_pool': N, 'P': P, 'D': D, 'is_dmtl': is_dmtl,
            'n_heavy': int(X.shape[1]), 'y': (D.min(1) < TAU).astype(np.int8)}


def geometry_features(P: np.ndarray, n_heavy: int) -> np.ndarray:
    """The shard experiment's feature family minus everything that needs an energy or a force."""
    N = P.shape[0]
    dens = [(P < r).mean(1) for r in (.25, .5, .75, 1.0, 1.5, 2.0)]
    srt = np.sort(P, axis=1)
    knn = [srt[:, min(k, N - 1)] for k in (1, 2, 5, 10, 25, 50)]
    return np.column_stack(dens + knn + [np.full(N, float(n_heavy)), np.full(N, float(N))])


FEATURE_NAMES = ([f'density_{r}' for r in (.25, .5, .75, 1.0, 1.5, 2.0)]
                 + [f'knn_{k}' for k in (1, 2, 5, 10, 25, 50)] + ['n_heavy', 'pool_size'])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=os.environ.get('GEOM_TEST_CACHE'),
                    help='directory of <i>.npz holding the union pool (external to this repository)')
    ap.add_argument('--smiles', default=os.environ.get('GEOM_TEST_SMILES'),
                    help='test_smiles.csv indexing that cache')
    ap.add_argument('--max-refs', type=int, default=1000)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--fit-frac', type=float, default=.5)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--mem-frac', type=float, default=.12)
    ap.add_argument('--chunk-pairs', type=int, default=1 << 21)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    for name in ('cache', 'smiles'):
        if not getattr(a, name):
            ap.error(f'--{name} is required (the cached pool is external to this repository)')

    import torch
    if a.device.startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'selection'))
    from dmtl_shard_eval import (apply_kernel, calibrate_kernel, density_ratio_weight,
                                 greedy_pool_coverage, kmedoids, score)
    from reference_field import expected_greedy

    cache = Path(a.cache)
    table = pd.read_csv(a.smiles)
    ids = list(range(len(table)))
    say(f'{len(ids)} molecules indexed by {a.smiles}')

    mols = []
    for i in ids:
        m = load_pool(cache, i, max_refs=a.max_refs, device=a.device, chunk_pairs=a.chunk_pairs)
        if m is not None:
            mols.append(m)
            if len(mols) % 50 == 0:
                say(f'  {len(mols)} usable so far (scanned {i + 1})')
        if a.limit and len(mols) >= a.limit:
            break
    say(f'{len(mols)} usable molecules: both generators, n_ref in [10,{a.max_refs}], pool >= 2.5n')
    if len(mols) < 20:
        raise SystemExit('too few usable molecules')

    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(mols))
    n_fit = int(round(a.fit_frac * len(mols)))
    fit = [mols[i] for i in order[:n_fit]]
    test = [mols[i] for i in order[n_fit:]]
    say(f'{len(fit)} molecules fit the kernel and classifier, {len(test)} are scored')

    kern = calibrate_kernel(fit, seed=a.seed)
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score, average_precision_score
    Xf = np.vstack([geometry_features(m['P'], m['n_heavy']) for m in fit])
    yf = np.concatenate([m['y'] for m in fit])
    gf = np.concatenate([np.full(m['n_pool'], k) for k, m in enumerate(fit)])
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=.1, random_state=a.seed)
    auc, apr = [], []
    for tr, te in GroupKFold(n_splits=5).split(Xf, yf, gf):
        c = HistGradientBoostingClassifier(max_iter=200, learning_rate=.1, random_state=a.seed)
        c.fit(Xf[tr], yf[tr])
        q = c.predict_proba(Xf[te])[:, 1]
        auc.append(roc_auc_score(yf[te], q))
        apr.append(average_precision_score(yf[te], q))
    clf.fit(Xf, yf)
    say(f'  kappa support {kern["support"]:.2f} A | classifier grouped 5-fold AUC '
        f'{np.mean(auc):.3f}, AP {np.mean(apr):.3f}, positive rate {yf.mean():.3f}')

    dev = torch.device(a.device)
    arms = ['dmtl_2n', 'union_random_2n', 'kmedoids_2n', 'covselect_2n', 'ratio_2n', 'pool_ceiling']
    per = []
    for m in test:
        N, n = m['n_pool'], m['n_ref']
        B = max(1, min(2 * n, N))
        P = torch.as_tensor(m['P'], dtype=torch.float32, device=dev)
        K = torch.as_tensor(apply_kernel(m['P'], kern), dtype=torch.float32, device=dev)
        p = torch.as_tensor(clf.predict_proba(geometry_features(m['P'], m['n_heavy']))[:, 1],
                            dtype=torch.float32, device=dev)
        r = {'idx': m['idx'], 'n_ref': n, 'n_pool': N, 'budget': B, 'arms': {}}
        # the generator's own 2n: its first B surviving candidates, in generation order
        dmtl = np.flatnonzero(m['is_dmtl'])
        r['arms']['dmtl_2n'] = score(m['D'], dmtl[:B])
        rr = np.random.default_rng(a.seed + m['idx'])
        r['arms']['union_random_2n'] = score(m['D'], rr.choice(N, size=B, replace=False))
        r['arms']['kmedoids_2n'] = score(m['D'], kmedoids(P, B, seed=a.seed))
        r['arms']['covselect_2n'] = score(m['D'], greedy_pool_coverage(K, B))
        w = density_ratio_weight(p, P)
        sel, _ = expected_greedy(K, w, -torch.expm1(-(K @ w)), B, 0.0, 1.0)
        r['arms']['ratio_2n'] = score(m['D'], sel)
        r['arms']['pool_ceiling'] = score(m['D'], np.arange(N))
        per.append(r)
        del P, K, p
        torch.cuda.empty_cache()
        if len(per) % 25 == 0:
            say(f'  scored {len(per)}/{len(test)}')

    def col(arm, k):
        return np.array([x['arms'][arm][k] for x in per])

    base = col('covselect_2n', 'cov_r')
    dmtl_base = col('dmtl_2n', 'cov_r')
    out = {'settings': {k: v for k, v in vars(a).items() if k not in ('cache', 'smiles')},
           'n_fit': len(fit), 'n_test': len(test), 'features': FEATURE_NAMES,
           'kernel': {'support': kern['support']},
           'classifier': {'cv_auc': float(np.mean(auc)), 'cv_average_precision': float(np.mean(apr)),
                          'positive_rate': float(yf.mean()), 'n_train_candidates': int(len(yf))},
           'summary': {}, 'per_molecule': per}
    print(f'\n{"arm":<18s} {"COV-R":>14s} {"AMR-R":>14s} {"COV-P":>14s} {"AMR-P":>14s} '
          f'{"vs CovSelect":>16s} {"vs DMT-L":>16s}')
    for arm in arms:
        s = {k: {'mean': float(col(arm, k).mean()), 'median': float(np.median(col(arm, k)))}
             for k in ('cov_r', 'amr_r', 'cov_p', 'amr_p', 'size')}
        d = col(arm, 'cov_r') - base
        dd = col(arm, 'cov_r') - dmtl_base
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        sed = float(dd.std(ddof=1) / np.sqrt(len(dd)))
        s['gain_vs_covselect'] = {'mean': float(d.mean()), 'se': se, 'wins': int((d > 0).sum())}
        s['gain_vs_dmtl'] = {'mean': float(dd.mean()), 'se': sed, 'wins': int((dd > 0).sum())}
        out['summary'][arm] = s
        print(f'{arm:<18s} {s["cov_r"]["mean"]*100:6.2f} /{s["cov_r"]["median"]*100:6.2f} '
              f'{s["amr_r"]["mean"]:6.3f} /{s["amr_r"]["median"]:6.3f} '
              f'{s["cov_p"]["mean"]*100:6.2f} /{s["cov_p"]["median"]*100:6.2f} '
              f'{s["amr_p"]["mean"]:6.3f} /{s["amr_p"]["median"]:6.3f} '
              f'{d.mean()*100:+8.2f} ±{se*100:4.2f} {dd.mean()*100:+8.2f} ±{sed*100:4.2f}')
    # the paired question this script exists for
    d = col('ratio_2n', 'cov_r') - base
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    print(f'\ndensity ratio vs CovSelect: {d.mean()*100:+.2f} ± {d.std(ddof=1)/np.sqrt(len(d))*100:.2f} '
          f'points COV-R, t = {t:+.2f}, wins {int((d > 0).sum())}/{len(d)}')
    for k in ('cov_p', 'amr_p'):
        dp = col('ratio_2n', k) - col('covselect_2n', k)
        print(f'  {k} vs CovSelect: {dp.mean():+.4f} ± {dp.std(ddof=1)/np.sqrt(len(dp)):.4f}')
    out['headline'] = {'gain': float(d.mean()), 'se': float(d.std(ddof=1) / np.sqrt(len(d))),
                       't': float(t), 'wins': int((d > 0).sum()), 'n': int(len(d))}
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + '\n')
        say(f'wrote {a.out}')


if __name__ == '__main__':
    main()
