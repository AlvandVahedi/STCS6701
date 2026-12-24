#!/usr/bin/env python
"""Regress the basin reference count directly, instead of inferring it from a per-candidate score.

``witness_weight_study.py`` leaves one number as the binding constraint: the density-ratio weight has
rank correlation 0.271 with the oracle weight at 0.75 A basin level, and the distance from there to
1.0 is about nine points of recall. It also shows that basin resolution is *enough* -- the oracle
weighting aggregated to basins keeps +10.25 of its +10.51 -- so the target is a per-basin number,
and the quantity the weight needs is

    w_i = (references in basin(i)) / (size of basin(i))

The density ratio reaches that quantity indirectly: it reads one candidate's classifier score,
converts it to a local reference mass through the Poisson link, and divides by the ball's candidate
count. Every step is an approximation to a number the training shards record exactly. So this
regresses it instead -- basin features in, reference count out -- which turns an inference problem
into a supervised one at the resolution that matters.

The honest risk, and the thing this script is really testing: a basin's reference count is strongly
predicted by its size, and a weight proportional to size divided by size is constant, which is
CovSelect. A regressor that learns only "bigger basins hold more references" therefore cannot beat
it, and the gain lives entirely in the residual -- which basins hold *more or fewer* references than
their size implies. The ``size_only`` arm below is that null model, and the comparison against it is
the result.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def say(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def spearman(a, b):
    return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])


def basin_table(P, lab, nb, p, feat, n_heavy):
    """One row per 0.75 A basin: everything about it that needs no reference."""
    import torch
    dev = P.device
    N = P.shape[0]
    ones = torch.ones(N, device=dev)
    size = torch.zeros(nb, device=dev).index_add_(0, lab, ones)
    psum = torch.zeros(nb, device=dev).index_add_(0, lab, p)
    pmax = torch.zeros(nb, device=dev).index_reduce_(0, lab, p, 'amax', include_self=False)
    pmin = torch.zeros(nb, device=dev).index_reduce_(0, lab, p, 'amin', include_self=False)
    E = torch.as_tensor(np.asarray(feat['E'], dtype=np.float64), dtype=P.dtype, device=dev)
    E = E - E.min()
    esum = torch.zeros(nb, device=dev).index_add_(0, lab, E)
    emin = torch.zeros(nb, device=dev).index_reduce_(0, lab, E, 'amin', include_self=False)
    # how isolated the basin is: distance from its members to the nearest candidate outside it
    far = torch.where(lab.unsqueeze(0) == lab.unsqueeze(1), torch.inf, P)
    out_near = far.min(1).values
    onear = torch.zeros(nb, device=dev).index_reduce_(0, lab, out_near, 'amin', include_self=False)
    # local pool mass at a few radii, averaged over the basin
    dens = []
    for r in (.5, .75, 1.0, 1.5):
        d = (P < r).to(P.dtype).sum(1)
        dens.append((torch.zeros(nb, device=dev).index_add_(0, lab, d) / size.clamp_min(1)))
    cols = [size, psum / size.clamp_min(1), pmax, pmin, psum,
            esum / size.clamp_min(1), emin, onear, *dens,
            torch.full((nb,), float(n_heavy), device=dev),
            torch.full((nb,), float(N), device=dev),
            torch.full((nb,), float(nb), device=dev),
            size / float(N)]
    del far
    return torch.stack(cols, dim=1).cpu().numpy(), size


BASIN_FEATURES = ['size', 'p_mean', 'p_max', 'p_min', 'p_sum', 'e_mean', 'e_min', 'outside_near',
                  'dens_0.5', 'dens_0.75', 'dens_1.0', 'dens_1.5', 'n_heavy', 'pool_size',
                  'n_basins', 'size_frac']


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=os.environ.get('ROT10_CACHE'))
    ap.add_argument('--pool', default=os.environ.get('ROT10_POOL'))
    ap.add_argument('--confllm', default=os.environ.get('CONFLLM_ROOT'))
    ap.add_argument('--train-shards', type=int, nargs='+', default=[57, 58])
    ap.add_argument('--max-refs', type=int, default=1000)
    ap.add_argument('--molecules', type=int, default=24)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--mem-frac', type=float, default=.10)
    ap.add_argument('--chunk-pairs', type=int, default=1 << 23)
    ap.add_argument('--scratch', default=os.environ.get('ROT10_SCRATCH', 'cache/rot10_eval'))
    ap.add_argument('--probe', type=int, default=400)
    ap.add_argument('--out', default=None)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    for name in ('cache', 'pool', 'confllm'):
        if not getattr(a, name):
            ap.error(f'--{name} is required (the pool is external to this repository)')
    sys.path.insert(0, a.confllm)
    sys.path.insert(0, str(Path(a.pool) / 'code'))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'selection'))
    import torch
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    if a.device.startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)

    from dmtl_shard_eval import (TAU, apply_kernel, calibrate_kernel, density_ratio_weight,
                                 greedy_pool_coverage, load_molecules, prepare, score)
    from witness_weight_study import leader_labels
    from reference_field import expected_greedy

    cache, pool = Path(a.cache), Path(a.pool)
    molecules = load_molecules(cache, pool)
    train = prepare(cache, pool, set(a.train_shards), molecules, max_refs=a.max_refs, limit=0,
                    device=a.device, chunk_pairs=a.chunk_pairs, scratch=Path(a.scratch),
                    tag='train', probe=a.probe)
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(train))
    n_sc = min(a.molecules, len(train) // 2)
    scored = [train[i] for i in order[:n_sc]]
    fit = [train[i] for i in order[n_sc:]]
    say(f'{len(fit)} molecules fit everything, {len(scored)} are scored')

    kern = calibrate_kernel(fit, seed=a.seed)
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=.1, random_state=a.seed)
    clf.fit(np.vstack([m['X'] for m in fit]), np.concatenate([m['y'] for m in fit]))
    say(f'  kappa support {kern["support"]:.2f} A, candidate classifier fitted')

    dev = torch.device(a.device)

    def build(mols, tag):
        """Basin rows plus their true reference counts, for every molecule in ``mols``."""
        X, y, meta = [], [], []
        for m in mols:
            P = torch.as_tensor(m['P'], dtype=torch.float32, device=dev)
            D = torch.as_tensor(m['D'], dtype=torch.float32, device=dev)
            p = torch.as_tensor(clf.predict_proba(m['X'])[:, 1], dtype=torch.float32, device=dev)
            lab, nb = leader_labels(P, TAU)
            feat = dict(np.load(Path(a.cache) / 'feat' / f'{m["idx"]}.npz', allow_pickle=False))
            tab, size = basin_table(P, lab, nb, p, feat, m['n_heavy'])
            nearest = D.argmin(0)
            w_star = torch.zeros(m['n_pool'], device=dev).index_add_(
                0, nearest, torch.ones(m['n_ref'], device=dev))
            cnt = torch.zeros(nb, device=dev).index_add_(0, lab, w_star)
            X.append(tab)
            y.append(cnt.cpu().numpy())
            meta.append({'m': m, 'lab': lab.cpu().numpy(), 'nb': nb,
                         'size': size.cpu().numpy(), 'p': p.cpu().numpy()})
            del P, D, p, w_star
            torch.cuda.empty_cache()
        say(f'  {tag}: {sum(len(v) for v in y)} basins over {len(mols)} molecules')
        return X, y, meta

    say('building basin tables')
    Xf, yf, _ = build(fit, 'fit')
    Xs, ys, ms = build(scored, 'scored')

    reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=.06, random_state=a.seed)
    reg.fit(np.vstack(Xf), np.log1p(np.concatenate(yf)))
    null = HistGradientBoostingRegressor(max_iter=300, learning_rate=.06, random_state=a.seed)
    isize = BASIN_FEATURES.index('size')
    null.fit(np.vstack(Xf)[:, [isize]], np.log1p(np.concatenate(yf)))
    # Most basins hold no reference at all, and the oracle's weight is zero on every one of them.
    # Zeroing them may be most of what the oracle knows, and that is a classification question
    # rather than a count one -- a regressor's continuous prediction never reaches zero, so it
    # cannot express it however well it ranks.
    occ = HistGradientBoostingClassifier(max_iter=300, learning_rate=.06, random_state=a.seed)
    yocc = (np.concatenate(yf) >= 1).astype(int)
    occ.fit(np.vstack(Xf), yocc)
    say(f'  {1 - yocc.mean():.3f} of training basins hold no reference')
    from sklearn.metrics import roc_auc_score
    ys_occ = (np.concatenate(ys) >= 1).astype(int)
    say(f'  basin occupancy AUC {roc_auc_score(ys_occ, occ.predict_proba(np.vstack(Xs))[:, 1]):.3f}'
        f', {1 - ys_occ.mean():.3f} of scored basins empty')
    say('  scoring')

    # The oracle's weight is exactly zero on the 88.7% of basins that hold nothing, while every
    # estimator above is smooth and spends budget on all of them. Sparsifying is a different
    # operating point, not a better fit: zeroing an occupied basin loses its references outright,
    # so at AUC 0.8 the question is whether killing empty basins outweighs the false negatives.
    QUANT = (0.5, 0.7, 0.8, 0.9)
    BLEND = (0.25, 0.5, 0.75)
    arms = (['covselect', 'density_ratio', 'regressed', 'size_only', 'occupancy',
             'occupancy_x_ratio']
            + [f'ratio_top{int(q * 100)}' for q in QUANT]
            + [f'blend{int(b * 100)}' for b in BLEND]
            + ['oracle_binary', 'oracle_basin'])
    cov = {k: [] for k in arms}
    corr = {k: [] for k in ('density_ratio', 'regressed', 'size_only', 'occupancy')}
    for X, ytrue, mm in zip(Xs, ys, ms):
        m, lab, nb = mm['m'], mm['lab'], mm['nb']
        N, n = m['n_pool'], m['n_ref']
        B = max(1, min(2 * n, N))
        K = torch.as_tensor(apply_kernel(m['P'], kern), dtype=torch.float32, device=dev)
        P = torch.as_tensor(m['P'], dtype=torch.float32, device=dev)
        p = torch.as_tensor(mm['p'], dtype=torch.float32, device=dev)
        labt = torch.as_tensor(lab, dtype=torch.long, device=dev)
        size = np.maximum(mm['size'], 1.0)

        def run(w):
            w = torch.as_tensor(w, dtype=torch.float32, device=dev).clamp_min(0)
            w = w / max(float(w.mean()), 1e-9)
            sel, _ = expected_greedy(K, w, -torch.expm1(-(K @ w)), B, 0.0, 1.0)
            return score(m['D'], sel)['cov_r']

        pred = np.expm1(reg.predict(X)).clip(0)
        pnull = np.expm1(null.predict(X[:, [isize]])).clip(0)
        w_reg = (pred / size)[lab]
        w_null = (pnull / size)[lab]
        w_oracle = (ytrue / size)[lab]
        cov['covselect'].append(score(m['D'], greedy_pool_coverage(K, B))['cov_r'])
        cov['density_ratio'].append(run(density_ratio_weight(p, P).cpu().numpy()))
        cov['regressed'].append(run(w_reg))
        cov['size_only'].append(run(w_null))
        cov['oracle_basin'].append(run(w_oracle))
        # is knowing *whether* a basin is occupied enough, without knowing how many?
        cov['oracle_binary'].append(run(((ytrue >= 1).astype(float) / size)[lab]))
        pocc = occ.predict_proba(X)[:, 1]
        cov['occupancy'].append(run((pocc / size)[lab]))
        dr_np = density_ratio_weight(p, P).cpu().numpy()
        cov['occupancy_x_ratio'].append(run(dr_np * pocc[lab]))
        for q in QUANT:  # keep the ratio only where occupancy ranks in the top 1-q of basins
            keep = (pocc >= np.quantile(pocc, q)).astype(float)
            cov[f'ratio_top{int(q * 100)}'].append(run(dr_np * keep[lab]))
        rn = dr_np / max(dr_np.mean(), 1e-9)
        on = (pocc / size)[lab]; on = on / max(on.mean(), 1e-9)
        for b in BLEND:  # the two may carry partly independent error despite the product failing
            cov[f'blend{int(b * 100)}'].append(run(b * rn + (1 - b) * on))
        # basin-level agreement with the truth, the quantity the whole exercise is about
        dr = density_ratio_weight(p, P)
        drb = torch.zeros(nb, device=dev).index_add_(0, labt, dr).cpu().numpy()
        corr['density_ratio'].append(spearman(drb, ytrue))
        corr['regressed'].append(spearman(pred, ytrue))
        corr['size_only'].append(spearman(pnull, ytrue))
        corr['occupancy'].append(spearman(pocc, ytrue))
        del K, P, p, labt
        torch.cuda.empty_cache()

    base = np.array(cov['covselect'])
    out = {'n_fit': len(fit), 'n_scored': len(scored), 'features': BASIN_FEATURES, 'arms': {},
           'basin_spearman': {k: float(np.mean(v)) for k, v in corr.items()}}
    print(f'\n{"arm":<16s} {"COV-R":>8s} {"vs CovSelect":>18s} {"wins":>8s}')
    for k in arms:
        v = np.array(cov[k]); d = v - base
        se = float(d.std(ddof=1) / np.sqrt(len(d))) if k != 'covselect' else 0.0
        out['arms'][k] = {'cov_r': float(v.mean()), 'gain': float(d.mean()), 'se': se,
                          'wins': int((d > 0).sum()), 'n': len(d)}
        print(f'{k:<16s} {v.mean() * 100:8.2f} {d.mean() * 100:+12.2f} +/- {se * 100:4.2f} '
              f'{int((d > 0).sum()):5d}/{len(d)}')
    print(f'\n{"weighting":<16s} {"basin Spearman vs true count":>30s}')
    for k, v in sorted(corr.items(), key=lambda kv: -np.mean(kv[1])):
        print(f'{k:<16s} {np.mean(v):30.3f}')
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + '\n')
        say(f'wrote {a.out}')


if __name__ == '__main__':
    main()
