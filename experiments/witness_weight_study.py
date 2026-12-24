#!/usr/bin/env python
"""Why the posterior lost to CovSelect, and what fixed it.

CovSelect and the posterior run the *same* greedy over the *same* kernel. Their marginal gains are

    posterior   gain_c = sum_i w_i max(K_ic - cur_i, 0),   w = lambda / n_ref
    CovSelect   gain_c = sum_i      max(K_ic - cur_i, 0),   i.e. w = 1

so CovSelect is the posterior at a flat field, the two differ only in how witnesses are weighted,
and a posterior that loses to CovSelect is one whose weighting is worse than uniform. This script
is the evidence chain for what was wrong with it, in four parts, all on training-shard molecules
with the kernel and classifier fitted on the molecules it does *not* score.

1. CEILINGS -- is reweighting even the right lever? A perfect field read pointwise is worth about
   +10 over CovSelect, and greedy on the true reference indicator reaches the whole pool ceiling at
   B = 2n, so CovSelect leaves ten points on the table and the objective's form is not the problem.

2. RESOLUTION -- does the weight have to name individual conformers? No. Weighting each candidate by
   (references in its 0.75 A basin) / (basin size) keeps essentially all of the gain, so a weighting
   that resolves basins but not conformers is enough. This matters because the pointwise oracle is
   one-hot inside a basin, and which of fifteen near-identical conformers is closest to a reference
   is close to a coin flip -- no feature predicts it, and per-candidate rank correlation against it
   is ~0.0 for every estimator, which is a property of the target, not a verdict on the estimators.

3. THE FIX -- the weight is a density ratio, and its two halves must share a radius. The right
   weight is f/g (see ``dmtl_shard_eval.density_ratio_weight``); -log(1 - p) gives the local
   reference mass at 0.75 A, the ball's candidate count gives the local pool mass, and dividing them
   at the *same* radius is what makes the ratio meaningful. Sweeping that radius puts the optimum
   exactly at the metric's own 0.75 A threshold.

4. ABLATIONS -- what each ingredient is worth: the deconvolved field in the numerator instead of the
   score, tempering, basin aggregation, and the hard indicator as the selection kernel.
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


def leader_labels(P, thresh):
    """Greedy leader clustering at ``thresh``, returning each candidate's basin id and the count."""
    import torch
    n = P.shape[0]
    lab = torch.full((n,), -1, dtype=torch.long, device=P.device)
    k = 0
    for i in range(n):
        if lab[i] >= 0:
            continue
        lab[torch.where((P[i] < thresh) & (lab < 0))[0]] = k
        k += 1
    return lab, k


def greedy_reference_coverage(R, B):
    """Greedy max-coverage on the true reference indicator: the best any selector could do."""
    import torch
    covered = torch.zeros(R.shape[1], dtype=torch.bool, device=R.device)
    taken = torch.zeros(R.shape[0], dtype=torch.bool, device=R.device)
    sel = []
    for _ in range(min(B, R.shape[0])):
        gain = (R & ~covered.unsqueeze(0)).sum(1).masked_fill(taken, -1)
        j = int(torch.argmax(gain))
        if int(gain[j]) <= 0:
            break
        sel.append(j)
        taken[j] = True
        covered |= R[j]
    if len(sel) < min(B, R.shape[0]):
        sel += [int(i) for i in torch.nonzero(~taken, as_tuple=True)[0][:B - len(sel)].tolist()]
    return sel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=os.environ.get('ROT10_CACHE'))
    ap.add_argument('--pool', default=os.environ.get('ROT10_POOL'))
    ap.add_argument('--confllm', default=os.environ.get('CONFLLM_ROOT'))
    ap.add_argument('--train-shards', type=int, nargs='+', default=[57, 58])
    ap.add_argument('--max-refs', type=int, default=1000)
    ap.add_argument('--molecules', type=int, default=24)
    ap.add_argument('--radii', type=float, nargs='+', default=[.4, .5, .6, .75, .9, 1.0, 1.25])
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--mem-frac', type=float, default=.10)
    ap.add_argument('--chunk-pairs', type=int, default=1 << 23)
    ap.add_argument('--scratch', default=os.environ.get('ROT10_SCRATCH', 'cache/rot10_eval'))
    ap.add_argument('--probe', type=int, default=400)
    ap.add_argument('--a0', type=float, default=1.0)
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
    from bayes.field import cavi_field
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
    say(f'{len(fit)} molecules fit the kernel and classifier, {len(scored)} are scored')

    kern = calibrate_kernel(fit, seed=a.seed)
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=.1, random_state=a.seed)
    clf.fit(np.vstack([m['X'] for m in fit]), np.concatenate([m['y'] for m in fit]))
    auc = roc_auc_score(np.concatenate([m['y'] for m in scored]),
                        clf.predict_proba(np.vstack([m['X'] for m in scored]))[:, 1])
    say(f'  kappa support {kern["support"]:.2f} A, held-out classifier AUC {auc:.3f}')

    dev = torch.device(a.device)
    arms = ['covselect', 'covselect_hard', 'oracle_refs', 'oracle_pointwise', 'oracle_basin',
            'ceiling', 'field_pointwise', 'eta_over_ball', 'ratio_hard_kernel']
    arms += [f'ratio_r{r:g}' for r in a.radii]
    cov = {k: [] for k in arms}
    corr_point, corr_basin, nbasin = [], [], []

    for m in scored:
        N, n = m['n_pool'], m['n_ref']
        B = max(1, min(2 * n, N))
        K = torch.as_tensor(apply_kernel(m['P'], kern), dtype=torch.float32, device=dev)
        Pt = torch.as_tensor(m['P'], dtype=torch.float32, device=dev)
        D = torch.as_tensor(m['D'], dtype=torch.float32, device=dev)
        Kh = (Pt < TAU).to(K.dtype)
        p = torch.as_tensor(clf.predict_proba(m['X'])[:, 1], dtype=torch.float32, device=dev)
        lam = cavi_field(K=K.double(), obs=p.double(), a0=a.a0, e_inv_Lambda=0.0,
                         n_candidates=N, iters=60).mean.float()

        def run(w, Ks=K):
            w = w.clamp_min(0)
            w = w / max(float(w.mean()), 1e-9)
            sel, _ = expected_greedy(Ks, w, -torch.expm1(-(Ks @ w)), B, 0.0, 1.0)
            return score(m['D'], sel)['cov_r']

        # 1. ceilings
        cov['covselect'].append(score(m['D'], greedy_pool_coverage(K, B))['cov_r'])
        cov['covselect_hard'].append(score(m['D'], greedy_pool_coverage(Kh, B))['cov_r'])
        cov['oracle_refs'].append(score(m['D'], greedy_reference_coverage(D < TAU, B))['cov_r'])
        cov['ceiling'].append(score(m['D'], list(range(N)))['cov_r'])

        # 2. resolution: the pointwise oracle, and the same thing at basin resolution
        nearest = D.argmin(0)
        w_star = torch.zeros(N, device=dev).index_add_(0, nearest, torch.ones(n, device=dev))
        lab, nb = leader_labels(Pt, TAU)
        nbasin.append(nb / N)
        bt = torch.zeros(nb, device=dev).index_add_(0, lab, w_star)
        bs = torch.zeros(nb, device=dev).index_add_(0, lab, torch.ones(N, device=dev))
        w_basin = (bt / bs.clamp_min(1))[lab]
        cov['oracle_pointwise'].append(run(w_star))
        cov['oracle_basin'].append(run(w_basin))

        # 3. the fix, and the radius it needs
        for r in a.radii:
            cov[f'ratio_r{r:g}'].append(run(density_ratio_weight(p, Pt, radius=r)))

        # 4. ablations
        cov['field_pointwise'].append(run(lam))
        ball = Kh.sum(1).clamp_min(1.0)
        cov['eta_over_ball'].append(run((K @ lam) / ball))
        cov['ratio_hard_kernel'].append(run(density_ratio_weight(p, Pt), Ks=Kh))

        w_hat = density_ratio_weight(p, Pt)
        corr_point.append(spearman(w_hat.cpu().numpy(), w_star.cpu().numpy()))
        vb = torch.zeros(nb, device=dev).index_add_(0, lab, w_hat)
        corr_basin.append(spearman(vb.cpu().numpy(), bt.cpu().numpy()))
        del K, Pt, D, Kh, p, lam
        torch.cuda.empty_cache()

    base = np.array(cov['covselect'])
    out = {'n_fit': len(fit), 'n_scored': len(scored), 'kernel_support': kern['support'],
           'classifier_auc': float(auc), 'basin_fraction': float(np.mean(nbasin)),
           'spearman_pointwise': float(np.mean(corr_point)),
           'spearman_basin': float(np.mean(corr_basin)), 'arms': {}}
    say(f'0.75 A basins are {np.mean(nbasin) * 100:.1f}% of the pool; the density-ratio weight has '
        f'rank correlation {np.mean(corr_point):.3f} with the pointwise oracle and '
        f'{np.mean(corr_basin):.3f} with it at basin level')
    print(f'\n{"arm":<22s} {"COV-R":>8s} {"vs CovSelect":>18s} {"wins":>8s}')
    for k in arms:
        v = np.array(cov[k]); d = v - base
        se = float(d.std(ddof=1) / np.sqrt(len(d))) if k != 'covselect' else 0.0
        out['arms'][k] = {'cov_r': float(v.mean()), 'gain': float(d.mean()), 'se': se,
                          'wins': int((d > 0).sum()), 'n': len(d)}
        print(f'{k:<22s} {v.mean() * 100:8.2f} {d.mean() * 100:+12.2f} +/- {se * 100:4.2f} '
              f'{int((d > 0).sum()):5d}/{len(d)}')
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + '\n')
        say(f'wrote {a.out}')


if __name__ == '__main__':
    main()
