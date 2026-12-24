#!/usr/bin/env python
"""Tune the posterior selector for coverage recall, on held-out training molecules.

CovSelect and the posterior run the *same* greedy algorithm over the *same* kernel. Their gains are

    posterior   gain_c = sum_i w_i max(K_ic - cur_i, 0),   w = lambda / n_ref
    CovSelect   gain_c = sum_i      max(K_ic - cur_i, 0),   i.e. w = 1

so CovSelect is the posterior at a flat field, and a posterior that loses to it is one whose fitted
field is a worse witness weighting than uniform. That is the thing to fix, and it is a property of
how the field is regularised rather than of the model's form.

``a0`` is the regulariser: the Gamma field prior's shape, which controls how spiky the deconvolved
field is allowed to be. It was previously set by held-out *label* likelihood -- a criterion that
rewards fitting each candidate's label sharply, so it prefers less smoothing, while the selection
objective wants a field it can trust. Deconvolving a kernel with ~2 A support is exactly where
Richardson-Lucy-style spiky artifacts appear. This script tunes it, and two shrinkage knobs that
interpolate to CovSelect, against the metric actually being reported.

    temper   w ∝ (lambda / mean lambda) ** tau        tau = 0 is CovSelect, 1 the raw posterior
    blend    w ∝ (1 - alpha) + alpha * lambda / mean  alpha = 0 is CovSelect, 1 the raw posterior

Both nest CovSelect, so a tuned posterior cannot do worse than it on the tuning set; the question
this answers is whether any setting does better, which is a claim about the field carrying signal
beyond the pool's own density.

Protocol: the kernel and the classifier are fitted on one half of the training shards and every
knob is scored on the other half, so the field the knobs are tuned on is built from a classifier
that never saw those molecules' labels. The test shard is not touched.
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


def normalise(w):
    """Mean one, so the precision weight and the budget keep their meaning across weightings."""
    import torch
    m = float(w.mean())
    return torch.ones_like(w) if m <= 0 else w / m


def witness_weight(base, *, tau: float = 1.0, alpha: float = 1.0):
    """Temper by ``tau`` then blend with uniform by ``alpha``; both reach uniform at 0."""
    rel = normalise(base)
    if tau != 1.0:
        rel = rel.clamp_min(0) ** tau
    if alpha != 1.0:
        rel = (1.0 - alpha) + alpha * normalise(rel)
    return rel


# What the field is asked for and what the data identifies are not the same thing. Fitting
# K lambda = -log(1 - p) with a kernel of ~2 A support, over candidates packed far closer than
# that, leaves K with a large null space: the total mass and the convolved field eta = K lambda are
# pinned down, lambda's fine structure between neighbours is not. The selection objective reads
# lambda pointwise, which is exactly the unidentified part, so these weightings ask whether using an
# identified quantity instead does better.
# There is also a question of what the weight should *be*, which the measure theory answers. If the
# pool's points sample a density g and the references have density f, then
#
#     integral f c  =  E_{x~g}[ (f/g)(x) c(x) ]  ~  (1/N) sum_i (f/g)(x_i) c(x_i)
#
# so the witness weight that makes the greedy objective an unbiased estimate of expected reference
# coverage is the density RATIO f/g, not a density. Two pieces of it are identified: eta = K lambda
# estimates the local reference mass around a candidate (eta = -log(1 - p) is what the classifier
# fits), and the local pool mass is simply (K 1). Their ratio is a smoothed f/g.
#
# The limits are the sanity check. If the pool is already distributed like the references, g = f, so
# the ratio is constant and the selector reduces to CovSelect -- which says CovSelect is the right
# answer exactly when the generator's samples look like the reference set. Where the generator
# oversamples a basin, (K 1) outgrows eta there and the weight falls, so the budget stops being
# spent covering candidates that no reference needs. That is the signal CovSelect cannot use.
WEIGHTINGS = {
    'lambda': 'the posterior mean field, read pointwise (the current selector)',
    'eta': 'K lambda, the convolved field -- what the deconvolution actually identifies',
    'prob': 'the classifier score itself, the smoothest estimate of where references are',
    'ratio': 'eta / (K 1), the smoothed density ratio f/g -- CovSelect when the pool matches',
    'prob_ratio': 'the same ratio built straight from the score, with no deconvolution at all',
    'inv_density': '1 / (K 1) alone, the ratio with its reference half removed (an ablation)',
}


def base_weight(kind, lam, K, p):
    import torch
    if kind == 'lambda':
        return lam
    if kind == 'eta':
        return K @ lam
    if kind == 'prob':
        return p
    dens = K.sum(1).clamp_min(1e-6)                     # (K 1), the local pool mass
    if kind == 'inv_density':
        return 1.0 / dens
    if kind == 'ratio':
        return (K @ lam) / dens
    if kind == 'prob_ratio':
        return -torch.log1p(-p.clamp(max=1 - 1e-6)) / dens
    raise ValueError(kind)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=os.environ.get('ROT10_CACHE'))
    ap.add_argument('--pool', default=os.environ.get('ROT10_POOL'))
    ap.add_argument('--confllm', default=os.environ.get('CONFLLM_ROOT'))
    ap.add_argument('--train-shards', type=int, nargs='+', default=[57, 58])
    ap.add_argument('--max-refs', type=int, default=1000)
    ap.add_argument('--tune-molecules', type=int, default=48,
                    help='how many held-out molecules to score each configuration on')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--mem-frac', type=float, default=.10)
    ap.add_argument('--chunk-pairs', type=int, default=1 << 23)
    ap.add_argument('--scratch', default=os.environ.get('ROT10_SCRATCH', 'cache/rot10_eval'))
    ap.add_argument('--probe', type=int, default=400)
    ap.add_argument('--a0-grid', type=float, nargs='+',
                    default=[.03, .1, .3, 1.0, 3.0, 10.0, 30.0])
    ap.add_argument('--tau-grid', type=float, nargs='+', default=[0.0, .25, .5, .75, 1.0])
    ap.add_argument('--alpha-grid', type=float, nargs='+', default=[.25, .5, .75])
    ap.add_argument('--kernels', nargs='+', default=['calibrated'],
                    help="selection kernel: 'calibrated' (the fitted kappa), 'hard' (the metric's "
                         "own 0.75 A indicator), or 'sharpN' (kappa ** N)")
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

    from dmtl_shard_eval import (TAU, apply_kernel, calibrate_kernel, greedy_pool_coverage,
                                 load_molecules, prepare, score)
    from bayes.field import cavi_field
    from reference_field import expected_greedy

    cache, pool = Path(a.cache), Path(a.pool)
    scratch = Path(a.scratch)
    molecules = load_molecules(cache, pool)
    train = prepare(cache, pool, set(a.train_shards), molecules, max_refs=a.max_refs, limit=0,
                    device=a.device, chunk_pairs=a.chunk_pairs, scratch=scratch, tag='train',
                    probe=a.probe)

    # split the training shards: the kernel and classifier see FIT, every knob is scored on TUNE,
    # so the field a configuration is judged on comes from a classifier blind to those labels
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(train))
    n_tune = min(a.tune_molecules, len(train) // 2)
    tune = [train[i] for i in order[:n_tune]]
    fit = [train[i] for i in order[n_tune:]]
    say(f'{len(fit)} molecules fit the kernel and classifier, {len(tune)} score the knobs')

    kern = calibrate_kernel(fit, seed=a.seed)
    say(f'  kappa support {kern["support"]:.2f} A, base rate {kern["base_rate"]:.3f}')

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    Xf = np.vstack([m['X'] for m in fit])
    yf = np.concatenate([m['y'] for m in fit])
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=.1, random_state=a.seed)
    clf.fit(Xf, yf)
    Xt = np.vstack([m['X'] for m in tune])
    yt = np.concatenate([m['y'] for m in tune])
    say(f'  classifier on {len(yf)} candidates, held-out AUC '
        f'{roc_auc_score(yt, clf.predict_proba(Xt)[:, 1]):.3f}')

    dev = torch.device(a.device)
    # everything a configuration needs, built once. The INFERENCE kernel stays the calibrated kappa
    # -- that is what the field is defined against -- while the SELECTION kernel is a knob, because
    # the metric is a hard 0.75 A indicator and the fitted kappa carries weight out to 1.98 A, so a
    # soft objective pays for near misses that the metric scores as zero.
    say('building kernels and scores for the tuning molecules')
    items = []
    for m in tune:
        K = torch.as_tensor(apply_kernel(m['P'], kern), dtype=torch.float32, device=dev)
        p = torch.as_tensor(clf.predict_proba(m['X'])[:, 1], dtype=torch.float32, device=dev)
        Pt = torch.as_tensor(m['P'], dtype=torch.float32, device=dev)
        sel_K = {}
        for name in a.kernels:
            if name == 'calibrated':
                sel_K[name] = K
            elif name == 'hard':
                sel_K[name] = (Pt < TAU).to(K.dtype)
            elif name.startswith('sharp'):
                sel_K[name] = K.clamp_min(0) ** float(name[5:])
            else:
                raise SystemExit(f'unknown selection kernel {name}')
        items.append({'K': K, 'sel_K': sel_K, 'p': p, 'D': m['D'], 'n_ref': m['n_ref'],
                      'B': 2 * m['n_ref'], 'smi': m['smi']})
        del Pt

    # the reference point: CovSelect on exactly these molecules
    say('scoring CovSelect on the tuning molecules')
    bases = {}
    for name in a.kernels:
        bases[name] = np.array([score(it['D'], greedy_pool_coverage(it['sel_K'][name], it['B']))
                                ['cov_r'] for it in items])
        say(f'  CovSelect / {name:10s} COV-R {bases[name].mean() * 100:6.2f}')
    base = bases[a.kernels[0]]            # the reported reference point is the first kernel's

    def run(label, weights, extra, kname='calibrated'):
        cov = []
        for it, w in zip(items, weights):
            Ks = it['sel_K'][kname]
            q = -torch.expm1(-(Ks @ w))
            sel, _ = expected_greedy(Ks, w, q, it['B'], 0.0, 1.0)
            cov.append(score(it['D'], sel)['cov_r'])
        cov = np.array(cov)
        d = cov - base
        row = {'cov_r': float(cov.mean()), 'gain': float(d.mean()),
               'se': float(d.std(ddof=1) / np.sqrt(len(d))), 'wins': int((d > 0).sum()),
               'n': len(d), **extra}
        rows.append(row)
        say(f'  {label:<34s} COV-R {row["cov_r"] * 100:6.2f}  vs CovSelect '
            f'{row["gain"] * 100:+6.2f} +/- {row["se"] * 100:4.2f} pts, '
            f'wins {row["wins"]:2d}/{row["n"]}')
        return row

    rows = []
    # weightings that need no field at all, so they are free of a0
    for kname in a.kernels:
        for kind in ('prob', 'prob_ratio', 'inv_density'):
            for tau in a.tau_grid:
                if tau == 0:
                    continue
                ws = [witness_weight(base_weight(kind, None, it['K'], it['p']), tau=tau)
                      for it in items]
                run(f'{kname:10s} {kind:7s} temper {tau:.2f}', ws,
                    {'a0': None, 'weighting': kind, 'tau': tau, 'alpha': 1.0, 'kernel': kname},
                    kname=kname)
    # the field depends only on a0, so fit it once per a0 and reuse it across every weighting
    for a0 in a.a0_grid:
        fields, t0 = [], time.time()
        for it in items:
            f = cavi_field(K=it['K'].double(), obs=it['p'].double(), a0=a0,
                           e_inv_Lambda=0.0, n_candidates=int(it['K'].shape[0]), iters=60)
            fields.append(f.mean.float())
        for kname in a.kernels:
            for kind in ('lambda', 'eta', 'ratio'):
                for tau in a.tau_grid:
                    ws = [witness_weight(base_weight(kind, lam, it['K'], it['p']), tau=tau)
                          for it, lam in zip(items, fields)]
                    run(f'{kname:10s} {kind:7s} temper {tau:.2f} a0 {a0:g}', ws,
                        {'a0': a0, 'weighting': kind, 'tau': tau, 'alpha': 1.0, 'kernel': kname},
                        kname=kname)
                for alpha in a.alpha_grid:
                    ws = [witness_weight(base_weight(kind, lam, it['K'], it['p']), alpha=alpha)
                          for it, lam in zip(items, fields)]
                    run(f'{kname:10s} {kind:7s} blend  {alpha:.2f} a0 {a0:g}', ws,
                        {'a0': a0, 'weighting': kind, 'tau': 1.0, 'alpha': alpha,
                         'kernel': kname}, kname=kname)
        say(f'  (a0 {a0} took {time.time() - t0:.0f}s)')

    best = max(rows, key=lambda r: r['cov_r'])
    say(f'best: {best.get("kernel")} {best["weighting"]} a0 {best["a0"]} tau {best["tau"]} '
        f'alpha {best["alpha"]}, '
        f'COV-R {best["cov_r"] * 100:.2f} ({best["gain"] * 100:+.2f} +/- {best["se"] * 100:.2f} '
        f'vs CovSelect)')
    out = {'settings': {k: v for k, v in vars(a).items()
                        if k not in ('cache', 'pool', 'confllm', 'scratch', 'out')},
           'n_fit': len(fit), 'n_tune': len(tune), 'kernel_support': kern['support'],
           'covselect_cov_r': {k: float(v.mean()) for k, v in bases.items()},
           'grid': rows, 'best': best}
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + '\n')
        say(f'wrote {a.out}')


if __name__ == '__main__':
    main()
