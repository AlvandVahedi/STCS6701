#!/usr/bin/env python
"""Recovery and calibration study on data drawn from the model's own generative process.

On GEOM the field is never observed, so a known ground truth has to be simulated. Four arms:

1. ``field_recovery``     -- does the posterior get closer to the truth as the pool grows?
2. ``signal_degradation`` -- does the posterior pull away from the Richardson-Lucy point estimate
                             as the per-candidate measurement degrades? Both selectors are scored by
                             the expected recall of their returned ensemble under the *true* field,
                             which is the quantity the benchmark's recall estimates.
3. ``count_calibration``  -- does the 90% interval for the reference count cover 90% of the time,
                             with the count never shown to the selector?
4. ``misspecification``   -- what happens when the references come from an intensity the inference
                             kernel cannot represent (labels drawn through a narrower kernel).

    python -m bayes.synthetic_study --out study.json

Defaults are sized to finish in about a minute on CPU.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from .calibrate import calibrate_prior, count_interval_coverage
from .count import fit_count_model
from .field import cavi_field
from .generative import simulate_molecule, simulate_pool, triangular_kernel
from .joint import infer_molecule, select_ensemble

DT = torch.float64


def _rl(K: torch.Tensor, p: torch.Tensor, iters: int = 2000) -> torch.Tensor:
    """Unconstrained Richardson-Lucy, the point estimate this model generalises."""
    eta = -torch.log1p(-p.clamp(max=1 - 1e-12))
    lam = torch.full((K.shape[0],), .01, dtype=K.dtype, device=K.device)
    colsum = K.sum(0).clamp_min(1e-12)
    for _ in range(iters):
        lam = lam * (K @ (eta / (K @ lam).clamp_min(1e-12))) / colsum
    return lam


def _true_expected_recall(K: torch.Tensor, lam_true: torch.Tensor, sel: list[int]) -> float:
    """sum_j lambda_j max_{s in S} kappa(d(s, j)) / sum_j lambda_j, under the true field."""
    if not len(sel):
        return 0.0
    best = K[:, torch.as_tensor(sel, device=K.device)].max(1).values
    return float((lam_true * best).sum() / lam_true.sum().clamp_min(1e-12))


def field_recovery(rng, *, pool_sizes, molecules, beta, r, a0, iters) -> dict:
    out = {}
    for N in pool_sizes:
        cov_rmse, mass_err = [], []
        for _ in range(molecules):
            x = np.array([1.0, float(rng.normal(scale=.5))])
            m = simulate_molecule(rng, x=x, beta=beta, r=r, a0=a0, n_candidates=N, dtype=DT)
            post = infer_molecule(m.K, m.p_hat, mu=m.mu, r=r, a0=a0, n_observed=m.n, iters=iters)
            truth = -torch.expm1(-(m.K @ m.lam))
            cov_rmse.append(float((post.field.coverage_probability(m.K) - truth).pow(2).mean().sqrt()))
            mass_err.append(abs(post.field.total_mass - float(m.lam.sum())) / float(m.lam.sum()))
        out[str(N)] = {'coverage_rmse_mean': float(np.mean(cov_rmse)),
                       'coverage_rmse_median': float(np.median(cov_rmse)),
                       'total_mass_rel_err_median': float(np.median(mass_err)),
                       'molecules': molecules}
    return out


def signal_degradation(rng, *, signals, molecules, beta, r, a0, n_candidates, iters) -> dict:
    out = {}
    for s in signals:
        post_rec, rl_rec, post_rmse, rl_rmse = [], [], [], []
        for _ in range(molecules):
            x = np.array([1.0, float(rng.normal(scale=.5))])
            m = simulate_molecule(rng, x=x, beta=beta, r=r, a0=a0, n_candidates=n_candidates,
                                  signal=s, dtype=DT)
            truth = -torch.expm1(-(m.K @ m.lam))
            post = infer_molecule(m.K, m.p_hat, mu=m.mu, r=r, a0=a0, n_observed=m.n, iters=iters)
            lam_rl = _rl(m.K, m.p_hat)
            B = max(1, min(2 * max(m.n, 1), n_candidates))
            sel_post, _ = select_ensemble(m.K, post, budget=B)
            q_rl = -torch.expm1(-(m.K @ lam_rl))
            from reference_field import expected_greedy                       # noqa: PLC0415
            sel_rl, _ = expected_greedy(m.K, lam_rl, q_rl, B, 0.0, max(float(lam_rl.sum()), 1e-6))
            post_rec.append(_true_expected_recall(m.K, m.lam, sel_post))
            rl_rec.append(_true_expected_recall(m.K, m.lam, sel_rl))
            post_rmse.append(float((post.field.coverage_probability(m.K) - truth).pow(2).mean().sqrt()))
            rl_rmse.append(float((q_rl - truth).pow(2).mean().sqrt()))
        out[str(s)] = {
            'posterior_true_expected_recall': float(np.mean(post_rec)),
            'richardson_lucy_true_expected_recall': float(np.mean(rl_rec)),
            'recall_gain_points': float(100 * (np.mean(post_rec) - np.mean(rl_rec))),
            'posterior_coverage_rmse': float(np.mean(post_rmse)),
            'richardson_lucy_coverage_rmse': float(np.mean(rl_rmse)),
            'molecules': molecules,
        }
    return out


def count_calibration(rng, *, molecules, beta, r, a0, n_candidates, iters, draws) -> dict:
    """Calibrate the prior on one half, then check interval coverage on the held-out half.

    Both knobs are set by the held-out criteria in ``calibrate.py`` -- never on the evaluation half
    -- and the uncalibrated default is scored alongside so the gain is visible.
    """
    xs, ns, mols = [], [], []
    for _ in range(molecules):
        x = np.concatenate([[1.0], rng.normal(scale=.5, size=len(beta) - 1)])
        m = simulate_molecule(rng, x=x, beta=beta, r=r, a0=a0, n_candidates=n_candidates, dtype=DT)
        xs.append(x)
        ns.append(m.n)
        mols.append(m)
    xs, ns = np.asarray(xs), np.asarray(ns)
    cut = molecules // 2
    model = fit_count_model(xs[:cut], ns[:cut], steps=1500)
    lo, hi = model.predictive_interval(xs[cut:], .05, .95, draws=draws, seed=0)
    prior_cov = float(((ns[cut:] >= lo) & (ns[cut:] <= hi)).mean())

    mu_fit = model.mu(xs[:cut])
    inv0 = model.r / (model.r - 1) if model.r > 1 else 1.0
    pools = [(m.K, m.p_hat, inv0 / float(mu_fit[k])) for k, m in enumerate(mols[:cut])]
    fit_mols = [(m.K, m.p_hat, float(mu_fit[k]), m.n) for k, m in enumerate(mols[:cut])]
    cal = calibrate_prior(pools, fit_mols, r=model.r, grid=[.01, .03, .1, .3, 1.0, 3.0],
                          strengths=[.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0], folds=4, iters=iters)

    mu_held = model.mu(xs[cut:])
    held = [(m.K, m.p_hat, float(mu_held[k]), m.n) for k, m in enumerate(mols[cut:])]
    tuned_cov, tuned_err = count_interval_coverage(
        held, a0=cal['a0'], r=model.r, iters=iters, draws=draws,
        count_prior_strength=cal['count_prior_strength'])
    base_cov, base_err = count_interval_coverage(held, a0=1.0, r=model.r, iters=iters, draws=draws)

    inferred = []
    for k, m in enumerate(mols[cut:]):
        post = infer_molecule(m.K, m.p_hat, mu=float(mu_held[k]), r=model.r, a0=cal['a0'],
                              n_observed=None, iters=iters,
                              count_prior_strength=cal['count_prior_strength'])
        inferred.append(post.e_count)
    return {
        'fitted_beta': model.beta.tolist(), 'true_beta': list(map(float, beta)),
        'fitted_r': model.r, 'true_r': float(r),
        'train_molecules': cut, 'held_out_molecules': molecules - cut,
        'calibrated_a0': cal['a0'], 'calibrated_count_prior_strength': cal['count_prior_strength'],
        'count_strength_curve': cal['count_scale']['curve'],
        'label_likelihood_curve': dict(zip(map(str, cal['label_selection'].grid),
                                           cal['label_selection'].mean_loglik)),
        'label_likelihood_best_a0': cal['label_selection'].loglik_best_a0,
        'regression_only_90pct_interval_coverage': prior_cov,
        'uncalibrated_90pct_interval_coverage': base_cov,
        'uncalibrated_median_rel_err': base_err,
        'calibrated_90pct_interval_coverage': tuned_cov,
        'calibrated_median_rel_err': tuned_err,
        'median_inferred_count': float(np.median(inferred)),
        'median_true_count': float(np.median(ns[cut:])),
    }


def misspecification(rng, *, molecules, beta, r, a0, n_candidates, iters, true_cutoff) -> dict:
    """Labels drawn through a narrower kernel than inference assumes, so kappa cannot represent it."""
    cov_rmse, mass_err = [], []
    for _ in range(molecules):
        x = np.array([1.0, float(rng.normal(scale=.5))])
        mu = float(np.exp(x @ np.asarray(beta)))
        eps = float(rng.gamma(r, 1.0 / r))
        Lambda = mu * eps
        n = int(rng.poisson(Lambda))
        K_fit, pos = simulate_pool(rng, n_candidates, cutoff=1.0, dtype=DT)
        D = torch.cdist(pos, pos)
        K_true = triangular_kernel(D, cutoff=true_cutoff)
        lam = torch.as_tensor(rng.gamma(a0, Lambda / (a0 * n_candidates), size=n_candidates),
                              dtype=DT)
        truth = -torch.expm1(-(K_true @ lam))                      # generated through the narrow one
        post = infer_molecule(K_fit, truth, mu=mu, r=r, a0=a0, n_observed=n, iters=iters)
        cov_rmse.append(float((post.field.coverage_probability(K_fit) - truth).pow(2).mean().sqrt()))
        mass_err.append(abs(post.field.total_mass - float(lam.sum())) / max(float(lam.sum()), 1e-9))
    return {'inference_kernel_cutoff': 1.0, 'generating_kernel_cutoff': true_cutoff,
            'coverage_rmse_mean': float(np.mean(cov_rmse)),
            'total_mass_rel_err_median': float(np.median(mass_err)),
            'molecules': molecules}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=None, help='write the results here as JSON')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--molecules', type=int, default=12, help='molecules per arm cell')
    ap.add_argument('--pool-sizes', type=int, nargs='+', default=[60, 120, 240])
    ap.add_argument('--signals', type=float, nargs='+', default=[1.0, .6, .3, .1])
    ap.add_argument('--calibration-molecules', type=int, default=120)
    ap.add_argument('--n-candidates', type=int, default=120)
    ap.add_argument('--iters', type=int, default=60, help='CAVI iterations per field fit')
    ap.add_argument('--draws', type=int, default=4000, help='draws for the count intervals')
    ap.add_argument('--a0', type=float, default=1.0)
    ap.add_argument('--r', type=float, default=3.0)
    ap.add_argument('--mean-count', type=float, default=30.0)
    ap.add_argument('--misspec-cutoff', type=float, default=.5)
    a = ap.parse_args()

    beta = np.array([np.log(a.mean_count), .7])
    started = time.time()
    rng = np.random.default_rng(a.seed)
    result = {'settings': vars(a), 'true_beta': beta.tolist()}

    print('[1/4] field recovery against pool size', flush=True)
    result['field_recovery'] = field_recovery(rng, pool_sizes=a.pool_sizes,
                                              molecules=a.molecules, beta=beta, r=a.r, a0=a.a0,
                                              iters=a.iters)
    print('[2/4] posterior vs Richardson-Lucy as the score degrades', flush=True)
    result['signal_degradation'] = signal_degradation(rng, signals=a.signals,
                                                      molecules=a.molecules, beta=beta, r=a.r,
                                                      a0=a.a0, n_candidates=a.n_candidates,
                                                      iters=a.iters)
    print('[3/4] count calibration with the count held out', flush=True)
    result['count_calibration'] = count_calibration(rng, molecules=a.calibration_molecules,
                                                    beta=beta, r=a.r, a0=a.a0,
                                                    n_candidates=a.n_candidates, iters=a.iters,
                                                    draws=a.draws)
    print('[4/4] misspecified kernel', flush=True)
    result['misspecification'] = misspecification(rng, molecules=a.molecules, beta=beta, r=a.r,
                                                  a0=a.a0, n_candidates=a.n_candidates,
                                                  iters=a.iters, true_cutoff=a.misspec_cutoff)
    result['elapsed_seconds'] = round(time.time() - started, 1)

    print(json.dumps(result, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=2) + '\n')
        print(f'wrote {a.out}', flush=True)


if __name__ == '__main__':
    main()
