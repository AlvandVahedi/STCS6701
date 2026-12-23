#!/usr/bin/env python
"""Set the field prior's concentration ``a0`` by held-out predictive likelihood of the labels.

``a0`` is the one knob that decides how much the field prior says, and it cannot be read off the
data directly: it appears in the field prior ``Gamma(a0, a0 N / Lambda)`` and again as the exponent
``-N a0`` in ``q(eps)``, so it trades the field's smoothness against how far the field is allowed to
move the count scale. The proposal sets it by held-out predictive likelihood rather than by hand,
which is what this module does.

The hold-out is over *candidates within a molecule*. A held-out candidate's label is removed from
both the allocation sums and the exposure term, so it is genuinely unobserved rather than observed
to be zero, and the fitted field is then scored by the Bernoulli likelihood it assigns that
candidate's label. This measures the thing ``a0`` controls -- whether mass placed at one candidate
explains its neighbours -- and it needs no reference count at all, so it can be run on molecules
whose count is latent.
"""
from __future__ import annotations

from dataclasses import dataclass, field as _field

import numpy as np
import torch

from .field import cavi_field

_EPS = 1e-9


@dataclass
class A0Selection:
    """Which ``a0`` won, and the whole curve behind the choice."""

    a0: float
    grid: list[float]
    mean_loglik: list[float]
    se: list[float]
    n_molecules: int
    n_held_out: int
    folds: int
    paired_se: list[float] = _field(default_factory=list)
    admissible: list[float] = _field(default_factory=list)
    coverage: list[float] = _field(default_factory=list)
    nominal: float = .9
    chosen_by: str = 'label likelihood'

    @property
    def best_loglik(self) -> float:
        return float(self.mean_loglik[int(np.argmax(self.mean_loglik))])

    @property
    def loglik_best_a0(self) -> float:
        """The a0 the label likelihood alone would pick, which need not be the chosen one."""
        return float(self.grid[int(np.argmax(self.mean_loglik))])

    def table(self) -> str:
        rows = ['      a0   held-out log lik   paired SE vs best   90% count coverage',
                '  ' + '-' * 70]
        for k, a in enumerate(self.grid):
            pse = f'{self.paired_se[k]:.5f}' if k < len(self.paired_se) else '   -  '
            cov = f'{self.coverage[k]:.3f}' if k < len(self.coverage) and not np.isnan(
                self.coverage[k]) else '  -  '
            flags = ''
            if a in self.admissible:
                flags += ' admissible'
            if a == self.a0:
                flags += '  <- chosen'
            rows.append(f'  {a:8.4f}   {self.mean_loglik[k]:+.5f}         {pse:>9s}'
                        f'              {cov:>6s}{flags}')
        rows.append(f'\n  chosen by: {self.chosen_by}')
        return '\n'.join(rows)


def holdout_label_loglik(K: torch.Tensor, obs: torch.Tensor, *, a0: float,
                         e_inv_Lambda: float = 0.0, n_candidates: int | None = None,
                         folds: int = 4, iters: int = 60, seed: int = 0,
                         **cavi_kwargs) -> tuple[float, int]:
    """Mean Bernoulli log likelihood of held-out candidate labels, over ``folds`` rotations.

    Returns ``(total log likelihood, number of held-out labels)`` so a caller can pool molecules of
    different pool sizes without weighting small pools too heavily.
    """
    N = K.shape[0]
    if folds < 2:
        raise ValueError('need at least 2 folds to hold anything out')
    rng = np.random.default_rng(seed)
    assign = torch.as_tensor(rng.permutation(N) % folds, device=K.device)
    obs = obs.to(K.dtype).clamp(0, 1)
    total, counted = 0.0, 0
    for f in range(folds):
        held = assign == f
        if not bool(held.any()) or bool(held.all()):
            continue
        post = cavi_field(K, obs, a0=a0, e_inv_Lambda=e_inv_Lambda, n_candidates=n_candidates,
                          iters=iters, row_mask=(~held).to(K.dtype), track_elbo=False,
                          **cavi_kwargs)
        q = post.coverage_probability(K)[held].clamp(_EPS, 1 - _EPS)
        y = obs[held]
        total += float((y * torch.log(q) + (1 - y) * torch.log1p(-q)).sum())
        counted += int(held.sum())
    return total, counted


def tune_a0(pools: list[tuple], *, grid=None, folds: int = 4, iters: int = 60, seed: int = 0,
            e_inv_Lambda: float = 1.0, verbose: bool = False, **cavi_kwargs) -> A0Selection:
    """Pick ``a0`` by pooled held-out label likelihood across molecules.

    ``pools`` holds the *training* molecules -- the ones the classifier and kernel were fitted on,
    never the test set -- as ``(K, obs)`` or ``(K, obs, e_inv_Lambda)``. The per-molecule form is
    the one to use: the prior whose concentration is under test is
    ``Gamma(a0, a0 N E[1/Lambda])``, so ``a0`` enters through the rate as well as the shape, and
    scoring it against a flat prior would compare the wrong family. Taking ``E[1/Lambda]`` from the
    count prior alone, ``(r / (r - 1)) / mu``, keeps the tuning independent of any recorded count.
    """
    if grid is None:
        grid = [.01, .03, .1, .3, .5, 1.0, 2.0, 5.0]
    grid = [float(a) for a in grid]
    per_molecule: list[list[float]] = []
    held_total = 0
    for a0 in grid:
        scores = []
        held_total = 0
        for pool in pools:
            K, obs = pool[0], pool[1]
            inv = float(pool[2]) if len(pool) > 2 else e_inv_Lambda
            ll, k = holdout_label_loglik(K, obs, a0=a0, e_inv_Lambda=inv,
                                         folds=folds, iters=iters, seed=seed, **cavi_kwargs)
            if k:
                scores.append(ll / k)                   # per-label, so big pools do not dominate
                held_total += k
        per_molecule.append(scores)
        if verbose:
            print(f'  a0 {a0:7.3f}   held-out log lik per label {np.mean(scores):+.5f}', flush=True)
    means = [float(np.mean(s)) for s in per_molecule]
    ses = [float(np.std(s, ddof=1) / np.sqrt(len(s))) if len(s) > 1 else 0.0 for s in per_molecule]
    best = int(np.argmax(means))
    # paired SE of the difference against the winner: molecule-to-molecule variation is shared
    # across the grid, so the unpaired SE above badly overstates how uncertain a comparison is
    paired = []
    for k in range(len(grid)):
        d = np.asarray(per_molecule[k]) - np.asarray(per_molecule[best])
        paired.append(float(np.std(d, ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0)
    return A0Selection(a0=grid[best], grid=grid, mean_loglik=means, se=ses,
                       n_molecules=len(pools), n_held_out=held_total, folds=folds,
                       paired_se=paired)


def count_interval_coverage(molecules, *, a0: float, r: float, nominal: float = .9,
                            draws: int = 4000, iters: int = 50, outer: int = 8, seed: int = 0,
                            count_prior_strength: float | None = None) -> tuple[float, float]:
    """Empirical coverage of the central ``nominal`` interval for ``n``, with ``n`` never used.

    ``molecules`` is a sequence of ``(K, obs, mu, n)``. The count is inferred as if latent and only
    then compared against the recorded ``n``, so this measures the posterior a test molecule would
    get. ``count_prior_strength`` is ``m0 = N_eff a0``, the pseudo-observations of ``Lambda`` the
    field prior contributes; ``None`` leaves it at the model's own ``N a0``.
    Returns ``(coverage, median relative error of E_q[n])``.
    """
    from .joint import infer_molecule                                           # noqa: PLC0415
    lo_q, hi_q = (1.0 - nominal) / 2.0, 1.0 - (1.0 - nominal) / 2.0
    hit, rel = [], []
    for k, (K, obs, mu, n) in enumerate(molecules):
        post = infer_molecule(K, obs, mu=float(mu), r=r, a0=a0, n_observed=None,
                              iters=iters, outer=outer, track_elbo=False,
                              count_prior_strength=count_prior_strength)
        lo, hi = post.count_interval(lo_q, hi_q, draws=draws, seed=seed + k)
        hit.append(lo <= n <= hi)
        rel.append(abs(post.e_count - n) / max(float(n), 1.0))
    return float(np.mean(hit)), float(np.median(rel))


def tune_count_scale(molecules, *, a0: float, r: float, strengths=None, nominal: float = .9,
                     iters: int = 50, seed: int = 0, verbose: bool = False) -> dict:
    """Pick the count block's prior strength ``m0 = N_eff a0`` by held-out interval coverage.

    Scored on molecules whose ``n`` is recorded, but with ``n`` withheld from inference, so this is
    a genuine held-out calibration rather than a fit. An absolute strength is used rather than a
    fraction of the pool so that one calibration transfers across pools of very different sizes;
    see ``joint.infer_molecule`` for why ``N a0`` itself is the wrong scale. Selection minimises
    distance to nominal coverage and breaks ties on the median relative error of E_q[n].
    """
    if strengths is None:
        strengths = [.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    rows = []
    for m0 in strengths:
        cov, rel = count_interval_coverage(molecules, a0=a0, r=r, nominal=nominal, iters=iters,
                                           seed=seed, count_prior_strength=m0)
        rows.append({'strength': float(m0), 'coverage': cov, 'median_rel_err': rel})
        if verbose:
            print(f'  m0 {m0:7.2f}   coverage {cov:.3f}   median rel err {rel:.3f}', flush=True)
    best = min(rows, key=lambda d: (abs(d['coverage'] - nominal), d['median_rel_err']))
    return {'strength': best['strength'], 'coverage': best['coverage'],
            'median_rel_err': best['median_rel_err'], 'curve': rows, 'nominal': nominal}


def calibrate_prior(pools, molecules, *, r: float, grid=None, strengths=None, folds: int = 4,
                    iters: int = 60, nominal: float = .9, max_loglik_drop: float = .1,
                    seed: int = 0, verbose: bool = False, **cavi_kwargs) -> dict:
    """Calibrate the field prior: one held-out criterion per knob, each able to see its own.

    ``a0`` sets how concentrated each candidate's mass prior is. ``m0 = N_eff a0`` sets how many
    pseudo-observations of ``Lambda`` that prior hands ``q(eps)``. Written exactly as specified the
    model ties them together at ``m0 = N a0``, and that is where the count block goes wrong: the
    prior strength then grows with the pool, so the same ``a0`` that calibrates on a 120-candidate
    simulation drives interval coverage to 0% on a real 10x pool, with ``q(eps)`` doing nothing but
    repeating ``mu``. Freeing ``m0`` is what lets each criterion identify its own knob:

      stage 1  ``a0`` by held-out predictive likelihood of the labels. This identifies the field's
               smoothing, and it rules out the degenerate end by whole nats rather than hundredths.
      stage 2  ``m0`` by held-out coverage of the interval for ``n``, on molecules whose count is
               recorded but withheld from inference, with ``a0`` fixed at stage 1's choice.

    ``max_loglik_drop`` is reported rather than used to override stage 1: with ``m0`` free there is
    no longer a conflict for it to resolve, and it stands as the guard that caught the degenerate
    small-``a0`` end. Neither stage sees the test set.

    ``pools`` are ``(K, obs[, e_inv_Lambda])`` and ``molecules`` are ``(K, obs, mu, n)``; they may
    be the same molecules.
    """
    sel = tune_a0(pools, grid=grid, folds=folds, iters=iters, seed=seed, verbose=verbose,
                  **cavi_kwargs)
    best = int(np.argmax(sel.mean_loglik))
    admissible = [a for k, a in enumerate(sel.grid)
                  if sel.mean_loglik[k] >= sel.mean_loglik[best] - max_loglik_drop]
    if verbose:
        print(f'  stage 1: a0 = {sel.a0} by label likelihood; within {max_loglik_drop} nats: '
              f'{admissible}', flush=True)
    scale = tune_count_scale(molecules, a0=sel.a0, r=r, strengths=strengths, nominal=nominal,
                             iters=iters, seed=seed, verbose=verbose)
    sel.admissible = [float(x) for x in admissible]
    sel.coverage = [scale['coverage'] if a == sel.a0 else float('nan') for a in sel.grid]
    sel.nominal = nominal
    sel.chosen_by = (f'label likelihood (stage 1); count prior strength m0 = {scale["strength"]} '
                     f'from held-out interval coverage (stage 2)')
    return {'a0': sel.a0, 'count_prior_strength': scale['strength'],
            'count_coverage': scale['coverage'], 'count_median_rel_err': scale['median_rel_err'],
            'label_selection': sel, 'count_scale': scale}
