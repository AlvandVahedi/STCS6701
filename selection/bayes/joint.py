#!/usr/bin/env python
"""Joint inference for one molecule, and the decision rule the posterior implies.

The field block and the count block are each closed form given the other, so inference alternates
them: the field is fitted given ``E[1/Lambda]``, then ``q(eps)`` is refreshed given the field's total
mass, until both settle. On a training molecule the count is observed and anchors ``eps``; on a test
molecule it is latent, and ``E_q[n] = mu E_q[eps]`` is the budget the selector is then given, which
is the point of the exercise: nothing outside supplies the count.

The coverage objective is linear in ``lambda``, so averaging the posterior and plugging in the
posterior mean give the same ensemble. What the posterior adds is the inferred budget, and the
risk-sensitive variant below, which maximises coverage of a lower credible bound of the field
instead of its mean and so declines to spend budget on mass the data has not pinned down.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference_field import expected_greedy                                    # noqa: E402

from .count import eps_posterior, expected_count                              # noqa: E402
from .field import FieldPosterior, cavi_field                                 # noqa: E402
from .gig import GIG                                                          # noqa: E402


@dataclass
class MoleculePosterior:
    """What inference leaves behind for one molecule."""

    field: FieldPosterior
    eps: GIG
    mu: float
    e_count: float                      # E_q[n], the inferred reference count
    e_inv_Lambda: float
    outer_iters: int
    converged: bool

    @property
    def budget(self) -> int:
        """B = 2 E_q[n], at least 1."""
        return max(1, int(round(2.0 * self.e_count)))

    def count_interval(self, lower: float = .05, upper: float = .95, draws: int = 20000,
                       seed: int = 0) -> tuple[float, float]:
        """Equal-tailed credible interval for n under q(n) = Poisson(mu eps)."""
        rng = np.random.default_rng(seed)
        eps = self.eps.rvs(size=draws, random_state=rng)
        n = rng.poisson(np.clip(self.mu * eps, 0, 1e9))
        return float(np.quantile(n, lower)), float(np.quantile(n, upper))


def infer_molecule(K: torch.Tensor, obs: torch.Tensor, *, mu: float, r: float, a0: float = 1.0,
                   n_observed: float | None = None, outer: int = 8, tol: float = 1e-4,
                   **cavi_kwargs) -> MoleculePosterior:
    """Alternate the field and count blocks until ``E[1/Lambda]`` stops moving.

    ``obs`` is the coverage label (training) or the frozen classifier's score (test). ``mu`` comes
    from the fitted count model, ``r`` is its dispersion, and ``a0`` is the field prior's shape.
    """
    N = int(K.shape[0])
    # start from the count prior alone: eps ~ Gamma(r, r), so Lambda is centred on mu
    e_inv_Lambda = (r / (r - 1.0) if r > 1.0 else 1.0) / mu
    e_count = float(n_observed) if n_observed is not None else mu
    gig = GIG(p=max(r, 1e-6), a=2.0 * r, b=0.0)
    field = None
    converged = False
    it = 0
    for it in range(1, outer + 1):
        field = cavi_field(K, obs, a0=a0, e_inv_Lambda=e_inv_Lambda, n_candidates=N,
                           init=None if field is None else field.mean, **cavi_kwargs)
        gig = eps_posterior(mu=mu, r=r, field_mass=field.total_mass, n_candidates=N, a0=a0,
                            n_observed=n_observed, e_count=None if n_observed is not None else e_count)
        new_inv = gig.mean_inverse() / mu
        if not np.isfinite(new_inv):
            new_inv = e_inv_Lambda
        if n_observed is None:
            e_count = expected_count(gig, mu)
        shift = abs(new_inv - e_inv_Lambda) / max(abs(e_inv_Lambda), 1e-12)
        e_inv_Lambda = new_inv
        if shift < tol:
            converged = True
            break
    return MoleculePosterior(field=field, eps=gig, mu=mu, e_count=e_count,
                             e_inv_Lambda=e_inv_Lambda, outer_iters=it, converged=converged)


def select_ensemble(K: torch.Tensor, post: MoleculePosterior, *, budget: int | None = None,
                    mu_precision: float = 0.0, risk: float | None = None,
                    D: torch.Tensor | None = None, redundancy=None) -> tuple[list[int], dict]:
    """Greedy expected-coverage selection at the posterior's own budget.

    ``risk`` replaces the posterior mean field by its per-candidate lower credible bound at that
    level (0.1 is a cautious selector, None is the mean, which reproduces the plug-in answer).
    ``mu_precision`` is the precision weight the deployed objective calls ``mu``, renamed here so it
    is not confused with the count model's rate.
    """
    B = post.budget if budget is None else int(budget)
    B = max(1, min(B, int(K.shape[0])))
    if risk is None:
        lam = post.field.mean
    else:
        lo, _ = post.field.credible_interval(lower=risk, upper=1.0 - risk)
        lam = torch.as_tensor(lo, device=K.device, dtype=K.dtype)
    q = -torch.expm1(-(K @ lam))
    n_ref = max(post.e_count, 1e-6)
    return expected_greedy(K, lam, q, B, mu_precision, n_ref, D=D, redundancy=redundancy,
                           sep_cutoff=None)
