#!/usr/bin/env python
"""CAVI for the latent reference field of one molecule.

Generative story for a pool ``C = {c_1, ..., c_N}`` with coverage kernel ``K_ij = kappa(d(c_i, c_j))``
and a per-molecule count scale ``Lambda``:

    lambda_j | Lambda ~ Gamma(a0, a0 N / Lambda)        reference mass at candidate j
    w_ij | lambda     ~ Poisson(K_ij lambda_j)          allocations, independent over j
    y_i               = 1{sum_j w_ij >= 1}              candidate i is within tau of a reference

Independent Poissons add, so ``Pr(y_i = 1 | lambda) = 1 - exp(-sum_j K_ij lambda_j)``. That is the
coverage model the point-estimate pipeline posits in ``selection/reference_field.py``, here derived
from the allocation counts instead of assumed, which is what makes the deconvolved quantity a
Poisson intensity with a likelihood behind it.

Mean field ``q(lambda) q(w)`` with Gamma factors on the field. The Gamma-Poisson pairing is
conditionally conjugate, so both blocks are closed form:

    E[w_ij]      = y_i * K_ij * exp(E[log lambda_j]) / (1 - exp(-eta_i)),   eta_i = sum_j K_ij lam~_j
    q(lambda_j)  = Gamma(a0 + sum_i E[w_ij],  a0 N E[1/Lambda] + sum_i K_ij)

The allocations are multinomial in ``j`` with weights proportional to ``K_ij exp(E[log lambda_j])``,
truncated away from zero when ``y_i = 1`` (a positive candidate must have been allocated at least one
reference), and identically zero when ``y_i = 0``.

Richardson-Lucy is the MAP limit of this block: at ``a0 = 0`` with no count level
(``E[1/Lambda] = 0``) and the arithmetic rather than geometric mean in the allocation weights, the
update above is the multiplicative RL step with ratio ``y_i / (1 - exp(-eta_i))`` in place of RL's
``eta_obs_i / eta_i``. Both have the same fixed point, since the classifier score satisfies
``p = 1 - exp(-eta_obs)``. So ``deconvolve()`` in the deployed pipeline is this model with a flat
prior, a point estimate and an externally supplied count; see ``tests/test_field.py``.
"""
from __future__ import annotations

from dataclasses import dataclass, field as _field

import numpy as np
import torch

_ALPHA_FLOOR = 1e-10


def log1mexp(x: torch.Tensor) -> torch.Tensor:
    """log(1 - exp(-x)) for x > 0, without cancellation at either end."""
    return torch.where(x > 0.693, torch.log1p(-torch.exp(-x)), torch.log(-torch.expm1(-x)))


@dataclass
class FieldPosterior:
    """q(lambda_j) = Gamma(alpha_j, beta_j), plus what the selector and the count block need."""

    alpha: torch.Tensor
    beta: torch.Tensor
    elbo: list[float] = _field(default_factory=list)
    iters: int = 0
    converged: bool = False

    @property
    def mean(self) -> torch.Tensor:
        return self.alpha / self.beta

    @property
    def var(self) -> torch.Tensor:
        return self.alpha / self.beta.pow(2)

    @property
    def geometric_mean(self) -> torch.Tensor:
        """exp(E[log lambda_j]), the quantity the allocation weights use."""
        return torch.exp(torch.digamma(self.alpha.clamp_min(_ALPHA_FLOOR)) - torch.log(self.beta))

    @property
    def total_mass(self) -> float:
        """E[sum_j lambda_j], the field's own estimate of the reference count."""
        return float(self.mean.sum())

    def coverage_probability(self, K: torch.Tensor) -> torch.Tensor:
        """q_i = 1 - exp(-sum_j K_ij E[lambda_j]), the field-based coverage probability."""
        return -torch.expm1(-(K @ self.mean))

    def credible_interval(self, lower: float = .05, upper: float = .95) -> tuple[np.ndarray, np.ndarray]:
        """Per-candidate equal-tailed interval for lambda_j, what a point estimate cannot give."""
        from scipy.stats import gamma
        a = self.alpha.detach().cpu().numpy()
        b = self.beta.detach().cpu().numpy()
        return gamma.ppf(lower, a, scale=1 / b), gamma.ppf(upper, a, scale=1 / b)


def _row_mask(mask: torch.Tensor | None, K: torch.Tensor) -> torch.Tensor | None:
    """Validate an observed-candidate mask: 1 where the label is used, 0 where it is held out."""
    if mask is None:
        return None
    m = mask.to(K.dtype).reshape(-1)
    if m.shape[0] != K.shape[0]:
        raise ValueError(f'row_mask has {m.shape[0]} entries for {K.shape[0]} candidates')
    if ((m < 0) | (m > 1)).any():
        raise ValueError('row_mask entries must lie in [0, 1]')
    return m


def _alloc_sums(K: torch.Tensor, obs: torch.Tensor, lam_w: torch.Tensor) -> torch.Tensor:
    """sum_i E[w_ij] for every j, at O(N^2) in one matvec pair.

    ``lam_w`` is the field value the allocation weights use: exp(E[log lambda]) for CAVI, or
    E[lambda] for the MAP/EM limit that reproduces Richardson-Lucy.
    """
    eta = K @ lam_w
    g = obs / (-torch.expm1(-eta)).clamp_min(1e-12)
    return lam_w * (K @ g)


def cavi_field(K: torch.Tensor, obs: torch.Tensor, *, a0: float = 1.0,
               e_inv_Lambda: float = 0.0, n_candidates: int | None = None,
               iters: int = 100, tol: float = 1e-7, geometric_mean: bool = True,
               init: torch.Tensor | None = None, track_elbo: bool = True,
               row_mask: torch.Tensor | None = None) -> FieldPosterior:
    """Coordinate ascent for q(lambda) q(w) on one molecule.

    ``obs`` is the coverage label per candidate: the observed ``y_i`` in {0, 1} on training
    molecules, or the frozen classifier's probability on test molecules, where the label is latent
    and the score enters as a plug-in measurement of it.

    ``a0`` and ``e_inv_Lambda`` come from the count block: the prior is
    ``Gamma(a0, a0 N E[1/Lambda])``. Both at zero is the flat-prior limit with no count level, where
    this reduces to the deployed Richardson-Lucy point estimate.

    ``row_mask`` marks which candidates' labels are used: 1 for observed, 0 for held out. A held-out
    candidate drops out of both the allocation sums and the exposure ``sum_i K_ij``, which is what
    makes it genuinely unobserved rather than observed to be zero -- the distinction
    ``calibrate.py`` depends on when it scores a0 by held-out label likelihood.

    The reported ELBO drops additive terms that do not involve q(lambda) or q(w) -- the count
    block's own prior and entropy -- so it is the correct objective for these two blocks and is
    non-decreasing under them, but it is not the joint ELBO. Use ``elbo_joint`` for that.
    """
    if K.shape[0] != K.shape[1]:
        raise ValueError(f'K must be square, got {tuple(K.shape)}')
    if obs.shape[0] != K.shape[0]:
        raise ValueError(f'obs has {obs.shape[0]} entries for {K.shape[0]} candidates')
    if a0 < 0 or e_inv_Lambda < 0:
        raise ValueError('a0 and E[1/Lambda] must be nonnegative')
    N = K.shape[0]
    n_cand = N if n_candidates is None else n_candidates
    obs = obs.to(K.dtype).clamp(0, 1)
    mask = _row_mask(row_mask, K)
    if mask is not None:
        obs = obs * mask                                # a held-out row contributes no allocations
        colsum = (K * mask.unsqueeze(1)).sum(0)         # and no exposure either
    else:
        colsum = K.sum(0)                               # sum_i K_ij, the rate contribution
    if a0 * n_cand * e_inv_Lambda == 0 and float(colsum.min()) <= 0:
        # a flat prior leaves a candidate with no exposure improper, which a hold-out can cause by
        # removing that candidate's own diagonal term; name it rather than return a silent nan
        raise ValueError('a candidate has zero exposure under a flat prior: pass e_inv_Lambda > 0 '
                         'or keep every row observed')
    beta = torch.full((N,), a0 * n_cand * e_inv_Lambda, device=K.device, dtype=K.dtype) + colsum
    # start from a uniform field carrying the prior's total mass, or whatever the caller supplies
    if init is None:
        start = (1.0 / (n_cand * e_inv_Lambda) if e_inv_Lambda > 0 else 1.0) / N
        alpha = beta * start
    else:
        alpha = (init.to(K.dtype) * beta).clamp_min(_ALPHA_FLOOR)
    post = FieldPosterior(alpha=alpha.clamp_min(_ALPHA_FLOOR), beta=beta)
    prev = post.mean
    for it in range(1, iters + 1):
        lam_w = post.geometric_mean if geometric_mean else post.mean
        post.alpha = (a0 + _alloc_sums(K, obs, lam_w)).clamp_min(_ALPHA_FLOOR)
        if track_elbo:
            post.elbo.append(elbo_field(K, obs, post, a0=a0,
                                        e_inv_Lambda=e_inv_Lambda, n_candidates=n_cand,
                                        geometric_mean=geometric_mean, row_mask=mask))
        cur = post.mean
        shift = float((cur - prev).abs().max() / cur.abs().max().clamp_min(1e-30))
        prev = cur
        post.iters = it
        if shift < tol:
            post.converged = True
            break
    return post


def elbo_field(K: torch.Tensor, obs: torch.Tensor, post: FieldPosterior, *, a0: float,
               e_inv_Lambda: float, n_candidates: int | None = None,
               geometric_mean: bool = True, row_mask: torch.Tensor | None = None) -> float:
    """ELBO of the field and allocation blocks, up to terms constant in q(lambda), q(w).

    The allocation factorials cancel against q(w)'s entropy once the weights are at their complete
    conditional, which leaves a closed form for the data term:

        sum_{i: y=1} [ eta~_i + log(1 - exp(-eta~_i)) ]  -  sum_i eta-bar_i
    """
    N = K.shape[0]
    n_cand = N if n_candidates is None else n_candidates
    mask = _row_mask(row_mask, K)
    lam_w = post.geometric_mean if geometric_mean else post.mean
    eta_w = K @ lam_w
    eta_mean = K @ post.mean
    if mask is not None:                                # held-out rows leave the objective entirely
        obs = obs * mask
        eta_mean = eta_mean * mask
    data = float((obs * (eta_w + log1mexp(eta_w.clamp_min(1e-12)))).sum() - eta_mean.sum())
    b0 = a0 * n_cand * e_inv_Lambda
    e_log_lam = torch.digamma(post.alpha) - torch.log(post.beta)
    prior = float(((a0 - 1.0) * e_log_lam - b0 * post.mean).sum())
    entropy = float((post.alpha - torch.log(post.beta) + torch.lgamma(post.alpha)
                     + (1.0 - post.alpha) * torch.digamma(post.alpha)).sum())
    return data + prior + entropy
