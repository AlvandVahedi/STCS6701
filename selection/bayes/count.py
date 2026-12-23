#!/usr/bin/env python
"""Negative binomial regression for the reference count, and the posterior it induces.

    log mu_m = beta' x_m,      eps_m ~ Gamma(r, r),      n_m | eps_m ~ Poisson(mu_m eps_m)

so ``n_m`` is marginally negative binomial with mean ``mu_m`` and dispersion ``r``. The covariates
are per-molecule: rotatable-bond count, heavy-atom count, an intercept. This is what replaces the
benchmark-supplied count, and the gamma noise ``eps_m`` is the per-molecule rate a shared-rate
Poisson cannot provide: for these pools the count is badly overdispersed, and a Poisson with one
rate across molecules is wrong on the spread even where it is right on average.

``beta`` and ``r`` are not conjugate, so they are fitted by gradient ascent on the exact marginal
likelihood (they are global parameters shared across molecules, and this is the point SVI would
attach to for the full training set). Per molecule, ``eps_m`` then has a closed-form complete
conditional, which is a GIG rather than a Gamma because the field prior puts ``Lambda = mu eps`` in
its rate; see ``gig.py``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .gig import GIG


def nb_log_likelihood(n: torch.Tensor, mu: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Per-molecule log p(n | mu, r) for the negative binomial with mean mu and dispersion r."""
    return (torch.lgamma(n + r) - torch.lgamma(r) - torch.lgamma(n + 1.0)
            + r * (torch.log(r) - torch.log(r + mu)) + n * (torch.log(mu) - torch.log(r + mu)))


@dataclass
class CountModel:
    """Fitted ``beta`` and ``r``; everything downstream only needs ``mu`` and ``r``."""

    beta: np.ndarray
    r: float
    feature_names: list[str] | None = None
    n_molecules: int = 0
    mean_log_likelihood: float = float('nan')

    def mu(self, x: np.ndarray) -> np.ndarray:
        """Per-molecule Poisson rate exp(beta' x). ``x`` is (M, d), including its own intercept."""
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        return np.exp(x @ self.beta)

    def log_likelihood(self, x: np.ndarray, n: np.ndarray) -> np.ndarray:
        mu = torch.as_tensor(self.mu(x))
        return nb_log_likelihood(torch.as_tensor(np.asarray(n, dtype=np.float64)), mu,
                                 torch.tensor(float(self.r), dtype=torch.float64)).numpy()

    def predictive_interval(self, x: np.ndarray, lower: float = .05, upper: float = .95,
                            draws: int = 20000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Equal-tailed interval of the negative binomial predictive for n, by simulation."""
        rng = np.random.default_rng(seed)
        mu = self.mu(x)[:, None]
        eps = rng.gamma(self.r, 1.0 / self.r, size=(len(mu), draws))
        n = rng.poisson(mu * eps)
        return (np.quantile(n, lower, axis=1), np.quantile(n, upper, axis=1))


def fit_count_model(x: np.ndarray, n: np.ndarray, *, steps: int = 2000, lr: float = .05,
                    feature_names: list[str] | None = None, seed: int = 0,
                    verbose: bool = False) -> CountModel:
    """Maximise the negative binomial marginal likelihood over ``beta`` and ``r``.

    ``x`` is (M, d) and must carry its own intercept column; ``n`` is the recorded reference count.
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    n = np.asarray(n, dtype=np.float64).ravel()
    if len(x) != len(n):
        raise ValueError(f'{len(x)} covariate rows for {len(n)} counts')
    if (n < 0).any():
        raise ValueError('counts must be nonnegative')
    torch.manual_seed(seed)
    xt = torch.as_tensor(x)
    nt = torch.as_tensor(n)
    beta = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    with torch.no_grad():                               # intercept at the sample mean count
        beta[0] = float(np.log(max(n.mean(), 1e-3)))
    log_r = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([beta, log_r], lr=lr)
    for step in range(steps):
        opt.zero_grad()
        mu = torch.exp(xt @ beta).clamp(1e-8, 1e8)
        loss = -nb_log_likelihood(nt, mu, torch.exp(log_r).clamp(1e-4, 1e6)).mean()
        loss.backward()
        opt.step()
        if verbose and step % 250 == 0:
            print(f'  step {step:5d}  mean log lik {-float(loss):.4f}  r {float(torch.exp(log_r)):.3f}',
                  flush=True)
    with torch.no_grad():
        mu = torch.exp(xt @ beta).clamp(1e-8, 1e8)
        r = torch.exp(log_r).clamp(1e-4, 1e6)
        ll = float(nb_log_likelihood(nt, mu, r).mean())
    return CountModel(beta=beta.detach().numpy().copy(), r=float(r), feature_names=feature_names,
                      n_molecules=len(n), mean_log_likelihood=ll)


def eps_posterior(*, mu: float, r: float, field_mass: float, n_candidates: int, a0: float,
                  n_observed: float | None = None, e_count: float | None = None) -> GIG:
    """Complete conditional q(eps) for one molecule.

    The field prior contributes ``eps**(-N a0)`` and a ``1/eps`` term through its rate, the Poisson
    count contributes ``eps**n`` and the Gamma prior ``eps**(r-1) e**(-r eps)``, giving

        GIG(p = r + n - N a0,  a = 2 (r + mu),  b = 2 a0 N sum_j E[lambda_j] / mu).

    On a test molecule the count is latent, and then the Poisson factor drops out *entirely*:

        GIG(p = r - N a0,  a = 2 r,  b = 2 a0 N sum_j E[lambda_j] / mu).

    This is worth being careful about. ``n`` is a leaf of the graph -- the field prior depends on
    ``Lambda = mu eps``, not on ``n``, and nothing else is downstream of it -- so marginalising an
    unobserved ``n`` over its own support contributes exactly 1, removing the ``eps**n`` term and the
    ``e**(-mu eps)`` normaliser with it. Substituting E_q[n] for ``n`` instead is not a mean-field
    update of a latent variable, it is the model's own prediction re-entered as data, and iterating
    ``E_q[n] = mu E_q[eps]`` makes that a positive feedback loop. ``e_count`` is kept only so the
    earlier behaviour can be reproduced; leave it as ``None``.

    Note what the ``-N a0`` exponent means in practice: the field contributes ``N`` Gamma factors to
    ``Lambda`` against the count's single Poisson one, so for ``N >> n`` the field's own total mass
    dominates and a recorded count is attenuated. Raising ``a0`` sharpens the field prior but also
    deepens that asymmetry, which is why ``a0`` is set by held-out predictive likelihood in
    ``calibrate.py`` rather than fixed by hand.
    """
    b = 2.0 * a0 * n_candidates * max(field_mass, 0.0) / mu
    if n_observed is None and e_count is None:
        p = r - n_candidates * a0                       # the count marginalises out completely
        a = 2.0 * r
    else:
        count = n_observed if n_observed is not None else e_count
        p = r + count - n_candidates * a0
        a = 2.0 * (r + mu)
    if b == 0 and p <= 0:
        # no field mass and no count evidence: fall back to the prior, which is proper
        return GIG(p=max(r, 1e-6), a=2.0 * r, b=0.0)
    return GIG(p=p, a=a, b=b)


def expected_count(gig: GIG, mu: float) -> float:
    """E_q[n] = mu E_q[eps], the budget the decision rule is set at (B = 2 E_q[n])."""
    return float(mu * gig.mean())


def count_posterior_samples(gig: GIG, mu: float, draws: int = 20000, seed: int = 0) -> np.ndarray:
    """Draws from q(n) = Poisson(mu eps), eps ~ q(eps), for a credible interval on the budget."""
    rng = np.random.default_rng(seed)
    eps = gig.rvs(size=draws, random_state=rng)
    return rng.poisson(np.clip(mu * eps, 0, 1e9))
