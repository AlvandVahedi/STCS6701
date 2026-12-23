#!/usr/bin/env python
"""Draws from the generative process, so the model can be checked against a known ground truth.

Sampling the story forward -- covariates, count scale, field, coverage labels -- gives a target the
posterior must recover, which real data cannot: on GEOM the field is never observed, only the labels
it induces. The knobs that matter for model criticism are the pool size ``N`` (the posterior MSE for
the field should fall as the pool grows) and ``signal`` (as the per-candidate measurement degrades,
a posterior should pull away from the point estimate).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class SyntheticMolecule:
    """One simulated molecule, with the latents the posterior is scored against."""

    x: np.ndarray               # covariates, intercept first
    mu: float                   # exp(beta' x)
    eps: float                  # Gamma(r, r) noise
    Lambda: float               # mu * eps, the count scale
    n: int                      # Poisson(Lambda), the recorded reference count
    K: torch.Tensor             # coverage kernel on the pool
    lam: torch.Tensor           # the true field (never observed on real data)
    y: torch.Tensor             # coverage labels, 1{sum_j w_ij >= 1}
    p_hat: torch.Tensor         # noisy per-candidate score standing in for the frozen classifier

    @property
    def n_candidates(self) -> int:
        return int(self.K.shape[0])

    @property
    def eta(self) -> torch.Tensor:
        return self.K @ self.lam


def triangular_kernel(D: torch.Tensor, cutoff: float = 1.0) -> torch.Tensor:
    """kappa(u) = (1 - u / cutoff)+, a stand-in for the calibrated kernel: 1 at zero, finite support.

    The real kernel from ``selection/calibrate_coverage_kernel.py`` is piecewise constant and fitted;
    this keeps the synthetic study self-contained and shares the two properties the model relies on.
    """
    return (1.0 - D / cutoff).clamp_min(0.0)


def simulate_pool(rng: np.random.Generator, n_candidates: int, *, dim: int = 2,
                  spread: float = 1.0, cutoff: float = 1.0,
                  device=None, dtype=torch.float64) -> tuple[torch.Tensor, torch.Tensor]:
    """Candidate positions in a conformer-like embedding, and the kernel they induce.

    Returns ``(K, positions)``. Positions are isotropic Gaussian, so the pool has a dense centre and
    a sparse fringe, which is the density structure the classifier's features key on.
    """
    pos = torch.as_tensor(rng.normal(scale=spread, size=(n_candidates, dim)), dtype=dtype,
                          device=device)
    D = torch.cdist(pos, pos)
    return triangular_kernel(D, cutoff), pos


def simulate_molecule(rng: np.random.Generator, *, x: np.ndarray, beta: np.ndarray, r: float,
                      a0: float, n_candidates: int, signal: float = 1.0, dim: int = 2,
                      spread: float = 1.0, cutoff: float = 1.0, device=None,
                      dtype=torch.float64) -> SyntheticMolecule:
    """One molecule straight from the generative story.

    ``signal`` scales how informative ``p_hat`` is about the true coverage probability: 1.0 is the
    truth, 0.0 is pure noise at the right base rate. The labels ``y`` are drawn from the exact
    marginal ``1 - exp(-eta)``, which the allocation counts imply, rather than by materialising the
    N x N allocations.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    mu = float(np.exp(x @ np.asarray(beta, dtype=np.float64)))
    eps = float(rng.gamma(r, 1.0 / r))
    Lambda = mu * eps
    n = int(rng.poisson(Lambda))
    K, _ = simulate_pool(rng, n_candidates, dim=dim, spread=spread, cutoff=cutoff,
                         device=device, dtype=dtype)
    lam = torch.as_tensor(rng.gamma(a0, Lambda / (a0 * n_candidates), size=n_candidates),
                          dtype=dtype, device=device)
    prob = -torch.expm1(-(K @ lam))
    y = torch.as_tensor(rng.random(n_candidates), dtype=dtype, device=device).lt(prob).to(dtype)
    base = float(prob.mean())
    noise = torch.as_tensor(rng.random(n_candidates), dtype=dtype, device=device)
    p_hat = (signal * prob + (1.0 - signal) * (base * 0.5 + 0.5 * noise)).clamp(1e-6, 1 - 1e-6)
    return SyntheticMolecule(x=x, mu=mu, eps=eps, Lambda=Lambda, n=n, K=K, lam=lam, y=y,
                             p_hat=p_hat)


def simulate_cohort(rng: np.random.Generator, n_molecules: int, *, beta: np.ndarray, r: float,
                    a0: float, n_candidates: int = 200, signal: float = 1.0,
                    covariate_scale: float = .5, device=None,
                    dtype=torch.float64) -> list[SyntheticMolecule]:
    """A cohort sharing ``beta`` and ``r``, with per-molecule covariates drawn around zero.

    The covariates stand in for rotatable-bond and heavy-atom counts, centred so the intercept is
    the log mean count.
    """
    beta = np.asarray(beta, dtype=np.float64).ravel()
    out = []
    for _ in range(n_molecules):
        x = np.concatenate([[1.0], rng.normal(scale=covariate_scale, size=len(beta) - 1)])
        out.append(simulate_molecule(rng, x=x, beta=beta, r=r, a0=a0, n_candidates=n_candidates,
                                     signal=signal, device=device, dtype=dtype))
    return out
