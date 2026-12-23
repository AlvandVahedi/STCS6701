#!/usr/bin/env python
"""Generalised inverse Gaussian moments, used for the per-molecule count scale.

The field prior ``lambda_j | Lambda ~ Gamma(a0, a0 N / Lambda)`` puts ``Lambda`` in the *rate*, so
its complete conditional picks up both an ``eps`` and a ``1/eps`` term:

    log q(eps)  =  (r - 1 + n - N a0) log eps  -  (r + mu) eps  -  (a0 N sum_j E[lambda_j] / mu)/eps

which is the kernel of a GIG, written here as

    p(x) propto x^{p-1} exp(-(a x + b / x) / 2),      a > 0, b >= 0.

So the Gamma-Poisson construction stays conditionally conjugate once ``eps`` is allowed to leave the
Gamma family: the CAVI update for it is closed form, in terms of Bessel-K ratios, and reduces to a
Gamma when ``b = 0`` (no field attached yet). Everything here is scalar per molecule, so it stays in
numpy/scipy while the field block runs in torch.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import digamma, gammaln, kve
from scipy.stats import geninvgauss


def _ratio(p: float, s: float) -> float:
    """K_{p+1}(s) / K_p(s), via the exponentially scaled Bessel so large ``s`` cannot overflow."""
    num, den = kve(p + 1.0, s), kve(p, s)
    if den <= 0 or not np.isfinite(num / den):
        # large-argument limit: K_{p+1}/K_p -> 1 + (2p+1)/(2s)
        return 1.0 + (2.0 * p + 1.0) / (2.0 * s)
    return float(num / den)


@dataclass(frozen=True)
class GIG:
    """GIG(p, a, b) with density proportional to ``x**(p-1) * exp(-(a*x + b/x)/2)``.

    ``b == 0`` is the Gamma(p, a/2) limit (shape ``p``, rate ``a/2``) and is handled exactly, which
    is the state of a molecule whose field carries no mass yet.
    """

    p: float
    a: float
    b: float

    def __post_init__(self):
        if self.a <= 0:
            raise ValueError(f'GIG needs a > 0, got {self.a}')
        if self.b < 0:
            raise ValueError(f'GIG needs b >= 0, got {self.b}')
        if self.b == 0 and self.p <= 0:
            raise ValueError(f'the b = 0 (Gamma) limit needs p > 0, got {self.p}')

    @property
    def _s(self) -> float:
        return float(np.sqrt(self.a * self.b))

    def mean(self) -> float:
        if self.b == 0:
            return 2.0 * self.p / self.a
        return float(np.sqrt(self.b / self.a) * _ratio(self.p, self._s))

    def mean_inverse(self) -> float:
        """E[1/x]. Uses the identity E[1/x] = sqrt(a/b) K_{p+1}/K_p - 2p/b."""
        if self.b == 0:
            if self.p <= 1:
                return np.inf
            return self.a / (2.0 * (self.p - 1.0))
        return float(np.sqrt(self.a / self.b) * _ratio(self.p, self._s) - 2.0 * self.p / self.b)

    def mean_log(self, h: float = 1e-4) -> float:
        """E[log x] = (1/2) log(b/a) + d/dp log K_p(sqrt(ab)), the derivative by central difference."""
        if self.b == 0:
            return float(digamma(self.p) - np.log(self.a / 2.0))
        s = self._s
        lo, hi = np.log(kve(self.p - h, s)), np.log(kve(self.p + h, s))
        return float(0.5 * np.log(self.b / self.a) + (hi - lo) / (2.0 * h))

    def log_normaliser(self) -> float:
        """log of the integral of the unnormalised density, so the ELBO can use q(eps) exactly."""
        if self.b == 0:
            return float(gammaln(self.p) - self.p * np.log(self.a / 2.0))
        s = self._s
        # log(2 K_p(s)) with K_p(s) = kve(p, s) exp(-s)
        return float(np.log(2.0) + np.log(kve(self.p, s)) - s - 0.5 * self.p * np.log(self.a / self.b))

    def entropy(self) -> float:
        """H[q] = log Z - (p-1) E[log x] + (a E[x] + b E[1/x]) / 2.

        At ``b = 0`` the ``b E[1/x]`` product is 0 * inf for shape <= 1, so the Gamma limit is taken
        in closed form instead.
        """
        if self.b == 0:
            rate = self.a / 2.0
            return float(self.p - np.log(rate) + gammaln(self.p)
                         + (1.0 - self.p) * digamma(self.p))
        return float(self.log_normaliser() - (self.p - 1.0) * self.mean_log()
                     + 0.5 * (self.a * self.mean() + self.b * self.mean_inverse()))

    def rvs(self, size, random_state=None) -> np.ndarray:
        """Draws, for the posterior predictive over the reference count."""
        if self.b == 0:
            rng = np.random.default_rng(random_state)
            return rng.gamma(self.p, 2.0 / self.a, size=size)
        # scipy parameterises GIG as x^{p-1} exp(-s(x + 1/x)/2) scaled by sqrt(b/a)
        return geninvgauss.rvs(self.p, self._s, scale=np.sqrt(self.b / self.a),
                               size=size, random_state=random_state)
