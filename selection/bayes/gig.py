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
    """K_{p+1}(s) / K_p(s), via the exponentially scaled Bessel so large ``s`` cannot overflow.

    Two regimes defeat ``kve`` itself, and a pool of ``N`` candidates reaches both: the order here is
    ``r + n - N a0``, which is large and often very negative.

    * large argument, ``s >> |p|``:  K_{p+1}/K_p -> 1 + (2p+1)/(2s)
    * large order, ``|p| >> s``:     K_nu(s) ~ (1/2) Gamma(nu) (2/s)^nu, and since ``K_{-nu} = K_nu``
      the same expression covers negative orders, where the ratio is small rather than large.
    """
    num, den = kve(p + 1.0, s), kve(p, s)
    if den > 0 and num > 0 and np.isfinite(den) and np.isfinite(num):
        r = num / den
        if np.isfinite(r):
            return float(r)
    n1, n0 = abs(p + 1.0), abs(p)
    if max(n1, n0) > max(s, 1.0):
        lg = gammaln(n1) - gammaln(n0) + (n0 - n1) * np.log(max(s, 1e-300) / 2.0)
        if np.isfinite(lg):
            return float(np.exp(lg))
    return 1.0 + (2.0 * p + 1.0) / (2.0 * s)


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
        """E[1/x] = sqrt(a/b) K_{p-1}(s) / K_p(s), from E[x^k] = (b/a)^(k/2) K_{p+k}/K_p at k = -1.

        The equivalent form ``sqrt(a/b) K_{p+1}/K_p - 2p/b`` is algebraically identical and
        numerically useless here: at the large ``|p|`` a real pool produces, the two terms are huge
        and nearly equal, so it cancels down to noise and can even come out negative. This form
        never subtracts.
        """
        if self.b == 0:
            if self.p <= 1:
                return np.inf
            return self.a / (2.0 * (self.p - 1.0))
        return float(np.sqrt(self.a / self.b) / _ratio(self.p - 1.0, self._s))

    def mean_log(self, h: float = 1e-4) -> float:
        """E[log x] = (1/2) log(b/a) + d/dp log K_p(sqrt(ab)), the derivative by central difference."""
        if self.b == 0:
            return float(digamma(self.p) - np.log(self.a / 2.0))
        s = self._s
        klo, khi = kve(self.p - h, s), kve(self.p + h, s)
        if 0 < klo < np.inf and 0 < khi < np.inf:
            d = (np.log(khi) - np.log(klo)) / (2.0 * h)
        else:
            # kve overflows to inf (or underflows to 0) at large order, and inf - inf is a silent
            # nan. There |p| >> s, where the GIG is its Gamma(p, a/2) limit, so use that exactly:
            # digamma(p) - log(a/2), equal to 0.5 log(b/a) + log(2p/s) up to the same asymptotic.
            return float(digamma(max(abs(self.p), 1e-12)) - np.log(self.a / 2.0))
        return float(0.5 * np.log(self.b / self.a) + d)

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
