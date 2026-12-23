import numpy as np
import pytest
from scipy import integrate
from scipy.stats import gamma

from bayes.gig import GIG

CASES = [(0.5, 2.0, 1.0), (-1.5, 4.0, 3.0), (3.0, 1.0, 0.25), (2.0, 10.0, 8.0)]


def _quad(p, a, b, f):
    """Numerically integrate f(x) against the unnormalised GIG density."""
    dens = lambda x: x ** (p - 1) * np.exp(-(a * x + b / x) / 2)
    num = integrate.quad(lambda x: f(x) * dens(x), 0, np.inf, limit=400)[0]
    den = integrate.quad(dens, 0, np.inf, limit=400)[0]
    return num / den, den


@pytest.mark.parametrize('p,a,b', CASES)
def test_moments_match_quadrature(p, a, b):
    g = GIG(p, a, b)
    mean, den = _quad(p, a, b, lambda x: x)
    inv, _ = _quad(p, a, b, lambda x: 1 / x)
    log, _ = _quad(p, a, b, lambda x: np.log(x))
    assert g.mean() == pytest.approx(mean, rel=1e-5)
    assert g.mean_inverse() == pytest.approx(inv, rel=1e-5)
    assert g.mean_log() == pytest.approx(log, rel=1e-3, abs=1e-5)
    assert np.exp(g.log_normaliser()) == pytest.approx(den, rel=1e-5)


@pytest.mark.parametrize('p,a', [(2.0, 3.0), (0.75, 1.5)])
def test_zero_b_is_the_gamma_limit(p, a):
    """b = 0 is Gamma(shape p, rate a/2), the state of a molecule whose field has no mass yet."""
    g = GIG(p, a, 0.0)
    ref = gamma(p, scale=2.0 / a)
    assert g.mean() == pytest.approx(ref.mean())
    assert g.mean_log() == pytest.approx(ref.expect(np.log), rel=1e-6)
    assert g.entropy() == pytest.approx(ref.entropy(), rel=1e-6)
    if p > 1:
        assert g.mean_inverse() == pytest.approx(ref.expect(lambda x: 1 / x), rel=1e-5)


@pytest.mark.parametrize('p,a,b', CASES)
def test_entropy_matches_its_definition(p, a, b):
    """H[q] = -E[log q], computed from the moments the CAVI updates already need."""
    g = GIG(p, a, b)
    logq = lambda x: (p - 1) * np.log(x) - (a * x + b / x) / 2 - g.log_normaliser()
    ref, _ = _quad(p, a, b, lambda x: -logq(x))
    assert g.entropy() == pytest.approx(ref, rel=1e-3)


@pytest.mark.parametrize('p,a,b', [(0.5, 2.0, 1.0), (2.0, 1.0, 0.0)])
def test_draws_have_the_right_mean(p, a, b):
    g = GIG(p, a, b)
    x = g.rvs(size=200000, random_state=np.random.default_rng(0))
    assert x.min() > 0
    assert x.mean() == pytest.approx(g.mean(), rel=.03)


def test_rejects_improper_parameters():
    with pytest.raises(ValueError):
        GIG(1.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        GIG(1.0, 1.0, -1.0)
    with pytest.raises(ValueError):
        GIG(-1.0, 1.0, 0.0)       # the Gamma limit needs a positive shape


def test_large_argument_stays_finite():
    """Bessel ratios must not overflow for a confident molecule with a large count."""
    g = GIG(p=5.0, a=4e4, b=4e4)
    assert np.isfinite([g.mean(), g.mean_inverse(), g.mean_log(), g.log_normaliser()]).all()
    assert g.mean() == pytest.approx(1.0, rel=.01)


# -- regimes a real pool reaches, where kve itself underflows and the old identity cancelled away

EXTREME = [(13012.0, 26058.0, 3.1), (-115.0, 8.0, 240.0), (-500.0, 46.0, 800.0),
           (-16.8, 2.0, 50.0), (900.0, 1800.0, 1e-3)]


def _quad_moments(p, a, b):
    """E[x] and E[1/x] by quadrature in a window sized from the curvature at the mode."""
    from scipy.integrate import quad
    m = ((p - 1) + np.sqrt((p - 1) ** 2 + a * b)) / a
    lg = lambda x: (p - 1) * np.log(x) - (a * x + b / x) / 2                    # noqa: E731
    sd = 1.0 / np.sqrt((p - 1) / m ** 2 + b / m ** 3)
    peak = lg(m)
    f = lambda x, k=0.0: np.exp(lg(x) - peak + k * np.log(x))                   # noqa: E731
    lo, hi = max(m - 18 * sd, m * 1e-9), m + 18 * sd
    z = quad(f, lo, hi, limit=800)[0]
    return (quad(lambda x: f(x, 1.0), lo, hi, limit=800)[0] / z,
            quad(lambda x: f(x, -1.0), lo, hi, limit=800)[0] / z)


@pytest.mark.parametrize('p,a,b', EXTREME)
def test_moments_survive_extreme_orders(p, a, b):
    """The order is r + n - N a0, so a pool of a few thousand drives |p| far past what kve holds."""
    g = GIG(p=p, a=a, b=b)
    mean, mean_inv = _quad_moments(p, a, b)
    assert g.mean() == pytest.approx(mean, rel=3e-3)
    assert g.mean_inverse() == pytest.approx(mean_inv, rel=3e-3)


@pytest.mark.parametrize('p,a,b', EXTREME)
def test_inverse_moment_stays_positive_and_finite(p, a, b):
    """1/x is positive, so E[1/x] must be too: the subtractive identity could return it negative."""
    g = GIG(p=p, a=a, b=b)
    assert np.isfinite(g.mean_inverse()) and g.mean_inverse() > 0
    assert np.isfinite(g.mean()) and g.mean() > 0
    assert np.isfinite(g.mean_log())


def test_no_warnings_at_extreme_parameters():
    """A silent nan here propagates into E[1/Lambda] and poisons the whole field update."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        for p, a, b in EXTREME:
            g = GIG(p=p, a=a, b=b)
            g.mean(), g.mean_inverse(), g.mean_log()
