import numpy as np
import pytest
import torch
from scipy.stats import gamma, nbinom

from bayes.count import (count_posterior_samples, eps_posterior, expected_count, fit_count_model,
                         nb_log_likelihood)

BETA = np.array([np.log(25.0), .8, -.4])
R = 2.5


def _cohort(n_molecules, seed=0):
    rng = np.random.default_rng(seed)
    x = np.column_stack([np.ones(n_molecules), rng.normal(scale=.6, size=(n_molecules, 2))])
    mu = np.exp(x @ BETA)
    eps = rng.gamma(R, 1.0 / R, size=n_molecules)
    n = rng.poisson(mu * eps)
    return x, n, mu


def test_log_likelihood_matches_scipy():
    """mean mu, dispersion r <-> nbinom(n = r, p = r / (r + mu))."""
    mu = torch.tensor([1.0, 7.5, 120.0], dtype=torch.float64)
    r = torch.tensor(3.0, dtype=torch.float64)
    n = torch.tensor([0.0, 9.0, 100.0], dtype=torch.float64)
    ours = nb_log_likelihood(n, mu, r).numpy()
    ref = nbinom.logpmf(n.numpy(), 3.0, 3.0 / (3.0 + mu.numpy()))
    assert ours == pytest.approx(ref, rel=1e-10)


def test_fit_recovers_beta_and_dispersion():
    x, n, _ = _cohort(1500, seed=1)
    m = fit_count_model(x, n, steps=2500, lr=.05)
    assert m.beta == pytest.approx(BETA, abs=.12)
    assert m.r == pytest.approx(R, rel=.35)
    assert m.n_molecules == 1500


def test_fit_beats_an_intercept_only_model_when_covariates_matter():
    x, n, _ = _cohort(800, seed=2)
    full = fit_count_model(x, n, steps=1500)
    flat = fit_count_model(x[:, :1], n, steps=1500)
    assert full.mean_log_likelihood > flat.mean_log_likelihood + .05


def test_overdispersion_is_detected():
    """A shared-rate Poisson is wrong on the spread; the fitted r has to stay finite and small."""
    x, n, _ = _cohort(1200, seed=3)
    m = fit_count_model(x, n, steps=2000)
    assert 0.5 < m.r < 20.0, 'a huge r would mean the fit collapsed back to Poisson'
    assert n.var() > n.mean() * 2


def test_predictive_interval_is_calibrated():
    x, n, _ = _cohort(1200, seed=4)
    m = fit_count_model(x, n, steps=2000)
    lo, hi = m.predictive_interval(x, .05, .95, draws=4000, seed=0)
    covered = float(((n >= lo) & (n <= hi)).mean())
    assert .84 < covered < .98, f'90% interval covered {covered:.3f}'


def test_eps_posterior_is_the_gamma_conjugate_update_without_a_field():
    """At a0 = 0 the field detaches and eps | n is exactly Gamma(r + n, r + mu)."""
    g = eps_posterior(mu=30.0, r=2.0, field_mass=0.0, n_candidates=500, a0=0.0, n_observed=25.0)
    ref = gamma(2.0 + 25.0, scale=1.0 / (2.0 + 30.0))
    assert g.b == 0.0
    assert g.mean() == pytest.approx(ref.mean(), rel=1e-10)
    assert g.mean_log() == pytest.approx(ref.expect(np.log), rel=1e-6)


def test_field_mass_pulls_the_count_scale():
    """A field carrying more mass than the regression expects must push E[n] up."""
    kw = dict(mu=20.0, r=3.0, n_candidates=400, a0=1.0, n_observed=None)
    low = eps_posterior(field_mass=5.0, e_count=20.0, **kw)
    high = eps_posterior(field_mass=60.0, e_count=20.0, **kw)
    assert expected_count(high, 20.0) > expected_count(low, 20.0)


def test_observed_count_moves_the_scale_but_the_field_attenuates_it():
    """The field contributes N Gamma factors to Lambda against the count's single Poisson one.

    With N >> n the field therefore dominates: a 40x larger recorded count moves E[n] up, but
    nowhere near 40x, because the field's own mass says Lambda is about 20. This attenuation is a
    property of the model as specified, and it is what the posterior predictive check has to watch,
    since the budget is what depends on it.
    """
    kw = dict(mu=20.0, r=3.0, field_mass=20.0, n_candidates=400, a0=1.0)
    small = expected_count(eps_posterior(n_observed=5.0, **kw), 20.0)
    large = expected_count(eps_posterior(n_observed=200.0, **kw), 20.0)
    assert large > small * 1.2
    assert small == pytest.approx(20.0, rel=.3), 'the field mass alone should imply Lambda ~ 20'
    assert large < 200.0, 'one count observation cannot override N field factors'


def test_fewer_candidates_let_the_count_speak_louder():
    """The attenuation above is driven by N, so shrinking the pool restores the count's weight."""
    kw = dict(mu=20.0, r=3.0, field_mass=20.0, a0=1.0)
    wide = expected_count(eps_posterior(n_candidates=400, n_observed=200.0, **kw), 20.0)
    narrow = expected_count(eps_posterior(n_candidates=25, n_observed=200.0, **kw), 20.0)
    assert narrow > wide


def test_count_posterior_samples_are_nonnegative_integers():
    g = eps_posterior(mu=40.0, r=2.0, field_mass=35.0, n_candidates=600, a0=1.0, e_count=40.0)
    s = count_posterior_samples(g, 40.0, draws=5000, seed=0)
    assert s.min() >= 0
    assert np.issubdtype(s.dtype, np.integer)
    assert s.mean() == pytest.approx(expected_count(g, 40.0), rel=.1)


def test_fit_rejects_mismatched_or_negative_input():
    x, n, _ = _cohort(20, seed=5)
    with pytest.raises(ValueError):
        fit_count_model(x[:10], n)
    with pytest.raises(ValueError):
        fit_count_model(x, -np.ones_like(n))
