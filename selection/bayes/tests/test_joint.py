import numpy as np
import pytest
import torch

from bayes.generative import simulate_cohort, simulate_molecule
from bayes.joint import infer_molecule, select_ensemble

BETA = np.array([np.log(30.0), .7])
R = 3.0
A0 = 1.0
DT = torch.float64


def _one(seed=0, n_candidates=120, signal=1.0):
    rng = np.random.default_rng(seed)
    return simulate_molecule(rng, x=np.array([1.0, .2]), beta=BETA, r=R, a0=A0,
                             n_candidates=n_candidates, signal=signal, dtype=DT)


def test_inference_runs_and_reports_its_own_state():
    m = _one(seed=1)
    post = infer_molecule(m.K, m.p_hat, mu=m.mu, r=R, a0=A0, n_observed=m.n, iters=60)
    assert post.field.alpha.shape == (m.n_candidates,)
    assert np.isfinite([post.e_count, post.e_inv_Lambda, post.field.total_mass]).all()
    assert post.outer_iters >= 1
    assert post.budget >= 1


def test_observed_count_makes_the_field_mass_track_lambda():
    """With the count observed, the field's total mass should land near the true scale."""
    errs = []
    for seed in range(6):
        m = _one(seed=seed, n_candidates=150)
        post = infer_molecule(m.K, m.p_hat, mu=m.mu, r=R, a0=A0, n_observed=m.n, iters=80)
        errs.append(abs(post.field.total_mass - m.Lambda) / m.Lambda)
    assert np.median(errs) < .6, f'median relative error {np.median(errs):.2f}'


def test_inferred_count_tracks_the_truth_without_being_told_it():
    """The point of the exercise: no input file supplies n, so it has to come from the posterior."""
    rng = np.random.default_rng(11)
    mols = simulate_cohort(rng, 24, beta=BETA, r=R, a0=A0, n_candidates=120, dtype=DT)
    inferred, truth = [], []
    for m in mols:
        post = infer_molecule(m.K, m.p_hat, mu=m.mu, r=R, a0=A0, n_observed=None, iters=50, outer=5)
        inferred.append(post.e_count)
        truth.append(m.n)
    corr = float(np.corrcoef(inferred, truth)[0, 1])
    assert corr > .5, f'inferred count correlates {corr:.2f} with the truth'
    assert np.median(inferred) == pytest.approx(np.median(truth), rel=.6)


def test_count_credible_interval_is_not_degenerate():
    m = _one(seed=3)
    post = infer_molecule(m.K, m.p_hat, mu=m.mu, r=R, a0=A0, n_observed=None, iters=50)
    lo, hi = post.count_interval(.05, .95, draws=4000, seed=0)
    assert 0 <= lo < hi
    assert lo <= post.e_count <= hi


def test_selection_returns_exactly_the_posterior_budget_without_repeats():
    m = _one(seed=4)
    post = infer_molecule(m.K, m.p_hat, mu=m.mu, r=R, a0=A0, n_observed=m.n, iters=50)
    sel, info = select_ensemble(m.K, post)
    assert len(sel) == post.budget == len(set(sel))
    assert all(0 <= i < m.n_candidates for i in sel)
    assert info['budget'] == post.budget


def test_explicit_budget_overrides_the_inferred_one():
    m = _one(seed=5)
    post = infer_molecule(m.K, m.p_hat, mu=m.mu, r=R, a0=A0, n_observed=m.n, iters=50)
    sel, _ = select_ensemble(m.K, post, budget=7)
    assert len(sel) == 7


def test_risk_sensitive_selection_uses_a_lower_credible_bound():
    """The coverage objective is linear in lambda, so only a different field changes the answer."""
    m = _one(seed=6)
    post = infer_molecule(m.K, m.p_hat, mu=m.mu, r=R, a0=A0, n_observed=m.n, iters=50)
    mean_pick, _ = select_ensemble(m.K, post, budget=12)
    risk_pick, _ = select_ensemble(m.K, post, budget=12, risk=.05)
    lo, _ = post.field.credible_interval(.05, .95)
    assert (lo <= post.field.mean.numpy() + 1e-12).all()
    assert len(risk_pick) == 12 == len(set(risk_pick))
    assert mean_pick != risk_pick, 'a cautious field should not pick the identical ensemble'


def test_degrading_the_score_widens_the_posterior():
    """As the per-candidate measurement degrades there is less to go on, so uncertainty must grow."""
    sharp = _one(seed=7, signal=1.0)
    blunt = _one(seed=7, signal=0.1)
    ps = infer_molecule(sharp.K, sharp.p_hat, mu=sharp.mu, r=R, a0=A0, n_observed=sharp.n, iters=80)
    pb = infer_molecule(blunt.K, blunt.p_hat, mu=blunt.mu, r=R, a0=A0, n_observed=blunt.n, iters=80)
    sharp_cv = float((ps.field.var.sqrt() / ps.field.mean.clamp_min(1e-12)).mean())
    blunt_cv = float((pb.field.var.sqrt() / pb.field.mean.clamp_min(1e-12)).mean())
    assert blunt_cv > sharp_cv
