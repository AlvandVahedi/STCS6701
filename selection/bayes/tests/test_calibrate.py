import numpy as np
import pytest
import torch

from bayes.calibrate import (calibrate_prior, count_interval_coverage, holdout_label_loglik,
                             tune_a0, tune_count_scale)
from bayes.count import fit_count_model
from bayes.field import cavi_field
from bayes.generative import simulate_molecule

DT = torch.float64
BETA = np.array([np.log(30.0), .7])
R, N = 3.0, 90


def _cohort(seed, m, n_candidates=N):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(m):
        x = np.concatenate([[1.0], rng.normal(scale=.5, size=1)])
        out.append((x, simulate_molecule(rng, x=x, beta=BETA, r=R, a0=1.0,
                                         n_candidates=n_candidates, dtype=DT)))
    return out


def _fitted(seed=0, m=24, n_candidates=N):
    tr = _cohort(seed, m, n_candidates=n_candidates)
    model = fit_count_model(np.array([x for x, _ in tr]), np.array([mm.n for _, mm in tr]),
                            steps=800)
    mus = model.mu(np.array([x for x, _ in tr]))
    inv0 = model.r / (model.r - 1) if model.r > 1 else 1.0
    pools = [(mm.K, mm.p_hat, inv0 / float(mus[k])) for k, (_, mm) in enumerate(tr)]
    mols = [(mm.K, mm.p_hat, float(mus[k]), mm.n) for k, (_, mm) in enumerate(tr)]
    return model, pools, mols


def test_held_out_rows_leave_the_objective_rather_than_reading_as_zero():
    """The distinction the whole hold-out rests on: unobserved is not observed-to-be-absent."""
    _, m = _cohort(1, 1)[0]
    held = torch.zeros(m.n_candidates, dtype=DT)
    held[:10] = 1.0                                     # hold out the first ten
    masked = cavi_field(m.K, m.p_hat, a0=1.0, e_inv_Lambda=.03, n_candidates=m.n_candidates,
                        iters=60, row_mask=1 - held)
    zeroed = cavi_field(m.K, m.p_hat * (1 - held), a0=1.0, e_inv_Lambda=.03,
                        n_candidates=m.n_candidates, iters=60)
    assert float((masked.mean - zeroed.mean).abs().max()) > 1e-8
    # asserting absence pushes mass down; genuinely dropping the rows does not
    assert masked.total_mass > zeroed.total_mass


def test_a_flat_prior_with_held_out_rows_is_refused_not_silently_nan():
    """An isolated candidate whose own row is held out has no exposure left at all.

    Its only remaining evidence was its own diagonal term, so under a flat prior q(lambda_0) is
    improper and the mean comes back as a nan that then poisons E[1/Lambda]. Holding out a
    candidate that still has neighbours is fine, which is why the check is on the exposure rather
    than on the mask.
    """
    K = torch.eye(6, dtype=DT)
    K[1:, 1:] = 1.0                                     # candidate 0 has no neighbours
    obs = torch.ones(6, dtype=DT)
    mask = torch.ones(6, dtype=DT)
    mask[0] = 0.0
    with pytest.raises(ValueError, match='zero exposure'):
        cavi_field(K, obs, a0=0.0, e_inv_Lambda=0.0, iters=5, row_mask=mask)
    # the same hold-out is harmless once the prior is proper
    ok = cavi_field(K, obs, a0=1.0, e_inv_Lambda=.1, n_candidates=6, iters=20, row_mask=mask)
    assert np.isfinite(ok.total_mass)


def test_holdout_loglik_is_finite_and_counts_every_label_once():
    _, m = _cohort(3, 1)[0]
    ll, k = holdout_label_loglik(m.K, m.p_hat, a0=1.0, e_inv_Lambda=.03,
                                 n_candidates=m.n_candidates, folds=4, iters=30)
    assert np.isfinite(ll) and ll < 0
    assert k == m.n_candidates


def test_holdout_loglik_rejects_a_single_fold():
    _, m = _cohort(4, 1)[0]
    with pytest.raises(ValueError):
        holdout_label_loglik(m.K, m.p_hat, a0=1.0, e_inv_Lambda=.03, folds=1)


def test_tune_a0_returns_a_curve_with_paired_errors():
    _, pools, _ = _fitted(seed=5, m=10)
    grid = [.1, 1.0]
    sel = tune_a0(pools, grid=grid, folds=3, iters=25)
    assert sel.grid == grid
    assert len(sel.mean_loglik) == len(sel.paired_se) == len(grid)
    assert sel.a0 in grid
    assert sel.paired_se[int(np.argmax(sel.mean_loglik))] == 0.0, 'the winner is paired with itself'
    assert all(np.isfinite(sel.mean_loglik))
    assert 'a0' in sel.table()


def test_a_degenerate_a0_is_ruled_out_by_the_label_likelihood():
    """Stage 1's real job: the small-a0 end is catastrophic and must be detectable."""
    _, pools, _ = _fitted(seed=6, m=10)
    sel = tune_a0(pools, grid=[.001, 1.0], folds=3, iters=25)
    assert sel.mean_loglik[0] < sel.mean_loglik[1] - .5
    assert sel.a0 == 1.0


def test_the_models_own_prior_strength_gets_worse_as_the_pool_grows():
    """N a0 pseudo-observations of Lambda is the wrong scale, and the direction proves it.

    A larger pool should inform the field better, not constrain the count harder. Written exactly
    as specified the model does the latter, so interval coverage *falls* when the pool grows -- the
    signature of the defect, and the reason the count block takes an absolute prior strength.
    """
    cov = {}
    for n_cand in (60, 240):
        model, _, mols = _fitted(seed=7, m=20, n_candidates=n_cand)
        cov[n_cand], _ = count_interval_coverage(mols, a0=1.0, r=model.r, iters=30)
    assert cov[240] <= cov[60] + .02
    assert cov[240] < .8, 'the uncalibrated count block should be far from nominal'


def test_an_absolute_prior_strength_transfers_across_pool_sizes():
    """The point of m0: one calibrated value has to work on pools of very different sizes."""
    out = {}
    for n_cand in (60, 240):
        model, _, mols = _fitted(seed=7, m=20, n_candidates=n_cand)
        out[n_cand], _ = count_interval_coverage(mols, a0=1.0, r=model.r, iters=30,
                                                 count_prior_strength=2.0)
    assert min(out.values()) > .6
    assert abs(out[60] - out[240]) < .3


def test_weaker_prior_strength_widens_the_count_interval():
    model, _, mols = _fitted(seed=7, m=20)
    tight, _ = count_interval_coverage(mols, a0=1.0, r=model.r, iters=30, count_prior_strength=32.0)
    loose, _ = count_interval_coverage(mols, a0=1.0, r=model.r, iters=30, count_prior_strength=2.0)
    assert loose > tight


def test_prior_strength_and_effective_count_are_the_same_knob():
    _, m = _cohort(13, 1)[0]
    from bayes.joint import infer_molecule
    a, b = 1.0, 4.0
    by_strength = infer_molecule(m.K, m.p_hat, mu=30.0, r=3.0, a0=a, n_observed=None, iters=30,
                                 track_elbo=False, count_prior_strength=b)
    by_count = infer_molecule(m.K, m.p_hat, mu=30.0, r=3.0, a0=a, n_observed=None, iters=30,
                              track_elbo=False, count_n_eff=b / a)
    assert by_strength.e_count == pytest.approx(by_count.e_count, rel=1e-12)
    with pytest.raises(ValueError, match='not both'):
        infer_molecule(m.K, m.p_hat, mu=30.0, r=3.0, a0=a, count_n_eff=1.0,
                       count_prior_strength=1.0)


def test_tune_count_scale_picks_the_strength_closest_to_nominal():
    model, _, mols = _fitted(seed=8, m=24)
    res = tune_count_scale(mols, a0=1.0, r=model.r, strengths=[32.0, 4.0, 2.0], iters=30)
    assert res['strength'] in (32.0, 4.0, 2.0)
    assert len(res['curve']) == 3
    best = min(res['curve'], key=lambda d: abs(d['coverage'] - .9))
    assert abs(res['coverage'] - .9) <= abs(best['coverage'] - .9) + 1e-12


def test_calibrate_prior_reports_both_knobs_and_their_evidence():
    model, pools, mols = _fitted(seed=9, m=16)
    res = calibrate_prior(pools, mols, r=model.r, grid=[.1, 1.0], strengths=[4.0, 2.0], folds=3,
                          iters=25)
    assert set(res) == {'a0', 'count_prior_strength', 'count_coverage', 'count_median_rel_err',
                        'label_selection', 'count_scale'}
    assert res['a0'] in (.1, 1.0)
    assert res['count_prior_strength'] in (4.0, 2.0)
    assert res['label_selection'].chosen_by.startswith('label likelihood')
    assert np.isfinite(res['count_coverage'])


def test_the_nats_guard_still_rules_out_a_degenerate_a0():
    """With m0 free the two criteria no longer fight, but the degenerate end must stay excluded."""
    model, pools, mols = _fitted(seed=11, m=12)
    res = calibrate_prior(pools, mols, r=model.r, grid=[.001, 1.0], strengths=[2.0], folds=3,
                          iters=25, max_loglik_drop=.1)
    assert .001 not in res['label_selection'].admissible
    assert res['a0'] == 1.0


def test_count_never_reaches_inference_through_the_coverage_check():
    """count_interval_coverage must infer with n latent; otherwise it measures nothing."""
    model, _, mols = _fitted(seed=10, m=12)
    truthful = count_interval_coverage(mols, a0=1.0, r=model.r, iters=30)
    shuffled = [(K, obs, mu, n) for (K, obs, mu, _), n in
                zip(mols, [m[3] for m in mols][::-1])]
    scrambled = count_interval_coverage(shuffled, a0=1.0, r=model.r, iters=30)
    # the posterior is identical either way; only the comparison against n changes
    assert truthful[0] != scrambled[0] or truthful[1] != scrambled[1]
