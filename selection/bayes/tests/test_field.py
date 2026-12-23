import numpy as np
import pytest
import torch

from bayes.field import cavi_field, elbo_field, log1mexp
from bayes.generative import simulate_pool, triangular_kernel

DEV = torch.device('cpu')
DT = torch.float64


def _pool(n=120, seed=0, cutoff=1.0):
    rng = np.random.default_rng(seed)
    K, pos = simulate_pool(rng, n, dim=2, spread=1.0, cutoff=cutoff, device=DEV, dtype=DT)
    return K, pos


def _true_prob(K, lam):
    return -torch.expm1(-(K @ lam))


def test_log1mexp_is_accurate_at_both_ends():
    x = torch.tensor([1e-9, 1e-4, .5, 5.0, 40.0], dtype=DT)
    assert torch.allclose(log1mexp(x), torch.log1p(-torch.exp(-x.double())), atol=1e-12)
    assert torch.isfinite(log1mexp(x)).all()


def test_kernel_is_one_at_zero_and_vanishes_past_the_cutoff():
    D = torch.tensor([[0.0, .5, 1.5]], dtype=DT)
    k = triangular_kernel(D, cutoff=1.0)
    assert k[0, 0] == pytest.approx(1.0)
    assert k[0, 1] == pytest.approx(.5)
    assert k[0, 2] == 0.0


def test_elbo_is_nondecreasing_under_cavi():
    """Both blocks are at their complete conditional, so coordinate ascent cannot go downhill."""
    K, _ = _pool(100, seed=1)
    rng = np.random.default_rng(1)
    lam = torch.as_tensor(rng.gamma(1.0, 2.0 / 100, size=100), dtype=DT)
    obs = _true_prob(K, lam)
    post = cavi_field(K, obs, a0=1.0, e_inv_Lambda=50.0, iters=60)
    trace = np.asarray(post.elbo)
    assert len(trace) > 5
    assert np.all(np.diff(trace) > -1e-8), f'largest decrease {np.diff(trace).min():.3e}'


def test_posterior_mass_concentrates_near_a_planted_spike():
    """The field is identified only up to what the kernel resolves, so score a neighbourhood."""
    K, pos = _pool(150, seed=2)
    spike = int(torch.argmin(pos.norm(dim=1)))          # a candidate in the dense centre
    lam = torch.zeros(150, dtype=DT)
    lam[spike] = 3.0
    obs = _true_prob(K, lam)
    post = cavi_field(K, obs, a0=0.0, e_inv_Lambda=0.0, geometric_mean=False, iters=300)
    near = (pos - pos[spike]).norm(dim=1) < .5
    frac = float(post.mean[near].sum() / post.mean.sum())
    assert frac > .8, f'only {frac:.2f} of the recovered mass sits near the spike'
    assert post.total_mass == pytest.approx(3.0, rel=.25)


def test_zero_labels_drive_the_field_to_zero():
    K, _ = _pool(80, seed=3)
    obs = torch.zeros(80, dtype=DT)
    post = cavi_field(K, obs, a0=0.0, e_inv_Lambda=0.0, iters=50)
    assert post.total_mass < 1e-6


def test_map_limit_reproduces_unconstrained_richardson_lucy():
    """RL is this block at a0 = 0 with no count level and the arithmetic mean in the weights.

    The deployed ``deconvolve`` additionally renormalises the field to the supplied count each step,
    so the comparison is against the same multiplicative update without that constraint. Both fixed
    points must reproduce the observed coverage probabilities.
    """
    K, _ = _pool(100, seed=4)
    rng = np.random.default_rng(4)
    lam_true = torch.as_tensor(rng.gamma(1.0, 3.0 / 100, size=100), dtype=DT)
    p = _true_prob(K, lam_true)

    eta_obs = -torch.log1p(-p.clamp(max=1 - 1e-12))     # the quantity RL deconvolves
    lam_rl = torch.full((100,), .01, dtype=DT)
    colsum = K.sum(0)
    for _ in range(20000):                              # both updates converge slowly
        pred = (K @ lam_rl).clamp_min(1e-12)
        lam_rl = lam_rl * (K @ (eta_obs / pred)) / colsum

    post = cavi_field(K, p, a0=0.0, e_inv_Lambda=0.0, geometric_mean=False, iters=20000, tol=1e-14)
    cov_rl = -torch.expm1(-(K @ lam_rl))
    cov_cavi = post.coverage_probability(K)
    # the two agree with each other an order of magnitude more tightly than either reproduces p,
    # which nonnegativity stops them reaching exactly
    assert float((cov_cavi - cov_rl).abs().max()) < 1e-3
    assert float((cov_rl - p).abs().max()) < 5e-3
    assert float((cov_cavi - p).abs().max()) < 5e-3
    assert post.total_mass == pytest.approx(float(lam_rl.sum()), rel=1e-3)


def test_count_prior_pulls_the_total_mass_toward_lambda():
    """With a0 > 0 the prior sum_j E[lambda_j] = Lambda is a prior the data may bend, not a clamp."""
    K, _ = _pool(100, seed=5)
    rng = np.random.default_rng(5)
    lam = torch.as_tensor(rng.gamma(1.0, 4.0 / 100, size=100), dtype=DT)
    obs = _true_prob(K, lam)
    loose = cavi_field(K, obs, a0=.05, e_inv_Lambda=1 / 40.0, n_candidates=100, iters=200)
    tight = cavi_field(K, obs, a0=20.0, e_inv_Lambda=1 / 40.0, n_candidates=100, iters=200)
    assert abs(tight.total_mass - 40.0) < abs(loose.total_mass - 40.0)


def test_soft_scores_and_hard_labels_agree_on_what_the_kernel_resolves():
    """Binary labels are a coarse measurement of the same field, so compare the smoothed quantity.

    Nearby candidates trade raw mass freely, which is why the per-candidate field agrees only
    loosely while the coverage probability the selector actually consumes agrees closely. Both also
    have to recover the true coverage probability.
    """
    K, _ = _pool(140, seed=6)
    rng = np.random.default_rng(6)
    lam = torch.as_tensor(rng.gamma(1.0, 3.0 / 140, size=140), dtype=DT)
    prob = _true_prob(K, lam)
    y = torch.as_tensor(rng.random(140), dtype=DT).lt(prob).to(DT)
    soft = cavi_field(K, prob, a0=1.0, e_inv_Lambda=1 / 3.0, n_candidates=140, iters=400)
    hard = cavi_field(K, y, a0=1.0, e_inv_Lambda=1 / 3.0, n_candidates=140, iters=400)
    cov_soft = soft.coverage_probability(K).numpy()
    cov_hard = hard.coverage_probability(K).numpy()
    truth = prob.numpy()
    assert float(np.corrcoef(cov_soft, cov_hard)[0, 1]) > .9
    assert float(np.corrcoef(cov_soft, truth)[0, 1]) > .85
    assert float(np.corrcoef(cov_hard, truth)[0, 1]) > .85
    assert soft.total_mass == pytest.approx(hard.total_mass, rel=.15)


def test_credible_interval_brackets_the_posterior_mean():
    K, _ = _pool(60, seed=7)
    rng = np.random.default_rng(7)
    lam = torch.as_tensor(rng.gamma(1.0, 2.0 / 60, size=60), dtype=DT)
    post = cavi_field(K, _true_prob(K, lam), a0=1.0, e_inv_Lambda=.5, n_candidates=60, iters=100)
    lo, hi = post.credible_interval(.05, .95)
    mean = post.mean.numpy()
    assert (lo <= mean + 1e-12).all() and (mean <= hi + 1e-12).all()
    assert (hi > lo).all()


def test_posterior_variance_is_reported_and_positive():
    K, _ = _pool(50, seed=8)
    post = cavi_field(K, torch.full((50,), .5, dtype=DT), a0=1.0, e_inv_Lambda=.5,
                      n_candidates=50, iters=40)
    assert (post.var > 0).all()
    assert torch.allclose(post.var, post.alpha / post.beta ** 2)


def test_rejects_mismatched_shapes():
    K, _ = _pool(20, seed=9)
    with pytest.raises(ValueError):
        cavi_field(K, torch.ones(19, dtype=DT))
    with pytest.raises(ValueError):
        cavi_field(K[:, :5], torch.ones(20, dtype=DT))
    with pytest.raises(ValueError):
        cavi_field(K, torch.ones(20, dtype=DT), a0=-1.0)


def test_elbo_helper_agrees_with_the_tracked_trace():
    K, _ = _pool(70, seed=10)
    obs = torch.full((70,), .4, dtype=DT)
    post = cavi_field(K, obs, a0=1.0, e_inv_Lambda=.3, n_candidates=70, iters=25)
    again = elbo_field(K, obs, post, a0=1.0, e_inv_Lambda=.3, n_candidates=70)
    assert again == pytest.approx(post.elbo[-1], rel=1e-12)
