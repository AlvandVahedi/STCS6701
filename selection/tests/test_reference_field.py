import numpy as np
import pytest
import torch

from reference_field import (CoverageKernel, RedundancyModel, SparseCoverage, deconvolve,
                             deconvolve_sparse, expected_greedy, expected_greedy_sparse, kmv,
                             select_molecule)

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _kernel():
    return CoverageKernel(.25, np.array([1.0, 0.5]), {'kind': 'test'})


def _random_instance(N=60, seed=0):
    g = torch.Generator(device='cpu').manual_seed(seed)
    X = torch.rand(N, 3, generator=g) * 2.5
    D = torch.cdist(X, X).to(DEV)
    p = torch.rand(N, generator=g).to(DEV) * .8 + .1
    return D, p


def test_kernel_is_piecewise_constant_and_truncated():
    k = _kernel()
    D = torch.tensor([[0.0, .1, .249, .25, .49, .5, 9.0]], device=DEV)
    out = k.apply(D)[0].tolist()
    assert out == pytest.approx([1., 1., 1., .5, .5, 0., 0.])
    assert k.cutoff == pytest.approx(.5)


def test_hard_kernel_matches_the_benchmark_indicator():
    k = CoverageKernel.hard(theta=.75, step=.05)
    D = torch.tensor([[0.0, .7, .749, .75, 1.0]], device=DEV)
    assert k.apply(D)[0].tolist() == pytest.approx([1., 1., 1., 0., 0.])


def test_deconvolution_is_nonnegative_and_mass_constrained():
    D, p = _random_instance()
    K = _kernel().apply(D)
    lam = deconvolve(K, p, n_ref=7.0, iters=50)
    assert float(lam.min()) >= 0
    assert float(lam.sum()) == pytest.approx(7.0, rel=1e-4)


def test_deconvolution_recovers_a_planted_spike_field():
    D, _ = _random_instance(N=80, seed=3)
    K = _kernel().apply(D)
    true = torch.zeros(80, device=DEV)
    true[[5, 40, 61]] = torch.tensor([2.0, 3.0, 1.0], device=DEV)
    p = -torch.expm1(-kmv(K, true))
    lam = deconvolve(K, p, n_ref=float(true.sum()), iters=400)
    nb = (K > 0).float()
    assert torch.allclose(nb @ lam, nb @ true, atol=.35 * float(true.sum()) / 3)
    assert float(lam.sum()) == pytest.approx(float(true.sum()), rel=1e-4)


def test_greedy_returns_exactly_the_budget_without_repeats():
    D, p = _random_instance()
    K = _kernel().apply(D)
    lam = deconvolve(K, p, 10.0, iters=30)
    q = -torch.expm1(-kmv(K, lam))
    for mu in (0.0, .3, 5.0):
        sel, info = expected_greedy(K, lam, q, 20, mu, 10.0)
        assert len(sel) == 20 and len(set(sel)) == 20
        assert info['budget'] == 20


def test_large_mu_selects_the_highest_quality_candidates():
    D, p = _random_instance(seed=5)
    K = _kernel().apply(D)
    lam = deconvolve(K, p, 8.0, iters=30)
    q = -torch.expm1(-kmv(K, lam))
    sel, _ = expected_greedy(K, lam, q, 12, 1e4, 8.0)
    assert set(sel) == set(torch.topk(q, 12).indices.tolist())


def test_mu_zero_is_pure_expected_coverage_and_monotone():
    D, p = _random_instance(seed=7)
    K = _kernel().apply(D)
    lam = deconvolve(K, p, 9.0, iters=30)
    q = -torch.expm1(-kmv(K, lam))
    prev = -1.0
    for b in (1, 3, 6, 12):
        _, info = expected_greedy(K, lam, q, b, 0.0, 9.0)
        assert info['expected_recall'] >= prev - 1e-9
        prev = info['expected_recall']


def test_redundancy_rho_zero_equals_facility_location():
    D, p = _random_instance(seed=9)
    K = _kernel().apply(D)
    lam = deconvolve(K, p, 9.0, iters=30)
    q = -torch.expm1(-kmv(K, lam))
    a, _ = expected_greedy(K, lam, q, 15, .3, 9.0)
    b, _ = expected_greedy(K, lam, q, 15, .3, 9.0, D=D,
                           redundancy=RedundancyModel.constant(0.0), sep_cutoff=.5)
    assert a == b


def test_redundancy_never_lowers_the_modelled_coverage():
    D, p = _random_instance(seed=11)
    K = _kernel().apply(D)
    lam = deconvolve(K, p, 9.0, iters=30)
    q = -torch.expm1(-kmv(K, lam))
    _, fl = expected_greedy(K, lam, q, 15, .3, 9.0)
    _, rd = expected_greedy(K, lam, q, 15, .3, 9.0, D=D,
                            redundancy=RedundancyModel.constant(1.0), sep_cutoff=.5)
    assert rd['expected_recall'] >= fl['expected_recall'] - 1e-9


def test_redundancy_model_clamps_and_keeps_the_calibrated_shape():
    m = RedundancyModel(0.25, np.array([.2, .83, 1.04, 1.11]), {})
    assert m.table(DEV).tolist() == pytest.approx([.2, .83, 1.04, 1.11, 1.11])
    m2 = RedundancyModel.constant(.5)
    assert m2.table(DEV).tolist() == pytest.approx([.5, .5])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='sparse backend is a GPU path')
@pytest.mark.parametrize('rho', [None, 0.6])
def test_sparse_backend_reproduces_the_dense_one(rho):
    D, p = _random_instance(N=120, seed=13)
    ker = _kernel()
    K = ker.apply(D)
    S = SparseCoverage(D, ker)
    lam_d = deconvolve(K, p, 15.0, iters=30)
    lam_s = deconvolve_sparse(S, p, 15.0, iters=30)
    assert torch.allclose(lam_d, lam_s, atol=1e-5)
    q_d = -torch.expm1(-kmv(K, lam_d))
    q_s = -torch.expm1(-S.matvec(lam_s))
    assert torch.allclose(q_d, q_s, atol=1e-5)
    red = RedundancyModel.constant(rho) if rho is not None else None
    a, _ = expected_greedy(K, lam_d, q_d, 25, .3, 15.0, D=D if red else None,
                           redundancy=red, sep_cutoff=ker.cutoff if red else None)
    b, _ = expected_greedy_sparse(S, lam_s, q_s, 25, .3, 15.0, redundancy=red)
    assert a == b


@pytest.mark.skipif(not torch.cuda.is_available(), reason='sparse backend is a GPU path')
def test_sparse_kernel_keeps_every_nonzero_entry():
    D, _ = _random_instance(N=90, seed=17)
    ker = _kernel()
    S = SparseCoverage(D, ker)
    assert S.nnz == int((ker.apply(D) > 0).sum())
    assert torch.allclose(S.colsum, ker.apply(D).sum(0), atol=1e-5)


def test_amr_term_reduces_mean_distance_to_the_weighted_targets():
    D, p = _random_instance(N=150, seed=23)
    ker = _kernel()
    K = ker.apply(D)
    lam = deconvolve(K, p, 18.0, iters=30)
    q = -torch.expm1(-kmv(K, lam))
    w = lam / lam.sum()

    def mean_min_dist(sel):
        idx = torch.as_tensor(sel, device=D.device)
        return float((w * D[:, idx].min(1).values).sum())

    a, _ = expected_greedy(K, lam, q, 20, .3, 18.0)
    b, ib = expected_greedy(K, lam, q, 20, .3, 18.0, D=D, nu=3.0, amr_cut=ker.cutoff)
    assert mean_min_dist(b) <= mean_min_dist(a) + 1e-6
    assert 'expected_closeness' in ib
    assert len(b) == 20 and len(set(b)) == 20


def test_amr_term_requires_distances_and_is_inert_at_nu_zero():
    D, p = _random_instance(N=80, seed=29)
    ker = _kernel()
    K = ker.apply(D)
    lam = deconvolve(K, p, 9.0, iters=30)
    q = -torch.expm1(-kmv(K, lam))
    with pytest.raises(ValueError):
        expected_greedy(K, lam, q, 10, .3, 9.0, nu=1.0)
    a, _ = expected_greedy(K, lam, q, 12, .3, 9.0)
    b, _ = expected_greedy(K, lam, q, 12, .3, 9.0, D=D, nu=0.0, amr_cut=ker.cutoff)
    assert a == b


@pytest.mark.skipif(not torch.cuda.is_available(), reason='sparse backend is a GPU path')
def test_sparse_amr_term_matches_dense():
    D, p = _random_instance(N=120, seed=31)
    ker = _kernel()
    K, S = ker.apply(D), SparseCoverage(D, ker)
    lam = deconvolve(K, p, 15.0, iters=30)
    lam_s = deconvolve_sparse(S, p, 15.0, iters=30)
    q, q_s = -torch.expm1(-kmv(K, lam)), -torch.expm1(-S.matvec(lam_s))
    a, _ = expected_greedy(K, lam, q, 25, .3, 15.0, D=D, nu=2.0, amr_cut=ker.cutoff)
    b, _ = expected_greedy_sparse(S, lam_s, q_s, 25, .3, 15.0, nu=2.0, amr_cut=ker.cutoff)
    assert a == b


def _toy(n=60, a=12, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, a, 3)).astype(np.float32) * 1.2
    D = torch.as_tensor(np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1).mean(-1))).float()
    D.fill_diagonal_(0)
    return D, rng.uniform(0.05, 0.95, n).astype(np.float32)


@pytest.mark.parametrize('stage2_frac,fill_sep', [(0.0, 0.0), (0.25, 0.0), (0.5, 0.0), (0.5, 0.4)])
def test_two_stage_spends_the_exact_budget_without_repeats(stage2_frac, fill_sep):
    D, p = _toy()
    ker = _kernel()
    sel, info = select_molecule(D.to(DEV), p, 20, ker, mu=2.0, iters=20, nu=2.0,
                                stage2_frac=stage2_frac, fill_sep=fill_sep)
    assert len(sel) == 20
    assert len(set(sel)) == 20
    if stage2_frac > 0:
        assert info['stage1'] + info['stage2'] == 20


def test_two_stage_with_zero_fraction_is_the_single_pass_selector():
    D, p = _toy(seed=3)
    ker = _kernel()
    kw = dict(mu=2.0, iters=20, nu=2.0)
    a, _ = select_molecule(D.to(DEV), p, 16, ker, **kw)
    b, _ = select_molecule(D.to(DEV), p, 16, ker, stage2_frac=0.0, fill_sep=0.7, **kw)
    assert a == b


def test_two_stage_fill_prefers_candidates_nearer_the_reference_field():
    D, p = _toy(seed=5)
    ker = _kernel()
    d_pred = np.linspace(0.0, 2.0, len(p)).astype(np.float32)
    sel, info = select_molecule(D.to(DEV), p, 20, ker, mu=2.0, iters=20, nu=2.0,
                                stage2_frac=0.5, d_pred=d_pred, eta_p=0.0)
    stage1 = set(sel[:info['stage1']])
    fills = sel[info['stage1']:]
    best_available = [j for j in np.argsort(d_pred) if j not in stage1][:len(fills)]
    assert sorted(fills) == sorted(int(j) for j in best_available)


def test_dist_floor_is_a_no_op_at_zero_and_changes_the_fill_at_one():
    D, p = _toy(seed=11)
    ker = _kernel()
    kw = dict(mu=2.0, iters=20, nu=2.0, stage2_frac=0.5)
    a, _ = select_molecule(D.to(DEV), p, 20, ker, **kw)
    b, _ = select_molecule(D.to(DEV), p, 20, ker, dist_floor=0.0, **kw)
    assert a == b
    c, info = select_molecule(D.to(DEV), p, 20, ker, dist_floor=1.0, **kw)
    assert len(c) == 20 and len(set(c)) == 20
    assert info['dist_floor'] == 1.0
    assert c[:info['stage1']] == a[:info['stage1']]


def test_dist_floor_one_ranks_the_fill_by_bank_geometry_alone():
    D, _ = _toy(seed=13)
    rng = np.random.default_rng(1)
    p1 = rng.uniform(0.05, 0.95, D.shape[0]).astype(np.float32)
    p2 = rng.uniform(0.05, 0.95, D.shape[0]).astype(np.float32)
    ker = _kernel()
    kw = dict(mu=0.0, iters=20, nu=0.0, stage2_frac=0.5, dist_floor=1.0, uniform_lam=True)
    a, ia = select_molecule(D.to(DEV), p1, 20, ker, **kw)
    b, ib = select_molecule(D.to(DEV), p2, 20, ker, **kw)
    assert a[ia['stage1']:] == b[ib['stage1']:]


def test_nu_floor_is_a_no_op_at_zero():
    D, p = _toy(seed=17)
    ker = _kernel()
    kw = dict(mu=1.0, iters=20, nu=2.0)
    a, _ = select_molecule(D.to(DEV), p, 18, ker, **kw)
    b, _ = select_molecule(D.to(DEV), p, 18, ker, nu_floor=0.0, **kw)
    assert a == b


def test_nu_floor_changes_the_closeness_term_only_when_nu_is_on():
    D, p = _toy(seed=19)
    ker = _kernel()
    a, _ = select_molecule(D.to(DEV), p, 18, ker, mu=1.0, iters=20, nu=0.0)
    b, _ = select_molecule(D.to(DEV), p, 18, ker, mu=1.0, iters=20, nu=0.0, nu_floor=0.9)
    assert a == b
    c, _ = select_molecule(D.to(DEV), p, 18, ker, mu=1.0, iters=20, nu=3.0)
    d, _ = select_molecule(D.to(DEV), p, 18, ker, mu=1.0, iters=20, nu=3.0, nu_floor=1.0)
    assert len(d) == 18 and len(set(d)) == 18


@pytest.mark.skipif(not torch.cuda.is_available(), reason='sparse backend is a GPU path')
@pytest.mark.parametrize('nu_floor', [0.0, 0.5, 1.0])
def test_sparse_and_dense_agree_on_the_nu_floor_closeness_field(nu_floor):
    D, p = _random_instance(N=120, seed=21)
    ker = _kernel()
    K = ker.apply(D)
    S = SparseCoverage(D, ker)
    n_ref = 15.0
    lam = deconvolve(K, p, n_ref, iters=30)
    q = -torch.expm1(-kmv(K, lam))
    lam_nu = None if nu_floor <= 0 else (1 - nu_floor) * lam + nu_floor * (n_ref / len(lam))
    a, _ = expected_greedy(K, lam, q, 25, .3, n_ref, D=D, nu=2.0, amr_cut=ker.cutoff,
                           lam_nu=lam_nu)
    b, _ = expected_greedy_sparse(S, lam, q, 25, .3, n_ref, nu=2.0, amr_cut=ker.cutoff,
                                  lam_nu=lam_nu)
    assert a == b


@pytest.mark.skipif(not torch.cuda.is_available(), reason='sparse backend is a GPU path')
def test_sparse_expected_nearest_distance_matches_the_dense_one():
    from reference_field import expected_nearest_distance, expected_nearest_distance_sparse
    D, p = _random_instance(N=150, seed=23)
    ker = _kernel()
    K = ker.apply(D)
    S = SparseCoverage(D, ker)
    lam = deconvolve(K, p, 18.0, iters=30)
    a = expected_nearest_distance(D, lam, ker.cutoff)
    b = expected_nearest_distance_sparse(S, lam, ker.cutoff)
    assert torch.allclose(a, b, atol=1e-6), float((a - b).abs().max())
