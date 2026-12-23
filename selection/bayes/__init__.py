"""Hierarchical Bayesian layer over the point-estimate selection pipeline.

The deployed selector estimates the latent reference field by Richardson-Lucy deconvolution and is
handed the reference count by the benchmark input file. Neither survives contact with a molecule a
chemist has just drawn: a point estimate carries no uncertainty, and no input file supplies a count.
This package replaces both with a posterior.

    count   log mu_m = beta' x_m,  eps_m ~ Gamma(r, r),  n_m | eps_m ~ Poisson(mu_m eps_m)
    field   lambda_mj | Lambda_m ~ Gamma(a0, a0 N_m / Lambda_m),     Lambda_m = mu_m eps_m
    data    w_mij | lambda ~ Poisson(kappa_mij lambda_mj),   y_mi = 1{sum_j w_mij >= 1}

The allocation counts make the coverage mechanism explicit: independent Poissons add, so
``Pr(y_i = 1) = 1 - exp(-sum_j kappa_ij lambda_j)`` is a consequence of the generative story rather
than an assumption, and Richardson-Lucy is its MAP limit with a flat prior and no count level.

    from bayes import cavi_field, fit_count_model, infer_molecule, select_ensemble
"""
from .count import CountModel, count_posterior_samples, eps_posterior, expected_count, \
    fit_count_model, nb_log_likelihood
from .field import FieldPosterior, cavi_field, elbo_field
from .generative import SyntheticMolecule, simulate_cohort, simulate_molecule, simulate_pool, \
    triangular_kernel
from .gig import GIG
from .joint import MoleculePosterior, infer_molecule, select_ensemble

__all__ = [
    'GIG', 'CountModel', 'FieldPosterior', 'MoleculePosterior', 'SyntheticMolecule',
    'cavi_field', 'count_posterior_samples', 'elbo_field', 'eps_posterior', 'expected_count',
    'fit_count_model', 'infer_molecule', 'nb_log_likelihood', 'select_ensemble',
    'simulate_cohort', 'simulate_molecule', 'simulate_pool', 'triangular_kernel',
]
