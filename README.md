# Conformer ensemble selection as posterior inference over a latent reference field

A molecule is not a single shape. It flexes between many low-energy three-dimensional
arrangements, called conformers, and which ones it can reach governs whether it binds a drug
target. Generative models propose candidates from a molecular graph cheaply, but everything
downstream — docking, free-energy calculation, synthesis — can only afford a handful, so a
benchmark accepts a fixed budget of `B` structures. Sampling is cheap and the budget is not, which
splits the task in two: propose broadly, then choose which `B` to return.

The second half is where the remaining benchmark gap lives. Pooling 16× oversampled candidates
covers **97.25%** of reference conformers on average, while the best generator returning its own `B`
samples covers **85.96%**.

This repository is the selection half. It holds a working point-estimate selector and the
hierarchical Bayesian model that replaces it.

## Why a posterior

Selecting well needs two latent quantities: **where** the unseen reference states lie, and **how
many** there are. The point-estimate pipeline estimates the first by maximum likelihood
(Richardson–Lucy deconvolution) and is *handed* the second by the benchmark input file. Neither is
satisfactory:

- a point estimate carries no uncertainty, so the selector cannot tell a confident ensemble from a
  guess;
- no input file supplies a reference count for a molecule a chemist has just drawn.

So the pipeline is being rewritten as a hierarchical Bayesian latent variable model, in which both
unknowns have posteriors and the coverage model is a consequence of the generative story rather than
an assumption.

## The model

Write `C_m = {c_m1, ..., c_mN}` for molecule `m`'s candidate pool, `x_m` for its covariates
(rotatable-bond count, heavy-atom count, intercept), and `kappa_mij = kappa(d(c_mi, c_mj))` for the
calibrated coverage kernel on symmetry-corrected heavy-atom RMSD.

**Count.** How many reference states exist is itself unknown, so it gets a prior learned across
molecules:

```
log mu_m = beta' x_m        eps_m ~ Gamma(r, r)        n_m | eps_m ~ Poisson(mu_m eps_m)
```

so `n_m` is marginally negative binomial. A shared-rate Poisson is badly overdispersed on these
pools; this is the per-molecule rate that fixes it, and it replaces the benchmark-supplied count.

**Field.** The references are a point process whose intensity lives on the pool. With
`Lambda_m = mu_m eps_m`,

```
lambda_mj | Lambda_m ~ Gamma(a0, a0 N_m / Lambda_m)
```

so the masses sum in expectation to `Lambda_m`, and the deployed pipeline's hard constraint
`sum_j lambda_j = n` becomes a prior the data may bend.

**Observation.** Allocation counts make the coverage mechanism explicit:

```
w_mij | lambda ~ Poisson(kappa_mij lambda_mj)        y_mi = 1{sum_j w_mij >= 1}
```

Independent Poissons add, so `Pr(y_mi = 1 | lambda) = 1 - exp(-sum_j kappa_mij lambda_mj)`. This is
exactly the coverage model the point-estimate pipeline posits, now *derived* rather than assumed,
which is the main modelling gain: the deconvolved quantity is a Poisson intensity with a likelihood
behind it. The label is observed on training molecules; on test molecules it is latent and the
frozen classifier's score enters as a measurement of it.

The latents are `beta, r, eps_m, lambda_mj, w_mij` and the unobserved test labels.

## Inference

Mean-field VI with `q(beta, r) prod_m q(eps_m) prod_j q(lambda_mj) prod_ij q(w_mij)`.

| Block | Update | Code |
|---|---|---|
| allocations `w` | multinomial in `j` with weights proportional to `kappa_ij exp(E[log lambda_j])`, truncated away from zero when `y_i = 1` | `selection/bayes/field.py` |
| field `lambda_j` | `Gamma(a0 + sum_i E[w_ij], a0 N E[1/Lambda] + sum_i kappa_ij)` | `selection/bayes/field.py` |
| count scale `eps_m` | generalised inverse Gaussian, `GIG(r + n - N a0, 2(r + mu), 2 a0 N sum_j E[lambda_j] / mu)` | `selection/bayes/gig.py` |
| regression `beta, r` | not conjugate; gradient ascent on the exact negative binomial marginal likelihood | `selection/bayes/count.py` |

The Gamma–Poisson pairing is conditionally conjugate, so the within-molecule updates are closed
form. One wrinkle worth naming: because the field prior puts `Lambda` in its *rate*, the complete
conditional for `eps` picks up both an `eps` and a `1/eps` term, so it leaves the Gamma family for
the GIG — still closed form, in Bessel-K ratios.

**Richardson–Lucy is the MAP limit.** At `a0 = 0` with no count level and the arithmetic rather than
geometric mean in the allocation weights, the field update *is* the multiplicative RL step, with
ratio `y_i / (1 - exp(-eta_i))` in place of RL's `eta_obs_i / eta_i`; both have the same fixed point
because the classifier score satisfies `p = 1 - exp(-eta_obs)`. The existing pipeline is therefore a
special case and a one-knob ablation, and
`selection/bayes/tests/test_field.py::test_map_limit_reproduces_unconstrained_richardson_lucy`
checks it numerically: the two agree to `2e-4` in coverage probability and to six digits in total
field mass.

**Decision rule.** Return the set maximising posterior expected coverage at budget
`B = 2 E_q[n_m]`. One honest caveat: the coverage objective is linear in `lambda`, so posterior
averaging alone reproduces the plug-in answer. What is new is the *inferred budget*, and the
risk-sensitive variant (`select_ensemble(..., risk=0.05)`) which maximises coverage of a lower
credible bound of the field instead of its mean, and so declines to spend budget on mass the data
has not pinned down.

## Layout

```
selection/
  bayes/                     the hierarchical model
    gig.py                   GIG moments, the count scale's complete conditional
    field.py                 CAVI for q(lambda) q(w), with the ELBO
    count.py                 negative binomial regression, q(eps), the count posterior
    joint.py                 alternating field/count inference, and the decision rule
    generative.py            draws from the generative process, for known ground truth
    synthetic_study.py       recovery, signal-degradation, calibration and misspecification arms
    tests/                   45 tests
  reference_field.py         the point-estimate field and greedy selector (the MAP limit)
  select_reference_field.py  RefSelect: the tunable selector, mu grid
  select_exact_coverage_pool.py, coverage_select.py, posthoc_precision.py
                             CovSelect: the coverage-only endpoint
  coverage_prior.py, train_candidate_quality.py, apply_candidate_quality.py
                             the frozen reference-likelihood classifier
  calibrate_coverage_kernel.py, calibrate_witness_redundancy.py
                             kappa(u) and rho(v), fitted once on disjoint training molecules
  gpu_rmsd.py, coverage_lab.py, aimnet_single_points.py, embedding_features.py
  select_diversity_baseline.py, gpu_evaluate_confs.py, paired_permol_table.py
  tests/                     30 tests for the point-estimate core
evaluate_confs.py            the benchmark evaluator: recall, precision and their AMR at 0.75 A
scripts/                     end-to-end drivers for the point-estimate results
```

## Data

GEOM-DRUGS, whose common evaluable test set has 999 molecules. Per molecule it supplies a SMILES
string, reference coordinates, and the recorded count `n`, from a handful to several hundred. For
each molecule a pool of roughly `16n` candidates is drawn from two frozen pre-trained generators and
pooled, filtered for non-finite coordinates, and reduced to a matrix of pairwise symmetry-corrected
heavy-atom RMSDs.

Each candidate carries features computable before any reference is seen: local pool density at
several radii, within-pool energy rank, and summaries of predicted energy and atomic forces from two
frozen interatomic potentials. On training molecules each candidate receives
`y_i = 1{min_g d(c_i, g) < tau}` with `tau = 0.75 A`. Fitting uses 164,312 proposals from 2,000
molecules in five molecule-grouped folds, so no molecular graph is shared with the test set; kernel
and redundancy calibration use a disjoint 2,000 molecules. Held out are three chemically distinct
benchmarks with no GEOM overlap (pepconf, QMugs, Platinum) and four molecules whose references were
regenerated with CREST, giving counts from 2 to 774 with no shared pipeline origin.

Limitations worth stating: references come from a conformer search rather than experiment, so `n`
reflects a protocol as much as a molecule; coverage is a hard threshold on a continuous distance;
and candidates are not missing at random.

## Where the point estimate stands

GEOM-DRUGS test set, 0.75 Å, every method returning `B = 2n` (mean / median across molecules). This
is the comparison the posterior has to match while removing the oracle count.

| Method (budget 2n) | Recall ↑ | Precision ↑ |
|---|---|---|
| Best raw generator (DMT-L) | 85.96 / 92.22 | 67.63 / 71.25 |
| Uniform random, same pool | 80.17 / 85.28 | 66.20 / 71.01 |
| k-medoids, same pool | 86.56 / 93.00 | 66.76 / 71.43 |
| Point-estimate selector, coverage | **91.33 / 98.36** | 55.52 / 50.00 |
| Point-estimate selector, balanced | 88.79 / 96.00 | **70.96 / 75.00** |
| Pool ceiling (all candidates) | 97.25 / 100.0 | — |

The returned *count* is matched across methods, but the selectors draw a much larger candidate pool
first, so this is not an equal-compute comparison.

## Install and run

```bash
conda env create -f environment.yml
conda activate conformer-selection
cp .env.example .env     # then edit the paths
```

The model and both test suites run on CPU:

```bash
cd selection
python -m pytest tests bayes/tests -q          # 75 tests
python -m bayes.synthetic_study --out ../studies/synthetic_study_seed0.json
```

The selector CLIs require a CUDA GPU (`gpu_rmsd.py` and the selection drivers allocate on `cuda`).
`PROJECT_ROOT` is this directory and `COVERAGE_LAB` holds the candidate pools and their cached RMSD
matrices; the point-estimate results are reproduced by the drivers in `scripts/`.

## Evaluation plan

**Synthetic, known ground truth.** Drawing `beta`, `Lambda_m`, `lambda_mj` and reference sets from
the generative process gives a target the model must recover: posterior error for `lambda` falling
with pool size, frequentist coverage of the 90% credible interval for `n_m` near nominal, and the
posterior beating Richardson–Lucy as the per-candidate signal degrades. A misspecification arm, with
references drawn through an intensity the inference kernel cannot represent, measures how it fails.
All four are in `synthetic_study.py`. A committed run is in
[`studies/synthetic_study_seed0.json`](studies/synthetic_study_seed0.json) (44 s, 12 molecules per
cell, 120 for the calibration arm — small, so read it as a first measurement rather than a result):

*Field recovery improves with pool size*, as it should — coverage RMSE 0.0954 → 0.0832 → 0.0814 for
pools of 60 → 120 → 240 candidates.

*The posterior overtakes Richardson–Lucy as the score degrades.* `signal` scales how informative the
per-candidate measurement is; recall is the true expected recall of the returned ensemble under the
true field.

| `signal` | posterior recall | RL recall | gain | posterior RMSE | RL RMSE |
|---|---|---|---|---|---|
| 1.0 | 0.848 | 0.882 | −3.41 pts | 0.085 | 0.001 |
| 0.6 | 0.867 | 0.838 | +2.91 pts | 0.115 | 0.101 |
| 0.3 | 0.905 | 0.854 | **+5.11 pts** | 0.152 | 0.178 |
| 0.1 | 0.883 | 0.834 | +4.89 pts | 0.190 | 0.225 |

The crossover is the point of the exercise, and the first row is the honest cost: against a noiseless
score Richardson–Lucy is near-exact and the prior only gets in the way.

*The count is the weak spot.* With the count never shown to the selector, the negative binomial
regression's own 90% interval covers 83% of held-out molecules, but the **posterior interval covers
only 38%**, and the inferred count is biased low (median 19.2 against a true 27.0, median absolute
error 9.4). That is the risk named below, measured: the field contributes `N` Gamma factors to
`Lambda` against the count's single Poisson one, so for `N >> n` the field dominates and drags the
budget down with it. Fixing it is the next piece of work, not a detail.

*Misspecification degrades rather than explodes.* Drawing labels through a kernel half as wide as the
one inference assumes raises coverage RMSE to 0.142 and total-mass error to 0.63.

**Real data.** On the 999-molecule test set with molecule-disjoint training: held-out predictive log
likelihood of the labels, used to set `a0` and the kernel bandwidth; calibration of the posterior for
`n_m` against the recorded count, by rotatable-bond group; end-to-end recall and precision at
`B = 2 n_hat` with the *inferred* count, against the same selector given the oracle count; and an
ablation changing only the inference. Stress tests: the reduced-budget grid at 1× and 0.5×, the
out-of-distribution sets, and the CREST molecules.

**Model criticism.** A posterior predictive check with the number of distinct reference states a
returned ensemble covers as the discrepancy statistic. This has teeth: a model can pass every
group-level summary while failing at the molecule level, and that failure — right on average and
wrong on the spread — would be fatal here, since the budget depends on the tail.

## Status

Complete: the candidate pools, the frozen classifier, the calibrated kernel, the point-estimate field
and greedy selector, and the evaluation harness behind the table above.

Implemented here: the generative process, the field CAVI with its ELBO, the GIG count scale, the
negative binomial count regression, alternating joint inference, the posterior-budget and
risk-sensitive decision rules, and the four-arm synthetic study — with 45 tests covering the
conjugate updates, the Richardson–Lucy limit, moment identities against quadrature, and parameter
recovery.

Remaining: recalibrating the count block, which the synthetic study above shows is biased low and
badly under-covering — the `-N a0` exponent in `q(eps)` is the term to attack, and `a0` should be set
by held-out predictive likelihood rather than fixed at 1; SVI over the full training set for
`beta, r`; fitting on the real pools and measuring the cost of replacing the oracle `n` with `n_hat`;
deriving the redundancy correction from the posterior rather than calibrating it by hand; and the
posterior predictive check. The main risk was always a count accurate on average but miscalibrated in
the tail, where the budget decision is most sensitive. It is currently miscalibrated and not accurate
on average either, so it is the open problem, not a solved one.

## Provenance

`evaluate_confs.py` is derived from
[gcorso/torsional-diffusion](https://github.com/gcorso/torsional-diffusion) so that the metrics match
the benchmark's own evaluator; `LICENSE` is that project's MIT license, retained. The generators are
used as released and are not vendored here: ET-Flow
([shenoynikhil/ETFlow](https://github.com/shenoynikhil/ETFlow)), torsional diffusion and PG-TD
([gcorso/torsional-diffusion](https://github.com/gcorso/torsional-diffusion)), DMT-L
([acharkq/NExT-Mol](https://github.com/acharkq/NExT-Mol)); potentials
[AceFF](https://huggingface.co/Acellera/AceFF-1.1) and
[AIMNet2](https://github.com/isayevlab/aimnet2); dataset
[GEOM](https://github.com/learningmatter-mit/geom) (Axelrod and Gómez-Bombarelli, *Scientific Data*
9(1):185, 2022). No data, pools, checkpoints or fitted artifacts are distributed here; pools are
pickled dictionaries `{corrected_smiles: [RDKit Mol, ...]}`.
