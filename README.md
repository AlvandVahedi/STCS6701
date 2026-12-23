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
| count scale `eps_m` | generalised inverse Gaussian, `GIG(r + n - m0, 2(r + mu), 2 m0 sum_j E[lambda_j] / mu)` | `selection/bayes/gig.py` |
| regression `beta, r` | not conjugate; gradient ascent on the exact negative binomial marginal likelihood | `selection/bayes/count.py` |
| `a0`, `m0` | held-out predictive likelihood of the labels, then held-out coverage of the interval for `n` | `selection/bayes/calibrate.py` |

The Gamma–Poisson pairing is conditionally conjugate, so the within-molecule updates are closed
form. One wrinkle worth naming: because the field prior puts `Lambda` in its *rate*, the complete
conditional for `eps` picks up both an `eps` and a `1/eps` term, so it leaves the Gamma family for
the GIG — still closed form, in Bessel-K ratios.

`m0` is the number of pseudo-observations of `Lambda` the field prior contributes to `q(eps)`.
Written exactly as specified the model has `m0 = N a0`; the section below is about why that is
wrong and what replaces it.

## Three things the count block got wrong

The field half of this model worked more or less immediately. The count half did not, and fixing it
turned up one implementation bug, one numerical one, and one mistake in the model as specified.
All three were found by measurement rather than by rereading the derivation, and the tests that
pin them down are the ones worth looking at first.

**1. `n` is a leaf, so an unobserved count marginalises away entirely.** The field prior depends on
`Lambda = mu eps`, not on `n`, and nothing else is downstream of `n`. So on a test molecule the
whole Poisson factor integrates to 1, removing the `eps**n` term *and* the `e**(-mu eps)` rate term
with it: `q(eps) = GIG(r - m0, 2r, ...)`, not `GIG(r + E[n] - m0, 2(r + mu), ...)`. Substituting
`E_q[n]` for `n` is not a mean-field update of a latent variable, it is the model's own prediction
re-entered as data, and iterating `E_q[n] = mu E_q[eps]` makes that a feedback loop.

**2. The GIG moments cancelled themselves away.** `E[1/x] = sqrt(a/b) K_{p+1}/K_p - 2p/b` is
algebraically correct and numerically useless at the order a real pool produces — `p = r + n - m0`
runs to thousands, where the two terms are huge and nearly equal, so the result is noise and can
come out negative. The equivalent `E[1/x] = sqrt(a/b) K_{p-1}/K_p` never subtracts. `kve` also
overflows to `inf` at high order, where `inf - inf` gave a silent nan in `E[log x]`. Both are now
checked against quadrature at `p = 13012`.

**3. The prior strength grows with the pool, which is backwards.** This is the real mistake. With
`m0 = N a0`, a 10× oversampled pool pulls `Lambda` ten times harder, so `q(eps)` ends up doing
nothing but repeating `mu`. A bigger pool should inform the field better, not constrain the count
more tightly — and the direction of the effect is the proof:

| | N = 120 | N = 480 |
|---|---|---|
| 90% interval coverage at `m0 = N a0` | 0.475 | **0.417** |
| 90% interval coverage at `m0 = 2` | 0.858 | 0.933 |

Coverage *falls* as the pool grows under the model's own parameterisation, and one absolute `m0`
works at both sizes. On the real 10× pool, where `N` runs from 549 to 3823, `m0 = N a0` drove
interval coverage to **0.000** and left the inferred count *anti*-correlated with the truth
(Spearman −0.93).

**What this means for tuning `a0`.** Held-out label likelihood is the right criterion for `a0` and
it is implemented here, but on its own it cannot fix the count: over the useful range the curve is
nearly flat — two orders of magnitude in `a0` move it by a few hundredths of a nat — while interval
coverage swings forty points. While `m0` was tied to `N a0` the two criteria genuinely disagreed, by
several paired standard errors. Freeing `m0` dissolves the conflict rather than trading it off:
each knob is then identified by the criterion that can see it, and on simulated cohorts the label
likelihood's own choice of `a0 = 1` calibrates fine. `calibrate_prior` does both stages, and neither
sees the test set.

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
    field.py                 CAVI for q(lambda) q(w), with the ELBO and held-out row masking
    count.py                 negative binomial regression, q(eps), the count posterior
    calibrate.py             a0 by held-out label likelihood, m0 by held-out count coverage
    joint.py                 alternating field/count inference, and the decision rule
    generative.py            draws from the generative process, for known ground truth
    synthetic_study.py       recovery, signal-degradation, calibration and misspecification arms
    tests/                   70 tests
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
experiments/
  dmtl_shard_eval.py         the real-pool experiment: 2n from 10n against the generator's own 2n
studies/                     committed runs of both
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

## On a real 10x DMT-L pool

The table above is the published point-estimate pipeline on GEOM-DRUGS test. The question this
repository is actually for is narrower and harder: on one held-out shard of a fresh pool, does
*choosing* `2n` out of `10n` beat the generator *returning* its own `2n`?

`experiments/dmtl_shard_eval.py` answers it on shard 59 of a DMT-L pool over GEOM-DRUGS training
molecules with at least 10 rotatable bonds -- 95 molecules with 56 to 893 reference conformers,
pools of 549 to 8811 candidates (10n generated, less a small validity and stereo filter).
Everything fitted comes from shards 57 and 58: the coverage kernel (support 1.98 A), the
reference-likelihood classifier (651,770 candidates over 197 molecules, molecule-grouped 5-fold
AUC 0.831, average precision 0.782), the count model and its covariates, and both calibration
stages. No molecular graph is shared with the test shard.

| arm (B = 2n) | COV-R | AMR-R | COV-P | AMR-P | paired COV-R gain |
|---|---|---|---|---|---|
| **DMT-L's own 2n** | 67.51 / 72.19 | 0.649 / 0.611 | 40.69 / 37.76 | 0.997 / 0.900 | — |
| uniform random from the pool | 68.27 / 72.37 | 0.644 / 0.613 | 40.74 / 38.46 | 0.996 / 0.915 | +0.76 ± 0.46 |
| k-medoids | 72.81 / 76.79 | 0.602 / 0.568 | 41.04 / 38.65 | 0.992 / 0.913 | +5.30 ± 0.48 |
| **CovSelect** | **75.71 / 82.10** | **0.590 / 0.558** | 31.73 / 29.52 | 1.098 / 1.010 | **+8.20 ± 0.61** |
| posterior, mean field | 70.82 / 78.40 | 0.629 / 0.608 | 25.87 / 22.93 | 1.195 / 1.151 | +3.31 ± 1.04 |
| posterior, precision-weighted | 45.61 / 48.33 | 0.835 / 0.785 | **59.86 / 66.02** | **0.822 / 0.660** | −21.90 ± 1.55 |
| posterior, *inferred* budget | 71.61 / 77.94 | 0.622 / 0.592 | 26.36 / 22.79 | 1.180 / 1.118 | +4.10 ± 1.23 |
| pool ceiling (all 10n) | 87.75 / 94.21 | 0.434 / 0.404 | 40.79 / 38.16 | 0.994 / 0.893 | +19.99 |

Mean / median across molecules; gains are paired per-molecule differences against DMT-L's own 2n,
± one standard error. The inferred-budget arm returns 0.841x as many conformers as the others, so
its row is the only one not at a matched budget.

**Selection is worth about 8 points of coverage recall.** CovSelect gains 8.20 points of mean COV-R
over the generator's own 2n, winning on 91 of 95 molecules and losing on 1, at the same budget, from
the same frozen samples, against the same references. Drawing `2n` uniformly from the same pool
gains 0.76 points -- so this is selection, not a better pool. The precision-weighted arm is the
mirror image, +19.17 ± 1.01 points of COV-P on 93 of 95 molecules, paid for in recall.

**The inferred budget beats the baseline on fewer conformers.** +4.10 ± 1.23 points of recall while
returning 84% as many structures, which is the arm the whole count block exists to serve: no oracle
`n`, the budget set by `2 E_q[n]`. It still loses to CovSelect at the full oracle budget by the same
4.1 points, so an inferred count costs about what selection gains.

**The count, with `n` never supplied.** 90% interval coverage 0.832 against nominal 0.90, median
inferred 287 against a true 292, median relative error 0.314, and rank correlation with the truth of
+0.56. Before the fixes above that was 0.000 coverage and a rank correlation of −0.93.

**What the covariates had to be.** The count's point estimate was the binding constraint, and the
first attempt to improve it failed informatively. Cheminformatic descriptors of the graph -- rings,
aromatic rings, fraction sp3, TPSA, H-bond donors and acceptors, logP, amide bonds -- buy nothing:
every graph set lands within 0.003 nats of the four-count baseline. What works is measuring the
pool, on a fixed-size probe:

| covariate set | held-out NB log likelihood |
|---|---|
| baseline: rotatable bonds, torsions, heavy atoms, all atoms | −6.5524 ± 0.0722 |
| graph, 9 cheminformatic descriptors | −6.5492 ± 0.0571 |
| probe diversity, 2 statistics | −6.5104 ± 0.0763 |
| **probe diversity, 5 statistics (chosen)** | **−6.4262 ± 0.0568** |
| graph and probe together, 7 | −6.4253 ± 0.0751 |

Chosen on the training shards by molecule-grouped held-out likelihood under the one-standard-error
rule, never by looking at the test shard. Adding the graph descriptors on top of the probe gains
nothing, so the signal is entirely in the pool: how diverse the generator's own first 400 samples
are predicts how many distinct reference states exist better than the molecule's topology does.

Pool statistics need a fairness rule, because this pool is exactly 10n -- any statistic that scales
with pool size hands the model the count it is inferring, which is why pool size itself was dropped
as a covariate. They are measured on a probe of the same absolute size for every molecule, taken in
generation order, which is also what a deployment would have: draw a probe batch, measure how
diverse it is, then decide how many more to draw.

**The reference-count range is part of the experiment, not a detail.** An earlier run capped at 400
references found no covariate worth anything, which was an artifact of the cap rather than a fact
about molecules: across all 6,977 pool molecules `heavy` correlates −0.45 with `log n` among those
with more than 400 references, but −0.01 inside the 56–385 band, because restricting the range
halves the spread of `log n` (0.84 to 0.47) and flattens the signal with it. The correlation is
*negative* -- bigger molecules carry fewer references -- which says more about what a conformer
search returns under a compute budget than about flexibility, and is the same caveat as the data
section's: `n` reflects a protocol as much as a molecule.

Two results are not flattering and are the more interesting ones.

**The posterior field loses to plain coverage greedy** (70.82 against 75.71). The Bayesian machinery
is not yet buying anything over CovSelect on recall. The most likely reason is the classifier: at
AUC 0.831 the per-candidate score is informative but far from the near-noiseless regime, and the
synthetic arm below says the posterior only overtakes a point estimate once the score is *bad*,
while CovSelect ignores the score entirely and optimises the thing being measured.

**Precision is where the field arms give ground.** Both unweighted posterior arms sit near 26 COV-P
against the baseline's 40.69, because a field fitted for coverage spends its budget on breadth. The
precision-weighted arm shows the knob works, but there is no setting here that matches the baseline
on precision while beating it on recall.

As a check on the measurement itself, the DMT-L 2n arm reproduces the pool's own independently
computed `cov_r_2r_0.75` to a mean absolute difference of 0.0018 and a correlation of 0.9997, which
validates the RMSD and scoring path end to end.

The pool, its reference sets and the cached features are external to this repository and are not
distributed with it. A narrower earlier run, capped at 400 references, is kept in
[`studies/dmtl_shard59_eval.json`](studies/dmtl_shard59_eval.json) for comparison; the run above is
[`studies/dmtl_shard59_eval_wide.json`](studies/dmtl_shard59_eval_wide.json).

## Install and run

```bash
conda env create -f environment.yml
conda activate conformer-selection
cp .env.example .env     # then edit the paths
```

The model and both test suites run on CPU:

```bash
cd selection
python -m pytest tests bayes/tests -q          # 100 tests
python -m bayes.synthetic_study --out ../studies/synthetic_study_seed0.json
```

The selector CLIs require a CUDA GPU (`gpu_rmsd.py` and the selection drivers allocate on `cuda`).
`PROJECT_ROOT` is this directory and `COVERAGE_LAB` holds the candidate pools and their cached RMSD
matrices; the point-estimate results are reproduced by the drivers in `scripts/`.

The real-pool experiment needs a GPU and an external pool, and caches its RMSD matrices so repeat
runs are cheap. `--mem-frac` caps its share of the device, since it is meant to be runnable beside
other work:

```bash
python experiments/dmtl_shard_eval.py --shard 59 --train-shards 57 58 --max-refs 400 \
    --cache /path/to/select/rot10/test --pool /path/to/geomtrain_rot10 \
    --out studies/dmtl_shard59_eval.json
```

## Evaluation plan

**Synthetic, known ground truth.** Drawing `beta`, `Lambda_m`, `lambda_mj` and reference sets from
the generative process gives a target the model must recover: posterior error for `lambda` falling
with pool size, frequentist coverage of the 90% credible interval for `n_m` near nominal, and the
posterior beating Richardson–Lucy as the per-candidate signal degrades. A misspecification arm, with
references drawn through an intensity the inference kernel cannot represent, measures how it fails.
All four are in `synthetic_study.py`. A committed run is in
[`studies/synthetic_study_seed0.json`](studies/synthetic_study_seed0.json) (102 s, 12 molecules per
cell, 120 for the calibration arm — small, so read it as a measurement rather than a result):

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

*The calibration arm is what caught the count defect, and now measures the repair.* With the count
never shown to the selector, and `a0` and `m0` both set on the fitting half:

| | 90% interval coverage | median inferred `n` (true 27.0) |
|---|---|---|
| `m0 = N a0`, the model as specified | 0.383 | 19.2 |
| `m0` calibrated (here 2.0) | **0.833** | **28.7** |
| the count regression's own interval | 0.833 | — |

The bias is gone and the interval is close to nominal. Per-molecule accuracy is not improved —
median relative error stays near 0.40 — because the covariates, not the inference, are what limit
it. Note the label likelihood picks `a0 = 1` here and that now calibrates fine, where before it had
to be overruled.

*Misspecification degrades rather than explodes.* Drawing labels through a kernel half as wide as the
one inference assumes raises coverage RMSE to 0.142 and total-mass error to 0.63.

**Real data.** The section above is the first pass of this, on one held-out shard: held-out
predictive likelihood of the labels setting `a0`, calibration of the posterior for `n_m` against the
recorded count, and end-to-end recall and precision at both `B = 2n` and `B = 2 n_hat`. Still to do
on the 999-molecule GEOM-DRUGS test set: calibration broken out by rotatable-bond group, an ablation
changing only the inference, the reduced-budget grid at 1× and 0.5×, the out-of-distribution sets,
and the CREST molecules.

**Model criticism.** A posterior predictive check with the number of distinct reference states a
returned ensemble covers as the discrepancy statistic. This has teeth: a model can pass every
group-level summary while failing at the molecule level, and that failure — right on average and
wrong on the spread — would be fatal here, since the budget depends on the tail.

## Status

Complete: the candidate pools, the frozen classifier, the calibrated kernel, the point-estimate field
and greedy selector, and the evaluation harness behind the table above.

Implemented here: the generative process, the field CAVI with its ELBO and held-out row masking, the
GIG count scale, the negative binomial count regression, the two-stage prior calibration, alternating
joint inference, the posterior-budget and risk-sensitive decision rules, the four-arm synthetic
study, and the real-pool experiment — with 100 tests covering the conjugate updates, the
Richardson–Lucy limit, moment identities against quadrature at the orders a real pool reaches,
parameter recovery, and the direction of the pool-size defect.

Fixed since the first draft, all found by measurement rather than by rereading the derivation: the
latent-count feedback loop, the cancelling GIG moment, and the pool-size-dependent prior strength.
Together with the probe covariates, that moved the count from 0.000 interval coverage and a −0.93
rank correlation to 0.832 and +0.56, and the inferred-budget arm from level with the generator to
4.10 points above it on 84% of the conformers.

Remaining, in the order they matter:

- **Better count covariates still.** Probe diversity lifted the rank correlation from +0.33 to
  +0.56 and made the inferred-budget arm beat the baseline, but a median relative error of 0.31
  still bounds that arm. The graph descriptors are exhausted; what is untried is a *larger* probe,
  or probe statistics computed after a short relaxation rather than on raw samples.
- **Why the posterior field loses to coverage greedy.** A selector that ignores the classifier beats
  one that uses it, at the same budget. Either the score is too weak to help at AUC 0.85, or the
  field is spending mass where the hard threshold does not reward it; the synthetic signal arm
  suggests the first, and an arm sweeping classifier quality on the real pool would settle it.
- **A precision-respecting field.** Every unweighted posterior arm gives up 14 points of COV-P to
  reach its recall; the weighted arm trades the other way. Neither matches the baseline's precision
  while beating its recall, which a redundancy term derived from the posterior might.
- SVI over the full training set for `beta, r`, which is still per-molecule gradient ascent.
- The posterior predictive check, with the number of distinct reference states a returned ensemble
  covers as the discrepancy statistic — the one test that would catch a model right on average and
  wrong on the spread, which is the failure mode the budget is most exposed to.
- Deriving the redundancy correction from the posterior rather than calibrating it by hand.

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
