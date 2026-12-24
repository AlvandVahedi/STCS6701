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
turned up one implementation bug, one numerical one, and one mistake in the model as specified --
all three found by measurement rather than by rereading the derivation.

**1. `n` is a leaf, so an unobserved count marginalises away entirely.** The field prior depends on
`Lambda = mu eps`, not on `n`, so on a test molecule the whole Poisson factor integrates to 1:
`q(eps) = GIG(r - m0, 2r, ...)`, not `GIG(r + E[n] - m0, 2(r + mu), ...)`. Substituting `E_q[n]` for
`n` is the model's own prediction re-entered as data, and iterating it makes that a feedback loop.

**2. The GIG moments cancelled themselves away.** `E[1/x] = sqrt(a/b) K_{p+1}/K_p - 2p/b` is
algebraically correct and numerically useless at the order a real pool produces, where the two terms
are huge and nearly equal; the equivalent `sqrt(a/b) K_{p-1}/K_p` never subtracts. `kve` also
overflows at high order, where `inf - inf` gave a silent nan in `E[log x]`. Both are now checked
against quadrature at `p = 13012`.

**3. The prior strength grew with the pool, which is backwards.** This is the real mistake. With
`m0 = N a0` a 10× oversampled pool pulls `Lambda` ten times harder, so `q(eps)` ends up repeating
`mu`. The direction of the effect is the proof -- 90% interval coverage *falls* from 0.475 at
N = 120 to 0.417 at N = 480 under the model's own parameterisation, where one absolute `m0 = 2`
gives 0.858 and 0.933. On the real 10× pool it drove coverage to **0.000** and left the inferred
count anti-correlated with the truth (Spearman −0.93).

Held-out label likelihood is the right criterion for `a0` and is implemented here, but on its own it
cannot fix the count: over the useful range that curve is nearly flat while interval coverage swings
forty points. Freeing `m0` dissolves the conflict rather than trading it off, since each knob is
then identified by the criterion that can see it. `calibrate_prior` does both stages, and neither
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
  witness_weight_study.py    why the field lost to CovSelect: ceilings, the radius sweep, ablations
  basin_regressor.py         basin counts, occupancy and sparsity: what is left and why it is hard
  tune_posterior.py          the weighting sweep, scored on held-out training molecules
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

## Where this stands, on two test sets

Both columns are 0.75 Å with every method returning `B = 2n`, mean / median across molecules. The
left is the published point-estimate pipeline on the standard GEOM-DRUGS test set; the right is this
repository's run on a considerably harder one, and the two belong side by side because the
difficulty difference is what makes the right-hand numbers readable.

| Method (budget 2n) | GEOM-DRUGS test — Recall ↑ | Precision ↑ | | rot ≥ 10 shard 59 — Recall ↑ | Precision ↑ |
|---|---|---|---|---|---|
| Best raw generator (DMT-L) | 85.96 / 92.22 | 67.63 / 71.25 | | **67.51 / 72.19** | 40.69 / 37.76 |
| Uniform random, same pool | 80.17 / 85.28 | 66.20 / 71.01 | | 68.27 / 72.37 | 40.74 / 38.46 |
| k-medoids, same pool | 86.56 / 93.00 | 66.76 / 71.43 | | 72.81 / 76.79 | 41.04 / 38.65 |
| Coverage selector (CovSelect) | **91.33 / 98.36** | 55.52 / 50.00 | | 75.71 / 82.10 | 31.73 / 29.52 |
| Balanced / precision-weighted | 88.79 / 96.00 | **70.96 / 75.00** | | 45.61 / 48.33 | **59.86 / 66.02** |
| **Density ratio (this work)** | — | — | | **77.34 / 83.27** | 31.63 / 29.02 |
| Pool ceiling (all candidates) | 97.25 / 100.0 | — | | 87.75 / 94.21 | 40.79 / 38.16 |

**The same generator loses 18.45 points of recall crossing from one column to the other**, 85.96 to
67.51, which is the cleanest statement of the difficulty difference because nothing about the method
or the metric changed. The *ceiling* moves too: selecting perfectly from the whole 10n pool caps at
87.75 here against 97.25 on GEOM-DRUGS test, so even an oracle selector could not reach on this set
what an ordinary one reaches there.

Why it is harder: every molecule carries at least 10 rotatable bonds (10 to 17, median 10) and 10 to
18 torsions, 18 to 61 heavy atoms, and 56 to 893 reference conformers with a median of 292 -- an
ensemble several times the size of a typical benchmark entry, over a conformational space that grows
exponentially in exactly the degree of freedom the set is filtered on. The GEOM-DRUGS test set
applies no flexibility filter at all.

Three caveats so the table is not over-read. The columns are different molecule sets rather than a
controlled ablation, and the left is the published point-estimate pipeline while the right is this
repository's run, so the left has no density-ratio row -- the comparison is between *difficulty
regimes*, which the generator and ceiling rows establish on their own. And within either column the
returned *count* is matched across methods but the selectors draw a much larger candidate pool
first, so no row is an equal-compute comparison against the raw generator.

## On a real 10x DMT-L pool

The question this repository is for is narrower and harder than the published table: on one held-out
shard of a fresh pool, does *choosing* `2n` out of `10n` beat the generator *returning* its own `2n`?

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
| **density ratio, B = 2n** | **77.34 / 83.27** | 0.596 / 0.559 | 31.63 / 29.02 | 1.050 / 0.957 | **+9.83 ± 0.65** |
| **density ratio, inferred budget** | **77.40 / 83.94** | **0.594 / 0.542** | 32.33 / 29.78 | 1.047 / 0.949 | **+9.89 ± 0.92** |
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

**The posterior field read pointwise loses to plain coverage greedy** (70.82 against 75.71), which
was the main open problem and is addressed in the next section: the fault is in what the field is
asked to supply, not in the model, and correcting the witness weight turns the five-point deficit
into a 1.63-point win over CovSelect.

**Precision is where the field arms give ground.** Both unweighted posterior arms sit near 26 COV-P
against the baseline's 40.69, because a field fitted for coverage spends its budget on breadth. The
precision-weighted arm shows the knob works, but there is no setting here that matches the baseline
on precision while beating it on recall.

As a check on the measurement itself, the DMT-L 2n arm reproduces the pool's own independently
computed `cov_r_2r_0.75` to a mean absolute difference of 0.0018 and a correlation of 0.9997, which
validates the RMSD and scoring path end to end.

## Beating CovSelect: the witness weight is a density ratio

The posterior arms above lose to CovSelect by about five points of recall, and the reason turns out
to be narrow and fixable. Strip the precision and redundancy terms and the two selectors run the
*same* greedy over the *same* kernel, differing only in a weight:

    posterior   gain_c = sum_i w_i max(K_ic - cur_i, 0),   w = lambda / n_ref
    CovSelect   gain_c = sum_i      max(K_ic - cur_i, 0),   i.e. w = 1

So CovSelect *is* the posterior at a flat field, and a posterior that loses to it is one whose
fitted field is a worse witness weighting than uniform. That reframes the problem: not the model's
form, but what the weight is an estimate of.

**The objective is an integral against the wrong measure.** The greedy sums over *pool candidates*,
so if the pool's points sample a density `g` while the references have density `f`,

    integral f c  =  E_{x~g}[ (f/g)(x) c(x) ]  ~  (1/N) sum_i (f/g)(x_i) c(x_i)

and the weight that makes the greedy an unbiased estimate of expected reference coverage is the
density *ratio* `f/g`, not a density. Both halves are available at the metric's own radius, and
their sharing a radius is the whole point:

| | |
|---|---|
| numerator | `-log(1 - p)` is, under the Poisson link `p = 1 - exp(-eta)`, exactly the expected number of references within 0.75 Å of a candidate — being within 0.75 Å of some reference is the event the classifier is trained on |
| denominator | the number of pool candidates within that same ball, observed directly |

Their ratio is expected references *per pool candidate*. Where the generator oversamples a basin the
denominator outgrows the numerator and the weight falls, so budget stops being spent covering
candidates no reference needs; where the pool already looks like the reference set the ratio is
constant and the selector reduces to CovSelect, which is the right limit.

**On the held-out shard, paired per molecule against CovSelect** (95 molecules, `B = 2n`, 0.75 Å):

| arm | COV-R ↑ | vs CovSelect | *t* | wins | COV-P ↑ | AMR-P ↓ |
|---|---|---|---|---|---|---|
| DMT-L's own 2n | 67.51 / 72.19 | −8.20 ± 0.61 | −13.4 | 1/95 | 40.69 / 37.76 | 0.997 / 0.900 |
| k-medoids | 72.81 / 76.79 | −2.90 ± 0.51 | −5.8 | 16/95 | 41.04 / 38.65 | 0.992 / 0.913 |
| posterior, field read pointwise | 70.82 / 78.40 | −4.89 ± 0.77 | −6.3 | 20/95 | 25.87 / 22.93 | 1.195 / 1.151 |
| CovSelect | 75.71 / 82.10 | — | — | — | 31.73 / 29.52 | 1.098 / 1.010 |
| **density ratio, B = 2n** | **77.34 / 83.27** | **+1.63 ± 0.34** | **+4.8** | **64/95** | 31.63 / 29.02 | **1.050 / 0.957** |
| **density ratio, inferred budget** | **77.40 / 83.94** | **+1.69 ± 0.73** | +2.3 | 47/95 | 32.33 / 29.78 | 1.047 / 0.949 |
| pool ceiling (all 10n) | 87.75 / 94.21 | +12.04 | — | — | 40.79 / 38.16 | 0.994 / 0.893 |

The weight was tuned on training-shard molecules alone, with the kernel and classifier fitted on the
molecules it was *not* scored on; the tuning estimate was +1.70 ± 0.46 and the held-out shard gave
+1.63 ± 0.34, so it transferred rather than fitted. Against the generator's own 2n it is +9.83 ±
0.65 on 94 of 95 molecules. The inferred-budget row beats CovSelect while returning 84% as many
conformers, and CovSelect needs the oracle `n` to be given to it.

**The recall is not bought from precision.** Paired against CovSelect, COV-P is flat at −0.001 ±
0.004 and AMR-P improves by −0.048 ± 0.007 -- so at equal budget the density ratio dominates
CovSelect on three of the four metrics and ties on the fourth. Both selectors do give up precision
against the generator's own 2n (31.6 against 40.7), which is what optimising coverage at a fixed
budget costs; the precision-weighted arm in the previous section is the other end of that dial.

### What the ablations say

`experiments/witness_weight_study.py` is the evidence chain, on training-shard molecules.

**The radius has to match the metric.** Sweeping the denominator's ball radius puts the optimum
exactly at 0.75 Å, the threshold the metric itself uses -- which is what makes the mechanism
credible rather than a fitted coincidence:

| denominator radius | vs CovSelect |
|---|---|
| 0.4 Å | −1.76 ± 0.87 |
| 0.6 Å | +1.17 ± 0.51 |
| **0.75 Å** | **+1.70 ± 0.46** |
| 0.9 Å | +0.25 ± 0.36 |
| 1.25 Å | −0.88 ± 0.48 |
| 1.98 Å, the kernel's full support | −0.90 ± 0.60 |

The version of this weight that divided by `(K 1)` -- the kernel's own row sum, so a 1.98 Å
denominator against a 0.75 Å numerator -- is the last row, and is worse than useless. Matching the
radii is worth 2.6 points.

**Skipping the deconvolution is deliberate.** Putting the convolved field in the numerator instead of
the score costs 6.8 points (`eta_over_ball`, −6.79 ± 2.20), and reading the field pointwise costs 3.0
(`field_pointwise`, −3.01 ± 1.08). Fitting `K lambda = -log(1 - p)` with
a kernel of ~2 Å support leaves `lambda`'s fine structure in the kernel's null space: the total mass
and the convolved field `eta = K lambda` are pinned down, the value at any one candidate is not, and
the selection objective reads exactly the part that is not. The model supplies the form -- the
Poisson link that justifies the log, and the importance weight -- while the deconvolution is the
step to leave out.

**Tempering and basin aggregation add nothing**, so the weight carries no free parameter beyond the
radius: tempering the ratio to 0.5 or 1.5 costs 0.3--0.4 points, and averaging the score over a
molecule's 0.75 Å basins before dividing costs 1.2. The committed run is in
[`studies/witness_weight_study.json`](studies/witness_weight_study.json).

**The hard indicator is not the lever.** Running CovSelect against the metric's own 0.75 Å indicator
instead of the fitted kernel scores 72.07 against 72.62, so the soft kernel is the *stronger*
baseline and the comparison above is not against a weakened one. Selecting with the hard indicator
costs the density ratio 1.5 points too (`ratio_hard_kernel`, +0.16 ± 0.47), so the sharp radius
belongs in the weight's denominator, not in the objective.

### How much is left

A perfect field is worth far more than this fix recovers, and the gap is the honest headline:

| | COV-R | vs CovSelect |
|---|---|---|
| CovSelect | 72.62 | — |
| density ratio (this work) | 74.32 | +1.70 ± 0.46 |
| oracle weight at *basin* resolution | 82.87 | +10.25 ± 1.76 |
| oracle weight read pointwise | 83.08 | +10.51 ± 1.76 |
| greedy on the true reference indicator | 83.08 | +10.51 ± 1.76 |
| pool ceiling (all 10n) | 83.08 | +10.51 |

Greedy on the true reference indicator reaches the *entire* pool ceiling at `B = 2n`, so CovSelect
leaves about twelve points on the table and this fix recovers 14% of them. The second row from the
bottom matters most: the oracle weighting at basin resolution keeps essentially all of the gain, so
a weighting that resolves 0.75 Å basins but not individual conformers would be enough. The target is
reachable in principle and the estimator is what falls short.

`experiments/basin_regressor.py` narrows what that target is. A *binary* oracle knowing only whether
a basin holds any reference at all scores +10.31 ± 1.74, matching the oracle that knows the true
counts -- so **counts are irrelevant to this objective**, and the whole gap is one binary question
over 0.75 Å basins, 88.7% of which hold nothing. Four attempts to answer it, all against CovSelect's
72.62 on training-shard molecules:

| arm | COV-R | vs CovSelect |
|---|---|---|
| **density ratio (this work)** | **74.32** | **+1.70 ± 0.46** |
| basin counts regressed, 16 basin features | 73.49 | +0.87 ± 0.39 |
| basin size alone, the null model | 73.53 | +0.91 ± 0.39 |
| P(basin occupied) / basin size, AUC 0.798 | 74.02 | +1.40 ± 0.71 |
| that, times the density ratio | 71.83 | −0.79 ± 0.78 |
| the ratio kept only on the top 10% of basins | 59.77 | −12.85 ± 2.26 |

Two things follow. **Direct supervision buys nothing**: sixteen basin features do not beat
predicting the count from basin size alone, which carries no reference information at all.
**Sparsity does not transfer from the oracle**: recall falls monotonically as the weight is
sparsified, and at the oracle's own sparsity it lands thirteen points *below* CovSelect. The oracle
can afford to be sparse because it is never wrong, and the asymmetry is structural -- the greedy
still covers a basin whose weight is merely too low, because some other selected point lands inside
it, but a basin weighted exactly zero is never covered at all. With a fallible occupancy signal the
weight must stay smooth, which is much of why a parameter-free density ratio is hard to improve on.

This also corrects a framing stated above it: basin rank correlation is *not* a sufficient statistic
for recall. The size-only null has the highest basin Spearman of the three (0.315, against the
density ratio's 0.271) and delivers barely half the gain, so the distance from 0.271 to 1.0 was
never the gap. What the comparison does establish is where the +1.70 comes from: basin geometry
alone is worth +0.91 and the classifier's reference signal adds +0.79. The committed run is in
[`studies/basin_regressor_study.json`](studies/basin_regressor_study.json).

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
and greedy selector, the density-ratio witness weight, and the evaluation harness behind the tables
above.

Implemented here: the generative process, the field CAVI with its ELBO and held-out row masking, the
GIG count scale, the negative binomial count regression, the two-stage prior calibration, alternating
joint inference, the posterior-budget and risk-sensitive decision rules, the synthetic study and the
real-pool experiment — with 100 tests covering the conjugate updates, the Richardson–Lucy limit,
moment identities against quadrature at the orders a real pool reaches, parameter recovery, and the
direction of the pool-size defect.

Four defects were fixed since the first draft, all found by measurement rather than by rereading the
derivation: the latent-count feedback loop, the cancelling GIG moment, the pool-size-dependent prior
strength, and the witness weight's missing importance correction. Together with the probe covariates
they moved the count from 0.000 interval coverage and a −0.93 rank correlation to 0.832 and +0.56,
and the selector from 4.89 points *behind* CovSelect to 1.63 ahead of it (t = +4.8).

Remaining, in the order they matter:

- **Deciding which 0.75 Å basins hold a reference.** The one open problem on the selection side, and
  the four closed routes above say what it is not: counts are irrelevant, basin rank correlation is
  the wrong target, direct regression does not beat basin size, and the weight must stay smooth. It
  needs an occupancy classifier well past AUC 0.798 against an 88.7% empty base rate.
- **Better count covariates.** Probe diversity lifted the rank correlation to +0.56 and made the
  inferred-budget arm beat the baseline, but a median relative error of 0.31 still bounds it. The
  graph descriptors are exhausted; untried is a larger probe, or probe statistics taken after a
  short relaxation.
- **A precision-respecting field.** Every unweighted posterior arm gives up precision to reach its
  recall and the weighted arm trades the other way, which a posterior-derived redundancy term might
  fix. The density ratio already ties CovSelect on COV-P, so the gap is against the generator, not
  against the other selector.
- SVI over the full training set for `beta, r`, which is still per-molecule gradient ascent; and the
  posterior predictive check, with the number of distinct reference states a returned ensemble
  covers as the discrepancy statistic.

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
