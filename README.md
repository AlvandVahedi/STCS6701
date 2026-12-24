# Conformer ensemble selection as posterior inference over a latent reference field

A molecule flexes between many low-energy 3D shapes (conformers), and which ones it reaches governs
whether it binds a drug target. Generative models propose candidates from a molecular graph cheaply,
but docking and free-energy calculation can only afford a handful, so a benchmark accepts a fixed
budget of `B` structures. Sampling is cheap and the budget is not, which splits the task in two:
propose broadly, then choose which `B` to return.

This repository is the second half. It holds a point-estimate selector and the hierarchical Bayesian
model that replaces it, with both evaluated against the generator they select from.

## The model

Per molecule, with `K_ij = kappa(d_ij)` a fitted coverage kernel over candidate distances:

```
eps    ~ Gamma(r, r)                    over-dispersion
n      ~ Poisson(mu eps),  log mu = b'x the reference count, from graph and pool covariates
lambda_j | Lambda ~ Gamma(a0, a0 N / Lambda),   Lambda = mu eps      the reference field
w_ij   ~ Poisson(K_ij lambda_j)         unobserved allocations
y_i    = 1{sum_j w_ij >= 1}             candidate i lies within 0.75 A of some reference
```

`y` is what a reference-likelihood classifier predicts, so `p_i = 1 - exp(-eta_i)` with
`eta = K lambda` is the model's own link rather than an assumption. Inference is mean-field CAVI: the
allocations and `lambda` have conjugate updates, and because the field prior puts `Lambda` in its
*rate*, the complete conditional for `eps` picks up both an `eps` and a `1/eps` term and is a
generalised inverse Gaussian — closed form in Bessel ratios (`bayes/gig.py`, checked against
quadrature at `p = 13012`). At `a0 = 0` with no count level the field update *is* Richardson–Lucy, so
the point-estimate pipeline is a one-knob ablation; the two agree to `2e-4` in coverage probability.
Prior strengths are set on training molecules only, `a0` by held-out label likelihood and `m0` by
held-out coverage of the interval for `n` (`bayes/calibrate.py`).

The decision rule returns the set maximising posterior expected coverage at budget `B = 2 E_q[n]`,
with a risk-sensitive variant that optimises a lower credible bound of the field instead of its mean.

## Results

Both test sets at 0.75 Å, every arm returning `B = 2n`, mean / median across molecules. Metrics are
coverage recall and precision (COV-R, COV-P) and their average minimum RMSD (AMR-R, AMR-P).

**GEOM-DRUGS test set** — 245 held-out molecules, 4× union pool (DMT-L 2× + ET-Flow 2×):

| arm (B = 2n) | COV-R ↑ | AMR-R ↓ | COV-P ↑ | AMR-P ↓ | vs CovSelect |
|---|---|---|---|---|---|
| DMT-L's own 2n | 90.52 / 95.08 | 0.350 | 68.47 / 73.31 | 0.595 | −2.12 ± 0.32 |
| uniform random from the pool | 86.38 / 91.35 | 0.391 | 71.31 / 75.87 | 0.577 | −6.26 ± 0.49 |
| k-medoids | 88.95 / 93.42 | 0.363 | 70.86 / 75.30 | 0.581 | −3.70 ± 0.37 |
| **CovSelect** | **92.65 / 97.14** | 0.322 | 64.66 / 68.10 | 0.652 | — |
| **density ratio** | **92.55 / 97.14** | 0.328 | 64.42 / 65.24 | 0.647 | **−0.09 ± 0.13** |
| pool ceiling (all 4×) | 94.05 / 97.83 | 0.281 | 71.57 / 76.38 | 0.575 | +1.41 ± 0.22 |

**GEOM-DRUGS train, rotatable bonds ≥ 10** — 95 held-out molecules of shard 59, 10× DMT-L pool:

| arm (B = 2n) | COV-R ↑ | AMR-R ↓ | COV-P ↑ | AMR-P ↓ | vs CovSelect |
|---|---|---|---|---|---|
| DMT-L's own 2n | 67.51 / 72.19 | 0.649 | 40.69 / 37.76 | 0.997 | −8.20 ± 0.61 |
| uniform random from the pool | 68.27 / 72.37 | 0.644 | 40.74 / 38.46 | 0.996 | −7.44 ± 0.70 |
| k-medoids | 72.81 / 76.79 | 0.602 | 41.04 / 38.65 | 0.992 | −2.90 ± 0.51 |
| posterior, field read pointwise | 70.82 / 78.40 | 0.629 | 25.87 / 22.93 | 1.195 | −4.89 ± 0.77 |
| posterior, precision-weighted | 45.61 / 48.33 | 0.835 | **59.86 / 66.02** | **0.822** | −30.10 ± 1.66 |
| CovSelect | 75.71 / 82.10 | 0.590 | 31.73 / 29.52 | 1.098 | — |
| **density ratio** | **77.34 / 83.27** | 0.596 | 31.63 / 29.02 | 1.050 | **+1.63 ± 0.34** |
| **density ratio, inferred budget** | **77.40 / 83.94** | 0.594 | 32.33 / 29.78 | 1.047 | +1.69 ± 0.73 |
| pool ceiling (all 10n) | 87.75 / 94.21 | 0.434 | 40.79 / 38.16 | 0.994 | +12.04 |

Gains are paired per-molecule differences in COV-R, ± one standard error. The selectors are given the
oracle count; the inferred-budget arm is not, and returns 0.841× as many conformers, so it is the only
row not at a matched budget. Kernels, classifiers and calibration are fitted on disjoint molecules —
no molecular graph is shared with either test set.

**Selection beats the generator on both sets, by 2.1 and 8.2 points.** The witness weight beats
CovSelect on the hard set by **+1.63 ± 0.34** (t = +4.8, 64 of 95 molecules), up from 4.89 points
behind, with COV-P flat (−0.001 ± 0.004) and AMR-P better (−0.048 ± 0.007) — so the recall is not
bought from precision. On the standard test set it **ties** CovSelect, −0.09 ± 0.13 (t = −0.68).

The difference between the two is headroom, and it is the most useful number here:

| | CovSelect | pool ceiling | headroom | the weight recovers |
|---|---|---|---|---|
| GEOM-DRUGS test, 4× pool | 92.65 | 94.05 | **1.41** | −0.09 (0%) |
| rot ≥ 10, 10× pool | 75.71 | 87.75 | **12.04** | +1.63 (14%) |

On the standard set CovSelect already reaches 98.5% of what the whole pool can deliver, so plain
coverage greedy is near-optimal there and no reweighting has room to show anything. The method needs a
pool genuinely oversampled relative to the budget and a generator not already at the ceiling. That is
a boundary on where it helps rather than a refutation — but it is the honest reading.

Two caveats on the standard-set column: the pool is 4×, not the 16–24× a published pipeline selects
from, so no row there is comparable to a published number; and the cached pool carries no energies or
forces, so its classifier is fitted on geometry alone (grouped 5-fold AUC 0.818, against 0.831 with
energy features). Neither explains the tie: `dmtl_shard_eval.py --geometry-only` refits the hard-set
classifier the same way and the density ratio still beats CovSelect there, **+1.41 ± 0.47** (t = +3.0,
41 of 65 molecules, `studies/dmtl_shard59_geometry_only.json`), so dropping energies and forces does
not cost the method its win and headroom is left as the explanation.

## The witness weight is a density ratio

Strip the precision and redundancy terms and the two selectors run the *same* greedy over the *same*
kernel, differing only in a weight:

    posterior   gain_c = sum_i w_i max(K_ic - cur_i, 0),   w = lambda / n_ref
    CovSelect   gain_c = sum_i      max(K_ic - cur_i, 0),  i.e. w = 1

So CovSelect *is* the posterior at a flat field, and a posterior that loses to it is one whose fitted
field is a worse witness weighting than uniform. The greedy sums over *pool candidates*, so if the
pool samples a density `g` while the references have density `f`, the weight that makes it an unbiased
estimate of expected reference coverage is the density *ratio* `f/g`, not a density. Both halves are
available at the metric's own radius:

```
w_i = -log(1 - p_i) / |{j : d_ij < 0.75}|
```

The numerator is, under the Poisson link, exactly the expected number of references within 0.75 Å of
a candidate — the event the classifier is trained on. The denominator counts pool candidates in that
same ball. Their ratio is expected references *per pool candidate*: where the generator oversamples a
basin the denominator outgrows the numerator and budget stops being spent there, and where the pool
already looks like the reference set the ratio is constant and the selector reduces to CovSelect.

**The radius has to match the metric.** Sweeping the denominator's ball puts the optimum exactly at
0.75 Å, the threshold the metric itself uses, which is what makes the mechanism credible rather than a
fitted coincidence: −1.76 at 0.4 Å, +1.17 at 0.6, **+1.70 at 0.75**, +0.25 at 0.9, −0.90 at the
kernel's full 1.98 Å support. An earlier version divided by the kernel's row sum — a 1.98 Å
denominator against a 0.75 Å numerator — and matching the radii is worth 2.6 points.

**The deconvolution is the step to leave out.** Putting the convolved field in the numerator costs 6.8
points and reading the field pointwise costs 3.0. Fitting `K lambda = -log(1 - p)` with a ~2 Å kernel
leaves `lambda`'s fine structure in the kernel's null space: total mass and `eta = K lambda` are
pinned down, the value at any one candidate is not, and the objective reads exactly the part that is
not. The model supplies the form — the Poisson link and the importance weight — and the weight carries
no free parameter beyond the radius.

## What is left

On the hard set, greedy on the *true* reference indicator reaches the entire pool ceiling at `B = 2n`,
so twelve points are available and this recovers 14% of them. A **binary** oracle knowing only whether
a 0.75 Å basin holds any reference scores +10.31 ± 1.74, matching the oracle that knows the true
counts (+10.25 ± 1.76) — so counts are irrelevant and the open problem is one binary classification.
It is hard: 88.7% of basins hold nothing, and a classifier on sixteen basin features reaches AUC
0.798. Four routes are closed by measurement (`experiments/basin_regressor.py`):

| arm | COV-R | vs CovSelect |
|---|---|---|
| **density ratio** | **74.32** | **+1.70 ± 0.46** |
| basin counts regressed, 16 features | 73.49 | +0.87 ± 0.39 |
| basin size alone, the null model | 73.53 | +0.91 ± 0.39 |
| P(basin occupied) / basin size | 74.02 | +1.40 ± 0.71 |
| the ratio kept only on the top 10% of basins | 59.77 | −12.85 ± 2.26 |

Sixteen basin features do not beat predicting the count from basin size alone, which carries no
reference information at all. And **sparsity does not transfer from the oracle**: at the oracle's own
sparsity the weight lands thirteen points *below* CovSelect. The oracle can afford to be sparse
because it is never wrong, and the asymmetry is structural — the greedy still covers a basin whose
weight is merely too low, because some other selected point lands inside it, but a basin weighted
exactly zero is never covered at all. With a fallible signal the weight must stay smooth.

Two corrections this file records rather than drops. Basin rank correlation is *not* a sufficient
statistic for recall: the size-only null has the highest basin Spearman of the three (0.315, against
the density ratio's 0.271) and delivers half the gain. And the +1.70 decomposes as +0.91 from basin
geometry and +0.79 from the classifier's reference signal — half of it is de-duplicating an
oversampled pool, half is knowing where references are.

Still open: an occupancy classifier well past AUC 0.798; better count covariates, where probe
diversity lifted rank correlation with the truth to +0.56 but a median relative error of 0.31 still
bounds the inferred-budget arm; a precision-respecting field, since every unweighted posterior arm
gives up precision to reach its recall and the weighted arm trades the other way; SVI for `beta, r`;
and the posterior predictive check.

## The count block

Three defects, all found by measurement rather than by rereading the derivation. **`n` is a leaf**, so
on a test molecule the Poisson factor integrates to 1 and substituting `E_q[n]` for `n` is the model's
own prediction re-entered as data. **The GIG moments cancelled**: `E[1/x] = sqrt(a/b) K_{p+1}/K_p -
2p/b` is algebraically right and numerically useless at the order a real pool reaches, where the
equivalent `sqrt(a/b) K_{p-1}/K_p` never subtracts. **The prior strength grew with the pool**: with
`m0 = N a0` a 10× pool pulls `Lambda` ten times harder, and the direction of the effect is the proof —
90% interval coverage *falls* from 0.475 at N = 120 to 0.417 at N = 480, where one absolute `m0 = 2`
gives 0.858 and 0.933. On the real pool it drove coverage to 0.000 and left the inferred count
anti-correlated with the truth (Spearman −0.93); after the fixes, 0.832 coverage and +0.56.

Held-out label likelihood is the right criterion for `a0` but cannot fix the count on its own — over
the useful range that curve is nearly flat while interval coverage swings forty points. Freeing `m0`
dissolves the conflict rather than trading it off, since each knob is then identified by the criterion
that can see it.

Count covariates were chosen on training shards by molecule-grouped held-out likelihood under the
one-standard-error rule. Cheminformatic graph descriptors buy nothing — every graph set lands within
0.003 nats of the four-count baseline (−6.5524 ± 0.0722) — while five pool-diversity statistics on a
fixed-size probe reach **−6.4262 ± 0.0568**, and adding the graph on top gains nothing. The signal is
entirely in the pool: how diverse the generator's own first 400 samples are predicts how many distinct
reference states exist better than the molecule's topology does. The probe is a fixed *absolute* size
for every molecule, because this pool is exactly 10n and any statistic that scales with pool size
would hand the model the count it is inferring.

## Layout

```
selection/
  bayes/          the hierarchical model: gig, field (CAVI + ELBO), count, calibrate, joint,
                  generative, synthetic_study, and 70 tests
  reference_field.py              the point-estimate field and greedy selector (the MAP limit)
  select_reference_field.py       RefSelect: the tunable selector, mu grid
  select_exact_coverage_pool.py, coverage_select.py, posthoc_precision.py
                                  CovSelect: the coverage-only endpoint
  coverage_prior.py, train_candidate_quality.py, apply_candidate_quality.py
                                  the frozen reference-likelihood classifier
  calibrate_coverage_kernel.py, calibrate_witness_redundancy.py    kappa(u) and rho(v)
  gpu_rmsd.py, coverage_lab.py, aimnet_single_points.py, embedding_features.py
  select_diversity_baseline.py, gpu_evaluate_confs.py, paired_permol_table.py
  tests/                          30 tests for the point-estimate core
evaluate_confs.py                 the benchmark evaluator: recall, precision, AMR at 0.75 A
experiments/
  dmtl_shard_eval.py              2n from a 10x pool against the generator's own 2n
  geom_test_eval.py               the same, on the standard GEOM-DRUGS test set
  witness_weight_study.py         ceilings, the radius sweep, the ablations
  basin_regressor.py              basin counts, occupancy and sparsity
  tune_posterior.py               the weighting sweep, scored on held-out training molecules
scripts/, studies/                drivers, and committed runs of everything above
```

## Data

GEOM-DRUGS. Per molecule a SMILES string, reference coordinates, and the recorded count `n`, from a
handful to several hundred. Candidates come from frozen pre-trained generators, are filtered for
non-finite coordinates, validity and stereochemistry, and reduce to a matrix of pairwise
symmetry-corrected heavy-atom RMSDs. Each candidate carries features computable before any reference
is seen — local pool density at several radii, kNN distances, within-pool energy rank, and predicted
energy and force summaries — and on training molecules a label `y_i = 1{min_g d(c_i, g) < 0.75 A}`.

Limitations worth stating: references come from a conformer search rather than experiment, so `n`
reflects a protocol as much as a molecule; coverage is a hard threshold on a continuous distance; and
candidates are not missing at random. No pools, checkpoints or fitted artifacts are distributed here,
so a rerun needs recalibration.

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

The selector CLIs and the experiments need a CUDA GPU and an external pool. They cache their RMSD
matrices so repeat runs are cheap, and `--mem-frac` caps their share of the device, since they are
meant to be runnable beside other work:

```bash
python experiments/dmtl_shard_eval.py --shard 59 --train-shards 57 58 \
    --cache /path/to/select/rot10/test --pool /path/to/geomtrain_rot10 \
    --out studies/dmtl_shard59_eval.json

python experiments/geom_test_eval.py \
    --cache /path/to/cache_test2x --smiles /path/to/test_smiles.csv \
    --out studies/geom_test_eval.json
```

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
9(1):185, 2022).
