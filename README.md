# Post-generation conformer selection — CovSelect and RefSelect

Selection code for *Molecular Conformer Sampling Beyond Generations*
([bioRxiv 2026.11.19.767840](https://doi.org/10.64898/2026.11.19.767840)).

A molecular conformer generator can be sampled far past the benchmark's return budget. Pooling
ET-Flow and PG-TD samples at 16 times the return count covers 97.25% of GEOM-DRUGS reference
conformers on average (100% median), yet the benchmark accepts only `B = 2n` conformers per
molecule, where `n` is the reference count in its input file. The gap between what a pool contains
and what a compact ensemble recovers is a *selection* problem, and this repository is the selection
stage only: frozen candidate pools in, exactly `B` conformers out, no generator retraining and no
test reference coordinates read at inference.

Two selectors share one pipeline:

- **CovSelect** — the coverage-only endpoint. Greedy facility location on the symmetry-corrected
  RMSD matrix at the 0.75 Å benchmark radius.
- **RefSelect** — adds a precision term with weight `μ` and a calibrated witness-redundancy
  correction, which traces a recall/precision frontier from one knob.

## Method, stage by stage

Each stage names the file that implements it and the paper section it corresponds to.

**0 · Distance** — `selection/gpu_rmsd.py`
`RMSDEngine` builds the symmetry-corrected heavy-atom RMSD matrix on GPU: it enumerates the
molecular graph's automorphisms, then does a batched Kabsch alignment over every permutation. Every
stage below consumes this one matrix.

**1 · Reference-likelihood classifier → pᵢ** (§4.2, Appendix A)
Each candidate gets `pᵢ = Pr(within 0.75 Å of some reference)` from features computable before any
reference is seen: local pool density at 0.25–1.5 Å, kNN distances, within-pool predicted-energy
rank, neighborhood energy and force summaries from two frozen potentials (AceFF, AIMNet2), and
heavy-atom count.

| File | Role |
|---|---|
| `selection/coverage_prior.py` | feature definitions (`FEATURES`, `FEATURES_SF`, `FEATURES_SP`), `cohort_frame`, and `model()` = `HistGradientBoostingClassifier` |
| `selection/train_candidate_quality.py` | fits it once on training molecules, `GroupKFold(5)` grouped by molecule, with an assert that no InChIKey skeleton overlaps train and test |
| `selection/apply_candidate_quality.py` | applies the frozen model to a test pool → `weights.pkl` |
| `selection/train_xgb_quality.py`, `selection/apply_xgb_quality.py` | XGBoost variant (ablation) |
| `selection/aimnet_single_points.py` | computes the AIMNet2 energy/force features the classifier reads |
| `selection/coverage_lab.py` | builds the cached `Dpp` (candidate–candidate) and `Dgp` (reference–candidate) RMSD matrices the training and calibration stages read |

**2 · Train-only calibration** (§4.3, §4.4)

| File | Produces |
|---|---|
| `selection/calibrate_coverage_kernel.py` | `κ(u)`: the chance a submission at distance `u` from the nearest pool candidate covers a reference. Piecewise constant, forced monotone decreasing by pool-adjacent-violators, truncated where the counts run out (~1.15 Å). |
| `selection/calibrate_witness_redundancy.py` | `ρ(v)`: the extra chance a *second* witness adds at separation `v`. Measured ≈0.20 below 0.25 Å and ≈0.83 at 0.25–0.50 Å; estimates above 1 are clipped to independence. |

Both are fitted on molecule-disjoint GEOM training data and frozen.

**3 · Reference field and greedy selection** — `selection/reference_field.py` (this is Algorithm 1)
The classifier's scores are treated as blurred observations of a latent reference field `λ` on the
pool, under the Poisson link `pᵢ ≈ 1 − exp(−Σⱼ κ(d(cᵢ,cⱼ)) λⱼ)`.

- `deconvolve` / `deconvolve_sparse` — 30 Richardson–Lucy (EM) updates solving
  `−log(1−p) = Kλ` subject to `λ ≥ 0` and `Σλ = n`. The total mass is known at deployment
  (`n = B/2`), which is what makes the field comparable across molecules.
- then `qᵢ = 1 − exp(−Σⱼ Kᵢⱼλⱼ)` — a field-based coverage probability, not a local score. The
  selector's quality term uses `qᵢ`, not `pᵢ`.
- `expected_greedy` / `expected_greedy_sparse` — greedy maximization of
  `Jμ(S) = E[recall] + μ · E[precision]`, where the recall term is a correlated-witness noisy-OR
  built from `ρ`. The `μ = 0` / `ρ = 0` corner is plain facility location, which is submodular and
  carries the `1 − 1/e` guarantee; the deployed nearest-witness correction does not.
- `SparseCoverage` — exact CSR restriction to where `κ > 0`. Real pools are 3–14% dense at the
  calibrated support, so this is 7–35× cheaper than dense passes and is what makes molecules with
  tens of thousands of candidates tractable. It drops only exact zeros, so it is not an approximation.
- `select_molecule` — the one-molecule end-to-end entry point.

**4 · Command-line selectors**

| File | Selector |
|---|---|
| `selection/select_reference_field.py` | **RefSelect**. Evaluates several `μ` arms in one shared RMSD pass (`--arm 'redmu05:mu=0.5,red=1'`), checkpoints and resumes. |
| `selection/select_exact_coverage_pool.py` | **CovSelect**, via `selection/coverage_select.py::softcov` — greedy coverage on the hard 0.75 Å indicator with a shrinking radius when marginal gains stall. `selection/posthoc_precision.py::basins_then_split` is the precision-oriented variant. |
| `selection/run_reference_field.py` | sweep harness over field/greedy settings with inline scoring |

**5 · Baselines and scoring**

| File | Role |
|---|---|
| `selection/select_diversity_baseline.py` | farthest-point sampling and k-medoids on the same pool (paper Table 2) |
| `evaluate_confs.py` | the benchmark evaluator: coverage recall, precision and their AMR at 0.75 Å |
| `selection/gpu_evaluate_confs.py` | GPU evaluator, same metrics |
| `selection/paired_permol_table.py` | 20,000-draw molecule-paired bootstrap between arms |
| `selection/compare_arm_to_target.py` | per-arm comparison against a reference arm |

## Results

GEOM-DRUGS test set, 0.75 Å threshold, every method returning `B = 2n` (mean / median across
molecules; AMR in Å, lower is better).

| Method | Recall ↑ | Recall AMR ↓ | Precision ↑ | Precision AMR ↓ |
|---|---|---|---|---|
| PG-TD raw (2×) | 75.18 / 81.82 | 0.547 / 0.528 | 63.98 / 68.78 | 0.691 / 0.634 |
| ET-Flow raw (2×) | 80.45 / 85.28 | 0.451 / 0.428 | 75.50 / 82.50 | **0.538 / 0.467** |
| DMT-L raw (2×) | 85.96 / 92.22 | **0.375 / 0.349** | 67.63 / 71.25 | 0.600 / 0.532 |
| Uniform random (same pool) | 80.17 / 85.28 | 0.482 / 0.458 | 66.20 / 71.01 | 0.656 / 0.596 |
| **CovSelect** | **91.33 / 98.36** | 0.395 / 0.385 | 55.52 / 50.00 | 0.748 / 0.749 |
| **RefSelect**, μ = 0.5 | 88.79 / 96.00 | 0.442 / 0.417 | 70.96 / 75.00 | 0.631 / 0.597 |
| **RefSelect**, μ = 1.2 | 84.26 / 91.43 | 0.487 / 0.451 | **77.17 / 84.09** | 0.573 / 0.525 |

CovSelect has the highest recall of anything in the table. RefSelect at μ = 0.5 beats DMT-L, the
strongest raw generator, on recall and precision simultaneously. The honest caveat the paper makes:
the returned *count* is matched across methods, but the selectors draw a much larger candidate pool
first, so this is not an equal-compute comparison.

## Install and check

```bash
conda env create -f environment.yml
conda activate conformer-selection
cp .env.example .env     # then edit the paths
```

The selection core and its 30 unit tests run on CPU:

```bash
cd selection && python -m pytest tests -q      # 30 passed
```

The selector CLIs require a CUDA GPU (`gpu_rmsd.py` and the selection drivers allocate on `cuda`).

## Reproducing each result

`PROJECT_ROOT` is this directory and `COVERAGE_LAB` is the directory holding the candidate pools and
their cached RMSD matrices.

```bash
bash scripts/train_quality_scalefree.sh          # fit the reference-likelihood classifier, once
bash scripts/run_full_mixedtrain_quality.sh      # apply it, run CovSelect, evaluate
bash scripts/run_reference_field_full1000.sh     # RefSelect over the mu grid, evaluate, paired table
bash scripts/run_reference_field_full1000_eval.sh  # GPU re-evaluation + paired table
bash scripts/run_diversity_baselines.sh          # farthest-point and k-medoids
```

The 1× and 0.5× return-budget study (paper §6.4) runs the same two selectors against a
`--budget-ref` pickle holding the smaller counts; no retraining or recalibration is involved.

## What is not in this repository

By design, no data and no fitted artifacts:

- candidate pools, the cached `Dpp`/`Dgp` matrices, and the GEOM-DRUGS reference ensembles
- the fitted classifier (`model.joblib`), the calibrated `κ` and `ρ` JSON files, and the selected
  ensembles

The generators are used exactly as released and are not vendored here either: ET-Flow
([shenoynikhil/ETFlow](https://github.com/shenoynikhil/ETFlow)), torsional diffusion and PG-TD
([gcorso/torsional-diffusion](https://github.com/gcorso/torsional-diffusion)), DMT-L
([acharkq/NExT-Mol](https://github.com/acharkq/NExT-Mol)); potentials
[AceFF](https://huggingface.co/Acellera/AceFF-1.1) and
[AIMNet2](https://github.com/isayevlab/aimnet2); dataset
[GEOM](https://github.com/learningmatter-mit/geom).

Pools are pickled dictionaries `{corrected_smiles: [RDKit Mol, ...]}`; the budget reference is a
pickle in the same shape whose list lengths give each molecule's `B`.

## Provenance

Extracted from the research repository `geom-reference-completion` (branch `iclr-2027`), reduced to
the post-generation selection chain. The generator samplers, the torsional-diffusion model code,
the energy-ranking subproject, and the figure and audit scripts were left behind. The module
directory was renamed `reward_guided_diversity/` → `selection/`; filenames are unchanged, so the
mapping back to the paper's released code is one-to-one.

`evaluate_confs.py` is derived from
[gcorso/torsional-diffusion](https://github.com/gcorso/torsional-diffusion) so that the metrics
match the benchmark's own evaluator; `LICENSE` is that project's MIT license, retained. Everything
under `selection/` is new code for this work, under the same license. External checkpoints,
datasets and potentials keep their own licenses.
