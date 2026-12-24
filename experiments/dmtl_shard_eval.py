#!/usr/bin/env python
"""Selection on a real 10x DMT-L pool: does choosing 2n from 10n beat generating 2n?

One shard of a DMT-L pool is held out as the test set. Every arm returns exactly ``B = 2n``
conformers and is scored by the benchmark's own metrics at 0.75 A -- coverage recall and precision
and their average minimum RMSDs -- against that molecule's GEOM reference set. The generator is
frozen throughout: the only thing that differs between arms is which of its samples are kept.

    DMT-L 2n          the generator's own first 2n samples, the baseline a user would run
    random 2n         2n drawn uniformly from the 10n pool, to separate pool quality from selection
    k-medoids 2n      the diversity baseline
    CovSelect 2n      greedy coverage of the pool itself, needing no trained prior
    posterior 2n      greedy expected coverage under the Bayesian field, at the oracle budget
    posterior 2n_hat  the same, at the budget the posterior infers, with n never supplied
    pool ceiling      all 10n candidates, the most any selector could reach

Everything fitted -- the coverage kernel, the reference-likelihood classifier, the count model, and
the prior calibration -- is fitted on molecules from *other* shards, so no molecular graph is shared
with the test set.

The pool, its reference sets and the cached features are external to this repository and are not
distributed with it; point ``--cache`` and ``--pool`` at them.

    python experiments/dmtl_shard_eval.py --shard 59 --train-shards 57 58 --max-refs 400
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

TAU = .75


def say(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


# ---------------------------------------------------------------- pool access

def load_molecules(cache: Path, pool: Path) -> dict:
    """molecules.json, with the graph descriptors the count model is allowed to use.

    Rotatable-bond and torsion counts come from the pool's own table. The pool size is deliberately
    *not* among them: this pool is exactly 10n by construction, so a covariate carrying it would
    hand the model the very count it is supposed to infer.
    """
    mols = json.load(open(cache / 'molecules.json'))
    import pandas as pd
    tab = pd.read_csv(pool / 'scores' / 'all_molecules.csv').set_index('corrected_smiles')
    for smi, v in mols.items():
        if smi in tab.index:
            row = tab.loc[smi]
            row = row.iloc[0] if hasattr(row, 'iloc') and getattr(row, 'ndim', 1) > 1 else row
            v['rot'] = int(row['rot'])
            v['tors'] = int(row['tors'])
            v['heavy'] = int(row['heavy'])
            v['atoms'] = int(row['atoms'])
            v['cov_r_2r_recorded'] = float(row['cov_r_2r_0.75'])
    return mols


# ------------------------------------------------------- count covariates
#
# Fairness rule for anything read off the pool: this pool is exactly 10n, so any statistic that
# scales with pool size hands the model the very count it is meant to infer. Pool statistics are
# therefore computed on a fixed-size *probe* -- the same absolute number of candidates for every
# molecule, taken in generation order -- which is also what a deployment would have: draw a probe
# batch, measure how diverse it is, then decide how many more to draw.

def graph_descriptors(smi: str) -> dict:
    """Cheminformatic descriptors of the molecular graph, known before any sampling."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return {}
    ri = m.GetRingInfo()
    heavy = max(m.GetNumHeavyAtoms(), 1)
    return {
        'mw': Descriptors.MolWt(m), 'tpsa': Descriptors.TPSA(m), 'logp': Descriptors.MolLogP(m),
        'hbd': float(rdMolDescriptors.CalcNumHBD(m)), 'hba': float(rdMolDescriptors.CalcNumHBA(m)),
        'rings': float(ri.NumRings()),
        'arom_rings': float(rdMolDescriptors.CalcNumAromaticRings(m)),
        'frac_sp3': rdMolDescriptors.CalcFractionCSP3(m),
        'heteroatoms': float(rdMolDescriptors.CalcNumHeteroatoms(m)),
        'amide': float(rdMolDescriptors.CalcNumAmideBonds(m)),
        'ring_frac': ri.NumRings() / heavy,
    }


def leader_clusters(P: np.ndarray, thresh: float) -> int:
    """How many candidates are mutually more than ``thresh`` apart (greedy leader clustering).

    A direct lower bound on how many distinct states the probe has found, and the pool statistic
    most obviously related to how many distinct states exist.
    """
    taken = np.zeros(P.shape[0], dtype=bool)
    k = 0
    for i in range(P.shape[0]):
        if taken[i]:
            continue
        k += 1
        taken |= P[i] < thresh
    return k


def probe_statistics(P: np.ndarray, probe: int) -> dict:
    """Diversity of a fixed-size probe batch: identical candidate count for every molecule."""
    k = min(probe, P.shape[0])
    sub = P[:k, :k]
    eye = np.eye(k, dtype=bool)
    off = sub[~eye]
    nn = np.where(eye, np.inf, sub).min(1)
    return {
        'probe_clusters_050': float(leader_clusters(sub, .50)),
        'probe_clusters_075': float(leader_clusters(sub, TAU)),
        'probe_clusters_125': float(leader_clusters(sub, 1.25)),
        'probe_nn_mean': float(nn[np.isfinite(nn)].mean()),
        'probe_pair_mean': float(off.mean()),
        'probe_dens_075': float((off < TAU).mean()),
    }


# Named covariate sets. Which one is used is decided by held-out likelihood on the training shards,
# never by looking at the test shard -- see ``select_covariate_set``.
COVARIATE_SETS = {
    'baseline': ['rot', 'tors', 'n_heavy', 'n_atoms'],
    'graph': ['rot', 'tors', 'n_heavy', 'rings', 'arom_rings', 'frac_sp3', 'tpsa', 'amide',
              'ring_frac'],
    'graph_small': ['rot', 'n_heavy', 'hbd', 'tpsa', 'logp'],
    'probe': ['probe_clusters_050', 'probe_clusters_075', 'probe_clusters_125', 'probe_nn_mean',
              'probe_pair_mean'],
    'probe_small': ['probe_clusters_050', 'probe_dens_075'],
    'graph_probe': ['rot', 'n_heavy', 'hbd', 'tpsa', 'frac_sp3', 'probe_clusters_050',
                    'probe_dens_075'],
}


def select_covariate_set(train, *, folds=5, steps=2500, seed=0, verbose=False):
    """Pick a covariate set by molecule-grouped held-out negative binomial likelihood.

    The choice is itself held out: every set is scored by predicting the counts of molecules the
    regression never saw, and only training-shard molecules take part. Ties are broken towards the
    smaller set, since a covariate that does not pay for itself on held-out molecules is noise.
    """
    import torch

    from bayes.count import fit_count_model, nb_log_likelihood

    n = np.array([m['n_ref'] for m in train], dtype=float)
    rng = np.random.default_rng(seed)
    fold = rng.permutation(len(train)) % max(2, min(folds, len(train)))
    table = []
    for name, cols in COVARIATE_SETS.items():
        raw = np.array([[1.0] + [m['cov'][c] for c in cols] for m in train])
        lls = []
        for f in range(fold.max() + 1):
            te = fold == f
            if te.all() or not te.any():
                continue
            xa, xb = raw[~te], raw[te]
            centre = xa[:, 1:].mean(0)
            scale = np.where(xa[:, 1:].std(0) > 0, xa[:, 1:].std(0), 1.0)
            fit = fit_count_model(
                np.column_stack([xa[:, :1], (xa[:, 1:] - centre) / scale]), n[~te], steps=steps)
            mu = fit.mu(np.column_stack([xb[:, :1], (xb[:, 1:] - centre) / scale]))
            lls.append(float(nb_log_likelihood(torch.as_tensor(n[te]), torch.as_tensor(mu),
                                               torch.tensor(fit.r)).mean()))
        mean = float(np.mean(lls))
        se = float(np.std(lls, ddof=1) / np.sqrt(len(lls))) if len(lls) > 1 else float('nan')
        table.append({'name': name, 'covariates': cols, 'held_out_loglik': mean, 'se': se,
                      'n_covariates': len(cols)})
        if verbose:
            say(f'  {name:<14s} {len(cols):2d} covariates, held-out log lik {mean:8.4f} '
                f'+/- {se:.4f}')
    # the one-standard-error rule, with the tolerance set by the BEST set's standard error rather
    # than each candidate's own: scored by its own, a high-variance set admits itself and then wins
    # the simplicity tie-break while being plainly worse
    best = max(table, key=lambda t: t['held_out_loglik'])
    tol = best['se'] if np.isfinite(best['se']) else 0.0
    within = [t for t in table if t['held_out_loglik'] >= best['held_out_loglik'] - tol]
    chosen = min(within, key=lambda t: (t['n_covariates'], -t['held_out_loglik']))
    return chosen, table


def rmsd_matrices(smi, info, ref_mols, feat, device, chunk_pairs):
    """Candidate x reference and candidate x candidate symmetry-corrected heavy-atom RMSDs.

    Reproduces the pool's own convention exactly: the template comes from the fed SMILES, the
    references are mapped onto it, and ``feat['xyz']`` is already in template atom order, so both
    sides are indexed by the engine's heavy-atom list before centring.
    """
    import torch
    from gpu_rmsd import RMSDEngine
    from rdkit import Chem

    from confllm.select import protocol as PR

    template = PR.template_from_smiles(smi)
    rs = PR.ReferenceSet(fed=smi, input_smiles=info['input_smiles'], pickle=info['pickle'],
                         template=template, quads=PR.torsion_quads(template),
                         n_stored=len(ref_mols))
    for m in ref_mols:
        heavy = Chem.RemoveHs(m)
        aligned = PR.align_to_template(template, heavy)
        if aligned is None and template.GetNumAtoms() != heavy.GetNumAtoms():
            mt = m.GetSubstructMatch(template, useChirality=False)
            if mt and len(mt) == template.GetNumAtoms():
                aligned = Chem.Mol(template)
                conf, pos = Chem.Conformer(len(mt)), m.GetConformer().GetPositions()
                for a_i, m_i in enumerate(mt):
                    conf.SetAtomPosition(a_i, pos[m_i].tolist())
                aligned.AddConformer(conf, assignId=True)
        if aligned is None:
            rs.n_unmapped += 1
            continue
        rs.refs.append(aligned)

    e = RMSDEngine(rs.template, device=device)
    hv = torch.as_tensor(e.heavy, device=device)
    A = torch.as_tensor(feat['xyz'], dtype=torch.float64, device=device)[:, hv]
    B = torch.as_tensor(rs.ref_xyz(), dtype=torch.float64, device=device)[:, hv]
    A = A - A.mean(1, keepdim=True)
    B = B - B.mean(1, keepdim=True)
    D = e.pairwise(A, B, chunk_pairs=chunk_pairs, dtype=torch.float32)
    P = e.pairwise(A, A, chunk_pairs=chunk_pairs, dtype=torch.float32)
    out = (D.cpu().numpy(), P.cpu().numpy(), len(e.perms), rs.n_unmapped)
    del A, B, D, P
    torch.cuda.empty_cache()
    return out


GEOMETRY_ONLY = False      # set by --geometry-only: drop every energy and force column


def candidate_features(P: np.ndarray, feat: dict, n_heavy: int) -> np.ndarray:
    """Features computable before any reference is seen: pool geometry, energy, forces.

    This is the paper's feature family minus the neighbourhood energy summaries, using the single
    point energies and forces the cache already carries.
    """
    N = P.shape[0]
    dens = [(P < r).mean(1) for r in (.25, .5, .75, 1.0, 1.5, 2.0)]
    srt = np.sort(P, axis=1)
    knn = [srt[:, min(k, N - 1)] for k in (1, 2, 5, 10, 25, 50)]
    E = np.asarray(feat['E'], dtype=np.float64)
    rank = np.argsort(np.argsort(E)) / max(N - 1, 1)
    if GEOMETRY_ONLY:
        # what a cache without single points can offer, as in geom_test_eval.py
        return np.column_stack(dens + knn + [np.full(N, float(n_heavy)), np.full(N, float(N))])
    cols = dens + knn + [
        rank, E - E.min(), np.clip(E - np.median(E), -50, 50),
        np.asarray(feat['Fmax'], dtype=np.float64),
        np.asarray(feat['Fheavy'], dtype=np.float64),
        np.full(N, float(n_heavy)), np.full(N, float(N)),
    ]
    return np.column_stack(cols)


FEATURE_NAMES = ([f'density_{r}' for r in (.25, .5, .75, 1.0, 1.5, 2.0)]
                 + [f'knn_{k}' for k in (1, 2, 5, 10, 25, 50)]
                 + ['energy_rank', 'energy_above_min', 'energy_vs_median', 'force_max',
                    'force_heavy', 'n_heavy', 'pool_size'])


def prepare(cache: Path, pool: Path, shards, molecules, *, max_refs, limit, device, chunk_pairs,
            scratch: Path, tag: str, probe: int = 400) -> list[dict]:
    """Load or build everything one molecule needs, caching the RMSD matrices on disk."""
    import torch
    index = {smi: i for i, smi in enumerate(molecules)}
    picked = [(smi, v) for smi, v in molecules.items()
              if v['shard'] in shards and v['n_ref'] <= max_refs and not v.get('skip')]
    picked.sort(key=lambda kv: (kv[1]['shard'], kv[1]['n_ref']))   # one refs pickle load per shard
    if limit:
        picked = picked[:limit]
    say(f'{tag}: {len(picked)} molecules from shards {sorted(shards)} with n_ref <= {max_refs}')
    refs_by_shard: dict[int, dict] = {}
    out = []
    for smi, info in picked:
        i = index[smi]
        npz = scratch / f'{tag}_{i}.npz'
        feat = dict(np.load(cache / 'feat' / f'{i}.npz', allow_pickle=False))
        if npz.exists():
            z = np.load(npz)
            D, P = z['D'], z['P']
        else:
            sh = info['shard']
            if sh not in refs_by_shard:
                say(f'  loading refs/shard_{sh:02d}.pkl')
                refs_by_shard = {sh: pickle.load(open(pool / 'refs' / f'shard_{sh:02d}.pkl', 'rb'))}
            t0 = time.time()
            # refs/shard_XX.pkl is keyed by the corrected SMILES, the same key molecules.json uses
            D, P, nperm, unmapped = rmsd_matrices(smi, info, refs_by_shard[sh][smi],
                                                  feat, device, chunk_pairs)
            np.savez(npz.with_suffix('.tmp.npz'), D=D, P=P)
            os.replace(npz.with_suffix('.tmp.npz'), npz)
            say(f'  {tag} {i}: pool {D.shape[0]} x refs {D.shape[1]}, {nperm} perms, '
                f'unmapped {unmapped}, {time.time() - t0:.1f}s')
        predmin = D.min(1)
        cov = {'rot': float(info['rot']), 'tors': float(info['tors']),
               'n_heavy': float(info['n_heavy']),
               'n_atoms': float(info.get('atoms', info['n_heavy']))}
        cov.update(graph_descriptors(smi))
        cov.update(probe_statistics(P, probe))
        out.append({'smi': smi, 'idx': i, 'n_ref': int(D.shape[1]), 'n_pool': int(D.shape[0]),
                    'D': D, 'P': P, 'predmin': predmin, 'y': (predmin < TAU).astype(np.float64),
                    'X': candidate_features(P, feat, info['n_heavy']),
                    'n_heavy': info['n_heavy'], 'cov': cov,
                    'cov_r_10r': info.get('cov_r_10r', np.nan),
                    'cov_r_2r_recorded': info.get('cov_r_2r_recorded', np.nan)})
        del feat
        torch.cuda.empty_cache()
    return out


# ------------------------------------------------------- calibrated kernel

def calibrate_kernel(mols, *, bins=24, upper=2.5, pairs_per_molecule=400_000, seed=0):
    """kappa(u) from training molecules, as a monotone decreasing step function.

    Estimated as the lift of one candidate being covered given a neighbour at distance u is
    covered, rescaled so that perfect dependence is 1 and independence is 0:

        kappa(u) = mean over pairs of [ y_i - base_m ] / [ 1 - base_m ],  over j covered, d_ij = u

    then made monotone by pool-adjacent-violators and truncated where it first reaches zero, which
    is what gives the kernel its finite support.

    ``base_m`` is each molecule's *own* coverage rate, not the rate pooled over molecules. That
    matters more than it looks: molecules differ hugely in how well the generator covers them, so
    against a pooled base rate two candidates in a well-covered molecule look dependent at any
    separation, and the kernel acquires a spurious tail that runs to the edge of the window. The
    centred version is confounded by neither.
    """
    from sklearn.isotonic import IsotonicRegression
    rng = np.random.default_rng(seed)
    edges = np.linspace(0, upper, bins + 1)
    num = np.zeros(bins)
    den = np.zeros(bins)
    base_hit, base_tot = 0.0, 0
    for m in mols:
        N = m['n_pool']
        y = m['y']
        base_hit += y.sum()
        base_tot += N
        base_m = float(y.mean())
        if base_m >= 1.0 - 1e-9:
            continue                                    # fully covered: carries no information
        take = min(pairs_per_molecule, N * N)
        ii = rng.integers(0, N, size=take)
        jj = rng.integers(0, N, size=take)
        keep = ii != jj
        ii, jj = ii[keep], jj[keep]
        d = m['P'][ii, jj]
        b = np.digitize(d, edges) - 1
        ok = (b >= 0) & (b < bins) & (y[jj] > 0)
        np.add.at(num, b[ok], (y[ii][ok] - base_m) / (1.0 - base_m))
        np.add.at(den, b[ok], 1.0)
    base = base_hit / max(base_tot, 1)
    centres = .5 * (edges[:-1] + edges[1:])
    seen = den > 50
    lift = np.zeros(bins)
    lift[seen] = num[seen] / den[seen]
    iso = IsotonicRegression(increasing=False, y_min=0.0, y_max=1.0)
    fitted = iso.fit_transform(centres[seen], np.clip(lift[seen], 0, 1))
    kap = np.zeros(bins)
    kap[seen] = fitted
    nz = np.nonzero(kap <= 1e-6)[0]
    support = float(edges[nz[0] + 1]) if len(nz) else float(upper)
    return {'edges': edges.tolist(), 'kappa': kap.tolist(), 'support': support,
            'base_rate': float(base), 'pairs': float(den.sum()), 'centres': centres.tolist()}


def apply_kernel(P: np.ndarray, kern: dict) -> np.ndarray:
    edges = np.asarray(kern['edges'])
    kap = np.asarray(kern['kappa'])
    b = np.clip(np.digitize(P, edges) - 1, 0, len(kap) - 1)
    K = kap[b]
    K[P >= edges[-1]] = 0.0
    np.fill_diagonal(K, max(float(kap[0]), 1.0))
    return K


# ------------------------------------------------------------------ scoring

def score(D: np.ndarray, sel) -> dict:
    """The benchmark's four metrics at 0.75 A for one returned ensemble."""
    sub = D[np.asarray(sel, dtype=int)]
    ref_min = sub.min(0)
    cand_min = sub.min(1)
    return {'cov_r': float((ref_min < TAU).mean()), 'amr_r': float(ref_min.mean()),
            'cov_p': float((cand_min < TAU).mean()), 'amr_p': float(cand_min.mean()),
            'size': int(len(sel))}


# ---------------------------------------------------------------- selectors

def density_ratio_weight(p, P, *, radius: float = TAU):
    """Expected references per *pool candidate* in a ball: the model's importance weight.

    CovSelect and the posterior run the same greedy over the same kernel and differ only in how they
    weight witnesses -- CovSelect by 1, the posterior by the field read pointwise -- so CovSelect is
    the posterior at a flat field. Which weighting is right follows from what the objective is an
    estimate *of*. If the pool's points sample a density g and the references have density f,

        integral f c  =  E_{x~g}[ (f/g)(x) c(x) ]  ~  (1/N) sum_i (f/g)(x_i) c(x_i)

    so the weight that makes the greedy an unbiased estimate of expected reference coverage is the
    density ratio f/g, not a density. Both halves are available at the metric's own radius, and that
    they be at the *same* radius is the whole point:

      numerator    -log(1 - p) is, under the Poisson link p = 1 - exp(-eta), exactly the expected
                   number of references within ``radius`` of a candidate, because being within
                   0.75 A of some reference is the event the classifier is trained on
      denominator  the number of pool candidates within the same ball, observed directly

    Their ratio is expected references per candidate. Where the generator oversamples a basin the
    denominator outgrows the numerator and the weight falls, so budget stops being spent covering
    candidates no reference needs -- and where the pool already looks like the reference set the
    ratio is constant and the selector reduces to CovSelect, which is the right limit.

    Note what this does *not* use: the deconvolved field. Fitting K lambda = -log(1 - p) with a
    kernel of ~2 A support leaves lambda's fine structure unidentified, and substituting it here
    measured 6.8 points *worse* than using the score directly. The model supplies the form -- the
    Poisson link and the importance weight -- and the deconvolution is the step to skip.
    """
    import torch
    eta = -torch.log1p(-p.clamp(max=1 - 1e-6))
    share = (P < radius).to(eta.dtype).sum(1).clamp_min(1.0)
    w = eta / share
    m = float(w.mean())
    return torch.ones_like(w) if m <= 0 else w / m


def greedy_pool_coverage(K, B: int) -> list[int]:
    """CovSelect: greedily cover the pool itself under the kernel, no trained prior needed.

    Lazy evaluation is not needed because the whole gain vector is one matrix row-max per step;
    on a 4000-candidate pool that is a few milliseconds on the GPU against minutes in numpy.
    """
    import torch
    N = K.shape[0]
    best = torch.zeros(N, dtype=K.dtype, device=K.device)
    taken = torch.zeros(N, dtype=torch.bool, device=K.device)
    sel = []
    for _ in range(min(B, N)):
        gain = torch.maximum(K, best.unsqueeze(0)).sum(1) - best.sum()
        gain = gain.masked_fill(taken, float('-inf'))
        j = int(torch.argmax(gain))
        sel.append(j)
        taken[j] = True
        best = torch.maximum(best, K[j])
    return sel


def kmedoids(P, B: int, seed=0) -> list[int]:
    """k-medoids on the RMSD matrix by alternating assignment and medoid update."""
    import torch
    g = torch.Generator(device='cpu').manual_seed(seed)
    N = P.shape[0]
    B = min(B, N)
    cur = torch.randperm(N, generator=g)[:B].to(P.device)
    for _ in range(25):
        lab = torch.argmin(P[:, cur], dim=1)
        # within-cluster distance sums for every point at once: S[i, k] = sum over members j of
        # cluster k of P[i, j]. A scatter-add over columns costs O(N^2), where looping the clusters
        # and slicing each one costs O(B) kernel launches -- at B ~ 2000 that dominated the run.
        S = torch.zeros((N, B), device=P.device, dtype=P.dtype)
        S.index_add_(1, lab, P)
        own = S.gather(1, lab[:, None]).squeeze(1)
        # Each cluster's medoid is its member with the smallest own-cluster sum. This must not be
        # done by ordering the writes and letting the last one win: an indexed write with repeated
        # indices is nondeterministic on CUDA, so the surviving write is not the one the ordering
        # intended (it picked a strictly worse medoid for 244 of 400 clusters on a real pool). Two
        # order-independent reductions instead: the minimum sum per cluster, then the lowest index
        # attaining it, which is also what a per-cluster argmin returns -- ties are frequent, since
        # in a two-member cluster both members tie by symmetry.
        lo = torch.full((B,), float('inf'), device=P.device, dtype=P.dtype)
        lo.scatter_reduce_(0, lab, own, reduce='amin', include_self=True)
        at_min = own == lo[lab]
        pick = torch.full((B,), N, device=P.device, dtype=torch.long)
        pick.scatter_reduce_(0, lab[at_min], torch.nonzero(at_min, as_tuple=True)[0],
                             reduce='amin', include_self=True)
        nxt = torch.where(pick < N, pick, cur)                # empty clusters keep their medoid
        if bool((torch.sort(nxt).values == torch.sort(cur).values).all()):
            break
        cur = nxt
    return list(dict.fromkeys(int(c) for c in cur.tolist()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=os.environ.get('ROT10_CACHE'),
                    help='the molecules.json / feat / hit cache; or set ROT10_CACHE')
    ap.add_argument('--pool', default=os.environ.get('ROT10_POOL'),
                    help='the pool root holding refs/ and scores/; or set ROT10_POOL')
    ap.add_argument('--confllm', default=os.environ.get('CONFLLM_ROOT'),
                    help='checkout providing confllm.select.protocol; or set CONFLLM_ROOT')
    ap.add_argument('--shard', type=int, default=59)
    ap.add_argument('--train-shards', type=int, nargs='+', default=[57, 58])
    ap.add_argument('--max-refs', type=int, default=400)
    ap.add_argument('--limit-test', type=int, default=0)
    ap.add_argument('--limit-train', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--mem-frac', type=float, default=.08, help='cap on GPU memory, shared machine')
    ap.add_argument('--chunk-pairs', type=int, default=1 << 23)
    ap.add_argument('--scratch', default=os.environ.get('ROT10_SCRATCH', 'cache/rot10_eval'),
                    help='where the RMSD matrices are cached between runs')
    ap.add_argument('--out', default=None)
    ap.add_argument('--probe', type=int, default=400,
                    help='fixed-size probe batch the pool covariates are measured on')
    ap.add_argument('--covariates', default=None, choices=sorted(COVARIATE_SETS),
                    help='override the held-out choice of covariate set')
    ap.add_argument('--calib-molecules', type=int, default=48,
                    help='subsample of the training molecules used for prior calibration')
    ap.add_argument('--geometry-only', action='store_true',
                    help='drop the energy and force features, as a cache without single points must')
    ap.add_argument('--ratio-radius', type=float, default=TAU,
                    help='ball radius for the density-ratio weight; tuned to 0.75 A on the '
                         'training shards, where the optimum sits exactly at the metric threshold')
    ap.add_argument('--mu-precision', type=float, default=.5,
                    help='precision weight for the balanced arm')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    if a.geometry_only:
        global GEOMETRY_ONLY, FEATURE_NAMES
        GEOMETRY_ONLY = True
        FEATURE_NAMES = [c for c in FEATURE_NAMES
                         if not c.startswith(('energy_', 'force_'))]

    for name in ('cache', 'pool', 'confllm'):
        if not getattr(a, name):
            ap.error(f'--{name} is required (the pool is external to this repository)')
    sys.path.insert(0, a.confllm)
    sys.path.insert(0, str(Path(a.pool) / 'code'))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'selection'))
    import torch
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    if a.device.startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)

    from bayes.calibrate import calibrate_prior
    from bayes.count import fit_count_model
    from bayes.joint import infer_molecule, select_ensemble
    from reference_field import expected_greedy

    scratch = Path(a.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    cache, pool = Path(a.cache), Path(a.pool)
    molecules = load_molecules(cache, pool)

    train = prepare(cache, pool, set(a.train_shards), molecules, max_refs=a.max_refs,
                    limit=a.limit_train, device=a.device, chunk_pairs=a.chunk_pairs,
                    scratch=scratch, tag='train', probe=a.probe)
    test = prepare(cache, pool, {a.shard}, molecules, max_refs=a.max_refs, limit=a.limit_test,
                   device=a.device, chunk_pairs=a.chunk_pairs, scratch=scratch, tag='test',
                   probe=a.probe)
    if not train or not test:
        raise SystemExit('nothing to do: check --cache, --shard and --max-refs')

    say('calibrating the coverage kernel on the training shards')
    kern = calibrate_kernel(train, seed=a.seed)
    say(f'  kappa support {kern["support"]:.2f} A, base coverage rate {kern["base_rate"]:.3f}, '
        f'{kern["pairs"]:.0f} witness pairs')

    say('fitting the reference-likelihood classifier (molecule-grouped CV on the training shards)')
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import GroupKFold
    Xtr = np.vstack([m['X'] for m in train])
    ytr = np.concatenate([m['y'] for m in train])
    gtr = np.concatenate([np.full(m['n_pool'], k) for k, m in enumerate(train)])
    cv_auc = []
    for tr_i, te_i in GroupKFold(n_splits=min(5, len(train))).split(Xtr, ytr, gtr):
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=.1, random_state=a.seed)
        clf.fit(Xtr[tr_i], ytr[tr_i])
        pr = clf.predict_proba(Xtr[te_i])[:, 1]
        if len(np.unique(ytr[te_i])) > 1:
            cv_auc.append((roc_auc_score(ytr[te_i], pr), average_precision_score(ytr[te_i], pr)))
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=.1, random_state=a.seed)
    clf.fit(Xtr, ytr)
    say(f'  {len(ytr)} candidates, positive rate {ytr.mean():.3f}, grouped CV AUC '
        f'{np.mean([c[0] for c in cv_auc]):.3f}, average precision '
        f'{np.mean([c[1] for c in cv_auc]):.3f}')

    say('choosing the count covariates by held-out likelihood on the training shards')
    chosen, cov_table = select_covariate_set(train, folds=5, seed=a.seed, verbose=True)
    if a.covariates:
        chosen = next(t for t in cov_table if t['name'] == a.covariates)
        say(f'  overridden on the command line: {chosen["name"]}')
    cov_cols = chosen['covariates']
    say(f'  chosen: {chosen["name"]} -- {", ".join(cov_cols)}')

    def x_count(m):
        return [1.0] + [m['cov'][c] for c in cov_cols]

    say('fitting the count model on the training shards')
    xtr_raw = np.array([x_count(m) for m in train])
    ntr = np.array([m['n_ref'] for m in train], dtype=float)
    # standardise the non-intercept covariates on the training shards: an unscaled design lets the
    # fit extrapolate to absurd mu on a test molecule outside the training range
    centre = xtr_raw[:, 1:].mean(0)
    scale = np.where(xtr_raw[:, 1:].std(0) > 0, xtr_raw[:, 1:].std(0), 1.0)

    def design(rows):
        r = np.atleast_2d(np.asarray(rows, dtype=float))
        return np.column_stack([r[:, :1], (r[:, 1:] - centre) / scale])

    xtr = design(xtr_raw)
    count = fit_count_model(xtr, ntr, steps=2500, feature_names=['intercept'] + cov_cols)
    say(f'  beta {np.round(count.beta, 4)}, r {count.r:.3f}, mean log lik '
        f'{count.mean_log_likelihood:.4f}')

    dev = torch.device(a.device)
    say('calibrating the field prior (held-out label likelihood, then count coverage)')
    inv0 = count.r / (count.r - 1) if count.r > 1 else 1.0
    pools, mols_for_count = [], []
    calib = train if not a.calib_molecules else train[::max(1, len(train) // a.calib_molecules)]
    say(f'  calibrating on {len(calib)} of {len(train)} training molecules')
    for m in calib:
        K = torch.as_tensor(apply_kernel(m['P'], kern), dtype=torch.float64, device=dev)
        p = torch.as_tensor(clf.predict_proba(m['X'])[:, 1], dtype=torch.float64, device=dev)
        mu = float(count.mu(design(x_count(m)))[0])
        pools.append((K, p, inv0 / mu))
        mols_for_count.append((K, p, mu, m['n_ref']))
    cal = calibrate_prior(pools, mols_for_count, r=count.r,
                          grid=[.003, .01, .03, .1, .3, 1.0, 3.0],
                          strengths=[.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0],
                          folds=4, iters=40, verbose=True)
    say(f'  a0 {cal["a0"]}, count prior strength m0 {cal["count_prior_strength"]}, '
        f'held-out count coverage {cal["count_coverage"]:.3f}')

    say(f'evaluating {len(test)} test molecules at B = 2n on {dev}')
    rng = np.random.default_rng(a.seed)
    rows = []
    for m in test:
        N, n = m['n_pool'], m['n_ref']
        B = max(1, min(2 * n, N))
        K = torch.as_tensor(apply_kernel(m['P'], kern), dtype=torch.float64, device=dev)
        Pt = torch.as_tensor(m['P'], dtype=torch.float64, device=dev)
        p = torch.as_tensor(clf.predict_proba(m['X'])[:, 1], dtype=torch.float64, device=dev)
        mu = float(count.mu(design(x_count(m)))[0])
        post = infer_molecule(K, p, mu=mu, r=count.r, a0=cal['a0'], n_observed=None, iters=60,
                              track_elbo=False,
                              count_prior_strength=cal['count_prior_strength'])
        sel_post, _ = select_ensemble(K, post, budget=B)
        sel_inf, _ = select_ensemble(K, post)
        sel_bal, _ = select_ensemble(K, post, budget=B, mu_precision=a.mu_precision)
        w_ratio = density_ratio_weight(p, Pt, radius=a.ratio_radius)
        q_ratio = -torch.expm1(-(K @ w_ratio))
        sel_ratio, _ = expected_greedy(K, w_ratio, q_ratio, B, 0.0, 1.0)
        sel_ratio_inf, _ = expected_greedy(K, w_ratio, q_ratio,
                                           max(1, min(int(round(2 * post.e_count)), N)), 0.0, 1.0)
        arms = {
            'dmtl_2n': list(range(B)),
            'random_2n': list(rng.choice(N, size=B, replace=False)),
            'kmedoids_2n': kmedoids(Pt, B, seed=a.seed),
            'covselect_2n': greedy_pool_coverage(K, B),
            'posterior_2n': sel_post,
            'posterior_balanced': sel_bal,
            'posterior_inferred': sel_inf,
            'ratio_2n': sel_ratio,
            'ratio_inferred': sel_ratio_inf,
            'pool_ceiling': list(range(N)),
        }
        row = {'smi': m['smi'], 'idx': m['idx'], 'n_ref': n, 'n_pool': N, 'budget': B,
               'n_heavy': m['n_heavy'], 'mu': mu, 'e_count': post.e_count,
               'cov_r_2r_recorded': m['cov_r_2r_recorded'],
               'inferred_budget': post.budget,
               'count_interval': list(post.count_interval(.05, .95, draws=4000, seed=m['idx'])),
               'arms': {k: score(m['D'], v) for k, v in arms.items()}}
        rows.append(row)
        del K, Pt, p
        torch.cuda.empty_cache()
        say(f"  {m['idx']:4d} n={n:5d} pool={N:6d}  DMT-L 2n {row['arms']['dmtl_2n']['cov_r']:.3f}"
            f"  CovSelect {row['arms']['covselect_2n']['cov_r']:.3f}"
            f"  posterior {row['arms']['posterior_2n']['cov_r']:.3f}"
            f"  ceiling {row['arms']['pool_ceiling']['cov_r']:.3f}"
            f"  | n_hat {post.e_count:7.1f}")

    arms = list(rows[0]['arms'])
    summary = {}
    for arm in arms:
        summary[arm] = {met: {'mean': float(np.mean([r['arms'][arm][met] for r in rows])),
                              'median': float(np.median([r['arms'][arm][met] for r in rows]))}
                        for met in ('cov_r', 'amr_r', 'cov_p', 'amr_p', 'size')}
    nref = np.array([r['n_ref'] for r in rows], dtype=float)
    ehat = np.array([r['e_count'] for r in rows], dtype=float)
    lohi = np.array([r['count_interval'] for r in rows], dtype=float)
    count_report = {
        'median_inferred': float(np.median(ehat)), 'median_true': float(np.median(nref)),
        'median_rel_err': float(np.median(np.abs(ehat - nref) / np.maximum(nref, 1))),
        'interval_coverage_90': float(np.mean((nref >= lohi[:, 0]) & (nref <= lohi[:, 1]))),
        'spearman': float(np.corrcoef(np.argsort(np.argsort(ehat)),
                                      np.argsort(np.argsort(nref)))[0, 1]),
    }

    settings = {k: v for k, v in vars(a).items()
                if k not in ('cache', 'pool', 'confllm', 'scratch', 'out')}
    result = {'settings': settings, 'kernel': kern,
              'covariate_selection': {'chosen': chosen['name'], 'covariates': cov_cols,
                                      'table': cov_table},
              'count_model': {
        'beta': count.beta.tolist(), 'r': count.r, 'features': count.feature_names,
        'centre': centre.tolist(), 'scale': scale.tolist(),
        'mean_log_likelihood': count.mean_log_likelihood, 'n_molecules': count.n_molecules},
        'calibration': {'a0': cal['a0'], 'count_prior_strength': cal['count_prior_strength'],
                        'held_out_count_coverage': cal['count_coverage'],
                        'label_curve': {'grid': cal['label_selection'].grid,
                                        'mean_loglik': cal['label_selection'].mean_loglik,
                                        'paired_se': cal['label_selection'].paired_se},
                        'count_curve': cal['count_scale']['curve'],
                        'admissible_a0': cal['label_selection'].admissible},
        'classifier': {'cv_auc': float(np.mean([c[0] for c in cv_auc])),
                       'cv_average_precision': float(np.mean([c[1] for c in cv_auc])),
                       'positive_rate': float(ytr.mean()), 'features': FEATURE_NAMES,
                       'n_train_candidates': int(len(ytr))},
        'n_train_molecules': len(train), 'n_calibration_molecules': len(calib),
        'n_test_molecules': len(test),
        'summary': summary, 'count_report': count_report, 'per_molecule': rows}

    print('\n== shard %d, %d molecules, budget B = 2n, threshold %.2f A'
          % (a.shard, len(test), TAU))
    print(f'{"arm":>20s} {"COV-R":>14s} {"AMR-R":>14s} {"COV-P":>14s} {"AMR-P":>14s}   mean size')
    for arm in arms:
        s = summary[arm]
        print(f'{arm:>20s} '
              f'{s["cov_r"]["mean"] * 100:6.2f}/{s["cov_r"]["median"] * 100:6.2f} '
              f'{s["amr_r"]["mean"]:6.3f}/{s["amr_r"]["median"]:6.3f} '
              f'{s["cov_p"]["mean"] * 100:6.2f}/{s["cov_p"]["median"] * 100:6.2f} '
              f'{s["amr_p"]["mean"]:6.3f}/{s["amr_p"]["median"]:6.3f}   '
              f'{s["size"]["mean"]:8.1f}')
    print('\ncount posterior, with n never supplied:', json.dumps(count_report, indent=2))

    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1) + '\n')
        say(f'wrote {a.out}')


if __name__ == '__main__':
    main()
