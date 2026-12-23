#!/usr/bin/env python
from __future__ import annotations

import numpy as np
import torch

from coverage_select import density, softcov


@torch.inference_mode()
def exactcov_with_clusters(D, budget, r=.75, cand_w=None):
    N = D.shape[0]
    budget = min(budget, N)
    A = (D < r).float()
    dens = A.sum(1)
    unc = torch.ones(N, device=D.device)
    owner = torch.full((N,), -1, dtype=torch.long, device=D.device)
    picks, mass = [], []
    taken = torch.zeros(N, dtype=torch.bool, device=D.device)
    while len(picks) < budget:
        raw = A.T @ unc
        gain = raw * cand_w if cand_w is not None else raw.clone()
        gain[taken] = -1
        best = int(torch.argmax(gain + 1e-6 * dens / N))
        if float(raw[best]) <= 0 or float(gain[best]) <= 0:
            break
        newly = (A[:, best] > 0) & (unc > 0)
        owner[newly] = len(picks)
        unc[newly] = 0
        picks.append(best)
        mass.append(float(raw[best]))
        taken[best] = True
    return picks, np.asarray(mass), owner


@torch.inference_mode()
def posthoc(D, budget, p, r=.75, phi=1.0, prune=0.0, fill_sep=0.0, swap=True, base=None):
    N = D.shape[0]
    budget = min(budget, N)
    picks, mass, owner = exactcov_with_clusters(D, budget, r)
    A = D < r
    picks = list(picks)
    if swap:
        for k, s in enumerate(picks):
            members = torch.nonzero(owner == k).flatten()
            if len(members) == 0:
                continue
            frac = A[members].float().mean(0)
            ok = frac >= phi - 1e-6
            ok[s] = True
            score = torch.where(ok, p, torch.full_like(p, -1.0))
            picks[k] = int(torch.argmax(score))
    keep = list(range(len(picks)))
    n_drop = int(round(prune * budget))
    if n_drop:
        order = np.argsort(mass[:len(picks)], kind='stable')
        drop = set(order[:n_drop].tolist())
        keep = [k for k in keep if k not in drop]
    chosen = list(dict.fromkeys(picks[k] for k in keep))
    taken = torch.zeros(N, dtype=torch.bool, device=D.device)
    taken[chosen] = True
    near = D[:, chosen].min(1).values if chosen else torch.full((N,), 1e9, device=D.device)
    order = torch.argsort(-p)
    for c in order.tolist():
        if len(chosen) >= budget:
            break
        if taken[c] or (fill_sep > 0 and float(near[c]) < fill_sep):
            continue
        chosen.append(c)
        taken[c] = True
        if fill_sep > 0:
            near = torch.minimum(near, D[:, c])
    if len(chosen) < budget:
        for c in order.tolist():
            if len(chosen) >= budget:
                break
            if not taken[c]:
                chosen.append(c)
                taken[c] = True
    return chosen[:budget]


def oracle_precision_at_recall(Dgp, sel, budget, thr=.75):
    A = np.nan_to_num(Dgp, nan=9) < thr
    target = A[:, sel].any(1)
    cov = np.zeros(len(A), bool)
    core = []
    while (target & ~cov).any():
        g = A[target & ~cov].sum(0)
        j = int(np.argmax(g))
        core.append(j)
        cov |= A[:, j]
    real = np.flatnonzero(A.any(0))
    fill = [j for j in real if j not in set(core)]
    chosen = core + fill[:max(0, budget - len(core))]
    n_real = sum(A[:, j].any() for j in chosen)
    return float(target.mean()), n_real / budget


@torch.inference_mode()
def basins_then_split(D, budget, p, r=.75, lam=1.0, gamma=0.0, fill_sep=0.0, shrink=.8, beta=0.0,
                      theta=0.0, energy=None, kT=None):
    N = D.shape[0]
    budget = min(budget, N)
    cw = p.clamp(1e-4, 1) ** beta if beta else None
    picks, mass, owner = exactcov_with_clusters(D, budget, r, cand_w=cw)
    if theta > 0 and len(picks) > 1:
        ok = owner >= 0
        best = torch.zeros(len(picks), device=D.device).scatter_reduce(
            0, owner[ok], p[ok], reduce='amax', include_self=True)
        best_p = best.cpu().numpy()
        keep = [s for s, bp in zip(picks, best_p) if bp >= theta]
        picks = keep or [picks[int(np.argmax(best_p))]]
    K = len(picks)
    n_ref = int(round(lam * (budget - K)))
    w = p.clamp(1e-4, 1) ** gamma if gamma else None
    chosen = softcov(D, K + n_ref, r=r, extra_weight=w, shrink=shrink, init=picks) if n_ref else list(picks)
    taken = torch.zeros(N, dtype=torch.bool, device=D.device)
    taken[chosen] = True
    if energy is not None and kT and budget > len(chosen):
        kept_owner = torch.full((N,), -1, dtype=torch.long, device=D.device)
        Dk = D[:, chosen[:K]]
        dmin, nearest = Dk.min(1)
        has = dmin < r
        kept_owner[has] = nearest[has]
        eb = torch.full((K,), float('inf'), device=D.device).scatter_reduce(
            0, kept_owner[has], energy[has], reduce='amin', include_self=True)
        wts = torch.exp(-(eb - eb.min()) / kT)
        quota = torch.floor((budget - len(chosen)) * wts / wts.sum()).long().tolist()
        for k, q in enumerate(quota):
            if q <= 0:
                continue
            members = torch.nonzero((kept_owner == k) & ~taken).flatten()
            if len(members) == 0:
                continue
            best = members[torch.argsort(-p[members])[:q]].tolist()
            chosen.extend(best)
            taken[best] = True
    if fill_sep <= 0:
        need = budget - len(chosen)
        if need > 0:
            rest = torch.argsort(-p.masked_fill(taken, -1.0), stable=True)[:need]
            chosen.extend(rest.tolist())
        return chosen[:budget], K
    near = D[:, chosen].min(1).values
    order = torch.argsort(-p).tolist()
    for c in order:
        if len(chosen) >= budget:
            break
        if taken[c] or (fill_sep > 0 and float(near[c]) < fill_sep):
            continue
        chosen.append(c)
        taken[c] = True
        if fill_sep > 0:
            near = torch.minimum(near, D[:, c])
    for c in order:
        if len(chosen) >= budget:
            break
        if not taken[c]:
            chosen.append(c)
            taken[c] = True
    return chosen[:budget], K
