#!/usr/bin/env python
from __future__ import annotations

import numpy as np
import torch


def density(D: torch.Tensor, radius: float) -> torch.Tensor:
    return (D < radius).float().sum(1)


@torch.inference_mode()
def softcov(D: torch.Tensor, budget: int, r: float = .75, tau: float = 0.0,
            alpha: float = 0.0, density_radius: float | None = None,
            extra_weight: torch.Tensor | None = None, shrink: float = .8,
            min_r: float = .1, init: list[int] | None = None) -> list[int]:
    N = D.shape[0]
    budget = min(budget, N)
    dens = density(D, density_radius or r)
    w = dens.clamp_min(1).pow(-alpha)
    if extra_weight is not None:
        w = w * extra_weight
    w = w / w.sum()
    chosen: list[int] = list(init or [])
    taken = torch.zeros(N, dtype=torch.bool, device=D.device)
    taken[chosen] = True
    rr = r
    while len(chosen) < budget:
        K = torch.sigmoid((rr - D) / tau) if tau > 0 else (D < rr).float()
        cur = K[:, chosen].max(1).values if chosen else torch.zeros(N, device=D.device)
        stalled = False
        while len(chosen) < budget:
            if tau > 0:
                gain = torch.zeros(N, device=D.device)
                for s in range(0, N, 8192):
                    gain += (w[s:s + 8192, None] * (K[s:s + 8192] - cur[s:s + 8192, None]).clamp_min(0)).sum(0)
            else:
                gain = K.T @ (w * (1 - cur))
            gain[taken] = -1
            best = int(torch.argmax(gain + 1e-9 * dens / N))
            if float(gain[best]) <= 1e-7:
                stalled = True
                break
            chosen.append(best)
            taken[best] = True
            cur = torch.maximum(cur, K[:, best])
        if not stalled:
            break
        if rr <= min_r:
            rest = torch.argsort(-dens.masked_fill(taken, -1))
            chosen.extend(int(i) for i in rest[:budget - len(chosen)])
            break
        rr = max(min_r, rr * shrink)
    return chosen[:budget]


def load_matrix(npz, device):
    z = np.load(npz)
    D = torch.as_tensor(z['Dpp'].astype(np.float32), device=device)
    return D, z


def energy_weight(blob, key, cand, n_pool, window, soft):
    full = np.full(n_pool, np.nan)
    full[np.asarray(blob['index_map'][key], int)] = np.asarray(blob['scores'][key], float)
    s = full[cand]
    dE = np.nanmax(s) - s
    dE = np.where(np.isfinite(dE), dE, np.nanmax(dE))
    return 1.0 / (1.0 + np.exp(np.clip(-(window - dE) / soft, -60, 60)))
