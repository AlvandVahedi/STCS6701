#!/usr/bin/env python
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

THETA = 0.75


@dataclass
class RedundancyModel:
    step: float
    vals: np.ndarray
    meta: dict

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        vals = [1.0 if v is None else float(v) for v in d['rho_by_separation']]
        raw = list(vals)
        vals = np.clip(np.asarray(vals, float), 0.0, 1.0)
        return cls(float(d['vstep']), vals, {'source': str(path), 'raw': raw,
                                             'rho_global': d.get('rho_global'), 'clamped_to': 1.0})

    @classmethod
    def constant(cls, rho: float):
        return cls(10.0, np.full(1, float(rho)), {'kind': 'constant', 'rho': float(rho)})

    def table(self, device) -> torch.Tensor:
        return torch.as_tensor(np.append(self.vals, self.vals[-1]), device=device, dtype=torch.float32)


@dataclass
class CoverageKernel:
    step: float
    vals: np.ndarray
    meta: dict

    @property
    def cutoff(self) -> float:
        return self.step * len(self.vals)

    @classmethod
    def hard(cls, theta: float = THETA, step: float = .02):
        n = int(round(theta / step))
        return cls(step, np.ones(n), {'kind': 'hard_indicator', 'theta': theta})

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        return cls(float(d['step']), np.asarray(d['vals'], float), d.get('meta', {}))

    def save(self, path):
        Path(path).write_text(json.dumps(
            {'step': self.step, 'vals': [float(v) for v in self.vals], 'meta': self.meta}, indent=2) + '\n')

    def table(self, device, dtype=torch.float32) -> torch.Tensor:
        return torch.as_tensor(np.append(self.vals, 0.0), device=device, dtype=dtype)

    @torch.inference_mode()
    def apply(self, D: torch.Tensor, out_dtype=torch.float32) -> torch.Tensor:
        tab = self.table(D.device, out_dtype)
        b = torch.clamp((D / self.step).floor().long(), min=0, max=len(self.vals))
        return tab[b]


class SparseCoverage:

    def __init__(self, D: torch.Tensor, kernel: 'CoverageKernel', row_chunk: int = 8192):
        N = D.shape[0]
        cut = kernel.cutoff
        rows, cols, dv = [], [], []
        for s0 in range(0, N, row_chunk):
            blk = D[s0:s0 + row_chunk]
            r, c = torch.nonzero(blk < cut, as_tuple=True)
            rows.append((r + s0).int())
            cols.append(c.int())
            dv.append(blk[r, c].float())
        self.N = N
        self.rows = torch.cat(rows)
        self.cols = torch.cat(cols)
        self.dv = torch.cat(dv)
        self.kv = kernel.apply(self.dv)
        self.crow = torch.zeros(N + 1, dtype=torch.int64, device=D.device)
        self.crow[1:] = torch.bincount(self.rows.long(), minlength=N).cumsum(0)
        self.csr = torch.sparse_csr_tensor(self.crow, self.cols.long(), self.kv.float(), size=(N, N))
        self.colsum = torch.zeros(N, device=D.device).index_add_(0, self.cols.long(), self.kv.float())

    @property
    def nnz(self):
        return int(self.kv.numel())

    def matvec(self, v):
        return torch.mv(self.csr, v.float())

    def column(self, c):
        a, b = int(self.crow[c]), int(self.crow[c + 1])
        return self.cols[a:b].long(), self.kv[a:b].float(), self.dv[a:b]


@torch.inference_mode()
def deconvolve_sparse(S: 'SparseCoverage', p, n_ref, iters=30, p_clip=1e-3, eps=1e-9):
    eta_obs = -torch.log1p(-p.float().clamp(0.0, 1.0 - p_clip))
    lam = torch.full((S.N,), float(n_ref) / S.N, device=p.device, dtype=torch.float32)
    K1 = S.colsum.clamp_min(eps)
    for _ in range(iters):
        pred = S.matvec(lam).clamp_min(eps)
        lam = lam * (S.matvec(eta_obs / pred) / K1)
        t = float(lam.sum())
        if t <= eps:
            return torch.full((S.N,), float(n_ref) / S.N, device=p.device)
        lam = lam * (n_ref / t)
    return lam


@torch.inference_mode()
def expected_greedy_sparse(S: 'SparseCoverage', lam, q, budget: int, mu: float, n_ref: float,
                           redundancy: 'RedundancyModel | None' = None,
                           nu: float = 0.0, amr_cut: float = 1.15,
                           hq: torch.Tensor | None = None, eta_p: float = 0.0,
                           lam_nu: torch.Tensor | None = None):
    N = S.N
    budget = min(budget, N)
    prec_gain = (mu / max(budget, 1)) * (q.float() if eta_p <= 0 or hq is None
                                         else q.float() + eta_p * hq.float())
    w = (lam / max(float(n_ref), 1e-9)).float()
    w_nu = w if lam_nu is None else (lam_nu / max(float(n_ref), 1e-9)).float()
    cur = torch.zeros(N, device=q.device)
    use_red = redundancy is not None
    rest = torch.ones(N, device=q.device) if use_red else None
    near = torch.full((N,), 1e9, device=q.device) if use_red else None
    rho_tab = redundancy.table(q.device) if use_red else None
    taken = torch.zeros(N, dtype=torch.bool, device=q.device)
    chosen: list[int] = []
    ri, ci, kvf = S.rows.long(), S.cols.long(), S.kv.float()
    wr = w[ri]
    hv = (1 - S.dv.float() / amr_cut).clamp_min(0) if nu > 0 else None
    cur_h = torch.zeros(N, device=q.device) if nu > 0 else None

    def _rho_vec():
        b = torch.clamp((near / redundancy.step).floor().long(), 0, len(redundancy.vals))
        return rho_tab[b]

    while len(chosen) < budget:
        cr = cur[ri]
        if use_red:
            rr = _rho_vec()[ci]
            rest_r = rest[ri]
            miss = (1 - cr) * rest_r
            new_miss = torch.where(kvf > cr, (1 - kvf) * rest_r * (1 - rr * cr).clamp_min(0),
                                   miss * (1 - rr * kvf).clamp_min(0))
            contrib = wr * (miss - new_miss)
        else:
            contrib = wr * (kvf - cr).clamp_min(0)
        if nu > 0:
            contrib = contrib + nu * w_nu[ri] * (hv - cur_h[ri]).clamp_min(0)
        gain = torch.zeros(N, device=q.device).index_add_(0, ci, contrib)
        total = gain + prec_gain
        total[taken] = -1e30
        best = int(torch.argmax(total))
        chosen.append(best)
        taken[best] = True
        idx, kv, dvv = S.column(best)
        if nu > 0:
            cur_h[idx] = torch.maximum(cur_h[idx], (1 - dvv.float() / amr_cut).clamp_min(0))
        old = cur[idx]
        if use_red:
            r_c = float(_rho_vec()[best])
            rest[idx] = torch.where(kv > old, rest[idx] * (1 - r_c * old).clamp_min(0),
                                    rest[idx] * (1 - r_c * kv).clamp_min(0))
            near[idx] = torch.minimum(near[idx], dvv.float())
        cur[idx] = torch.maximum(old, kv)
    covered = (1 - (1 - cur) * rest) if use_red else cur
    return chosen, {'expected_recall': float((lam * covered).sum() / max(n_ref, 1e-9)),
                    'expected_precision': float(q[torch.as_tensor(chosen, device=q.device)].mean()),
                    'budget': len(chosen), 'nnz': S.nnz, 'n_cand': N, 'n_ref': n_ref}


@torch.inference_mode()
def expected_nearest_distance(D: torch.Tensor, lam: torch.Tensor, cut: float,
                              n_radii: int = 12, row_chunk: int = 4096) -> torch.Tensor:
    N = D.shape[0]
    rs = torch.linspace(cut / n_radii, cut, n_radii, device=D.device)
    dr = float(cut / n_radii)
    out = torch.zeros(N, device=D.device)
    for s0 in range(0, N, row_chunk):
        blk = D[s0:s0 + row_chunk].float()
        acc = torch.zeros(blk.shape[0], device=D.device)
        for r in rs:
            acc = acc + torch.exp(-((blk < r).float() @ lam))
        out[s0:s0 + row_chunk] = acc * dr
    return out


@torch.inference_mode()
def expected_nearest_distance_sparse(S: 'SparseCoverage', lam: torch.Tensor, cut: float,
                                     n_radii: int = 12) -> torch.Tensor:
    rs = torch.linspace(cut / n_radii, cut, n_radii, device=lam.device)
    dr = float(cut / n_radii)
    rows = S.rows.long()
    lam_c = lam.float()[S.cols.long()]
    out = torch.zeros(S.N, device=lam.device)
    for r in rs:
        m = S.dv < r
        Lam = torch.zeros(S.N, device=lam.device).index_add_(0, rows[m], lam_c[m])
        out += torch.exp(-Lam)
    return out * dr


@torch.inference_mode()
def kmv(K: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return (K @ v.to(K.dtype)).float()


@torch.inference_mode()
def deconvolve(K: torch.Tensor, p: torch.Tensor, n_ref: float, iters: int = 120,
               p_clip: float = 1e-3, hardcore_mask: torch.Tensor | None = None,
               eps: float = 1e-9) -> torch.Tensor:
    N = K.shape[0]
    eta_obs = -torch.log1p(-p.float().clamp(0.0, 1.0 - p_clip))
    lam = torch.full((N,), float(n_ref) / N, device=K.device, dtype=torch.float32)
    K1 = K.sum(0, dtype=torch.float32).clamp_min(eps)
    for _ in range(iters):
        pred = kmv(K, lam).clamp_min(eps)
        lam = lam * (kmv(K, eta_obs / pred) / K1)
        if hardcore_mask is not None:
            ball = hardcore_mask.to(torch.float32) @ lam
            lam = lam * (1.0 / ball.clamp_min(1.0))
        s = float(lam.sum())
        if s <= eps:
            return torch.full((N,), float(n_ref) / N, device=K.device)
        lam = lam * (n_ref / s)
    return lam


@torch.inference_mode()
def expected_greedy(K: torch.Tensor, lam: torch.Tensor, q: torch.Tensor, budget: int,
                    mu: float, n_ref: float, row_chunk: int = 4096,
                    init: list[int] | None = None, rho: float = 0.0,
                    D: torch.Tensor | None = None,
                    redundancy: 'RedundancyModel | None' = None,
                    sep_cutoff: float | None = None,
                    nu: float = 0.0, amr_cut: float = 1.15,
                    hq: torch.Tensor | None = None, eta_p: float = 0.0,
                    lam_nu: torch.Tensor | None = None) -> tuple[list[int], dict]:
    N = K.shape[0]
    budget = min(budget, N)
    prec_gain = (mu / max(budget, 1)) * (q if eta_p <= 0 or hq is None else q + eta_p * hq)
    cur = torch.zeros(N, device=K.device, dtype=K.dtype)
    if nu > 0 and D is None:
        raise ValueError('the AMR term needs the RMSD matrix D')
    cur_h = torch.zeros(N, device=K.device, dtype=torch.float32) if nu > 0 else None
    use_red = redundancy is not None or rho > 0
    if redundancy is not None and D is None:
        raise ValueError('a separation-dependent redundancy model needs the RMSD matrix D')
    rest = torch.ones(N, device=K.device, dtype=torch.float32) if use_red else None
    rho_tab = redundancy.table(K.device) if redundancy is not None else None
    near = torch.full((N,), 1e9, device=K.device, dtype=torch.float32) if redundancy is not None else None
    taken = torch.zeros(N, dtype=torch.bool, device=K.device)
    chosen: list[int] = []
    trace = {'cov_gain': [], 'prec_gain': []}
    w = lam / max(float(n_ref), 1e-9)
    w_nu = w if lam_nu is None else lam_nu / max(float(n_ref), 1e-9)

    def _rho_vec():
        if redundancy is None:
            return None
        n = near if sep_cutoff is None else torch.where(near > sep_cutoff, 1e9, near)
        b = torch.clamp((n / redundancy.step).floor().long(), 0, len(redundancy.vals))
        return rho_tab[b]

    def _take(c):
        nonlocal cur, rest, near, cur_h
        kc = K[:, c].float()
        if nu > 0:
            cur_h = torch.maximum(cur_h, (1 - D[:, c].float() / amr_cut).clamp_min(0))
        if use_red:
            r_c = float(_rho_vec()[c]) if redundancy is not None else rho
            newer = kc > cur.float()
            rest = torch.where(newer, rest * (1 - r_c * cur.float()).clamp_min(0),
                               rest * (1 - r_c * kc).clamp_min(0))
        cur = torch.maximum(cur, K[:, c])
        if near is not None:
            near = torch.minimum(near, D[:, c].float())

    for c in (init or []):
        chosen.append(int(c))
        taken[c] = True
        _take(c)
    while len(chosen) < budget:
        gain = torch.zeros(N, device=K.device, dtype=torch.float32)
        rv = _rho_vec() if redundancy is not None else None
        for s in range(0, N, row_chunk):
            blk = K[s:s + row_chunk].float()
            t = cur[s:s + row_chunk, None].float()
            if use_red:
                rr = rv[None, :] if rv is not None else rho
                r = rest[s:s + row_chunk, None]
                miss = (1 - t) * r
                new_miss = torch.where(blk > t, (1 - blk) * r * (1 - rr * t).clamp_min(0),
                                       miss * (1 - rr * blk).clamp_min(0))
                gain += (w[s:s + row_chunk, None] * (miss - new_miss)).sum(0)
            else:
                gain += (w[s:s + row_chunk, None] * (blk - t).clamp_min(0)).sum(0)
            if nu > 0:
                hb = (1 - D[s:s + row_chunk].float() / amr_cut).clamp_min(0)
                gain += nu * (w_nu[s:s + row_chunk, None]
                              * (hb - cur_h[s:s + row_chunk, None]).clamp_min(0)).sum(0)
        total = gain + prec_gain
        total[taken] = -1e30
        best = int(torch.argmax(total))
        trace['cov_gain'].append(float(gain[best]))
        trace['prec_gain'].append(float(prec_gain[best]))
        chosen.append(best)
        taken[best] = True
        _take(best)
    covered = (1 - (1 - cur.float()) * rest) if use_red else cur.float()
    exp_recall = float((lam * covered).sum() / max(n_ref, 1e-9))
    exp_prec = float(q[torch.as_tensor(chosen, device=K.device)].mean()) if chosen else 0.0
    info = {'expected_recall': exp_recall, 'expected_precision': exp_prec,
            'n_coverage_dominant': int(sum(a > b for a, b in zip(trace['cov_gain'], trace['prec_gain']))),
            'budget': len(chosen)}
    if nu > 0:
        info['expected_closeness'] = float((lam * cur_h).sum() / max(n_ref, 1e-9))
    return chosen, info


@torch.inference_mode()
def select_molecule(D: torch.Tensor, p: np.ndarray, budget: int, kernel: CoverageKernel,
                    mu: float = 1.0, n_ref: float | None = None, iters: int = 120,
                    hardcore_radius: float = 0.0, uniform_lam: bool = False,
                    raw_q: bool = False, rho: float = 0.0,
                    redundancy: 'RedundancyModel | None' = None,
                    lam_floor: float = 0.0, q_offset: torch.Tensor | None = None,
                    nu: float = 0.0, eta_p: float = 0.0,
                    d_pred: np.ndarray | None = None,
                    stage2_frac: float = 0.0,
                    fill_sep: float = 0.0,
                    dist_floor: float = 0.0,
                    nu_floor: float = 0.0) -> tuple[list[int], dict]:
    N = D.shape[0]
    n_ref = float(budget / 2 if n_ref is None else n_ref)
    K = kernel.apply(D)
    pt = torch.as_tensor(np.asarray(p, dtype=np.float32), device=D.device)
    mask = None
    if hardcore_radius > 0:
        mask = D < hardcore_radius
    if uniform_lam:
        lam = torch.full((N,), n_ref / N, device=D.device)
    else:
        lam = deconvolve(K, pt, n_ref, iters=iters, hardcore_mask=mask)
    if lam_floor > 0:
        lam = (1 - lam_floor) * lam + lam_floor * (n_ref / N)
    eta = kmv(K, lam)
    q = pt.clamp(0, 1) if raw_q else -torch.expm1(-eta)
    if q_offset is not None:
        q = (q + q_offset).clamp(0, 1)
    lam_d = lam if dist_floor <= 0 else (1 - dist_floor) * lam + dist_floor * (n_ref / N)
    hq = None
    if eta_p > 0:
        cut = kernel.cutoff
        if d_pred is not None:
            dv = torch.as_tensor(np.asarray(d_pred, np.float32), device=D.device)
            hq = (1.0 - dv / cut).clamp(0, 1)
        else:
            hq = (1.0 - expected_nearest_distance(D, lam_d, cut) / cut).clamp(0, 1)
    b1 = budget if stage2_frac <= 0 else max(1, budget - int(round(stage2_frac * budget)))
    lam_nu = None if nu_floor <= 0 else (1 - nu_floor) * lam + nu_floor * (n_ref / N)
    sel, info = expected_greedy(K, lam, q, b1, mu, n_ref, rho=rho, hq=hq, eta_p=eta_p,
                                lam_nu=lam_nu,
                                D=D if (redundancy is not None or nu > 0) else None,
                                redundancy=redundancy,
                                sep_cutoff=kernel.cutoff if redundancy is not None else None,
                                nu=nu, amr_cut=kernel.cutoff)
    if stage2_frac > 0 and len(sel) < budget:
        if d_pred is not None:
            dv = torch.as_tensor(np.asarray(d_pred, np.float32), device=D.device)
        else:
            dv = expected_nearest_distance(D, lam_d, kernel.cutoff)
        order = torch.argsort(dv)
        taken = torch.zeros(N, dtype=torch.bool, device=D.device)
        taken[torch.as_tensor(sel, device=D.device, dtype=torch.long)] = True
        fills = []
        blocked = taken.clone()
        for j in order.tolist():
            if len(sel) + len(fills) >= budget:
                break
            if blocked[j]:
                continue
            fills.append(j)
            if fill_sep > 0:
                blocked |= D[j] < fill_sep
            else:
                blocked[j] = True
        if fill_sep > 0 and len(sel) + len(fills) < budget:
            chosen = taken.clone()
            chosen[torch.as_tensor(fills, device=D.device, dtype=torch.long)] = True
            for j in order.tolist():
                if len(sel) + len(fills) >= budget:
                    break
                if not chosen[j]:
                    fills.append(j)
                    chosen[j] = True
        sel = list(sel) + fills
        info.update(stage1=b1, stage2=len(fills), fill_sep=fill_sep, dist_floor=dist_floor,
                    fill_dhat=float(dv[torch.as_tensor(fills, device=D.device)].mean())
                    if fills else 0.0)
    info.update(n_cand=N, n_ref=n_ref, lam_entropy=float(-(lam / n_ref * torch.log(lam / n_ref + 1e-12)).sum()),
                lam_top10_frac=float(torch.topk(lam, min(10, N)).values.sum() / n_ref),
                mean_q=float(q.mean()), mean_p=float(pt.mean()))
    return sel, info
