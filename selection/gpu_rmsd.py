#!/usr/bin/env python
from __future__ import annotations

import numpy as np
import torch
from rdkit import Chem

def heavy_template(mol):
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    return heavy


def _element_graph(mol, heavy):
    pos = {h: i for i, h in enumerate(heavy)}
    rw = Chem.RWMol()
    for h in heavy:
        a = Chem.Atom(mol.GetAtomWithIdx(h).GetAtomicNum())
        a.SetNoImplicit(True)
        rw.AddAtom(a)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in pos and j in pos:
            rw.AddBond(pos[i], pos[j], Chem.BondType.SINGLE)
    g = rw.GetMol()
    g.UpdatePropertyCache(strict=False)
    return g


def _rdkit_graph(mol, heavy):
    try:
        san = Chem.RemoveHs(mol)
        assert san.GetNumAtoms() == len(heavy)
        src_of = {h: san.GetAtomWithIdx(i) for i, h in enumerate(heavy)}
        bond_of = {(heavy[b.GetBeginAtomIdx()], heavy[b.GetEndAtomIdx()]): b for b in san.GetBonds()}
    except Exception:
        src_of = {h: mol.GetAtomWithIdx(h) for h in heavy}
        bond_of = {(b.GetBeginAtomIdx(), b.GetEndAtomIdx()): b for b in mol.GetBonds()
                   if mol.GetAtomWithIdx(b.GetBeginAtomIdx()).GetAtomicNum() > 1
                   and mol.GetAtomWithIdx(b.GetEndAtomIdx()).GetAtomicNum() > 1}
    pos = {h: i for i, h in enumerate(heavy)}
    rw = Chem.RWMol()
    for h in heavy:
        src = src_of[h]
        a = Chem.Atom(src.GetAtomicNum())
        a.SetFormalCharge(src.GetFormalCharge())
        a.SetIsAromatic(src.GetIsAromatic())
        a.SetNoImplicit(True)
        rw.AddAtom(a)
    for (i, j), b in bond_of.items():
        rw.AddBond(pos[i], pos[j], b.GetBondType())
        if b.GetIsAromatic():
            rw.GetBondBetweenAtoms(pos[i], pos[j]).SetIsAromatic(True)
    deg = [0] * len(heavy)
    for b in rw.GetBonds():
        deg[b.GetBeginAtomIdx()] += 1
        deg[b.GetEndAtomIdx()] += 1
    for center in range(len(heavy)):
        term = [n.GetIdx() for n in rw.GetAtomWithIdx(center).GetNeighbors()
                if n.GetAtomicNum() in (7, 8) and deg[n.GetIdx()] == 1]
        if len(term) < 2:
            continue
        kinds = {rw.GetBondBetweenAtoms(center, t).GetBondType() for t in term}
        if Chem.BondType.DOUBLE not in kinds and Chem.BondType.AROMATIC not in kinds:
            continue
        for t in term:
            bond = rw.GetBondBetweenAtoms(center, t)
            bond.SetBondType(Chem.BondType.ONEANDAHALF)
            bond.SetIsAromatic(False)
            rw.GetAtomWithIdx(t).SetFormalCharge(0)
    g = rw.GetMol()
    g.UpdatePropertyCache(strict=False)
    return g


def automorphisms(mol, max_perms: int = 4096):
    heavy = heavy_template(mol)
    g = _rdkit_graph(mol, heavy)
    params = Chem.SubstructMatchParameters()
    params.uniquify = False
    params.maxMatches = max_perms
    params.useChirality = False
    matches = g.GetSubstructMatches(g, params)
    perms = np.asarray(matches, dtype=np.int64)
    if len(perms) == 0:
        perms = np.arange(len(heavy))[None]
    return heavy, perms


def mapping_to_template(template, mol, heavy_t, strict=False):
    heavy_m = heavy_template(mol)
    params = Chem.SubstructMatchParameters()
    params.useChirality = False
    match = _rdkit_graph(mol, heavy_m).GetSubstructMatch(_rdkit_graph(template, heavy_t), params)
    if len(match) != len(heavy_t) and not strict:
        match = _element_graph(mol, heavy_m).GetSubstructMatch(_element_graph(template, heavy_t))
    if len(match) != len(heavy_t):
        return None
    return np.asarray([heavy_m[i] for i in match], dtype=np.int64)


def topology_signature(mol):
    return (tuple(a.GetAtomicNum() for a in mol.GetAtoms()),
            tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds())))


def coords_in_template_order(template, mols, heavy_t, strict=False):
    cache = {}
    n = len(heavy_t)
    xyz = np.full((len(mols), n, 3), np.nan, dtype=np.float64)
    ok = np.zeros(len(mols), dtype=bool)
    for i, m in enumerate(mols):
        sig = topology_signature(m)
        if sig not in cache:
            cache[sig] = mapping_to_template(template, m, heavy_t, strict)
        idx = cache[sig]
        if idx is None:
            continue
        p = m.GetConformer().GetPositions()[idx]
        if np.isfinite(p).all():
            xyz[i] = p
            ok[i] = True
    return xyz, ok


def _lambda_max(S, E0):
    Sxx, Sxy, Sxz = S[..., 0, 0], S[..., 0, 1], S[..., 0, 2]
    Syx, Syy, Syz = S[..., 1, 0], S[..., 1, 1], S[..., 1, 2]
    Szx, Szy, Szz = S[..., 2, 0], S[..., 2, 1], S[..., 2, 2]
    K = torch.stack([
        torch.stack([Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx], -1),
        torch.stack([Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz], -1),
        torch.stack([Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy], -1),
        torch.stack([Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz], -1),
    ], -2)
    K2 = K @ K
    c2 = -0.5 * K2.diagonal(dim1=-2, dim2=-1).sum(-1)
    c1 = -(K2 * K).sum((-2, -1)) / 3.0
    c0 = torch.linalg.det(K)
    lam = E0.clone()
    for _ in range(60):
        lam2 = lam * lam
        f = (lam2 + c2) * lam2 + c1 * lam + c0
        df = 4 * lam2 * lam + 2 * c2 * lam + c1
        step = f / torch.where(df.abs() < 1e-30, torch.full_like(df, 1e-30), df)
        lam = lam - step
        if bool((step.abs() < 1e-11 * lam.abs().clamp_min(1.0)).all()):
            break
    return lam


class RMSDEngine:

    def __init__(self, template, device=None, max_perms: int = 4096):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.heavy, perms = automorphisms(template, max_perms)
        self.template = template
        self.perms = torch.as_tensor(perms, device=self.device)
        self.n = len(self.heavy)

    def coords(self, mols, strict=False):
        xyz, ok = coords_in_template_order(self.template, mols, self.heavy, strict)
        x = torch.as_tensor(xyz, device=self.device)
        x = x - x.mean(1, keepdim=True)
        return x, ok

    @torch.inference_mode()
    def pairwise(self, A, B, chunk_pairs: int = 1 << 21, dtype=torch.float64):
        na, nb = len(A), len(B)
        out = torch.empty((na, nb), dtype=dtype, device=self.device)
        ga = (A * A).sum((1, 2))
        gb = (B * B).sum((1, 2))
        P = len(self.perms)
        cols = max(1, min(nb, chunk_pairs // P))
        for t in range(0, nb, cols):
            Bp = B[t:t + cols][:, self.perms]
            cb = len(Bp)
            rows = max(1, chunk_pairs // (cb * P))
            for s in range(0, na, rows):
                a = A[s:s + rows]
                S = torch.einsum('ani,bpnj->abpij', a, Bp)
                E0 = 0.5 * (ga[s:s + rows, None, None] + gb[None, t:t + cb, None]).expand(S.shape[:3])
                lam = _lambda_max(S, E0.contiguous())
                r2 = (2 * E0 - 2 * lam).clamp_min(0) / self.n
                out[s:s + rows, t:t + cb] = r2.min(-1).values.sqrt().to(dtype)
        return out
