#!/usr/bin/env python
from __future__ import annotations

import argparse
import pickle
import time

import numpy as np
import torch
from rdkit import Chem

EV_KCAL = 23.060547830619


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--atom-budget', type=int, default=60000)
    a = ap.parse_args()
    from aimnet2calc import AIMNet2Calculator
    calc = AIMNet2Calculator('aimnet2')
    with open(a.pool, 'rb') as f:
        pool = pickle.load(f)
    out = {'index_map': {}, 'energy': {}, 'fmax': {}, 'frms': {}, 'pool': a.pool}
    t0, done, total = time.time(), 0, sum(map(len, pool.values()))
    for k, (key, mols) in enumerate(pool.items(), 1):
        z = np.asarray([at.GetAtomicNum() for at in mols[0].GetAtoms()], np.int64)
        charge = float(Chem.GetFormalCharge(mols[0]))
        idx = [i for i, m in enumerate(mols) if np.isfinite(m.GetConformer().GetPositions()).all()
               and m.GetNumAtoms() == len(z)]
        xyz = np.stack([mols[i].GetConformer().GetPositions() for i in idx]).astype(np.float32)
        per = max(1, a.atom_budget // len(z))
        E, FM, FR = [], [], []
        for s in range(0, len(idx), per):
            x = torch.as_tensor(xyz[s:s + per], device='cuda')
            n = len(x)
            res = calc.eval({'coord': x.reshape(-1, 3),
                             'numbers': torch.as_tensor(np.tile(z, n), device='cuda'),
                             'mol_idx': torch.repeat_interleave(torch.arange(n, device='cuda'), len(z)),
                             'charge': torch.full((n,), charge, device='cuda')}, forces=True)
            f = res['forces'].detach().reshape(n, len(z), 3).norm(dim=-1)
            E.append(res['energy'].detach().flatten().double().cpu().numpy() * EV_KCAL)
            FM.append(f.max(1).values.cpu().numpy())
            FR.append(f.pow(2).mean(1).sqrt().cpu().numpy())
        out['index_map'][key] = idx
        out['energy'][key] = np.concatenate(E)
        out['fmax'][key] = np.concatenate(FM)
        out['frms'][key] = np.concatenate(FR)
        done += len(mols)
        if k % 25 == 0 or k == len(pool):
            el = time.time() - t0
            print(f'[{k}/{len(pool)}] {done}/{total} conformers {el / 60:.1f} min '
                  f'ETA {el / done * (total - done) / 60:.1f} min', flush=True)
    with open(a.out, 'wb') as f:
        pickle.dump(out, f)


if __name__ == '__main__':
    main()
