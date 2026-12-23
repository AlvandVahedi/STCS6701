#!/usr/bin/env bash
set -euo pipefail
cd "${PROJECT_ROOT:-$(git rev-parse --show-toplevel)}"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
O=outputs/reference_field/quality_sf
L=${COVERAGE_LAB:-coverage_lab}
mkdir -p "$O"
python selection/train_candidate_quality.py --scale-free \
  --train-cache "$L/drive_train_5x" \
  --train-pool "${TRAIN_POOL:-drive_train_pool_over5.pkl}" \
  --train-scores outputs/basin_value_critic/drive_train_aceff.pkl \
  --train-sp outputs/coverage_guard_random30/quality/train_sp.pkl \
  --extra-train-cache "$L/etflow_train_2k" \
  --extra-train-pool results/c1_benchmark/etflow_TRAIN_2k_pool.pkl \
  --extra-train-scores outputs/etflow_train_2k_aceff.pkl \
  --extra-train-sp outputs/etflow_train_2k_sp.pkl \
  --apply-cache "$L/random30_20x" \
  --apply-pool outputs/oversaturation20x_random30/etflow8_sdedit12_20x.pkl \
  --apply-scores outputs/mlip_final_scores/random30_proposal20x_aceff_final.pkl \
  --apply-sp outputs/coverage_guard_random30/quality/apply_sp.pkl \
  --out "$O" > "$O/train.log" 2>&1
echo TRAIN_SF_DONE
python - <<'PY'
import pickle, numpy as np, pandas as pd, json
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score
L = Path(__import__('os').environ.get('COVERAGE_LAB', 'coverage_lab') + '/random30_20x')
idx = pd.read_csv(L / 'index.csv')
old = pickle.load(open('outputs/coverage_guard_mixedtrain_random30/quality/weights.pkl','rb'))
new = pickle.load(open('outputs/reference_field/quality_sf/weights.pkl','rb'))
rows = []
for _, r in idx.iterrows():
    z = np.load(L / r.file); k = r.corrected_smiles
    y = (np.nan_to_num(z['Dgp'], nan=9.).min(0) < .75).astype(int)
    if 0 < y.mean() < 1:
        rows.append(dict(mol=k, n=len(y), pos=y.mean(),
                         auc_old=roc_auc_score(y, old[k]), auc_new=roc_auc_score(y, new[k]),
                         ap_old=average_precision_score(y, old[k]), ap_new=average_precision_score(y, new[k])))
d = pd.DataFrame(rows)
print(f'random-30 within-molecule AUC: old {d.auc_old.mean():.4f}  scale-free {d.auc_new.mean():.4f}  '
      f'delta {d.auc_new.mean()-d.auc_old.mean():+.4f}  (n={len(d)})')
print(f'random-30 within-molecule AP : old {d.ap_old.mean():.4f}  scale-free {d.ap_new.mean():.4f}  '
      f'delta {d.ap_new.mean()-d.ap_old.mean():+.4f}')
print(f'molecules improved: {(d.auc_new>d.auc_old).sum()}/{len(d)}')
d.to_csv('outputs/reference_field/quality_sf/random30_auc.csv', index=False)
PY
echo QUALITY_SF_DONE
