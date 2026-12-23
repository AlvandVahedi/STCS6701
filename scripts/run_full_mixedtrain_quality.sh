#!/usr/bin/env bash
set -euo pipefail
cd "${PROJECT_ROOT:-$(git rev-parse --show-toplevel)}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
O=outputs/full1000/mixedtrain_quality
L=${COVERAGE_LAB:-coverage_lab}
MODEL=outputs/coverage_guard_mixedtrain_random30/quality/model.joblib
BUDGET=outputs/full1000/budget2x_full.pkl
mkdir -p "$O"

echo "[1/6] applying frozen train-only quality model to union24 h1/h2 pools"
python selection/apply_candidate_quality.py --model "$MODEL" \
  --cache "$L/union24_h1" --pool "$L/union24_h1.pkl" --scores "$L/union24_h1_aceff.pkl" --sp "$L/union24_h1_sp.pkl" \
  --out "$O/h1_weights.pkl" > "$O/h1_apply.log" 2>&1
python selection/apply_candidate_quality.py --model "$MODEL" \
  --cache "$L/union24_h2" --pool "$L/union24_h2.pkl" --scores "$L/union24_h2_aceff.pkl" --sp "$L/union24_h2_sp.pkl" \
  --out "$O/h2_weights.pkl" > "$O/h2_apply.log" 2>&1
echo "apply done"

echo "[2/6] count-recalibrating p by the already-permitted submission count (predeclared formula, no new tuning)"
python - <<'PY'
import pickle, numpy as np, json
from pathlib import Path
O = Path('outputs/full1000/mixedtrain_quality')
budgets = pickle.load(open('outputs/full1000/budget2x_full.pkl', 'rb'))
audit_all = {}
for half in ('h1', 'h2'):
    w = pickle.load(open(O / f'{half}_weights.pkl', 'rb'))
    new = {}
    audit = {}
    for k, p in w.items():
        B = len(budgets[k])
        exponent = max(1., (B / 2) / 30.)
        new[k] = (-np.expm1(exponent * np.log1p(-np.clip(p, 0, 1 - 1e-7)))).astype(np.float32)
        audit[k] = {'reference_count_from_budget': B / 2, 'exponent': exponent}
    pickle.dump(new, open(O / f'{half}_weights_calibrated.pkl', 'wb'))
    audit_all[half] = audit
(O / 'calibration_audit.json').write_text(json.dumps({
    'formula': '1-(1-p)^max(1,(B/2)/30)', 'train_reference_cap': 30,
    'uses_test_reference_coordinates': False, 'molecules': audit_all}, indent=2) + '\n')
print('calibration done')
PY

echo "[3/6] production selection: plain + count-calibrated quality allocation, both halves"
for half in h1 h2; do
  for variant in plain calibrated; do
    if [ "$variant" = "plain" ]; then PRIOR="$O/${half}_weights.pkl"; else PRIOR="$O/${half}_weights_calibrated.pkl"; fi
    python selection/select_exact_coverage_pool.py \
      --pool "$L/union24_${half}.pkl" --budget-ref "$BUDGET" --prior "$PRIOR" \
      --posthoc-theta 0 --posthoc-beta 3 --posthoc-lam 0.75 \
      --out "$O/${variant}_${half}_selected.pkl" > "$O/${variant}_${half}_select.log" 2>&1 &
  done
done
wait
echo "selection done"

echo "[4/6] merging halves per variant"
python - <<'PY'
import pickle
from pathlib import Path
O = Path('outputs/full1000/mixedtrain_quality')
for variant in ('plain', 'calibrated'):
    a = pickle.load(open(O / f'{variant}_h1_selected.pkl', 'rb'))
    b = pickle.load(open(O / f'{variant}_h2_selected.pkl', 'rb'))
    assert not (set(a) & set(b)), 'h1/h2 key overlap'
    a.update(b)
    pickle.dump(a, open(O / f'{variant}_full_selected.pkl', 'wb'))
    print(variant, 'molecules', len(a), 'conformers', sum(map(len, a.values())))
PY

echo "[5/6] official CPU evaluation against the full test set (sequential, matches established n_workers usage)"
for variant in plain calibrated; do
  python evaluate_confs.py --confs "$O/${variant}_full_selected.pkl" --test_csv workdir/drugs_default/test_smiles.csv \
    --true_mols workdir/drugs_default/test_mols.pkl --n_workers 20 --dump_permol "$O/${variant}_full.permol.pkl" \
    > "$O/${variant}_eval.log" 2>&1
  echo "evaluated $variant"
done

echo "[6/6] paired comparison -- primary baselines are DMT-L and ETFlow, not E2"
python selection/paired_permol_table.py \
  --arm plain_quality_allocation="$O/plain_full.permol.pkl" \
  --arm count_calibrated="$O/calibrated_full.permol.pkl" \
  --arm dmt=outputs/full1000/dmtl2x_full.permol.pkl \
  --arm etflow=outputs/full1000/full_ETFlow.permol.pkl \
  --arm e2=outputs/full1000/full_ExactCov-E2.permol.pkl \
  --baseline dmt --baseline etflow \
  --out "$O/paired" > "$O/paired.txt"
cat "$O/paired.txt"
echo MIXEDTRAIN_QUALITY_FULL1000_DONE
