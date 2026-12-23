#!/usr/bin/env bash
set -euo pipefail
cd "${PROJECT_ROOT:-$(git rev-parse --show-toplevel)}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
O=outputs/reference_field/full1000
W=outputs/full1000/mixedtrain_quality
L=${COVERAGE_LAB:-coverage_lab}
K=outputs/reference_field/kappa_geo.json
RHO=outputs/reference_field/rho_train.json
BUDGET=outputs/full1000/budget2x_full.pkl
ARMLIST="rf0mu02 rf0mu03 redmu01 redmu02 redmu03 redmu05 redmu08 redmu12 redmu03shuf"
mkdir -p "$O"

for half in h1 h2; do
  python selection/select_reference_field.py \
    --pool "$L/union24_${half}.pkl" --budget-ref "$BUDGET" --prior "$W/${half}_weights.pkl" \
    --kernel "$K" --redundancy "$RHO" --iters 30 --half --sparse-above 10000 \
    --arm 'rf0mu02:mu=0.2' --arm 'rf0mu03:mu=0.3' \
    --arm 'redmu01:mu=0.1,red=1' --arm 'redmu02:mu=0.2,red=1' --arm 'redmu03:mu=0.3,red=1' \
    --arm 'redmu05:mu=0.5,red=1' --arm 'redmu08:mu=0.8,red=1' --arm 'redmu12:mu=1.2,red=1' \
    --arm 'redmu03shuf:mu=0.3,red=1,shuffle=20260922' \
    --out "$O/${half}.pkl" > "$O/${half}.select.log" 2>&1 &
done
wait
echo "selection done"

python - <<PY
import pickle
from pathlib import Path
O = Path('$O')
for arm in "$ARMLIST".split():
    a = pickle.load(open(O / f'h1_{arm}.pkl', 'rb'))
    b = pickle.load(open(O / f'h2_{arm}.pkl', 'rb'))
    assert not (set(a) & set(b)), 'h1/h2 key overlap'
    a.update(b)
    pickle.dump(a, open(O / f'full_{arm}.pkl', 'wb'))
    print(arm, 'molecules', len(a), 'conformers', sum(map(len, a.values())), flush=True)
PY

for arm in $ARMLIST; do
  python evaluate_confs.py --confs "$O/full_${arm}.pkl" --test_csv workdir/drugs_default/test_smiles.csv \
    --true_mols workdir/drugs_default/test_mols.pkl --n_workers 16 \
    --dump_permol "$O/full_${arm}.permol.pkl" > "$O/full_${arm}.eval.log" 2>&1
  echo "evaluated $arm"; grep -E "Coverage" "$O/full_${arm}.eval.log" | head -2
done

python selection/paired_permol_table.py \
  --arm RF_mu02="$O/full_rf0mu02.permol.pkl" \
  --arm RF_mu03="$O/full_rf0mu03.permol.pkl" \
  --arm RFred_mu01="$O/full_redmu01.permol.pkl" \
  --arm RFred_mu02="$O/full_redmu02.permol.pkl" \
  --arm RFred_mu03="$O/full_redmu03.permol.pkl" \
  --arm RFred_mu05="$O/full_redmu05.permol.pkl" \
  --arm RFred_mu08="$O/full_redmu08.permol.pkl" \
  --arm RFred_mu12="$O/full_redmu12.permol.pkl" \
  --arm RFred_mu03_shuffled="$O/full_redmu03shuf.permol.pkl" \
  --arm quality_allocation="$W/plain_full.permol.pkl" \
  --arm ExactCov_E2_16x=outputs/full1000/full_ExactCov-E2.permol.pkl \
  --arm DMT=outputs/full1000/dmtl2x_full.permol.pkl \
  --arm ETFlow=outputs/full1000/full_ETFlow.permol.pkl \
  --baseline DMT --baseline quality_allocation --baseline ETFlow \
  --out "$O/paired" > "$O/paired.txt"
cat "$O/paired.txt"
echo REFERENCE_FIELD_FULL1000_DONE
