#!/usr/bin/env bash
set -euo pipefail
cd "${PROJECT_ROOT:-$(git rev-parse --show-toplevel)}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
O=outputs/reference_field/full1000
W=outputs/full1000/mixedtrain_quality
ALL="rf0mu02 rf0mu03 redmu01 redmu02 redmu03 redmu05 redmu08 redmu12 redmu03shuf"
CSV=workdir/drugs_default/test_smiles.csv
TRUE=workdir/drugs_default/test_mols.pkl

echo "[1/3] GPU evaluation of every part of every arm"
for arm in $ALL; do
  for part in h1 h1b h2; do
    f="$O/${part}_${arm}.pkl"
    [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
    python selection/gpu_evaluate_confs.py --confs "$f" --test_csv "$CSV" \
      --true_mols "$TRUE" --dump_permol "$O/part_${part}_${arm}.permol.pkl" \
      > "$O/part_${part}_${arm}.log" 2>&1 &
  done
  wait
  echo "  evaluated $arm"
done

echo "[2/3] concatenating the per-molecule records"
python - <<PY
import pickle
from pathlib import Path
O = Path('$O')
for arm in "$ALL".split():
    recs, seen = [], set()
    for part in ('h1', 'h1b', 'h2'):
        for d in pickle.load(open(O / f'part_{part}_{arm}.permol.pkl', 'rb')):
            if d['corrected_smi'] in seen:
                continue
            seen.add(d['corrected_smi'])
            recs.append(d)
    pickle.dump(recs, open(O / f'full_{arm}.permol.pkl', 'wb'))
    r = 100 * sum(d['cov_recall'] for d in recs) / len(recs)
    p = 100 * sum(d['cov_precision'] for d in recs) / len(recs)
    print(f'{arm:14s} {len(recs):4d} molecules   R {r:6.2f}  P {p:6.2f}', flush=True)
PY

echo "[3/3] paired table against the published full-cohort baselines"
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
  --out "$O/paired_full" > "$O/paired_full.txt"
cat "$O/paired_full.txt"
echo REFERENCE_FIELD_FULL1000_DONE
