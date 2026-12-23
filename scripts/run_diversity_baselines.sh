#!/usr/bin/env bash
set -uo pipefail
cd "${PROJECT_ROOT:-$(git rev-parse --show-toplevel)}"
L=${COVERAGE_LAB:-coverage_lab}
O=outputs/full1000
D=$O/diversity_baseline
BUD=$O/budget2x_full.pkl
S=selection/select_diversity_baseline.py
run() {
  [ -f "$D/$1_fps.pkl" ] && [ -f "$D/$1_kmed.pkl" ] && { echo "skip $1"; return; }
  python $S --pool "$2" --budget-ref $BUD --out "$D/$1" > "$D/$1.log" 2>&1 && echo "done $1"
}
run u24_h1 $L/union24_h1.pkl
run u24_h2 $L/union24_h2.pkl
run b16_h1 outputs/oversaturation16x_500/pool_16x.pkl
run b16_h2 $O/bank16x_h2.pkl
echo DIVERSITY_BASELINES_ALL_DONE
