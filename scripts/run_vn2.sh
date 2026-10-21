#!/bin/bash
# VN2 experiments: cached forecasts, inventory-position baselines and adapters with both ordering policies.
# Usage: bash scripts/run_vn2.sh [stage ...]   stages: forecasts fm baselines train
set -e
cd "$(dirname "$0")/../dfa"
PY=${PYTHON:-python}
FM_LIBS=${FM_LIBS:-$(pwd)/../libs}
mkdir -p logs results

forecasts() { $PY -u vn2_forecast_chronos.py --variants raw,mask,agg3,cov,xl > logs/vn2_fc.log 2>&1; }
fm() {
  for m in timesfm tirex; do
    PYTHONPATH=$FM_LIBS/$m $PY -u vn2_forecast_fm.py $m > logs/vn2_fc_$m.log 2>&1
  done
}
baselines() { $PY -u vn2_baselines.py --out results/vn2_baselines.json > logs/vn2_baselines.log 2>&1; }
train() {
  # columns 6 and 7 of the adapter input are the two stockout features
  $PY -u vn2_train.py --bases chronos2_xl --out results/vn2.json > logs/vn2.log 2>&1
  $PY -u vn2_train.py --bases chronos2_xl --drop-features 6,7 --out results/vn2_lean.json > logs/vn2_lean.log 2>&1
  $PY -u vn2_train.py --bases chronos2_xl --ensemble-drop 6,7 --out results/vn2_ens.json > logs/vn2_ens.log 2>&1
}

for s in ${*:-forecasts baselines train}; do
  echo "== $s $(date +%H:%M:%S)"
  $s
done
echo "all done"
