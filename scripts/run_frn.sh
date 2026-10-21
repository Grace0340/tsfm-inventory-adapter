#!/bin/bash
# FreshRetailNet-50K experiments: semi-synthetic worlds, cached forecasts, and all training runs.
# Usage: bash scripts/run_frn.sh [stage ...]   stages: worlds forecasts fm main select fixed review ensemble hetero
# Without arguments all stages run in order. Runs inside a stage are started in parallel and need about
# 24 GB of GPU memory in total; set JOBS=1 to run them one after the other.
set -e
cd "$(dirname "$0")/../dfa"
PY=${PYTHON:-python}
FM_LIBS=${FM_LIBS:-$(pwd)/../libs}
JOBS=${JOBS:-0}
mkdir -p logs results
bg() { if [ "$JOBS" = "1" ]; then "$@"; else "$@" & fi; }

LEAN="--fixed-drop stockout,calendar,covariates"
TRAIN="$PY -u frn_train.py"

worlds() {
  # main world: 10,000 series, 20% stocked-out hours within 6-22h, shelf life 3 days
  FRN_CACHE=cache_frn $PY frn_prepare.py > logs/prep_main.log 2>&1
  # stockout share and shelf life
  for cfg in "oos10 3 0.10" "oos30 3 0.30" "m2 2 0.20" "m5 5 0.20"; do
    set -- $cfg
    FRN_CACHE=cache_frn_$1 FRN_M=$2 $PY frn_prepare.py --target-oos $3 > logs/prep_$1.log 2>&1
  done
  # fresh samples, disjoint from the main sample
  FRN_CACHE=cache_frn_fresh $PY frn_prepare.py --seed 1 --exclude cache_frn --target-oos 0.20 > logs/prep_fresh.log 2>&1
  FRN_CACHE=cache_frn_fresh30 $PY frn_prepare.py --seed 1 --exclude cache_frn --target-oos 0.30 > logs/prep_fresh30.log 2>&1
  # hourly truth that the recovery estimator does not match
  FRN_CACHE=cache_frn_mis1 $PY frn_prepare.py --target-oos 0.20 --hourly-alpha 20 --tilt 1.0 > logs/prep_mis1.log 2>&1
  FRN_CACHE=cache_frn_mis2 $PY frn_prepare.py --target-oos 0.20 --hourly-alpha 5 --tilt 2.0 > logs/prep_mis2.log 2>&1
}

forecasts() {
  FRN_CACHE=cache_frn $PY frn_forecast.py --variants obs,mask,rec,truth,rec_cov > logs/fc_main.log 2>&1
  for c in oos10 oos30 m2 m5; do
    FRN_CACHE=cache_frn_$c $PY frn_forecast.py --variants obs,rec_cov > logs/fc_$c.log 2>&1
  done
  for c in fresh fresh30 mis1 mis2; do
    FRN_CACHE=cache_frn_$c $PY frn_forecast.py --variants rec_cov > logs/fc_$c.log 2>&1
  done
}

fm() {
  # TimesFM-2.5 and TiRex, each installed into its own folder under $FM_LIBS (see README)
  for m in timesfm tirex; do
    FRN_CACHE=cache_frn PYTHONPATH=$FM_LIBS/$m $PY -u frn_forecast_fm.py $m > logs/fc_$m.log 2>&1
  done
}

main() {
  # forecast contexts, label types, tuned pinball adapters and feature-group ablations on the main world
  R="--bases chronos2_obs,chronos2_rec_cov,ma_rec"
  bg env FRN_CACHE=cache_frn $TRAIN --fair-pinball --bases chronos2_obs,chronos2_rec,chronos2_rec_cov,chronos2_truth,ma_rec \
     --ablate covariates,stockout,forecast,history,calendar --out results/frn_main.json > logs/main.log 2>&1
  bg env FRN_CACHE=cache_frn FRN_WASTE=0.25 $TRAIN --fair-pinball $R --out results/frn_waste025.json > logs/waste025.log 2>&1
  bg env FRN_CACHE=cache_frn FRN_WASTE=1.0 $TRAIN --fair-pinball $R --out results/frn_waste100.json > logs/waste100.log 2>&1
  bg env FRN_CACHE=cache_frn_oos10 FRN_M=3 $TRAIN --fair-pinball $R --out results/frn_oos10.json > logs/oos10.log 2>&1
  bg env FRN_CACHE=cache_frn_oos30 FRN_M=3 $TRAIN --fair-pinball $R --out results/frn_oos30.json > logs/oos30.log 2>&1
  bg env FRN_CACHE=cache_frn_m2 FRN_M=2 $TRAIN --fair-pinball $R --out results/frn_m2.json > logs/m2.log 2>&1
  bg env FRN_CACHE=cache_frn_m5 FRN_M=5 $TRAIN --fair-pinball $R --out results/frn_m5.json > logs/m5.log 2>&1
  wait
}

select_features() {
  # feature set of the main adapter chosen by validation cost, in seven settings
  FS="none;calendar;covariates;calendar,covariates;stockout,calendar,covariates"
  P="$TRAIN --fair-pinball --bases chronos2_rec_cov --label-set truth --feature-sets $FS"
  bg env FRN_CACHE=cache_frn $P --out results/select_main.json > logs/select_main.log 2>&1
  bg env FRN_CACHE=cache_frn_oos10 $P --out results/select_oos10.json > logs/select_oos10.log 2>&1
  bg env FRN_CACHE=cache_frn_oos30 $P --out results/select_oos30.json > logs/select_oos30.log 2>&1
  bg env FRN_CACHE=cache_frn_m2 FRN_M=2 $P --out results/select_m2.json > logs/select_m2.log 2>&1
  bg env FRN_CACHE=cache_frn_m5 FRN_M=5 $P --out results/select_m5.json > logs/select_m5.log 2>&1
  bg env FRN_CACHE=cache_frn FRN_WASTE=0.25 $P --out results/select_waste025.json > logs/select_waste025.log 2>&1
  bg env FRN_CACHE=cache_frn FRN_WASTE=1.0 $P --out results/select_waste100.json > logs/select_waste100.log 2>&1
  wait
}

fixed() {
  # forecast and history features only, on the fresh samples, other foundation models and adapter widths
  for c in fresh fresh30; do
    bg env FRN_CACHE=cache_frn_$c $TRAIN --bases chronos2_rec_cov --fair-pinball $LEAN --label-set truth \
       --out results/fixed_$c.json > logs/fixed_$c.log 2>&1
  done
  for h in 8 32 128; do
    bg env FRN_CACHE=cache_frn $TRAIN --bases chronos2_rec_cov $LEAN --no-label-ablation --hidden $h \
       --out results/width_h$h.json > logs/width_h$h.log 2>&1
  done
  bg env FRN_CACHE=cache_frn $TRAIN --bases chronos2_rec,timesfm_rec,tirex_rec --label-ablation chronos2_rec $LEAN \
     --no-label-ablation --out results/fm.json > logs/fm.log 2>&1
  wait
}

review() {
  # global triple trained through the simulation, direct end-to-end policies, earlier split, misspecified worlds
  P="$TRAIN --bases chronos2_rec_cov --fair-pinball $LEAN --label-set truth"
  EXTRA="--constant --direct-drops forecast;stockout,calendar,covariates"
  V="$TRAIN --bases chronos2_rec_cov --no-label-ablation --feature-sets none;stockout,calendar,covariates"
  bg env FRN_CACHE=cache_frn $P --no-label-ablation $EXTRA --out results/review_main.json > logs/review_main.log 2>&1
  bg env FRN_CACHE=cache_frn FRN_SPLIT=early $P $EXTRA --out results/review_early.json > logs/review_early.log 2>&1
  bg env FRN_CACHE=cache_frn_mis1 $P $EXTRA --out results/review_mis1.json > logs/review_mis1.log 2>&1
  bg env FRN_CACHE=cache_frn_mis2 $P $EXTRA --out results/review_mis2.json > logs/review_mis2.log 2>&1
  wait
  bg env FRN_CACHE=cache_frn FRN_SPLIT=early $V --out results/review_early_val.json > logs/review_early_val.log 2>&1
  bg env FRN_CACHE=cache_frn_mis1 $V --out results/review_mis1_val.json > logs/review_mis1_val.log 2>&1
  bg env FRN_CACHE=cache_frn_mis2 $V --out results/review_mis2_val.json > logs/review_mis2_val.log 2>&1
  wait
}

ensemble() {
  # input ensemble of the full and the forecast+history adapter, with seed ensembles as controls
  P="$TRAIN $LEAN --ensemble --no-label-ablation --bases chronos2_rec_cov"
  H="$TRAIN $LEAN --ensemble --fair-pinball --label-set truth --bases chronos2_rec_cov"
  bg env FRN_CACHE=cache_frn $P --out results/ens_main.json > logs/ens_main.log 2>&1
  bg env FRN_CACHE=cache_frn FRN_SPLIT=early $P --out results/ens_early.json > logs/ens_early.log 2>&1
  bg env FRN_CACHE=cache_frn_fresh FRN_SPLIT=early $H --out results/ens_fresh_early.json > logs/ens_fresh_early.log 2>&1
  bg env FRN_CACHE=cache_frn_fresh30 FRN_SPLIT=early $H --out results/ens_fresh30_early.json > logs/ens_fresh30_early.log 2>&1
  bg env FRN_CACHE=cache_frn_oos10 FRN_M=3 $P --out results/ens_oos10.json > logs/ens_oos10.log 2>&1
  wait
  bg env FRN_CACHE=cache_frn_oos30 FRN_M=3 $P --out results/ens_oos30.json > logs/ens_oos30.log 2>&1
  bg env FRN_CACHE=cache_frn_m2 FRN_M=2 $P --out results/ens_m2.json > logs/ens_m2.log 2>&1
  bg env FRN_CACHE=cache_frn_m5 FRN_M=5 $P --out results/ens_m5.json > logs/ens_m5.log 2>&1
  bg env FRN_CACHE=cache_frn FRN_WASTE=0.25 $P --out results/ens_waste025.json > logs/ens_waste025.log 2>&1
  bg env FRN_CACHE=cache_frn FRN_WASTE=1.0 $P --out results/ens_waste100.json > logs/ens_waste100.log 2>&1
  wait
  bg env FRN_CACHE=cache_frn_fresh $P --out results/ens_fresh.json > logs/ens_fresh.log 2>&1
  bg env FRN_CACHE=cache_frn_fresh30 $P --out results/ens_fresh30.json > logs/ens_fresh30.log 2>&1
  bg env FRN_CACHE=cache_frn_mis1 $P --out results/ens_mis1.json > logs/ens_mis1.log 2>&1
  bg env FRN_CACHE=cache_frn_mis2 $P --out results/ens_mis2.json > logs/ens_mis2.log 2>&1
  bg env FRN_CACHE=cache_frn $TRAIN $LEAN --ensemble --no-label-ablation --bases chronos2_rec,timesfm_rec,tirex_rec \
     --label-ablation chronos2_rec --out results/ens_fm.json > logs/ens_fm.log 2>&1
  wait
}

hetero() {
  # savings by quartiles of volume, stocked-out share and coefficient of variation
  FRN_CACHE=cache_frn $PY frn_hetero.py results/select_main_series.npz results/hetero_main.json results/ens_main_series.npz
  FRN_CACHE=cache_frn_fresh $PY frn_hetero.py results/fixed_fresh_series.npz results/hetero_fresh.json results/ens_fresh_series.npz
}

stages=${*:-worlds forecasts fm main select fixed review ensemble hetero}
for s in $stages; do
  echo "== $s $(date +%H:%M:%S)"
  case $s in
    select) select_features ;;
    *) $s ;;
  esac
done
echo "all done"
