#!/bin/bash
# Rolling evaluation with causal demand recovery: worlds, forecasts, all policies, reference policy, tables and figures.
# Usage: bash scripts/run_rolling.sh [stage ...]
#   stages: worlds forecasts main settings labels recovery extra baselines lora fm study pool checks sensitivity vn2
#           confirm controls policies loop trained variants report
# Without arguments all stages run in order. Runs of a stage share the GPU, at most JOBS at a time (default 3, about
# 24 GB of GPU memory); set JOBS=1 to run them one after the other. The stage "worlds" needs `run_frn.sh worlds` first.
set -e
cd "$(dirname "$0")/../dfa"
PY="${PYTHON:-python} -u"
FM_LIBS=${FM_LIBS:-$(pwd)/../libs}
JOBS=${JOBS:-3}
YEAR=92,119,146,173,200,227,254,281,308,335,362,389,416
mkdir -p rev/logs rev2 rev3

cache() { [ "$1" = main ] && echo cache_frn || echo "cache_frn_$1"; }
job() {  # output name, world, options of rolling.py; settings such as FRN_M are taken from the environment
  local name=$1 world=$2; shift 2
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 5; done
  FRN_CACHE=$(cache "$world") $PY rolling.py --out "rev/roll_$name" "$@" > "rev/logs/roll_$name.log" 2>&1 &
}

worlds() {
  for w in param peak promo subst; do FRN_CACHE=cache_frn_$w $PY worlds.py $w; done
  FRN_DAYS=430 FRN_CACHE=cache_frn_year $PY worlds.py year
  for l in 1 3; do FRN_L=$l FRN_CACHE=cache_frn_lead$l $PY worlds.py same; done
}

forecasts() {
  for w in main fresh oos10 oos30 mis1 mis2 param peak promo subst; do FRN_CACHE=$(cache $w) $PY roll_forecast.py; done
  FRN_M=2 FRN_CACHE=cache_frn_m2 $PY roll_forecast.py
  FRN_M=5 FRN_CACHE=cache_frn_m5 $PY roll_forecast.py
  for l in 1 3; do FRN_L=$l FRN_CACHE=cache_frn_lead$l $PY roll_forecast.py; done
  FRN_DAYS=430 FRN_CACHE=cache_frn_year $PY roll_forecast.py --t-min 60 --t-max 424
}

main() { for w in main fresh mis1 mis2 param peak promo subst; do job $w $w; done; wait; }

settings() {
  FRN_WASTE=0.25 job waste025 main
  FRN_WASTE=1.0 job waste100 main
  job oos10 oos10
  job oos30 oos30
  FRN_M=2 job m2 m2
  FRN_M=5 job m5 m5
  FRN_L=1 job lead1 lead1
  FRN_L=3 job lead3 lead3
  FRN_DAYS=430 job year year --windows $YEAR
  wait
}

labels() {
  for w in main mis2 param; do job truth_$w $w --labels truth; done
  job labels_obs main --labels obs
  for c in obs truth; do
    FRN_CACHE=cache_frn $PY roll_forecast.py --context $c
    job context_$c main --forecast chronos2_rec_cov_causal_$c
  done
  $PY roll_facts.py forecast
  job context_ma main --forecast ma_gamma
  wait
}

recovery() {
  for w in main mis1 mis2 promo param; do
    for r in tobit tilt; do
      FRN_CACHE=$(cache $w) $PY roll_forecast.py --recover $r
      job ${w}_$r $w --causal causal_$r --forecast chronos2_rec_cov_causal_$r
    done
  done
  for w in main param; do job extra_${w}_tobit $w --extra --causal causal_tobit --forecast chronos2_rec_cov_causal_tobit; done
  wait
}

extra() { for w in main fresh param; do job extra_$w $w --extra; done; wait; }

baselines() {
  for w in main fresh param mis1 mis2 peak promo subst; do job base_$w $w --baselines; done
  FRN_DAYS=430 job base_year year --baselines --windows $YEAR
  wait
}

lora() {
  FRN_CACHE=cache_frn $PY roll_lora.py
  for e in 39 48 57 66 75 84; do job lora_$e main --windows $e --forecast chronos2_lora_$e; done
  wait
}

fm() {
  for w in main fresh param; do
    suffix=_$w; [ $w = main ] && suffix=
    for m in chronos2 timesfm tirex; do
      FRN_CACHE=$(cache $w) PYTHONPATH=$FM_LIBS/$m $PY roll_forecast_fm.py $m
      job fm_$m$suffix $w --forecast ${m}_rec_causal --windows 66,75,84
    done
  done
  wait
}

study() { for w in main mis2 param; do job study_$w $w --study; done; wait; }

pool() {  # needs main and settings
  for w in main fresh oos10 oos30 mis1 mis2 peak promo subst param; do FRN_CACHE=$(cache $w) $PY roll_pool.py $w; done
  FRN_M=2 FRN_CACHE=cache_frn_m2 $PY roll_pool.py m2
  FRN_M=5 FRN_CACHE=cache_frn_m5 $PY roll_pool.py m5
  FRN_WASTE=0.25 FRN_CACHE=cache_frn $PY roll_pool.py waste025
  FRN_WASTE=1.0 FRN_CACHE=cache_frn $PY roll_pool.py waste100
  for l in 1 3; do FRN_L=$l FRN_CACHE=cache_frn_lead$l $PY roll_pool.py lead$l; done
  FRN_DAYS=430 FRN_CACHE=cache_frn_year $PY roll_pool.py year
}

checks() {  # continuous run and controls for the pool, from saved plans; needs main and settings
  each() {
    for w in main fresh oos10 oos30 mis1 mis2 peak promo subst param; do FRN_CACHE=$(cache $w) $PY $1 $w; done
    FRN_M=2 FRN_CACHE=cache_frn_m2 $PY $1 m2
    FRN_M=5 FRN_CACHE=cache_frn_m5 $PY $1 m5
    FRN_WASTE=0.25 FRN_CACHE=cache_frn $PY $1 waste025
    FRN_WASTE=1.0 FRN_CACHE=cache_frn $PY $1 waste100
    for l in 1 3; do FRN_L=$l FRN_CACHE=cache_frn_lead$l $PY $1 lead$l; done
  }
  each roll_continuous.py
  each roll_weights.py
  FRN_DAYS=430 FRN_CACHE=cache_frn_year $PY roll_weights.py year
  $PY -c 'import numpy as np
f = lambda w: np.load("cache_frn" + ("_" + w if w else "") + "/world.npz", allow_pickle=True)["keys"]
np.savez_compressed("rev/keys.npz", main=f(""), fresh=f("fresh"), year=f("year"))'
}

sensitivity() {  for b in 2 3 6 8; do job bins$b main --bins $b; done
  for h in 8 16 64 128; do job hidden$h main --hidden $h; done
  job seeds10 main --seeds 10
  wait
}

vn2() { $PY vn2_average.py; }

each2() {  # like each in checks, for all 17 settings
  for w in main fresh oos10 oos30 mis1 mis2 peak promo subst param; do FRN_CACHE=$(cache $w) $PY $1 $w ${2:-}; done
  FRN_M=2 FRN_CACHE=cache_frn_m2 $PY $1 m2 ${2:-}
  FRN_M=5 FRN_CACHE=cache_frn_m5 $PY $1 m5 ${2:-}
  FRN_WASTE=0.25 FRN_CACHE=cache_frn $PY $1 waste025 ${2:-}
  FRN_WASTE=1.0 FRN_CACHE=cache_frn $PY $1 waste100 ${2:-}
  for l in 1 3; do FRN_L=$l FRN_CACHE=cache_frn_lead$l $PY $1 lead$l ${2:-}; done
}

confirm() {  # three samples of series that no other stage uses
  for p in 0 1 2; do
    FRN_CACHE=cache_frn_confirm$p $PY confirm_samples.py $p
    FRN_CACHE=cache_frn_confirm$p $PY roll_forecast.py
    FRN_CACHE=cache_frn_confirm$p $PY roll_policies.py confirm $p
  done
}

controls() {  # further averages, waste after the episode, classical rules; needs main and settings
  each2 roll_controls.py
  each2 roll_controls.py runoff
  each2 classic_rules.py
  FRN_DAYS=430 FRN_CACHE=cache_frn_year $PY roll_controls.py year
  FRN_DAYS=430 FRN_CACHE=cache_frn_year $PY roll_controls.py year runoff
  FRN_DAYS=430 FRN_CACHE=cache_frn_year $PY classic_rules.py year --windows $YEAR
  FRN_CACHE=cache_frn $PY roll_policies.py runoff main
  FRN_M=5 FRN_CACHE=cache_frn_m5 $PY roll_policies.py runoff m5 --windows 39,48,57,66,75
  FRN_WASTE=2.0 FRN_CACHE=cache_frn $PY rolling.py --out rev2/roll_waste200
}

policies() {  # policies with the inventory state, and the recommended recovery with all policies; needs recovery
  TOBIT="--causal causal_tobit --forecast chronos2_rec_cov_causal_tobit"
  for w in main fresh mis1 mis2 peak promo subst param; do FRN_CACHE=$(cache $w) $PY roll_policies.py policies $w; done
  FRN_DAYS=430 FRN_CACHE=cache_frn_year $PY roll_policies.py policies year --windows $YEAR
  for w in main mis1 mis2 promo param; do
    FRN_CACHE=$(cache $w) $PY classic_rules.py ${w}_tobit $TOBIT
    FRN_CACHE=$(cache $w) $PY roll_policies.py ppo ${w}_tobit $TOBIT
  done
  for w in peak subst oos30; do
    FRN_CACHE=$(cache $w) $PY roll_forecast.py --recover tobit
    FRN_CACHE=$(cache $w) $PY rolling.py --out rev2/roll_${w}_tobit $TOBIT
  done
  FRN_DAYS=430 FRN_CACHE=cache_frn_year $PY roll_forecast.py --recover tobit --t-min 60 --t-max 424
  FRN_DAYS=430 FRN_CACHE=cache_frn_year $PY rolling.py --out rev2/roll_year_tobit $TOBIT --windows $YEAR
}

loop() {  # every policy generates its own history
  for w in main mis2 param; do for r in tobit profile; do for p in scalar full full+segments; do
    FRN_CACHE=$(cache $w) $PY closed_loop.py $w $p $r
  done; done; done
  for s in 1 2; do for w in main mis2 param; do for r in tobit profile; do for p in full full+segments; do
    LOOP_SEED=$s FRN_CACHE=$(cache $w) $PY closed_loop.py $w $p $r
  done; done; done; done
}

trained() {  # a forecaster trained on the retailer's data; checks of the reference; VN2 with an earlier split
  for w in main fresh param; do
    FRN_CACHE=$(cache $w) $PY forecast_lgbm.py
    FRN_CACHE=$(cache $w) $PY rolling.py --out rev2/roll_lgbm_$w --forecast lgbm
  done
  FRN_CACHE=cache_frn_param $PY reference_checks.py
  $PY vn2_early_split.py
}

variants() {  # configurations of PPO selected on the validation episodes, SPO+ with a cell kept for the episode, newest units sold first
  TOBIT="--causal causal_tobit --forecast chronos2_rec_cov_causal_tobit"
  rm -f rev3/combined_*.npz rev3/combined_*.json
  for w in main mis2 param; do FRN_CACHE=$(cache $w) $PY roll_variants.py tune $w --windows 39,57,75; done
  $PY roll_variants.py pick
  for w in main mis2 param; do FRN_CACHE=$(cache $w) $PY roll_variants.py combined $w --windows 39,57,75; done
  $PY roll_variants.py pick
  for m in final unit; do  # unit of the PPO rewards over all origins, and over the training episodes only
    for w in confirm0 confirm1 confirm2 main fresh mis1 mis2 peak promo subst param; do FRN_CACHE=$(cache $w) $PY roll_variants.py $m $w; done
    FRN_DAYS=430 FRN_CACHE=cache_frn_year $PY roll_variants.py $m year --windows $YEAR
    for w in main mis1 mis2 promo param; do FRN_CACHE=$(cache $w) $PY roll_variants.py $m ${w}_tobit $TOBIT; done
  done
  for e in 39 57 84; do FRN_CACHE=cache_frn $PY check_lookahead.py $e; done
  for w in main fresh mis1 mis2 peak promo subst param; do FRN_CACHE=$(cache $w) $PY roll_variants.py spo $w; done
  FRN_DAYS=430 FRN_CACHE=cache_frn_year $PY roll_variants.py spo year --windows $YEAR
  FRN_CACHE=cache_frn $PY roll_variants.py lifo main
  FRN_M=5 FRN_CACHE=cache_frn_m5 $PY roll_variants.py lifo m5
}

report() {
  FRN_CACHE=cache_frn_param $PY reference_dp.py --runs param,extra_param,base_param,param_tobit,truth_param
  $PY roll_facts.py report
  $PY make_tables.py
  $PY check_facts.py
  $PY make_tables_further.py
  $PY make_tables_variants.py
  $PY check_windows.py
  $PY check_further.py
  $PY make_figures.py
}

for s in ${*:-worlds forecasts main settings labels recovery extra baselines lora fm study pool checks sensitivity vn2 confirm controls policies loop trained variants report}; do
  echo "== $s $(date +%H:%M:%S)"
  $s
done
echo "all done"
