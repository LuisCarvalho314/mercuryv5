#!/usr/bin/env bash
# EM vs EM-JEPA, 10 seeds, levels 13 20 21 23 24 25, rand_prob 0.8 (training and evaluation).
#
#   bash scripts/run_cscg_vs_jepa_10seed_p08.sh
#
# Same arm settings as run_cscg_jepa_mix_sweep.sh / run_cscg_colour_tile_seeds.sh:
#   em_baselines   short + long EM (5 local updates)
#   jepa_mix1      accumulated EM-JEPA, rho = 1, student E-step counts (5 local updates)
# Window / teacher window / half-life 40, forgetting 1.0, pseudocount 0.002, smooth student, context 1.
# Two clone allocations: ground_truth and uniform (CLONES per observed symbol).
# The runner resolves each level's sensor (cardinal distance range 1, or floor for colour tiles).
# Training streams: datasets/level=*/...seed{0..9}_p0.8_steps20000_allsteps_randomstart_*.parquet
set -uo pipefail
cd "$(dirname "$0")/.."

LEVELS=${LEVELS:-"13 20 21 23 24 25"}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}
STEPS=${STEPS:-20000}
WORKERS=${WORKERS:-2}
RAND_PROB=${RAND_PROB:-0.8}
EVAL_RAND_PROB=${EVAL_RAND_PROB:-0.8}
EVAL_WALKS=${EVAL_WALKS:-10}
EVAL_WALK_LENGTH=${EVAL_WALK_LENGTH:-1000}
CLONES=${CLONES:-10}
ALLOCATIONS=${ALLOCATIONS:-"ground_truth uniform"}
OUT=${OUT:-results/diagnostics/cscg_vs_jepa_10seed_20k_p0.8}
PY=(env PYTHONPATH=.:src .venv/bin/python)
COMMON=(--levels $LEVELS --seeds $SEEDS --steps "$STEPS" --clones "$CLONES"
        --student-inference smooth --student-context 1 --local-updates 5 --forgetting 1.0 --pseudocount 0.002
        --window 40 --teacher-window 40 --half-life 40 --rand-prob "$RAND_PROB"
        --walks "$EVAL_WALKS" --walk-length "$EVAL_WALK_LENGTH" --workers "$WORKERS")

alloc_dir() { [[ $1 == uniform ]] && echo "$OUT/uniform$CLONES" || echo "$OUT/$1"; }

run() {
  local dir=$1 name=$2; shift 2
  mkdir -p "$dir"
  "${PY[@]}" scripts/run_cscg_distillation_experiment.py "${COMMON[@]}" "$@" --output "$dir/$name" > "$dir/$name.log" 2>&1
  echo "$(date '+%F %T') $dir/$name train exit=$?" | tee -a "$OUT/status.txt"
}

mkdir -p "$OUT"
for alloc in $ALLOCATIONS; do
  dir=$(alloc_dir "$alloc")
  run "$dir" em_baselines --clone-allocation "$alloc" --methods short long &
  run "$dir" jepa_mix1 --clone-allocation "$alloc" --methods predictive --jepa-mix 1 --em-counts student &
done
wait

for alloc in $ALLOCATIONS; do
  dir=$(alloc_dir "$alloc")
  for name in em_baselines jepa_mix1; do
    run_dir="$dir/$name/"
    ls "$run_dir"level=*/seed=*/*/rows.json > /dev/null 2>&1 || { echo "skip evaluation of $run_dir"; continue; }
    ( "${PY[@]}" scripts/analysis/cscg_distillation_matched_eval.py evaluate --run "$run_dir" --steps all \
        --workers "$WORKERS" --walks "$EVAL_WALKS" --walk-length "$EVAL_WALK_LENGTH" --rand-prob "$EVAL_RAND_PROB" \
        > "$dir/$name.eval.log" 2>&1
      echo "$(date '+%F %T') $dir/$name eval exit=$?" | tee -a "$OUT/status.txt" ) &
  done
done
wait
