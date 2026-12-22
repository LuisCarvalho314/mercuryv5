#!/bin/bash
# capacity / dataset-size study, CPU FP32; safe to rerun: finished runs are skipped, interrupted ones resume
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=.:src
exec caffeinate -i ../../../.venv/bin/python scripts/em_prob/room_sweep.py --schedule results/diagnostics/capacity_fp32/schedule.txt \
  --iterations 20000 --train-slots 6 --single-thread --train-precision float32 --history checkpoints \
  --eval-slots 1 --eval-batch 8 --backend jax --eval-precision float32 --walk-batch 25 --model-batch 1 \
  --memory-gb 16 --min-free-gb 10 --status sweep_status_capacity_fp32.json >> results/diagnostics/capacity_fp32/sweep.log 2>&1
