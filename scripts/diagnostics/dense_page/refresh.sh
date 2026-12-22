#!/bin/bash
# Rebuild the dense page every 30 minutes until the sweep's scheduler exits, then once more.
cd /Users/lcarv/PycharmProjects/mercuryv5/.claude/worktrees/em-prob-space || exit 1
C=results/diagnostics/capacity_fp32; P=../../../.venv/bin/python; export PYTHONPATH=.:src
while :; do
  pgrep -f "room_sweep.py --schedule" >/dev/null; alive=$?
  ok=1; for a in GT GT2; do nice -n 15 $P scripts/em_prob/ablation_report.py --root $C --allocation $a --sizes 5000 10000 20000 40000 >/dev/null 2>"$1/refresh.err" || ok=0; done
  [ $ok = 1 ] && nice -n 15 $P "$1/dense_live.py" 2>>"$1/refresh.err" || ok=0
  echo "$(date '+%F %T') ok=$ok"; [ $alive = 0 ] || { echo "scheduler gone, stopping"; exit 0; }
  sleep 1800
done
