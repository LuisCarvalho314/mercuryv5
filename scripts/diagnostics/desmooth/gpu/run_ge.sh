#!/bin/zsh
cd /Users/lcarv/PycharmProjects/mercuryv5/.claude/worktrees/em-prob-space
G=results/diagnostics/desmooth/gpu; T=$G/trial; PY=../../../.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
nice -n 15 $PY $G/trial.py units 0 16 ge_q > /dev/null 2>&1
$PY -c "import json; u=json.load(open('$T/ge_q.units.json')); json.dump(u+u, open('$T/ge_q2.units.json','w')); print(len(u), u[0], u[-1])"
for m in 8 16; do echo ge_M$m > $T/phase; echo "$(date +%T) M=$m"; nice -n 15 $PY $G/gpu_evaluator.py trial $m $T/ge_q2.units.json ge_M$m > $T/ge_M$m.out 2>&1; grep -i "traceback" -A3 $T/ge_M$m.out | head -4; done
echo ge_valid > $T/phase; echo "$(date +%T) validation"; nice -n 15 $PY $G/gpu_evaluator.py trial 8 $T/rep.units.json ge_valid > $T/ge_valid.out 2>&1
echo production > $T/phase; echo "$(date +%T) done"
