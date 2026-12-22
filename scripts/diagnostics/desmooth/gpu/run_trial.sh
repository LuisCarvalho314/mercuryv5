#!/bin/zsh
# Sequential comparison on identical units; monitor runs throughout (phase file marks the configuration).
cd /Users/lcarv/PycharmProjects/mercuryv5/.claude/worktrees/em-prob-space
G=results/diagnostics/desmooth/gpu; T=$G/trial; PY=../../../.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
rm -f $T/cmp.stop; U=$T/cmp.units.json
nice -n 15 $PY $G/trial.py units 12 12 cmp
nice -n 15 $PY $G/trial.py monitor cmp & mp=$!
ph(){ echo $1 > $T/phase; echo "$(date +%T) phase $1"; }
ph idle0; sleep 180
for c in base ref64 cpu64 cpu32; do ph $c; nice -n 15 $PY $G/trial.py cpu $c $U cmp_$c 2>&1 | grep -c '^{' ; done
for ov in 0 1; do
  ph hybrid_ov$ov
  nice -n 15 $PY $G/trial.py gpu $U cmp_gpu_ov$ov $ov 2>&1 | grep "gpu service done" & gp=$!
  nice -n 15 $PY $G/trial.py cpu hybrid $U cmp_hybrid_ov$ov $T/cmp_gpu_ov$ov.sidecars 2>&1 | grep -c '^{'
  wait $gp
done
ph idle1; sleep 120; touch $T/cmp.stop; wait $mp; echo "$(date +%T) done"
