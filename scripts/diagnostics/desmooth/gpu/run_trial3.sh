#!/bin/zsh
cd /Users/lcarv/PycharmProjects/mercuryv5/.claude/worktrees/em-prob-space
G=results/diagnostics/desmooth/gpu; T=$G/trial; D=results/diagnostics/desmooth; PY=../../../.venv/bin/python; S=$T/d.sock
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
ph(){ echo $1 > $T/phase; echo "$(date +%T) phase $1"; }
daemon(){ rm -f $S.stop $S; nice -n 15 $PY $G/gpu_daemon.py $S $T/$1.daemon.jsonl $2 $3 > $T/$1.daemon.out 2>&1 & dp=$!; until [ -S $S ]; do sleep 0.5; done; }
undaemon(){ touch $S.stop; wait $dp; }
ph bench_pause_prod_gpu; touch $D/gpu_service.stop; while pgrep -f "gpu/gpu_service.py" >/dev/null; do sleep 1; done; echo "$(date +%T) production GPU service paused (workers on CPU64 fallback)"
for mode in direct resident; do
  ph t3_${mode}_x1; daemon t3_${mode}_x1 32 8
  nice -n 15 $PY $G/trial.py client $mode $T/rep2.units.json t3_${mode}_x1 $S 8 > $T/t3_${mode}_x1.log 2>&1 || { echo "$mode x1 FAILED"; tail -4 $T/t3_${mode}_x1.log; }
  undaemon
  ph t3_${mode}_x3; daemon t3_${mode}_x3 32 8
  for i in 0 1 2; do nice -n 15 $PY $G/trial.py client $mode $T/rep2.units.json t3_${mode}_x3_$i $S 8 > $T/t3_${mode}_x3_$i.log 2>&1 & done
  while pgrep -f "trial.py client $mode .*t3_${mode}_x3_" >/dev/null; do sleep 1; done; undaemon
done
ph production; rm -f $D/gpu_service.stop; nohup nice -n 15 $PY $G/gpu_service.py >> $D/gpu_service.out 2>&1 &
echo "$(date +%T) production GPU service resumed pid $!"; echo "$(date +%T) done"
