#!/bin/bash
D=/Users/lcarv/.claude/jobs/0f72fa63/tmp/filter
cd /Users/lcarv/PycharmProjects/mercuryv5/.claude/worktrees/em-prob-space
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
PY=(nice -n 15 ../../../.venv/bin/python $D/filter_bench.py)
rm -rf $D/jax_cache; mkdir -p $D/runs; echo "start $(date +%s)" > $D/bench.log
for c in "GT nll" "7x7 GT2 hl080"; do "${PY[@]}" validate "$c" 2>&1 | grep -v -i warn >> $D/bench.log; done
echo "bench_start $(date +%s)" >> $D/bench.log
for c in "GT nll" "GT2 hl080" "7x7 GT2 hl080"; do f=${c// /_}
  for v in E16 E16warm R A E1 E8 E32 E100 dense; do vv=${v%warm}; "${PY[@]}" run "$c" $vv $D/runs/${f}_$v.json 2>&1 | grep -v -i warn >> $D/bench.log; done
done
echo "bench_end $(date +%s)" >> $D/bench.log
