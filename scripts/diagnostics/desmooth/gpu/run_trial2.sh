#!/bin/zsh
# Optimised hybrid (direct submission) vs GPU-resident, vs cpu64; identical units (cmp.units.json = 24 units, backfill order).
cd /Users/lcarv/PycharmProjects/mercuryv5/.claude/worktrees/em-prob-space
G=results/diagnostics/desmooth/gpu; T=$G/trial; PY=../../../.venv/bin/python; S=$T/d.sock
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
OUT=/private/tmp/claude-501/-Users-lcarv-PycharmProjects-mercuryv5/0f72fa63-22ed-483d-9f57-0d070175982b/tasks/b2n8fkmlv.output
until grep -q "service resumed" $OUT; do sleep 10; done
ph(){ echo $1 > $T/phase; echo "$(date +%T) phase $1"; }
daemon(){ rm -f $S.stop; nice -n 15 $PY $G/gpu_daemon.py $S $T/$1.daemon.jsonl $2 $3 > $T/$1.daemon.out 2>&1 & dp=$!; until [ -S $S ]; do sleep 1; done; }
undaemon(){ touch $S.stop; wait $dp; }
rm -f $T/t2.stop; nice -n 15 $PY $G/trial.py monitor t2 & mp=$!
# smoke (3 units, both client modes): abort on error
$PY -c "import json; u=json.load(open('$T/cmp.units.json')); json.dump([u[0],u[12],u[13]], open('$T/smoke.units.json','w'))"
ph smoke; daemon t2_smoke 32 8
for c in direct resident; do nice -n 15 $PY $G/trial.py client $c $T/smoke.units.json t2_smoke_$c $S 2 > $T/t2_smoke_$c.log 2>&1 || { echo "smoke $c FAILED"; tail -5 $T/t2_smoke_$c.log; undaemon; touch $T/t2.stop; exit 1; }; done
undaemon; echo "$(date +%T) smoke ok"
U=$T/cmp.units.json
ph cpu64; nice -n 15 $PY $G/trial.py cpu cpu64 $U t2_cpu64 > $T/t2_cpu64.log 2>&1
ph direct; daemon t2_direct 32 8; nice -n 15 $PY $G/trial.py client direct $U t2_direct $S > $T/t2_direct.log 2>&1; undaemon
ph resident_w8; daemon t2_resident_w8 32 8; nice -n 15 $PY $G/trial.py client resident $U t2_resident_w8 $S 8 > $T/t2_resident_w8.log 2>&1; undaemon
ph resident_w16; daemon t2_resident_w16 64 16; nice -n 15 $PY $G/trial.py client resident $U t2_resident_w16 $S 16 > $T/t2_resident_w16.log 2>&1; undaemon
# 3 workers (post-sweep emulation): 72 next units of the sustained list, split round-robin
$PY -c "
import json; u=json.load(open('$T/sus.units.json'))[20:92]
for i in range(3): json.dump(u[i::3], open('$T/w3_%d.units.json'%i,'w'))"
ph cpu64_x3; for i in 0 1 2; do nice -n 15 $PY $G/trial.py cpu cpu64 $T/w3_$i.units.json t2_x3_cpu64_$i > /dev/null 2>&1 & done; wait %4 %5 %6 2>/dev/null; while pgrep -f "trial.py cpu cpu64 .*w3_" >/dev/null; do sleep 2; done
BEST=$($PY - <<'P'
import json
def wall(t):
    try: return next(json.loads(l)["wall"] for l in open(f"results/diagnostics/desmooth/gpu/trial/t2_{t}.jsonl") if '"summary"' in l)
    except Exception: return 1e9
w = {c: wall(c) for c in ("direct", "resident_w8", "resident_w16")}; b = min(w, key=w.get); print(b)
P
)
echo "best single-worker GPU mode: $BEST"
case $BEST in direct) MODE=direct; WIN=1; QB="32 8";; resident_w8) MODE=resident; WIN=8; QB="32 8";; *) MODE=resident; WIN=16; QB="64 16";; esac
ph ${BEST}_x3; daemon t2_x3_$BEST ${=QB}
for i in 0 1 2; do nice -n 15 $PY $G/trial.py client $MODE $T/w3_$i.units.json t2_x3_${BEST}_$i $S $WIN > /dev/null 2>&1 & done
while pgrep -f "trial.py client .*w3_" >/dev/null; do sleep 2; done; undaemon
ph idle_end; sleep 120; touch $T/t2.stop; wait $mp; echo "$(date +%T) done"
