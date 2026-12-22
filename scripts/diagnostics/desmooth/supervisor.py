"""Scales desmoothing workers to the CPU the training sweep leaves free; never starves the sweep.
Every 60 s:
  sweep alive and runs still to launch -> 1 worker            (the sweep needs --min-free-gb 10 to start runs)
  sweep alive, nothing left to launch  -> clamp(9 - sweep cores - other busy diagnostic workers, 1, 8)
  sweep finished                       -> 8 - other busy diagnostic workers (2 cores headroom)
  a new worker is started only if available memory >= 4 GB.
Workers (backfill_desmooth.py worker <i>, nice 15, single-thread) exit when i >= desired or nothing is claimable.
When nothing is pending: rediscover every 30 min; exit when the sweep has finished, nothing is pending and no worker runs."""
import json, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; CAP = ROOT / "results/diagnostics/capacity_fp32"
PY = str(ROOT.parents[2] / ".venv/bin/python"); LOG = HERE / "supervisor.log"; sys.path.insert(0, str(HERE))
import backfill_desmooth as bd  # noqa: E402
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")


def log(*a):
    with open(LOG, "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(map(str, a)) + "\n")


def unstarted():
    n = 0
    for line in (CAP / "schedule.txt").read_text().splitlines():
        p, *arms = line.split()
        n += sum(not (Path(p) / "runs" / a).exists() for a in arms)
    return n


def cpu():
    out = subprocess.run(["ps", "-A", "-o", "%cpu=,command="], capture_output=True, text=True).stdout.splitlines()
    sweep = other = 0.
    for l in out:
        c, _, cmd = l.strip().partition(" ")
        try:
            c = float(c)
        except ValueError:
            continue
        if "room_train.py" in cmd or "room_sweep.py" in cmd or "room_eval" in cmd:
            sweep += c
        elif "openloop_backfill/backfill.py" in cmd:
            other += c
    return sweep / 100, round(other / 100)


def avail_gb():
    v = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout; pg = 16384
    get = lambda k: int(next(l for l in v.splitlines() if l.startswith(k)).split(":")[1].strip(". \n"))  # noqa: E731
    return (get("Pages free") + get("Pages inactive") + get("Pages speculative")) * pg / 2**30


procs = {}; idle_since = None; log("supervisor start pid", os.getpid())
while True:
    alive = bd.sweep_alive(); left = unstarted() if alive else 0; sc, other = cpu()
    if alive and left > 0:
        want = 1
    elif alive:
        want = max(1, min(8, int(9 - sc - other)))
    else:
        want = max(1, 8 - other)
    ov = HERE / "max_workers"                                            # manual override (e.g. sweep paused for the backlog)
    if ov.exists():
        want = int(ov.read_text().split()[0])
    (HERE / "desired_workers").write_text(str(want))
    for i, p in list(procs.items()):
        if p.poll() is not None:
            del procs[i]
    have_pending = bool(bd.pending()) if (len(procs) < want or not procs) else True
    started = []
    for i in range(want):
        if i in procs or not have_pending:
            continue
        if avail_gb() < 4:
            log("memory guard: not starting worker", i, f"avail {avail_gb():.1f} GB"); break
        procs[i] = subprocess.Popen(["nice", "-n", "15", PY, str(HERE / "backfill_desmooth.py"), "worker", str(i)], env=ENV, cwd=str(ROOT),
                                    stdout=open(HERE / f"worker{i}.out", "a"), stderr=subprocess.STDOUT); started.append(i)
    log(f"sweep_alive={alive} unstarted={left} sweep_cores={sc:.1f} other={other} desired={want} running={sorted(procs)} started={started} avail={avail_gb():.1f}GB")
    if not procs and not have_pending:
        if not alive:
            log("done: sweep finished, nothing pending"); break
        time.sleep(bd.POLL); continue
    time.sleep(60)
