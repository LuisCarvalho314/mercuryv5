"""Scheduler of the empty-room EM scaling study: prepare -> walk cache -> train (per arm) -> evaluate (immediately).

Per (N, seed): room_prepare.py once (shared dataset and problem), the room's evaluation walk cache once, then every arm
trained by room_train.py (jax venv) and evaluated by room_eval.py (project venv) as soon as it finishes.
Concurrency: at most --train-slots training processes and --eval-slots evaluations, and the summed estimated peak
memory of running jobs <= --memory-gb (MEMORY_GB per room from the EMPacked benchmark, with margin). Training jobs are
started longest first (largest room first). No job is started while free disk < --min-free-gb (scheduling pauses).
Restart-safe: finished trainings (done.json with the requested iterations) and evaluations (heldout_loo.json) are
skipped; an interrupted training resumes from its latest.npz. Status -> <out>/sweep_status.json, logs ->
<problem>/logs/.

PYTHONPATH=.:src .venv/bin/python scripts/em_prob/room_sweep.py --sizes 12 11 10 9 8 7 6 --seeds 0
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
OUT = ROOT / "results/diagnostics/em_rooms"
JAX_PY = ROOT / ".venv-jax/bin/python"
PROJECT_PY = ROOT.parents[2] / ".venv/bin/python"
ARMS = ("nll", "hl040", "hl080", "hl160", "oracle")
EVAL_MEMORY_GB = 3.0
ENV = dict(PYTHONPATH=f"{ROOT}:{ROOT / 'src'}")


def pdir(N, seed):
    return OUT / f"N{N}" / f"seed={seed}"


def label(d):
    return f"{d.parent.name}/{d.name}"


def memory_gb(d):
    import numpy as np
    K = len(np.load(d / "problem.npz")["clone_obs"])
    return max(0.5, 2.0 * (K / 144) ** 2)                 # bench peak RSS x ~1.6 at 144 clones, at least 0.5 GB


def trained(d, arm, iterations):
    f = d / "runs" / arm / "done.json"
    return f.exists() and json.loads(f.read_text())["iterations"] >= iterations


def evaluated(d, arm):
    return (d / "eval" / arm / "heldout_loo.json").exists()


def launch(cmd, log, env=None):
    log.parent.mkdir(parents=True, exist_ok=True)
    import os
    return subprocess.Popen(cmd, stdout=log.open("a"), stderr=subprocess.STDOUT, cwd=ROOT, env={**os.environ, **(env or {})})


def main():
    import os
    import numpy as np
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", type=int, nargs="+", default=[12, 11, 10, 9, 8, 7, 6]); p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--problems", nargs="+", help="problem directories in priority order (replaces --sizes / --seeds)")
    p.add_argument("--arms", nargs="+", default=list(ARMS)); p.add_argument("--iterations", type=int, default=20000)
    p.add_argument("--train-slots", type=int, default=6); p.add_argument("--eval-slots", type=int, default=1)
    p.add_argument("--single-thread", action="store_true", help="one XLA / BLAS thread per training process")
    p.add_argument("--memory-gb", type=float, default=16.); p.add_argument("--min-free-gb", type=float, default=10.)
    p.add_argument("--poll", type=float, default=20.); p.add_argument("--status", default="sweep_status.json")
    args = p.parse_args()
    running, events, paused = {}, [], False
    status_file = OUT / args.status; OUT.mkdir(parents=True, exist_ok=True)
    train_env = dict(XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1", OMP_NUM_THREADS="1") \
        if args.single_thread else {}

    def log_event(msg):
        events.append(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), event=msg)); print(events[-1], flush=True)

    # 1. problems and evaluation walk caches (sequential; cheap)
    if args.problems:
        dirs = [Path(d).resolve() for d in args.problems]
    else:
        dirs = [pdir(N, s) for s in args.seeds for N in sorted(args.sizes, reverse=True)]
        for (N, s), d in zip([(N, s) for s in args.seeds for N in sorted(args.sizes, reverse=True)], dirs):
            if not (d / "problem.npz").exists():
                r = subprocess.run([str(PROJECT_PY), str(HERE / "room_prepare.py"), "--N", str(N), "--seed", str(s)],
                                   cwd=ROOT, env={**os.environ, **ENV}, capture_output=True, text=True)
                if r.returncode:
                    raise RuntimeError(f"prepare N{N} seed {s} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
                log_event(f"prepared N{N} seed={s}: {r.stdout.strip().splitlines()[-1]}")
    for d in dirs:
        assert (d / "problem.npz").exists(), d
    for level in sorted({int(np.load(d / "problem.npz")["level"]) for d in dirs}):
        r = subprocess.run([str(PROJECT_PY), "-c", "import sys; sys.path[:0]=['scripts/em_prob','scripts']; import room_eval as e; "
                            f"from pathlib import Path; e.walk_context({level}, Path('{OUT}'))"], cwd=ROOT,
                           env={**os.environ, **ENV}, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"walk cache level {level} failed:\n{r.stderr[-2000:]}")
    log_event(f"{len(dirs)} problems and walk caches ready")
    mem = {d: memory_gb(d) for d in dirs}

    pending_train = [(d, a) for d in dirs for a in args.arms if not trained(d, a, args.iterations)]
    pending_eval = [(d, a) for d in dirs for a in args.arms if trained(d, a, args.iterations) and not evaluated(d, a)]
    while pending_train or pending_eval or running:
        for key, (proc, kind, m) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            del running[key]; d, a = key[1:]
            if rc:
                log_event(f"{kind} FAILED {label(d)} {a} (exit {rc}); see logs")
            elif kind == "train":
                log_event(f"trained {label(d)} {a}"); pending_eval.append((d, a))
            else:
                log_event(f"evaluated {label(d)} {a}: " + (d / "logs" / f"eval_{a}.log").read_text().strip().splitlines()[-1])
        free_gb = shutil.disk_usage(OUT).free / 1e9
        used_mem = sum(m for _, _, m in running.values())
        n_train = sum(k == "train" for _, k, _ in running.values()); n_eval = sum(k == "eval" for _, k, _ in running.values())
        if free_gb < args.min_free_gb:
            if not paused:
                log_event(f"PAUSED: free disk {free_gb:.1f} GB < {args.min_free_gb} GB")
            paused = True
        else:
            if paused:
                log_event(f"resumed scheduling: free disk {free_gb:.1f} GB")
            paused = False
            while pending_eval and n_eval < args.eval_slots and used_mem + EVAL_MEMORY_GB <= args.memory_gb:
                d, a = pending_eval.pop(0)
                running[("eval", d, a)] = (launch([str(PROJECT_PY), str(HERE / "room_eval.py"), "--problem", str(d), "--arm", a],
                                                  d / "logs" / f"eval_{a}.log", ENV), "eval", EVAL_MEMORY_GB)
                n_eval += 1; used_mem += EVAL_MEMORY_GB
            while pending_train and n_train < args.train_slots and used_mem + mem[pending_train[0][0]] <= args.memory_gb:
                d, a = pending_train.pop(0)
                cmd = ["/usr/bin/time", "-l", str(JAX_PY), str(HERE / "room_train.py"), "--problem", str(d), "--arm", a,
                       "--iterations", str(args.iterations)]
                running[("train", d, a)] = (launch(cmd, d / "logs" / f"train_{a}.log", train_env), "train", mem[d])
                n_train += 1; used_mem += mem[d]; log_event(f"started training {label(d)} {a}")
        status_file.write_text(json.dumps(dict(updated=time.strftime("%Y-%m-%d %H:%M:%S"), free_disk_gb=free_gb,
                                               running=[dict(kind=k, problem=label(key[1]), arm=key[2]) for key, (_, k, _) in running.items()],
                                               pending_train=[[label(d), a] for d, a in pending_train],
                                               pending_eval=[[label(d), a] for d, a in pending_eval], events=events[-200:]), indent=1))
        time.sleep(args.poll)
    log_event("sweep complete")


if __name__ == "__main__":
    main()
