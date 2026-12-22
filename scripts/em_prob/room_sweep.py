"""Scheduler of the empty-room EM scaling study: prepare -> walk cache -> train (per arm) -> evaluate (immediately).

Per (N, seed): room_prepare.py once (shared dataset and problem), the room's evaluation walk cache once, then every arm
trained by room_train.py (jax venv) and evaluated by room_eval.py (project venv) as soon as it finishes.
Concurrency: at most --train-slots training processes and --eval-slots evaluations, and the summed estimated peak
memory of running jobs <= --memory-gb (MEMORY_GB per room from the EMPacked benchmark, with margin). Training jobs are
started longest first (largest room first). No job is started while free disk < --min-free-gb (scheduling pauses).
Restart-safe: finished trainings (done.json with the requested iterations) and evaluations (heldout_loo.json) are
skipped; with --train-batch B, up to B seeds of one condition and arm train in one process (room_train's batch), and with
--eval-batch R, up to R finished runs of one room and clone layout are evaluated in one process (room_eval's model
batches); every run keeps its own files, is evaluated as soon as it finishes, and fails on its own. An interrupted
training resumes from its latest.npz. --schedule FILE gives the runs and their priority explicitly (lines "<problem dir> <arm> ...").
Trainings already running when the scheduler starts (left by an earlier scheduler) are adopted: they keep their slot, are
not started again and are evaluated when they finish, so a scheduler can be replaced without touching its workers. Status -> <out>/sweep_status.json, logs ->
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
UNIFIED_PY = ROOT / ".venv/bin/python"                     # unified uv environment (uv sync --extra cpu|cuda): one interpreter
JAX_PY = UNIFIED_PY if UNIFIED_PY.exists() else ROOT / ".venv-jax/bin/python"                 # legacy: separate JAX venv
PROJECT_PY = UNIFIED_PY if UNIFIED_PY.exists() else ROOT.parents[2] / ".venv/bin/python"      # legacy: worktree of the main checkout
ARMS = ("nll", "hl040", "hl080", "hl160", "oracle")
ENV = dict(PYTHONPATH=f"{ROOT}:{ROOT / 'src'}")


def pdir(N, seed):
    return OUT / f"N{N}" / f"seed={seed}"


def label(d):
    return f"{d.parent.name}/{d.name}"


def layout_of(d):
    import numpy as np
    return np.load(d / "problem.npz")["clone_obs"]


def memory_gb(d, seeds=1):
    """Training peak RSS (capacity/bench.jsonl, measured for 36-900 clones) with ~30 % margin."""
    import numpy as np
    c = np.bincount(layout_of(d)); K, M, n = c.sum(), c.max(), int(d.parent.name.split("_n")[1].split("_")[0]) if "_n" in d.parent.name else 72000
    return 1.3 * (0.35 + seeds * 48 * (4 * K * K + n * M) / 1e9)


def eval_memory_gb(d, models, walks):
    import numpy as np
    return 1.3 * (1.1 + 3 * 8 * models * walks * 10000 * np.bincount(layout_of(d)).max() / 1e9)


def trained(d, arm, iterations):
    f = d / "runs" / arm / "done.json"
    return f.exists() and json.loads(f.read_text())["iterations"] >= iterations


def evaluated(d, arm):
    return (d / "eval" / arm / "heldout_loo.json").exists()


def launch(cmd, log, env=None):
    log.parent.mkdir(parents=True, exist_ok=True)
    import os
    return subprocess.Popen(cmd, stdout=log.open("a"), stderr=subprocess.STDOUT, cwd=ROOT, env={**os.environ, **(env or {})})


class Adopted:
    """A training process started by an earlier scheduler, with the part of Popen's interface used below."""

    def __init__(self, pid):
        self.pid = pid

    def poll(self):
        import os
        try:
            os.kill(self.pid, 0); return None
        except ProcessLookupError:
            return 0                                         # its exit code is unknown; done.json tells whether it finished


def live_trainings():
    """[(pid, [(problem dir, arm), ...])] of the room_train.py processes of this machine."""
    out = []
    for l in subprocess.run(["ps", "-axwwo", "pid=,command="], capture_output=True, text=True).stdout.splitlines():
        pid, *c = l.split()
        if len(c) > 1 and "python" in Path(c[0]).name.lower() and any(x.endswith("room_train.py") for x in c[1:4]) and "--problem" in c and "--arm" in c:
            i = c.index("--problem") + 1; j = next(k for k in range(i, len(c)) if c[k].startswith("--"))
            out.append((int(pid), [(Path(d).resolve(), c[c.index("--arm") + 1]) for d in c[i:j]]))
    return out


def main():
    import os
    import numpy as np
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", type=int, nargs="+", default=[12, 11, 10, 9, 8, 7, 6]); p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--problems", nargs="+", help="problem directories in priority order (replaces --sizes / --seeds)")
    p.add_argument("--schedule", type=Path, help='runs in priority order, lines "<problem dir> <arm> ..." (replaces --problems and --arms)')
    p.add_argument("--arms", nargs="+", default=list(ARMS)); p.add_argument("--iterations", type=int, default=20000)
    p.add_argument("--train-slots", type=int, default=6); p.add_argument("--eval-slots", type=int, default=1)
    p.add_argument("--single-thread", action="store_true", help="one XLA / BLAS thread per training process")
    p.add_argument("--memory-gb", type=float, default=16.); p.add_argument("--min-free-gb", type=float, default=10.)
    p.add_argument("--poll", type=float, default=20.); p.add_argument("--status", default="sweep_status.json")
    p.add_argument("--history", choices=("all", "checkpoints"), default="all"); p.add_argument("--train-precision", choices=("float64", "float32"), default="float64"); p.add_argument("--train-batch", type=int, default=1); p.add_argument("--stop-at-convergence", action="store_true")
    p.add_argument("--eval-batch", type=int, default=1); p.add_argument("--backend", default="numba")
    p.add_argument("--model-batch", type=int, default=1); p.add_argument("--walk-batch", type=int, default=25)
    p.add_argument("--eval-precision", choices=("float64", "float32"), default="float64"); p.add_argument("--eval-device", choices=("cpu", "gpu"), default="cpu")
    args = p.parse_args()
    running, running_runs, events, paused = {}, {}, [], False

    def eval_line(log, d, a):
        for l in reversed(Path(log).read_text().splitlines()):
            if l.startswith("{") and (r := json.loads(l)).get("problem") == label(d) and r["arm"] == a:
                return l
        return f"no result line; see {log}"
    status_file = OUT / args.status; OUT.mkdir(parents=True, exist_ok=True)
    train_env = dict(XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1", OMP_NUM_THREADS="1") \
        if args.single_thread else {}

    def log_event(msg):
        events.append(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), event=msg)); print(events[-1], flush=True)

    # 1. problems and evaluation walk caches (sequential; cheap)
    if args.schedule:
        runs = list(dict.fromkeys((Path(d).resolve(), a) for d, *arms in map(str.split, args.schedule.read_text().splitlines()) for a in arms))
        dirs = list(dict.fromkeys(d for d, _ in runs))
    elif args.problems:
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
    room = {d: (int(np.load(d / 'problem.npz')['level']), layout_of(d).tobytes()) for d in dirs}      # what an evaluation batch shares

    if not args.schedule:
        runs = [(d, a) for d in dirs for a in args.arms]
    for pid, left in live_trainings():
        if left := [x for x in left if x in runs and not trained(*x, args.iterations)]:
            key = ("train", str(left[0][0] / "logs" / f"train_{left[0][1]}.log"), time.time(), pid)
            running[key] = (Adopted(pid), "train", memory_gb(left[0][0], len(left))); running_runs[key] = left
            log_event(f"adopted running training {', '.join(label(d) for d, _ in left)} {left[0][1]} (pid {pid})")
    adopted = [x for v in running_runs.values() for x in v]
    pending_train = [x for x in runs if x not in adopted and not trained(*x, args.iterations)]
    pending_eval = [x for x in runs if x not in adopted and trained(*x, args.iterations) and not evaluated(*x)]
    while pending_train or pending_eval or running:
        for key, (proc, kind, m) in list(running.items()):
            rc = proc.poll(); left = running_runs[key]
            for d, a in list(left):                              # runs of a batch finish one by one
                if kind == "train" and trained(d, a, args.iterations):
                    left.remove((d, a)); pending_eval.append((d, a)); log_event(f"trained {label(d)} {a}")
                elif kind == "eval" and rc is not None and evaluated(d, a):
                    left.remove((d, a)); log_event(f"evaluated {label(d)} {a}: " + eval_line(key[1], d, a))
            if rc is not None:
                for d, a in left:
                    log_event(f"{kind} FAILED {label(d)} {a} (exit {rc}): " + (eval_line(key[1], d, a) if kind == "eval" else f"see {key[1]}"))
                del running[key], running_runs[key]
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
            while pending_eval and n_eval < args.eval_slots:
                d, a = pending_eval[0]; m = eval_memory_gb(d, args.model_batch, args.walk_batch)
                if used_mem + m > args.memory_gb:
                    break
                group = [x for x in pending_eval if room[x[0]] == room[d]][:args.eval_batch]; pending_eval = [x for x in pending_eval if x not in group]
                log = d / "logs" / f"eval_{a}.log"; key = ("eval", str(log), time.time())
                cmd = [str(PROJECT_PY), str(HERE / "room_eval.py"), "--problem", *(str(x) for x, _ in group), "--arm", *(y for _, y in group),
                       "--backend", args.backend, "--model-batch", str(args.model_batch), "--walk-batch", str(args.walk_batch),
                       "--precision", args.eval_precision, "--device", args.eval_device]
                running[key] = (launch(cmd, log, ENV), "eval", m); running_runs[key] = group; n_eval += 1; used_mem += m
            while pending_train and n_train < args.train_slots:
                d, a = pending_train[0]; group = [x for x in pending_train if x[1] == a and x[0].parent == d.parent][:args.train_batch]
                m = memory_gb(d, len(group))
                if used_mem + m > args.memory_gb:
                    break
                pending_train = [x for x in pending_train if x not in group]; log = d / "logs" / f"train_{a}.log"; key = ("train", str(log), time.time())
                cmd = ["/usr/bin/time", "-l", str(JAX_PY), str(HERE / "room_train.py"), "--problem", *(str(x) for x, _ in group), "--arm", a,
                       "--iterations", str(args.iterations), "--precision", args.train_precision, "--history", args.history, *(["--stop-at-convergence"] if args.stop_at_convergence else [])]
                running[key] = (launch(cmd, log, train_env), "train", m); running_runs[key] = group; n_train += 1; used_mem += m
                log_event(f"started training {', '.join(label(x) for x, _ in group)} {a}")
        status_file.write_text(json.dumps(dict(updated=time.strftime("%Y-%m-%d %H:%M:%S"), free_disk_gb=free_gb,
                                               running=[dict(kind=key[0], problem=label(d), arm=a) for key, v in running_runs.items() for d, a in v],
                                               pending_train=[[label(d), a] for d, a in pending_train],
                                               pending_eval=[[label(d), a] for d, a in pending_eval], events=events[-200:]), indent=1))
        time.sleep(args.poll)
    log_event("sweep complete")


if __name__ == "__main__":
    main()
