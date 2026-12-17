"""Dependency-graph scheduler for the EMA-coefficient sweep (scripts/jax_ema_sweep.py docstring).

Nodes become runnable as soon as their dependency nodes are done AND their required files exist, so per-checkpoint
jobs (Lanczos) start on each checkpoint while training is still running (checkpoints are written atomically).
Resumable: a node is done iff its output marker exists (outputs, not bookkeeping), so a restart skips finished work.
Failures write dag/<node>.failed with the log tail and block only their descendants. Training nodes are external
(launched separately; pid file + done.json). Locks serialise jobs that read-modify-write the same JSON file.
A progressive report job (soft-assignment merge + figures) reruns whenever new nodes have finished.

  /path/.venv/bin/python scripts/ema_sweep_dag.py [--slots 9] [--retry-failed]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JAXPY = os.environ.get("JAXPY", "/Users/lcarv/.claude/jobs/0d045d7f/tmp/jaxenv/bin/python")
PLOTPY = os.environ.get("PLOTPY", "/Users/lcarv/PycharmProjects/mercuryv5/.venv/bin/python")
MECH = ROOT / "results/diagnostics/jepa_mechanism_l23"
EVO = ROOT / "results/diagnostics/jepa_landscape_l23/evolution"
LAND = ROOT / "results/diagnostics/jepa_landscape_l23"
TI = ROOT / "results/diagnostics/transverse_intervention_l23"
SW = ROOT / "results/diagnostics/ema_sweep_l23"; DAG = SW / "dag"; LOGS = SW / "logs"
SWEEP = ("ema000", "ema010", "ema025", "ema050", "ema090", "hl010", "hl020", "hl030", "hl080", "hl160")
CK = [0, 10, 25, 50, 75, 100, 150, 200, 250] + list(range(500, 5001, 250))
PERM_ITS = (50, 75, 100, 150, 200, 250, 500, 750, 1000, 5000)
REPORT_CMD = None                                        # overridden by other studies reusing this runner


def js(script, *args):
    return [JAXPY, "-W", "ignore", f"scripts/{script}", *map(str, args)]


def build():
    N = {}

    def node(name, cmd, deps=(), files=(), out=None, prio=5, lock=None, external=None):
        N[name] = dict(cmd=cmd, deps=list(deps), files=[Path(f) for f in files], out=Path(out) if out else DAG / f"{name}.done", prio=prio, lock=lock, external=external)
    for A in SWEEP:
        run = MECH / "runs" / A / "seed=0"; ck = lambda it, run=run: run / f"iteration={it}.npz"                     # noqa: E731
        node(f"train:{A}", None, out=run / "done.json", prio=100, external=run / "train.pid")
        for k, it in enumerate(CK):
            nxt = ck(CK[k + 1]) if k + 1 < len(CK) else run / "done.json"
            pr = 12 if 100 <= it <= 500 else 11 if it == 5000 else 10 if it < 100 else 6 if it <= 1000 else 3
            node(f"lanczos:{A}:{it}", js("jax_landscape_evolution.py", "--stage", "lanczos", "--tag", f"{A}_seed=0_it={it}"), files=[ck(it), nxt],
                 out=EVO / "lanczos" / f"{A}_seed=0_it={it}.json", prio=pr)
        allL = [f"lanczos:{A}:{it}" for it in CK]
        node(f"link:{A}", js("jax_ema_sweep.py", "link", "--arm", A), deps=[f"train:{A}"], out=TI / "runs" / A / "seed=0" / "done.json", prio=40)
        node(f"teacher:{A}", js("jax_ema_sweep.py", "teacher", "--arm", A), deps=[f"link:{A}"], out=TI / "ema_sweep" / f"teacher_{A}.json", prio=35)
        node(f"objproj:{A}", js("jax_ema_sweep.py", "objproj", "--arm", A), deps=[f"link:{A}"], out=TI / "ema_sweep" / f"objproj_{A}.json", prio=35)
        node(f"eval:{A}", js("jax_transverse_eval.py", "--stage", "ckpt", "--seeds", 0, "--arms", A), deps=[f"link:{A}"], prio=30, lock="evaljson")
        node(f"okl:{A}", js("jax_oracle_teacher.py", "align", "--arms", A), deps=[f"eval:{A}"], prio=29, lock="evaljson")
        node(f"soft:{A}", js("jax_soft_assignment.py", "arms", "--arms", A), deps=[f"eval:{A}"], out=TI / "soft_assign" / "arms" / f"{A}.json", prio=28)
        node(f"pca:{A}", js("jax_pair_pca.py", "--arms", A), deps=[f"link:{A}"], out=TI / f"pca_{A}_s0.npz", prio=20)
        node(f"canon:{A}", js("jax_canonical_grid.py", TI / f"pca_{A}_s0.npz"), deps=[f"pca:{A}"], prio=9)
        node(f"oklgrid:{A}", js("jax_oracle_teacher.py", "grid", TI / f"pca_{A}_s0.npz"), deps=[f"canon:{A}", f"okl:{A}"], prio=9)
        node(f"straight:{A}", js("jax_straight_path.py", "--arms", A), deps=[f"okl:{A}"], prio=18, lock="straightjson")
        node(f"track:{A}", js("jax_clone_permutation.py", "track", "--arms", A), deps=[f"link:{A}", *allL], prio=17, lock="trackjson")
        node(f"perm:{A}", js("jax_clone_permutation.py", "perm", "--arms", A), deps=[f"pca:{A}", f"link:{A}", f"track:{A}", *[f"lanczos:{A}:{it}" for it in PERM_ITS]],
             out=TI / "clone_perm" / f"perm_{A}.json", prio=8)
        node(f"steps:{A}", js("jax_landscape_evolution.py", "--stage", "steps", "--run", A), deps=[f"train:{A}"], out=EVO / f"steps_{A}.json", prio=25)
        node(f"continuity:{A}", js("jax_landscape_evolution.py", "--stage", "continuity", "--run", A), deps=allL, out=EVO / f"continuity_{A}.json", prio=7)
        node(f"jacobian:{A}", js("jax_jacobian.py", "--stage", "evolve", "--run", A), deps=allL, out=LAND / "jacobian" / f"evolve_{A}.json", prio=4)
        for it in (250, 500, 5000):
            node(f"hessian:{A}:{it}", js("jax_hessian.py", "--stage", "compute", "--model", A, "--iteration", it), deps=[f"train:{A}"],
                 out=LAND / "hessians" / f"{A}_seed=0_it={it}" / "spectra.npz", prio=2, lock="dense")
    for B in ("nll", "full", "ofull"):                                                     # baselines: only the new diagnostics + per-arm soft files
        node(f"teacher:{B}", js("jax_ema_sweep.py", "teacher", "--arm", B), out=TI / "ema_sweep" / f"teacher_{B}.json", prio=36)
        node(f"objproj:{B}", js("jax_ema_sweep.py", "objproj", "--arm", B), out=TI / "ema_sweep" / f"objproj_{B}.json", prio=36)
        node(f"soft:{B}", js("jax_soft_assignment.py", "arms", "--arms", B), out=TI / "soft_assign" / "arms" / f"{B}.json", prio=36)
    return N


def main():
    p = argparse.ArgumentParser(); p.add_argument("--slots", type=int, default=10); p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--report-every", type=float, default=240.); a = p.parse_args()
    DAG.mkdir(parents=True, exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True); os.chdir(ROOT)
    N = build(); env = dict(os.environ, PYTHONPATH=".:src", XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
                            OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")   # one core per job
    if a.retry_failed:
        for f in DAG.glob("*.failed"):
            f.unlink()
    running = {}; last_report = 0.; dirty = False; report_proc = None; t0 = time.time()
    done = lambda n: N[n]["out"].exists()                                                              # noqa: E731
    failed = lambda n: (DAG / f"{n.replace(':', '_')}.failed").exists()                                # noqa: E731

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')} +{(time.time() - t0) / 60:5.1f}m] {msg}"; print(line, flush=True)
        with open(SW / "dag.log", "a") as fh:
            fh.write(line + "\n")

    def blocked(n, seen=None):
        return failed(n) or any(blocked(d) for d in N[n]["deps"])
    log(f"start: {len(N)} nodes, {sum(map(done, N))} already done")
    while True:
        for n, (pr, fh) in list(running.items()):                                                      # reap
            if pr.poll() is None:
                continue
            fh.close(); del running[n]
            if pr.returncode == 0:
                if N[n]["out"].parent == DAG:
                    N[n]["out"].write_text(json.dumps(dict(finished=time.time())))
                dirty = True; log(f"done   {n}")
            else:
                tail = (LOGS / f"{n.replace(':', '_')}.log").read_text()[-3000:]
                (DAG / f"{n.replace(':', '_')}.failed").write_text(tail); log(f"FAILED {n} (exit {pr.returncode}): {tail.strip().splitlines()[-1] if tail.strip() else ''}")
        ext_running = []
        for n, d in N.items():                                                                          # external training nodes
            if d["external"] is not None and not done(n):
                pid = int(d["external"].read_text()) if d["external"].exists() else None
                alive = pid is not None and subprocess.run(["kill", "-0", str(pid)], capture_output=True).returncode == 0
                if alive:
                    ext_running.append(n)
                elif not failed(n):
                    (DAG / f"{n.replace(':', '_')}.failed").write_text("training process not running and no done.json"); log(f"FAILED {n}: training not running")
        locks = {N[n]["lock"] for n in running if N[n]["lock"]}
        free = a.slots - len(running) - len(ext_running)
        ready = [n for n, d in N.items() if d["external"] is None and n not in running and not done(n) and not failed(n)
                 and all(done(x) for x in d["deps"]) and all(f.exists() for f in d["files"])]
        for n in sorted(ready, key=lambda n: -N[n]["prio"]):
            if free <= 0:
                break
            if N[n]["lock"] and N[n]["lock"] in locks:
                continue
            fh = open(LOGS / f"{n.replace(':', '_')}.log", "w")
            running[n] = (subprocess.Popen(N[n]["cmd"], stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=ROOT), fh); free -= 1
            if N[n]["lock"]:
                locks.add(N[n]["lock"])
            log(f"start  {n}")
        if report_proc is not None and report_proc.poll() is not None:
            log(f"report rendered (exit {report_proc.returncode})"); report_proc = None
        pending = [n for n in N if not done(n) and not blocked(n)]
        if dirty and report_proc is None and (time.time() - last_report > a.report_every or not pending):
            fh = open(LOGS / "report.log", "a")
            report_proc = subprocess.Popen(["bash", "-c", REPORT_CMD or f"{JAXPY} -W ignore scripts/jax_soft_assignment.py merge; {PLOTPY} -W ignore scripts/analysis/ema_sweep_report.py"],
                                           stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
            dirty = False; last_report = time.time()
        st = {n: ("done" if done(n) else "failed" if failed(n) else "running" if (n in running or n in ext_running) else "blocked" if blocked(n) else "waiting") for n in N}
        cnt = {k: sum(v == k for v in st.values()) for k in ("done", "running", "waiting", "failed", "blocked")}
        (SW / "dag_status.json").write_text(json.dumps(dict(time=time.time(), counts=cnt, nodes=st), indent=0))
        if not pending and not running and report_proc is None and not dirty:
            log(f"finished: {cnt}"); break
        time.sleep(5)


if __name__ == "__main__":
    main()
