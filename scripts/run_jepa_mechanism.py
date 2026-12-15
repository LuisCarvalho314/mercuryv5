"""Mechanism study: offline JEPA-CSCG vs NLL-CSCG, 40-clone monolith (separate from the Deep-CSCG architecture study).

Stages (output: results/diagnostics/jepa_mechanism_l23)
  problems  the validated offline problems of run_deep_cscg_jax (mono_gt = NLL, jepa_mono = JEPA; identical initial
            logits, same N = 5000 training prefix) + the held-out walks (evaluation seed 10000) with exact cells
  validate  diagnostics-on vs the existing diagnostics-free offline runs (bitwise parameters / teacher at 250 its);
            decomposition errors at iteration 0
  train     5,000 full-sequence Adam iterations per objective and seed (scripts/jax_jepa_mechanism.py)
  export    students (W) and EMA teachers (log T) at every evaluation iteration -> snapshot rows (rc.snapshot_dc)
  evaluate  canonical dynamics evaluator (deep_cscg_dynamics_eval.evaluate_case) on every snapshot

PYTHONPATH=.:src .venv/bin/python scripts/run_jepa_mechanism.py --stage problems|validate|train|export|evaluate --jax-python ...
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

import deep_cscg_convergence_eval as ce  # noqa: E402
import deep_cscg_dynamics_eval as dyn  # noqa: E402
import cscg_readouts as cr  # noqa: E402
import run_deep_cscg_convergence as rc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402

LEVEL, STEPS, SEEDS = 23, 5000, (0, 1, 2)
OUT = ROOT / "results/diagnostics/jepa_mechanism_l23"
SRC = ROOT / "results/diagnostics/deep_cscg_offline_l23/jax"
OBJ = {"nll": "mono_gt", "jepa": "jepa_mono"}
ARMS = tuple(f"{o}_{r}" for o in OBJ for r in ("student", "teacher"))
dyn.ALIAS.update({a: "mono_gt" for a in ARMS})
JAX_PY = None


def env():
    return {**os.environ, "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false", "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1"}


def problems(out, ctx):
    (out / "problems").mkdir(parents=True, exist_ok=True)
    for o, arm in OBJ.items():
        for s in SEEDS:
            shutil.copy(SRC / "problems" / arm / f"seed={s}.npz", out / "problems" / f"{o}_seed={s}.npz")
    walks = ctx["roots"]["test"][0]
    np.savez(out / "problems" / "walks.npz", x=np.stack([w[0] for w in walks]), a=np.stack([w[1] for w in walks]),
             pos=np.stack([w[2] for w in walks]), n_pos=len(ctx["positions"]))
    a = np.load(out / "problems" / "nll_seed=0.npz"); b = np.load(out / "problems" / "jepa_seed=0.npz")
    print("identical initial logits (seed 0):", bool(np.array_equal(a["W0"], b["W0"])), "| identical data:",
          bool(np.array_equal(a["x"], b["x"]) and np.array_equal(a["a"], b["a"])))


def train_one(o, s, out, iterations, extra=()):
    d = out / ("validation" if extra else "runs") / o / f"seed={s}"
    if (d / "done.json").exists():
        return f"skip {o} seed={s}"
    r = subprocess.run([JAX_PY, str(ROOT / "scripts/jax_jepa_mechanism.py"), "--problem", str(out / "problems" / f"{o}_seed={s}.npz"),
                        "--walks", str(out / "problems" / "walks.npz"), "--out", str(d), "--iterations", str(iterations), *extra],
                       capture_output=True, text=True, env=env())
    if r.returncode:
        (d / "failure.txt").write_text(r.stdout[-3000:] + r.stderr[-8000:])
        return f"FAILED {o} seed={s}"
    return f"done {o} seed={s}: " + json.dumps(json.loads((d / "done.json").read_text()))


def validate(out):
    res = {}
    with ThreadPoolExecutor(2) as ex:
        for m in ex.map(lambda o: train_one(o, 0, out, 250, ("--diag-every", "10")), OBJ):
            print(m, flush=True)
    for o, arm in OBJ.items():
        mine = np.load(out / "validation" / o / "seed=0" / "iteration=250.npz")
        ref = np.load(SRC / "runs" / arm / "seed=0" / "iteration=250.npz")
        r = dict(W_bitwise_identical=bool(np.array_equal(mine["W"], ref["W"])), W_max_abs_diff=float(np.abs(mine["W"] - ref["W"]).max()))
        if "teacher" in ref.files:
            r.update(teacher_bitwise_identical=bool(np.array_equal(mine["teacher"], ref["teacher"])))
        hist = [json.loads(l) for l in (out / "validation" / o / "seed=0" / "history.jsonl").read_text().splitlines()]
        ref_hist = [json.loads(l) for l in (SRC / "runs" / arm / "seed=0" / "history.jsonl").read_text().splitlines()][:250]
        r["loss_trajectory_identical"] = all(a["total" if o == "jepa" else "nll"] == b["loss"] for a, b in zip(hist, ref_hist))
        d = [json.loads(l) for l in (out / "validation" / o / "seed=0" / "diagnostics.jsonl").read_text().splitlines()]
        r["max_loss_decomposition_abs_err"] = max(x["loss_decomposition_abs_err"] for x in d)
        r["max_grad_decomposition_rel_err"] = max(x["grad_decomposition_rel_err"] for x in d)
        if o == "jepa":
            r["max_total_vs_objective_rel_err"] = max(abs(h["total"] - (h["nll"] + h["latent"])) / h["total"] for h in hist)
        r["iteration0"] = {k: d[0][k] for k in ("loss_nll", "loss_latent", "grad_nll_norm", "grad_latent_norm",
                                                  "grad_latent_over_nll", "cos_nll_latent", "adam_cos_nll_total")}
        res[o] = r
        print(o, json.dumps(r, indent=1), flush=True)
    (out / "validation.json").write_text(json.dumps(res, indent=2))


def export(out):
    jobs = []
    for o in OBJ:
        for s in SEEDS:
            run = out / "runs" / o / f"seed={s}"
            if not (run / "history.jsonl").exists():
                continue
            hist = {}
            for line in (run / "history.jsonl").read_text().splitlines():
                try:
                    h = json.loads(line); hist[h["iteration"] + 1] = h
                except json.JSONDecodeError:                          # partially flushed line of a running job
                    pass
            saved = sorted(int(f.stem.split("=")[1]) for f in run.glob("iteration=*.npz"))
            for E in saved:
                for role in ("student", "teacher"):
                    jobs.append((o, s, E, role, hist.get(E)))
    with ProcessPoolExecutor(8, initializer=_init, initargs=(out,)) as ex:
        for f in as_completed([ex.submit(_export_one, j) for j in jobs]):
            r = f.result()
            if r != "ok" and r != "skip":
                print(r, flush=True)
    print(f"export: {len(jobs)} snapshots", flush=True)


CTX = None


def _init(out):
    global CTX
    torch.set_num_threads(1)
    CTX = rc.context(out / "ctx")


def _export_one(job):
    o, s, E, role, h = job
    try:
        arm = f"{o}_{role}"
        root = OUT_ROOT(E)
        case = root / f"level={LEVEL}" / f"seed={s}" / f"steps={STEPS}" / arm
        if (case / "row.json").exists():
            return "skip"
        rc.write_manifest(root, "nll", rc.TEST_SEED, E)
        c = np.load(OUT / "runs" / o / f"seed={s}" / f"iteration={E}.npz")
        model = dc.DeepCSCG("monolithic", len(CTX["vocabulary"]), 4, s, mono_clones=CTX["capacity"]["gt_clones"])
        with torch.no_grad():
            model.output.W.copy_(torch.as_tensor(c["W"] if role == "student" else np.log(c["teacher"])))
        last = dict(epoch=E, adam_steps=E, train_seconds=(h or {}).get("optimisation_seconds", 0.))
        if h and role == "student":
            last["train_nll_bits"] = h["nll"] / np.log(2)
        walks, gt, protocol = CTX["roots"]["test"]
        rc.snapshot_dc(model, arm, s, E, [last], case, walks, gt, protocol, CTX)
        return "ok"
    except Exception as error:
        import traceback
        return f"FAILED {job[:4]} {error!r}\n{traceback.format_exc()}"


def OUT_ROOT(E):
    return OUT / "test" / "mech" / f"epoch={E}"


def readout_task(job):
    """Run an established evaluator under a belief readout (filter / smoothed / viterbi); strip causal-only metrics
    (NLL, open-loop rollouts) from non-filter outputs."""
    mode, (fn, args) = job
    with cr.readout(mode):
        res = ce.call((fn, args))
    if mode != "filter" and res is not None:
        dest = (args[1] / f"level={LEVEL}" / f"seed={args[3]}" / f"steps={STEPS}" / args[5] / "case.json"
                if fn is dyn.evaluate_case else args[1])
        if dest.exists():
            dest.write_text(json.dumps(cr.strip_causal(json.loads(dest.read_text())), default=float))
    return res


def snapshot_readout(job):
    """Snapshot-row structural metrics (top_* TV, purity, position information) under a readout -> row_<mode>.json."""
    mode, E, s, arm = job
    case = OUT_ROOT(E) / f"level={LEVEL}" / f"seed={s}" / f"steps={STEPS}" / arm
    dest = case / f"row_{mode}.json"
    if dest.exists() or not (case / "tensors.npz").exists():
        return "skip"
    try:
        model = dc.DeepCSCG("monolithic", len(CTX["vocabulary"]), 4, s, mono_clones=CTX["capacity"]["gt_clones"])
        with torch.no_grad():
            model.output.W.copy_(torch.as_tensor(np.log(np.load(case / "tensors.npz")["output"])))
        walks, gt, protocol = CTX["roots"]["test"]
        with cr.readout(mode):
            row, _, _ = rc.runner.evaluate(model, walks, gt, protocol, CTX["positions"])
        row = {k: v for k, v in row.items() if isinstance(v, (int, float))}
        dest.write_text(json.dumps(cr.strip_causal(row) if mode != "filter" else row, default=float))
        return "ok"
    except Exception as error:
        import traceback
        return f"FAILED {job} {error!r}\n{traceback.format_exc()}"


def evaluate(out, workers, modes=cr.MODES):
    jobs = []
    for mode in modes:
        sfx = "" if mode == "filter" else f"_{mode}"
        jobs += [(mode, j) for j in ce.dc_tasks(out / "test" / "mech", ARMS, suffix=sfx) if j[0] in (dyn.evaluate_case, ce.dc_extra)]
    print(f"{len(jobs)} dynamics + extra jobs ({', '.join(modes)})", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        res = [f.result() for f in as_completed([ex.submit(readout_task, j) for j in jobs])]
    print(f"{sum(r is not None for r in res)}/{len(res)} done", flush=True)
    snaps = [(mode, int(d.name.split("=")[1]), s, arm) for mode in modes if mode != "filter"
             for d in ce.epoch_dirs(out / "test" / "mech") for s in SEEDS for arm in ARMS]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(out,)) as ex:
        for r in [f.result() for f in as_completed([ex.submit(snapshot_readout, j) for j in snaps])]:
            if r not in ("ok", "skip"):
                print(r, flush=True)
    print(f"snapshot readouts: {len(snaps)}", flush=True)


def main():
    global JAX_PY, OUT
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=["problems", "validate", "train", "export", "evaluate"])
    p.add_argument("--jax-python")
    p.add_argument("--iterations", type=int, default=5000)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--modes", nargs="+", default=list(cr.MODES), choices=list(cr.MODES))
    args = p.parse_args()
    JAX_PY = args.jax_python
    out = OUT.resolve(); OUT = out; out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if args.stage == "problems":
        problems(out, rc.context(out / "ctx"))
    elif args.stage == "validate":
        validate(out)
    elif args.stage == "train":
        with ThreadPoolExecutor(6) as ex:
            for m in ex.map(lambda t: train_one(*t, out, args.iterations), [(o, s) for o in OBJ for s in SEEDS]):
                print(m, flush=True)
    elif args.stage == "export":
        rc.context(out / "ctx")
        export(out)
    else:
        evaluate(out, args.workers, tuple(args.modes))


if __name__ == "__main__":
    main()
