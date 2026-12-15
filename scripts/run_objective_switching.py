"""JEPA <-> NLL objective-switching study (40-clone monolith, level 23, N = 5000, JAX CPU float64).

Starts from the iteration-5,000 checkpoints of the mechanism study (results/diagnostics/jepa_mechanism_l23, read
only) and trains 5,000 further full-sequence Adam iterations under each condition (lr 0.01, eps 1e-7, half-life 40;
objectives unchanged). Output: results/diagnostics/jepa_objective_switching_l23.

Conditions (per seed)                                  start   objective  Adam      JEPA teacher at the switch
  nll_cont            NLL continuation                  NLL     NLL        retained  (diagnostic EMA teacher continues)
  nll_cont_reset      NLL, Adam reset (control)         NLL     NLL        reset     (diagnostic)
  jepa_cont           JEPA continuation                 JEPA    JEPA       retained  saved EMA teacher
  jepa_cont_reset     JEPA, Adam reset (control)        JEPA    JEPA       reset     saved EMA teacher
  n2j_ema             NLL -> JEPA                       NLL     JEPA       retained  NLL model's diagnostic EMA teacher
  n2j_ema_reset       NLL -> JEPA                       NLL     JEPA       reset     NLL model's diagnostic EMA teacher
  n2j_student         NLL -> JEPA                       NLL     JEPA       retained  softmax(NLL student W) at the switch
  n2j_student_reset   NLL -> JEPA                       NLL     JEPA       reset     softmax(NLL student W) at the switch
  j2n                 JEPA -> NLL                       JEPA    NLL        retained  (diagnostic teacher = JEPA's teacher)
  j2n_reset           JEPA -> NLL                       JEPA    NLL        reset     (diagnostic)

Stages: validate (continuation from iteration 4,750 must reproduce the iteration-5,000 checkpoint bitwise: W,
teacher, Adam state), train, export, evaluate (filter: students at every checkpoint first; then teachers and the
smoothed / Viterbi readouts at the sparse checkpoints), report (scripts/analysis/objective_switching_report.py).

PYTHONPATH=.:src .venv/bin/python scripts/run_objective_switching.py --stage ... --jax-python <jax venv python>
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

import cscg_readouts as cr  # noqa: E402
import deep_cscg_convergence_eval as ce  # noqa: E402
import deep_cscg_dynamics_eval as dyn  # noqa: E402
import run_deep_cscg_convergence as rc  # noqa: E402
import run_jepa_mechanism as rjm  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402

LEVEL, STEPS, SEEDS = 23, 5000, (0, 1, 2)
MECH = ROOT / "results/diagnostics/jepa_mechanism_l23"
OUT = ROOT / "results/diagnostics/jepa_objective_switching_l23"
SWITCH_AT = 5000
CONDITIONS = {   # name: (start, objective, reset_adam, teacher_init)
    "nll_cont": ("nll", "nll", False, "saved"), "nll_cont_reset": ("nll", "nll", True, "saved"),
    "jepa_cont": ("jepa", "jepa", False, "saved"), "jepa_cont_reset": ("jepa", "jepa", True, "saved"),
    "n2j_ema": ("nll", "jepa", False, "saved"), "n2j_ema_reset": ("nll", "jepa", True, "saved"),
    "n2j_student": ("nll", "jepa", False, "student"), "n2j_student_reset": ("nll", "jepa", True, "student"),
    "j2n": ("jepa", "nll", False, "saved"), "j2n_reset": ("jepa", "nll", True, "saved")}
SPARSE = (0, 100, 500, 1000, 2500, 5000)
ARMS = tuple(f"{c}_{r}" for c in CONDITIONS for r in ("student", "teacher"))
dyn.ALIAS.update({a: "mono_gt" for a in ARMS})
JAX_PY = None


def run_cmd(cond, seed, out, iterations, init, sub="runs", schedule="switch"):
    start, obj, reset, tinit = CONDITIONS[cond]
    d = out / sub / cond / f"seed={seed}"
    if (d / "done.json").exists():
        return f"skip {cond} seed={seed}"
    d.mkdir(parents=True, exist_ok=True)
    cmd = [JAX_PY, str(ROOT / "scripts/jax_jepa_mechanism.py"), "--problem", str(MECH / "problems" / f"{obj}_seed={seed}.npz"),
           "--walks", str(MECH / "problems" / "walks.npz"), "--out", str(d), "--iterations", str(iterations),
           "--init", str(init), "--teacher-init", tinit, "--schedule", schedule] + (["--reset-adam"] if reset else [])
    r = subprocess.run(cmd, capture_output=True, text=True, env=rjm.env())
    if r.returncode:
        (d / "failure.txt").write_text(r.stdout[-3000:] + r.stderr[-8000:])
        return f"FAILED {cond} seed={seed}"
    s = json.loads((d / "done.json").read_text())
    return f"done {cond} seed={seed}: opt {s['optimisation_seconds']:.0f}s diag {s['diagnostic_seconds']:.0f}s"


def validate(out):
    res = {}
    jobs = [("nll_cont", 0), ("jepa_cont", 0)]
    with ThreadPoolExecutor(2) as ex:
        msgs = list(ex.map(lambda j: run_cmd(j[0], j[1], out, 250, MECH / "runs" / CONDITIONS[j[0]][0] / f"seed={j[1]}" / "iteration=4750.npz",
                                             sub="validation", schedule="mechanism"), jobs))
    print("\n".join(msgs), flush=True)
    for cond, s in jobs:
        a = np.load(out / "validation" / cond / f"seed={s}" / "iteration=250.npz")
        b = np.load(MECH / "runs" / CONDITIONS[cond][0] / f"seed={s}" / "iteration=5000.npz")
        res[cond] = {k: dict(bitwise_identical=bool(np.array_equal(a[k], b[k])), max_abs_diff=float(np.abs(np.asarray(a[k], float) - np.asarray(b[k], float)).max()))
                     for k in ("W", "teacher", "adam_mu", "adam_nu", "adam_count")}
        print(cond, json.dumps(res[cond]), flush=True)
    (out / "validation.json").write_text(json.dumps(res, indent=2))
    return all(v["bitwise_identical"] for r in res.values() for v in r.values())


def train(out, workers, seeds=SEEDS, conds=tuple(CONDITIONS)):
    jobs = [(c, s) for s in seeds for c in conds]
    with ThreadPoolExecutor(workers) as ex:
        for m in ex.map(lambda j: run_cmd(j[0], j[1], out, 5000, MECH / "runs" / CONDITIONS[j[0]][0] / f"seed={j[1]}" / f"iteration={SWITCH_AT}.npz"), jobs):
            print(m, flush=True)


# --------------------------------------------------------------------------- export / evaluate
CTX = None


def _init(out):
    global CTX
    torch.set_num_threads(1)
    CTX = rc.context(out / "ctx")


def root_of(E):
    return OUT / "test" / "switch" / f"epoch={E}"


def _export_one(job):
    cond, s, E, role, h = job
    try:
        arm = f"{cond}_{role}"
        root = root_of(E)
        case = root / f"level={LEVEL}" / f"seed={s}" / f"steps={STEPS}" / arm
        if (case / "row.json").exists():
            return "skip"
        rc.write_manifest(root, "nll", rc.TEST_SEED, E)
        c = np.load(OUT / "runs" / cond / f"seed={s}" / f"iteration={E}.npz")
        model = dc.DeepCSCG("monolithic", len(CTX["vocabulary"]), 4, s, mono_clones=CTX["capacity"]["gt_clones"])
        with torch.no_grad():
            model.output.W.copy_(torch.as_tensor(c["W"] if role == "student" else np.log(c["teacher"])))
        last = dict(epoch=E, adam_steps=SWITCH_AT + E, train_seconds=(h or {}).get("optimisation_seconds", 0.))
        if h and role == "student":
            last["train_nll_bits"] = h["nll"] / np.log(2)
        walks, gt, protocol = CTX["roots"]["test"]
        rc.snapshot_dc(model, arm, s, E, [last], case, walks, gt, protocol, CTX)
        return "ok"
    except Exception as error:
        import traceback
        return f"FAILED {job[:4]} {error!r}\n{traceback.format_exc()}"


def export(out):
    jobs = []
    for cond in CONDITIONS:
        for s in SEEDS:
            run = out / "runs" / cond / f"seed={s}"
            if not (run / "history.jsonl").exists():
                continue
            hist = {}
            for line in (run / "history.jsonl").read_text().splitlines():
                try:
                    h = json.loads(line); hist[h["iteration"] + 1] = h
                except json.JSONDecodeError:
                    pass
            for f in run.glob("iteration=*.npz"):
                E = int(f.stem.split("=")[1])
                jobs.append((cond, s, E, "student", hist.get(E)))
                if E in SPARSE:
                    jobs.append((cond, s, E, "teacher", hist.get(E)))
    with ProcessPoolExecutor(6, initializer=_init, initargs=(out,)) as ex:
        for f in as_completed([ex.submit(_export_one, j) for j in jobs]):
            r = f.result()
            if r not in ("ok", "skip"):
                print(r, flush=True)
    print(f"export: {len(jobs)} snapshots", flush=True)


def evaluate(out, workers, modes):
    jobs = []
    for mode in modes:
        sfx = "" if mode == "filter" else f"_{mode}"
        for j in ce.dc_tasks(out / "test" / "switch", ARMS, suffix=sfx):
            if j[0] not in (dyn.evaluate_case, ce.dc_extra):
                continue
            E = int(j[1][0].name.split("=")[1]); arm = j[1][5] if j[0] is dyn.evaluate_case else j[1][3]
            sparse_only = mode != "filter" or arm.endswith("_teacher")
            if sparse_only and E not in SPARSE:
                continue
            jobs.append((mode, j))
    # filter students first, then everything else; earliest iterations first within each tier
    jobs.sort(key=lambda mj: (mj[0] != "filter", int(mj[1][1][0].name.split("=")[1])))
    print(f"{len(jobs)} evaluation jobs ({', '.join(modes)})", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        res = [f.result() for f in as_completed([ex.submit(rjm.readout_task, j) for j in jobs])]
    print(f"{sum(r is not None for r in res)}/{len(res)} done", flush=True)


def main():
    global JAX_PY, OUT
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=["validate", "train", "export", "evaluate"])
    p.add_argument("--jax-python")
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--modes", nargs="+", default=list(cr.MODES), choices=list(cr.MODES))
    args = p.parse_args()
    JAX_PY = args.jax_python
    OUT = OUT.resolve(); OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if args.stage == "validate":
        ok = validate(OUT)
        print("VALIDATION", "PASSED" if ok else "FAILED", flush=True)
    elif args.stage == "train":
        train(OUT, args.workers)
    elif args.stage == "export":
        rc.context(OUT / "ctx")
        export(OUT)
    else:
        evaluate(OUT, args.workers, tuple(args.modes))


if __name__ == "__main__":
    main()
