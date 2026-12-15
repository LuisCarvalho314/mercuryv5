"""Canonical `viterbi_eval` arm for the offline mechanism and objective-switching checkpoints.

Follows the repository's canonical protocol (src/mercury_runs/algorithms/cscg/train.py:viterbi_refined_eval_model_npz,
cscg/api.py eval_viterbi): copy the trained model, run Viterbi (hard-EM) refinement of T with the vendored
`CHMM.learn_viterbi_T` (external/naturecomm_cscg) on the training sequence, n_iter = 1000 (canonical config.n_iter
default; the vendored loop stops early once the training likelihood stops improving), pseudocount 0.0, float32 (as the
canonical CHMM), and evaluate the refined T with the same snapshot / dynamics / localisation evaluators.

Pseudocount fallback: a refinement with pseudocount 0 counts as FAILED if the refined T has an all-zero (action, clone)
row, raises, yields any non-finite evaluation metric, or assigns zero probability to a held-out transition (held-out NLL
> 50 bits/symbol: the evaluator floors log 0, so such NLLs are finite but meaningless); failed cases are rerun with pseudocount 1e-9. Both the outcome and the pseudocount used are recorded.

Sources (read only): results/diagnostics/jepa_mechanism_l23/runs/{nll,jepa}/seed=s/iteration=E.npz (students),
results/diagnostics/jepa_objective_switching_l23/runs/<cond>/seed=s/iteration=E.npz, E in (0,100,500,1000,2500,5000).
Output: results/diagnostics/jepa_viterbi_eval_l23/{mech,switch}/epoch=E/... (arm = <run>_vit).

PYTHONPATH=.:src .venv/bin/python scripts/run_viterbi_eval.py --stage refine|export|evaluate|check|retry --workers 6
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

import deep_cscg_convergence_eval as ce  # noqa: E402
import deep_cscg_dynamics_eval as dyn  # noqa: E402
import run_deep_cscg_convergence as rc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.algorithms.cscg.prepare import import_cscg_module  # noqa: E402

LEVEL, STEPS, SEEDS = 23, 5000, (0, 1, 2)
MECH = ROOT / "results/diagnostics/jepa_mechanism_l23"
SWITCH = ROOT / "results/diagnostics/jepa_objective_switching_l23"
OUT = ROOT / "results/diagnostics/jepa_viterbi_eval_l23"
N_ITER, PC0, PC_FALLBACK = 1000, 0.0, 1e-9
HELDOUT_NLL_FLOOR_BITS = 50.0   # uniform over the 9 symbols is 3.17 bits
SWITCH_ITS = (0, 100, 500, 1000, 2500, 5000)
CONDS = ("nll_cont", "nll_cont_reset", "jepa_cont", "jepa_cont_reset", "n2j_ema", "n2j_ema_reset", "n2j_student",
         "n2j_student_reset", "j2n", "j2n_reset")
KEYS = ("nll_bits", "top_action_tv", "mono_analytical_canonical_action_tv", "mono_analytical_canonical_nonself_tv",
        "mono_analytical_canonical_purity", "mono_caldecoded_position_accuracy", "open8_mono_position_accuracy")


def jobs():
    out = []
    for o in ("nll", "jepa"):
        for s in SEEDS:
            for f in sorted((MECH / "runs" / o / f"seed={s}").glob("iteration=*.npz")):
                out.append(("mech", o, s, int(f.stem.split("=")[1]), f))
    for c in CONDS:
        for s in SEEDS:
            for E in SWITCH_ITS:
                f = SWITCH / "runs" / c / f"seed={s}" / f"iteration={E}.npz"
                if f.exists():
                    out.append(("switch", c, s, E, f))
    return out


def arm(run):
    return f"{run}_vit"


for _run in ("nll", "jepa") + CONDS:
    dyn.ALIAS[arm(_run)] = "mono_gt"


def case_dir(fam, run, s, E):
    return OUT / fam / f"epoch={E}" / f"level={LEVEL}" / f"seed={s}" / f"steps={STEPS}" / arm(run)


def refined_path(fam, run, s, E):
    return OUT / "refined" / fam / run / f"seed={s}" / f"iteration={E}.npz"


def softmax(W):
    e = np.exp(W - W.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)


def refine(job, pc=PC0):
    fam, run, s, E, src = job
    dest = refined_path(fam, run, s, E)
    if dest.exists() and float(np.load(dest)["pseudocount"]) == pc:
        return "skip"
    try:
        chmm = import_cscg_module(Path("/Users/lcarv/PycharmProjects/mercuryv5")) if not (ROOT / "external" / "naturecomm_cscg").exists() \
            else import_cscg_module(ROOT)
        P = np.load(MECH / "problems" / f"nll_seed={s}.npz")
        x = np.asarray(P["x"], np.int64)
        a = np.append(np.asarray(P["a"], np.int64), P["a"][-1])        # CSCG a[t] drives x[t] -> x[t+1]; last unused
        n_clones = np.bincount(np.asarray(P["clone_obs"]), minlength=int(P["n_sym"])).astype(np.int64)
        T0 = softmax(np.asarray(np.load(src)["W"], np.float64)).astype(np.float32)
        model = chmm.CHMM(n_clones=n_clones, x=x, a=a, pseudocount=float(pc), dtype=np.float32, seed=int(s))
        model.T = T0.copy()
        model.pseudocount = float(pc)
        t = time.perf_counter()
        conv = np.asarray(model.learn_viterbi_T(x, a, n_iter=N_ITER), dtype=np.float64)
        el = time.perf_counter() - t
        T = np.asarray(model.T, np.float64)
        zero_rows = int((T.sum(-1) == 0).sum())
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez(dest, T=T, T_init=T0, convergence=conv, iterations=len(conv), pseudocount=pc, zero_rows=zero_rows,
                 zero_entries=int((T == 0).sum()), seconds=el)
        return "ok"
    except Exception as error:
        import traceback
        return f"FAILED refine {job[:4]} pc={pc}: {error!r}\n{traceback.format_exc()}"


CTX = None


def _init():
    global CTX
    torch.set_num_threads(1)
    CTX = rc.context(OUT / "ctx")


def export_one(job):
    fam, run, s, E, _ = job
    try:
        case = case_dir(fam, run, s, E)
        if (case / "row.json").exists():
            return "skip"
        R = np.load(refined_path(fam, run, s, E))
        if int(R["zero_rows"]) > 0:
            return f"zero_rows {job[:4]}"
        rc.write_manifest(OUT / fam / f"epoch={E}", "nll", rc.TEST_SEED, E)
        model = dc.DeepCSCG("monolithic", len(CTX["vocabulary"]), 4, s, mono_clones=CTX["capacity"]["gt_clones"])
        with np.errstate(divide="ignore"):
            W = np.log(R["T"])                                           # exact zeros stay -inf (pseudocount 0)
        with torch.no_grad():
            model.output.W.copy_(torch.as_tensor(W))
        walks, gt, protocol = CTX["roots"]["test"]
        rc.snapshot_dc(model, arm(run), s, E, [dict(epoch=E, adam_steps=E, train_seconds=0.)], case, walks, gt, protocol, CTX)
        return "ok"
    except Exception as error:
        import traceback
        return f"FAILED export {job[:4]}: {error!r}\n{traceback.format_exc()}"


def collect(job):
    fam, run, s, E, _ = job
    base = f"level={LEVEL}/seed={s}/steps={STEPS}/{arm(run)}"
    e = OUT / fam / f"epoch={E}"
    rec = {}
    for f in (e / base / "row.json", e / "dynamics" / base / "case.json", e / "extra" / (base + ".json")):
        if f.exists():
            rec.update({k: v for k, v in json.loads(f.read_text()).items() if k in KEYS})
    return rec


def failed(job):
    R = np.load(refined_path(*job[:4]))
    if int(R["zero_rows"]) > 0:
        return "zero_rows"
    rec = collect(job)
    if any(k not in rec for k in KEYS):
        return "missing_metrics"
    bad = [k for k in KEYS if rec[k] is None or not math.isfinite(float(rec[k]))]
    if bad:
        return f"non_finite:{','.join(bad)}"
    if float(rec["nll_bits"]) > HELDOUT_NLL_FLOOR_BITS:
        return "zero_probability_heldout_transition"       # evaluator floors log 0: finite but meaningless NLL
    return None


def clear(job):
    fam, run, s, E, _ = job
    base = Path(f"level={LEVEL}") / f"seed={s}" / f"steps={STEPS}" / arm(run)
    e = OUT / fam / f"epoch={E}"
    for d in (e / base, e / "dynamics" / base, e / "abstractions" / base):
        if d.exists():
            shutil.rmtree(d)
    f = e / "extra" / (str(base) + ".json")
    if f.exists():
        f.unlink()


def run_pool(fn, items, workers, init=None):
    msgs = []
    with ProcessPoolExecutor(workers, initializer=init) as ex:
        for f in as_completed([ex.submit(fn, j) for j in items]):
            r = f.result()
            if r not in ("ok", "skip", None):
                msgs.append(r)
    return msgs


def evaluate(workers):
    tasks = []
    for fam in ("mech", "switch"):
        arms = tuple(arm(r) for r in (("nll", "jepa") if fam == "mech" else CONDS))
        tasks += [j for j in ce.dc_tasks(OUT / fam, arms) if j[0] in (dyn.evaluate_case, ce.dc_extra)]
    print(f"{len(tasks)} evaluation jobs", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(ce.call, tasks))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["refine", "export", "evaluate", "check", "retry", "all"])
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    J = jobs()
    print(f"{len(J)} checkpoints", flush=True)
    stages = ["refine", "export", "evaluate", "check", "retry"] if args.stage == "all" else [args.stage]
    for st in stages:
        t = time.perf_counter()
        if st == "refine":
            for m in run_pool(refine, J, args.workers):
                print(m, flush=True)
        elif st == "export":
            for m in run_pool(export_one, J, args.workers, _init):
                print(m, flush=True)
        elif st == "evaluate":
            evaluate(args.workers)
        elif st in ("check", "retry"):
            status = {}
            for j in J:
                pc = float(np.load(refined_path(*j[:4]))["pseudocount"])
                status["/".join(map(str, j[:4]))] = dict(pseudocount=pc, failure=failed(j))
            fails = [j for j in J if status["/".join(map(str, j[:4]))]["failure"] and status["/".join(map(str, j[:4]))]["pseudocount"] == PC0]
            print(f"pseudocount 0 failures: {len(fails)} / {len(J)}", flush=True)
            if st == "retry" and fails:
                for j in fails:
                    clear(j)
                for m in run_pool(lambda_refine_fallback, fails, args.workers):
                    print(m, flush=True)
                for m in run_pool(export_one, fails, args.workers, _init):
                    print(m, flush=True)
                evaluate(args.workers)
                for j in fails:
                    status["/".join(map(str, j[:4]))] = dict(pseudocount=PC_FALLBACK, failure=failed(j),
                                                             pseudocount0_failure=status["/".join(map(str, j[:4]))]["failure"])
            (OUT / "status.json").write_text(json.dumps(status, indent=1))
        print(f"{st}: {time.perf_counter() - t:.0f}s", flush=True)


def lambda_refine_fallback(job):
    return refine(job, PC_FALLBACK)


if __name__ == "__main__":
    main()
