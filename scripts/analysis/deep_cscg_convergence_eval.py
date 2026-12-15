"""Evaluate every Phase 14 snapshot with the established evaluators (no training, no checkpoint selection).

Roots written by scripts/run_deep_cscg_convergence.py:
  val/<family>/epoch=E    validation trajectories (evaluation seed 30000) at every saved epoch -- monitoring curves
  test/<family>/epoch=E   held-out trajectories (seed 10000) at the predetermined budgets 120/480/960/1920/3840
Calibration walks: seed 20000 throughout (decoders and abstraction alignment only).

Per snapshot case:
  sensory  (Phase 13 composers, K = 40)   deep_cscg_sensory_eval.evaluate_case  -> epoch=E/eval/.../case.json
           + transition-fidelity extras (deep_cscg_sensory_dynamics: composer empirical TV, input-product empirical TV,
             full-stack and experts-only argmax-tuple decoding)                   -> epoch=E/extra/.../<arm>.json
  products (four sensory experts; N, S at 480 epochs, E, W at E)  deep_cscg_sensory_eval 'pretrain' case
  nll, jepa (two full-observation experts and GT-sized monoliths)
           deep_cscg_dynamics_eval.evaluate_case (canonical TV of experts / joint_raw / joint_cond / monolith, open loop)
           deep_cscg_abstraction_eval.evaluate_case (17 reference abstractions, identification, information)

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_convergence_eval.py --output results/diagnostics/deep_cscg_convergence_l23 --workers 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

import deep_cscg_abstraction_eval as ae  # noqa: E402
import deep_cscg_dynamics_eval as dyn  # noqa: E402
import deep_cscg_factor_eval as fe  # noqa: E402
import deep_cscg_sensory_dynamics as sd  # noqa: E402
import deep_cscg_sensory_eval as se  # noqa: E402
import run_deep_cscg_experiment as runner  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_abstractions as da  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_dynamics as dd  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_sensory as ss  # noqa: E402
from mercury_runs.algorithms.cscg.prepare import to_indices  # noqa: E402

LEVEL, STEPS = 23, 5000
COMPOSERS = ("nll_sora_k40", "nll_spre_k40", "nll_srnd_k40", "nll_sobs_k40")
DC_ARMS = dict(nll=("readout_product", "mono_gt", "nll_mono_prod", "nll_mono_k40"), jepa=("jepa_unrestricted", "jepa_mono"))
dyn.ALIAS.update(nll_mono_prod="mono_matched", nll_mono_k40="mono_matched")   # monoliths rebuilt from saved mono_clones


def epoch_dirs(root, key="epoch"):
    return sorted(root.glob(f"{key}=*"), key=lambda p: int(p.name.split("=")[1])) if root.exists() else []


def cases(epoch_dir, arms, case_name=None):
    m = json.loads((epoch_dir / "experiment.json").read_text())
    for seed in m["seeds"]:
        for arm in arms:
            if (epoch_dir / f"level={LEVEL}/seed={seed}/steps={STEPS}/{case_name or arm}/row.json").exists():
                yield seed, arm


# --------------------------------------------------------------------------- composer extras
def composer_extra(args):
    run, dest, seed, arm, ctx = args
    if dest.exists():
        return True
    try:
        torch.set_num_threads(1)
        case = run / f"level={LEVEL}/seed={seed}/steps={STEPS}/{arm}"
        row = json.loads((case / "row.json").read_text()); t = np.load(case / "tensors.npz")
        m = se.build(seed, ctx, [t[f"{s}_W"] for s in ss.SENSORS], row["composer_kwargs"], row.get("fixed_experts", False))
        m.composer.load_state_dict(torch.load(case / "composer.pt"))
        out = dict(seed=seed, arm=arm); t0 = time.perf_counter()
        sd.eval_composer_extra(m, ctx, out)
        out["seconds"] = time.perf_counter() - t0
        dest.parent.mkdir(parents=True, exist_ok=True); dest.write_text(json.dumps(out, default=float))
        return True
    except Exception as error:
        print(f"FAILED extra {run} {seed} {arm}: {error!r}\n{traceback.format_exc()}", flush=True)
        return None


def dc_extra(args):
    """Same helpers as the Phase 13 products / composers (fe.rep_metrics, fe.decoded, calibration soft decoder):
    monolith -> its own T and top beliefs ('mono'); two-expert product -> T1 (x) T2 and joint beliefs ('joint')."""
    run, dest, seed, arm, ctx = args
    if dest.exists():
        return True
    try:
        torch.set_num_threads(1)
        case = run / f"level={LEVEL}/seed={seed}/steps={STEPS}/{arm}"
        tensors = np.load(case / "tensors.npz"); arch = dyn.ALIAS.get(arm, arm)
        model = dyn.build_model(arch, tensors, ctx["capacity"], ctx["n_obs"], seed)
        tf = [dc.filter_walk(model, w["x"], w["a"]) for w in ctx["test"]]; cf = [dc.filter_walk(model, w["x"], w["a"]) for w in ctx["cal"]]
        out = dict(seed=seed, arm=arm); t0 = time.perf_counter()
        if "output" in tensors.files:
            name, T = "mono", tensors["output"]
            tb = [r["top_beliefs"] for r in tf]; cb = [r["top_beliefs"] for r in cf]
        else:
            name, T = "joint", dd.kron_tensor(tensors["expert1"], tensors["expert2"])
            def joint(f):
                return [(r["expert_beliefs"][0][:, :, None] * r["expert_beliefs"][1][:, None, :]).reshape(len(r["log_p"]) + 1, -1) for r in f]
            tb, cb = joint(tf), joint(cf)
        fe.rep_metrics(name, T, tb, cb, ctx, out, {})
        fe.decoded(name, tb, cb, ctx, out)
        sd.empirical(sd.soft_decoded(tb, cb, ctx), ctx, name, out)
        out["nll_bits"] = float(-np.concatenate([r["log_p"] for r in tf]).mean() / np.log(2))
        out["seconds"] = time.perf_counter() - t0
        dest.parent.mkdir(parents=True, exist_ok=True); dest.write_text(json.dumps(out, default=float))
        return True
    except Exception as error:
        print(f"FAILED dc_extra {run} {seed} {arm}: {error!r}\n{traceback.format_exc()}", flush=True)
        return None


def run_sensory_case(args):
    return se.evaluate_case(args)


# --------------------------------------------------------------------------- task builders
def sensory_tasks(family_root, arms, case_name=None, extras=False):
    dirs = epoch_dirs(family_root, "ew" if case_name == "pretrain" else "epoch")
    if not dirs:
        return []
    manifest = json.loads((dirs[0] / "experiment.json").read_text())
    ctx = se.context(dirs[0], LEVEL, manifest, family_root / "_ctx")
    tasks = []
    for d in dirs:
        for seed, arm in cases(d, arms, case_name):
            if not (d / "eval" / f"level={LEVEL}/seed={seed}/steps={STEPS}/{arm}/case.json").exists():
                tasks.append((run_sensory_case, (d, d / "eval", LEVEL, seed, STEPS, arm, ctx)))
            if extras:
                dest = d / "extra" / f"level={LEVEL}/seed={seed}/steps={STEPS}/{arm}.json"
                if not dest.exists():
                    tasks.append((composer_extra, (d, dest, seed, arm, ctx)))
    return tasks


def dc_tasks(family_root, arms, suffix=""):
    """suffix: output folders dynamics<suffix> / extra<suffix> (alternative belief readouts)."""
    dirs = epoch_dirs(family_root)
    if not dirs:
        return []
    manifest = json.loads((dirs[0] / "experiment.json").read_text())
    positions, raw = runner.cell_observations(LEVEL)
    cell_obs, vocabulary = to_indices(raw)
    capacity = dc.capacity_table(cell_obs, positions, len(vocabulary), 4)
    cache = family_root / "_ctx"; cache.mkdir(parents=True, exist_ok=True)
    test_walks, gt, protocol = dyn.load_walks(dirs[0], LEVEL, manifest["eval_rand_prob"], manifest["evaluation_seed"],
                                              manifest["walks"], manifest["walk_length"], vocabulary)
    cal_walks, _, _ = dyn.load_walks(cache, LEVEL, manifest["eval_rand_prob"], 20000, manifest["walks"], manifest["walk_length"], vocabulary)
    T_cell = dd.cell_transitions(positions, dd.infer_displacements(np.asarray(gt["T_GT"]), positions))
    labels = dd.abstraction_labels(positions)
    library = da.abstraction_library(positions, cell_obs)
    occupancy = np.zeros((4, len(positions)))
    for w in test_walks:
        np.add.at(occupancy, (w["a"], w["pos"][:-1]), 1.)
    out_level = cache / f"level={LEVEL}"; out_level.mkdir(exist_ok=True)
    refs, null = ae.references(out_level, T_cell, positions, cell_obs, library, occupancy, cal_walks, test_walks)
    fctx = fe.context(dirs[0], LEVEL, manifest, cache)
    tasks = []
    for d in dirs:
        for seed, arm in cases(d, arms):
            if not (d / f"dynamics{suffix}" / f"level={LEVEL}/seed={seed}/steps={STEPS}/{arm}/case.json").exists():
                tasks.append((dyn.evaluate_case, (d, d / f"dynamics{suffix}", LEVEL, seed, STEPS, arm, capacity, len(vocabulary), vocabulary,
                                                  positions, cell_obs, T_cell, labels, test_walks, cal_walks, gt, protocol, manifest)))
            if not (d / "abstractions" / f"level={LEVEL}/seed={seed}/steps={STEPS}/{arm}/case.json").exists():
                tasks.append((ae.evaluate_case, (d, d / "abstractions", cache, LEVEL, seed, STEPS, arm, capacity, len(vocabulary),
                                                 vocabulary, positions, library, refs, null, test_walks, cal_walks, manifest)))
            dest = d / f"extra{suffix}" / f"level={LEVEL}/seed={seed}/steps={STEPS}/{arm}.json"
            if not dest.exists():
                tasks.append((dc_extra, (d, dest, seed, arm, fctx)))
    return tasks


def call(job):
    fn, args = job
    try:
        return fn(args)
    except Exception as error:
        print(f"FAILED {fn.__name__}: {error!r}\n{traceback.format_exc()}", flush=True)
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--roots", nargs="+", default=["test", "val"])
    p.add_argument("--families", nargs="+", default=["sensory", "products", "products_same", "nll", "jepa"])
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    out = args.output.resolve()
    jobs = []
    for r in args.roots:
        for fam in args.families:
            base = out / r / fam
            if fam == "sensory":
                jobs += sensory_tasks(base, COMPOSERS, extras=True)
            elif fam in ("products", "products_same"):
                jobs += sensory_tasks(base, ["pretrain", "oracle"] if (r == "test" and fam == "products") else ["pretrain"],
                                      case_name="pretrain")
            else:
                jobs += dc_tasks(base, DC_ARMS[fam])
    print(f"{len(jobs)} evaluation jobs", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        res = [f.result() for f in as_completed([ex.submit(call, j) for j in jobs])]
    print(f"{sum(r is not None for r in res)}/{len(res)} evaluation jobs done", flush=True)


if __name__ == "__main__":
    main()
