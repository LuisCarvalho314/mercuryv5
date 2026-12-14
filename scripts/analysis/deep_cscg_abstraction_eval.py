"""Identify the abstract transition systems learned by Deep-CSCG experts, joints, output CSCGs and monoliths.

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_abstraction_eval.py \
    --run results/diagnostics/deep_cscg_l23_v1 --steps 5000 \
    --reconstruction-cache results/diagnostics/deep_cscg_l23_dynamics_v1 \
    --output results/diagnostics/deep_cscg_l23_abstractions_v1

Reference tensors are built from the physical geometry (deep_cscg_abstractions.abstraction_library); every
learned tensor is scored against every reference with the canonical evaluator, alignment fitted on
calibration walks (evaluation seed 20000) and frozen, then evaluated on the run's held-out walks (10000).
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
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

import deep_cscg_dynamics_eval as dyn  # noqa: E402  (walk loading, model rebuild, reconstruction cache)
import run_deep_cscg_experiment as runner  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_abstractions as da  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_dynamics as dd  # noqa: E402
from mercury_runs.algorithms.cscg.prepare import to_indices  # noqa: E402

WEIGHTINGS = ("uniform", "occupancy")


def representations(arm, model, tensors, test_f, cal_f):
    reps = {}
    if arm.startswith("mono") or arm == "product":
        reps["mono" if arm.startswith("mono") else "output"] = (
            tensors["output"], [r["top_beliefs"] for r in test_f], [r["top_beliefs"] for r in cal_f])
    if arm in dc.EXPERT_ARMS:
        T1, T2 = tensors["expert1"], tensors["expert2"]
        obs1, obs2 = (e.clone_obs.numpy() for e in model.experts)
        for k, T in ((0, T1), (1, T2)):
            reps[f"expert{k + 1}"] = (T, [r["expert_beliefs"][k] for r in test_f], [r["expert_beliefs"][k] for r in cal_f])
        def joint(f):
            return [(r["expert_beliefs"][0][:, :, None] * r["expert_beliefs"][1][:, None, :]).reshape(len(r["log_p"]) + 1, -1)
                    for r in f]
        tj, cj = joint(test_f), joint(cal_f)
        cond, pairs = dd.conditioned_joint(T1, T2, obs1, obs2)
        reps["joint_raw"] = (dd.kron_tensor(T1, T2), tj, cj)
        reps["joint_cond"] = (cond, [b[:, pairs] for b in tj], [b[:, pairs] for b in cj])
    return reps


def dyn_gt_protocol(run, level, manifest, vocabulary):
    _, gt, protocol = dyn.load_walks(run, level, manifest["eval_rand_prob"], manifest["evaluation_seed"], manifest["walks"],
                                     manifest["walk_length"], vocabulary)
    return gt, protocol


def evaluate_case(args):
    (run, out, cache, level, seed, steps, arm, capacity, n_obs, vocabulary, positions, library, refs, null,
     test_walks, cal_walks, manifest) = args
    case_dir = run / f"level={level}" / f"seed={seed}" / f"steps={steps}" / arm
    dest = out / f"level={level}" / f"seed={seed}" / f"steps={steps}" / arm
    if (dest / "case.json").exists():
        return json.loads((dest / "case.json").read_text())
    dest.mkdir(parents=True, exist_ok=True)
    arch = dyn.ALIAS.get(arm, arm)
    try:
        torch.set_num_threads(1)
        started = time.perf_counter()
        tensors = np.load(case_dir / "tensors.npz")
        if arch == "readout_linear":
            cache_dir = cache / f"level={level}" / f"seed={seed}" / f"steps={steps}" / arm
            cache_dir.mkdir(parents=True, exist_ok=True)
            model, _ = dyn.reconstruct_linear(case_dir, cache_dir / "reconstructed.pt", level, seed, steps, capacity,
                                              n_obs, vocabulary, manifest)
        else:
            model = dyn.build_model(arch, tensors, capacity, n_obs, seed)
        test_f, cal_f = dyn.filtered(model, test_walks), dyn.filtered(model, cal_walks)
        reps = representations(arch, model, tensors, test_f, cal_f)
        if arm in dyn.COMPOSER_ARMS or arch == "product":
            row = json.loads((case_dir / "row.json").read_text())
            _, kreps, _ = dyn.composer_representations(
                case_dir, row, model, capacity, n_obs, seed, test_walks, cal_walks, *dyn_gt_protocol(run, level, manifest, vocabulary),
                cm=dyn.product_composer(model, capacity, n_obs, seed) if arch == "product" else None)
            reps.update({k: (v["T"], v["test_b"], v["cal_b"]) for k, v in kreps.items()})
        if dyn.is_composed(arm):
            row = json.loads((case_dir / "row.json").read_text())
            _, creps, _ = dyn.composed_representations(case_dir, row, model, capacity, n_obs, seed, test_walks, cal_walks)
            reps.update({k: (v["T"], v["test_b"], v["cal_b"]) for k, v in creps.items()})
        x_test = np.concatenate([w["x"] for w in test_walks]); pos_test = np.concatenate([w["pos"] for w in test_walks])
        tpos, cpos = [w["pos"] for w in test_walks], [w["pos"] for w in cal_walks]
        tinc, cinc = [w["inc"] for w in test_walks], [w["inc"] for w in cal_walks]
        result = dict(level=level, seed=seed, steps=steps, arm=arm, representations={})
        figures = {}
        for name, (T, tb, cb) in reps.items():
            td = [b.argmax(1) for b in tb]; cd = [b.argmax(1) for b in cb]
            b_flat = np.concatenate(tb)
            entry = dict(n_states=int(T.shape[1]), scores={}, info={})
            for a in library:
                h = runner.conditional_entropy(a.labels[pos_test], x_test)
                entry["info"][a.name] = runner.fraction(runner.conditional_mi(b_flat, a.labels[pos_test], x_test), h)
                for weighting in WEIGHTINGS:
                    s, r = da.evaluate_against(T, a.labels, refs[a.name][weighting]["P"], cd, cpos, cinc, td, tpos, tinc)
                    entry["scores"].setdefault(weighting, {})[a.name] = s
                    if weighting == "uniform":
                        figures[f"{name}__{a.name}__projected"] = r.P_hat_full
            best, gains = da.identify(entry["scores"]["uniform"], null, entry["info"], library)
            entry["best"], entry["gain"] = best, gains
            if name == "joint_raw":
                ok = dd.compatible(model.experts[0].clone_obs.numpy(), model.experts[1].clone_obs.numpy())
                rows = np.concatenate([T[w["a"], d[:-1]] for w, d in zip(test_walks, td)])
                entry["incompatible_mass"] = float(rows[:, ~ok].sum(1).mean())
            if name.startswith("expert"):
                figures[f"{name}__spatial"] = runner.spatial_map(b_flat, pos_test, len(positions))
                figures[f"{name}__T"] = T
                figures[f"{name}__clone_obs"] = model.experts[int(name[-1]) - 1].clone_obs.numpy()
            result["representations"][name] = entry
        result["eval_seconds"] = time.perf_counter() - started
        (dest / "case.json").write_text(json.dumps(result, allow_nan=True))
        np.savez_compressed(dest / "figures.npz", **figures)
        print(f"done seed={seed} N={steps} {arm} ({result['eval_seconds']:.0f}s)", flush=True)
        return result
    except Exception as error:
        (dest / "failure.json").write_text(json.dumps(dict(error=repr(error), traceback=traceback.format_exc())))
        print(f"FAILED seed={seed} N={steps} {arm}: {error!r}", flush=True)
        return None


def references(out_level, T_cell, positions, cell_obs, library, occupancy, cal_walks, test_walks):
    refs = {a.name: da.reference(T_cell, a, occupancy) for a in library}
    by = {a.name: a for a in library}
    kron = {a.name: da.kronecker_validity(T_cell, a, tuple(by[p] for p in a.constituents), np.ones_like(occupancy))
            for a in library if a.family == "composite"}
    kron_occ = {a.name: da.kronecker_validity(T_cell, a, tuple(by[p] for p in a.constituents), occupancy)
                for a in library if a.family == "composite"}
    # Observation-only null model: the best Markov model on observation classes (no latent information)
    T_obs = dd.abstract_dynamics(T_cell, cell_obs, np.ones_like(occupancy))["P"]
    null = {}
    for a in library:
        s, _ = da.evaluate_against(T_obs, a.labels, refs[a.name]["uniform"]["P"], [cell_obs[w["pos"]] for w in cal_walks],
                                   [w["pos"] for w in cal_walks], [w["inc"] for w in cal_walks],
                                   [cell_obs[w["pos"]] for w in test_walks], [w["pos"] for w in test_walks],
                                   [w["inc"] for w in test_walks])
        null[a.name] = s["tv"]
    summary = []
    for a in library:
        summary.append(dict(name=a.name, family=a.family, description=a.description, n_states=a.n_states,
                            value_names=a.value_names, labels=a.labels.tolist(), observable=a.observable,
                            duplicate_of=a.duplicate_of, obs_equivalent_to=a.obs_equivalent_to,
                            constituents=list(a.constituents), null_obs_only_tv=null[a.name],
                            **{f"{w}_{k}": refs[a.name][w][k] for w in WEIGHTINGS for k in ("markov", "ambiguity", "ambiguity_by_action", "roles")},
                            kronecker=kron.get(a.name), kronecker_occupancy=kron_occ.get(a.name)))
    (out_level / "abstractions.json").write_text(json.dumps(dict(positions=positions.tolist(), cell_obs=cell_obs.tolist(),
                                                                 abstractions=summary), indent=1))
    np.savez_compressed(out_level / "abstract_tensors.npz",
                        **{f"{a.name}__{w}": refs[a.name][w]["P"] for a in library for w in WEIGHTINGS},
                        **{f"{a.name}__labels": a.labels for a in library})
    return refs, null


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reconstruction-cache", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--steps", nargs="+", type=int, default=[5000])
    p.add_argument("--arms", nargs="+", default=["readout_linear", "readout_product", "product", "mono_gt", "mono_matched"])
    p.add_argument("--calibration-seed", type=int, default=20000)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    run, out = args.run.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((run / "experiment.json").read_text())
    tasks = []
    for level in manifest["levels"]:
        positions, raw = runner.cell_observations(level)
        cell_obs, vocabulary = to_indices(raw)
        capacity = dc.capacity_table(cell_obs, positions, len(vocabulary), 4)
        test_walks, gt, _ = dyn.load_walks(run, level, manifest["eval_rand_prob"], manifest["evaluation_seed"],
                                           manifest["walks"], manifest["walk_length"], vocabulary)
        cal_walks, _, _ = dyn.load_walks(args.reconstruction_cache.resolve(), level, manifest["eval_rand_prob"],
                                         args.calibration_seed, manifest["walks"], manifest["walk_length"], vocabulary)
        T_cell = dd.cell_transitions(positions, dd.infer_displacements(np.asarray(gt["T_GT"]), positions))
        library = da.abstraction_library(positions, cell_obs)
        occupancy = np.zeros((4, len(positions)))
        for w in test_walks:
            np.add.at(occupancy, (w["a"], w["pos"][:-1]), 1.)
        out_level = out / f"level={level}"; out_level.mkdir(exist_ok=True)
        refs, null = references(out_level, T_cell, positions, cell_obs, library, occupancy, cal_walks, test_walks)
        for seed in args.seeds:
            for steps in args.steps:
                for arm in args.arms:
                    if not (run / f"level={level}" / f"seed={seed}" / f"steps={steps}" / arm / "row.json").exists():
                        print(f"skip (not trained yet) seed={seed} N={steps} {arm}", flush=True)
                        continue
                    tasks.append((run, out, args.reconstruction_cache.resolve(), level, seed, steps, arm, capacity,
                                  len(vocabulary), vocabulary, positions, library, refs, null, test_walks, cal_walks,
                                  manifest))
    if args.workers == 1:
        results = [evaluate_case(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = [f.result() for f in as_completed([ex.submit(evaluate_case, t) for t in tasks])]
    print(f"{sum(r is not None for r in results)}/{len(results)} cases evaluated under {out}", flush=True)


if __name__ == "__main__":
    main()
