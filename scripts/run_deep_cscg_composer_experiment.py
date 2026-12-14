"""Deep-CSCG-JEPA with a CSCG composer (second-layer CSCG over the two experts' filtered beliefs).

Arms (level-23 capacities; composer clones per class = GT-sized monolith allocation):
  jepa_dcomposer     discrete composer over fixed-product experts: one clone per compatible pair, evidence b1(i) b2(j)
  jepa_ccomp_obs1    continuous composer, observation-constrained, one prototype per class (deterministic control)
  jepa_ccomp_obsK    continuous composer, observation-constrained, ceil(GT/2) prototypes per class (primary)
  jepa_ccomp_free    continuous composer, unconstrained prototypes (same prototype count), no raw mask

PYTHONPATH=.:src .venv/bin/python scripts/run_deep_cscg_composer_experiment.py --levels 22 --seeds 0 1 2 \
    --steps 2000 --learning-rate 0.03 --rand-prob 0.3 --output results/diagnostics/deep_cscg_composer_l22_smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_deep_cscg_experiment as runner  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_composer as cp  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_jepa as dj  # noqa: E402
from mercury_runs.algorithms.cscg.prepare import map_to_indices, to_indices  # noqa: E402
from mercury_runs.application.evaluation_protocol import default_canonical_v4_protocol  # noqa: E402
from mercury_runs.application.evaluation_service import build_empirical_ground_truth, generate_and_cache_walks  # noqa: E402
from mercury_runs.infrastructure.paper_precision import (  # noqa: E402
    exact_cartesian_reference_positions, exact_valid_sensorimotor_transitions, infer_num_actions_from_valid_transitions,
)

ARMS = ["jepa_dcomposer", "jepa_ccomp_obs1", "jepa_ccomp_obsK", "jepa_ccomp_free"]
LN2 = np.log(2.)
SIGMA2 = 0.5   # max squared distance in h-space is 4 (2 per expert simplex): log-evidence spans [-4, 0] nats


def composer_kwargs(name, capacity):
    gt = np.asarray(capacity["gt_clones"])
    half = np.ceil(gt / 2).astype(int)
    if name == "jepa_dcomposer":
        return "pair_product", {}
    if name == "jepa_ccomp_obs1":
        return "gaussian_obs", dict(clone_counts=gt.tolist(), proto_counts=[1] * len(gt), sigma2=SIGMA2)
    if name == "jepa_ccomp_obsK":
        return "gaussian_obs", dict(clone_counts=gt.tolist(), proto_counts=half.tolist(), sigma2=SIGMA2)
    return "gaussian_free", dict(n_protos=int(half.sum()), n_clones=int(gt.sum()), sigma2=SIGMA2)


def run_case(case_dir, level, seed, steps, name, jepa, stream, capacity, n_obs, walks, gt, protocol, positions):
    if (case_dir / "row.json").exists():
        return json.loads((case_dir / "row.json").read_text())
    case_dir.mkdir(parents=True, exist_ok=True)
    try:
        x, a = stream[0][:steps], stream[1][:steps - 1]
        config = dj.JepaConfig(**jepa)
        walk_dicts = [dict(x=w[0], a=w[1]) for w in walks]
        kind, kw = composer_kwargs(name, capacity)
        model = cp.ComposerModel(n_obs, 4, seed, capacity["expert_clones"], kind, **kw)
        history, teacher = cp.train_composer(model, x, a, config)
        comp = model.composer
        rs = [cp.composer_walk(model, w["x"], w["a"]) for w in walk_dicts]
        composer_nll = (float(-np.concatenate([r["log_p"] for r in rs]).mean() / LN2) if rs[0]["log_p"] is not None else None)
        dep, dep_norm = cp.trained_dependence(model, walk_dicts, {k: torch.as_tensor(v) for k, v in teacher["composer"].items()})
        torch.save(comp.state_dict(), case_dir / "composer.pt")
        np.savez_compressed(case_dir / "teacher_composer.npz", **teacher["composer"])
        started = time.perf_counter()
        row, tensors, spatial = runner.evaluate(model.experts_model, walks, gt, protocol, positions)
        last = history[-1]
        counts = model.parameter_counts()
        row.update(level=level, seed=seed, steps=steps, arm=name, architecture="readout_product", objective="jepa_composer",
                   composer_kind=kind, composer_kwargs=kw, composer_clones=int(comp.K), prototypes=int(comp.P),
                   clones_per_prototype=np.bincount(comp.clone_proto.numpy(), minlength=comp.P).tolist(),
                   parameters=counts["total"], **{f"parameters_{k}": v for k, v in counts.items() if k != "total"},
                   composer_nll_bits=composer_nll, contextual_dependence=dep, contextual_gradient_norm=dep_norm,
                   train_seconds=last["train_seconds"], eval_seconds=time.perf_counter() - started,
                   adam_steps=last["adam_steps"], learning_rate=config.learning_rate, epochs=config.epochs,
                   teacher_half_life=config.teacher_half_life, teacher_lookahead=config.teacher_lookahead, window=config.window,
                   **{k: v for k, v in last.items() if (k.startswith("train_") and k != "train_seconds") or k.startswith("grad_")
                      or k.startswith("prototype_")},
                   **{f"final_{k}": last[k] for k in ("transition_row_entropy", "effective_clone_fraction", "teacher_student_tv",
                                                       "composer_utilisation")},
                   **{f"first_{k}": v for k, v in history[0].items() if k.startswith("grad_") or k.startswith("prototype_")
                      or k == "composer_utilisation"})
        runner.write_json(case_dir / "history.json", history)
        np.savez_compressed(case_dir / "tensors.npz", **{f"expert{k + 1}": T for k, T in enumerate(tensors["experts"])},
                            pair=tensors["pair"], composer=comp.log_T().exp().detach().numpy())
        np.savez_compressed(case_dir / "teacher.npz", **{f"layer{k}": t for k, t in enumerate(teacher["experts"])})
        np.savez_compressed(case_dir / "spatial.npz", positions=positions, **spatial)
        runner.write_json(case_dir / "row.json", row)
        print(f"done {case_dir.relative_to(case_dir.parents[3])} poe_nll={row['nll_bits']:.4f} composer_nll={composer_nll} "
              f"loss={last['train_loss']:.4f} util={last['composer_utilisation']:.3f} dep={dep:.3g} |g|={dep_norm:.3g} "
              f"train={row['train_seconds']:.0f}s", flush=True)
        return row
    except Exception as error:
        runner.write_json(case_dir / "failure.json", dict(error=repr(error), traceback=traceback.format_exc()))
        print(f"FAILED {case_dir}: {error!r}", flush=True)
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--levels", nargs="+", type=int, default=[22])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--steps", nargs="+", type=int, default=[2000])
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--window", type=int, default=40)
    p.add_argument("--segment-length", type=int, default=500)
    p.add_argument("--learning-rate", type=float, default=0.01)
    p.add_argument("--teacher-half-life", type=float, default=40.)
    p.add_argument("--teacher-lookahead", type=int, default=39)
    p.add_argument("--rand-prob", type=float, default=.8)
    p.add_argument("--eval-rand-prob", type=float)
    p.add_argument("--source-steps", type=int)
    p.add_argument("--walks", type=int, default=10)
    p.add_argument("--walk-length", type=int, default=500)
    p.add_argument("--evaluation-seed", type=int, default=10000)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    eval_rand_prob = args.rand_prob if args.eval_rand_prob is None else args.eval_rand_prob
    implementation = {name: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for name, path in dict(
        algorithm="src/mercury_runs/algorithms/cscg/deep_cscg.py", jepa="src/mercury_runs/algorithms/cscg/deep_cscg_jepa.py",
        composer="src/mercury_runs/algorithms/cscg/deep_cscg_composer.py",
        runner="scripts/run_deep_cscg_composer_experiment.py").items()}
    manifest = dict(levels=args.levels, seeds=args.seeds, steps=args.steps, arms=args.arms, epochs=args.epochs,
                    window=args.window, segment_length=args.segment_length, learning_rate=args.learning_rate,
                    teacher_half_life=args.teacher_half_life, teacher_lookahead=args.teacher_lookahead,
                    rand_prob=args.rand_prob, eval_rand_prob=eval_rand_prob, source_steps=args.source_steps,
                    walks=args.walks, walk_length=args.walk_length, evaluation_seed=args.evaluation_seed,
                    implementation=implementation, expert_nll_weight=0.,
                    objective="pure JEPA on the composer latent: KL(EMA-teacher composer smoothing posterior || student causal "
                              "composer prediction); no observation NLL, no auxiliary losses", sigma2=SIGMA2)
    path = output / "experiment.json"
    if path.exists():
        saved = json.loads(path.read_text())
        keep = lambda m: {k: v for k, v in m.items() if k not in ("seeds", "steps", "arms", "levels", "implementation")}
        if keep(saved) != keep(manifest):
            raise ValueError("Output directory holds a different experiment; use a fresh --output")
        if saved["implementation"] != implementation:
            print("note: implementation hashes changed since the directory was created; existing cases are kept", flush=True)
            manifest["implementation_history"] = saved.get("implementation_history", []) + [saved["implementation"]]
    runner.write_json(path, manifest)
    tasks = []
    for level in args.levels:
        sensor, sensor_range = runner.level_sensor(level)
        protocol = default_canonical_v4_protocol(
            level=level, sensor=sensor, sensor_range=sensor_range, rand_prob=eval_rand_prob,
            evaluation_seed=args.evaluation_seed, number_of_walks=args.walks, walk_length=args.walk_length,
            valid_trajectories_only=False, edge_thresholds=[1e-6])
        protocol.decoder = "causal_filter_argmax_top_layer"
        walks = generate_and_cache_walks(study_root=output, protocol=protocol, level=level)
        gt = build_empirical_ground_truth(
            walk_data=walks, n_true=len(exact_cartesian_reference_positions(level)),
            n_actions=infer_num_actions_from_valid_transitions(exact_valid_sensorimotor_transitions(level_index=level)),
            level=level)
        positions, raw = runner.cell_observations(level)
        cell_obs, vocabulary = to_indices(raw)
        capacity = dc.capacity_table(cell_obs, positions, len(vocabulary), 4)
        indexed = []
        for x, incoming, truth, gt_actions in zip(walks["filtered_obs_per_walk"], walks["filtered_actions_per_walk"],
                                                  walks["gt_exact_per_walk"], walks["gt_action_per_walk"]):
            inc = np.argmax(np.asarray(incoming), axis=1)
            indexed.append((map_to_indices(vocabulary, np.asarray(x)), inc[1:], np.asarray(truth), gt_actions))
        oracle = runner.oracle_model(gt, cell_obs, len(vocabulary))
        max_steps = max(args.steps)
        source_steps = args.source_steps or max(2000, max_steps)
        for name in args.arms:
            kind, kw = composer_kwargs(name, capacity)
            print(f"allocation {name}: kind={kind} {kw}", flush=True)
        for seed in args.seeds:
            stream_x, stream_a, _ = runner.training_stream(level, seed, args.rand_prob, source_steps, vocabulary)
            check = runner.oracle_nll(oracle, [(stream_x[:max_steps], stream_a[:max_steps - 1])])
            if check > runner.ORACLE_TRAINING_TOLERANCE_BITS:
                raise ValueError(f"Level {level} seed {seed}: training stream fails the oracle data guard ({check:.3f} bits)")
            for steps in args.steps:
                for name in args.arms:
                    jepa = dict(objective="compatible", window=args.window,
                                segment_length=args.segment_length, epochs=args.epochs, learning_rate=args.learning_rate,
                                teacher_half_life=args.teacher_half_life, teacher_lookahead=args.teacher_lookahead)
                    tasks.append((output / f"level={level}" / f"seed={seed}" / f"steps={steps}" / name, level, seed, steps,
                                  name, jepa, (stream_x, stream_a), capacity, len(vocabulary), indexed, gt, protocol,
                                  positions))
    tasks.sort(key=lambda t: (-t[3], t[4] != "jepa_dcomposer"))
    if args.workers == 1:
        rows = [run_case(*t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            rows = [f.result() for f in as_completed([executor.submit(run_case, *t) for t in tasks])]
    print(f"{sum(r is not None for r in rows)}/{len(rows)} cases completed under {output}", flush=True)


if __name__ == "__main__":
    main()
