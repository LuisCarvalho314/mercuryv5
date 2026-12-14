"""Deep-CSCG-JEPA with learnable latent composition (deep_cscg_composition), plus a JEPA twin of the
parameter-matched monolith as a capacity control. Fixed-product JEPA arms and NLL baselines are reused
from their own runs.

Arms (vocabulary gt = GT-sized output states per class, pairs = compatible-pair count per class):
  jepa_mix_{gt,pairs}        b^J = 1/2 b1 P1 + 1/2 b2 P2                          (arm B)
  jepa_bilinear_{gt,pairs}   b^J = W (M (b1 x b2) / Z)                            (arm C)
  jepa_concat_{gt,pairs}     b^J = softmax(W [b1; b2] + c)                        (arm D)
  jepa_mono_matched          monolithic grad-CSCG, parameter-matched allocation, objective KL(q || p)

PYTHONPATH=.:src .venv/bin/python scripts/run_deep_cscg_composition_experiment.py --levels 22 --seeds 0 1 2 \
    --steps 2000 --learning-rate 0.03 --rand-prob 0.3 --output results/diagnostics/deep_cscg_composition_l22_smoke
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
from mercury_runs.algorithms.cscg import deep_cscg_composition as cc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_jepa as dj  # noqa: E402
from mercury_runs.algorithms.cscg.prepare import map_to_indices, to_indices  # noqa: E402
from mercury_runs.application.evaluation_protocol import default_canonical_v4_protocol  # noqa: E402
from mercury_runs.application.evaluation_service import build_empirical_ground_truth, generate_and_cache_walks  # noqa: E402
from mercury_runs.infrastructure.paper_precision import (  # noqa: E402
    exact_cartesian_reference_positions, exact_valid_sensorimotor_transitions, infer_num_actions_from_valid_transitions,
)

COMPOSED_ARMS = {f"jepa_{short}_{vocab}": (kind, vocab)
                 for short, kind in (("mix", "mixture"), ("bilinear", "bilinear"), ("concat", "concat"))
                 for vocab in ("gt", "pairs")}
ARMS = list(COMPOSED_ARMS) + ["jepa_mono_matched"]
LN2 = np.log(2.)


def run_case(case_dir, level, seed, steps, name, jepa, stream, capacity, n_obs, walks, gt, protocol, positions):
    if (case_dir / "row.json").exists():
        return json.loads((case_dir / "row.json").read_text())
    case_dir.mkdir(parents=True, exist_ok=True)
    try:
        x, a = stream[0][:steps], stream[1][:steps - 1]
        config = dj.JepaConfig(**jepa)
        walk_dicts = [dict(x=w[0], a=w[1]) for w in walks]
        extra = {}
        if name == "jepa_mono_matched":
            model = dc.DeepCSCG("monolithic", n_obs, 4, seed, mono_clones=capacity["mono_matched_clones"])
            history, teacher = dj.train_jepa(model, x, a, config)
            scored, groups = model, model.parameter_groups()
            architecture = "monolithic"
        else:
            kind, vocab = COMPOSED_ARMS[name]
            counts = cc.allocation(capacity, vocab)
            model = cc.ComposedModel(n_obs, 4, seed, capacity["expert_clones"], kind, counts)
            history, teacher = cc.train_composed(model, x, a, config)
            scored, groups = model.experts_model, model.parameter_groups()
            architecture = "readout_product"
            teacher_params = cc.Composition.as_params(
                {k: ([torch.as_tensor(t) for t in v] if isinstance(v, list) else torch.as_tensor(v))
                 for k, v in teacher["composition"].items()})
            log_p = np.concatenate([cc.composed_walk(model, w["x"], w["a"])["log_p"] for w in walk_dicts])
            dependence = cc.trained_contextual_dependence(model, walk_dicts, teacher_params)
            extra = dict(composition=kind, vocabulary=vocab, output_counts=counts.tolist(), output_states=int(counts.sum()),
                         composed_nll_bits=float(-log_p.mean() / LN2),
                         contextual_dependence_student=dependence["student"],
                         contextual_dependence_teacher=dependence["teacher"],
                         contextual_dependence_compatible_reference=dependence["compatible_product_reference"],
                         parameters_composition=model.composition.parameter_count(),
                         parameters_composition_raw=int(sum(p.numel() for p in model.composition.parameters())))
            torch.save(model.composition.state_dict(), case_dir / "composition.pt")
            np.savez_compressed(case_dir / "teacher_composition.npz",
                                **{f"{k}{i}": t for k, v in teacher["composition"].items()
                                   for i, t in enumerate(v if isinstance(v, list) else [v])})
        started = time.perf_counter()
        row, tensors, spatial = runner.evaluate(scored, walks, gt, protocol, positions)
        last = history[-1]
        experts_params = sum(int(sum(p.numel() for p in ps)) for g, ps in groups.items() if g != "composition")
        row.update(level=level, seed=seed, steps=steps, arm=name, architecture=architecture, objective="jepa",
                   parameters=experts_params + extra.get("parameters_composition", 0),
                   parameters_transition=experts_params,
                   **{f"parameters_{g}": int(sum(p.numel() for p in ps)) for g, ps in groups.items() if g != "composition"},
                   train_seconds=last["train_seconds"], eval_seconds=time.perf_counter() - started,
                   adam_steps=last["adam_steps"], learning_rate=config.learning_rate, epochs=config.epochs,
                   teacher_half_life=config.teacher_half_life, teacher_lookahead=config.teacher_lookahead,
                   window=config.window, context_student=f"causal filter, TBPTT window {config.window}",
                   context_teacher=f"smoothing over window + {config.teacher_lookahead} lookahead",
                   **{k: v for k, v in last.items() if (k.startswith("train_") and k != "train_seconds") or k.startswith("grad_")},
                   **{f"final_{k}": last[k] for k in ("transition_row_entropy", "effective_clone_fraction", "teacher_student_tv",
                                                       "output_utilisation", "map_effective_rank_frac", "map_mean_cosine",
                                                       "composition_teacher_student_gap") if k in last},
                   **{f"first_{k}": v for k, v in history[0].items()
                      if k.startswith("grad_") or k in ("output_utilisation", "map_effective_rank_frac", "map_mean_cosine")},
                   **extra)
        runner.write_json(case_dir / "history.json", history)
        np.savez_compressed(case_dir / "tensors.npz", **{f"expert{k + 1}": T for k, T in enumerate(tensors["experts"])},
                            **{k: v for k, v in tensors.items() if k in ("output", "pair")})
        np.savez_compressed(case_dir / "teacher.npz", **{f"layer{k}": t for k, t in enumerate(
            teacher["experts"] if isinstance(teacher, dict) else teacher)})
        np.savez_compressed(case_dir / "spatial.npz", positions=positions, **spatial)
        runner.write_json(case_dir / "row.json", row)
        print(f"done {case_dir.relative_to(case_dir.parents[3])} nll={row['nll_bits']:.4f} "
              f"composed_nll={row.get('composed_nll_bits', float('nan')):.4f} loss={last['train_loss']:.4f} "
              f"latent={last.get('train_latent_kl', float('nan')):.4f} util={last.get('output_utilisation', float('nan')):.3f} "
              f"dep={row.get('contextual_dependence_student')} train={row['train_seconds']:.0f}s", flush=True)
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
        composition="src/mercury_runs/algorithms/cscg/deep_cscg_composition.py",
        runner="scripts/run_deep_cscg_composition_experiment.py").items()}
    manifest = dict(levels=args.levels, seeds=args.seeds, steps=args.steps, arms=args.arms, epochs=args.epochs,
                    window=args.window, segment_length=args.segment_length, learning_rate=args.learning_rate,
                    teacher_half_life=args.teacher_half_life, teacher_lookahead=args.teacher_lookahead,
                    rand_prob=args.rand_prob, eval_rand_prob=eval_rand_prob, source_steps=args.source_steps,
                    walks=args.walks, walk_length=args.walk_length, evaluation_seed=args.evaluation_seed,
                    implementation=implementation, expert_nll_weight=0.,
                    objective="pure JEPA: KL(EMA-teacher composition of long-context smoothed expert posteriors || "
                              "student composition of causal expert predictions); no observation NLL, no auxiliary losses")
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
        for seed in args.seeds:
            stream_x, stream_a, _ = runner.training_stream(level, seed, args.rand_prob, source_steps, vocabulary)
            check = runner.oracle_nll(oracle, [(stream_x[:max_steps], stream_a[:max_steps - 1])])
            if check > runner.ORACLE_TRAINING_TOLERANCE_BITS:
                raise ValueError(f"Level {level} seed {seed}: training stream fails the oracle data guard ({check:.3f} bits)")
            for steps in args.steps:
                for name in args.arms:
                    jepa = dict(objective="mono" if name == "jepa_mono_matched" else "compatible", window=args.window,
                                segment_length=args.segment_length, epochs=args.epochs, learning_rate=args.learning_rate,
                                teacher_half_life=args.teacher_half_life, teacher_lookahead=args.teacher_lookahead)
                    tasks.append((output / f"level={level}" / f"seed={seed}" / f"steps={steps}" / name, level, seed, steps,
                                  name, jepa, (stream_x, stream_a), capacity, len(vocabulary), indexed, gt, protocol,
                                  positions))
    tasks.sort(key=lambda t: (-t[3], t[4] != "jepa_mono_matched"))
    if args.workers == 1:
        rows = [run_case(*t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            rows = [f.result() for f in as_completed([executor.submit(run_case, *t) for t in tasks])]
    print(f"{sum(r is not None for r in rows)}/{len(rows)} cases completed under {output}", flush=True)


if __name__ == "__main__":
    main()
