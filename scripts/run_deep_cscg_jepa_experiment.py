"""Deep-CSCG-JEPA runner: pure latent prediction (no observation NLL term is added; see
deep_cscg_jepa for the observation likelihood implicit in every full-space latent KL).

Arms (same capacities as the NLL runner; the NLL baselines are reused from its output):
  jepa_mono          GT-sized monolithic grad-CSCG, objective KL(q || p)
  jepa_unrestricted  two experts, KL(q1 x q2 || p1 x p2)           (exactly separable)
  jepa_compatible    two experts, KL(q1 x q2 || M(p1 x p2) / Z)    (coupled through Z only)
  jepa_logint_l<L>   two experts, KL(F_L(q1, q2) || F_L(p1, p2)), multiplicative log-space composition with fixed
                     lambda = L (deep_cscg_logint); L = 0 reproduces jepa_unrestricted exactly
  jepa_temp_l<L>     factorisable temperature control F_{0, tau}, tau matched (per level / seed, training data only)
                     to the coupled-joint entropy of jepa_logint_l<L>; tau from --temperature-match

PYTHONPATH=.:src .venv/bin/python scripts/run_deep_cscg_jepa_experiment.py --levels 22 --seeds 0 1 2 \
    --steps 2000 --epochs 120 --learning-rate 0.03 --rand-prob 0.8 --output results/diagnostics/deep_cscg_jepa_l22_smoke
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_deep_cscg_experiment as runner  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_jepa as dj  # noqa: E402
from mercury_runs.algorithms.cscg.prepare import map_to_indices, to_indices  # noqa: E402
from mercury_runs.application.evaluation_protocol import default_canonical_v4_protocol  # noqa: E402
from mercury_runs.application.evaluation_service import build_empirical_ground_truth, generate_and_cache_walks  # noqa: E402
from mercury_runs.infrastructure.paper_precision import (  # noqa: E402
    exact_cartesian_reference_positions, exact_valid_sensorimotor_transitions, infer_num_actions_from_valid_transitions,
)

JEPA_ARMS = {"jepa_mono": ("monolithic", "mono"),
             "jepa_unrestricted": ("readout_product", "unrestricted"),
             "jepa_compatible": ("readout_product", "compatible"),
             **{f"jepa_logint_l{lam}": ("readout_product", "logint") for lam in ("0", "0.1", "0.5", "1.0")},
             **{f"jepa_temp_l{lam}": ("readout_product", "logint") for lam in ("0.1", "0.5", "1.0")}}
PROBE_EVERY = 10


def interaction_of(name):
    return float(name.rsplit("_l", 1)[1]) if name.startswith("jepa_logint_l") else 0.


def make_probe(x, a, config, window=40):
    """Diagnostics during training (no effect on optimisation): expert transition snapshots, within-observation
    contextual gradient coupling of the arm's own loss (student side: expert 2's prediction redistributed within
    observation classes; teacher side: its long-context target), on the first window of every segment with the
    current EMA teacher; cross-expert gradient dependence (expert 2 logits replaced by a random draw)."""
    from mercury_runs.algorithms.cscg import deep_cscg_composition as cc
    from mercury_runs.algorithms.cscg import deep_cscg_logint as li
    import torch

    def probe(model, teacher_log_T, X, A):
        ls = dj.layers(model)
        out = dict(expert_T=[l.log_T().exp().detach().numpy().tolist() for l in ls])
        w = min(window, A.shape[1])
        with torch.no_grad():
            lf = dj.init_beliefs(model, X[:, 0])
            posts = [dj.teacher_smooth(l, tl, f, X[:, :w + 1], A[:, :w])[0] for l, tl, f in zip(ls, teacher_log_T, lf)]
            logs_T = [l.log_T() for l in ls]
            lp = [[], []]; lq = [[], []]
            for t in range(w):
                new = []
                for k, (l, f, lT) in enumerate(zip(ls, lf, logs_T)):
                    pred, nf = dj.filter_step(l, f, A[:, t], X[:, t + 1], lT)
                    lp[k].append(pred); lq[k].append(posts[k][t + 1]); new.append(nf)
                lf = new
        lp = [torch.cat(v) for v in lp]; lq = [torch.cat(v) for v in lq]
        xs = X[:, 1:w + 1].T.reshape(-1)
        M = [li.obs_matrix(l.clone_obs, l.obs_mask.shape[0]) for l in ls]
        fn = li.loss_function(config.interaction, config.temperature, *M)
        for side in ("student", "teacher"):
            out[f"contextual_{side}"] = cc.contextual_dependence(fn, lp[0], lp[1], lq[0], lq[1], ls[1].clone_obs, xs, 0, side)
        out["cross_gradient_dependence"] = dj.cross_gradient_dependence(model, x, a, config, segment_length=config.segment_length)
        return out
    return probe


def run_case(case_dir, level, seed, steps, name, jepa, stream, capacity, n_obs, walks, gt, protocol, positions):
    if (case_dir / "row.json").exists():
        return json.loads((case_dir / "row.json").read_text())
    case_dir.mkdir(parents=True, exist_ok=True)
    try:
        arm, _ = JEPA_ARMS[name]
        x, a = stream[0][:steps], stream[1][:steps - 1]
        model = dc.DeepCSCG(arm, n_obs, 4, seed, mono_clones=capacity["gt_clones"],
                            expert_clones=[capacity["expert_clones"]] * 2)
        config = dj.JepaConfig(**jepa)
        probe = make_probe(x, a, config, config.window) if config.objective == "logint" else None
        history, teacher = dj.train_jepa(model, x, a, config, probe=probe, probe_every=PROBE_EVERY if probe else None)
        dependence = dj.cross_gradient_dependence(model, x, a, config, segment_length=config.segment_length)
        started = time.perf_counter()
        row, tensors, spatial = runner.evaluate(model, walks, gt, protocol, positions)
        groups = model.parameter_groups()
        last = history[-1]
        row.update(level=level, seed=seed, steps=steps, arm=name, architecture=arm, objective=config.objective,
                   parameters=model.parameter_count(),
                   **{f"parameters_{g}": int(sum(p.numel() for p in ps)) for g, ps in groups.items()},
                   train_seconds=last["train_seconds"], eval_seconds=time.perf_counter() - started,
                   adam_steps=last["adam_steps"], learning_rate=config.learning_rate, epochs=config.epochs,
                   teacher_half_life=config.teacher_half_life, teacher_lookahead=config.teacher_lookahead,
                   window=config.window, cross_gradient_dependence=dependence,
                   interaction=config.interaction, temperature=config.temperature,
                   **{k: v for k, v in last.items() if (k.startswith("train_") and k != "train_seconds") or k.startswith("grad_")},
                   final_transition_row_entropy=last["transition_row_entropy"],
                   final_effective_clone_fraction=last["effective_clone_fraction"],
                   final_teacher_student_tv=last["teacher_student_tv"],
                   **{f"first_{k}": v for k, v in history[0].items() if k.startswith("grad_")})
        runner.write_json(case_dir / "history.json", history)
        np.savez_compressed(case_dir / "tensors.npz", **{f"expert{k + 1}": T for k, T in enumerate(tensors["experts"])},
                            **{k: v for k, v in tensors.items() if k in ("output", "pair")})
        np.savez_compressed(case_dir / "teacher.npz", **{f"layer{k}": t for k, t in enumerate(teacher)})
        np.savez_compressed(case_dir / "spatial.npz", positions=positions, **spatial)
        runner.write_json(case_dir / "row.json", row)
        print(f"done {case_dir.relative_to(case_dir.parents[3])} nll={row['nll_bits']:.4f} "
              f"loss={last['train_loss']:.4f} train={row['train_seconds']:.0f}s dep={dependence}", flush=True)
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
    p.add_argument("--arms", nargs="+", choices=list(JEPA_ARMS), default=list(JEPA_ARMS))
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
    p.add_argument("--temperature-match", type=Path, help="JSON {level: {seed: {arm: tau}}} for the jepa_temp arms")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    tau_match = json.loads(args.temperature_match.read_text()) if args.temperature_match else {}
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    eval_rand_prob = args.rand_prob if args.eval_rand_prob is None else args.eval_rand_prob
    implementation = {name: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for name, path in dict(
        algorithm="src/mercury_runs/algorithms/cscg/deep_cscg.py", jepa="src/mercury_runs/algorithms/cscg/deep_cscg_jepa.py",
        runner="scripts/run_deep_cscg_jepa_experiment.py").items()}
    if any(a.startswith(("jepa_logint", "jepa_temp")) for a in args.arms):
        implementation["logint"] = hashlib.sha256((ROOT / "src/mercury_runs/algorithms/cscg/deep_cscg_logint.py").read_bytes()).hexdigest()
    manifest = dict(levels=args.levels, seeds=args.seeds, steps=args.steps, arms=args.arms, epochs=args.epochs,
                    window=args.window, segment_length=args.segment_length, learning_rate=args.learning_rate,
                    teacher_half_life=args.teacher_half_life, teacher_lookahead=args.teacher_lookahead,
                    rand_prob=args.rand_prob, eval_rand_prob=eval_rand_prob, source_steps=args.source_steps,
                    walks=args.walks, walk_length=args.walk_length, evaluation_seed=args.evaluation_seed,
                    implementation=implementation, expert_nll_weight=0.,
                    objective="pure JEPA: KL(teacher long-context posterior || student filtered prediction) over the "
                              "(joint) latent space; no observation NLL term added")
    path = output / "experiment.json"
    if path.exists():
        saved = json.loads(path.read_text())
        keep = lambda m: {k: v for k, v in m.items() if k not in ("seeds", "steps", "arms", "levels", "implementation")}
        if keep(saved) != keep(manifest):
            raise ValueError("Output directory holds a different experiment; use a fresh --output")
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
            stream_x, stream_a, data = runner.training_stream(level, seed, args.rand_prob, source_steps, vocabulary)
            check = runner.oracle_nll(oracle, [(stream_x[:max_steps], stream_a[:max_steps - 1])])
            if check > runner.ORACLE_TRAINING_TOLERANCE_BITS:
                raise ValueError(f"Level {level} seed {seed}: training stream fails the oracle data guard ({check:.3f} bits)")
            for steps in args.steps:
                for name in args.arms:
                    jepa = dict(objective=JEPA_ARMS[name][1], window=args.window, segment_length=args.segment_length,
                                epochs=args.epochs, learning_rate=args.learning_rate,
                                teacher_half_life=args.teacher_half_life, teacher_lookahead=args.teacher_lookahead)
                    if name.startswith("jepa_logint"):
                        jepa["interaction"] = interaction_of(name)
                    if name.startswith("jepa_temp"):
                        try:
                            jepa["temperature"] = float(tau_match[str(level)][str(seed)][name])
                        except KeyError:
                            print(f"skip (no matched temperature) level={level} seed={seed} {name}", flush=True)
                            continue
                    tasks.append((output / f"level={level}" / f"seed={seed}" / f"steps={steps}" / name, level, seed, steps,
                                  name, jepa, (stream_x, stream_a), capacity, len(vocabulary), indexed, gt, protocol,
                                  positions))
    tasks.sort(key=lambda t: -t[3])
    if args.workers == 1:
        rows = [run_case(*t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            rows = [f.result() for f in as_completed([executor.submit(run_case, *t) for t in tasks])]
    print(f"{sum(r is not None for r in rows)}/{len(rows)} cases completed under {output}", flush=True)


if __name__ == "__main__":
    main()
