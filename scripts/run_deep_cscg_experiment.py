"""Deep-CSCG experiment: train every arm by truncated BPTT, evaluate on held-out walks.

PYTHONPATH=.:src .venv/bin/python scripts/run_deep_cscg_experiment.py --levels 22 --seeds 0 1 2 \
    --steps 500 2000 --output results/diagnostics/deep_cscg_smoke_l22_v1

See docs/deep_cscg_formulation.md. Output: <output>/level=L/seed=S/steps=N/<arm>/{row.json,
history.json, tensors.npz, spatial.npz}; completed cases are skipped, so runs are resumable.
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

from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.algorithms.cscg.prepare import map_to_indices, to_indices  # noqa: E402
from mercury_runs.application.evaluation_protocol import default_canonical_v4_protocol  # noqa: E402
from mercury_runs.application.evaluation_service import (  # noqa: E402
    build_empirical_ground_truth, generate_and_cache_walks,
)
from mercury_runs.infrastructure.paper_precision import (  # noqa: E402
    compute_fixed_map_precision_details, compute_purity_from_cooccurrence, compute_transition_statistics,
    evaluate_transition_structure_canonical, exact_cartesian_reference_positions,
    exact_valid_sensorimotor_transitions, infer_num_actions_from_valid_transitions,
)
from run_cscg_distillation_experiment import load_training, write_json  # noqa: E402
from src.maze_environment.LEVEL import level_sensor  # noqa: E402

LN2 = np.log(2)


# --------------------------------------------------------------------------- environment
def cell_observations(level):
    """Observation (raw sensor vector) of every open cell, in exact_cartesian_reference_positions order."""
    from mercury_runs.infrastructure.paper_precision import _init_env, _set_start_position
    positions = exact_cartesian_reference_positions(level)
    sensor, sensor_range = level_sensor(level)
    env = _init_env(level_index=level, sensor=sensor, sensor_range=sensor_range, seed=0)
    raw = []
    for position in positions:
        _set_start_position(env, tuple(map(int, position)))
        raw.append(np.asarray(env.agent.observation).copy())
    return positions, np.asarray(raw)


def training_stream(level, seed, rand_prob, steps, vocabulary):
    """Prefix of the existing paired trajectory, indexed in the fixed environment vocabulary."""
    data = load_training(level, seed, rand_prob, steps)
    raw = data["vocabulary"][data["x"]]
    if data["action_vocabulary"].shape != (4, 4):
        raise ValueError("Expected four one-hot actions")
    return map_to_indices(vocabulary, raw), np.asarray(data["actions"]), data


# --------------------------------------------------------------------------- metrics
def conditional_mi(weights, y, x):
    """I(Z; Y | X) in bits from soft occupancy weights [T, K] (rows sum to one)."""
    total = 0.
    n = len(y)
    y_index = np.unique(y, return_inverse=True)[1]
    for value in np.unique(x):
        sel = x == value
        J = np.zeros((weights.shape[1], y_index.max() + 1))
        np.add.at(J.T, y_index[sel], weights[sel])
        J /= n
        px = J.sum()
        jz, jy = J.sum(1, keepdims=True), J.sum(0, keepdims=True)
        mask = J > 0
        total += float(np.sum(J[mask] * np.log2(J[mask] * px / (jz @ jy)[mask])))
    return total


def conditional_entropy(y, x):
    total, n = 0., len(y)
    for value in np.unique(x):
        _, counts = np.unique(y[x == value], return_counts=True)
        p = counts / counts.sum()
        total += counts.sum() / n * float(-(p * np.log2(p)).sum())
    return total


def entropy_of_occupancy(weights, x):
    """H(Z | X) of the aggregate soft occupancy."""
    total, n = 0., len(x)
    for value in np.unique(x):
        occ = weights[x == value].sum(0)
        p = occ[occ > 0] / occ.sum()
        total += occ.sum() / n * float(-(p * np.log2(p)).sum())
    return total


def fraction(value, total):
    """Information fraction; None where the conditional entropy is zero (nothing left to explain)."""
    return float(value / total) if total > 1e-12 else None


def pair_weights(f1, f2, pairs):
    return f1[:, pairs[:, 0]] * f2[:, pairs[:, 1]]


def canonical(T_hat, decoded, truths, gt_actions, gt, protocol):
    C, H, N = compute_transition_statistics(decoded_walks=decoded, true_walks=truths, action_walks=gt_actions,
                                            n_learned=T_hat.shape[1], n_true=gt["n_true"], n_actions=T_hat.shape[0])
    result = evaluate_transition_structure_canonical(T_hat=T_hat, T_true=gt["T_GT"], cooccurrence=C,
                                                     action_source_cooccurrence=H, source_action_counts=N,
                                                     edge_thresholds=protocol.edge_thresholds)
    used = C.sum(axis=1) > 0
    details = compute_fixed_map_precision_details(
        inferred_states=np.concatenate(decoded), ground_truth_states=np.concatenate(truths),
        metric_name="latent_precision", inferred_state_count=T_hat.shape[1], ground_truth_state_count=gt["n_true"])
    return dict(action_tv=result.tv_occupancy, nonself_tv=result.tv_non_self_loop_occupancy,
                edge_f1=result.primary_metrics()["action_probability_edge_f1"],
                purity=compute_purity_from_cooccurrence(C) / 100, node_recall=details["latent_recall"],
                state_coverage=len(np.unique(result.alignment[used])) / gt["n_true"],
                clone_utilisation=float(used.mean()))


def purity_only(decoded, truths, n_learned, n_true):
    C = np.zeros((n_learned, n_true))
    np.add.at(C, (np.concatenate(decoded), np.concatenate(truths)), 1)
    return compute_purity_from_cooccurrence(C) / 100


def spatial_map(weights, positions_index, n_pos):
    """Per-clone spatial distribution: P(position | clone) from soft occupancy [K, n_pos]."""
    M = np.zeros((weights.shape[1], n_pos))
    np.add.at(M.T, positions_index, weights)
    return M / np.maximum(M.sum(1, keepdims=True), 1e-300)


def evaluate(model, walks, gt, protocol, positions):
    """Held-out evaluation: NLL (transitions only), evidence lesions, canonical metrics per layer,
    spatial selectivity, redundancy, synergy and gate statistics."""
    arm = model.arm
    lesions = {"intact": ()}
    if arm in dc.EXPERT_ARMS:
        lesions.update(lesion1=(0,), lesion2=(1,), lesion_both=(0, 1))
    runs = {name: [dc.filter_walk(model, x, a, lesion) for x, a, _, _ in walks] for name, lesion in lesions.items()}
    intact = runs["intact"]
    row = dict(nll_bits=float(-np.concatenate([r["log_p"] for r in intact]).mean() / LN2))
    for name in lesions:
        if name != "intact":
            row[f"{name}_delta_nll_bits"] = float(-np.concatenate([r["log_p"] for r in runs[name]]).mean() / LN2) - row["nll_bits"]
    truths = [w[2] for w in walks]
    gt_actions = [w[3] for w in walks]
    x_all = np.concatenate([w[0] for w in walks]); pos_all = np.concatenate(truths)
    rc = positions[pos_all]; n_pos = len(positions)
    h_pos = conditional_entropy(pos_all, x_all)
    h_row, h_col = conditional_entropy(rc[:, 0], x_all), conditional_entropy(rc[:, 1], x_all)
    row.update(h_pos_given_obs_bits=h_pos, h_row_given_obs_bits=h_row, h_col_given_obs_bits=h_col)
    tensors = model.tensors()
    spatial = {}
    # Experts: own NLL, canonical metrics, selectivity.
    for k, T in enumerate(tensors["experts"]):
        f = np.concatenate([r["expert_beliefs"][k] for r in intact])
        decoded = [r["expert_beliefs"][k].argmax(1) for r in intact]
        row[f"expert{k + 1}_nll_bits"] = float(-np.concatenate([r["expert_log_p"][k] for r in intact]).mean() / LN2)
        for key, value in canonical(T, decoded, truths, gt_actions, gt, protocol).items():
            row[f"expert{k + 1}_{key}"] = value
        row[f"expert{k + 1}_pos_info_bits"] = conditional_mi(f, pos_all, x_all)
        row[f"expert{k + 1}_pos_info_frac"] = fraction(row[f"expert{k + 1}_pos_info_bits"], h_pos)
        row[f"expert{k + 1}_row_info_frac"] = fraction(conditional_mi(f, rc[:, 0], x_all), h_row)
        row[f"expert{k + 1}_col_info_frac"] = fraction(conditional_mi(f, rc[:, 1], x_all), h_col)
        row[f"expert{k + 1}_entropy_given_obs_bits"] = entropy_of_occupancy(f, x_all)
        spatial[f"expert{k + 1}"] = spatial_map(f, pos_all, n_pos)
    if arm in dc.EXPERT_ARMS:
        f1 = np.concatenate([r["expert_beliefs"][0] for r in intact])
        f2 = np.concatenate([r["expert_beliefs"][1] for r in intact])
        pairs = dc.compatible_pairs(model.experts[0].clone_obs.numpy(), model.experts[1].clone_obs.numpy())
        joint = pair_weights(f1, f2, pairs)
        joint /= joint.sum(1, keepdims=True)
        i_joint = conditional_mi(joint, pos_all, x_all)
        best = max(row["expert1_pos_info_bits"], row["expert2_pos_info_bits"])
        row["pair_pos_info_frac"] = fraction(i_joint, h_pos)
        row["synergy_frac"] = fraction(i_joint - best, h_pos)
        # Redundancy: I(Z1; Z2 | X) of the soft co-occurrence table, relative to the smaller H(Z_k | X).
        h1, h2 = row["expert1_entropy_given_obs_bits"], row["expert2_entropy_given_obs_bits"]
        red = 0.
        for value in np.unique(x_all):
            tab = np.zeros((model.experts[0].n_states, model.experts[1].n_states))
            np.add.at(tab, (pairs[:, 0], pairs[:, 1]), joint[x_all == value].sum(0))
            tab /= len(x_all)
            px = tab.sum(); a1, a2 = tab.sum(1, keepdims=True), tab.sum(0, keepdims=True)
            m = tab > 0
            red += float(np.sum(tab[m] * np.log2(tab[m] * px / (a1 @ a2)[m])))
        row["redundancy_mi_bits"] = red
        row["redundancy_frac"] = fraction(red, min(h1, h2))
    # Top layer.
    if "output" in tensors:
        g = np.concatenate([r["top_beliefs"] for r in intact])
        decoded = [r["top_beliefs"].argmax(1) for r in intact]
        T_top = tensors["output"]
    else:
        index = model.pair_index()
        decoded = [np.array([index[(int(i), int(j))] for i, j in
                             zip(r["expert_beliefs"][0].argmax(1), r["expert_beliefs"][1].argmax(1))]) for r in intact]
        pairs = dc.compatible_pairs(model.experts[0].clone_obs.numpy(), model.experts[1].clone_obs.numpy())
        g = np.concatenate([pair_weights(r["expert_beliefs"][0], r["expert_beliefs"][1], pairs) for r in intact])
        g /= g.sum(1, keepdims=True)
        T_top = tensors["pair"]
    if arm == "readout_linear":
        # The linear readout has no transition model: purity and information only.
        row.update(top_purity=purity_only(decoded, truths, T_top.shape[1], gt["n_true"]))
    else:
        row.update({f"top_{k}": v for k, v in canonical(T_top, decoded, truths, gt_actions, gt, protocol).items()})
    row["top_pos_info_bits"] = conditional_mi(g, pos_all, x_all)
    row["top_pos_info_frac"] = fraction(row["top_pos_info_bits"], h_pos)
    row["top_entropy_given_obs_bits"] = entropy_of_occupancy(g, x_all)
    occupancy = g.mean(0)
    p = occupancy[occupancy > 0]
    row["top_effective_clone_frac"] = float(np.exp(-(p * np.log(p)).sum()) / g.shape[1])
    if "output" in tensors:
        spatial["top"] = spatial_map(g, pos_all, n_pos)
    if arm != "monolithic":
        best_expert = max(row["expert1_pos_info_bits"], row["expert2_pos_info_bits"])
        row["top_minus_best_expert_pos_info_frac"] = fraction(row["top_pos_info_bits"] - best_expert, h_pos)
    if arm == "concat_gated":
        gates = np.concatenate([r["gates"] for r in intact])
        row.update(gate1_mean=float(gates[:, 0].mean()), gate1_std=float(gates[:, 0].std()),
                   gate_entropy_bits=float(-(gates * np.log2(gates)).sum(1).mean()),
                   gate1_min=float(gates[:, 0].min()), gate1_max=float(gates[:, 0].max()))
    return row, tensors, spatial


def oracle_model(gt, cell_obs, n_obs):
    """CSCG whose clones are the true cells and whose tensor is the empirical ground-truth transition
    tensor of the held-out walks (an optimistic oracle)."""
    import torch
    counts = np.asarray(gt["T_GT"], dtype=float) + 1e-9
    model = dc.DeepCSCG("monolithic", n_obs, counts.shape[0], 0, mono_clones=np.bincount(cell_obs, minlength=n_obs))
    order = np.argsort(cell_obs, kind="stable")      # model clones are grouped by observation
    T = counts[:, order][:, :, order]
    with torch.no_grad():
        model.output.W.copy_(torch.as_tensor(np.log(T / T.sum(-1, keepdims=True))))
    return model


def oracle_nll(model, walks):
    log_p = np.concatenate([dc.filter_walk(model, x, a)["log_p"] for x, a in walks])
    return float(-log_p.mean() / LN2)


ORACLE_TRAINING_TOLERANCE_BITS = 0.05


# --------------------------------------------------------------------------- one case
def run_case(case_dir, level, seed, steps, arm, config, stream, capacity, n_obs, walks, gt, protocol, positions):
    if (case_dir / "row.json").exists():
        return json.loads((case_dir / "row.json").read_text())
    case_dir.mkdir(parents=True, exist_ok=True)
    try:
        x, a = stream[0][:steps], stream[1][:steps - 1]
        model = dc.DeepCSCG(arm, n_obs, 4, seed, mono_clones=(capacity["gt_clones"] if arm == "monolithic" and config["mono"] == "gt"
                                                              else capacity["mono_matched_clones"]),
                            expert_clones=[capacity["expert_clones"]] * 2,
                            concat_multiplicity=capacity["concat_multiplicity"])
        history = dc.train(model, x, a, dc.TrainConfig(**config["train"]))
        started = time.perf_counter()
        row, tensors, spatial = evaluate(model, walks, gt, protocol, positions)
        groups = model.parameter_groups()
        row.update(level=level, seed=seed, steps=steps, arm=config["name"], architecture=arm,
                   parameters=model.parameter_count(),
                   **{f"parameters_{g}": int(sum(p.numel() for p in ps)) for g, ps in groups.items()},
                   train_seconds=history[-1]["train_seconds"], eval_seconds=time.perf_counter() - started,
                   adam_steps=history[-1]["adam_steps"], final_train_nll_bits=history[-1]["train_nll_bits"],
                   learning_rate=config["train"]["learning_rate"], epochs=config["train"]["epochs"],
                   expert_nll_weight=config["train"]["expert_nll_weight"],
                   **{k: history[-1][k] for k in history[-1] if k.startswith("grad_")},
                   **{f"first_{k}": history[0][k] for k in history[0] if k.startswith("grad_")})
        write_json(case_dir / "history.json", history)
        np.savez_compressed(case_dir / "tensors.npz", **{f"expert{k + 1}": T for k, T in enumerate(tensors["experts"])},
                            **{k: v for k, v in tensors.items() if k in ("output", "pair")})
        np.savez_compressed(case_dir / "spatial.npz", positions=positions, **spatial)
        write_json(case_dir / "row.json", row)
        print(f"done {case_dir.relative_to(case_dir.parents[3])} nll={row['nll_bits']:.4f} "
              f"train={row['train_seconds']:.0f}s", flush=True)
        return row
    except Exception as error:  # recorded, never silently dropped
        write_json(case_dir / "failure.json", dict(error=repr(error), traceback=traceback.format_exc()))
        print(f"FAILED {case_dir}: {error!r}", flush=True)
        return None


ARM_CONFIGS = {
    "mono_gt": ("monolithic", "gt"),
    "mono_matched": ("monolithic", "matched"),
    "readout_linear": ("readout_linear", None),
    "readout_product": ("readout_product", None),
    "concat_uniform": ("concat_uniform", None),
    "concat_gated": ("concat_gated", None),
    "product": ("product", None),
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--levels", nargs="+", type=int, default=[22])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--steps", nargs="+", type=int, default=[500, 1000, 2000])
    p.add_argument("--arms", nargs="+", choices=list(ARM_CONFIGS), default=list(ARM_CONFIGS))
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--window", type=int, default=40)
    p.add_argument("--segment-length", type=int, default=500)
    p.add_argument("--learning-rate", type=float, default=0.03)
    p.add_argument("--learning-rates", type=Path, help="JSON {arm: lr} overriding --learning-rate per arm")
    p.add_argument("--expert-nll-weight", type=float, default=0.)
    p.add_argument("--rand-prob", type=float, default=.3, help="Training trajectory policy (dataset rand_prob)")
    p.add_argument("--eval-rand-prob", type=float, help="Held-out walk policy (default: --rand-prob)")
    p.add_argument("--source-steps", type=int,
                   help="Length of the stored trajectory to take prefixes from (default: max(2000, max --steps))")
    p.add_argument("--walks", type=int, default=10)
    p.add_argument("--walk-length", type=int, default=500)
    p.add_argument("--evaluation-seed", type=int, default=10000,
                   help="Held-out walk seed: 10000 = test; use another (e.g. 20000) for learning-rate selection")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    rates = json.loads(args.learning_rates.read_text()) if args.learning_rates else {}
    eval_rand_prob = args.rand_prob if args.eval_rand_prob is None else args.eval_rand_prob
    implementation = {name: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for name, path in
                      dict(algorithm="src/mercury_runs/algorithms/cscg/deep_cscg.py",
                           runner="scripts/run_deep_cscg_experiment.py").items()}
    manifest = dict(levels=args.levels, seeds=args.seeds, steps=args.steps, arms=args.arms, epochs=args.epochs,
                    window=args.window, segment_length=args.segment_length,
                    learning_rates={arm: rates.get(arm, args.learning_rate) for arm in args.arms},
                    expert_nll_weight=args.expert_nll_weight, rand_prob=args.rand_prob, eval_rand_prob=eval_rand_prob,
                    source_steps=args.source_steps, walks=args.walks,
                    walk_length=args.walk_length, evaluation_seed=args.evaluation_seed, implementation=implementation,
                    objective="mean next-observation NLL of the top readout (prediction before the target is incorporated)"
                              " + expert_nll_weight * sum of expert next-observation NLLs; truncated BPTT, Adam")
    path = output / "experiment.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if {k: v for k, v in saved.items() if k not in ("seeds", "steps", "arms", "levels", "learning_rates")} != \
                {k: v for k, v in manifest.items() if k not in ("seeds", "steps", "arms", "levels", "learning_rates")}:
            raise ValueError("Output directory holds a different experiment; use a fresh --output")
    write_json(path, manifest)
    tasks = []
    for level in args.levels:
        sensor, sensor_range = level_sensor(level)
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
        positions, raw = cell_observations(level)
        cell_obs, vocabulary = to_indices(raw)
        capacity = dc.capacity_table(cell_obs, positions, len(vocabulary), 4)
        if not capacity["ok"]:
            raise ValueError(f"Insufficient capacity at level {level}: {capacity['rows']}")
        write_json(output / f"level={level}" / "capacity.json",
                   dict(rows=capacity["rows"], concat_multiplicity=capacity["concat_multiplicity"],
                        totals=dict(gt=int(capacity["gt_clones"].sum()), expert=int(capacity["expert_clones"].sum()),
                                    mono_matched=int(capacity["mono_matched_clones"].sum()))))
        indexed = []
        oracle_path = output / f"level={level}" / "oracle.json"
        for x, incoming, truth, gt_actions in zip(walks["filtered_obs_per_walk"], walks["filtered_actions_per_walk"],
                                                  walks["gt_exact_per_walk"], walks["gt_action_per_walk"]):
            inc = np.argmax(np.asarray(incoming), axis=1)
            indexed.append((map_to_indices(vocabulary, np.asarray(x)), inc[1:], np.asarray(truth), gt_actions))
        oracle = oracle_model(gt, cell_obs, len(vocabulary))
        if not oracle_path.exists():
            write_json(oracle_path, dict(oracle_nll_bits=oracle_nll(oracle, [(w[0], w[1]) for w in indexed]),
                                         note="true-cell clones + empirical GT transitions of the evaluation walks"))
        max_steps = max(args.steps)
        source_steps = args.source_steps or max(2000, max_steps)
        for seed in args.seeds:
            stream_x, stream_a, data = training_stream(level, seed, args.rand_prob, source_steps, vocabulary)
            # Data-validity guard: the training stream must come from the environment the evaluation
            # walks are generated from (stale datasets for an older layout fail this check).
            check = oracle_nll(oracle, [(stream_x[:max_steps], stream_a[:max_steps - 1])])
            write_json(output / f"level={level}" / f"seed={seed}" / "data_check.json",
                       dict(dataset=data["path"], sha256=data["sha256"], oracle_training_nll_bits=check,
                            tolerance_bits=ORACLE_TRAINING_TOLERANCE_BITS))
            if check > ORACLE_TRAINING_TOLERANCE_BITS:
                raise ValueError(f"Level {level} seed {seed}: training stream {data['path']} scores {check:.3f} bits "
                                 "under the current environment's oracle; it was generated from a different layout")
            for steps in args.steps:
                for name in args.arms:
                    arm, mono = ARM_CONFIGS[name]
                    config = dict(name=name, mono=mono, train=dict(
                        window=args.window, segment_length=args.segment_length, epochs=args.epochs,
                        learning_rate=rates.get(name, args.learning_rate), expert_nll_weight=args.expert_nll_weight))
                    case_dir = output / f"level={level}" / f"seed={seed}" / f"steps={steps}" / name
                    tasks.append((case_dir, level, seed, steps, arm, config, (stream_x, stream_a), capacity,
                                  len(vocabulary), indexed, gt, protocol, positions))
    # Longest cases first for better packing.
    tasks.sort(key=lambda t: (-t[3], t[4] not in ("product", "monolithic")))
    if args.workers == 1:
        rows = [run_case(*t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            rows = [f.result() for f in as_completed([executor.submit(run_case, *t) for t in tasks])]
    print(f"{sum(r is not None for r in rows)}/{len(rows)} cases completed under {output}", flush=True)


if __name__ == "__main__":
    main()
