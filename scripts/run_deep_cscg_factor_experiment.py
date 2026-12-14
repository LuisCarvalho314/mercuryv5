"""Deep-CSCG diagnostic: CSCG composer over factorised row / column experts (pretrained, oracle, random).

Per (level, seed, N):
  pretrain       row expert (N/S channel) and column expert (E/W channel), each a grad-CSCG trained alone with the
                 established causal next-observation NLL on the same N-step trajectory projected onto its channel,
                 initialised with the logits the random-expert arms use ([seed, 1], [seed, 2]).
Composer arms (objective: composer next-observation NLL only), each with input {cat = concatenation, prod = Cartesian
product}; composer capacity / allocation / sigma^2 / initialisation identical across arms:
  nll_fA_*    random factorised experts, end to end (direct control for pretraining)
  nll_fA2_*   random factorised experts, end to end, twice the epochs (optimisation-budget-matched control:
              pretraining steps + composer steps)
  nll_fB_*    pretrained experts, frozen
  nll_fC_*    pretrained experts, end to end from the start
  nll_fD_*    pretrained experts, frozen for the first half of the epochs, then unfrozen (predefined)
  nll_fE_*    oracle row / column experts (exact factor dynamics, causal filtering from observations), frozen
  nll_fF_*    observation-only experts (uniform over each channel class), same input dimensionality
  nll_mono_fm monolith parameter-matched to the factor composer (concatenation, total parameters: experts, composer
              transitions and prototypes, frozen included)
  nll_mono_k  monolith with the composer's own clone allocation (underallocated monolith; Phase 12)

Composer capacity (Phase 12, --composer-clones K ...): the composer uses the fixed per-class allocation ALLOCATIONS[K]
(observation vocabulary order; K = 40 is the established ground-truth allocation) and P_o = 1 if K_o = 1 else
max(2, ceil(K_o / 2)) prototypes per class (identical to ceil(K_o / 2) at K = 40); cases go under composer=K/.
Without --composer-clones the layout and allocation are the Phase 10 ones.

PYTHONPATH=.:src .venv/bin/python scripts/run_deep_cscg_factor_experiment.py --levels 23 --seeds 0 1 2 --steps 5000 \
    --learning-rate 0.01 --rand-prob 0.8 --source-steps 20000 --output results/diagnostics/deep_cscg_factor_l23_v1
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
from mercury_runs.algorithms.cscg import deep_cscg_dynamics as dd  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_factor as fc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_jepa as dj  # noqa: E402
from mercury_runs.algorithms.cscg.prepare import map_to_indices, to_indices  # noqa: E402
from mercury_runs.application.evaluation_protocol import default_canonical_v4_protocol  # noqa: E402
from mercury_runs.application.evaluation_service import build_empirical_ground_truth, generate_and_cache_walks  # noqa: E402
from mercury_runs.infrastructure.paper_precision import (  # noqa: E402
    exact_cartesian_reference_positions, exact_valid_sensorimotor_transitions, infer_num_actions_from_valid_transitions,
)

LN2 = np.log(2.)
SIGMA2 = 0.5
VARIANTS = ("A", "A2", "B", "C", "D", "E", "F")
INPUTS = {"cat": "gaussian_obs", "prod": "gaussian_obs_prod"}
ARMS = [f"nll_f{v}_{i}" for v in VARIANTS for i in INPUTS] + ["nll_mono_fm", "nll_mono_k"]
SNAPSHOT_EVERY = 10
MONITOR_WALKS, MONITOR_STEPS = 2, 80
# Phase 12 composer allocations over the level-23 vocabulary order (fixed before training; symmetric boundaries)
ALLOCATIONS = {9: [1, 1, 1, 1, 1, 1, 1, 1, 1], 16: [1, 1, 2, 1, 2, 1, 2, 2, 4], 23: [1, 1, 3, 1, 2, 1, 3, 2, 9],
               30: [1, 1, 4, 1, 2, 1, 4, 2, 14], 40: [1, 1, 6, 1, 3, 1, 6, 3, 18]}


def parse(name):
    v, i = name[len("nll_f"):].split("_")
    return v, i


def prototype_allocation(clones, rule="half"):
    """'half' (Phase 12 default): P_o = 1 if K_o = 1, else max(2, ceil(K_o / 2)) (multi-clone classes keep several
    prototypes, so the anchored continuous evidence does not cancel); 'full' (sensitivity control): one prototype
    per clone. Classes without clones get none."""
    if rule == "full":
        return [int(c) for c in clones]
    if rule != "half":
        raise ValueError("prototype rule must be 'half' or 'full'")
    return [0 if k == 0 else 1 if k == 1 else max(2, int(np.ceil(k / 2))) for k in (int(c) for c in clones)]


def composer_clones(capacity):
    return [int(c) for c in capacity.get("composer_clones", capacity["gt_clones"])]


def composer_kwargs(capacity, kind):
    clones = composer_clones(capacity)
    return dict(clone_counts=clones, proto_counts=prototype_allocation(clones, capacity.get("prototype_rule", "half")),
                sigma2=SIGMA2)


def matched_mono_clones(vocabulary, counts, capacity, n_actions=4):
    """Monolith whose transition parameters do not exceed the factor architecture's total (experts + composer
    transitions + prototypes): grow the composer allocation, adding clones where the ground-truth allocation is
    least covered."""
    target = fc.FactorComposerModel(vocabulary, n_actions, 0, counts, "gaussian_obs",
                                    **composer_kwargs(capacity, "gaussian_obs")).parameter_counts()["total"]
    gt = np.asarray(capacity["gt_clones"], dtype=float); mono = np.asarray(composer_clones(capacity), dtype=int).copy()
    while n_actions * int(mono.sum() + 1) ** 2 <= target:
        mono[np.lexsort((-gt, -(gt / mono)))[0]] += 1
    return [int(c) for c in mono], int(target)


def monitor(model, walks, every):
    """Training-time diagnostics on a few held-out walks (diagnostic only: no gradients reach the model)."""
    sub = [dict(x=w[0][:MONITOR_STEPS + 1], a=w[1][:MONITOR_STEPS]) for w in walks[:MONITOR_WALKS]]

    def callback(record):
        if record["epoch"] % every and record["epoch"] != 1:
            return
        record.update({f"monitor_{k}": v for k, v in cp.evidence_diagnostics(model, sub).items()})
        if model.experts_trainable:
            dep, norm = cp.trained_dependence(model, sub, steps=MONITOR_STEPS, objective="nll")
            record["monitor_contextual_dependence"], record["monitor_contextual_gradient_norm"] = dep, norm
    return callback


def initial_emission(model, walks):
    """Continuous-emission statistics of the untrained composer (effective evidence strength per capacity)."""
    sub = [dict(x=w[0], a=w[1]) for w in walks[:MONITOR_WALKS]]
    with torch.no_grad():
        out = dict(cp.prototype_statistics(model.composer))
    out.update(cp.evidence_diagnostics(model, sub))
    return out


def pretrain(case_dir, seed, steps, stream, vocabulary, counts, train):
    """Each expert alone: NLL on its channel projection of the same trajectory (a 3-symbol monolithic CSCG)."""
    if (case_dir / "row.json").exists():
        return json.loads((case_dir / "row.json").read_text())
    case_dir.mkdir(parents=True, exist_ok=True)
    chan = fc.channel_maps(vocabulary)
    x, a = stream[0][:steps], stream[1][:steps - 1]
    out, tensors = dict(seed=seed, steps=steps, environment_samples=int(steps)), {}
    for k, name in enumerate(fc.CHANNELS):
        m = dc.DeepCSCG("monolithic", 3, 4, seed, mono_clones=counts[k])
        with torch.no_grad():
            m.output.W.copy_(torch.as_tensor(dc.initial_logits([seed, k + 1], 4, int(sum(counts[k])))))
        hist = dc.train(m, chan[k][x], a, dc.TrainConfig(**train))
        tensors[f"{name}_W"] = m.output.W.detach().numpy()
        out.update({f"{name}_adam_steps": hist[-1]["adam_steps"], f"{name}_train_seconds": hist[-1]["train_seconds"],
                    f"{name}_train_nll_bits": hist[-1]["train_nll_bits"], f"{name}_clones": counts[k]})
        runner.write_json(case_dir / f"history_{name}.json", hist)
    np.savez_compressed(case_dir / "pretrained.npz", **tensors)
    runner.write_json(case_dir / "row.json", out)
    print(f"pretrained seed={seed} N={steps}: row NLL {out['row_train_nll_bits']:.4f} col NLL {out['col_train_nll_bits']:.4f}", flush=True)
    return out


def run_mono(case_dir, seed, steps, stream, clones, target, train, walks, gt, protocol, positions, n_obs, arm="nll_mono_fm"):
    x, a = stream[0][:steps], stream[1][:steps - 1]
    model = dc.DeepCSCG("monolithic", n_obs, 4, seed, mono_clones=clones)
    hist = dc.train(model, x, a, dc.TrainConfig(**train))
    row, tensors, spatial = runner.evaluate(model, walks, gt, protocol, positions)
    row.update(seed=seed, steps=steps, arm=arm, architecture="monolithic", objective="nll", mono_clones=clones,
               factor_matched_target=target, parameters=model.parameter_count(), trainable_parameters=model.parameter_count(),
               train_seconds=hist[-1]["train_seconds"], adam_steps=hist[-1]["adam_steps"],
               train_nll_bits=hist[-1]["train_nll_bits"])
    runner.write_json(case_dir / "history.json", hist)
    np.savez_compressed(case_dir / "tensors.npz", output=tensors["output"], mono_clones=np.asarray(clones))
    runner.write_json(case_dir / "row.json", row)
    print(f"done seed={seed} {arm} nll={row['nll_bits']:.4f} clones={sum(clones)}", flush=True)
    return row


def run_case(case_dir, level, seed, steps, name, train, stream, capacity, vocabulary, counts, walks, gt, protocol,
             positions, T_cell, pre_dir, mono):
    if (case_dir / "row.json").exists():
        return json.loads((case_dir / "row.json").read_text())
    case_dir.mkdir(parents=True, exist_ok=True)
    try:
        if name == "nll_mono_fm":
            return run_mono(case_dir, seed, steps, stream, *mono, train, walks, gt, protocol, positions, len(vocabulary))
        if name == "nll_mono_k":
            return run_mono(case_dir, seed, steps, stream, composer_clones(capacity), None, train, walks, gt, protocol,
                            positions, len(vocabulary), arm=name)
        variant, inp = parse(name)
        kind = INPUTS[inp]
        x, a = stream[0][:steps], stream[1][:steps - 1]
        logits, pre = None, None
        if variant in ("B", "C", "D"):
            pre = json.loads((pre_dir / "row.json").read_text())
            P = np.load(pre_dir / "pretrained.npz"); logits = [P["row_W"], P["col_W"]]
        elif variant == "E":
            logits = [np.log(np.clip(T, 0, None)).clip(min=-1e10) for T in fc.oracle_tensors(T_cell, positions)]
        model = fc.FactorComposerModel(vocabulary, 4, seed, counts, kind, fixed_experts=variant == "F", expert_logits=logits,
                                       **composer_kwargs(capacity, kind))
        if variant in ("B", "D", "E"):
            model.set_frozen(True)
        epochs = train["epochs"] * (2 if variant == "A2" else 1)
        config = dj.JepaConfig(window=train["window"], segment_length=train["segment_length"], epochs=epochs,
                               learning_rate=train["learning_rate"])
        counts_p = model.parameter_counts()
        emission0 = initial_emission(model, walks)
        history, _ = cp.train_composer(model, x, a, config, objective="nll",
                                       unfreeze_epoch=epochs // 2 if variant == "D" else None,
                                       snapshot_every=SNAPSHOT_EVERY, alignment=variant in ("A", "A2", "C", "D"),
                                       callback=monitor(model, walks, SNAPSHOT_EVERY))
        comp = model.composer
        walk_dicts = [dict(x=w[0], a=w[1]) for w in walks]
        rs = [cp.composer_walk(model, w["x"], w["a"]) for w in walk_dicts]
        composer_nll = float(-np.concatenate([r["log_p"] for r in rs]).mean() / LN2)
        joint_nll = float(-np.concatenate([r["expert_walk"]["joint_log_p"] for r in rs]).mean() / LN2)
        dep, dep_norm = cp.trained_dependence(model, walk_dicts, objective="nll")
        torch.save(comp.state_dict(), case_dir / "composer.pt")
        last = history[-1]
        row = dict(level=level, seed=seed, steps=steps, arm=name, variant=variant, input=inp, composer_kind=kind,
                   composer_kwargs=composer_kwargs(capacity, kind), composer_clones=int(comp.K), counts=counts,
                   initial_emission=emission0, nll_bits=composer_nll,
                   composer_nll_bits=composer_nll, expert_joint_nll_bits=joint_nll,
                   contextual_dependence=dep, contextual_gradient_norm=dep_norm,
                   parameters=counts_p["total"], trainable_parameters=counts_p["trainable"],
                   frozen_parameters=counts_p["frozen"], **{f"parameters_{k}": v for k, v in counts_p.items()},
                   environment_samples=int(steps), pretrain_environment_samples=0,
                   pretrain_adam_steps=(pre["row_adam_steps"] + pre["col_adam_steps"]) if pre else 0,
                   pretrain_seconds=(pre["row_train_seconds"] + pre["col_train_seconds"]) if pre else 0.,
                   composer_adam_steps=last["adam_steps"], train_seconds=last["train_seconds"],
                   total_seconds=last["train_seconds"] + ((pre["row_train_seconds"] + pre["col_train_seconds"]) if pre else 0.),
                   adam_steps=last["adam_steps"], epochs=epochs, learning_rate=config.learning_rate, window=config.window,
                   fixed_experts=variant == "F", frozen_initially=variant in ("B", "D", "E"),
                   unfreeze_epoch=epochs // 2 if variant == "D" else None,
                   **{k: v for k, v in last.items() if (k.startswith("train_") and k != "train_seconds") or k.startswith("grad_")
                      or k.startswith("prototype_")},
                   final_composer_utilisation=last["composer_utilisation"])
        runner.write_json(case_dir / "history.json", history)
        np.savez_compressed(case_dir / "tensors.npz", expert1=model.experts[0].log_T().exp().detach().numpy(),
                            expert2=model.experts[1].log_T().exp().detach().numpy(),
                            composer=comp.log_T().exp().detach().numpy(),
                            expert1_W=model.experts[0].W.detach().numpy(), expert2_W=model.experts[1].W.detach().numpy())
        runner.write_json(case_dir / "row.json", row)
        print(f"done {case_dir.relative_to(case_dir.parents[3])} composer_nll={composer_nll:.4f} joint_nll={joint_nll:.4f} "
              f"util={last['composer_utilisation']:.2f} dep={dep:.3g} train={last['train_seconds']:.0f}s", flush=True)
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
    p.add_argument("--pretrain-epochs", type=int, help="expert pretraining epochs (default: --epochs)")
    p.add_argument("--window", type=int, default=40)
    p.add_argument("--segment-length", type=int, default=500)
    p.add_argument("--learning-rate", type=float, default=0.01)
    p.add_argument("--rand-prob", type=float, default=.8)
    p.add_argument("--source-steps", type=int)
    p.add_argument("--walks", type=int, default=10)
    p.add_argument("--walk-length", type=int, default=500)
    p.add_argument("--evaluation-seed", type=int, default=10000)
    p.add_argument("--composer-clones", nargs="+", type=int, choices=sorted(ALLOCATIONS),
                   help="Phase 12 composer capacities (cases under composer=K/); default: Phase 10 layout")
    p.add_argument("--prototype-rule", choices=("half", "full"), default="half",
                   help="Phase 12 prototype allocation (full = one prototype per clone; sensitivity control)")
    p.add_argument("--pretrained-from", type=Path,
                   help="study whose level=*/seed=*/steps=*/pretrain checkpoints are linked instead of retrained")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    train = dict(window=args.window, segment_length=args.segment_length, epochs=args.epochs, learning_rate=args.learning_rate)
    implementation = {n: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for n, f in dict(
        factor="src/mercury_runs/algorithms/cscg/deep_cscg_factor.py", composer="src/mercury_runs/algorithms/cscg/deep_cscg_composer.py",
        runner="scripts/run_deep_cscg_factor_experiment.py").items()}
    manifest = dict(levels=args.levels, seeds=args.seeds, steps=args.steps, arms=args.arms, **train,
                    pretrain_epochs=args.pretrain_epochs or args.epochs, rand_prob=args.rand_prob,
                    eval_rand_prob=args.rand_prob, source_steps=args.source_steps, walks=args.walks,
                    walk_length=args.walk_length, evaluation_seed=args.evaluation_seed, sigma2=SIGMA2,
                    implementation=implementation, objective="composer causal next-observation NLL only",
                    composer_clones=args.composer_clones,
                    allocations={k: ALLOCATIONS[k] for k in args.composer_clones or []},
                    prototypes={k: prototype_allocation(ALLOCATIONS[k], args.prototype_rule) for k in args.composer_clones or []},
                    prototype_rule=args.prototype_rule,
                    pretrained_from=str(args.pretrained_from) if args.pretrained_from else None)
    runner.write_json(output / "experiment.json", manifest)
    tasks = []
    for level in args.levels:
        sensor, sensor_range = runner.level_sensor(level)
        protocol = default_canonical_v4_protocol(
            level=level, sensor=sensor, sensor_range=sensor_range, rand_prob=args.rand_prob,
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
        chan = fc.channel_maps(vocabulary)
        counts = fc.channel_clone_counts(positions, cell_obs, chan)
        T_cell = dd.cell_transitions(positions, dd.infer_displacements(np.asarray(gt["T_GT"]), positions))
        indexed = []
        for x, incoming, truth, gt_actions in zip(walks["filtered_obs_per_walk"], walks["filtered_actions_per_walk"],
                                                  walks["gt_exact_per_walk"], walks["gt_action_per_walk"]):
            inc = np.argmax(np.asarray(incoming), axis=1)
            indexed.append((map_to_indices(vocabulary, np.asarray(x)), inc[1:], np.asarray(truth), gt_actions))
        variants = [(None, capacity)] if not args.composer_clones else [
            (k, dict(capacity, composer_clones=ALLOCATIONS[k], prototype_rule=args.prototype_rule)) for k in args.composer_clones]
        if args.composer_clones and len(ALLOCATIONS[9]) != len(vocabulary):
            raise ValueError("Phase 12 allocations are defined for the 9-class level-23 vocabulary")
        monos = {}
        for k, cap in variants:
            monos[k] = matched_mono_clones(vocabulary, counts, cap)
            print(f"level {level}: expert clones row {counts[0]} col {counts[1]}; composer clones {composer_clones(cap)} "
                  f"prototypes {prototype_allocation(composer_clones(cap))}; factor-matched monolith {monos[k][0]} "
                  f"(sum {sum(monos[k][0])}, target {monos[k][1]} parameters)", flush=True)
        oracle = runner.oracle_model(gt, cell_obs, len(vocabulary))
        source_steps = args.source_steps or max(2000, max(args.steps))
        for seed in args.seeds:
            sx, sa, _ = runner.training_stream(level, seed, args.rand_prob, source_steps, vocabulary)
            check = runner.oracle_nll(oracle, [(sx[:max(args.steps)], sa[:max(args.steps) - 1])])
            if check > runner.ORACLE_TRAINING_TOLERANCE_BITS:
                raise ValueError(f"Level {level} seed {seed}: training stream fails the oracle data guard ({check:.3f} bits)")
            for steps in args.steps:
                base = output / f"level={level}" / f"seed={seed}" / f"steps={steps}"
                if args.pretrained_from and not (base / "pretrain").exists():
                    source = (args.pretrained_from / f"level={level}" / f"seed={seed}" / f"steps={steps}" / "pretrain").resolve()
                    if not (source / "pretrained.npz").exists():
                        raise FileNotFoundError(f"no pretrained checkpoint at {source}")
                    base.mkdir(parents=True, exist_ok=True); (base / "pretrain").symlink_to(source, target_is_directory=True)
                pretrain(base / "pretrain", seed, steps, (sx, sa), vocabulary, counts,
                         dict(train, epochs=args.pretrain_epochs or args.epochs))
                for k, cap in variants:
                    sub = base if k is None else base / f"composer={k}"
                    for name in args.arms:
                        if name == "nll_mono_k" and k is None:
                            continue
                        tasks.append((sub / name, level, seed, steps, name, train, (sx, sa), cap, vocabulary, counts,
                                      indexed, gt, protocol, positions, T_cell, base / "pretrain", monos[k]))
    tasks.sort(key=lambda t: (t[4].startswith("nll_fA2"), t[4].startswith("nll_fA"), t[2]), reverse=True)
    if args.workers == 1:
        rows = [run_case(*t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            rows = [f.result() for f in as_completed([ex.submit(run_case, *t) for t in tasks])]
    print(f"{sum(r is not None for r in rows)}/{len(rows)} cases completed under {output}", flush=True)


if __name__ == "__main__":
    main()
