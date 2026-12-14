"""Deep-CSCG Phase 13: four single-sensor experts (north, south, east, west) and a layer-wise trained output CSCG.

Per (level, seed, N):
  pretrain        Stage 1. Each sensory expert alone (a 2-symbol grad-CSCG: wall / open) minimises its own causal
                  next-sensor NLL on its sensor projection of the same N-step trajectory, from the logits the random
                  end-to-end arms use ([seed, e + 1]); established optimiser, TBPTT and 120-epoch budget. Checkpoints
                  are kept as trained (no selection).
Output-CSCG arms (Stage 2; composer next-observation NLL only; K = composer clones):
  nll_spre_k{K}   frozen pretrained experts                        (arms E: K = 23, F: K = 40)
  nll_sora_k{K}   frozen oracle experts (exact sensor dynamics)    (arms G, H)
  nll_srnd_k{K}   random experts, end to end                       (arms I, J)
  nll_sobs_k{K}   observation-only experts (uniform over the clones compatible with each sensor reading)  (arms K, L)
Optional (not in the default arm list):
  nll_srnd2_k{K}  random end to end, twice the epochs (optimisation-budget-matched control)
  nll_spreft_k{K} pretrained experts refined end to end from the start (Stage 3)
Monolith controls (same data, optimiser and budget):
  nll_mono_prod   monolith with at most the product's 712 transition parameters (13 clones)
  nll_mono_k{K}   monolith matched to the frozen-pretrained K stack's total parameters
Product arms A-D (no training) are evaluated from the pretrain checkpoints and oracle tensors by
analysis/deep_cscg_sensory_eval.py.

Composer capacity: K = 23 -> the Phase 12 23-clone allocation, one prototype per clone (23 prototypes);
K = 40 -> the established 40-clone allocation with the 23-prototype (half) rule. sigma^2 = 0.5.

PYTHONPATH=.:src .venv/bin/python scripts/run_deep_cscg_sensory_experiment.py --levels 23 --seeds 0 1 2 --steps 5000 \
    --source-steps 20000 --workers 8 --output results/diagnostics/deep_cscg_sensory_l23_v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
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
import run_deep_cscg_factor_experiment as fx  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_composer as cp  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_dynamics as dd  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_jepa as dj  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_sensory as ss  # noqa: E402
from mercury_runs.algorithms.cscg.prepare import map_to_indices, to_indices  # noqa: E402
from mercury_runs.application.evaluation_protocol import default_canonical_v4_protocol  # noqa: E402
from mercury_runs.application.evaluation_service import build_empirical_ground_truth, generate_and_cache_walks  # noqa: E402
from mercury_runs.infrastructure.paper_precision import (  # noqa: E402
    exact_cartesian_reference_positions, exact_valid_sensorimotor_transitions, infer_num_actions_from_valid_transitions,
)

LN2 = np.log(2.)
SIGMA2 = 0.5
CAPACITIES = {23: "full", 40: "half"}          # composer clones -> prototype rule (both give 23 prototypes)
VARIANTS = ("pre", "ora", "rnd", "obs")
OPTIONAL = ("rnd2", "preft")
ARMS = [f"nll_s{v}_k{k}" for v in VARIANTS for k in CAPACITIES] + ["nll_mono_prod"] + [f"nll_mono_k{k}" for k in CAPACITIES]
ALL_ARMS = ARMS + [f"nll_s{v}_k{k}" for v in OPTIONAL for k in CAPACITIES]
MONITOR_EVERY, MONITOR_WALKS, MONITOR_STEPS = 10, 2, 120


def composer_kwargs(K):
    clones = fx.ALLOCATIONS[K]
    return dict(clone_counts=list(clones), proto_counts=fx.prototype_allocation(clones, CAPACITIES[K]), sigma2=SIGMA2)


def parse(name):
    v, k = name[len("nll_s"):].split("_k")
    return v, int(k)


def grow_monolith(start, target, gt, n_actions=4):
    """Largest monolith with n_actions * K^2 <= target, grown from `start` toward the ground-truth class proportions
    (the Phase 12 rule)."""
    gt = np.asarray(gt, dtype=float); mono = np.asarray(start, dtype=int).copy()
    while n_actions * int(mono.sum() + 1) ** 2 <= target:
        mono[np.lexsort((-gt, -(gt / mono)))[0]] += 1
    return [int(c) for c in mono]


def monolith_controls(vocabulary, counts, capacity):
    out = {"nll_mono_prod": (grow_monolith(fx.ALLOCATIONS[9], 712, capacity["gt_clones"]), 712)}
    for K in CAPACITIES:
        target = ss.SensoryModel(vocabulary, 4, 0, counts, composer_kwargs(K)).parameter_counts()["total"]
        out[f"nll_mono_k{K}"] = (grow_monolith(fx.ALLOCATIONS[K], target, capacity["gt_clones"]), target)
    return out


def pretrain(case_dir, seed, steps, stream, vocabulary, counts, train):
    """Stage 1: each sensory expert alone on its own next-sensor NLL (a 2-symbol monolithic grad-CSCG)."""
    if (case_dir / "row.json").exists():
        return json.loads((case_dir / "row.json").read_text())
    case_dir.mkdir(parents=True, exist_ok=True)
    maps = ss.sensor_maps(vocabulary)
    x, a = stream[0][:steps], stream[1][:steps - 1]
    out, tensors = dict(seed=seed, steps=steps, environment_samples=int(steps), epochs=train["epochs"]), {}
    for e, name in enumerate(ss.SENSORS):
        m = dc.DeepCSCG("monolithic", 2, 4, seed, mono_clones=counts[e])
        with torch.no_grad():
            m.output.W.copy_(torch.as_tensor(dc.initial_logits([seed, e + 1], 4, int(sum(counts[e])))))
        hist = dc.train(m, maps[e][x], a, dc.TrainConfig(**train))
        tensors[f"{name}_W"] = m.output.W.detach().numpy()
        out.update({f"{name}_adam_steps": hist[-1]["adam_steps"], f"{name}_train_seconds": hist[-1]["train_seconds"],
                    f"{name}_train_nll_bits": hist[-1]["train_nll_bits"], f"{name}_clones": counts[e],
                    f"{name}_nll_curve": [h["train_nll_bits"] for h in hist]})
        runner.write_json(case_dir / f"history_{name}.json", hist)
    out["adam_steps"] = sum(out[f"{s}_adam_steps"] for s in ss.SENSORS)
    out["train_seconds"] = sum(out[f"{s}_train_seconds"] for s in ss.SENSORS)
    np.savez_compressed(case_dir / "pretrained.npz", **tensors)
    runner.write_json(case_dir / "row.json", out)
    print(f"pretrained seed={seed} N={steps}: " + " ".join(f"{s} {out[f'{s}_train_nll_bits']:.4f}" for s in ss.SENSORS), flush=True)
    return out


def monitor(model, walks):
    """Training-time diagnostics on a few held-out walks (no gradients reach the model): held-out composer NLL and
    evidence strength, to judge convergence of the output CSCG."""
    sub = [dict(x=w[0][:MONITOR_STEPS + 1], a=w[1][:MONITOR_STEPS]) for w in walks[:MONITOR_WALKS]]

    def callback(record):
        if record["epoch"] % MONITOR_EVERY and record["epoch"] != 1:
            return
        rs = [cp.composer_walk(model, w["x"], w["a"]) for w in sub]
        record["monitor_heldout_nll_bits"] = float(-np.concatenate([r["log_p"] for r in rs]).mean() / LN2)
        record.update({f"monitor_{k}": v for k, v in cp.evidence_diagnostics(model, sub).items()})
    return callback


def expert_logits(variant, pre_dir, ctx):
    if variant in ("pre", "preft"):
        P = np.load(pre_dir / "pretrained.npz")
        return [P[f"{s}_W"] for s in ss.SENSORS], json.loads((pre_dir / "row.json").read_text())
    if variant == "ora":
        return [ss.oracle_logits(T) for T in ctx["oracle"]], None
    return None, None


def run_case(case_dir, level, seed, steps, name, train, stream, ctx, walks, gt, protocol, pre_dir):
    if (case_dir / "row.json").exists():
        return json.loads((case_dir / "row.json").read_text())
    case_dir.mkdir(parents=True, exist_ok=True)
    try:
        torch.set_num_threads(1)
        if name.startswith("nll_mono"):
            clones, target = ctx["monos"][name]
            return fx.run_mono(case_dir, seed, steps, stream, clones, target, train, walks, gt, protocol, ctx["positions"],
                               len(ctx["vocabulary"]), arm=name)
        variant, K = parse(name)
        x, a = stream[0][:steps], stream[1][:steps - 1]
        logits, pre = expert_logits(variant, pre_dir, ctx)
        kw = composer_kwargs(K)
        model = ss.SensoryModel(ctx["vocabulary"], 4, seed, ctx["counts"], kw, fixed_experts=variant == "obs",
                                expert_logits=logits)
        if variant in ("pre", "ora"):
            model.set_frozen(True)
        epochs = train["epochs"] * (2 if variant == "rnd2" else 1)
        config = dj.JepaConfig(window=train["window"], segment_length=train["segment_length"], epochs=epochs,
                               learning_rate=train["learning_rate"])
        counts_p = model.parameter_counts()
        rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        history, _ = cp.train_composer(model, x, a, config, objective="nll", snapshot_every=MONITOR_EVERY,
                                       alignment=model.experts_trainable, callback=monitor(model, walks))
        rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        comp = model.composer
        started = time.perf_counter()
        rs = [cp.composer_walk(model, w[0], w[1]) for w in walks]
        infer = (time.perf_counter() - started) / sum(len(w[0]) for w in walks)
        composer_nll = float(-np.concatenate([r["log_p"] for r in rs]).mean() / LN2)
        ef = [r["expert_walk"] for r in rs]
        torch.save(comp.state_dict(), case_dir / "composer.pt")
        last = history[-1]
        pre_steps = pre["adam_steps"] if pre else 0; pre_sec = pre["train_seconds"] if pre else 0.
        scale = 1 if sys.platform == "darwin" else 1024
        row = dict(level=level, seed=seed, steps=steps, arm=name, variant=variant, composer_clones=int(comp.K),
                   prototype_count=int(comp.P), composer_kwargs=kw, counts=ctx["counts"], nll_bits=composer_nll,
                   composer_nll_bits=composer_nll,
                   product_unrestricted_nll_bits=float(-np.concatenate([f["unrestricted_log_p"] for f in ef]).mean() / LN2),
                   product_compatible_nll_bits=float(-np.concatenate([f["compatible_log_p"] for f in ef]).mean() / LN2),
                   parameters=counts_p["total"], trainable_parameters=counts_p["trainable"],
                   frozen_parameters=counts_p["frozen"], **{f"parameters_{k}": v for k, v in counts_p.items()},
                   environment_samples=int(steps), pretrain_adam_steps=pre_steps, pretrain_seconds=pre_sec,
                   composer_adam_steps=last["adam_steps"], train_seconds=last["train_seconds"],
                   total_seconds=last["train_seconds"] + pre_sec, adam_steps=last["adam_steps"], epochs=epochs,
                   learning_rate=config.learning_rate, window=config.window, fixed_experts=variant == "obs",
                   frozen=variant in ("pre", "ora"), inference_ms_per_step=1e3 * infer,
                   process_peak_rss_mb=rss1 / scale / 2 ** 20, rss_increase_during_training_mb=(rss1 - rss0) / scale / 2 ** 20,
                   nll_curve=[h["train_nll_bits"] for h in history],
                   monitor_curve=[(h["epoch"], h["monitor_heldout_nll_bits"]) for h in history if "monitor_heldout_nll_bits" in h],
                   **{k: v for k, v in last.items() if (k.startswith("train_") and k != "train_seconds") or k.startswith("grad_")
                      or k.startswith("prototype_")},
                   final_composer_utilisation=last["composer_utilisation"])
        runner.write_json(case_dir / "history.json", history)
        np.savez_compressed(case_dir / "tensors.npz", composer=comp.log_T().exp().detach().numpy(),
                            **{f"{s}_W": e.W.detach().numpy() for s, e in zip(ss.SENSORS, model.experts)})
        runner.write_json(case_dir / "row.json", row)
        print(f"done seed={seed} {name} composer_nll={composer_nll:.4f} product_u={row['product_unrestricted_nll_bits']:.4f} "
              f"product_c={row['product_compatible_nll_bits']:.4f} util={last['composer_utilisation']:.2f} "
              f"train={last['train_seconds']:.0f}s", flush=True)
        return row
    except Exception as error:
        runner.write_json(case_dir / "failure.json", dict(error=repr(error), traceback=traceback.format_exc()))
        print(f"FAILED {case_dir}: {error!r}", flush=True)
        return None


def level_context(level, args, output):
    sensor, sensor_range = runner.level_sensor(level)
    protocol = default_canonical_v4_protocol(
        level=level, sensor=sensor, sensor_range=sensor_range, rand_prob=args.rand_prob,
        evaluation_seed=args.evaluation_seed, number_of_walks=args.walks, walk_length=args.walk_length,
        valid_trajectories_only=False, edge_thresholds=[1e-6])
    protocol.decoder = "causal_filter_argmax_top_layer"
    walks = generate_and_cache_walks(study_root=output, protocol=protocol, level=level)
    gt = build_empirical_ground_truth(
        walk_data=walks, n_true=len(exact_cartesian_reference_positions(level)),
        n_actions=infer_num_actions_from_valid_transitions(exact_valid_sensorimotor_transitions(level_index=level)), level=level)
    positions, raw = runner.cell_observations(level)
    cell_obs, vocabulary = to_indices(raw)
    capacity = dc.capacity_table(cell_obs, positions, len(vocabulary), 4)
    maps = ss.sensor_maps(vocabulary)
    counts = ss.sensor_clone_counts(positions, cell_obs, maps)
    T_cell = dd.cell_transitions(positions, dd.infer_displacements(np.asarray(gt["T_GT"]), positions))
    oracle, _ = ss.sensor_oracle_tensors(T_cell, positions, cell_obs, maps)
    indexed = []
    for x, incoming, truth, gt_actions in zip(walks["filtered_obs_per_walk"], walks["filtered_actions_per_walk"],
                                              walks["gt_exact_per_walk"], walks["gt_action_per_walk"]):
        inc = np.argmax(np.asarray(incoming), axis=1)
        indexed.append((map_to_indices(vocabulary, np.asarray(x)), inc[1:], np.asarray(truth), gt_actions))
    if len(fx.ALLOCATIONS[9]) != len(vocabulary):
        raise ValueError("Phase 12 allocations are defined for a 9-class vocabulary")
    ctx = dict(positions=positions, cell_obs=cell_obs, vocabulary=vocabulary, capacity=capacity, counts=counts,
               oracle=oracle, T_cell=T_cell)
    ctx["monos"] = monolith_controls(vocabulary, counts, capacity)
    print(f"level {level}: sensor clones {dict(zip(ss.SENSORS, counts))}; product states "
          f"{int(np.prod([sum(c) for c in counts]))}; monoliths " +
          ", ".join(f"{k}: {sum(v[0])} clones (target {v[1]})" for k, v in ctx["monos"].items()), flush=True)
    return ctx, indexed, gt, protocol


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--levels", nargs="+", type=int, default=[22])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--steps", nargs="+", type=int, default=[2000])
    p.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=ARMS)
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
    p.add_argument("--pretrained-from", type=Path, help="study whose pretrain checkpoints are linked instead of retrained")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    train = dict(window=args.window, segment_length=args.segment_length, epochs=args.epochs, learning_rate=args.learning_rate)
    implementation = {n: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for n, f in dict(
        sensory="src/mercury_runs/algorithms/cscg/deep_cscg_sensory.py", composer="src/mercury_runs/algorithms/cscg/deep_cscg_composer.py",
        runner="scripts/run_deep_cscg_sensory_experiment.py").items()}
    manifest_path = output / "experiment.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest = dict(levels=args.levels, seeds=args.seeds, steps=args.steps, arms=sorted(set(old.get("arms", [])) | set(args.arms)),
                    **train, pretrain_epochs=args.pretrain_epochs or args.epochs, rand_prob=args.rand_prob,
                    eval_rand_prob=args.rand_prob, source_steps=args.source_steps, walks=args.walks,
                    walk_length=args.walk_length, evaluation_seed=args.evaluation_seed, sigma2=SIGMA2,
                    implementation=implementation, objective="composer causal next-observation NLL only",
                    composer={K: composer_kwargs(K) for K in CAPACITIES},
                    pretrained_from=str(args.pretrained_from) if args.pretrained_from else None)
    runner.write_json(manifest_path, manifest)
    tasks, pre_tasks = [], []
    for level in args.levels:
        ctx, walks, gt, protocol = level_context(level, args, output)
        oracle = runner.oracle_model(gt, ctx["cell_obs"], len(ctx["vocabulary"]))
        source_steps = args.source_steps or max(2000, max(args.steps))
        for seed in args.seeds:
            sx, sa, _ = runner.training_stream(level, seed, args.rand_prob, source_steps, ctx["vocabulary"])
            check = runner.oracle_nll(oracle, [(sx[:max(args.steps)], sa[:max(args.steps) - 1])])
            if check > runner.ORACLE_TRAINING_TOLERANCE_BITS:
                raise ValueError(f"Level {level} seed {seed}: training stream fails the oracle data guard ({check:.3f} bits)")
            for steps in args.steps:
                base = output / f"level={level}" / f"seed={seed}" / f"steps={steps}"
                if args.pretrained_from and not (base / "pretrain").exists():
                    source = (args.pretrained_from / f"level={level}" / f"seed={seed}" / f"steps={steps}" / "pretrain").resolve()
                    base.mkdir(parents=True, exist_ok=True); (base / "pretrain").symlink_to(source, target_is_directory=True)
                pre_tasks.append((base / "pretrain", seed, steps, (sx, sa), ctx["vocabulary"], ctx["counts"],
                                  dict(train, epochs=args.pretrain_epochs or args.epochs)))
                for name in args.arms:
                    tasks.append((base / name, level, seed, steps, name, train, (sx, sa), ctx, walks, gt, protocol, base / "pretrain"))
    # Stage 1 first (every pretrained arm reads its checkpoint), then Stage 2.
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        [f.result() for f in as_completed([ex.submit(pretrain, *t) for t in pre_tasks])]
    tasks.sort(key=lambda t: ("rnd" in t[4], t[4].startswith("nll_mono")), reverse=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = [f.result() for f in as_completed([ex.submit(run_case, *t) for t in tasks])]
    print(f"{sum(r is not None for r in rows)}/{len(rows)} cases completed under {output}", flush=True)


if __name__ == "__main__":
    main()
