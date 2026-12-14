"""Evaluate the factorised row / column expert study (run_deep_cscg_factor_experiment.py).

Representations per case: expert1 (row), expert2 (column), joint (Kronecker product of the experts: beliefs
b_row (x) b_col, tensors T_row^a (x) T_col^a), composer (+ lesioned composer beliefs), all on the established
canonical protocol (physical cells) and the 17 abstraction references (alignment fitted on calibration walks,
seed 20000, frozen). Cases: 'pretrain' (pretrained experts, no composer), 'oracle' (exact factor experts, no
composer), every composer arm, and the factor-matched monolith.

Phase 12 (--composer-clones K ...): cases under composer=K/ (reduced composer allocations; each case is rebuilt
with its own recorded composer_kwargs), monoliths nll_mono_k (composer allocation) and nll_mono_fm (matched to
the whole factor architecture). Added per composer case: the distributed representation (outer product of the
row, column and composer filtered beliefs -- a diagnostic soft assignment, no transition tensor), a common
calibration-fitted decoder (seed 20000 walks) applied to the expert joint, the composer and the distributed
representation, inference time, the initial emission statistics and training-time monitors.

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_factor_eval.py --run results/diagnostics/deep_cscg_factor_l23_v1 \
    --steps 5000 --seeds 0 1 2 --workers 8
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
import run_deep_cscg_experiment as runner  # noqa: E402
import run_deep_cscg_factor_experiment as fx  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_abstractions as da  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_composer as cp  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_dynamics as dd  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_factor as fc  # noqa: E402
from mercury_runs.algorithms.cscg.prepare import to_indices  # noqa: E402
from mercury_runs.algorithms.cscg.torch_gradient import NEG_INF  # noqa: E402

LN2 = np.log(2.)
HORIZONS = (1, 2, 4, 8)
EXPERT_REF = ("row", "col")


def build(case, row, ctx, expert_W=None):
    kind = row.get("composer_kind", "gaussian_obs")
    kwargs = row.get("composer_kwargs") or fx.composer_kwargs(ctx["capacity"], kind)
    m = fc.FactorComposerModel(ctx["vocabulary"], 4, row["seed"], ctx["counts"], kind, fixed_experts=row.get("fixed_experts", False),
                               expert_logits=expert_W, **kwargs)
    if (case / "composer.pt").exists():
        m.composer.load_state_dict(torch.load(case / "composer.pt"))
    return m


def identification(T, tb, cb, ctx):
    td = [b.argmax(1) for b in tb]; cd = [b.argmax(1) for b in cb]
    b_flat = np.concatenate(tb)
    entry = dict(scores={}, info={})
    for a in ctx["library"]:
        h = runner.conditional_entropy(a.labels[ctx["pos_test"]], ctx["x_test"])
        entry["info"][a.name] = runner.fraction(runner.conditional_mi(b_flat, a.labels[ctx["pos_test"]], ctx["x_test"]), h)
        s, _ = da.evaluate_against(T, a.labels, ctx["refs"][a.name]["uniform"]["P"], cd, ctx["cpos"], ctx["cinc"], td,
                                   ctx["tpos"], ctx["tinc"])
        entry["scores"][a.name] = s
    entry["best"], _ = da.identify(entry["scores"], ctx["null"], entry["info"], ctx["library"])
    return entry


def expert_metrics(k, T, tb, cb, chan_lp, ctx, out, prefix):
    """Expert k (0 row, 1 column) against its intended abstraction, plus identification over the library."""
    name = EXPERT_REF[k]
    lab = ctx["labels"][name]
    td = [b.argmax(1) for b in tb]; cd = [b.argmax(1) for b in cb]
    s, _ = da.evaluate_against(T, lab, ctx["refs"][name]["uniform"]["P"], cd, ctx["cpos"], ctx["cinc"], td, ctx["tpos"], ctx["tinc"])
    out.update({f"{prefix}_{name}_{m}": v for m, v in s.items()})
    orth = [a for a in range(4) if ctx["disp"][a][k] == 0]            # actions that should leave this coordinate fixed
    out[f"{prefix}_orthogonal_stay"] = float(np.mean([s["preserve_probability"][a] for a in orth]))
    b = np.concatenate(tb); chan = ctx["chan"][k][ctx["x_test"]]
    lt = lab[ctx["pos_test"]]
    out[f"{prefix}_{name}_info_given_channel"] = runner.fraction(runner.conditional_mi(b, lt, chan), runner.conditional_entropy(lt, chan))
    out[f"{prefix}_cell_info_frac"] = runner.fraction(runner.conditional_mi(b, ctx["pos_test"], ctx["x_test"]), ctx["h_cell"])
    occ = b.sum(0); clone_obs = np.repeat(np.arange(3), ctx["counts"][k])
    out[f"{prefix}_utilisation"] = cp.within_class_utilisation(clone_obs, occ)
    out[f"{prefix}_occupied"] = int(len(np.unique(b.argmax(1)))); out[f"{prefix}_states"] = int(T.shape[1])
    if chan_lp is not None:
        out[f"{prefix}_channel_nll_bits"] = float(-np.concatenate(chan_lp).mean() / LN2)
    hard = dyn.canonical_hard_map(td, [lab[p] for p in ctx["tpos"]], T.shape[1], int(lab.max()) + 1)
    for h in HORIZONS:
        idx = dyn.starts(ctx["test"], h)
        b0 = np.stack([tb[i][t] for i, t in idx]); acts = np.stack([ctx["test"][i]["a"][t:t + h] for i, t in idx])
        truth = np.array([lab[ctx["test"][i]["pos"][t + h]] for i, t in idx])
        pr = dyn.open_loop(b0, acts, T, h) @ hard
        out[f"{prefix}_open{h}_{name}_accuracy"] = float(((pr.argmax(1) == truth) & (pr.sum(1) > 0)).mean())
    out[f"{prefix}_best"] = identification(T, tb, cb, ctx)["best"]


def rep_metrics(name, T, tb, cb, ctx, out, abstractions):
    td = [b.argmax(1) for b in tb]; cd = [b.argmax(1) for b in cb]
    m, _ = dyn.cell_metrics(T, tb, td, cb, cd, ctx["test"], ctx["cal"], ctx["gt"], ctx["protocol"], ctx["T_cell"],
                            ctx["n_cells"], f"{name}_analytical_")
    out.update({k: v for k, v in m.items() if not isinstance(v, (list, dict))})
    b = np.concatenate(tb)
    out[f"{name}_cell_info_frac"] = runner.fraction(runner.conditional_mi(b, ctx["pos_test"], ctx["x_test"]), ctx["h_cell"])
    hard = dyn.canonical_hard_map(td, ctx["tpos"], T.shape[1], ctx["n_cells"])
    pos = dyn.position_scores(b @ hard, ctx["pos_test"], ctx["positions"])
    out.update({f"{name}_filtered_{k}": v for k, v in pos.items()})
    for h in HORIZONS:
        idx = dyn.starts(ctx["test"], h)
        b0 = np.stack([tb[i][t] for i, t in idx]); acts = np.stack([ctx["test"][i]["a"][t:t + h] for i, t in idx])
        true_pos = np.array([ctx["test"][i]["pos"][t + h] for i, t in idx])
        sc = dyn.position_scores(dyn.open_loop(b0, acts, T, h) @ hard, true_pos, ctx["positions"])
        out.update({f"open{h}_{name}_{k}": v for k, v in sc.items()})
    abstractions[name] = identification(T, tb, cb, ctx)
    return hard


def joint_of(f):
    return [np.einsum("ti,tj->tij", r["expert_beliefs"][0], r["expert_beliefs"][1]).reshape(len(r["expert_beliefs"][0]), -1)
            for r in f]


def expert_block(m, ctx, out, abstractions, prefix=""):
    T1, T2 = (e.log_T().exp().detach().numpy() for e in m.experts)
    tf = [m.expert_filter(w["x"], w["a"]) for w in ctx["test"]]; cf = [m.expert_filter(w["x"], w["a"]) for w in ctx["cal"]]
    for k, T in enumerate((T1, T2)):
        expert_metrics(k, T, [r["expert_beliefs"][k] for r in tf], [r["expert_beliefs"][k] for r in cf],
                       [r["channel_log_p"][k] for r in tf], ctx, out, f"{prefix}expert{k + 1}")
    TJ = dd.kron_tensor(T1, T2)
    rep_metrics(f"{prefix}joint", TJ, joint_of(tf), joint_of(cf), ctx, out, abstractions)
    out[f"{prefix}joint_nll_bits"] = float(-np.concatenate([r["joint_log_p"] for r in tf]).mean() / LN2)
    decoded(f"{prefix}joint", joint_of(tf), joint_of(cf), ctx, out)
    b1, b2 = (np.concatenate([r["expert_beliefs"][k] for r in tf]) for k in range(2))
    i1 = out[f"{prefix}expert1_cell_info_frac"]; i2 = out[f"{prefix}expert2_cell_info_frac"]
    ij = out[f"{prefix}joint_cell_info_frac"]
    out[f"{prefix}redundancy"] = (i1 + i2 - ij) / min(i1, i2) if min(i1, i2) and min(i1, i2) > 1e-9 else None
    out[f"{prefix}complementarity"] = ij - max(i1, i2)
    return tf


def snapshots(m, history, ctx):
    """Expert tensors recorded during composer training: row / column TV, joint physical TV, info."""
    rows = []
    for rec in history:
        if "expert_T" not in rec:
            continue
        logits = [np.log(np.clip(np.asarray(T), 1e-300, None)) for T in rec["expert_T"]]
        with torch.no_grad():
            for e, W in zip(m.experts, logits):
                e.W.copy_(torch.as_tensor(W))
        o = {}
        sub = dict(ctx, test=ctx["test"][:5], tpos=ctx["tpos"][:5], tinc=ctx["tinc"][:5])
        sub["pos_test"] = np.concatenate([w["pos"] for w in sub["test"]]); sub["x_test"] = np.concatenate([w["x"] for w in sub["test"]])
        sub["h_cell"] = runner.conditional_entropy(sub["pos_test"], sub["x_test"])
        T1, T2 = (np.asarray(T) for T in rec["expert_T"])
        tf = [m.expert_filter(w["x"], w["a"]) for w in sub["test"]]; cf = [m.expert_filter(w["x"], w["a"]) for w in ctx["cal"]]
        for k, T in enumerate((T1, T2)):
            lab = ctx["labels"][EXPERT_REF[k]]
            s, _ = da.evaluate_against(T, lab, ctx["refs"][EXPERT_REF[k]]["uniform"]["P"], [r["expert_beliefs"][k].argmax(1) for r in cf],
                                       ctx["cpos"], ctx["cinc"], [r["expert_beliefs"][k].argmax(1) for r in tf], sub["tpos"], sub["tinc"])
            b = np.concatenate([r["expert_beliefs"][k] for r in tf]); chan = ctx["chan"][k][sub["x_test"]]
            lt = lab[sub["pos_test"]]
            o.update({f"expert{k + 1}_tv": s["tv"],
                      f"expert{k + 1}_info": runner.fraction(runner.conditional_mi(b, lt, chan), runner.conditional_entropy(lt, chan))})
        TJ = dd.kron_tensor(T1, T2)
        can = runner.canonical(TJ, [b.argmax(1) for b in joint_of(tf)], sub["tpos"], sub["tinc"], ctx["gt"], ctx["protocol"])
        o["joint_tv"] = can.get("action_tv")
        rows.append(dict(epoch=rec["epoch"], **o))
    return rows


def decoded(name, test_b, cal_b, ctx, out):
    """Common calibration-fitted decoder: position / row / column accuracy on the test walks."""
    D = fc.fit_decoder(np.concatenate(cal_b), np.concatenate(ctx["cpos"]), ctx["n_cells"])
    sc = dyn.position_scores(np.concatenate(test_b) @ D, ctx["pos_test"], ctx["positions"])
    out.update({f"{name}_caldecoded_{k}": v for k, v in sc.items()})
    out[f"{name}_dimension"] = int(D.shape[0]); out[f"{name}_calibration_states_used"] = int((D.sum(1) > 0).sum())


def distributed_block(m, ctx, out):
    """Expert joint, composer and distributed (row x column x composer) representations under one decoder; the
    expert beliefs are the ones the composer actually received (observation-only for fixed experts)."""
    started = time.perf_counter()
    tw = [cp.composer_walk(m, w["x"], w["a"]) for w in ctx["test"]]
    out["inference_ms_per_step"] = 1e3 * (time.perf_counter() - started) / sum(len(w["x"]) for w in ctx["test"])
    cw = [cp.composer_walk(m, w["x"], w["a"]) for w in ctx["cal"]]
    reps = {}
    for tag, ws in (("test", tw), ("cal", cw)):
        reps.setdefault("input_joint", {})[tag] = [fc.distributed_beliefs(*r["expert_filtered"]) for r in ws]
        reps.setdefault("composer", {})[tag] = [r["filtered"] for r in ws]
        reps.setdefault("distributed", {})[tag] = [fc.distributed_beliefs(*r["expert_filtered"], r["filtered"]) for r in ws]
    for name, r in reps.items():
        decoded(name, r["test"], r["cal"], ctx, out)
        out[f"{name}_plugin_cell_info_frac"] = runner.fraction(
            runner.conditional_mi(np.concatenate(r["test"]), ctx["pos_test"], ctx["x_test"]), ctx["h_cell"])


def evaluate_case(args):
    run, out_root, level, seed, steps, arm, ctx = args
    base = run / f"level={level}" / f"seed={seed}" / f"steps={steps}"
    dest = out_root / f"level={level}" / f"seed={seed}" / f"steps={steps}" / arm
    if (dest / "case.json").exists():
        return json.loads((dest / "case.json").read_text())
    dest.mkdir(parents=True, exist_ok=True)
    try:
        torch.set_num_threads(1)
        started = time.perf_counter()
        out = dict(level=level, seed=seed, steps=steps, arm=arm); abstractions = {}
        if arm in ("pretrain", "oracle", "random"):
            if arm == "pretrain":
                P = np.load(base / "pretrain" / "pretrained.npz"); W = [P["row_W"], P["col_W"]]
            elif arm == "oracle":
                W = [np.log(np.clip(T, 0, None)).clip(min=NEG_INF) for T in fc.oracle_tensors(ctx["T_cell"], ctx["positions"])]
            else:
                W = None
            m = build(base / arm, dict(seed=seed), ctx, W)
            expert_block(m, ctx, out, abstractions)
        elif Path(arm).name.startswith("nll_mono"):
            case = base / arm; row = json.loads((case / "row.json").read_text()); t = np.load(case / "tensors.npz")
            model = dc.DeepCSCG("monolithic", ctx["n_obs"], 4, seed, mono_clones=t["mono_clones"].tolist())
            with torch.no_grad():
                model.output.W.copy_(torch.as_tensor(np.log(t["output"])))
            tf = [dc.filter_walk(model, w["x"], w["a"]) for w in ctx["test"]]; cf = [dc.filter_walk(model, w["x"], w["a"]) for w in ctx["cal"]]
            rep_metrics("mono", t["output"], [r["top_beliefs"] for r in tf], [r["top_beliefs"] for r in cf], ctx, out, abstractions)
            out["nll_bits"] = float(-np.concatenate([r["log_p"] for r in tf]).mean() / LN2)
            out["parameters"] = row["parameters"]; out["mono_clones"] = int(sum(t["mono_clones"].tolist()))
            decoded("mono", [r["top_beliefs"] for r in tf], [r["top_beliefs"] for r in cf], ctx, out)
        else:
            case = base / arm; row = json.loads((case / "row.json").read_text()); t = np.load(case / "tensors.npz")
            m = build(case, row, ctx, [t["expert1_W"], t["expert2_W"]])
            tf = expert_block(m, ctx, out, abstractions)
            cm, reps, extra = dyn.composer_representations(case, row, None, ctx["capacity"], ctx["n_obs"], seed, ctx["test"],
                                                           ctx["cal"], ctx["gt"], ctx["protocol"], cm=m)
            out.update(extra)
            hard = None
            for name, r in reps.items():
                h = rep_metrics(name, r["T"], r["test_b"], r["cal_b"], ctx, out, abstractions)
                hard = h if name == "composer" else hard
            for name in ("composer", "composer_lesion1", "composer_lesion2", "composer_lesion_both"):
                b = np.concatenate(reps[name]["test_b"])
                sc = dyn.position_scores(b @ hard, ctx["pos_test"], ctx["positions"])     # intact composer's alignment
                out[f"{name}_row_localisation"] = sc["row_accuracy"]; out[f"{name}_col_localisation"] = sc["col_accuracy"]
                out[f"{name}_position_localisation"] = sc["position_accuracy"]
            if not row.get("fixed_experts"):
                for h in HORIZONS:
                    idx = dyn.starts(ctx["test"], h)
                    acts = np.stack([ctx["test"][i]["a"][t_:t_ + h] for i, t_ in idx])
                    bc = np.stack([reps["composer"]["test_b"][i][t_] for i, t_ in idx])
                    b1 = np.stack([tf[i]["expert_beliefs"][0][t_] for i, t_ in idx]); b2 = np.stack([tf[i]["expert_beliefs"][1][t_] for i, t_ in idx])
                    true_pos = np.array([ctx["test"][i]["pos"][t_ + h] for i, t_ in idx])
                    sc = dyn.position_scores(cp.full_stack_open_loop(m, bc, b1, b2, acts) @ hard, true_pos, ctx["positions"])
                    out.update({f"open{h}_composer_fullstack_{k}": v for k, v in sc.items()})
            distributed_block(m, ctx, out)
            out["initial_emission"] = row.get("initial_emission")
            out["composer_clones"] = int(m.composer.K); out["prototype_count"] = int(m.composer.P)
            out.update({k: row.get(k) for k in ("composer_nll_bits", "expert_joint_nll_bits", "contextual_dependence",
                                                 "contextual_gradient_norm", "parameters", "trainable_parameters",
                                                 "frozen_parameters", "pretrain_adam_steps", "composer_adam_steps",
                                                 "train_seconds", "pretrain_seconds", "total_seconds", "train_nll_bits",
                                                 "environment_samples", "final_composer_utilisation")})
            history = json.loads((case / "history.json").read_text())
            out["trajectory"] = snapshots(build(case, row, ctx, [t["expert1_W"], t["expert2_W"]]), history, ctx)
            out["training"] = [{k: v for k, v in h.items() if k.startswith(("grad_", "alignment_", "composer_grad_norm", "own_grad_norm"))
                                or k.startswith("monitor_") or k in ("epoch", "train_nll_bits", "experts_trainable",
                                                                       "composer_utilisation", "train_seconds")}
                              for h in history]
        out["abstractions"] = {k: v["best"] for k, v in abstractions.items()}
        out["abstraction_detail"] = {k: dict(info={a: v["info"][a] for a in ("row", "col", "physical")},
                                             tv={a: v["scores"][a]["tv"] for a in ("row", "col", "physical")})
                                     for k, v in abstractions.items()}
        out["eval_seconds"] = time.perf_counter() - started
        (dest / "case.json").write_text(json.dumps(out, indent=1, allow_nan=True, default=float))
        print(f"done seed={seed} {arm} ({out['eval_seconds']:.0f}s)", flush=True)
        return out
    except Exception as error:
        (dest / "failure.json").write_text(json.dumps(dict(error=repr(error), traceback=traceback.format_exc())))
        print(f"FAILED seed={seed} {arm}: {error!r}", flush=True)
        return None


def context(run, level, manifest, out_root):
    positions, raw = runner.cell_observations(level)
    cell_obs, vocabulary = to_indices(raw)
    capacity = dc.capacity_table(cell_obs, positions, len(vocabulary), 4)
    test, gt, protocol = dyn.load_walks(run, level, manifest["eval_rand_prob"], manifest["evaluation_seed"], manifest["walks"],
                                        manifest["walk_length"], vocabulary)
    cal, _, _ = dyn.load_walks(out_root, level, manifest["eval_rand_prob"], 20000, manifest["walks"], manifest["walk_length"], vocabulary)
    disp = dd.infer_displacements(np.asarray(gt["T_GT"]), positions)
    T_cell = dd.cell_transitions(positions, disp)
    library = da.abstraction_library(positions, cell_obs)
    occupancy = np.zeros((4, len(positions)))
    for w in test:
        np.add.at(occupancy, (w["a"], w["pos"][:-1]), 1.)
    out_level = out_root / f"level={level}"; out_level.mkdir(parents=True, exist_ok=True)
    refs, null = ae.references(out_level, T_cell, positions, cell_obs, library, occupancy, cal, test)
    chan = fc.channel_maps(vocabulary)
    pos_test = np.concatenate([w["pos"] for w in test]); x_test = np.concatenate([w["x"] for w in test])
    return dict(positions=positions, cell_obs=cell_obs, vocabulary=vocabulary, capacity=capacity, n_obs=len(vocabulary),
                n_cells=len(positions), test=test, cal=cal, gt=gt, protocol=protocol, T_cell=T_cell, disp=disp,
                library=library, refs=refs, null=null, chan=chan, counts=fc.channel_clone_counts(positions, cell_obs, chan),
                labels={a.name: a.labels for a in library}, pos_test=pos_test, x_test=x_test,
                h_cell=runner.conditional_entropy(pos_test, x_test), tpos=[w["pos"] for w in test], tinc=[w["inc"] for w in test],
                cpos=[w["pos"] for w in cal], cinc=[w["inc"] for w in cal])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--steps", nargs="+", type=int, default=[5000])
    p.add_argument("--arms", nargs="+")
    p.add_argument("--composer-clones", nargs="+", type=int,
                   help="Phase 12: evaluate composer=K/<arm> cases (untrained cases are skipped)")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    run = args.run.resolve(); out_root = (args.output or run / "eval").resolve(); out_root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((run / "experiment.json").read_text())
    arms = args.arms or ["pretrain", "oracle", "random"] + fx.ARMS
    tasks = []
    for level in manifest["levels"]:
        ctx = context(run, level, manifest, out_root)
        for seed in args.seeds:
            for steps in args.steps:
                base = run / f"level={level}" / f"seed={seed}" / f"steps={steps}"
                case_arms = arms
                if args.composer_clones:
                    case_arms = ([a for a in arms if a in ("pretrain", "oracle")] if args.arms else ["pretrain", "oracle"]) + [
                        f"composer={k}/{a}" for k in args.composer_clones for a in (args.arms or fx.ARMS)
                        if a not in ("pretrain", "oracle", "random")]
                for arm in case_arms:
                    need = base / ("pretrain" if arm in ("pretrain", "oracle", "random") else arm) / "row.json"
                    if not need.exists():
                        print(f"skip (not trained) seed={seed} {arm}", flush=True); continue
                    tasks.append((run, out_root, level, seed, steps, arm, ctx))
    if args.workers == 1:
        res = [evaluate_case(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            res = [f.result() for f in as_completed([ex.submit(evaluate_case, t) for t in tasks])]
    print(f"{sum(r is not None for r in res)}/{len(res)} cases evaluated under {out_root}", flush=True)


if __name__ == "__main__":
    main()
