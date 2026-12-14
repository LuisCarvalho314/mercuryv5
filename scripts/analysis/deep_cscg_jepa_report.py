"""Deep-CSCG-JEPA versus next-observation-NLL arms: dynamics, abstractions, collapse, short context, cost.

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_jepa_report.py \
    --nll-run results/diagnostics/deep_cscg_l23_v1 --jepa-run results/diagnostics/deep_cscg_jepa_l23_v1 \
    --dynamics results/diagnostics/deep_cscg_l23_dynamics_v1 --abstractions results/diagnostics/deep_cscg_l23_abstractions_v1 \
    --steps 5000 --seeds 0 1 2 --output results/diagnostics/deep_cscg_jepa_l23_v1/report_N5000

Dynamics and abstraction numbers are read from the existing evaluators (run them on the JEPA run first,
into the same output folders, so every arm is scored on identical walks with identical alignment).
Collapse and short-context diagnostics are computed here from fresh filtering of the test walks.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

import deep_cscg_dynamics_eval as dyn  # noqa: E402
import run_deep_cscg_experiment as runner  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.algorithms.cscg.prepare import to_indices  # noqa: E402

ARMS = [("mono_gt", "NLL"), ("mono_matched", "NLL"), ("readout_linear", "NLL"), ("readout_product", "NLL"),
        ("jepa_mono", "JEPA"), ("jepa_unrestricted", "JEPA"), ("jepa_compatible", "JEPA")]
LABEL = {"mono_gt": "Monolith GT-size (NLL)", "mono_matched": "Monolith param-matched (NLL)",
         "readout_linear": "Linear readout (NLL)", "readout_product": "Product readout (NLL)",
         "jepa_mono": "Monolith GT-size (JEPA)", "jepa_unrestricted": "Experts, unrestricted product (JEPA)",
         "jepa_compatible": "Experts, emission-compatible product (JEPA)"}
CONTEXTS = (1, 2, 4, 8, 16)


def ci(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return "—"
    if len(v) == 1:
        return f"{v[0]:.3f}"
    from scipy import stats
    return f"{v.mean():.3f} ± {stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)):.3f}"


def entropy(p, axis=-1):
    q = np.clip(p, 1e-300, None)
    return -(p * np.log(q)).sum(axis)


def collapse_metrics(model, arch, walks, n_cells):
    """Within-observation clone usage, belief entropy, information beyond the observation, redundancy."""
    out = {}
    runs = [dc.filter_walk(model, w["x"], w["a"]) for w in walks]
    x = np.concatenate([w["x"] for w in walks]); pos = np.concatenate([w["pos"] for w in walks])
    layers = ([("mono", model.output, [r["top_beliefs"] for r in runs])] if arch.startswith("mono") else
              [(f"expert{k + 1}", e, [r["expert_beliefs"][k] for r in runs]) for k, e in enumerate(model.experts)])
    beliefs = {}
    h_cell = runner.conditional_entropy(pos, x)
    for name, layer, bl in layers:
        b = np.concatenate(bl); beliefs[name] = b
        obs = layer.clone_obs.numpy()
        fractions, weights = [], []
        for o in np.unique(x):
            occ = b[x == o][:, obs == o].sum(0)
            if occ.sum() <= 0:
                continue
            p = occ / occ.sum()
            fractions.append(np.exp(entropy(p)) / (obs == o).sum()); weights.append((x == o).sum())
        out[f"{name}_within_obs_effective_fraction"] = float(np.average(fractions, weights=weights))
        out[f"{name}_min_within_obs_effective_fraction"] = float(np.min(fractions))
        out[f"{name}_belief_entropy_bits"] = float(entropy(b).mean() / np.log(2))
        out[f"{name}_cell_info_frac"] = runner.fraction(runner.conditional_mi(b, pos, x), h_cell)
        out[f"{name}_transition_row_entropy_bits"] = float(-(layer.log_T().exp() * layer.log_T()).sum(-1).mean().item() / np.log(2))
    if not arch.startswith("mono"):
        b1, b2 = beliefs["expert1"], beliefs["expert2"]
        joint = (b1[:, :, None] * b2[:, None, :]).reshape(len(b1), -1)
        out["pair_cell_info_frac"] = runner.fraction(runner.conditional_mi(joint, pos, x), h_cell)
        # redundancy I(Z1; Z2 | X) / min_k H(Z_k | X), from the soft joint occupancy within each class
        info, h1, h2 = 0., 0., 0.
        for o in np.unique(x):
            m = x == o; w = m.mean()
            J = (b1[m][:, :, None] * b2[m][:, None, :]).mean(0)
            p1, p2 = J.sum(1), J.sum(0)
            nz = J > 0
            info += w * float((J[nz] * np.log(J[nz] / np.outer(p1, p2)[nz])).sum())
            h1 += w * float(entropy(p1)); h2 += w * float(entropy(p2))
        out["redundancy"] = info / min(h1, h2) if min(h1, h2) > 0 else None
        occ = joint.sum(0); p = occ[occ > 0] / occ.sum()
        out["joint_effective_states"] = float(np.exp(entropy(p)))
        out["joint_belief_entropy_bits"] = float(entropy(joint).mean() / np.log(2))
    return out


@torch.no_grad()
def short_context(model, arch, walks, n_cells):
    """Position accuracy from beliefs that see only the last k observations (filter restarted from the
    clone prior k steps back), decoded through the canonical alignment fitted on full-context test beliefs."""
    runs = [dc.filter_walk(model, w["x"], w["a"]) for w in walks]
    def get(r):
        if arch.startswith("mono"):
            return [r["top_beliefs"]]
        return r["expert_beliefs"]
    # canonical (hard argmax) alignment per layer / joint from full-context beliefs
    full = [np.concatenate(z) for z in zip(*[get(r) for r in runs])]
    pos = np.concatenate([w["pos"] for w in walks])
    if len(full) == 2:
        full_joint = (full[0][:, :, None] * full[1][:, None, :]).reshape(len(pos), -1)
    else:
        full_joint = full[0]
    hard = dyn.canonical_hard_map([full_joint.argmax(1)], [pos], full_joint.shape[1], n_cells)
    out = {}
    for k in CONTEXTS:
        correct, total = 0, 0
        for w in walks:
            T = len(w["x"])
            starts = np.arange(dyn.BURN_IN, T)
            s0 = starts - k
            keep = s0 >= 0
            starts, s0 = starts[keep], s0[keep]
            state = model.init_state(torch.as_tensor(w["x"][s0]))
            for j in range(k):
                state, _ = model.step(state, torch.as_tensor(w["a"][s0 + j]), torch.as_tensor(w["x"][s0 + j + 1]),
                                      torch.as_tensor(w["x"][s0 + j]))
            if arch.startswith("mono"):
                b = state["log_g"].exp().numpy() if state["log_g"] is not None else None
                if b is None:
                    raise ValueError("monolithic model without output beliefs")
            else:
                f1, f2 = (lf.exp().numpy() for lf in state["log_f"])
                b = (f1[:, :, None] * f2[:, None, :]).reshape(len(f1), -1)
            decoded = (b @ hard).argmax(1)
            mapped = (b @ hard).sum(1) > 0
            correct += int(((decoded == w["pos"][starts]) & mapped).sum()); total += len(starts)
        out[f"context{k}_position_accuracy"] = correct / total
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nll-run", type=Path, required=True)
    p.add_argument("--jepa-run", type=Path, required=True)
    p.add_argument("--dynamics", type=Path, required=True)
    p.add_argument("--abstractions", type=Path, required=True)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--level", type=int, default=23)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jm = json.loads((args.jepa_run / "experiment.json").read_text())
    positions, raw = runner.cell_observations(args.level)
    cell_obs, vocabulary = to_indices(raw)
    capacity = dc.capacity_table(cell_obs, positions, len(vocabulary), 4)
    walks, _, _ = dyn.load_walks(args.jepa_run, args.level, jm["eval_rand_prob"], jm["evaluation_seed"], jm["walks"],
                                 jm["walk_length"], vocabulary)
    rows = []
    for arm, objective in ARMS:
        for seed in args.seeds:
            run = args.jepa_run if objective == "JEPA" else args.nll_run
            case = run / f"level={args.level}" / f"seed={seed}" / f"steps={args.steps}" / arm
            if not (case / "row.json").exists():
                continue
            row = json.loads((case / "row.json").read_text())
            r = dict(arm=arm, objective=objective, seed=seed, nll_bits=row["nll_bits"], parameters=row["parameters"],
                     adam_steps=row["adam_steps"], train_seconds=row["train_seconds"],
                     cross_gradient_dependence=row.get("cross_gradient_dependence"),
                     train_loss=row.get("train_loss"), train_nll_poe=row.get("train_nll_poe"),
                     train_latent_kl=sum(row.get(f"train_latent_kl_{k}", 0) for k in (1, 2)) if objective == "JEPA" else None,
                     teacher_student_tv=np.mean(row["final_teacher_student_tv"]) if "final_teacher_student_tv" in row else None,
                     **{k: v for k, v in row.items() if k.startswith("grad_")})
            arch = dyn.ALIAS.get(arm, arm)
            if arch == "readout_linear":
                cache = args.dynamics / f"level={args.level}" / f"seed={seed}" / f"steps={args.steps}" / arm / "reconstructed.pt"
                cache.parent.mkdir(parents=True, exist_ok=True)
                model, _ = dyn.reconstruct_linear(case, cache, args.level, seed, args.steps, capacity, len(vocabulary),
                                                  vocabulary, json.loads((args.nll_run / "experiment.json").read_text()))
            else:
                model = dyn.build_model(arch, np.load(case / "tensors.npz"), capacity, len(vocabulary), seed)
            r.update(collapse_metrics(model, arch, walks, len(positions)))
            r.update(short_context(model, arch, walks, len(positions)))
            dpath = args.dynamics / f"level={args.level}" / f"seed={seed}" / f"steps={args.steps}" / arm / "case.json"
            if dpath.exists():
                d = json.loads(dpath.read_text())
                rep = "mono" if arch.startswith("mono") else "joint_cond"
                for key in ("analytical_canonical_action_tv", "analytical_canonical_nonself_tv", "analytical_canonical_purity",
                            "analytical_canonical_node_recall", "analytical_canonical_clone_utilisation",
                            "empirical_hard_canonical_action_tv"):
                    r[f"top_{key}"] = d.get(f"{rep}_{key}")
                for h in dyn.HORIZONS:
                    r[f"open{h}_position_accuracy"] = d.get(f"open{h}_{rep}_position_accuracy")
                    r[f"open{h}_incompatible"] = d.get(f"open{h}_joint_raw_incompatible_mass")
                    r[f"open{h}_obs_nll"] = d.get(f"open{h}_mono_obs_nll_bits") if rep == "mono" else d.get(
                        f"open{h}_joint_product_readout_obs_nll_bits")
                for k in (1, 2):
                    r[f"expert{k}_tv"] = d.get(f"expert{k}_analytical_canonical_action_tv")
                r["joint_raw_tv"] = d.get("joint_raw_analytical_canonical_action_tv")
                for c in ("incompatible", "compatible_unseen_in_training", "compatible_seen_in_training_unoccupied_on_test",
                          "compatible_occupied_on_test"):
                    r[f"mass_{c}"] = d.get(f"joint_raw_mass_soft_{c}")
                r["joint_cond_nll"] = d.get("joint_cond_nll_bits")
            apath = args.abstractions / f"level={args.level}" / f"seed={seed}" / f"steps={args.steps}" / arm / "case.json"
            if apath.exists():
                a = json.loads(apath.read_text())["representations"]
                for rep_name, e in a.items():
                    s = e["scores"]["uniform"]
                    r[f"{rep_name}_best"] = e["best"]
                    for ab in ("row", "col", "corner_region", "horizontal_boundary_distance", "physical"):
                        r[f"{rep_name}_{ab}_tv"] = s[ab]["tv"]
                        r[f"{rep_name}_{ab}_info"] = e["info"].get(ab)
            rows.append(r)
            print(f"{arm} seed {seed} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.output / "jepa_comparison.csv", index=False)
    L = [f"# Deep-CSCG-JEPA vs next-observation NLL — level {args.level}, N = {args.steps}, seeds {args.seeds}\n",
         "Identical data, walks, alignment and evaluators for every arm. NLL arms: existing checkpoints. Mean ± 95% t-interval "
         f"over {len(args.seeds)} seeds (per-seed values in jepa_comparison.csv). JEPA: student = causal filter "
         f"(TBPTT window {jm['window']}), teacher = EMA (half-life {jm['teacher_half_life']} steps) smoothing each window plus "
         f"{jm['teacher_lookahead']} lookahead observations.\n"]
    def table(title, cols, note=""):
        L.extend([f"\n## {title}\n", note, "| arm | " + " | ".join(c[1] for c in cols) + " |", "|" + " --- |" * (1 + len(cols))])
        for arm, _ in ARMS:
            q = df[df.arm == arm]
            if q.empty:
                continue
            L.append(f"| {LABEL[arm]} | " + " | ".join(
                (ci(q[c[0]]) if c[0] in q and pd.api.types.is_numeric_dtype(q[c[0]]) else
                 (", ".join(f"{k} {v}" for k, v in q[c[0]].value_counts().items()) if c[0] in q else "—")) for c in cols) + " |")
    table("Cost and optimisation", [("parameters", "parameters"), ("adam_steps", "Adam steps"), ("train_seconds", "train s"),
                                     ("train_loss", "final JEPA loss"), ("train_latent_kl", "latent KL part"),
                                     ("train_nll_poe", "implicit PoE NLL part"), ("teacher_student_tv", "teacher–student TV"),
                                     ("cross_gradient_dependence", "cross-expert gradient dependence")])
    table("Prediction and physical transition fidelity (established canonical protocol)",
          [("nll_bits", "held-out NLL"), ("top_analytical_canonical_action_tv", "TV (joint-cond / monolith)"),
           ("top_analytical_canonical_nonself_tv", "non-self TV"), ("top_analytical_canonical_purity", "purity"),
           ("top_analytical_canonical_node_recall", "concentration"), ("top_analytical_canonical_clone_utilisation", "utilisation"),
           ("joint_raw_tv", "raw joint TV"), ("expert1_tv", "expert 1 TV"), ("expert2_tv", "expert 2 TV")])
    table("Raw joint T1 ⊗ T2: where transition mass goes (soft, test walks)",
          [("mass_incompatible", "incompatible"), ("mass_compatible_unseen_in_training", "compatible unseen in training"),
           ("mass_compatible_seen_in_training_unoccupied_on_test", "seen, unoccupied on test"),
           ("mass_compatible_occupied_on_test", "compatible occupied")] +
          [(f"open{h}_incompatible", f"open-loop incompatible h={h}") for h in dyn.HORIZONS])
    table("Open-loop prediction", [(f"open{h}_position_accuracy", f"position acc h={h}") for h in dyn.HORIZONS] +
          [(f"open{h}_obs_nll", f"obs NLL h={h}") for h in dyn.HORIZONS])
    table("Short-context inference (position accuracy from the last k observations only)",
          [(f"context{k}_position_accuracy", f"k={k}") for k in CONTEXTS])
    table("Collapse diagnostics", [
        ("mono_within_obs_effective_fraction", "monolith within-obs effective clones"),
        ("expert1_within_obs_effective_fraction", "expert 1 within-obs effective clones"),
        ("expert2_within_obs_effective_fraction", "expert 2"), ("expert1_min_within_obs_effective_fraction", "expert 1 worst class"),
        ("mono_belief_entropy_bits", "monolith belief H"), ("expert1_belief_entropy_bits", "expert 1 belief H"),
        ("joint_effective_states", "joint effective states"), ("mono_transition_row_entropy_bits", "monolith T row H"),
        ("expert1_transition_row_entropy_bits", "expert 1 T row H")],
        "Within-obs effective clones = exp(entropy of clone occupancy within each observation class) / clones in "
        "the class, occupancy-weighted over classes (1 = all clones used evenly; 1/n = all mass on one clone).\n")
    table("Information beyond the observation and redundancy", [
        ("mono_cell_info_frac", "monolith I(Z;cell|X)/H"), ("expert1_cell_info_frac", "expert 1"), ("expert2_cell_info_frac", "expert 2"),
        ("pair_cell_info_frac", "expert pair"), ("redundancy", "redundancy I(Z1;Z2|X)/min H")])
    table("Abstract dynamics (frozen calibration alignment; identification criteria unchanged)", [
        ("expert1_best", "expert 1 best"), ("expert2_best", "expert 2 best"), ("joint_cond_best", "joint-cond best"),
        ("mono_best", "monolith best"),
        ("expert1_row_tv", "expert 1 row TV"), ("expert2_row_tv", "expert 2 row TV"), ("expert1_col_tv", "expert 1 col TV"),
        ("expert2_col_tv", "expert 2 col TV"), ("expert1_row_info", "expert 1 row info"), ("expert1_col_info", "expert 1 col info"),
        ("expert2_col_info", "expert 2 col info"), ("joint_cond_col_tv", "joint-cond col TV"), ("mono_col_tv", "monolith col TV")])
    (args.output / "results.md").write_text("\n".join(L) + "\n")
    print(f"Wrote {args.output / 'results.md'}")


if __name__ == "__main__":
    main()
