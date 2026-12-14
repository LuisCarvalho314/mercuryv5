"""Learnable latent composition (Deep-CSCG-JEPA arms B-D) versus fixed products, monoliths and NLL baselines.

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_composition_report.py \
    --nll-run results/diagnostics/deep_cscg_l23_v1 --jepa-run results/diagnostics/deep_cscg_jepa_l23_v1 \
    --composition-run results/diagnostics/deep_cscg_composition_l23_v1 \
    --dynamics results/diagnostics/deep_cscg_l23_dynamics_v1 --abstractions results/diagnostics/deep_cscg_l23_abstractions_v1 \
    --steps 5000 --seeds 0 1 2 --output results/diagnostics/deep_cscg_composition_l23_v1/report_N5000

Run deep_cscg_dynamics_eval and deep_cscg_abstraction_eval on the composition run first (same output folders
as the other arms, so every representation is scored on identical walks with the same frozen protocol).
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
import deep_cscg_jepa_report as jr  # noqa: E402
import run_deep_cscg_experiment as runner  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_composition as cc  # noqa: E402
from mercury_runs.algorithms.cscg.prepare import to_indices  # noqa: E402

ARMS = [("mono_gt", "nll"), ("mono_matched", "nll"), ("readout_product", "nll"),
        ("jepa_mono", "jepa"), ("jepa_mono_matched", "composition"), ("jepa_unrestricted", "jepa"),
        ("jepa_compatible", "jepa"),
        ("jepa_mix_gt", "composition"), ("jepa_mix_pairs", "composition"),
        ("jepa_bilinear_gt", "composition"), ("jepa_bilinear_pairs", "composition"),
        ("jepa_concat_gt", "composition"), ("jepa_concat_pairs", "composition")]
LABEL = {"mono_gt": "NLL monolith GT (40)", "mono_matched": "NLL monolith matched (135)",
         "readout_product": "NLL product readout", "jepa_mono": "JEPA monolith GT (40)",
         "jepa_mono_matched": "JEPA monolith matched (135)", "jepa_unrestricted": "JEPA A unrestricted product",
         "jepa_compatible": "JEPA A compatible product", "jepa_mix_gt": "JEPA B mixture |V|=40",
         "jepa_mix_pairs": "JEPA B mixture |V|=130", "jepa_bilinear_gt": "JEPA C bilinear |V|=40",
         "jepa_bilinear_pairs": "JEPA C bilinear |V|=130", "jepa_concat_gt": "JEPA D concat |V|=40",
         "jepa_concat_pairs": "JEPA D concat |V|=130"}
CONTEXTS = jr.CONTEXTS


@torch.no_grad()
def composed_short_context(cm, walks, hard_map):
    """Composed beliefs from expert filters restarted k steps back (clone prior), composed with x_t."""
    comp = cm.composition; params = comp.params(); out = {}
    for k in CONTEXTS:
        correct = total = 0
        for w in walks:
            T = len(w["x"]); t_end = np.arange(dyn.BURN_IN, T); s0 = t_end - k
            keep = s0 >= 0; t_end, s0 = t_end[keep], s0[keep]
            state = cm.experts_model.init_state(torch.as_tensor(w["x"][s0]))
            for j in range(k):
                state, _ = cm.experts_model.step(state, torch.as_tensor(w["a"][s0 + j]), torch.as_tensor(w["x"][s0 + j + 1]),
                                                 torch.as_tensor(w["x"][s0 + j]))
            bJ = comp.compose(params, state["log_f"][0], state["log_f"][1], x=torch.as_tensor(w["x"][t_end])).exp().numpy()
            pos = bJ @ hard_map
            correct += int(((pos.argmax(1) == w["pos"][t_end]) & (pos.sum(1) > 0)).sum()); total += len(t_end)
        out[f"composed_context{k}_position_accuracy"] = correct / total
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("nll-run", "jepa-run", "composition-run", "dynamics", "abstractions", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--level", type=int, default=23)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cmf = json.loads((args.composition_run / "experiment.json").read_text())
    positions, raw = runner.cell_observations(args.level)
    cell_obs, vocabulary = to_indices(raw)
    capacity = dc.capacity_table(cell_obs, positions, len(vocabulary), 4)
    walks, _, _ = dyn.load_walks(args.composition_run, args.level, cmf["eval_rand_prob"], cmf["evaluation_seed"], cmf["walks"],
                                 cmf["walk_length"], vocabulary)
    runs = dict(nll=args.nll_run, jepa=args.jepa_run, composition=args.composition_run)
    rows = []
    for arm, source in ARMS:
        for seed in args.seeds:
            sub = f"level={args.level}/seed={seed}/steps={args.steps}/{arm}"
            case = runs[source] / sub
            if not (case / "row.json").exists():
                continue
            row = json.loads((case / "row.json").read_text())
            r = dict(arm=arm, seed=seed, nll_bits=row["nll_bits"], parameters=row["parameters"],
                     parameters_transition=row.get("parameters_transition", row["parameters"]),
                     parameters_composition=row.get("parameters_composition", 0), output_states=row.get("output_states"),
                     adam_steps=row["adam_steps"], train_seconds=row["train_seconds"],
                     composed_nll_bits=row.get("composed_nll_bits"),
                     cross_gradient_dependence=row.get("cross_gradient_dependence"),
                     contextual_dependence_student=row.get("contextual_dependence_student"),
                     contextual_dependence_teacher=row.get("contextual_dependence_teacher"),
                     contextual_dependence_reference=row.get("contextual_dependence_compatible_reference"),
                     **{k: row.get(k) for k in ("train_loss", "train_latent_kl", "train_nll_composed", "train_nll_poe",
                                                "train_nll_mixture", "first_output_utilisation", "final_output_utilisation",
                                                "first_map_mean_cosine", "final_map_mean_cosine",
                                                "first_map_effective_rank_frac", "final_map_effective_rank_frac",
                                                "final_composition_teacher_student_gap", "grad_expert1", "grad_expert2",
                                                "grad_composition")})
            if arm == "jepa_compatible":   # its loss is latent KLs + PoE NLL; report the same split
                r["train_nll_composed"] = row.get("train_nll_poe")
                r["train_latent_kl"] = sum(row.get(f"train_latent_kl_{k}", 0) for k in (1, 2))
                r["composed_nll_bits"] = row["nll_bits"]
            arch = dyn.ALIAS.get(arm, arm)
            model = dyn.build_model(arch, np.load(case / "tensors.npz"), capacity, len(vocabulary), seed)
            r.update(jr.collapse_metrics(model, arch, walks, len(positions)))
            r.update(jr.short_context(model, arch, walks, len(positions)))
            d = {}
            dpath = args.dynamics / sub / "case.json"
            if dpath.exists():
                d = json.loads(dpath.read_text())
            if dyn.is_composed(arm) and d:
                cm = dyn.load_composed(case, row, model, capacity, len(vocabulary), seed)
                test_d = [cc.composed_walk(cm, w["x"], w["a"])["filtered"].argmax(1) for w in walks]
                hard = dyn.canonical_hard_map(test_d, [w["pos"] for w in walks], cm.composition.V, len(positions))
                r.update(composed_short_context(cm, walks, hard))
            rep = "mono" if arch.startswith("mono") else "joint_cond"
            for key in ("canonical_action_tv", "canonical_nonself_tv", "canonical_purity", "canonical_node_recall",
                        "canonical_clone_utilisation"):
                r[f"top_{key}"] = d.get(f"{rep}_analytical_{key}")
                r[f"composed_emp_{key}"] = d.get(f"composed_empirical_analytical_{key}")
                r[f"composed_ind_{key}"] = d.get(f"composed_induced_analytical_{key}")
            for k in (1, 2):
                r[f"expert{k}_tv"] = d.get(f"expert{k}_analytical_canonical_action_tv")
            r["joint_raw_tv"] = d.get("joint_raw_analytical_canonical_action_tv")
            r["mass_incompatible"] = d.get("joint_raw_mass_soft_incompatible")
            for k in ("composed_operator_relative_residual", "composed_operator_negative_mass",
                      "composed_induced_operator_belief_tv", "composed_empirical_operator_belief_tv",
                      "composed_cell_info_frac", "composed_output_utilisation", "composed_occupied_states", "composed_states",
                      "composed_belief_entropy_bits", "lesion1_composed_nll_bits", "lesion2_composed_nll_bits",
                      "lesion1_composed_tv", "lesion2_composed_tv", "lesion1_composed_cell_info_frac",
                      "lesion2_composed_cell_info_frac", "map_expert1_mean_cosine", "map_expert2_mean_cosine",
                      "map_pairs_mean_cosine", "map_expert1_effective_rank_frac", "map_expert2_effective_rank_frac",
                      "map_pairs_effective_rank_frac"):
                r[k] = d.get(k)
            for k in (1, 2):
                if r.get(f"lesion{k}_composed_nll_bits") is not None:
                    r[f"lesion{k}_delta_nll"] = r[f"lesion{k}_composed_nll_bits"] - r["composed_nll_bits"]
                    r[f"lesion{k}_delta_info"] = r[f"lesion{k}_composed_cell_info_frac"] - r["composed_cell_info_frac"]
            for h in dyn.HORIZONS:
                r[f"open{h}_top"] = d.get(f"open{h}_{rep}_position_accuracy")
                r[f"open{h}_propagated"] = d.get(f"open{h}_composed_propagated_position_accuracy")
                r[f"open{h}_composed_emp"] = d.get(f"open{h}_composed_empirical_position_accuracy")
                r[f"open{h}_incompatible"] = d.get(f"open{h}_joint_raw_incompatible_mass")
            apath = args.abstractions / sub / "case.json"
            if apath.exists():
                a = json.loads(apath.read_text())["representations"]
                for rep_name, e in a.items():
                    s = e["scores"]["uniform"]
                    r[f"{rep_name}_best"] = e["best"]
                    for ab in ("row", "col", "corner_region", "physical"):
                        r[f"{rep_name}_{ab}_tv"] = s[ab]["tv"]
                        r[f"{rep_name}_{ab}_info"] = e["info"].get(ab)
            rows.append(r)
            print(f"{arm} seed {seed}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.output / "composition_comparison.csv", index=False)
    L = [f"# Learnable latent composition — level {args.level}, N = {args.steps}, seeds {args.seeds}\n",
         "Every arm is scored on identical held-out walks (seed 10000), with the alignment for abstractions fitted on "
         "calibration walks (seed 20000) and frozen. Values are means ± 95% t-intervals over seeds; per-seed values are in "
         "composition_comparison.csv. Composed representations:\n"
         "* *empirical*: soft transition model of the composed filtered beliefs, estimated on the calibration walks;\n"
         "* *induced*: row-stochastic projection of the least-squares operator A with Pi A = D Pi (mixture and bilinear only);\n"
         "* *propagated*: expert beliefs propagated open-loop, then composed.\n"]

    def table(title, cols, note=""):
        L.extend([f"\n## {title}\n", note, "| arm | " + " | ".join(c[1] for c in cols) + " |", "|" + " --- |" * (1 + len(cols))])
        for arm, _ in ARMS:
            q = df[df.arm == arm]
            if q.empty:
                continue
            cells = []
            for c, _ in cols:
                if c not in q or q[c].isna().all():
                    cells.append("—")
                elif pd.api.types.is_numeric_dtype(q[c]):
                    cells.append(jr.ci(q[c]))
                else:
                    cells.append(", ".join(f"{k} {v}" for k, v in q[c].value_counts().items()))
            L.append(f"| {LABEL[arm]} | " + " | ".join(cells) + " |")
    table("Capacity and cost", [("parameters_transition", "transition params"), ("parameters_composition", "composition params"),
                                ("parameters", "total"), ("output_states", "output states |V|"),
                                ("composed_occupied_states", "occupied output states"), ("adam_steps", "Adam steps"),
                                ("train_seconds", "train s")],
          "Student context: causal filter with TBPTT window 40. Teacher context: smoothing over window + 39 lookahead.\n")
    table("Objective at the end of training (per transition, nats)", [
        ("train_loss", "JEPA loss"), ("train_latent_kl", "latent KL"), ("train_nll_composed", "implicit observation NLL"),
        ("train_nll_poe", "PoE NLL (reference)"), ("train_nll_mixture", "mixture NLL (reference)")],
        "JEPA loss = latent KL + implicit observation NLL (Section 10.2 of docs/deep_cscg_formulation.md).\n")
    table("Contextual coupling on held-out transitions", [
        ("contextual_dependence_student", "student-side"), ("contextual_dependence_teacher", "teacher-side"),
        ("contextual_dependence_reference", "compatible-product reference, same experts"),
        ("cross_gradient_dependence", "old test: randomise expert-2 logits")],
        "Relative change of the gradient on expert 1's prediction when expert 2's belief is redistributed within "
        "observation classes (class marginals fixed). 0 means interaction through observation probabilities only.\n")
    table("Observation prediction", [("composed_nll_bits", "architecture's own NLL"), ("nll_bits", "PoE readout NLL of experts / monolith NLL")],
          "Architecture's own NLL: mixture for B, PoE for C, learned readout for D.\n")
    table("Physical transition fidelity (canonical protocol)", [
        ("top_canonical_action_tv", "TV monolith / joint-cond"), ("composed_emp_canonical_action_tv", "TV composed empirical"),
        ("composed_ind_canonical_action_tv", "TV composed induced"), ("composed_emp_canonical_nonself_tv", "non-self TV composed emp."),
        ("top_canonical_purity", "purity mono / joint"), ("composed_emp_canonical_purity", "purity composed"),
        ("composed_emp_canonical_node_recall", "concentration composed"), ("expert1_tv", "expert 1 TV"),
        ("expert2_tv", "expert 2 TV"), ("joint_raw_tv", "raw joint TV")])
    table("Induced transition operator", [
        ("composed_operator_relative_residual", "relative residual ||Pi A - D Pi||"),
        ("composed_operator_negative_mass", "negative mass per row"),
        ("composed_induced_operator_belief_tv", "TV(propagated-then-composed, composed-then-induced)"),
        ("composed_empirical_operator_belief_tv", "same, empirical operator")])
    table("Open-loop position accuracy", [(f"open{h}_propagated", f"propagated h={h}") for h in dyn.HORIZONS] +
          [(f"open{h}_composed_emp", f"composed emp. h={h}") for h in (1, 8)] + [(f"open{h}_top", f"mono / joint h={h}") for h in (1, 8)] +
          [(f"open{h}_incompatible", f"raw-joint incompatible h={h}") for h in (1, 8)])
    table("Short-context inference (position accuracy from the last k observations)",
          [(f"composed_context{k}_position_accuracy", f"composed k={k}") for k in CONTEXTS] +
          [(f"context{k}_position_accuracy", f"mono / expert pair k={k}") for k in (1, 4, 16)])
    table("Collapse: composition", [
        ("composed_output_utilisation", "within-class output utilisation (test)"),
        ("first_output_utilisation", "train util. epoch 1"), ("final_output_utilisation", "train util. final"),
        ("map_expert1_mean_cosine", "mixture P1 row cosine"), ("map_expert2_mean_cosine", "mixture P2 row cosine"),
        ("map_pairs_mean_cosine", "pair-map row cosine"), ("first_map_mean_cosine", "row cosine epoch 1"),
        ("final_map_mean_cosine", "row cosine final"), ("map_pairs_effective_rank_frac", "pair-map effective rank"),
        ("map_expert1_effective_rank_frac", "P1 effective rank"), ("map_expert2_effective_rank_frac", "P2 effective rank"),
        ("composed_belief_entropy_bits", "composed belief H")],
        "Row cosine = mean cosine similarity between the output distributions of different point inputs of the same class "
        "(1 = collapsed). Effective rank = (exp entropy of singular values − 1) / (max rank − 1).\n")
    table("Collapse: experts and information", [
        ("expert1_within_obs_effective_fraction", "expert 1 within-obs effective clones"),
        ("expert2_within_obs_effective_fraction", "expert 2"), ("mono_within_obs_effective_fraction", "monolith"),
        ("expert1_cell_info_frac", "expert 1 I(Z;cell|X)/H"), ("expert2_cell_info_frac", "expert 2"),
        ("pair_cell_info_frac", "expert pair"), ("composed_cell_info_frac", "composed"), ("mono_cell_info_frac", "monolith"),
        ("redundancy", "redundancy I(Z1;Z2|X)/min H")])
    table("Functional dependence on each expert (lesion = observation-compatible uninformative beliefs)", [
        ("lesion1_delta_nll", "ΔNLL lesion 1"), ("lesion2_delta_nll", "ΔNLL lesion 2"),
        ("lesion1_composed_tv", "composed TV lesion 1"), ("lesion2_composed_tv", "composed TV lesion 2"),
        ("lesion1_delta_info", "Δ composed info lesion 1"), ("lesion2_delta_info", "Δ composed info lesion 2"),
        ("grad_expert1", "grad expert 1"), ("grad_expert2", "grad expert 2"), ("grad_composition", "grad composition")])
    table("Abstract dynamics (frozen calibration alignment; identification criteria unchanged)", [
        ("expert1_best", "expert 1"), ("expert2_best", "expert 2"), ("composed_empirical_best", "composed empirical"),
        ("composed_induced_best", "composed induced"), ("joint_cond_best", "joint-cond"), ("mono_best", "monolith"),
        ("expert1_row_tv", "expert 1 row TV"), ("expert2_row_tv", "expert 2 row TV"), ("expert1_col_tv", "expert 1 col TV"),
        ("expert2_col_tv", "expert 2 col TV"), ("expert1_col_info", "expert 1 col info"), ("expert2_col_info", "expert 2 col info"),
        ("composed_empirical_row_tv", "composed row TV"), ("composed_empirical_col_tv", "composed col TV"),
        ("composed_empirical_col_info", "composed col info"), ("composed_empirical_physical_tv", "composed physical TV"),
        ("mono_col_tv", "monolith col TV")])
    (args.output / "results.md").write_text("\n".join(L) + "\n")
    print(f"Wrote {args.output / 'results.md'}")


if __name__ == "__main__":
    main()
