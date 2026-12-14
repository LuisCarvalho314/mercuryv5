"""CSCG composer (Deep-CSCG-JEPA, section 11) versus monoliths, fixed products and learned composition.

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_composer_report.py \
    --nll-run results/diagnostics/deep_cscg_l23_v1 --jepa-run results/diagnostics/deep_cscg_jepa_l23_v1 \
    --composition-run results/diagnostics/deep_cscg_composition_l23_v1 --composer-run results/diagnostics/deep_cscg_composer_l23_v1 \
    --dynamics results/diagnostics/deep_cscg_l23_dynamics_v1 --abstractions results/diagnostics/deep_cscg_l23_abstractions_v1 \
    --steps 5000 --seeds 0 1 2 --output results/diagnostics/deep_cscg_composer_l23_v1/report_N5000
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
from mercury_runs.algorithms.cscg import deep_cscg_composer as cp  # noqa: E402
from mercury_runs.algorithms.cscg.prepare import to_indices  # noqa: E402

ARMS = [("mono_gt", "nll", "NLL monolith GT (40)"), ("readout_product", "nll", "NLL product readout"),
        ("jepa_mono", "jepa", "1 JEPA monolith GT (40)"), ("jepa_mono_matched", "composition", "2 JEPA monolith matched (135)"),
        ("jepa_unrestricted", "jepa", "3 unrestricted product"), ("jepa_compatible", "jepa", "4 compatible product"),
        ("jepa_bilinear_gt", "composition", "5 bilinear |V|=40"), ("jepa_bilinear_pairs", "composition", "5 bilinear |V|=130"),
        ("jepa_dcomposer", "composer", "6 discrete composer (pairs)"), ("jepa_ccomp_obs1", "composer", "7 cont. composer, 1 proto/class"),
        ("jepa_ccomp_obsK", "composer", "8 cont. composer, ceil(GT/2) protos"), ("jepa_ccomp_free", "composer", "9 cont. composer, unconstrained")]
LABEL = {a: l for a, _, l in ARMS}
CONTEXTS = jr.CONTEXTS


@torch.no_grad()
def composer_short_context(cm, walks, hard_map):
    comp = cm.composer; params = comp.params(); out = {}
    for k in CONTEXTS:
        correct = total = 0
        for w in walks:
            T = len(w["x"]); t_end = np.arange(dyn.BURN_IN, T); s0 = t_end - k
            keep = s0 >= 0; t_end, s0 = t_end[keep], s0[keep]
            X0 = torch.as_tensor(w["x"][s0])
            state = cm.experts_model.init_state(X0)
            lc = comp.init(state["log_f"][0], state["log_f"][1], X0, params)
            for j in range(k):
                a = torch.as_tensor(w["a"][s0 + j]); xn = torch.as_tensor(w["x"][s0 + j + 1])
                state, _ = cm.experts_model.step(state, a, xn, torch.as_tensor(w["x"][s0 + j]))
                lc = comp.update(comp.predict(lc, a, params["log_T"]), state["log_f"][0], state["log_f"][1], xn, params)
            pos = lc.exp().numpy() @ hard_map
            correct += int(((pos.argmax(1) == w["pos"][t_end]) & (pos.sum(1) > 0)).sum()); total += len(t_end)
        out[f"composer_context{k}_position_accuracy"] = correct / total
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("nll-run", "jepa-run", "composition-run", "composer-run", "dynamics", "abstractions", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--level", type=int, default=23)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    km = json.loads((args.composer_run / "experiment.json").read_text())
    positions, raw = runner.cell_observations(args.level)
    cell_obs, vocabulary = to_indices(raw)
    capacity = dc.capacity_table(cell_obs, positions, len(vocabulary), 4)
    walks, _, _ = dyn.load_walks(args.composer_run, args.level, km["eval_rand_prob"], km["evaluation_seed"], km["walks"],
                                 km["walk_length"], vocabulary)
    runs = dict(nll=args.nll_run, jepa=args.jepa_run, composition=args.composition_run, composer=args.composer_run)
    rows = []
    for arm, source, _ in ARMS:
        for seed in args.seeds:
            sub = f"level={args.level}/seed={seed}/steps={args.steps}/{arm}"
            case = runs[source] / sub
            if not (case / "row.json").exists():
                continue
            row = json.loads((case / "row.json").read_text())
            r = dict(arm=arm, seed=seed, nll_bits=row["nll_bits"], parameters=row["parameters"], adam_steps=row["adam_steps"],
                     train_seconds=row["train_seconds"], composer_nll_bits=row.get("composer_nll_bits", row.get("composed_nll_bits")),
                     contextual_dependence=row.get("contextual_dependence", row.get("contextual_dependence_student")),
                     contextual_gradient_norm=row.get("contextual_gradient_norm"),
                     **{k: row.get(k) for k in ("parameters_expert1", "parameters_expert2", "parameters_composer_transition",
                                                "parameters_composer_emission", "parameters_composition", "prototypes",
                                                "composer_clones", "train_loss", "train_latent_kl", "train_nll_composer",
                                                "final_composer_utilisation", "first_composer_utilisation",
                                                "grad_expert1", "grad_expert2", "grad_composer_transition", "grad_prototypes",
                                                "first_prototype_within_class_mean_distance", "prototype_within_class_mean_distance")})
            if arm in ("jepa_mono", "jepa_mono_matched") and r["composer_nll_bits"] is None:
                r["composer_nll_bits"] = row["nll_bits"]
            arch = dyn.ALIAS.get(arm, arm)
            model = dyn.build_model(arch, np.load(case / "tensors.npz"), capacity, len(vocabulary), seed)
            r.update(jr.collapse_metrics(model, arch, walks, len(positions)))
            d = {}
            if (args.dynamics / sub / "case.json").exists():
                d = json.loads((args.dynamics / sub / "case.json").read_text())
            rep = "mono" if arch.startswith("mono") else ("composer" if arm in dyn.COMPOSER_ARMS else
                                                          "composed_empirical" if dyn.is_composed(arm) else "joint_cond")
            r["rep"] = rep
            for key in ("canonical_action_tv", "canonical_nonself_tv", "canonical_purity", "canonical_node_recall",
                        "canonical_clone_utilisation"):
                r[f"top_{key}"] = d.get(f"{rep}_analytical_{key}")
                r[f"jointcond_{key}"] = d.get(f"joint_cond_analytical_{key}")
            for k in (1, 2):
                r[f"expert{k}_tv"] = d.get(f"expert{k}_analytical_canonical_action_tv")
            r["mass_incompatible"] = d.get("joint_raw_mass_soft_incompatible")
            for k, v in d.items():
                if k.startswith(("composer_", "prototype_", "lesion1_composer", "lesion2_composer", "lesion_both_composer")) \
                        and not isinstance(v, (list, dict)) and "_analytical_" not in k and "_empirical_" not in k:
                    r[k] = v
            if rep != "composer":
                r["composer_cell_info_frac"] = d.get("composed_cell_info_frac")
            for h in dyn.HORIZONS:
                r[f"open{h}_top"] = d.get(f"open{h}_{rep}_position_accuracy")
                r[f"open{h}_fullstack"] = d.get(f"open{h}_composer_fullstack_position_accuracy",
                                                d.get(f"open{h}_composed_propagated_position_accuracy"))
                r[f"open{h}_composer_obs_nll"] = d.get(f"open{h}_composer_obs_nll_bits", d.get(f"open{h}_mono_obs_nll_bits"))
            if arm in dyn.COMPOSER_ARMS and d:
                cm = dyn.load_composer(case, row, model, capacity, len(vocabulary), seed)
                test_d = [cp.composer_walk(cm, w["x"], w["a"])["filtered"].argmax(1) for w in walks]
                hard = dyn.canonical_hard_map(test_d, [w["pos"] for w in walks], cm.composer.K, len(positions))
                r.update(composer_short_context(cm, walks, hard))
            else:
                sc = jr.short_context(model, arch, walks, len(positions))
                r.update({f"composer_context{k}_position_accuracy": sc[f"context{k}_position_accuracy"] for k in CONTEXTS}
                         if arch.startswith("mono") else {f"pair_context{k}_position_accuracy": sc[f"context{k}_position_accuracy"]
                                                          for k in CONTEXTS})
            if (args.abstractions / sub / "case.json").exists():
                a = json.loads((args.abstractions / sub / "case.json").read_text())["representations"]
                for rep_name, e in a.items():
                    s = e["scores"]["uniform"]
                    r[f"{rep_name}_best"] = e["best"]
                    for ab in ("row", "col", "corner_region", "horizontal_boundary_distance", "physical"):
                        r[f"{rep_name}_{ab}_tv"] = s[ab]["tv"]
                        r[f"{rep_name}_{ab}_info"] = e["info"].get(ab)
                top = a.get("composer") or a.get("mono") or a.get("composed_empirical") or a.get("joint_cond")
                if top:
                    r["top_best"] = top["best"]
                    for ab in ("row", "col", "corner_region", "horizontal_boundary_distance"):
                        r[f"top_{ab}_tv"] = top["scores"]["uniform"][ab]["tv"]; r[f"top_{ab}_info"] = top["info"].get(ab)
            rows.append(r)
            print(f"{arm} seed {seed}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.output / "composer_comparison.csv", index=False)
    L = [f"# CSCG composer — level {args.level}, N = {args.steps}, seeds {args.seeds}\n",
         "Identical held-out walks (seed 10000) for every arm; abstraction alignment fitted on calibration walks (seed 20000) "
         "and frozen; thresholds unchanged. Mean ± 95% t-interval over seeds (per seed: composer_comparison.csv). "
         "'Top' = the arm's own top representation: composer (6–9), monolith (1, 2), compatibility-conditioned joint (3, 4, "
         "NLL readout), composed empirical (5). Mathematics: docs/deep_cscg_formulation.md §11.\n"]

    def table(title, cols, note=""):
        L.extend([f"\n## {title}\n", note, "| arm | " + " | ".join(c[1] for c in cols) + " |", "|" + " --- |" * (1 + len(cols))])
        for arm, _, label in ARMS:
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
            L.append(f"| {label} | " + " | ".join(cells) + " |")
    table("Capacity and cost", [("parameters_expert1", "expert 1"), ("parameters_expert2", "expert 2"),
                                ("parameters_composer_transition", "composer T"), ("parameters_composer_emission", "prototype params"),
                                ("parameters_composition", "stateless composition"), ("parameters", "total"),
                                ("composer_clones", "composer clones"), ("prototypes", "prototypes"), ("adam_steps", "Adam steps"),
                                ("train_seconds", "train s")])
    table("Objective and coupling", [("train_loss", "final JEPA loss"), ("train_latent_kl", "latent part"),
                                     ("train_nll_composer", "implicit raw-obs NLL"), ("contextual_dependence", "within-class coupling"),
                                     ("contextual_gradient_norm", "|dL/dh1|"), ("grad_expert1", "grad expert 1"),
                                     ("grad_expert2", "grad expert 2"), ("grad_composer_transition", "grad composer T"),
                                     ("grad_prototypes", "grad prototypes")])
    table("Prediction and physical transition fidelity (canonical protocol)", [
        ("composer_nll_bits", "own raw-obs NLL"), ("nll_bits", "PoE readout / monolith NLL"),
        ("top_canonical_action_tv", "top TV"), ("top_canonical_nonself_tv", "top non-self TV"), ("top_canonical_purity", "purity"),
        ("top_canonical_node_recall", "concentration"), ("top_canonical_clone_utilisation", "utilisation"),
        ("jointcond_canonical_action_tv", "joint-cond TV"), ("expert1_tv", "expert 1 TV"), ("expert2_tv", "expert 2 TV"),
        ("mass_incompatible", "raw-joint incompatible mass")])
    table("Open-loop position accuracy", [(f"open{h}_top", f"top-only h={h}") for h in dyn.HORIZONS] +
          [(f"open{h}_fullstack", f"full stack h={h}") for h in dyn.HORIZONS],
          "Top-only: the top representation propagated with its own transition tensor. Full stack: experts propagated "
          "without observations, their predicted beliefs fed to the composer as evidence (not exact inference: repeated "
          "evidence); for stateless compositions, experts propagated then composed.\n")
    table("Short-context inference (position accuracy from the last k observations)",
          [(f"composer_context{k}_position_accuracy", f"top k={k}") for k in CONTEXTS] +
          [(f"pair_context{k}_position_accuracy", f"expert pair k={k}") for k in (4, 16)])
    table("Composer collapse and information", [
        ("composer_cell_info_frac", "top I(Z;cell|X)/H"), ("composer_within_class_utilisation", "within-class clone util."),
        ("composer_occupied_states", "occupied states"), ("composer_belief_entropy_bits", "belief H"),
        ("composer_transition_row_entropy_bits", "T row H"), ("composer_obs_info_frac", "I(Z;X)/H(X)"),
        ("first_composer_utilisation", "train util. epoch 1"), ("final_composer_utilisation", "train util. final")])
    table("Prototype collapse", [
        ("prototype_effective_count", "effective prototypes"), ("prototype_count", "prototypes"),
        ("prototype_within_class_utilisation", "within-class prototype util."), ("prototype_assignment_entropy_bits", "assignment H"),
        ("prototype_cell_info_frac", "prototype I(Y;cell|X)/H"), ("prototype_within_class_mean_distance", "within-class mean distance"),
        ("prototype_within_class_min_distance", "within-class min distance"), ("prototype_indistinguishable_pairs", "pairs < 0.05"),
        ("first_prototype_within_class_mean_distance", "distance epoch 1"), ("prototype_mean_distance", "all-pairs mean distance")])
    table("Expert collapse, redundancy and information", [
        ("expert1_within_obs_effective_fraction", "expert 1 within-obs effective clones"),
        ("expert2_within_obs_effective_fraction", "expert 2"), ("expert1_cell_info_frac", "expert 1 info"),
        ("expert2_cell_info_frac", "expert 2 info"), ("pair_cell_info_frac", "pair info"), ("redundancy", "redundancy"),
        ("expert1_transition_row_entropy_bits", "expert 1 T row H"), ("mono_cell_info_frac", "monolith info")])
    table("Functional dependence (lesion = observation-compatible uniform expert beliefs)", [
        ("lesion1_composer_tv", "Δbelief TV lesion 1"), ("lesion2_composer_tv", "lesion 2"), ("lesion_both_composer_tv", "both"),
        ("composer_cell_info_frac", "info intact"), ("lesion1_composer_cell_info_frac", "info lesion 1"),
        ("lesion2_composer_cell_info_frac", "info lesion 2"), ("lesion_both_composer_cell_info_frac", "info both"),
        ("composer_position_accuracy", "decoded position acc. intact"), ("lesion_both_composer_position_accuracy", "acc. both lesioned"),
        ("lesion1_composer_canonical_action_tv", "TV lesion 1"), ("lesion_both_composer_canonical_action_tv", "TV both"),
        ("composer_nll_bits", "NLL intact"), ("lesion1_composer_nll_bits", "NLL lesion 1"), ("lesion_both_composer_nll_bits", "NLL both")])
    table("Abstract dynamics (frozen calibration alignment; identification criteria unchanged)", [
        ("expert1_best", "expert 1"), ("expert2_best", "expert 2"), ("top_best", "top representation"),
        ("expert1_row_tv", "expert 1 row TV"), ("expert2_row_tv", "expert 2 row TV"), ("expert1_col_info", "expert 1 col info"),
        ("expert2_col_info", "expert 2 col info"), ("top_row_tv", "top row TV"), ("top_col_tv", "top col TV"),
        ("top_col_info", "top col info"), ("top_corner_region_tv", "top corner-region TV"),
        ("top_horizontal_boundary_distance_tv", "top h-boundary TV")])
    (args.output / "results.md").write_text("\n".join(L) + "\n")
    print(f"Wrote {args.output / 'results.md'}")


if __name__ == "__main__":
    main()
