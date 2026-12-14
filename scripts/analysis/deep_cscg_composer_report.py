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
NLL_ARMS = [("mono_gt", "nll", "1 NLL monolith GT (40)"), ("nll_mono_ci", "nllc", "1' NLL monolith GT, composer init"),
            ("nll_mono_pm", "nllc", "2 NLL monolith matched to composer (56)"), ("mono_matched", "nll", "2' NLL monolith matched to product (135)"),
            ("readout_product", "nll", "3 NLL product readout"), ("product", "nll", "4 NLL discrete composer (pairs)"),
            ("nll_ccomp_obs1", "nllc", "5 NLL cont. composer, 1 proto/class"),
            ("nll_ccomp_obsK", "nllc", "6 NLL cont. composer, 23 protos"),
            ("nll_ccomp_obsK_fixed", "nllc", "6c NLL cont. composer, observation-only experts"),
            ("jepa_mono", "jepa", "7 JEPA monolith GT (40)"), ("jepa_mono_ci", "nllc", "7' JEPA monolith GT, composer init"),
            ("jepa_mono_pm", "nllc", "8 JEPA monolith matched to composer (56)"),
            ("jepa_mono_matched", "composition", "8' JEPA monolith matched (135)"),
            ("jepa_ccomp_obs1", "composer", "9 JEPA cont. composer, 1 proto/class"),
            ("jepa_ccomp_obsK", "composer", "10 JEPA cont. composer, 23 protos")]
PAIRS = [("nll_ccomp_obsK", "nll_ccomp_obs1", "6 − 5 (contextual prototypes vs monolith-equivalent control)"),
         ("nll_ccomp_obsK", "nll_mono_pm", "6 − 2 (vs composer-matched monolith)"),
         ("nll_ccomp_obsK", "product", "6 − 4 (vs fixed-product discrete composer)"),
         ("nll_ccomp_obsK", "nll_ccomp_obsK_fixed", "6 − 6c (trained experts vs observation-only experts)"),
         ("nll_ccomp_obsK", "jepa_ccomp_obsK", "6 − 10 (NLL vs JEPA, same architecture)"),
         ("nll_ccomp_obs1", "jepa_ccomp_obs1", "5 − 9 (NLL vs JEPA, monolith-equivalent)"),
         ("nll_ccomp_obs1", "nll_mono_ci", "5 − 1' (exact-equivalence check, NLL)"),
         ("jepa_ccomp_obs1", "jepa_mono_ci", "9 − 7' (exact-equivalence check, JEPA)"),
         ("product", "readout_product", "4 − 3 (discrete composer vs product readout)")]
PRODUCT_ARMS = [("nll_mono_ci", "nllc", "NLL monolith GT (40), composer init"),
                ("nll_mono_pm", "nllc", "NLL monolith matched to composer (56)"),
                ("mono_matched", "nll", "NLL monolith matched to product (135)"),
                ("readout_product", "nll", "NLL original product readout"),
                ("product", "nll", "NLL fixed-product discrete composer"),
                ("nll_ccomp_obs1", "nllc", "NLL composer, 1 proto/class (= monolith)"),
                ("nll_ccomp_obsK", "nllc", "NLL composer, concatenated input"),
                ("nll_pcomp_obsK", "pc", "NLL composer, product input, σ²=0.5"),
                ("nll_pcomp_obsK_bw", "pc", "NLL composer, product input, σ²=0.0346"),
                ("nll_ccomp_obsK_fixed", "nllc", "NLL composer, observation-only experts"),
                ("nll_pcomp_obsK_fixed", "pc", "NLL product σ²=0.5, observation-only experts"),
                ("nll_pcomp_obsK_bw_fixed", "pc", "NLL product σ²=0.0346, observation-only experts"),
                ("jepa_mono_ci", "nllc", "JEPA monolith GT (40), composer init"),
                ("jepa_mono_pm", "nllc", "JEPA monolith matched to composer (56)"),
                ("jepa_mono_matched", "composition", "JEPA monolith matched (135)"),
                ("jepa_compatible", "jepa", "JEPA fixed product (compatible)"),
                ("jepa_unrestricted", "jepa", "JEPA fixed product (unrestricted)"),
                ("jepa_ccomp_obs1", "composer", "JEPA composer, 1 proto/class (= monolith)"),
                ("jepa_ccomp_obsK", "composer", "JEPA composer, concatenated input"),
                ("jepa_pcomp_obsK", "pc", "JEPA composer, product input, σ²=0.5"),
                ("jepa_pcomp_obsK_bw", "pc", "JEPA composer, product input, σ²=0.0346")]
PRODUCT_PAIRS = [("nll_pcomp_obsK", "nll_ccomp_obsK", "NLL product σ²=0.5 − concatenation"),
                 ("nll_pcomp_obsK_bw", "nll_ccomp_obsK", "NLL product σ²=0.0346 − concatenation"),
                 ("jepa_pcomp_obsK", "jepa_ccomp_obsK", "JEPA product σ²=0.5 − concatenation"),
                 ("jepa_pcomp_obsK_bw", "jepa_ccomp_obsK", "JEPA product σ²=0.0346 − concatenation"),
                 ("nll_pcomp_obsK_bw", "nll_pcomp_obsK", "NLL matched − unmatched bandwidth"),
                 ("jepa_pcomp_obsK_bw", "jepa_pcomp_obsK", "JEPA matched − unmatched bandwidth"),
                 ("nll_pcomp_obsK", "nll_ccomp_obs1", "NLL product σ²=0.5 − monolith-equivalent"),
                 ("nll_pcomp_obsK_bw", "nll_ccomp_obs1", "NLL product σ²=0.0346 − monolith-equivalent"),
                 ("jepa_pcomp_obsK", "jepa_ccomp_obs1", "JEPA product σ²=0.5 − monolith-equivalent"),
                 ("jepa_pcomp_obsK_bw", "jepa_ccomp_obs1", "JEPA product σ²=0.0346 − monolith-equivalent"),
                 ("nll_pcomp_obsK", "nll_mono_pm", "NLL product σ²=0.5 − matched monolith (56)"),
                 ("nll_pcomp_obsK_bw", "nll_mono_pm", "NLL product σ²=0.0346 − matched monolith (56)"),
                 ("jepa_pcomp_obsK", "jepa_mono_pm", "JEPA product σ²=0.5 − matched monolith (56)"),
                 ("jepa_pcomp_obsK_bw", "jepa_mono_pm", "JEPA product σ²=0.0346 − matched monolith (56)"),
                 ("nll_pcomp_obsK", "nll_pcomp_obsK_fixed", "NLL product σ²=0.5 − its observation-only control"),
                 ("nll_pcomp_obsK_bw", "nll_pcomp_obsK_bw_fixed", "NLL product σ²=0.0346 − its observation-only control"),
                 ("nll_pcomp_obsK", "nll_ccomp_obsK_fixed", "NLL product σ²=0.5 − concat observation-only control"),
                 ("nll_pcomp_obsK", "readout_product", "NLL product σ²=0.5 − original product readout"),
                 ("nll_pcomp_obsK_bw", "readout_product", "NLL product σ²=0.0346 − original product readout"),
                 ("nll_pcomp_obsK", "jepa_pcomp_obsK", "product σ²=0.5: NLL − JEPA"),
                 ("nll_pcomp_obsK_bw", "jepa_pcomp_obsK_bw", "product σ²=0.0346: NLL − JEPA")]
PAIR_METRICS = [("heldout_nll_bits", "held-out NLL"), ("top_canonical_action_tv", "top TV"),
                ("top_canonical_nonself_tv", "non-self TV"), ("composer_cell_info_frac", "info"),
                ("open8_top", "open h=8"), ("composer_context16_position_accuracy", "k=16 acc."),
                ("expert1_tv", "expert 1 TV"), ("expert2_tv", "expert 2 TV")]
LABEL = {a: l for a, _, l in ARMS + NLL_ARMS + PRODUCT_ARMS}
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
    p.add_argument("--composer-nll-run", type=Path, help="observation-NLL composer run (variant nll)")
    p.add_argument("--product-run", type=Path, help="product-input composer run (variant product)")
    p.add_argument("--variant", choices=("jepa", "nll", "product"), default="jepa")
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
    runs = dict(nll=args.nll_run, jepa=args.jepa_run, composition=args.composition_run, composer=args.composer_run,
                nllc=args.composer_nll_run, pc=args.product_run)
    arms = dict(jepa=ARMS, nll=NLL_ARMS, product=PRODUCT_ARMS)[args.variant]
    pairs = PRODUCT_PAIRS if args.variant == "product" else PAIRS
    rows = []
    for arm, source, _ in arms:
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
            arch = dyn.ALIAS.get(arm, arm)
            if (arch.startswith("mono") or arch == "product") and r["composer_nll_bits"] is None:
                r["composer_nll_bits"] = row["nll_bits"]
            r["heldout_nll_bits"] = r["composer_nll_bits"] if r["composer_nll_bits"] is not None else row["nll_bits"]
            r["train_nll_bits"] = row.get("train_nll_bits", row.get("final_train_nll_bits"))
            model = dyn.build_model(arch, np.load(case / "tensors.npz"), capacity, len(vocabulary), seed)
            r.update(jr.collapse_metrics(model, arch, walks, len(positions)))
            d = {}
            if (args.dynamics / sub / "case.json").exists():
                d = json.loads((args.dynamics / sub / "case.json").read_text())
            is_comp = arm in dyn.COMPOSER_ARMS or arch == "product"
            rep = "mono" if arch.startswith("mono") else ("composer" if is_comp else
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
                r["composer_cell_info_frac"] = r.get("mono_cell_info_frac") if rep == "mono" else d.get("composed_cell_info_frac")
            for h in dyn.HORIZONS:
                r[f"open{h}_top"] = d.get(f"open{h}_{rep}_position_accuracy")
                r[f"open{h}_fullstack"] = d.get(f"open{h}_composer_fullstack_position_accuracy",
                                                d.get(f"open{h}_composed_propagated_position_accuracy"))
                r[f"open{h}_composer_obs_nll"] = d.get(f"open{h}_composer_obs_nll_bits", d.get(f"open{h}_mono_obs_nll_bits"))
                for les in ("lesion1", "lesion2", "lesion_both"):
                    r[f"open{h}_{les}"] = d.get(f"open{h}_composer_{les}_position_accuracy")
            for les in ("lesion1", "lesion2", "lesion_both"):
                r[f"{les}_top_tv"] = d.get(f"composer_{les}_analytical_canonical_action_tv")
            if is_comp and d:
                cm = (dyn.product_composer(model, capacity, len(vocabulary), seed) if arch == "product" else
                      dyn.load_composer(case, row, model, capacity, len(vocabulary), seed))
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
                for les in ("lesion1", "lesion2", "lesion_both"):
                    if f"composer_{les}" in a:
                        r[f"{les}_best"] = a[f"composer_{les}"]["best"]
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
        for arm, _, label in arms:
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
    if args.variant in ("nll", "product"):
        L[0] = (f"# CSCG composer under observation NLL vs JEPA — level {args.level}, N = {args.steps}, seeds {args.seeds}\n"
                if args.variant == "nll" else
                f"# Continuous composer: Cartesian-product vs concatenated input — level {args.level}, N = {args.steps}, "
                f"seeds {args.seeds}\n")
        L.append("\n## Paired comparisons (per seed: A − B; lower is better for NLL and TV)\n")
        L.append("| comparison | " + " | ".join(m[1] for m in PAIR_METRICS) + " |")
        L.append("|" + " --- |" * (1 + len(PAIR_METRICS)))
        for a1, a2, label in pairs:
            q1 = df[df.arm == a1].set_index("seed"); q2 = df[df.arm == a2].set_index("seed")
            common = q1.index.intersection(q2.index)
            if not len(common):
                continue
            cells = []
            for m, _ in PAIR_METRICS:
                if m not in df or q1.loc[common, m].isna().any() or q2.loc[common, m].isna().any():
                    cells.append("—"); continue
                dlt = (q1.loc[common, m].astype(float) - q2.loc[common, m].astype(float)).values
                cells.append(" / ".join(f"{v:+.3f}" for v in dlt))
            L.append(f"| {label} | " + " | ".join(cells) + " |")
        L.append("\n## Per-seed values\n")
        per = [("heldout_nll_bits", "held-out NLL"), ("train_nll_bits", "train NLL"), ("top_canonical_action_tv", "top TV"),
               ("expert1_tv", "expert 1 TV"), ("expert2_tv", "expert 2 TV"), ("composer_cell_info_frac", "info"),
               ("open8_top", "open h=8"), ("lesion_both_composer_tv", "Δbelief both lesioned")]
        L.append("| arm | " + " | ".join(p_[1] for p_ in per) + " |"); L.append("|" + " --- |" * (1 + len(per)))
        for arm, _, label in arms:
            q = df[df.arm == arm].sort_values("seed")
            if q.empty:
                continue
            L.append(f"| {label} | " + " | ".join(
                " / ".join("—" if (c not in q or pd.isna(v)) else f"{float(v):.3f}" for v in (q[c] if c in q else [None] * len(q)))
                for c, _ in per) + " |")
    table("Capacity and cost", [("parameters_expert1", "expert 1"), ("parameters_expert2", "expert 2"),
                                ("parameters_composer_transition", "composer T"), ("parameters_composer_emission", "prototype params"),
                                ("parameters_composition", "stateless composition"), ("parameters", "total"),
                                ("composer_clones", "composer clones"), ("prototypes", "prototypes"), ("adam_steps", "Adam steps"),
                                ("train_seconds", "train s")])
    table("Objective and coupling", [("train_nll_bits", "final train NLL (bits)"), ("heldout_nll_bits", "held-out NLL (bits)"),
                                     ("train_loss", "final loss"), ("train_latent_kl", "latent part"),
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
    table("Continuous evidence versus recurrent prior (aliased steps; TV within the observed class)", [
        ("composer_evidence_shift_tv", "TV(prior, posterior)"), ("composer_prior_shift_tv", "TV(uniform, prior)"),
        ("composer_evidence_only_tv", "TV(uniform, evidence)"), ("composer_llr_range_nats", "within-class prototype LLR range (nats)")],
          "Evidence shift: how far the experts' evidence moves the composer belief given its transition prior. Prior shift: "
          "how much the recurrent prior says beyond observation identity. Evidence only: what the evidence alone says.\n")
    table("Lesions: open loop and abstraction identification", [
        ("lesion1_top_tv", "TV lesion 1"), ("lesion2_top_tv", "TV lesion 2"), ("lesion_both_top_tv", "TV both"),
        ("open8_top", "open h=8 intact"), ("open8_lesion1", "open h=8 lesion 1"), ("open8_lesion2", "lesion 2"),
        ("open8_lesion_both", "both"), ("top_best", "abstraction intact"), ("lesion1_best", "lesion 1"),
        ("lesion2_best", "lesion 2"), ("lesion_both_best", "both")],
          "Lesioned representations keep the composer's transition tensor; only the filtered beliefs change.\n")
    table("Functional dependence (lesion = observation-compatible uniform expert beliefs)", [
        ("lesion1_composer_tv", "Δbelief TV lesion 1"), ("lesion2_composer_tv", "lesion 2"), ("lesion_both_composer_tv", "both"),
        ("composer_cell_info_frac", "info intact"), ("lesion1_composer_cell_info_frac", "info lesion 1"),
        ("lesion2_composer_cell_info_frac", "info lesion 2"), ("lesion_both_composer_cell_info_frac", "info both"),
        ("composer_position_accuracy", "decoded position acc. intact"), ("lesion_both_composer_position_accuracy", "acc. both lesioned"),
        ("lesion1_composer_canonical_action_tv", "TV lesion 1"), ("lesion_both_composer_canonical_action_tv", "TV both"),
        ("composer_nll_bits", "NLL intact"), ("lesion1_composer_nll_bits", "NLL lesion 1"),
        ("lesion2_composer_nll_bits", "NLL lesion 2"), ("lesion_both_composer_nll_bits", "NLL both")])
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
