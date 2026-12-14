"""Report for multiplicative log-space composition (deep_cscg_logint_eval.py + shared dynamics evaluation).

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_logint_report.py --run results/diagnostics/deep_cscg_logint_l23_v1 \
    --dynamics results/diagnostics/deep_cscg_l23_dynamics_v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = {"jepa_unrestricted": "A unrestricted product", "jepa_compatible": "B emission-compatible product",
        "jepa_logint_l0.1": "C log-space λ=0.1", "jepa_logint_l0.5": "D log-space λ=0.5", "jepa_logint_l1.0": "E log-space λ=1.0",
        "jepa_temp_l0.1": "τ-control matched to C", "jepa_temp_l0.5": "τ-control matched to D", "jepa_temp_l1.0": "τ-control matched to E"}
MONO = {"jepa_mono": "JEPA monolith (GT 40)", "jepa_mono_pm": "JEPA monolith (param-matched)", "mono_gt": "NLL monolith (GT 40)",
        "mono_matched": "NLL monolith (matched)", "readout_product": "NLL product readout (experts)"}


def fmt(v, p=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return f"{v:.{p}f}" if isinstance(v, (float, np.floating)) else str(v)


def ms(x, p=3):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    return "–" if not len(x) else f"{x.mean():.{p}f} ± {x.std(ddof=1) if len(x) > 1 else 0:.{p}f}"


def ps(x, p=3):
    return " / ".join(fmt(v, p) for v in x)


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def main():
    p = argparse.ArgumentParser(); p.add_argument("--run", type=Path, required=True); p.add_argument("--dynamics", type=Path, required=True)
    p.add_argument("--steps", type=int, default=5000); p.add_argument("--output", type=Path)
    args = p.parse_args(); run = args.run.resolve(); out = (args.output or run / f"report_N{args.steps}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    cases = {}
    for f in sorted((run / "eval").glob(f"level=*/seed=*/steps={args.steps}/*/case.json")):
        d = json.loads(f.read_text()); cases[(d["arm"], d["seed"])] = d
    dyn = {}
    for f in sorted(args.dynamics.resolve().glob(f"level=23/seed=*/steps={args.steps}/*/case.json")):
        d = json.loads(f.read_text()); dyn[(d["arm"], d["seed"])] = d
    seeds = sorted({s for _, s in cases})
    arms = [a for a in ARMS if any((a, s) in cases for s in seeds)]
    get = lambda a, k, src=cases: [src.get((a, s), {}).get(k) for s in seeds]
    flat = [{k: v for k, v in d.items() if not isinstance(v, (list, dict))} for d in cases.values()]
    pd.DataFrame(flat).to_csv(out / "cases.csv", index=False)
    L = [f"# Multiplicative log-space composition — level 23, N={args.steps}, seeds {seeds}", "",
         "NLL in bits (held-out). 'coupled NLL' = compatibility-conditioned readout of the coupled joint "
         "(= product-of-experts NLL at λ = 0). joint_cond = T1⊗T2 conditioned on observation compatibility (the "
         "independent operator, product beliefs). coupled = F_λ(b1, b2); its transition metrics use the soft empirical "
         "tensor of the coupled beliefs on calibration walks (no fixed Markov operator exists). Mean ± SD, then per seed.", ""]
    # 1. main
    rows = []
    for a in arms:
        rows.append([ARMS[a], ms(get(a, "coupled_nll_bits"), 4), ps(get(a, "coupled_nll_bits"), 4),
                     ms(get(a, "joint_cond_analytical_canonical_action_tv")), ps(get(a, "joint_cond_analytical_canonical_action_tv")),
                     ms(get(a, "joint_cond_analytical_canonical_nonself_tv")), ms(get(a, "joint_cond_analytical_canonical_purity")),
                     ms(get(a, "joint_cond_cell_info_frac")), ms(get(a, "open8_joint_cond_position_accuracy")),
                     " / ".join(map(str, [cases.get((a, s), {}).get("abstractions", {}).get("joint_cond") for s in seeds])),
                     ms(get(a, "joint_raw_analytical_canonical_action_tv", dyn))])
    for a, nm in MONO.items():
        if any((a, s) in dyn for s in seeds):
            rows.append([nm, ms(get(a, "model_nll_bits", dyn), 4), ps(get(a, "model_nll_bits", dyn), 4),
                         ms(get(a, "mono_analytical_canonical_action_tv", dyn) if a != "readout_product" else get(a, "joint_cond_analytical_canonical_action_tv", dyn)),
                         ps(get(a, "mono_analytical_canonical_action_tv", dyn) if a != "readout_product" else get(a, "joint_cond_analytical_canonical_action_tv", dyn)),
                         ms(get(a, "mono_analytical_canonical_nonself_tv", dyn) if a != "readout_product" else get(a, "joint_cond_analytical_canonical_nonself_tv", dyn)),
                         ms(get(a, "mono_analytical_canonical_purity", dyn) if a != "readout_product" else get(a, "joint_cond_analytical_canonical_purity", dyn)),
                         "–", ms(get(a, "open8_mono_position_accuracy", dyn) if a != "readout_product" else get(a, "open8_joint_cond_position_accuracy", dyn)),
                         "–", "–"])
    L += ["## 1. Joint transition model (independent operator T1⊗T2 | compatibility) and prediction", "",
          table(["arm", "coupled NLL", "per seed", "joint_cond TV", "per seed", "no-self TV", "purity", "cell info", "open-8 acc",
                 "joint_cond identified", "joint_raw TV"], rows), ""]
    # 2. coupled representation
    rows = []
    for a in arms:
        rows.append([ARMS[a], ms(get(a, "coupled_analytical_canonical_action_tv")), ms(get(a, "coupled_analytical_canonical_nonself_tv")),
                     ms(get(a, "coupled_analytical_canonical_purity")), ms(get(a, "coupled_cell_info_frac")),
                     ms(get(a, "coupled_vs_product_belief_tv")), ms(get(a, "coupled_independent_operator_belief_tv")),
                     " / ".join(map(str, [cases.get((a, s), {}).get("abstractions", {}).get("coupled") for s in seeds]))]
                    + [ms(get(a, f"open{h}_coupled_native_position_accuracy")) for h in (1, 2, 4, 8)]
                    + [ms(get(a, f"open{h}_product_native_position_accuracy")) for h in (1, 8)]
                    + [ms(get(a, "open8_coupled_native_obs_nll_bits"), 3), ms(get(a, "open8_product_native_obs_nll_bits"), 3)])
    L += ["## 2. Coupled log-space representation (empirical operator; native open loop = propagate experts, then compose)", "",
          table(["arm", "coupled TV (emp.)", "no-self", "purity", "cell info", "TV(coupled, product) beliefs",
                 "TV(coupled_{t+1}, T_indep coupled_t)", "identified", "native h=1", "h=2", "h=4", "h=8",
                 "product h=1", "product h=8", "native obs NLL h=8", "product obs NLL h=8"], rows), ""]
    # 3. experts
    rows = []
    for a in arms:
        for k in (1, 2):
            det = [cases.get((a, s), {}).get("abstraction_detail", {}).get(f"expert{k}", {}) for s in seeds]
            tvs = lambda n: [d.get("tv", {}).get(n) for d in det]
            info = lambda n: [d.get("info", {}).get(n) for d in det]
            rows.append([ARMS[a], k, ps(get(a, f"expert{k}_canonical_action_tv")),
                         " / ".join(str(cases.get((a, s), {}).get("abstractions", {}).get(f"expert{k}")) for s in seeds),
                         ms(tvs("row")), ms(tvs("col")), ms(tvs("corner_identity")), ms(tvs("boundary_identity")),
                         ms(info("row")), ms(info("col")), ms(get(a, f"expert{k}_cell_info_frac")),
                         ms(get(a, f"expert{k}_within_class_utilisation"), 2),
                         ms(get(a, f"expert{k}_analytical_canonical_state_coverage", dyn), 2)])
    L += ["## 3. Individual experts (17-abstraction identification; TV to row / column / corner / boundary references)", "",
          table(["arm", "expert", "physical TV per seed", "identified", "row TV", "col TV", "corner TV", "boundary TV",
                 "row info", "col info", "cell info", "within-class util.", "state coverage"], rows), ""]
    # 4. interaction diagnostics
    rows = []
    for a in arms:
        rows.append([ARMS[a], ms(get(a, "pred_mutual_information"), 4), ms(get(a, "pred_within_observation_mutual_information"), 4),
                     ms(get(a, "pred_marginal_distortion_1")), ms(get(a, "pred_marginal_distortion_2")),
                     ms(get(a, "pred_expert_entropy_1"), 2), ms(get(a, "pred_expert_entropy_2"), 2), ms(get(a, "pred_joint_entropy"), 2),
                     ms(get(a, "pred_coupled_marginal_entropy_1"), 2), ms(get(a, "pred_within_observation_conditional_entropy"), 2),
                     ms(get(a, "pred_max_joint_probability"), 3), ms(get(a, "teacher_student_entropy_difference"), 2),
                     ms(get(a, "contextual_student"), 3), ms(get(a, "contextual_teacher"), 3), ms(get(a, "cross_gradient_dependence"), 3),
                     ms(get(a, "redundancy"), 2), ms(get(a, "complementarity"), 3), ms(get(a, "coupled_complementarity"), 3)])
    L += ["## 4. Interaction, entropy and coupling diagnostics (test predictions; entropies in nats)", "",
          table(["arm", "MI(Z1;Z2)", "within-obs MI", "marg. distortion 1", "marg. distortion 2", "H expert1", "H expert2", "H joint",
                 "H coupled marg.1", "H within x", "max q", "H teacher − H student", "context. coupling (student)",
                 "context. coupling (teacher)", "cross-gradient dep.", "redundancy", "complementarity", "coupled complementarity"], rows), ""]
    # 5. paired differences
    pairs = [("jepa_logint_l0.1", "jepa_unrestricted"), ("jepa_logint_l0.5", "jepa_unrestricted"), ("jepa_logint_l1.0", "jepa_unrestricted"),
             ("jepa_logint_l0.1", "jepa_compatible"), ("jepa_logint_l0.5", "jepa_compatible"), ("jepa_logint_l1.0", "jepa_compatible"),
             ("jepa_logint_l0.1", "jepa_temp_l0.1"), ("jepa_logint_l0.5", "jepa_temp_l0.5"), ("jepa_logint_l1.0", "jepa_temp_l1.0"),
             ("jepa_temp_l0.5", "jepa_unrestricted"), ("jepa_temp_l1.0", "jepa_unrestricted")]
    metrics = [("coupled_nll_bits", "coupled NLL"), ("joint_cond_analytical_canonical_action_tv", "joint_cond TV"),
               ("coupled_analytical_canonical_action_tv", "coupled TV"), ("open8_coupled_native_position_accuracy", "native open-8 (higher better)"),
               ("joint_cond_cell_info_frac", "joint cell info (higher better)")]
    rows = []
    for x, y in pairs:
        if not all((x, s) in cases and (y, s) in cases for s in seeds):
            continue
        for k, nm in metrics:
            d = np.asarray(get(x, k), float) - np.asarray(get(y, k), float)
            better = (d > 0) if "higher" in nm else (d < 0)
            rows.append([f"{ARMS[x]} − {ARMS[y]}", nm, ps(d, 4), f"{d.mean():+.4f}", f"{int(better.sum())}/{len(d)}"])
    for m, nm in (("jepa_mono", "JEPA monolith (GT 40)"), ("mono_gt", "NLL monolith (GT 40)")):
        for x in ("jepa_logint_l0.1", "jepa_logint_l0.5"):
            if all((m, s) in dyn for s in seeds) and all((x, s) in cases for s in seeds):
                dn = np.asarray(get(x, "coupled_nll_bits"), float) - np.asarray(get(m, "model_nll_bits", dyn), float)
                dt = np.asarray(get(x, "joint_cond_analytical_canonical_action_tv"), float) - np.asarray(get(m, "mono_analytical_canonical_action_tv", dyn), float)
                rows.append([f"{ARMS[x]} − {nm}", "NLL", ps(dn, 4), f"{dn.mean():+.4f}", f"{int((dn < 0).sum())}/{len(dn)}"])
                rows.append([f"{ARMS[x]} − {nm}", "joint_cond TV vs mono TV", ps(dt, 4), f"{dt.mean():+.4f}", f"{int((dt < 0).sum())}/{len(dt)}"])
    L += ["## 5. Paired differences (x − y)", "", table(["comparison", "metric", "per seed", "mean", "x better"], rows), ""]
    # 6. lesions
    rows = []
    for a in arms:
        rows.append([ARMS[a], ms(get(a, "coupled_nll_bits"), 4), ms(get(a, "lesion1_coupled_nll_bits"), 4), ms(get(a, "lesion2_coupled_nll_bits"), 4),
                     ms(get(a, "lesion_both_coupled_nll_bits"), 4), ms(get(a, "lesion1_coupled_belief_tv")), ms(get(a, "lesion2_coupled_belief_tv")),
                     ms(get(a, "coupled_cell_info_frac")), ms(get(a, "lesion1_coupled_cell_info_frac")), ms(get(a, "lesion2_coupled_cell_info_frac")),
                     ms(get(a, "lesion_both_coupled_cell_info_frac")), ms(get(a, "coupled_row_localisation")), ms(get(a, "lesion_both_row_localisation")),
                     ms(get(a, "coupled_col_localisation")), ms(get(a, "lesion_both_col_localisation")),
                     ms(get(a, "open8_coupled_native_position_accuracy")), ms(get(a, "lesion1_open8_native_position_accuracy")),
                     ms(get(a, "lesion2_open8_native_position_accuracy")), ms(get(a, "lesion_both_open8_native_position_accuracy"))])
    L += ["## 6. Lesions (observation-compatible within-class uniform beliefs and predictions)", "",
          table(["arm", "NLL", "−e1", "−e2", "−both", "belief TV −e1", "belief TV −e2", "info", "info −e1", "info −e2", "info −both",
                 "row loc", "row loc −both", "col loc", "col loc −both", "open8", "open8 −e1", "open8 −e2", "open8 −both"], rows), ""]
    # 7. trajectory
    rows = []
    for a in arms:
        for s in seeds:
            tr = cases.get((a, s), {}).get("trajectory") or []
            if not tr:
                continue
            pick = [t for t in tr if t["epoch"] in (0, 10, 30, 60, 120)]
            for t in pick:
                rows.append([ARMS[a], s, t["epoch"], fmt(t.get("contextual_student")), fmt(t.get("cross_gradient_dependence")),
                             f"{t['expert1_best']} / {t['expert2_best']}", fmt(t["expert1_tv"].get("physical")), fmt(t["expert2_tv"].get("physical")),
                             fmt(t["joint_cond_tv"]), fmt(t["joint_cell_info"]), fmt(t["redundancy"], 2)])
    L += ["## 7. Training trajectory (probes every 10 epochs; epochs 0 / 10 / 30 / 60 / 120 shown)", "",
          table(["arm", "seed", "epoch", "context. coupling", "cross-grad dep.", "identified (e1 / e2)", "e1 physical TV", "e2 physical TV",
                 "joint_cond TV", "joint cell info", "redundancy"], rows), ""]
    # 8. cost
    rows = []
    for a in arms:
        rows.append([ARMS[a], fmt(cases.get((a, seeds[0]), {}).get("parameters"), 0), fmt(cases.get((a, seeds[0]), {}).get("transition_parameters"), 0),
                     fmt(cases.get((a, seeds[0]), {}).get("joint_readout_dimension"), 0), ms(get(a, "train_seconds"), 0),
                     ms(get(a, "coupled_inference_ms_per_step"), 3), ms(get(a, "expert_filter_ms_per_step"), 3)])
    L += ["## 8. Parameters and recorded times (training wall time includes per-transition diagnostics for the log-space arms "
          "and was measured under different machine load; see benchmark.md for controlled cost)", "",
          table(["arm", "trainable params", "transition params", "joint readout dim", "train s (recorded)", "coupled inference ms/step",
                 "expert filter ms/step"], rows), ""]
    bench = run / "benchmark.json"
    if bench.exists():
        b = json.loads(bench.read_text())
        L += ["## 9. Controlled computational cost (fresh process per configuration, diagnostics off)", "",
              table(["configuration", "s / training window", "peak RSS MB", "RSS increase MB", "filter ms/step", "trainable params",
                     "transition params", "latent readout dim"],
                    [[r["config"], fmt(r["seconds_per_window"], 4), fmt(r["peak_rss_mb"], 0), fmt(r["rss_increase_during_training_mb"], 1),
                      fmt(r["filter_ms_per_step"], 3), r["trainable_parameters"], r["transition_parameters"], r["latent_readout_dimension"]] for r in b]), ""]
    tm = run / "temperature_match_stats.json"
    if tm.exists():
        L += ["## 10. Temperature matching (training trajectory only)", "",
              table(["seed", "λ", "coupled entropy (bits)", "plain product entropy (bits)", "ratio", "matched τ"],
                    [[r["seed"], r["interaction"], fmt(r["coupled_entropy_bits"], 3), fmt(r["product_entropy_bits"], 3), fmt(r["entropy_ratio"], 3),
                      fmt(r["tau"], 4)] for r in json.loads(tm.read_text())]), ""]
    (out / "results.md").write_text("\n".join(L))
    print(f"wrote {out / 'results.md'}")


if __name__ == "__main__":
    main()
