"""Phase 13 report: four single-sensor experts, their product and the layer-wise output CSCG.

Reads deep_cscg_sensory_eval.py output (main run, 480-epoch extension), the first-layer diagnostic, the cost benchmark,
and Phase 12 references (two-expert products per seed, best Phase 12 composer, historical monoliths, costs).

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_sensory_report.py --run results/diagnostics/deep_cscg_sensory_l23_v1 \
    --long480 results/diagnostics/deep_cscg_sensory_long480_l23 --phase12 ../deep-cscg-plan/results/diagnostics
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SENSORS = ("north", "south", "east", "west")
HORIZONS = (1, 2, 4, 8)
VARIANT_LABEL = dict(pre="frozen pretrained", ora="frozen oracle", rnd="random E2E", rnd2="random E2E, 2x epochs",
                     obs="observation-only", preft="pretrained, E2E refined")
ARM_LETTER = {"nll_spre_k23": "E", "nll_spre_k40": "F", "nll_sora_k23": "G", "nll_sora_k40": "H", "nll_srnd_k23": "I",
              "nll_srnd_k40": "J", "nll_sobs_k23": "K", "nll_sobs_k40": "L"}


def fmt(v, p=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return f"{v:,}"
    if isinstance(v, (float, np.floating)):
        return f"{v:.{p}f}"
    return str(v)


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def imean(xs):
    m = mean(xs)
    return None if m is None else int(round(m))


def per_seed(vals, p=3):
    return " / ".join(fmt(v, p) for v in vals)


def paired(x, y, p=3):
    """x - y per seed, mean, and count of seeds with x < y (x better when lower)."""
    if any(v is None for v in list(x) + list(y)):
        return "–", "–", "–"
    d = np.asarray(x) - np.asarray(y)
    return per_seed(d, p), fmt(float(d.mean()), p), f"{int((d < 0).sum())}/{len(d)}"


def load(root, seeds, steps, level=23):
    out = {}
    for s in seeds:
        base = root / f"level={level}" / f"seed={s}" / f"steps={steps}"
        if not base.exists():
            continue
        for case in base.rglob("case.json"):
            arm = str(case.parent.relative_to(base))
            out.setdefault(arm, {})[s] = json.loads(case.read_text())
    return out


def g(cases, arm, key, seeds):
    return [cases.get(arm, {}).get(s, {}).get(key) for s in seeds]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True); p.add_argument("--long480", type=Path); p.add_argument("--phase12", type=Path)
    p.add_argument("--steps", type=int, default=5000); p.add_argument("--output", type=Path)
    args = p.parse_args()
    run = args.run.resolve(); out_dir = (args.output or run / f"report_N{args.steps}").resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((run / "experiment.json").read_text()); seeds = manifest["seeds"]
    C = load(run / "eval", seeds, args.steps)
    L4 = load(args.long480.resolve() / "eval", seeds, args.steps) if args.long480 else {}
    P12 = args.phase12.resolve() if args.phase12 else None
    two = load(P12 / "deep_cscg_underalloc_l23_v1" / "eval", seeds, args.steps) if P12 else {}
    proto = load(P12 / "deep_cscg_underalloc_protofull_l23" / "eval", seeds, args.steps) if P12 else {}
    lines = ["# Phase 13: four-channel sensory factorisation and layer-wise learning — results", "",
             f"Level 23, N = {args.steps}, p = {manifest['rand_prob']}, seeds {seeds}. Per-seed values are listed seed 0 / 1 / 2.",
             "Held-out walks: seed 10000 (10 × 500 steps); calibration walks: seed 20000. NLL in bits per transition.", ""]

    # ------------------------------------------------------------------ 1. first layer
    lines += ["## 1. First layer: individual sensory experts", "",
              "Abstract TV / no-self TV: canonical action-conditioned TV against the expert's axis abstraction (row for N/S, "
              "column for E/W), alignment fitted on calibration walks. Info: fraction of H(coordinate | own sensor) carried by "
              "the filtered belief. Best: identified abstraction (established thresholds).", ""]
    for arm, label in (("pretrain", "independently pretrained"), ("oracle", "oracle")):
        rows = []
        for s in SENSORS:
            k = lambda m: g(C, arm, f"{s}_{m}", seeds)  # noqa: E731
            rows.append([s, per_seed(k("sensor_nll_bits"), 4), per_seed(k("tv")), per_seed(k("nonself_tv")), per_seed(k("purity")),
                         per_seed(k("concentration")), per_seed(k("info_given_sensor")), per_seed(k("utilisation")),
                         per_seed(k("coverage")), " / ".join(per_seed(k(f"open{h}_accuracy"), 2) for h in (1, 8)),
                         " / ".join(map(str, k("best")))])
        lines += [f"### {label}", ""] + table(["expert", "sensor NLL", "abstract TV", "no-self TV", "purity", "concentration",
                                                 "coord info | sensor", "utilisation", "coverage", "open-1 ; open-8 acc", "best"], rows)
        rows = []
        for nm in ("north_south", "east_west"):
            info = g(C, arm, f"{nm}_axis_info", seeds)
            rows.append([nm, per_seed([i and i["first"] for i in info]), per_seed([i and i["second"] for i in info]),
                         per_seed([i and i["pair"] for i in info]), per_seed(g(C, arm, f"{nm}_axis_redundancy", seeds)),
                         per_seed(g(C, arm, f"{nm}_axis_complementarity", seeds))])
        lines += table(["opposing pair", "axis info (first)", "axis info (second)", "axis info (pair)", "redundancy", "complementarity"], rows)
        if arm == "pretrain":
            rows = [[s] + [per_seed(g(C, arm, f"{s}_open{h}_accuracy", seeds), 2) for h in HORIZONS] for s in SENSORS]
            lines += ["Open-loop coordinate accuracy (pretrained):", ""] + table(["expert"] + [f"h={h}" for h in HORIZONS], rows)
    diag = run / "eval" / "pretrain_diagnostic.json"
    if diag.exists():
        D = json.loads(diag.read_text())
        rows = [[r["seed"], r["kind"], r["steps"], r["epochs"]] + [f"{r[f'{s}_sensor_nll_bits']:.4f} / {r[f'{s}_tv']:.3f} / {r[f'{s}_best']}"
                                                                  for s in SENSORS] + [fmt(r["product_unrestricted_nll_bits"], 4)] for r in D]
        lines += ["### First-layer diagnostic (more optimisation vs more experience; checkpoints not replaced)", "",
                  "Each expert cell: held-out sensor NLL / abstract TV / identified abstraction.", ""] + \
            table(["seed", "kind", "N", "epochs"] + list(SENSORS) + ["product NLL"], rows)
    for arm in ("nll_srnd_k23", "nll_srnd_k40", "nll_srnd2_k23", "nll_srnd2_k40"):
        if arm in C:
            rows = [[s, per_seed(g(C, arm, f"e2e_{s}_tv", seeds)), per_seed(g(C, arm, f"e2e_{s}_info_given_sensor", seeds)),
                     " / ".join(map(str, g(C, arm, f"e2e_{s}_best", seeds)))] for s in SENSORS]
            lines += [f"First layer after end-to-end training, {arm}:", ""] + table(["expert", "abstract TV", "coord info | sensor", "best"], rows)

    # ------------------------------------------------------------------ 2. product
    lines += ["## 2. Product of the four experts (arms A–D) vs the two-expert row × column product", "",
              "Explicit: metrics of the dense Cartesian-product operator (x)_e T_e (canonical argmax alignment). Empirical: "
              "calibration-fitted decoder P(cell | product state), then the action-conditioned cell transitions of the decoded "
              "beliefs. Inconsistent mass: product mass on configurations where N and S (E and W) disagree about the row "
              "(column), calibration hard maps.", ""]
    rows = []
    spec = [("NLL unrestricted (A / C)", "product_unrestricted_nll_bits", 4), ("NLL compatible (B / D)", "product_compatible_nll_bits", 4),
            ("incompatible observation mass", "product_incompatible_mass_mean", 4),
            ("inconsistent latent mass, filtered (any)", "product_inconsistent_calibrated_filtered_any", 4),
            ("  vertical (N vs S)", "product_inconsistent_calibrated_filtered_vertical", 4),
            ("  horizontal (E vs W)", "product_inconsistent_calibrated_filtered_horizontal", 4),
            ("inconsistent latent mass, predicted (any)", "product_inconsistent_calibrated_predicted_any", 4),
            ("calibrated localisation accuracy", "product_caldecoded_position_accuracy", 3),
            ("explicit action TV (canonical)", "product_explicit_canonical_action_tv", 3),
            ("explicit no-self TV (canonical)", "product_explicit_canonical_nonself_tv", 3),
            ("explicit held-out hard-projection TV", "product_explicit_heldout_hard_tv", 3),
            ("empirical decoded TV", "product_empirical_tv", 3), ("empirical decoded no-self TV", "product_empirical_nonself_tv", 3),
            ("cell information", "product_cell_info_frac", 3), ("joint states occupied (of 1,600)", "product_joint_states_occupied", 0),
            ("state coverage (canonical)", "product_explicit_canonical_state_coverage", 3),
            ("redundancy (vertical pair)", "product_vertical_pair_redundancy", 3),
            ("redundancy (horizontal pair)", "product_horizontal_pair_redundancy", 3),
            ("complementarity (all − best single)", "product_complementarity", 3)] + \
        [(f"open-loop h={h} position accuracy", f"open{h}_product_position_accuracy", 3) for h in HORIZONS]
    two_key = {"product_unrestricted_nll_bits": "joint_nll_bits", "product_compatible_nll_bits": "joint_nll_bits",
               "product_caldecoded_position_accuracy": "joint_caldecoded_position_accuracy",
               "product_explicit_canonical_action_tv": "joint_analytical_canonical_action_tv",
               "product_explicit_canonical_nonself_tv": "joint_analytical_canonical_nonself_tv",
               "product_explicit_heldout_hard_tv": "joint_analytical_heldout_hard_tv",
               "product_cell_info_frac": "joint_cell_info_frac", "product_complementarity": "complementarity",
               **{f"open{h}_product_position_accuracy": f"open{h}_joint_position_accuracy" for h in HORIZONS}}
    for name, key, pr in spec:
        def f(v):
            return per_seed(v, pr) if pr else " / ".join(fmt(int(x)) if x is not None else "–" for x in v)
        tk = two_key.get(key)
        rows.append([name, f(g(C, "pretrain", key, seeds)), f(g(two, "pretrain", tk, seeds)) if tk else "–",
                     f(g(C, "oracle", key, seeds)), f(g(two, "oracle", tk, seeds)) if tk else "–"])
    ab = lambda cs, arm, key: " / ".join(str((c or {}).get("abstractions", {}).get(key)) for c in [cs.get(arm, {}).get(s) for s in seeds])  # noqa: E731
    rows.append(["identified abstraction", ab(C, "pretrain", "product"), ab(two, "pretrain", "joint") if two else "–",
                 ab(C, "oracle", "product"), ab(two, "oracle", "joint") if two else "–"])
    lines += table(["metric", "4-expert pretrained", "2-expert pretrained", "4-expert oracle", "2-expert oracle"], rows)
    lines += [f"Oracle: calibration hard maps equal the exact clone coordinates: {g(C, 'oracle', 'product_calibration_map_matches_exact', seeds)}. "
              f"Exact-coordinate inconsistent mass (filtered, any): {per_seed(g(C, 'oracle', 'product_inconsistent_exact_filtered_any', seeds), 4)}. "
              f"TV between the consistency-conditioned oracle product and the exact physical posterior: "
              f"{per_seed(g(C, 'oracle', 'product_consistent_vs_exact_posterior_tv', seeds), 4)} "
              f"(steps with TV > 0.01: {per_seed(g(C, 'oracle', 'product_consistent_vs_exact_posterior_tv_frac_gt_1pct', seeds), 3)}).", ""]
    if two:
        for arm in ("pretrain", "oracle"):
            d, m, w = paired(g(C, arm, "product_unrestricted_nll_bits", seeds), g(two, arm, "joint_nll_bits", seeds), 4)
            lines += [f"- {arm}: 4-expert unrestricted − 2-expert NLL = {d} (mean {m}; 4-expert better on {w} seeds)"]
        lines += [""]
    rows = [[nm] + [per_seed([c and c.get(nm) for c in g(C, arm, "product_cell_info_by_subset", seeds)]) for arm in ("pretrain", "oracle")]
            for nm in ("north", "south", "east", "west", "north_south", "east_west", "all")]
    lines += ["Cell information (fraction of H(cell | observation)) by expert subset:", ""] + table(["subset", "pretrained", "oracle"], rows)

    # ------------------------------------------------------------------ 3. output CSCG
    arms = [a for a in ("nll_spre_k23", "nll_spre_k40", "nll_sora_k23", "nll_sora_k40", "nll_srnd_k23", "nll_srnd_k40",
                        "nll_srnd2_k23", "nll_srnd2_k40", "nll_sobs_k23", "nll_sobs_k40", "nll_spreft_k23", "nll_spreft_k40",
                        "nll_mono_prod", "nll_mono_k23", "nll_mono_k40") if a in C]
    rows = []
    for a in arms:
        nll = g(C, a, "nll_bits", seeds)
        rows.append([ARM_LETTER.get(a, "–"), a, per_seed(nll, 4), fmt(mean(nll), 4), fmt(imean(g(C, a, "parameters", seeds))),
                     fmt(imean(g(C, a, "trainable_parameters", seeds))), per_seed(g(C, a, "composer_caldecoded_position_accuracy", seeds) if not a.startswith("nll_mono") else g(C, a, "mono_caldecoded_position_accuracy", seeds)),
                     per_seed(g(C, a, "composer_analytical_canonical_action_tv", seeds) if not a.startswith("nll_mono") else g(C, a, "mono_analytical_canonical_action_tv", seeds))])
    lines += ["## 3. Output CSCG (arms E–L) and monolith controls", ""] + table(
        ["arm", "case", "NLL per seed", "NLL mean", "total params", "trainable", "calibrated localisation", "composer / mono TV"], rows)
    # composition deltas
    rows = []
    for v, first in (("pre", "pretrain"), ("ora", "oracle")):
        for K in (23, 40):
            a = f"nll_s{v}_k{K}"
            if a not in C:
                continue
            for pname, pkey in (("unrestricted", "product_unrestricted_nll_bits"), ("compatible", "product_compatible_nll_bits")):
                prod = g(C, first, pkey, seeds); out = g(C, a, "nll_bits", seeds)
                d = [pp - oo for pp, oo in zip(prod, out)]
                rows.append([a, pname, per_seed(d, 4), fmt(mean(d), 4), f"{sum(x > 0 for x in d)}/{len(d)}"])
    lines += ["Δ_composition = L_product − L_output (positive: the output CSCG adds predictive value):", ""] + \
        table(["arm", "product", "Δ per seed", "mean", "seeds > 0"], rows)
    rows = []
    for K in (23, 40):
        for v in ("pre", "ora", "rnd", "rnd2"):
            a = f"nll_s{v}_k{K}"; b = f"nll_sobs_k{K}"
            if a in C and b in C:
                d = [y - x for x, y in zip(g(C, a, "nll_bits", seeds), g(C, b, "nll_bits", seeds))]
                rows.append([K, VARIANT_LABEL[v], per_seed(d, 4), fmt(mean(d), 4)])
    lines += ["Expert-context benefit Δ_context = L_observation-only − L_arm:", ""] + table(["K", "first layer", "Δ per seed", "mean"], rows)
    rows = []
    for K in (23, 40):
        for ctrl in ("rnd", "rnd2"):
            a, b = f"nll_spre_k{K}", f"nll_s{ctrl}_k{K}"
            if a in C and b in C:
                d, m, w = paired(g(C, a, "nll_bits", seeds), g(C, b, "nll_bits", seeds), 4)
                rows.append([K, f"frozen pretrained − {VARIANT_LABEL[ctrl]}", d, m, w])
    lines += ["Layer-wise vs end-to-end from random initialisation (negative: layer-wise better):", ""] + \
        table(["K", "comparison", "Δ per seed", "mean", "layer-wise better"], rows)
    # lesions
    rows = []
    for a in [x for x in arms if not x.startswith("nll_mono") and "obs" not in x]:
        rows.append([a] + [per_seed(g(C, a, f"lesion_{l}_delta_nll_bits", seeds), 3) for l in
                           ("north", "south", "east", "west", "north_south", "east_west", "all")])
    lines += ["Lesion sensitivity (Δ NLL when an expert's belief is replaced by the uniform belief over its sensor class):", ""] + \
        table(["arm", "N", "S", "E", "W", "N+S", "E+W", "all"], rows)
    rows = []
    for a in [x for x in arms if not x.startswith("nll_mono")]:
        rows.append([a, per_seed(g(C, a, "composer_cell_info_frac", seeds)), per_seed(g(C, a, "input_product_caldecoded_position_accuracy", seeds)),
                     per_seed(g(C, a, "composer_caldecoded_position_accuracy", seeds)),
                     per_seed(g(C, a, "distributed_hard_caldecoded_position_accuracy", seeds)),
                     per_seed(g(C, a, "open8_composer_position_accuracy", seeds), 2), per_seed(g(C, a, "open8_composer_fullstack_position_accuracy", seeds), 2),
                     per_seed(g(C, a, "prototype_effective_count", seeds), 1), per_seed(g(C, a, "prototype_within_class_mean_distance", seeds), 2)])
    lines += ["Representation, open loop and prototypes:", ""] + table(
        ["arm", "composer cell info", "input-product localisation", "composer localisation", "distributed (hard tuple) localisation",
         "open-8 composer", "open-8 full stack", "effective prototypes (of 23)", "within-class prototype distance"], rows)

    # ------------------------------------------------------------------ 4. 480 epochs
    if L4:
        rows = []
        for a in ("nll_spre_k23", "nll_spre_k40", "nll_sora_k23", "nll_sora_k40", "nll_srnd_k23", "nll_srnd_k40", "nll_sobs_k23", "nll_sobs_k40"):
            if a in L4:
                v120, v480 = g(C, a, "nll_bits", seeds), g(L4, a, "nll_bits", seeds)
                prod = g(C, "pretrain" if "pre" in a else "oracle", "product_unrestricted_nll_bits", seeds) if ("pre" in a or "ora" in a) else [None] * len(seeds)
                rows.append([a, per_seed(v120, 4), per_seed(v480, 4), fmt(mean(v480), 4),
                             per_seed([p_ - o for p_, o in zip(prod, v480)], 4) if prod[0] is not None else "–"])
        lines += ["## 4. 480-epoch extension (output CSCG convergence; matched controls)", ""] + \
            table(["arm", "NLL 120 epochs", "NLL 480 epochs", "mean 480", "Δ_composition (unrestricted) at 480"], rows)
        rows = []
        for K in (23, 40):
            for v in ("pre", "ora", "rnd"):
                a, b = f"nll_s{v}_k{K}", f"nll_sobs_k{K}"
                if a in L4 and b in L4:
                    d = [y - x for x, y in zip(g(L4, a, "nll_bits", seeds), g(L4, b, "nll_bits", seeds))]
                    rows.append([K, VARIANT_LABEL[v], per_seed(d, 4), fmt(mean(d), 4)])
            a, b = f"nll_spre_k{K}", f"nll_srnd_k{K}"
            if a in L4 and b in L4:
                d, m, w = paired(g(L4, a, "nll_bits", seeds), g(L4, b, "nll_bits", seeds), 4)
                rows.append([K, "pretrained − random E2E (paired)", d, m + f" (better {w})"])
        lines += table(["K", "Δ_context at 480 epochs / comparison", "per seed", "mean"], rows)
        curves = {a: g(L4, a, "monitor_curve", seeds) for a in ("nll_sora_k23", "nll_sora_k40", "nll_spre_k40")}
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for a, cs in curves.items():
            for s, c in zip(seeds, cs):
                if c:
                    e, v = zip(*c); ax.plot(e, v, label=f"{a} s{s}", lw=1)
        ax.axhline(mean(g(C, "oracle", "product_unrestricted_nll_bits", seeds)), color="k", ls="--", lw=1, label="oracle product")
        ax.set_xlabel("epoch"); ax.set_ylabel("held-out monitor NLL (bits)"); ax.set_yscale("log"); ax.legend(fontsize=6, ncol=2)
        fig.tight_layout(); fig.savefig(out_dir / "convergence_480.png", dpi=140); plt.close(fig)

    # ------------------------------------------------------------------ 5. parameters and cost
    frontier = []
    def add(name, family, params, nll, trainable=None):
        if params is not None and nll is not None:
            frontier.append(dict(model=name, family=family, total=params, trainable=trainable, nll=nll))
    add("4-expert pretrained product (A)", "4-expert product", 712, mean(g(C, "pretrain", "product_unrestricted_nll_bits", seeds)), 712)
    add("4-expert pretrained product, compatible (B)", "4-expert product", 712, mean(g(C, "pretrain", "product_compatible_nll_bits", seeds)), 712)
    add("4-expert oracle product (C)", "4-expert product", 712, mean(g(C, "oracle", "product_unrestricted_nll_bits", seeds)), 0)
    for a in arms:
        add(f"{ARM_LETTER.get(a, '')} {a}".strip(), "monolith" if a.startswith("nll_mono") else VARIANT_LABEL[a[5:].split('_k')[0]],
            mean(g(C, a, "parameters", seeds)), mean(g(C, a, "nll_bits", seeds)),
            mean(g(C, a, "parameters" if a.startswith("nll_mono") else "trainable_parameters", seeds)))
    for a in L4:
        if a.startswith("nll_s"):
            add(f"{ARM_LETTER.get(a, '')} {a}, 480 epochs".strip(), VARIANT_LABEL[a[5:].split('_k')[0]] + ", 480 epochs",
                mean(g(L4, a, "parameters", seeds)), mean(g(L4, a, "nll_bits", seeds)), mean(g(L4, a, "trainable_parameters", seeds)))
    if two:
        add("2-expert pretrained product", "2-expert product", 356, mean(g(two, "pretrain", "joint_nll_bits", seeds)), 356)
        add("2-expert oracle product", "2-expert product", 356, mean(g(two, "oracle", "joint_nll_bits", seeds)), 0)
    if proto:
        add("best Phase 12 composer (K=23, 23 prototypes, pretrained)", "Phase 12", mean(g(proto, "composer=23/nll_fB_cat", "parameters", seeds)),
            mean(g(proto, "composer=23/nll_fB_cat", "composer_nll_bits", seeds)))
    fcsv = P12 / "deep_cscg_underalloc_l23_v1" / "report_N5000" / "frontier.csv" if P12 else None
    if fcsv and fcsv.exists():
        for r in csv.DictReader(fcsv.open()):
            if r["family"] == "historical":
                add(r["model"], "historical (Phase 8–12)", float(r["total"]), float(r["nll"]), float(r["trainable"]))
    with (out_dir / "frontier.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "family", "total", "trainable", "nll"]); w.writeheader(); w.writerows(frontier)
    rows = [[r["model"], r["family"], fmt(int(r["total"])), fmt(int(r["trainable"])) if r["trainable"] is not None else "–", fmt(r["nll"], 4)]
            for r in sorted(frontier, key=lambda r: r["nll"])]
    lines += ["## 5. Parameter efficiency", "", "Total parameters include frozen experts (stored and used at inference).", ""] + \
        table(["model", "family", "total params", "trainable", "NLL (mean)"], rows)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    fams = sorted({r["family"] for r in frontier})
    for i, fam in enumerate(fams):
        pts = [r for r in frontier if r["family"] == fam]
        ax.scatter([r["total"] for r in pts], [r["nll"] for r in pts], label=fam, s=22, color=plt.cm.tab10(i % 10))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("total parameters"); ax.set_ylabel("held-out NLL (bits)")
    ax.legend(fontsize=7); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(out_dir / "frontier_nll.png", dpi=140); plt.close(fig)
    bench = run / "benchmark.json"
    if bench.exists():
        B = json.loads(bench.read_text())
        rows = [[b["config"], fmt(b["total"]), fmt(b["trainable"]), fmt(b["transition"]), fmt(b["top_states"]),
                 fmt(b["seconds_per_window"] * 1e3, 2) if b["seconds_per_window"] else "–", fmt(b["inference_ms_per_step"], 3),
                 fmt(b["peak_rss_mb"], 0), fmt(b["rss_increase_mb"], 0)] for b in B]
        lines += ["### Computational cost (one process per configuration, single thread)", ""] + table(
            ["configuration", "total params", "trainable", "transition", "top-layer states", "ms / training window",
             "inference ms / step", "peak RSS MB", "RSS increase MB"], rows)
    if P12 and (P12 / "deep_cscg_underalloc_l23_v1" / "benchmark.json").exists():
        B2 = json.loads((P12 / "deep_cscg_underalloc_l23_v1" / "benchmark.json").read_text())
        rows = [[b["config"], fmt(b["total_parameters"]), fmt(b["seconds_per_window"] * 1e3, 2), fmt(b["inference_ms_per_step"], 3),
                 fmt(b["peak_rss_mb"], 0)] for b in B2 if "K=23" in b["config"] or "K=40" in b["config"]]
        lines += ["Phase 12 two-expert costs (same benchmark protocol):", ""] + table(
            ["configuration", "total params", "ms / training window", "inference ms / step", "peak RSS MB"], rows)
    rows = []
    for a in arms:
        if a.startswith("nll_mono"):
            continue
        rows.append([a, per_seed(g(C, a, "pretrain_seconds", seeds), 1), per_seed(g(C, a, "train_seconds", seeds), 1),
                     per_seed(g(C, a, "total_seconds", seeds), 1), fmt(imean(g(C, a, "pretrain_adam_steps", seeds))),
                     fmt(imean(g(C, a, "composer_adam_steps", seeds)))])
    lines += ["Wall-clock training time in the study (8 parallel workers on a loaded machine; use the benchmark for comparisons):", ""] + \
        table(["arm", "pretraining s", "output-CSCG s", "total s", "pretraining Adam steps (4 experts)", "output Adam steps"], rows)
    (out_dir / "results.md").write_text("\n".join(lines))
    print(f"wrote {out_dir / 'results.md'}")


if __name__ == "__main__":
    main()
