"""Phase 12 report: underallocated continuous composer over factorised row / column experts.

Reads deep_cscg_factor_eval.py output for a --composer-clones run, the shared dynamics evaluation (historical
monolith / product-readout baselines), the Phase 10 study (40-clone reproduction check) and benchmark.json.

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_underalloc_report.py \
    --run results/diagnostics/deep_cscg_underalloc_l23_v1 --dynamics results/diagnostics/deep_cscg_l23_dynamics_v1 \
    --phase10 results/diagnostics/deep_cscg_factor_l23_v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CAPS = (9, 16, 23, 30, 40)
EXPERT_ARMS = {"nll_fF_cat": "observation-only", "nll_fA_cat": "random E2E", "nll_fB_cat": "frozen pretrained",
               "nll_fE_cat": "oracle"}
CONTEXT = ("nll_fA_cat", "nll_fB_cat", "nll_fE_cat")
MONO_ARMS = {"nll_mono_k": "monolith, same allocation", "nll_mono_fm": "monolith, matched to whole stack"}
HISTORICAL = {"mono_gt": ("NLL monolith (GT 40)", 6400), "jepa_mono": ("JEPA monolith (GT 40)", 6400),
              "nll_mono_pm": ("NLL monolith (56, matched to Phase 8 stack)", 12544),
              "jepa_mono_pm": ("JEPA monolith (56, matched to Phase 8 stack)", 12544),
              "mono_matched": ("NLL monolith (135, matched to early product)", 72900),
              "readout_product": ("NLL product readout, full-obs experts", 6272)}
HORIZONS = (1, 2, 4, 8)


def fmt(v, p=3):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{p}f}"


def arr(v):
    return np.asarray([np.nan if x is None else x for x in v], dtype=float)


def ms(v, p=3):
    a = arr(v); a = a[np.isfinite(a)]
    return "–" if not len(a) else f"{a.mean():.{p}f} ± {a.std(ddof=1) if len(a) > 1 else 0.:.{p}f}"


def ps(v, p=3):
    return " / ".join(fmt(x, p) if x is not None else "–" for x in v)


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]


def paired(x, y, better="lower", p=4):
    """x − y per seed, mean, count where x is better."""
    d = arr(x) - arr(y); ok = np.isfinite(d)
    if not ok.any():
        return ["–", "–", "–"]
    wins = int(((d < 0) if better == "lower" else (d > 0))[ok].sum())
    return [ps([None if not np.isfinite(v) else float(v) for v in d], p), f"{np.nanmean(d):+.{p}f}", f"{wins}/{int(ok.sum())}"]


def load_eval(run, steps):
    """(K, arm, seed) -> case for a factor-eval directory (K = None for Phase 10 layout / pretrain / oracle)."""
    out = {}
    if run is None or not (run / "eval").exists():
        return out
    for f in sorted((run / "eval").glob(f"level=*/seed=*/steps={steps}/**/case.json")):
        d = json.loads(f.read_text()); parts = d["arm"].split("/")
        out[(int(parts[0].split("=")[1]) if len(parts) == 2 else None, parts[-1], d["seed"])] = d
    return out


def followups(args, cases, seeds, L):
    """Sections 14-17: conditional follow-ups (pretrained E2E / unfreezing, prototype sensitivity, 480 epochs,
    random full-observation experts)."""
    def g(src, K, arm, key):
        return [src.get((K, arm, s), {}).get(key) for s in seeds]
    p10 = load_eval(args.phase10, args.steps)
    fu = load_eval(args.followup, args.steps)
    if fu:
        L += ["## 14. Follow-up: pretrained experts trained end to end (C) and unfrozen at epoch 60 (D)", "",
              "K = 40 rows are Phase 10's own C / D arms (same code path, reproduced exactly at K = 40 for A/B/E/F).", ""]
        rows = []
        for K in (23, 30, 40):
            for arm, nm in (("nll_fB_cat", "frozen (B)"), ("nll_fC_cat", "E2E from start (C)"), ("nll_fD_cat", "unfreeze at 60 (D)")):
                src = (fu if arm != "nll_fB_cat" else cases) if K != 40 else (p10 if arm != "nll_fB_cat" else cases)
                KK = None if (K == 40 and arm != "nll_fB_cat") else K
                v = g(src, KK, arm, "composer_nll_bits")
                if not any(x is not None for x in v):
                    continue
                d = arr(v) - arr(g(cases, K, "nll_fF_cat", "composer_nll_bits"))
                al = []
                for sd in seeds:
                    tr = src.get((KK, arm, sd), {}).get("training", [])
                    al += [t.get("alignment_expert2") for t in tr if t.get("alignment_expert2") is not None][-1:]
                rows.append([K, nm, ms(v, 4), ps(v, 4), f"{-np.nanmean(d):+.4f}", ms(g(src, KK, arm, "expert1_row_tv")),
                             ms(g(src, KK, arm, "expert2_col_tv")),
                             " / ".join(f"{a}/{b}" for a, b in zip(g(src, KK, arm, "expert1_best"), g(src, KK, arm, "expert2_best"))),
                             ms(g(src, KK, arm, "joint_nll_bits"), 4), ms(al), ms(g(src, KK, arm, "composer_caldecoded_position_accuracy"))])
        L += table(["K", "pretrained experts", "composer NLL", "per seed", "Δ_context vs obs-only", "row TV", "col TV",
                    "identified", "expert product NLL", "final alignment (col expert)", "cal-decoded position"], rows)
    pf = load_eval(args.protofull, args.steps)
    if pf:
        L += ["## 15. Follow-up: prototype-allocation sensitivity at K = 23 (one prototype per clone vs P_o = max(2, ⌈K_o/2⌉))", ""]
        rows = []
        for arm, nm in (("nll_fF_cat", "observation-only"), ("nll_fB_cat", "frozen pretrained"), ("nll_fE_cat", "oracle")):
            h, f = g(cases, 23, arm, "composer_nll_bits"), g(pf, 23, arm, "composer_nll_bits")
            rows.append([nm, ms(h, 4), ms(f, 4), *paired(f, h), ms(g(pf, 23, arm, "prototype_count"), 0)])
        dh = arr(g(cases, 23, "nll_fF_cat", "composer_nll_bits")) - arr(g(cases, 23, "nll_fE_cat", "composer_nll_bits"))
        dfu = arr(g(pf, 23, "nll_fF_cat", "composer_nll_bits")) - arr(g(pf, 23, "nll_fE_cat", "composer_nll_bits"))
        db = arr(g(cases, 23, "nll_fF_cat", "composer_nll_bits")) - arr(g(cases, 23, "nll_fB_cat", "composer_nll_bits"))
        dbf = arr(g(pf, 23, "nll_fF_cat", "composer_nll_bits")) - arr(g(pf, 23, "nll_fB_cat", "composer_nll_bits"))
        L += table(["experts", "NLL (half rule, P = 17)", "NLL (one per clone, P = 23)", "full − half per seed", "mean", "full better",
                    "prototypes"], rows)
        L += [f"Δ_context (oracle): half rule {np.nanmean(dh):+.4f}, one per clone {np.nanmean(dfu):+.4f}; "
              f"(pretrained): half {np.nanmean(db):+.4f}, one per clone {np.nanmean(dbf):+.4f}.", ""]
    lg = load_eval(args.long480, args.steps)
    if lg:
        L += ["## 16. Follow-up: 480 epochs (same N = 5000 data: more optimisation, no more experience)", ""]
        rows = []
        for K in (23, 30):
            for arm, nm in (("nll_fF_cat", "observation-only"), ("nll_fB_cat", "frozen pretrained"), ("nll_fE_cat", "oracle"),
                            ("nll_mono_k", "monolith, same allocation"), ("nll_mono_fm", "monolith, matched")):
                key = "nll_bits" if arm.startswith("nll_mono") else "composer_nll_bits"
                a, b = g(cases, K, arm, key), g(lg, K, arm, key)
                ctx = ""
                if arm in ("nll_fB_cat", "nll_fE_cat"):
                    ctx = (f"{np.nanmean(arr(g(cases, K, 'nll_fF_cat', key)) - arr(a)):+.4f} → "
                           f"{np.nanmean(arr(g(lg, K, 'nll_fF_cat', key)) - arr(b)):+.4f}")
                rows.append([K, nm, ms(a, 4), ms(b, 4), ps(b, 4), *paired(b, a), ctx])
        L += table(["K", "configuration", "NLL 120 epochs", "NLL 480 epochs", "per seed (480)", "480 − 120 per seed", "mean",
                    "480 better", "Δ_context 120 → 480"], rows)
        rows = []
        for K in (23, 30):
            for arm in ("nll_fB_cat", "nll_fE_cat"):
                for ref, nm in (("nll_mono_k", "same-allocation monolith"), ("nll_mono_fm", "matched monolith")):
                    rows.append([K, EXPERT_ARMS[arm], nm + " (480 epochs)", *paired(g(lg, K, arm, "composer_nll_bits"), g(lg, K, ref, "nll_bits"))])
        L += table(["K", "experts", "versus", "per seed", "mean", "composer better"], rows)
    if args.fullobs:
        rows_fo = {}
        for f in sorted(args.fullobs.glob(f"level=23/seed=*/steps={args.steps}/*/row.json")):
            r = json.loads(f.read_text()); rows_fo[(r["arm"], r["seed"])] = r
        if args.phase8:
            for f in sorted(args.phase8.glob(f"level=23/seed=*/steps={args.steps}/nll_ccomp_obsK*/row.json")):
                r = json.loads(f.read_text()); rows_fo[(r["arm"], r["seed"])] = r
        L += ["## 17. Follow-up: random full-observation experts (original Deep-CSCG experts, 28 clones each, end to end)", "",
              "Same composer allocations and prototype rule; '_fixed' = both experts replaced by observation-only beliefs "
              "(same input dimensionality). K = 40 from the Phase 8 study (nll_ccomp_obsK, ceil(K_o/2) prototypes = same rule).", ""]
        rows = []
        for K, arm in ((16, "nll_ccomp_k16"), (23, "nll_ccomp_k23"), (30, "nll_ccomp_k30"), (40, "nll_ccomp_obsK")):
            e = [rows_fo.get((arm, s), {}).get("composer_nll_bits") for s in seeds]
            o = [rows_fo.get((arm + "_fixed", s), {}).get("composer_nll_bits") for s in seeds]
            if not any(x is not None for x in e):
                continue
            d = arr(o) - arr(e)
            rows.append([K, ms(o, 4), ms(e, 4), ps([None if not np.isfinite(x) else float(x) for x in d], 4), f"{np.nanmean(d):+.4f}",
                         f"{int((d > 0).sum())}/{int(np.isfinite(d).sum())}", ms([rows_fo.get((arm, s), {}).get("nll_bits") for s in seeds], 4),
                         ms([rows_fo.get((arm, s), {}).get("contextual_dependence") for s in seeds]),
                         ms([rows_fo.get((arm, s), {}).get("parameters") for s in seeds], 0)])
        L += table(["K", "observation-only NLL", "expert NLL", "Δ_context per seed", "mean Δ_context", "seeds > 0",
                    "expert product (PoE) NLL", "contextual dependence", "total params"], rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True); p.add_argument("--dynamics", type=Path, required=True)
    p.add_argument("--phase10", type=Path); p.add_argument("--followup", type=Path); p.add_argument("--protofull", type=Path)
    p.add_argument("--long480", type=Path); p.add_argument("--fullobs", type=Path); p.add_argument("--phase8", type=Path)
    p.add_argument("--steps", type=int, default=5000); p.add_argument("--output", type=Path)
    args = p.parse_args(); run = args.run.resolve(); out = (args.output or run / f"report_N{args.steps}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    cases = {}
    for f in sorted((run / "eval").glob(f"level=*/seed=*/steps={args.steps}/**/case.json")):
        d = json.loads(f.read_text())
        parts = d["arm"].split("/")
        K = int(parts[0].split("=")[1]) if len(parts) == 2 else None
        cases[(K, parts[-1], d["seed"])] = d
    rows_raw = {}
    for f in sorted(run.glob(f"level=*/seed=*/steps={args.steps}/composer=*/*/row.json")):
        r = json.loads(f.read_text()); rows_raw[(int(f.parent.parent.name.split("=")[1]), f.parent.name, r["seed"])] = r
    dyn = {}
    for f in sorted(args.dynamics.resolve().glob(f"level=23/seed=*/steps={args.steps}/*/case.json")):
        d = json.loads(f.read_text()); dyn[(d["arm"], d["seed"])] = d
    seeds = sorted({s for *_, s in cases})
    manifest = json.loads((run / "experiment.json").read_text())

    def g(K, arm, key):
        return [cases.get((K, arm, s), {}).get(key) for s in seeds]

    def gr(K, arm, key):
        return [rows_raw.get((K, arm, s), {}).get(key) for s in seeds]

    def gd(arm, key):
        return [dyn.get((arm, s), {}).get(key) for s in seeds]

    have = lambda K, arm: any((K, arm, s) in cases for s in seeds)          # noqa: E731
    flat = [dict({k: v for k, v in d.items() if not isinstance(v, (list, dict))}, composer=K, arm_name=a)
            for (K, a, s), d in cases.items()]
    pd.DataFrame(flat).to_csv(out / "cases.csv", index=False)
    L = [f"# Phase 12: underallocated continuous composer — level 23, N={args.steps}, seeds {seeds}", "",
         "Composer = continuous CSCG (Gaussian prototypes, σ² = 0.5, concatenated expert beliefs, raw-observation anchoring), "
         "trained with its own causal next-observation NLL only, 120 epochs. Experts: row (N/S channel, 5 clones) and column "
         "(E/W channel, 8 clones). Expert configurations: observation-only (uniform within channel class), random E2E, "
         "frozen Phase 10 pretrained checkpoints (linked, not retrained), oracle factor dynamics (frozen). Mean ± SD, then per seed. "
         "NLL in bits on the 10 × 500 held-out walks (seed 10000). 'cal-decoded' = soft decoder P(cell | state) fitted on the "
         "calibration walks (seed 20000) and applied to the held-out walks; the same decoder is used for every representation.", ""]
    # 0. configuration
    L += ["## 0. Configuration", ""]
    rows = []
    for K in CAPS:
        a = manifest.get("allocations", {}).get(str(K)); pr = manifest.get("prototypes", {}).get(str(K))
        r = rows_raw.get((K, "nll_fA_cat", seeds[0]), {})
        rf = rows_raw.get((K, "nll_fB_cat", seeds[0]), {})
        mk = rows_raw.get((K, "nll_mono_k", seeds[0]), {}); mf = rows_raw.get((K, "nll_mono_fm", seeds[0]), {})
        rows.append([K, a, pr, sum(pr) if pr else "–", r.get("parameters_composer_transition"), r.get("parameters_composer_emission"),
                     r.get("parameters"), rf.get("trainable_parameters", "–"), rf.get("frozen_parameters", "–"),
                     f"{sum(mk.get('mono_clones', []))} / {mk.get('parameters')}", f"{sum(mf.get('mono_clones', []))} / {mf.get('parameters')}"])
    L += table(["K", "clone allocation", "prototype allocation", "P", "composer T params", "emission params", "total (random E2E)",
                "trainable (frozen experts)", "frozen", "same-allocation monolith clones / params", "matched monolith clones / params"], rows)
    L += ["Expert transition parameters: row 4·5² = 100, column 4·8² = 256 (356). Observation-only arms carry the (unused) expert "
          "tensors in 'total'; their effective model is the composer alone (composer T + emission parameters).", ""]
    rows = []
    for K in CAPS:
        for arm in ("nll_fF_cat", "nll_fA_cat", "nll_fB_cat", "nll_fE_cat"):
            ie = gr(K, arm, "initial_emission")
            if not any(ie):
                continue
            pick = lambda k: [x.get(k) if x else None for x in ie]                          # noqa: E731
            rows.append([K, EXPERT_ARMS[arm], ms(pick("prototype_mean_distance")), ms(pick("prototype_within_class_mean_distance")),
                         ms(pick("evidence_only_tv")), ms(pick("evidence_shift_tv")), ms(pick("prior_shift_tv")), ms(pick("llr_range_nats"))])
    L += ["Initial (untrained) continuous emission statistics on 2 held-out walks (classes with > 1 composer clone only; "
          "none exist at K = 9):", ""]
    L += table(["K", "experts", "prototype mean dist", "within-class dist", "evidence-only TV", "evidence shift TV", "prior shift TV",
                "LLR range (nats)"], rows)

    # 1. main composer table
    L += ["## 1. Composer prediction and explicit composer dynamics", ""]
    rows = []
    for K in CAPS:
        for arm, nm in EXPERT_ARMS.items():
            if not have(K, arm):
                continue
            rows.append([K, nm, ms(g(K, arm, "composer_nll_bits"), 4), ps(g(K, arm, "composer_nll_bits"), 4),
                         ms(g(K, arm, "composer_analytical_canonical_action_tv")), ms(g(K, arm, "composer_analytical_canonical_nonself_tv")),
                         ms(g(K, arm, "composer_analytical_canonical_purity")), ms(g(K, arm, "composer_analytical_effective_states"), 1),
                         ms(g(K, arm, "composer_cell_info_frac")), ms(g(K, arm, "composer_caldecoded_position_accuracy")),
                         ms(g(K, arm, "composer_within_class_utilisation")), ms(g(K, arm, "prototype_effective_count"), 1),
                         ms(g(K, arm, "prototype_within_class_mean_distance")), ms(g(K, arm, "composer_evidence_shift_tv")),
                         ms(g(K, arm, "composer_prior_shift_tv"))])
        for arm, nm in MONO_ARMS.items():
            if have(K, arm):
                rows.append([K, nm + f" ({int(np.nanmean(arr(g(K, arm, 'mono_clones'))))} clones)", ms(g(K, arm, "nll_bits"), 4),
                             ps(g(K, arm, "nll_bits"), 4), ms(g(K, arm, "mono_analytical_canonical_action_tv")),
                             ms(g(K, arm, "mono_analytical_canonical_nonself_tv")), ms(g(K, arm, "mono_analytical_canonical_purity")),
                             ms(g(K, arm, "mono_analytical_effective_states"), 1), ms(g(K, arm, "mono_cell_info_frac")),
                             ms(g(K, arm, "mono_caldecoded_position_accuracy")), "–", "–", "–", "–", "–"])
    L += table(["K", "configuration", "NLL", "per seed", "composer TV", "no-self TV", "purity", "effective states", "cell info",
                "cal-decoded position acc", "clone utilisation", "prototypes used (eff.)", "within-class proto dist",
                "evidence shift TV", "prior shift TV"], rows)

    # 2. contextual benefit
    L += ["## 2. Contextual benefit Δ_context(K) = L_obs-only(K) − L_expert(K) (positive = expert context helps)", "",
          "Open-loop / localisation benefits are expert − observation-only (positive = helps). Observation-only has no full-stack "
          "open loop (no expert dynamics), so the open-loop benefit uses the observation-only composer-only open loop as its "
          "reference (the best that configuration can do).", ""]
    rows = []; ctx_plot = {}
    for K in CAPS:
        for arm in CONTEXT:
            if not have(K, arm) or not have(K, "nll_fF_cat"):
                continue
            dn = arr(g(K, "nll_fF_cat", "composer_nll_bits")) - arr(g(K, arm, "composer_nll_bits"))
            ctx_plot.setdefault(arm, []).append((K, dn))
            do = arr(g(K, arm, "open8_composer_fullstack_position_accuracy")) - arr(g(K, "nll_fF_cat", "open8_composer_position_accuracy"))
            dc_ = arr(g(K, arm, "open8_composer_position_accuracy")) - arr(g(K, "nll_fF_cat", "open8_composer_position_accuracy"))
            dl = arr(g(K, arm, "composer_caldecoded_position_accuracy")) - arr(g(K, "nll_fF_cat", "composer_caldecoded_position_accuracy"))
            di = arr(g(K, arm, "composer_cell_info_frac")) - arr(g(K, "nll_fF_cat", "composer_cell_info_frac"))
            rows.append([K, EXPERT_ARMS[arm], ps(list(dn), 4), f"{np.nanmean(dn):+.4f}", f"{int((dn > 0).sum())}/{len(dn)}",
                         f"{100 * np.nanmean(dn / arr(g(K, 'nll_fF_cat', 'composer_nll_bits'))):+.1f}%",
                         ms(g(K, arm, "composer_nll_bits"), 4), f"{np.nanmean(do):+.3f}", f"{np.nanmean(dc_):+.3f}",
                         f"{np.nanmean(dl):+.3f}", f"{np.nanmean(di):+.3f}"])
    L += table(["K", "experts", "Δ NLL per seed", "mean Δ NLL", "seeds > 0", "relative", "absolute NLL (expert arm)",
                "Δ open-8 acc (full stack)", "Δ open-8 acc (composer only)", "Δ cal-decoded position", "Δ cell info"], rows)

    # 3. expert product references
    L += ["## 3. Expert-product references (no composer) and composer versus its own input", ""]
    rows = []
    for arm, nm in (("pretrain", "pretrained row × column product"), ("oracle", "oracle row × column product")):
        rows.append([nm, ms(g(None, arm, "joint_nll_bits"), 4), ps(g(None, arm, "joint_nll_bits"), 4),
                     ms(g(None, arm, "joint_analytical_canonical_action_tv")), ms(g(None, arm, "joint_cell_info_frac")),
                     ms(g(None, arm, "joint_caldecoded_position_accuracy")),
                     " / ".join(ms(g(None, arm, f"open{h}_joint_position_accuracy")) for h in HORIZONS), 356])
    L += table(["model", "NLL", "per seed", "joint TV (T_row ⊗ T_col)", "cell info", "cal-decoded position acc",
                "open-loop position acc h = 1 / 2 / 4 / 8", "parameters"], rows)
    rows = []
    for K in CAPS:
        for arm in CONTEXT:
            if not have(K, arm):
                continue
            dn = arr(g(K, arm, "composer_nll_bits")) - arr(g(K, arm, "joint_nll_bits"))
            rows.append([K, EXPERT_ARMS[arm], ms(g(K, arm, "composer_nll_bits"), 4), ms(g(K, arm, "joint_nll_bits"), 4),
                         f"{np.nanmean(dn):+.4f}", f"{int((dn < 0).sum())}/{len(dn)}",
                         ms(g(K, arm, "joint_analytical_canonical_action_tv")), ms(g(K, arm, "composer_analytical_canonical_action_tv"))])
    L += ["Composer NLL versus the product of the very experts it reads (seeds where the composer is better):", ""]
    L += table(["K", "experts", "composer NLL", "expert product NLL", "composer − product", "composer better", "expert joint TV",
                "composer TV"], rows)

    # 4. distributed representation
    L += ["## 4. Distributed representation (information available vs accessible)", "",
          "input joint = row ⊗ column beliefs the composer received; composer = composer filtered beliefs; distributed = "
          "row ⊗ column ⊗ composer (diagnostic soft assignment over layer-state tuples: no learned head, no transition tensor). "
          "Cal-decoded position accuracy is out-of-sample; plug-in cell information is biased upward for large dimensions "
          "(distributed has 40·K states).", ""]
    rows = []
    for K in CAPS:
        for arm, nm in EXPERT_ARMS.items():
            if not have(K, arm):
                continue
            rows.append([K, nm, ms(g(K, arm, "input_joint_caldecoded_position_accuracy")), ms(g(K, arm, "composer_caldecoded_position_accuracy")),
                         ms(g(K, arm, "distributed_caldecoded_position_accuracy")),
                         f"{np.nanmean(arr(g(K, arm, 'distributed_caldecoded_position_accuracy')) - arr(g(K, arm, 'input_joint_caldecoded_position_accuracy'))):+.3f}",
                         ms(g(K, arm, "input_joint_plugin_cell_info_frac")), ms(g(K, arm, "composer_plugin_cell_info_frac")),
                         ms(g(K, arm, "distributed_plugin_cell_info_frac")),
                         ms(g(K, arm, "composer_caldecoded_row_accuracy")), ms(g(K, arm, "composer_caldecoded_col_accuracy"))])
    L += table(["K", "experts", "input joint pos acc", "composer pos acc", "distributed pos acc", "distributed − input joint",
                "input joint info", "composer info", "distributed info", "composer row acc", "composer col acc"], rows)

    # 5. experts
    L += ["## 5. Experts (row expert vs row abstraction, column expert vs column abstraction)", ""]
    rows = []
    for K, arm, nm in [(None, "pretrain", "pretrained (no composer)"), (None, "oracle", "oracle (no composer)")] + \
            [(K, "nll_fA_cat", f"random E2E, K={K}") for K in CAPS]:
        if not have(K, arm):
            continue
        rows.append([nm, ms(g(K, arm, "expert1_row_tv")), ms(g(K, arm, "expert2_col_tv")), ms(g(K, arm, "expert1_row_info_given_channel")),
                     ms(g(K, arm, "expert2_col_info_given_channel")),
                     " / ".join(f"{a}/{b}" for a, b in zip(g(K, arm, "expert1_best"), g(K, arm, "expert2_best"))),
                     ms(g(K, arm, "joint_analytical_canonical_action_tv")), ms(g(K, arm, "joint_cell_info_frac")),
                     ms(g(K, arm, "redundancy")), ms(g(K, arm, "complementarity")), ms(g(K, arm, "expert1_utilisation")),
                     ms(g(K, arm, "expert2_utilisation")), ms(g(K, arm, "joint_nll_bits"), 4)])
    L += table(["experts", "row TV", "col TV", "row info | channel", "col info | channel", "identified (row/col per seed)",
                "product TV", "product cell info", "redundancy", "complementarity", "row util", "col util", "product NLL"], rows)

    # 6. open loop
    L += ["## 6. Open-loop position accuracy (h = 1 / 2 / 4 / 8)", "",
          "composer-only = composer belief propagated by its own T; full stack = experts propagated by their T, predicted "
          "beliefs used as continuous evidence for the composer at every step without a raw mask (approximate: predicted "
          "lower-layer beliefs are not independent evidence); product = the experts' own product T_row ⊗ T_col. "
          "No future observation (or mask) is used.", ""]
    rows = []
    for K in CAPS:
        for arm, nm in EXPERT_ARMS.items():
            if not have(K, arm):
                continue
            rows.append([K, nm, " / ".join(fmt(np.nanmean(arr(g(K, arm, f"open{h}_composer_position_accuracy")))) for h in HORIZONS),
                         " / ".join(fmt(np.nanmean(arr(g(K, arm, f"open{h}_composer_fullstack_position_accuracy")))) for h in HORIZONS),
                         " / ".join(fmt(np.nanmean(arr(g(K, arm, f"open{h}_joint_position_accuracy")))) for h in HORIZONS)])
        for arm, nm in MONO_ARMS.items():
            if have(K, arm):
                rows.append([K, nm, " / ".join(fmt(np.nanmean(arr(g(K, arm, f"open{h}_mono_position_accuracy")))) for h in HORIZONS), "–", "–"])
    L += table(["K", "configuration", "composer-only", "full stack", "expert product"], rows)

    # 7. lesions
    L += ["## 7. Lesions (expert beliefs replaced by observation-compatible uniform beliefs)", ""]
    rows = []
    for K in CAPS:
        for arm in CONTEXT:
            if not have(K, arm):
                continue
            base = arr(g(K, arm, "composer_nll_bits"))
            cells = [K, EXPERT_ARMS[arm], ms(list(base), 4)]
            for les in ("lesion1", "lesion2", "lesion_both"):
                cells.append(f"{np.nanmean(arr(g(K, arm, f'{les}_composer_nll_bits')) - base):+.4f}")
            cells += [ms(g(K, arm, "lesion_both_composer_tv")),
                      f"{np.nanmean(arr(g(K, arm, 'lesion_both_composer_cell_info_frac')) - arr(g(K, arm, 'composer_cell_info_frac'))):+.3f}",
                      f"{np.nanmean(arr(g(K, arm, 'composer_lesion_both_position_localisation')) - arr(g(K, arm, 'composer_position_localisation'))):+.3f}",
                      f"{np.nanmean(arr(g(K, arm, 'open8_composer_lesion_both_position_accuracy')) - arr(g(K, arm, 'open8_composer_position_accuracy'))):+.3f}",
                      f"{np.nanmean(arr(g(K, arm, 'lesion_both_composer_canonical_action_tv')) - arr(g(K, arm, 'composer_analytical_canonical_action_tv'))):+.3f}"]
            rows.append(cells)
    L += table(["K", "experts", "intact NLL", "Δ NLL row lesion", "Δ NLL col lesion", "Δ NLL both", "belief TV (both)",
                "Δ cell info (both)", "Δ localisation (both)", "Δ open-8 composer-only (both)", "Δ composer TV (both)"], rows)

    # 8. training dynamics (random E2E)
    L += ["## 8. Random end-to-end training dynamics (2 held-out walks × 80 steps for the monitors)", "",
          "contextual dependence = relative change of the gradient on the row expert's beliefs when the column expert's beliefs "
          "are redistributed within their observation classes; evidence shift = TV(prior, posterior) of the composer at "
          "multi-clone classes; prior shift = TV(uniform, prior).", ""]
    rows = []
    for K in CAPS:
        for s in seeds:
            d = cases.get((K, "nll_fA_cat", s))
            if not d:
                continue
            traj = {t["epoch"]: t for t in d.get("trajectory", [])}
            for t in d.get("training", []):
                if t["epoch"] in (1, 10, 30, 60, 120):
                    tr = traj.get(t["epoch"], {})
                    rows.append([K, s, t["epoch"], fmt(t.get("train_nll_bits"), 4), fmt(t.get("grad_expert1"), 4), fmt(t.get("grad_expert2"), 4),
                                 fmt(t.get("grad_composer_transition"), 4), fmt(t.get("monitor_contextual_dependence")),
                                 fmt(t.get("monitor_evidence_shift_tv")), fmt(t.get("monitor_prior_shift_tv")),
                                 fmt(tr.get("expert1_tv")), fmt(tr.get("expert2_tv")), fmt(tr.get("joint_tv"))])
    L += table(["K", "seed", "epoch", "train NLL", "|g| row expert", "|g| col expert", "|g| composer T", "contextual dep.",
                "evidence shift", "prior shift", "row TV", "col TV", "product TV"], rows)
    rows = []
    for K in CAPS:
        for arm, nm in list(EXPERT_ARMS.items()):
            if not have(K, arm):
                continue
            rel = []
            for s in seeds:
                h = {t["epoch"]: t["train_nll_bits"] for t in cases.get((K, arm, s), {}).get("training", [])}
                if 100 in h and 120 in h:
                    rel.append(h[100] - h[120])
            rows.append([K, nm, ms(rel, 4), ms(gr(K, arm, "train_seconds"), 0)])
    L += ["Convergence: training NLL decrease over the last 20 epochs (bits; > 0 = still improving):", ""]
    L += table(["K", "experts", "NLL(100) − NLL(120)", "train seconds (parallel, load-dependent)"], rows)

    # 9. paired comparisons
    L += ["## 9. Paired differences (x − y; NLL: lower better)", ""]
    rows = []
    for K in CAPS:
        for arm in CONTEXT:
            if not have(K, arm):
                continue
            for ref, rn, key in (("nll_mono_k", "same-allocation monolith", "nll_bits"), ("nll_mono_fm", "matched monolith", "nll_bits")):
                if have(K, ref):
                    rows.append([K, EXPERT_ARMS[arm], rn, *paired(g(K, arm, "composer_nll_bits"), g(K, ref, key))])
            if K != 40 and have(40, arm):
                rows.append([K, EXPERT_ARMS[arm], "same experts, K = 40", *paired(g(K, arm, "composer_nll_bits"), g(40, arm, "composer_nll_bits"))])
            rows.append([K, EXPERT_ARMS[arm], "expert product (its own experts)", *paired(g(K, arm, "composer_nll_bits"), g(K, arm, "joint_nll_bits"))])
            for hm in ("mono_gt", "jepa_mono"):
                rows.append([K, EXPERT_ARMS[arm], HISTORICAL[hm][0], *paired(g(K, arm, "composer_nll_bits"), gd(hm, "model_nll_bits"))])
    L += table(["K", "experts", "versus", "per seed", "mean", "x better"], rows)

    # 10. frontier
    L += ["## 10. Parameter–performance frontier (total parameters, frozen included)", ""]
    front = []
    for K in CAPS:
        for arm, nm in EXPERT_ARMS.items():
            if have(K, arm):
                tot = np.nanmean(arr(g(K, arm, "parameters")))
                if arm == "nll_fF_cat":
                    tot = tot - 356
                front.append(dict(model=f"composer K={K}, {nm}", family=nm, K=K, total=tot, trainable=np.nanmean(arr(g(K, arm, "trainable_parameters"))) if arm != "nll_fF_cat" else tot,
                                  nll=np.nanmean(arr(g(K, arm, "composer_nll_bits"))), nll_sd=np.nanstd(arr(g(K, arm, "composer_nll_bits")), ddof=1),
                                  open8=np.nanmean(arr(g(K, arm, "open8_composer_fullstack_position_accuracy" if arm != "nll_fF_cat" else "open8_composer_position_accuracy"))),
                                  loc=np.nanmean(arr(g(K, arm, "composer_caldecoded_position_accuracy"))),
                                  tv=np.nanmean(arr(g(K, arm, "composer_analytical_canonical_action_tv"))),
                                  seconds=np.nanmean(arr(gr(K, arm, "train_seconds")))))
        for arm, nm in MONO_ARMS.items():
            if have(K, arm):
                front.append(dict(model=f"{nm}, K={K}", family=nm, K=K, total=np.nanmean(arr(g(K, arm, "parameters"))),
                                  trainable=np.nanmean(arr(g(K, arm, "parameters"))), nll=np.nanmean(arr(g(K, arm, "nll_bits"))),
                                  nll_sd=np.nanstd(arr(g(K, arm, "nll_bits")), ddof=1),
                                  open8=np.nanmean(arr(g(K, arm, "open8_mono_position_accuracy"))),
                                  loc=np.nanmean(arr(g(K, arm, "mono_caldecoded_position_accuracy"))),
                                  tv=np.nanmean(arr(g(K, arm, "mono_analytical_canonical_action_tv"))),
                                  seconds=np.nanmean(arr(gr(K, arm, "train_seconds")))))
    for arm, nm in (("pretrain", "pretrained product (no composer)"), ("oracle", "oracle product (no composer)")):
        front.append(dict(model=nm, family="expert product", K=0, total=356, trainable=0 if arm == "oracle" else 356,
                          nll=np.nanmean(arr(g(None, arm, "joint_nll_bits"))), nll_sd=np.nanstd(arr(g(None, arm, "joint_nll_bits")), ddof=1),
                          open8=np.nanmean(arr(g(None, arm, "open8_joint_position_accuracy"))),
                          loc=np.nanmean(arr(g(None, arm, "joint_caldecoded_position_accuracy"))),
                          tv=np.nanmean(arr(g(None, arm, "joint_analytical_canonical_action_tv"))), seconds=np.nan))
    for arm, (nm, n) in HISTORICAL.items():
        if any(gd(arm, "model_nll_bits")):
            pref = "joint_cond" if arm == "readout_product" else "mono"
            front.append(dict(model=nm, family="historical", K=np.nan, total=n, trainable=n, nll=np.nanmean(arr(gd(arm, "model_nll_bits"))),
                              nll_sd=np.nanstd(arr(gd(arm, "model_nll_bits")), ddof=1),
                              open8=np.nanmean(arr(gd(arm, f"open8_{pref}_position_accuracy"))), loc=np.nan,
                              tv=np.nanmean(arr(gd(arm, f"{pref}_analytical_canonical_action_tv"))), seconds=np.nan))
    F = pd.DataFrame(front).sort_values("total")
    F.to_csv(out / "frontier.csv", index=False)
    L += table(["model", "total params", "trainable", "NLL", "open-8 acc", "cal-decoded position", "TV"],
               [[r.model, int(r.total), int(r.trainable), f"{r.nll:.4f} ± {r.nll_sd:.4f}", fmt(r.open8), fmt(r.loc), fmt(r.tv)]
                for r in F.itertuples()])
    L += ["Open-8: composer arms use the full-stack open loop (observation-only: composer-only); monoliths their own T; expert "
          "products T_row ⊗ T_col; historical rows from the shared dynamics evaluation.", ""]
    # plots
    colours = {"observation-only": "#7f7f7f", "random E2E": "#d62728", "frozen pretrained": "#1f77b4", "oracle": "#2ca02c",
               "monolith, same allocation": "#9467bd", "monolith, matched to whole stack": "#ff7f0e", "expert product": "#17becf",
               "historical": "#000000"}
    for key, label, fn in (("nll", "held-out NLL (bits)", "frontier_nll.png"), ("open8", "open-loop position accuracy, h = 8", "frontier_open8.png"),
                           ("loc", "cal-decoded position accuracy", "frontier_localisation.png"), ("tv", "transition TV (top layer)", "frontier_tv.png")):
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for fam, sub in F.groupby("family", sort=False):
            sub = sub.sort_values("total")
            ax.plot(sub["total"], sub[key], "o-" if fam not in ("historical", "expert product") else "s", color=colours.get(fam, "k"), label=fam)
            for r in sub.itertuples():
                if fam not in ("historical", "expert product") and np.isfinite(getattr(r, key)):
                    ax.annotate(str(int(r.K)), (r.total, getattr(r, key)), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_xscale("log"); ax.set_xlabel("total parameters (log)"); ax.set_ylabel(label); ax.grid(alpha=.3); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out / fn, dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for fam, sub in F[np.isfinite(F["seconds"])].groupby("family", sort=False):
        ax.plot(sub["seconds"], sub["nll"], "o", color=colours.get(fam, "k"), label=fam)
    ax.set_xlabel("training seconds (parallel workers; indicative only)"); ax.set_ylabel("held-out NLL (bits)"); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "time_vs_nll.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for arm, pts in ctx_plot.items():
        Ks = [k for k, _ in pts]; m = [np.nanmean(d) for _, d in pts]; sd = [np.nanstd(d, ddof=1) for _, d in pts]
        ax.errorbar(Ks, m, yerr=sd, marker="o", capsize=3, color=colours[EXPERT_ARMS[arm]], label=EXPERT_ARMS[arm])
        for k, d in pts:
            ax.scatter([k] * len(d), d, s=10, color=colours[EXPERT_ARMS[arm]], alpha=.4)
    ax.axhline(0, color="k", lw=.8); ax.set_xlabel("composer clones K"); ax.set_ylabel("Δ_context NLL = L_obs-only − L_expert (bits)")
    ax.set_xticks(CAPS); ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(out / "context_benefit.png", dpi=130); plt.close(fig)
    L += ["Plots: frontier_nll.png, frontier_open8.png, frontier_localisation.png, frontier_tv.png, time_vs_nll.png, context_benefit.png.", ""]

    # 11. nine-clone verification
    L += ["## 11. Nine-clone limiting case (verification)", ""]
    arms9 = [a for a in EXPERT_ARMS if have(9, a)]
    if arms9:
        ref = arr(g(9, "nll_fF_cat", "composer_nll_bits"))
        rows = [[EXPERT_ARMS[a], ps(g(9, a, "composer_nll_bits"), 6), f"{np.nanmax(np.abs(arr(g(9, a, 'composer_nll_bits')) - ref)):.2e}",
                 ms(g(9, a, "contextual_dependence"), 4),
                 fmt(max((t.get("grad_expert1", 0.) or 0.) + (t.get("grad_expert2", 0.) or 0.)
                         for s in seeds for t in cases.get((9, a, s), {}).get("training", [])) if a == "nll_fA_cat" else None, 6),
                 fmt(np.nanmax(np.abs(arr(g(9, a, "lesion_both_composer_nll_bits")) - arr(g(9, a, "composer_nll_bits")))), 6)]
                for a in arms9]
        L += table(["experts", "NLL per seed", "max |Δ| vs observation-only", "trained contextual dependence",
                    "max expert gradient norm (training)", "max |Δ NLL| when both lesioned"], rows)
        L += ["Frozen-pretrained and oracle K = 9 arms are outside the brief's matrix; they are included only as this check.", ""]

    # 12. reproduction
    if args.phase10:
        L += ["## 12. K = 40 reproduction of Phase 10 (retrained here with the same code path, seeds, data and initialisation)", ""]
        rows = []
        for arm in list(EXPERT_ARMS) + ["nll_mono_fm"]:
            for s in seeds:
                f = args.phase10 / f"level=23/seed={s}/steps={args.steps}/{arm}/row.json"
                if f.exists() and (40, arm, s) in rows_raw:
                    a_, b_ = json.loads(f.read_text())["nll_bits"], rows_raw[(40, arm, s)]["nll_bits"]
                    rows.append([arm, s, f"{a_:.10f}", f"{b_:.10f}", f"{abs(a_ - b_):.1e}"])
        L += table(["arm", "seed", "Phase 10 NLL", "Phase 12 NLL", "|Δ|"], rows)

    # 13. benchmark
    bf = run / "benchmark.json"
    if bf.exists():
        B = json.loads(bf.read_text())
        L += ["## 13. Computational cost (controlled benchmark, one fresh process per configuration, 1 thread)", ""]
        L += table(["configuration", "total params", "trainable", "transition params", "top-layer states", "s / training window",
                    "inference ms / step", "RSS increase (MB)", "peak RSS (MB)"],
                   [[b["config"], b["total_parameters"], b["trainable_parameters"], b["transition_parameters"], b["top_layer_states"],
                     f"{b['seconds_per_window']:.4f}", f"{b['inference_ms_per_step']:.3f}", f"{b['rss_increase_during_training_mb']:.0f}",
                     f"{b['peak_rss_mb']:.0f}"] for b in B])
    followups(args, cases, seeds, L)
    (out / "results.md").write_text("\n".join(L))
    print(f"wrote {out / 'results.md'}")


if __name__ == "__main__":
    main()
