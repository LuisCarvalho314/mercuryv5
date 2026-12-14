"""Report for the factorised row / column expert study (deep_cscg_factor_eval.py output).

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_factor_report.py --run results/diagnostics/deep_cscg_factor_l23_v1 \
    --previous results/diagnostics/deep_cscg_pcomposer_l23_v1/report_N5000/composer_comparison.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

LABEL = {
    "nll_fA_cat": "A random experts, e2e (cat)", "nll_fA_prod": "A random experts, e2e (prod)",
    "nll_fA2_cat": "A2 random, e2e, 2x epochs (cat)", "nll_fA2_prod": "A2 random, e2e, 2x epochs (prod)",
    "nll_fB_cat": "B pretrained frozen (cat)", "nll_fB_prod": "B pretrained frozen (prod)",
    "nll_fC_cat": "C pretrained e2e (cat)", "nll_fC_prod": "C pretrained e2e (prod)",
    "nll_fD_cat": "D pretrained frozen->unfrozen (cat)", "nll_fD_prod": "D pretrained frozen->unfrozen (prod)",
    "nll_fE_cat": "E oracle frozen (cat)", "nll_fE_prod": "E oracle frozen (prod)",
    "nll_fF_cat": "F observation-only (cat)", "nll_fF_prod": "F observation-only (prod)",
    "nll_mono_fm": "monolith, factor-matched (41)",
    "pretrain": "pretrained row (x) col product, no composer", "oracle": "oracle row (x) col product, no composer",
    "random": "random row (x) col product, no composer",
}
PREVIOUS = {"nll_mono_ci": "prev: monolith GT size (40, composer init)", "nll_mono_pm": "prev: monolith param-matched (56)",
            "readout_product": "prev: product readout (raw-vocab experts)", "nll_ccomp_obsK": "prev: concat composer",
            "nll_pcomp_obsK": "prev: product composer s2=0.5", "nll_pcomp_obsK_fixed": "prev: product obs-only control",
            "nll_ccomp_obs1": "prev: one-prototype composer (= monolith)"}
COMPOSERS = [a for a in LABEL if a.startswith("nll_f")]


def rep_of(arm):
    return "joint" if arm in ("pretrain", "oracle", "random") else ("mono" if arm == "nll_mono_fm" else "composer")


def load(run, steps):
    rows = []
    for f in sorted((run / "eval").glob(f"level=*/seed=*/steps={steps}/*/case.json")):
        d = json.loads(f.read_text()); r = rep_of(d["arm"])
        o = dict(arm=d["arm"], seed=d["seed"], rep=r)
        o["nll"] = d.get("composer_nll_bits") if r == "composer" else d.get("joint_nll_bits") if r == "joint" else d.get("nll_bits")
        for m in ("canonical_action_tv", "canonical_nonself_tv", "canonical_purity", "canonical_clone_utilisation"):
            o[m.replace("canonical_", "")] = d.get(f"{r}_analytical_{m}")
        o["cell_info"] = d.get(f"{r}_cell_info_frac")
        o["row_loc"] = d.get(f"{r}_filtered_row_accuracy"); o["col_loc"] = d.get(f"{r}_filtered_col_accuracy")
        for h in (1, 2, 4, 8):
            o[f"open{h}"] = d.get(f"open{h}_{r}_position_accuracy")
            o[f"open{h}_full"] = d.get(f"open{h}_composer_fullstack_position_accuracy")
        o["abstraction"] = d["abstractions"].get(r)
        for k in ("expert1_row_tv", "expert1_row_nonself_tv", "expert1_orthogonal_stay", "expert1_row_info_given_channel",
                  "expert1_best", "expert2_col_tv", "expert2_col_nonself_tv", "expert2_orthogonal_stay",
                  "expert2_col_info_given_channel", "expert2_best", "expert1_row_purity", "expert2_col_purity",
                  "expert1_row_concentration", "expert2_col_concentration", "expert1_utilisation", "expert2_utilisation",
                  "expert1_channel_nll_bits", "expert2_channel_nll_bits", "expert1_open8_row_accuracy", "expert2_open8_col_accuracy",
                  "joint_nll_bits", "joint_analytical_canonical_action_tv", "joint_cell_info_frac", "redundancy", "complementarity",
                  "parameters", "trainable_parameters", "frozen_parameters", "pretrain_adam_steps", "composer_adam_steps",
                  "train_seconds", "pretrain_seconds", "total_seconds", "environment_samples", "contextual_dependence",
                  "composer_within_class_utilisation", "prototype_effective_count", "prototype_within_class_mean_distance",
                  "prototype_indistinguishable_pairs", "composer_evidence_shift_tv", "composer_prior_shift_tv",
                  "lesion1_composer_nll_bits", "lesion2_composer_nll_bits", "lesion_both_composer_nll_bits",
                  "lesion1_composer_canonical_action_tv", "lesion2_composer_canonical_action_tv", "lesion_both_composer_canonical_action_tv",
                  "lesion1_composer_cell_info_frac", "lesion2_composer_cell_info_frac", "lesion_both_composer_cell_info_frac",
                  "composer_row_localisation", "composer_col_localisation", "composer_lesion_both_row_localisation",
                  "composer_lesion_both_col_localisation", "open8_composer_lesion1_position_accuracy",
                  "open8_composer_lesion2_position_accuracy", "open8_composer_lesion_both_position_accuracy"):
            o[k] = d.get(k)
        o["lesion_abs"] = {k: v for k, v in d["abstractions"].items() if "lesion" in k}
        tr = d.get("trajectory") or []
        if tr:
            o["traj_first"], o["traj_last"] = tr[0], tr[-1]
            o["traj"] = tr
        tg = d.get("training") or []
        if tg:
            o["training"] = tg
        rows.append(o)
    return pd.DataFrame(rows)


def previous(path):
    if not path or not Path(path).exists():
        return pd.DataFrame()
    d = pd.read_csv(path)
    d = d[d.arm.isin(PREVIOUS)].copy()
    tv = np.where(d.rep == "joint_cond", d.get("jointcond_canonical_action_tv"), d.get("top_canonical_action_tv"))
    ns = np.where(d.rep == "joint_cond", d.get("jointcond_canonical_nonself_tv"), d.get("top_canonical_nonself_tv"))
    return pd.DataFrame(dict(arm=d.arm, seed=d.seed, nll=d.heldout_nll_bits, action_tv=tv, nonself_tv=ns,
                             open8=d.get("open8_top"), parameters=d.parameters))


def fmt(v, p=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return f"{v:.{p}f}" if isinstance(v, (float, np.floating)) else str(v)


def ms(x, p=3):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    return "–" if not len(x) else f"{x.mean():.{p}f} ± {x.std(ddof=1) if len(x) > 1 else 0:.{p}f}"


def per_seed(x, p=3):
    return " / ".join(fmt(v, p) for v in x)


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def main():
    p = argparse.ArgumentParser(); p.add_argument("--run", type=Path, required=True); p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--previous", type=Path); p.add_argument("--output", type=Path)
    args = p.parse_args(); run = args.run.resolve(); out = (args.output or run / f"report_N{args.steps}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    df = load(run, args.steps); prev = previous(args.previous)
    flat = df.drop(columns=[c for c in ("traj", "training", "traj_first", "traj_last", "lesion_abs") if c in df], errors="ignore")
    flat.to_csv(out / "cases.csv", index=False)
    seeds = sorted(int(s) for s in df.seed.unique()); g = {a: d.set_index("seed").reindex(seeds) for a, d in df.groupby("arm")}
    gp = {a: d.set_index("seed").reindex(seeds) for a, d in prev.groupby("arm")} if len(prev) else {}
    L = [f"# Factorised row / column experts — level 23, N={args.steps}, seeds {seeds}", ""]
    # 1. experts
    L += ["## 1. Expert validation (before any composer)", "",
          "Per seed (s0 / s1 / s2). TV against the row (expert 1) / column (expert 2) reference; 'stay' = probability mass "
          "kept on the same clone under the orthogonal actions (should be 1); info = I(belief; row|col coordinate | channel "
          "observation) as a fraction of H(coordinate | channel observation).", ""]
    rows = []
    for a in ("pretrain", "oracle", "random"):
        d = g[a]
        for k, nm in ((1, "row"), (2, "col")):
            rows.append([LABEL[a].split(",")[0].replace(" product", ""), f"expert{k} ({nm})",
                         per_seed(d[f"expert{k}_{nm}_tv"]), per_seed(d[f"expert{k}_{nm}_nonself_tv"]),
                         per_seed(d[f"expert{k}_orthogonal_stay"]), per_seed(d[f"expert{k}_{nm}_info_given_channel"]),
                         per_seed(d[f"expert{k}_{nm}_purity"]), per_seed(d[f"expert{k}_utilisation"], 2),
                         per_seed(d[f"expert{k}_channel_nll_bits"], 4), per_seed(d[f"expert{k}_open8_{nm}_accuracy"]),
                         " / ".join(d[f"expert{k}_best"])])
    L += [table(["experts", "expert", "TV", "no-self TV", "orth. stay", "info|channel", "purity", "util", "channel NLL",
                 "open-8 acc", "identified"], rows), ""]
    diag = run / "eval" / "pretrain_diagnostic.json"
    if diag.exists():
        dd_ = json.loads(diag.read_text())
        L += ["### Failed-expert diagnostic: extra optimisation (same 5000 steps) vs extra experience (same Adam steps)", "",
              table(["seed", "data N", "epochs", "Adam steps", "col TV", "col info", "col identified", "joint TV", "joint NLL"],
                    [[r["seed"], r["steps"], r["epochs"], r["col_adam_steps"], fmt(r["expert2_col_tv"]),
                      fmt(r["expert2_col_info_given_channel"]), r["expert2_best"], fmt(r["joint_analytical_canonical_action_tv"]),
                      fmt(r["joint_nll_bits"])] for r in dd_]),
              "", "The composer study uses the original (120-epoch, N=5000) checkpoints for every seed; this table is diagnostic only.", ""]
    # 2. main comparison
    L += ["## 2. Main comparison", "", "Mean ± SD over seeds, then per seed. NLL = held-out next-observation NLL (bits). "
          "TV = canonical physical action TV of the representation's own analytical transition tensor.", ""]
    head = ["arm", "NLL", "NLL per seed", "action TV", "TV per seed", "no-self TV", "purity", "cell info", "open-8 acc",
            "open-8 full stack", "abstraction", "params (trainable / frozen)"]
    rows = []
    for a in LABEL:
        if a not in g:
            continue
        d = g[a]
        rows.append([LABEL[a], ms(d.nll, 4), per_seed(d.nll, 4), ms(d.action_tv), per_seed(d.action_tv), ms(d.nonself_tv),
                     ms(d.purity), ms(d.cell_info), ms(d.open8), ms(d.open8_full), " / ".join(map(str, d.abstraction)),
                     f"{fmt(d.trainable_parameters.iloc[0], 0)} / {fmt(d.frozen_parameters.iloc[0], 0)}"
                     if a in COMPOSERS else fmt(d.parameters.iloc[0], 0) if a == "nll_mono_fm" else "–"])
    for a, nm in PREVIOUS.items():
        if a in gp:
            d = gp[a]
            rows.append([nm, ms(d.nll, 4), per_seed(d.nll, 4), ms(d.action_tv), per_seed(d.action_tv), ms(d.nonself_tv),
                         "–", "–", ms(d.open8), "–", "–", fmt(d.parameters.iloc[0], 0)])
    L += [table(head, rows), ""]
    # 3. paired differences
    pairs = [("nll_fB_{i}", "nll_fA_{i}", "pretrained frozen − random e2e"), ("nll_fB_{i}", "nll_fA2_{i}", "pretrained frozen − random e2e (budget-matched)"),
             ("nll_fC_{i}", "nll_fB_{i}", "pretrained e2e − frozen"), ("nll_fD_{i}", "nll_fB_{i}", "frozen→unfrozen − frozen"),
             ("nll_fE_{i}", "nll_fB_{i}", "oracle − pretrained (frozen)"), ("nll_fB_{i}", "nll_fF_{i}", "pretrained frozen − observation-only"),
             ("nll_fB_{i}", "pretrain", "pretrained composer − pretrained product (no composer)"),
             ("nll_fE_{i}", "oracle", "oracle composer − oracle product (no composer)"),
             ("nll_fB_{i}", "nll_mono_fm", "pretrained frozen − factor-matched monolith"),
             ("nll_fA_{i}", "nll_mono_fm", "random e2e − factor-matched monolith")]
    rows = []
    for i in ("cat", "prod"):
        for x, y, nm in pairs:
            x_, y_ = x.format(i=i), y.format(i=i)
            if x_ not in g or y_ not in g:
                continue
            dn = g[x_].nll.values - g[y_].nll.values; dt = g[x_].action_tv.values - g[y_].action_tv.values
            rows.append([f"{nm} ({i})", per_seed(dn, 4), f"{np.mean(dn):+.4f}", f"{int((dn < 0).sum())}/{len(dn)}",
                         per_seed(dt), f"{np.mean(dt):+.3f}", f"{int((dt < 0).sum())}/{len(dt)}"])
    for v in "ABCDEF":
        x_, y_ = f"nll_f{v}_prod", f"nll_f{v}_cat"
        dn = g[x_].nll.values - g[y_].nll.values; dt = g[x_].action_tv.values - g[y_].action_tv.values
        rows.append([f"product − concat ({v})", per_seed(dn, 4), f"{np.mean(dn):+.4f}", f"{int((dn < 0).sum())}/{len(dn)}",
                     per_seed(dt), f"{np.mean(dt):+.3f}", f"{int((dt < 0).sum())}/{len(dt)}"])
    L += ["## 3. Paired differences (x − y; negative = x better)", "",
          table(["comparison", "ΔNLL per seed", "mean", "x better", "ΔTV per seed", "mean", "x better"], rows), ""]
    # 4. experts after composer training
    rows = []
    for a in COMPOSERS:
        d = g[a]
        rows.append([LABEL[a], per_seed(d.expert1_row_tv), per_seed(d.expert2_col_tv), per_seed(d.expert1_row_info_given_channel),
                     per_seed(d.expert2_col_info_given_channel), " / ".join(d.expert1_best), " / ".join(d.expert2_best),
                     per_seed(d.joint_analytical_canonical_action_tv), per_seed(d.joint_nll_bits), per_seed(d.redundancy, 2),
                     per_seed(d.complementarity, 2)])
    L += ["## 4. Experts and their product after composer training", "",
          table(["arm", "row TV", "col TV", "row info", "col info", "expert1 id", "expert2 id", "joint TV", "joint NLL",
                 "redundancy", "complementarity"], rows), ""]
    # 5. expert tracking
    rows = []
    for a in ("nll_fC_cat", "nll_fC_prod", "nll_fD_cat", "nll_fD_prod", "nll_fA_cat", "nll_fA_prod"):
        for s, r in g[a].iterrows():
            if not isinstance(r.get("traj"), list):
                continue
            tr = r["traj"]; mid = [t for t in tr if t["epoch"] == 60]
            tg = r["training"]
            def mean_of(key, lo, hi):
                v = [t.get(key) for t in tg if lo <= t["epoch"] <= hi and t.get(key) is not None]
                return float(np.mean(v)) if v else None
            rows.append([LABEL[a], s, fmt(tr[0]["expert1_tv"]), fmt(tr[0]["expert2_tv"]), fmt(tr[0]["joint_tv"]),
                         fmt(mid[0]["joint_tv"]) if mid else "–", fmt(tr[-1]["expert1_tv"]), fmt(tr[-1]["expert2_tv"]),
                         fmt(tr[-1]["joint_tv"]), fmt(tr[0]["expert2_info"]), fmt(tr[-1]["expert2_info"]),
                         fmt(mean_of("grad_expert1", 1, 400), 5), fmt(mean_of("grad_expert2", 1, 400), 5),
                         fmt(mean_of("alignment_expert1", 1, 400), 2), fmt(mean_of("alignment_expert2", 1, 400), 2)])
    L += ["## 5. Expert dynamics during composer training (TV on 5 test walks; epoch 1 / 60 / final)", "",
          "grad = mean gradient norm² on expert logits per window; alignment = cosine between the composer-mediated gradient and "
          "the expert's own channel-NLL gradient (diagnostic only; never optimised).", "",
          table(["arm", "seed", "row TV e1", "col TV e1", "joint TV e1", "joint TV e60", "row TV end", "col TV end", "joint TV end",
                 "col info e1", "col info end", "grad row", "grad col", "align row", "align col"], rows), ""]
    # 6. lesions
    rows = []
    for a in COMPOSERS:
        d = g[a]
        rows.append([LABEL[a], ms(d.nll, 4), ms(d.lesion1_composer_nll_bits, 4), ms(d.lesion2_composer_nll_bits, 4),
                     ms(d.lesion_both_composer_nll_bits, 4), ms(d.action_tv), ms(d.lesion1_composer_canonical_action_tv),
                     ms(d.lesion2_composer_canonical_action_tv), ms(d.lesion_both_composer_canonical_action_tv),
                     ms(d.cell_info), ms(d.lesion_both_composer_cell_info_frac), ms(d.composer_row_localisation),
                     ms(d.composer_lesion_both_row_localisation), ms(d.composer_col_localisation), ms(d.composer_lesion_both_col_localisation),
                     ms(d.open8), ms(d.open8_composer_lesion1_position_accuracy), ms(d.open8_composer_lesion2_position_accuracy),
                     ms(d.open8_composer_lesion_both_position_accuracy)])
    L += ["## 6. Lesions (observation-compatible uniform beliefs in each expert's own vocabulary)", "",
          table(["arm", "NLL", "−row", "−col", "−both", "TV", "TV −row", "TV −col", "TV −both", "info", "info −both",
                 "row loc", "row loc −both", "col loc", "col loc −both", "open8", "open8 −row", "open8 −col", "open8 −both"], rows), ""]
    # 7. composer internals, cost
    rows = []
    for a in COMPOSERS + ["nll_mono_fm"]:
        d = g[a]
        rows.append([LABEL[a], ms(d.composer_within_class_utilisation, 2), ms(d.prototype_effective_count, 1),
                     ms(d.prototype_within_class_mean_distance, 3), ms(d.prototype_indistinguishable_pairs, 1),
                     ms(d.contextual_dependence, 3), ms(d.composer_evidence_shift_tv), ms(d.composer_prior_shift_tv),
                     fmt(d.environment_samples.iloc[0], 0) if "environment_samples" in d and d.environment_samples.iloc[0] is not None else "5000",
                     fmt(d.pretrain_adam_steps.iloc[0], 0), fmt(d.composer_adam_steps.iloc[0], 0),
                     ms(d.pretrain_seconds, 1), ms(d.train_seconds, 0), ms(d.total_seconds, 0)])
    L += ["## 7. Composer internals and cost", "",
          table(["arm", "clone util", "eff. prototypes", "proto within-class dist", "indist. pairs", "context dep.", "evidence shift TV",
                 "prior shift TV", "env samples", "pretrain steps", "composer steps", "pretrain s", "composer s", "total s"], rows), ""]
    rows = []
    for a in LABEL:
        if a not in g:
            continue
        d = g[a]
        rows.append([LABEL[a]] + [ms(d[f"open{h}"]) for h in (1, 2, 4, 8)] +
                    [ms(d[f"open{h}_full"]) if a in COMPOSERS and a[6] != "F" else "–" for h in (1, 2, 4, 8)])
    L += ["## 8. Open-loop cell accuracy (composer-only / representation; full stack)", "",
          table(["arm", "h=1", "h=2", "h=4", "h=8", "full h=1", "full h=2", "full h=4", "full h=8"], rows), ""]
    rows = []
    for a in ("nll_fD_cat", "nll_fD_prod", "nll_fB_cat", "nll_fB_prod", "nll_fC_cat", "nll_fC_prod"):
        for s, r in g[a].iterrows():
            tg = {t["epoch"]: t for t in r["training"]} if isinstance(r.get("training"), list) else {}
            if not tg:
                continue
            rows.append([LABEL[a], s] + [fmt(tg[e]["train_nll_bits"], 4) if e in tg else "–" for e in (30, 60, 61, 70, 90, 120)])
    L += ["## 9. Composer training NLL around the predefined unfreezing point (epoch 60 → 61)", "",
          table(["arm", "seed", "ep 30", "ep 60", "ep 61", "ep 70", "ep 90", "ep 120"], rows), ""]
    (out / "results.md").write_text("\n".join(L))
    print(f"wrote {out / 'results.md'}")


if __name__ == "__main__":
    main()
