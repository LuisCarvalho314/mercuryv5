"""Report for deep_cscg_dynamics_eval.py: per-seed tables, seed aggregates, paired contrasts, figures.

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_dynamics_report.py --eval results/diagnostics/deep_cscg_l23_dynamics_v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPS = [  # (label, arm, representation prefix)
    ("Monolith GT-size", "mono_gt", "mono"),
    ("Monolith param-matched", "mono_matched", "mono"),
    ("Linear readout: joint raw", "readout_linear", "joint_raw"),
    ("Linear readout: joint conditioned", "readout_linear", "joint_cond"),
    ("Product readout: joint raw", "readout_product", "joint_raw"),
    ("Product readout: joint conditioned", "readout_product", "joint_cond"),
    ("Product+output: joint raw", "product", "joint_raw"),
    ("Product+output: joint conditioned", "product", "joint_cond"),
    ("Product+output: output CSCG", "product", "output"),
    ("Linear readout: expert 1", "readout_linear", "expert1"),
    ("Linear readout: expert 2", "readout_linear", "expert2"),
    ("Product readout: expert 1", "readout_product", "expert1"),
    ("Product readout: expert 2", "readout_product", "expert2"),
    ("Product+output: expert 1", "product", "expert1"),
    ("Product+output: expert 2", "product", "expert2"),
]
EXPERT_ARMS = ["readout_linear", "readout_product", "product"]
ARM_LABEL = {"readout_linear": "Linear readout", "readout_product": "Product readout", "product": "Product+output"}
ABSTRACTIONS = ["row", "col", "horizontal_boundary_distance", "vertical_boundary_distance", "corner_region",
                "corner_distance"]


def ci(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return np.nan, np.nan
    if len(v) == 1:
        return float(v[0]), np.nan
    return float(v.mean()), float(stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def fmt(v, digits=3):
    m, h = ci(v)
    if not np.isfinite(m):
        return "—"
    return f"{m:.{digits}f}" if not np.isfinite(h) else f"{m:.{digits}f} ± {h:.{digits}f}"


def load(path):
    rows = [json.loads(p.read_text()) for p in sorted(path.glob("level=*/seed=*/steps=*/*/case.json"))]
    fails = sorted(path.glob("level=*/seed=*/steps=*/*/failure.json"))
    if fails:
        print(f"WARNING {len(fails)} failures, e.g. {fails[0]}")
    return pd.DataFrame(rows)


def get(df, arm, key):
    part = df[df.arm == arm].set_index("seed")
    return part[key] if key in part else pd.Series(dtype=float)


def paired(df, a_arm, a_key, b_arm, b_key, lower_better=True):
    a, b = get(df, a_arm, a_key), get(df, b_arm, b_key)
    d = (a - b).dropna()
    if len(d) < 2:
        return None
    better = int((d < 0).sum() if lower_better else (d > 0).sum())
    p = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.
    m, h = ci(d)
    return f"{m:+.3f} ± {h:.3f} | {better}/{len(d)} | {p:.3g}"


def section_mass(df, lines):
    lines += ["\n## 1. Raw Kronecker joint: where the transition mass goes\n",
              "Mean over the test-walk transitions of each hard-decoded (and soft predictive) joint source row of "
              "T1 ⊗ T2. 'Unseen' = compatible joint state never decoded on the model's own training stream; "
              "'unoccupied' = decoded in training but never on test walks.\n",
              "| arm | kind | incompatible | compatible, unseen in training | compatible, seen but unoccupied on test | compatible, occupied on test | occupied / compatible / all joint states |",
              "| --- | --- | ---: | ---: | ---: | ---: | --- |"]
    for arm in EXPERT_ARMS:
        part = df[df.arm == arm]
        if part.empty:
            continue
        for kind in ("hard", "soft"):
            cells = [fmt(part[f"joint_raw_mass_{kind}_{c}"]) for c in
                     ("incompatible", "compatible_unseen_in_training", "compatible_seen_in_training_unoccupied_on_test",
                      "compatible_occupied_on_test")]
            counts = f"{part.joint_occupied_on_test.mean():.0f} / {part.joint_compatible_states.iloc[0]} / {part.joint_states.iloc[0]}"
            lines.append(f"| {ARM_LABEL[arm]} | {kind} | " + " | ".join(cells) + f" | {counts} |")


CELL_METRICS = [("canonical_action_tv", "TV (established protocol)"), ("canonical_nonself_tv", "non-self TV"),
                ("canonical_edge_f1", "edge F1"),
                ("heldout_hard_tv", "TV, held-out hard alignment"), ("soft_tv", "TV, soft projection"),
                ("soft_unmatched_mass", "unmatched mass (soft)"), ("canonical_purity", "purity"),
                ("canonical_node_recall", "concentration (latent recall)"), ("canonical_clone_utilisation", "state utilisation"),
                ("occupied_states", "occupied states"), ("effective_states", "effective states"), ("n_states", "states")]


def section_cells(df, lines):
    lines += ["\n## 2. Cell-level metrics of every representation (analytical tensors)\n",
              "Primary: the established canonical protocol (evaluate_transition_structure_canonical on the held-out "
              "evaluation walks: hard argmax alignment, occupancy-weighted action TV, unaligned targets to ⊥). "
              "Sensitivity columns only: alignment fitted on separate calibration walks (hard), and soft projection "
              "through calibration P(cell | latent). Seed mean ± 95% t-interval (n = 10).\n"]
    header = "| representation | NLL (bits) | " + " | ".join(lbl for _, lbl in CELL_METRICS) + " |"
    lines += [header, "|" + " --- |" * (2 + len(CELL_METRICS))]
    for label, arm, rep in REPS:
        part = df[df.arm == arm]
        if part.empty or f"{rep}_analytical_soft_tv" not in part:
            continue
        nll = {"mono": "model_nll_bits", "output": "model_nll_bits", "joint_raw": "joint_raw_nll_bits",
               "joint_cond": "joint_cond_nll_bits", "expert1": "expert1_nll_bits", "expert2": "expert2_nll_bits"}[rep]
        cells = [fmt(part[f"{rep}_analytical_{k}"]) if f"{rep}_analytical_{k}" in part else "—" for k, _ in CELL_METRICS]
        lines.append(f"| {label} | {fmt(part[nll])} | " + " | ".join(cells) + " |")
    lines += ["\n### 2b. Alignment-procedure sensitivity (TV under the three alignments, per representation)\n",
              "Difference between the existing protocol (alignment fitted on the evaluated walks) and held-out alignment "
              "measures how much in-sample alignment flatters a representation; the soft projection removes the one-cell-"
              "per-state assumption.\n",
              "| representation | existing − held-out hard | existing − soft |", "| --- | ---: | ---: |"]
    for label, arm, rep in REPS:
        part = df[df.arm == arm]
        if part.empty or f"{rep}_analytical_soft_tv" not in part:
            continue
        lines.append(f"| {label} | {fmt(part[f'{rep}_analytical_canonical_action_tv'] - part[f'{rep}_analytical_heldout_hard_tv'])} | "
                     f"{fmt(part[f'{rep}_analytical_canonical_action_tv'] - part[f'{rep}_analytical_soft_tv'])} |")
    lines += ["\n### 2c. Per-seed TV (established protocol, analytical)\n",
              "| representation | " + " | ".join(f"s{s}" for s in sorted(df.seed.unique())) + " |",
              "|" + " --- |" * (1 + df.seed.nunique())]
    for label, arm, rep in REPS[:9]:
        part = df[df.arm == arm].set_index("seed")
        key = f"{rep}_analytical_canonical_action_tv"
        if key in part:
            lines.append(f"| {label} | " + " | ".join(f"{part[key].get(s, np.nan):.3f}" for s in sorted(df.seed.unique())) + " |")


def section_paired(df, lines):
    lines += ["\n## 3. Paired contrasts (same seeds, same walks; Wilcoxon signed-rank)\n",
              "Δ = first − second; 'better' counts seeds where the first is better.\n",
              "| contrast | metric | Δ (mean ± 95% CI) | better | p |", "| --- | --- | --- | ---: | ---: |"]
    contrasts = [
        ("Product readout joint-cond vs param-matched monolith", "readout_product", "joint_cond", "mono_matched", "mono"),
        ("Product readout joint-cond vs GT-size monolith", "readout_product", "joint_cond", "mono_gt", "mono"),
        ("Linear readout joint-cond vs GT-size monolith", "readout_linear", "joint_cond", "mono_gt", "mono"),
        ("Product readout vs linear readout (joint-cond)", "readout_product", "joint_cond", "readout_linear", "joint_cond"),
        ("Output CSCG vs its own joint-cond experts", "product", "output", "product", "joint_cond"),
        ("Output CSCG vs param-matched monolith", "product", "output", "mono_matched", "mono"),
        ("Product+output joint-cond vs product readout joint-cond", "product", "joint_cond", "readout_product", "joint_cond"),
        ("Joint-cond vs joint-raw (product readout)", "readout_product", "joint_cond", "readout_product", "joint_raw"),
    ]
    metrics = [("analytical_canonical_action_tv", True), ("analytical_canonical_nonself_tv", True),
               ("analytical_canonical_purity", False), ("open8_position_accuracy", False),
               ("analytical_heldout_hard_tv", True), ("analytical_soft_tv", True)]
    for title, a_arm, a_rep, b_arm, b_rep in contrasts:
        for m, low in metrics:
            if m.startswith("open"):
                ka, kb = f"open8_{a_rep}_position_accuracy", f"open8_{b_rep}_position_accuracy"
            else:
                ka, kb = f"{a_rep}_{m}", f"{b_rep}_{m}"
            if ka not in df or kb not in df:
                continue
            res = paired(df, a_arm, ka, b_arm, kb, lower_better=low)
            if res:
                lines.append(f"| {title} | {m} | {res} |")
    # Expert combination vs best single expert (soft TV against cells)
    lines += ["\n**Does combining expert transition matrices beat either expert alone (cells, established-protocol TV)?**\n",
              "| arm | joint-cond − best expert | better | p |", "| --- | --- | ---: | ---: |"]
    for arm in EXPERT_ARMS:
        part = df[df.arm == arm].set_index("seed")
        if part.empty:
            continue
        best = np.minimum(part["expert1_analytical_canonical_action_tv"], part["expert2_analytical_canonical_action_tv"])
        d = (part["joint_cond_analytical_canonical_action_tv"] - best).dropna()
        m, h = ci(d)
        p = stats.wilcoxon(d).pvalue if len(d) > 1 and np.any(d != 0) else 1.
        lines.append(f"| {ARM_LABEL[arm]} | {m:+.3f} ± {h:.3f} | {int((d < 0).sum())}/{len(d)} | {p:.3g} |")


def section_experts(df, lines):
    lines += ["\n## 4. Individual experts against abstract dynamics\n",
              "Info = I(Z; abstraction | observation) / H(abstraction | observation) on test walks. TV: the established "
              "canonical evaluator with the abstraction value as the true state (hard argmax alignment of expert clones "
              "to values on the evaluation walks, empirical abstract transitions as ground truth, occupancy-weighted). "
              "Orthogonal preservation = projected probability of keeping the abstract value under actions that never "
              "change it (E/W for rows, N/S for columns); truth = 1. Boundary distances are non-Markov: their "
              "irreducible ambiguity is listed separately and is not expert error.\n"]
    amb = {a: df[f"{a}_irreducible_ambiguity_tv"].dropna().iloc[0] for a in ABSTRACTIONS if f"{a}_irreducible_ambiguity_tv" in df}
    lines.append("Irreducible ambiguity TV of each abstraction under test occupancy: " +
                 ", ".join(f"{k} {v:.3f}" for k, v in amb.items()) + "\n")
    lines += ["| arm | seed | expert | best | info row / col / hdist / vdist / corner region / corner dist | row TV analytical / emp-hard / emp-soft | row TV by action N,E,S,W (analytical) | row E/W preservation | col TV analytical | col N/S preservation |",
              "| --- | ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: |"]
    for arm in EXPERT_ARMS:
        for _, r in df[df.arm == arm].sort_values("seed").iterrows():
            for k in (1, 2):
                info = " / ".join("—" if r.get(f"expert{k}_{a}_info_frac") is None or not np.isfinite(r.get(f"expert{k}_{a}_info_frac", np.nan))
                                  else f"{r[f'expert{k}_{a}_info_frac']:.2f}" for a in ABSTRACTIONS)
                by_action = ", ".join(f"{v:.2f}" for v in r[f"expert{k}_row_analytical_canonical_tv_by_action"])
                lines.append(f"| {ARM_LABEL[arm]} | {r.seed} | {k} | {r[f'expert{k}_best_abstraction']} | {info} | "
                             f"{r[f'expert{k}_row_analytical_canonical_tv']:.3f} / {r[f'expert{k}_row_empirical_hard_canonical_tv']:.3f} / {r[f'expert{k}_row_empirical_soft_canonical_tv']:.3f} | "
                             f"{by_action} | {r[f'expert{k}_row_analytical_canonical_orthogonal_preservation']:.3f} | "
                             f"{r[f'expert{k}_col_analytical_canonical_tv']:.3f} | {r[f'expert{k}_col_analytical_canonical_orthogonal_preservation']:.3f} |")
    # Aggregate for the row-specialised expert of each seed vs the other
    lines += ["\n**Row-selective vs other expert (per seed, the expert with the higher row information is 'row expert')**\n",
              "| arm | row expert: row info | row TV analytical | row TV by action N / E / S / W | E/W preservation | other expert: row info | other: row TV |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for arm in EXPERT_ARMS:
        part = df[df.arm == arm]
        if part.empty:
            continue
        rows = []
        for _, r in part.iterrows():
            k = 1 if (r["expert1_row_info_frac"] or 0) >= (r["expert2_row_info_frac"] or 0) else 2
            o = 3 - k
            rows.append(dict(info=r[f"expert{k}_row_info_frac"], tv=r[f"expert{k}_row_analytical_canonical_tv"],
                             by=r[f"expert{k}_row_analytical_canonical_tv_by_action"], pres=r[f"expert{k}_row_analytical_canonical_orthogonal_preservation"],
                             oinfo=r[f"expert{o}_row_info_frac"], otv=r[f"expert{o}_row_analytical_canonical_tv"]))
        t = pd.DataFrame(rows)
        by = " / ".join(fmt([b[a] for b in t.by], 2) for a in range(4))
        lines.append(f"| {ARM_LABEL[arm]} | {fmt(t['info'])} | {fmt(t.tv)} | {by} | {fmt(t.pres)} | {fmt(t.oinfo)} | {fmt(t.otv)} |")
    # correlation: does more row information go with better row dynamics?
    xs, ys = [], []
    for arm in EXPERT_ARMS:
        for _, r in df[df.arm == arm].iterrows():
            for k in (1, 2):
                xs.append(r[f"expert{k}_row_info_frac"]); ys.append(r[f"expert{k}_row_analytical_canonical_tv"])
    rho, p = stats.spearmanr(xs, ys)
    lines.append(f"\nAcross all {len(xs)} experts: Spearman ρ(row information, row-dynamics TV) = {rho:.2f} (p = {p:.2g}).")


def section_open_loop(df, lines, horizons=(1, 2, 4, 8)):
    lines += ["\n## 5. Open-loop dynamics (no observation correction)\n",
              "Start from the filtered belief at t ≥ 10, propagate with the true actions only; position decoded through "
              "the established canonical alignment (argmax latent→cell on the evaluation walks; mass on unaligned "
              "latents is unmapped). Joint raw propagates the experts independently "
              "(incompatible mass is unmapped); joint conditioned propagates the compatibility-conditioned chain. "
              "Observation NLL: monolith/output = own emission; joint raw = −log p1(x)p2(x) (sub-probability); "
              "product readout = −log of the normalised product; linear readout = its trained readout on propagated beliefs.\n"]
    for metric, label in [("position_accuracy", "position accuracy"), ("row_accuracy", "row accuracy"),
                          ("col_accuracy", "column accuracy"), ("position_tv", "position TV"),
                          ("belief_entropy_bits", "belief entropy (bits)")]:
        lines += [f"\n**{label}**\n", "| representation | " + " | ".join(f"h={h}" for h in horizons) + " |",
                  "|" + " --- |" * (1 + len(horizons))]
        for lbl, arm, rep in REPS[:9]:
            part = df[df.arm == arm]
            keys = [f"open{h}_{rep}_{metric}" for h in horizons]
            if part.empty or keys[0] not in part:
                continue
            lines.append(f"| {lbl} | " + " | ".join(fmt(part[k]) for k in keys) + " |")
    lines += ["\n**observation NLL (bits)**\n", "| representation | " + " | ".join(f"h={h}" for h in horizons) + " |",
              "|" + " --- |" * (1 + len(horizons))]
    nll_keys = [("Monolith GT-size", "mono_gt", "mono_obs_nll_bits"), ("Monolith param-matched", "mono_matched", "mono_obs_nll_bits"),
                ("Linear readout: trained readout", "readout_linear", "linear_readout_obs_nll_bits"),
                ("Linear readout: product of its experts", "readout_linear", "joint_product_readout_obs_nll_bits"),
                ("Product readout: trained readout", "readout_product", "joint_product_readout_obs_nll_bits"),
                ("Product readout: joint raw (sub-prob.)", "readout_product", "joint_raw_obs_nll_bits"),
                ("Product readout: conditioned chain", "readout_product", "joint_cond_obs_nll_bits"),
                ("Product+output: output CSCG", "product", "output_obs_nll_bits"),
                ("Product+output: product of its experts", "product", "joint_product_readout_obs_nll_bits")]
    for lbl, arm, key in nll_keys:
        part = df[df.arm == arm]
        keys = [f"open{h}_{key}" for h in horizons]
        if part.empty or keys[0] not in part:
            continue
        lines.append(f"| {lbl} | " + " | ".join(fmt(part[k]) for k in keys) + " |")
    lines += ["\n**incompatible joint mass (raw)**\n", "| arm | " + " | ".join(f"h={h}" for h in horizons) + " |",
              "|" + " --- |" * (1 + len(horizons))]
    for arm in EXPERT_ARMS:
        part = df[df.arm == arm]
        if not part.empty:
            lines.append(f"| {ARM_LABEL[arm]} | " + " | ".join(fmt(part[f"open{h}_joint_raw_incompatible_mass"]) for h in horizons) + " |")
    # filtered vs open-loop dependence on observation correction
    lines += ["\n**Dependence on observation correction**: position accuracy at h=1 (one prediction step from a filtered "
              "belief) vs h=8, paired over seeds.\n", "| representation | h=1 − h=8 | seeds dropping |", "| --- | ---: | ---: |"]
    for lbl, arm, rep in REPS[:9]:
        part = df[df.arm == arm]
        k1, k8 = f"open1_{rep}_position_accuracy", f"open8_{rep}_position_accuracy"
        if part.empty or k1 not in part:
            continue
        d = part[k1] - part[k8]
        lines.append(f"| {lbl} | {fmt(d)} | {int((d > 0).sum())}/{len(d)} |")


def section_horizon(path, df, lines, figdir):
    info_path = next(path.glob("level=*/horizon_information.json"), None)
    if info_path is None:
        return
    info = pd.DataFrame(json.loads(info_path.read_text()))
    pairs = pd.DataFrame(json.loads((info_path.parent / "horizon_pairs.json").read_text()))
    lines += ["\n## 6. Row/column asymmetry: what the environment makes predictable at each horizon\n",
              "Exact enumeration of action–observation histories under the exploration policy (rand_prob 0.8, "
              "repeat-previous-action otherwise, random after collision). Information = H(factor | observation class) − "
              "H(factor | class, next h actions and observations), with the test-walk occupancy as the prior over cells. "
              "Pooled over aliased observation classes, weighted by class occupancy.\n"]
    occ = info.groupby(["observation"]).first()
    lines += ["| horizon | row info fraction | column info fraction | cell info fraction | centre class: row | centre: column |",
              "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    centre = int(info.loc[info.cells.idxmax(), "observation"])
    for h, part in info.groupby("horizon"):
        vals = {}
        for f in ("row", "col", "cell"):
            q = part[part.factor == f]
            vals[f] = (q.info_bits * q.cells).sum() / (q.prior_entropy_bits * q.cells).sum()
        c = part[part.observation == centre].set_index("factor")
        lines.append(f"| {h} | {vals['row']:.3f} | {vals['col']:.3f} | {vals['cell']:.3f} | "
                     f"{c.loc['row', 'info_frac']:.3f} | {c.loc['col', 'info_frac']:.3f} |")
    first = pairs.drop_duplicates(["s", "t"])
    lines += ["\n**Minimum horizon at which an informative action sequence distinguishes an aliased pair** "
              "(pairs within one observation class that differ only in row, or only in column)\n",
              "| pair type | pairs | h=1 | h=2 | h=3 | h≥4 | never (≤8) |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for kind in ("row", "col", "both"):
        q = first[first.kind == kind].min_informative_horizon
        if len(q) == 0:
            continue
        lines.append(f"| differ in {kind} | {len(q)} | {(q == 1).sum()} | {(q == 2).sum()} | {(q == 3).sum()} | "
                     f"{((q >= 4) & q.notna()).sum()} | {q.isna().sum()} |")
    lines += ["\n**Policy distinguishability (mean TV between history distributions of aliased pairs)**\n",
              "| pair type | " + " | ".join(f"h={h}" for h in sorted(pairs.horizon.unique())) + " |",
              "|" + " --- |" * (1 + pairs.horizon.nunique())]
    for kind in ("row", "col"):
        q = pairs[pairs.kind == kind].groupby("horizon").policy_tv.mean()
        lines.append(f"| differ in {kind} | " + " | ".join(f"{v:.3f}" for v in q.values) + " |")
    # learned vs available
    h1 = info[(info.horizon == 1)]
    avail = {f: (h1[h1.factor == f].info_bits * h1[h1.factor == f].cells).sum() / (h1[h1.factor == f].prior_entropy_bits * h1[h1.factor == f].cells).sum()
             for f in ("row", "col")}
    lines += ["\n**Learned representation vs one-step-available information.** Best expert row / column information "
              f"fraction per arm (seed mean), next to the fraction of row / column information available from a single "
              f"step under the policy (row {avail['row']:.3f}, column {avail['col']:.3f}).\n",
              "| arm | max expert row info | max expert col info | joint (pair) row info* |", "| --- | ---: | ---: | ---: |"]
    for arm in EXPERT_ARMS:
        part = df[df.arm == arm]
        if part.empty:
            continue
        mr = np.maximum(part.expert1_row_info_frac.astype(float), part.expert2_row_info_frac.astype(float))
        mc = np.maximum(part.expert1_col_info_frac.astype(float), part.expert2_col_info_frac.astype(float))
        lines.append(f"| {ARM_LABEL[arm]} | {fmt(mr)} | {fmt(mc)} | — |")
    plot_horizon(info, pairs, figdir)


def plot_horizon(info, pairs, figdir):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for f, colour in (("row", "C0"), ("col", "C1"), ("cell", "C2")):
        q = info[info.factor == f]
        g = q.groupby("horizon").apply(lambda p: (p.info_bits * p.cells).sum() / (p.prior_entropy_bits * p.cells).sum())
        axes[0].plot(g.index, g.values, marker="o", color=colour, label=f)
    axes[0].set(xlabel="horizon (steps)", ylabel="fraction of aliased information", title="Predictable information under the policy")
    axes[0].legend()
    for kind, colour in (("row", "C0"), ("col", "C1")):
        q = pairs[pairs.kind == kind].groupby("horizon").policy_tv.mean()
        axes[1].plot(q.index, q.values, marker="o", color=colour, label=f"pairs differing in {kind}")
    axes[1].set(xlabel="horizon (steps)", ylabel="mean history TV", title="Distinguishability of aliased pairs")
    axes[1].legend()
    fig.tight_layout(); fig.savefig(figdir / "horizon_row_vs_col.png", dpi=140); plt.close(fig)


def plot_experts(path, df, figdir):
    """Projected abstract dynamics of each expert's best abstraction vs truth, for every seed."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = "NESW"
    for arm in EXPERT_ARMS:
        part = df[df.arm == arm].sort_values("seed")
        if part.empty:
            continue
        fig, axes = plt.subplots(len(part), 10, figsize=(16, 1.6 * len(part)), squeeze=False)
        for row_i, (_, r) in enumerate(part.iterrows()):
            fpath = path / f"level={r.level}" / f"seed={r.seed}" / f"steps={r.steps}" / arm / "figures.npz"
            data = np.load(fpath)
            k = 1 if (r.expert1_row_info_frac or 0) >= (r.expert2_row_info_frac or 0) else 2
            P, truth = data[f"expert{k}_canonical_projected"], data[f"expert{k}_canonical_truth"]
            for a in range(4):
                ax = axes[row_i, a]; ax.imshow(P[a], vmin=0, vmax=1, cmap="viridis")
                ax.set_title(f"s{r.seed} e{k} {names[a]}", fontsize=6); ax.set_xticks([]); ax.set_yticks([])
                ax = axes[row_i, 4 + a]; ax.imshow(truth[a], vmin=0, vmax=1, cmap="viridis")
                ax.set_title(f"truth {names[a]}", fontsize=6); ax.set_xticks([]); ax.set_yticks([])
            T = data[f"expert{k}_T_ordered"]
            for j, a in enumerate((0, 1)):
                ax = axes[row_i, 8 + j]; ax.imshow(T[a], cmap="magma", vmin=0, vmax=T[a].max())
                ax.set_title(f"raw T {names[a]} (by obs, aligned row)", fontsize=5); ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"{ARM_LABEL[arm]}: projected abstract dynamics of the best expert ({part.iloc[0]['expert1_best_abstraction']} etc.) "
                     "vs ground truth; raw expert tensors ordered by observation then aligned value", fontsize=8)
        fig.tight_layout(); fig.savefig(figdir / f"expert_dynamics_{arm}.png", dpi=130); plt.close(fig)


def plot_open_loop(df, figdir, horizons=(1, 2, 4, 8)):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for lbl, arm, rep in REPS[:9]:
        part = df[df.arm == arm]
        if part.empty or f"open1_{rep}_position_accuracy" not in part:
            continue
        for ax, metric in zip(axes, ("position_accuracy", "row_accuracy", "col_accuracy")):
            m = [ci(part[f"open{h}_{rep}_{metric}"])[0] for h in horizons]
            ax.plot(horizons, m, marker="o", label=lbl, ls="--" if "raw" in rep else "-")
    for ax, t in zip(axes, ("position", "row", "column")):
        ax.set(xscale="log", xticks=list(horizons), xticklabels=list(horizons), xlabel="open-loop horizon", title=f"{t} accuracy")
    axes[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(figdir / "open_loop.png", dpi=140); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval", type=Path, required=True)
    p.add_argument("--steps", type=int, default=5000)
    args = p.parse_args()
    df = load(args.eval)
    df = df[df.steps == args.steps]
    figdir = args.eval / f"figures_N{args.steps}"; figdir.mkdir(exist_ok=True)
    lines = [f"# Deep-CSCG joint transition dynamics — level 23, N = {args.steps}\n",
             f"{len(df)} evaluated cases ({df.seed.nunique()} seeds). No model was trained for this evaluation; "
             "linear-readout readout weights were recovered by an identical deterministic re-run verified to reproduce the "
             "saved expert tensors exactly.\n"]
    recon = [r for r in df.get("reconstruction", pd.Series(dtype=object)).dropna()]
    if recon:
        lines.append(f"Reconstruction max |ΔT| over {len(recon)} cases: {max(r['max_abs_tensor_difference'] for r in recon):.2g}\n")
    section_mass(df, lines)
    section_cells(df, lines)
    section_paired(df, lines)
    section_experts(df, lines)
    section_open_loop(df, lines)
    section_horizon(args.eval, df, lines, figdir)
    plot_experts(args.eval, df, figdir)
    plot_open_loop(df, figdir)
    out = args.eval / f"results_N{args.steps}.md"
    out.write_text("\n".join(lines) + "\n")
    df.to_csv(args.eval / f"cases_N{args.steps}.csv", index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
