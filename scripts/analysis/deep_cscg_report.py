"""Deep-CSCG report: seed-aggregated tables, paired contrasts, sample-efficiency curves, spatial maps.

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_report.py --run results/diagnostics/deep_cscg_l23_v1
PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_report.py --select-lr results/diagnostics/deep_cscg_l22_lrsweep
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ["mono_gt", "mono_matched", "readout_linear", "readout_product", "concat_uniform", "concat_gated", "product"]
LABELS = {"mono_gt": "1 Monolith (GT size)", "mono_matched": "1' Monolith (param-matched to 5)",
          "readout_linear": "2 Experts + linear readout", "readout_product": "2b Experts + product readout",
          "concat_uniform": "3 Concat + output CSCG", "concat_gated": "4 Gated concat + output CSCG",
          "product": "5 Product + output CSCG"}
CONTRASTS = [  # (question, arm, baseline)
    ("product vs parameter-matched monolith", "product", "mono_matched"),
    ("product vs GT-size monolith", "product", "mono_gt"),
    ("product: output CSCG vs none", "product", "readout_product"),
    ("product vs concatenation", "product", "concat_uniform"),
    ("gating vs uniform concatenation", "concat_gated", "concat_uniform"),
    ("product readout vs linear readout", "readout_product", "readout_linear"),
    ("product readout vs GT-size monolith (≈ param-matched)", "readout_product", "mono_gt"),
]
METRICS = ["nll_bits", "top_purity", "top_action_tv", "top_edge_f1", "top_pos_info_frac"]
DIAGNOSTICS = ["expert1_nll_bits", "expert2_nll_bits", "expert1_pos_info_frac", "expert2_pos_info_frac",
               "expert1_col_info_frac", "expert1_row_info_frac", "expert2_col_info_frac", "expert2_row_info_frac",
               "pair_pos_info_frac", "synergy_frac", "redundancy_frac", "top_minus_best_expert_pos_info_frac",
               "lesion1_delta_nll_bits", "lesion2_delta_nll_bits", "lesion_both_delta_nll_bits",
               "top_effective_clone_frac", "gate1_mean", "gate1_std", "gate_entropy_bits",
               "grad_expert1", "grad_expert2", "grad_output", "grad_gate", "grad_readout"]


def load(run: Path) -> pd.DataFrame:
    rows = [json.loads(p.read_text()) for p in sorted(run.glob("level=*/seed=*/steps=*/*/row.json"))]
    failures = sorted(run.glob("level=*/seed=*/steps=*/*/failure.json"))
    if failures:
        print(f"WARNING: {len(failures)} failed cases, e.g. {failures[0]}")
    return pd.DataFrame(rows)


def ci(values):
    from scipy import stats
    v = np.asarray(values, dtype=float); v = v[np.isfinite(v)]
    if len(v) < 2:
        return (float(v.mean()) if len(v) else np.nan), np.nan
    return float(v.mean()), float(stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def fmt(mean, half):
    if not np.isfinite(mean):
        return "—"
    return f"{mean:.3f}" if not np.isfinite(half) else f"{mean:.3f} ± {half:.3f}"


def tables(df, out_lines):
    for level, part in df.groupby("level"):
        oracle = part.attrs.get("oracle")
        out_lines.append(f"\n## Level {level}\n")
        steps_list = sorted(part.steps.unique())
        for metric in METRICS + DIAGNOSTICS:
            if metric not in part or part[metric].isna().all():
                continue
            out_lines.append(f"\n### {metric}\n")
            out_lines.append("| arm | params | " + " | ".join(f"N={n}" for n in steps_list) + " |")
            out_lines.append("| --- | ---: | " + " | ".join("---:" for _ in steps_list) + " |")
            for arm in ARMS:
                sub = part[part.arm == arm]
                if sub.empty or sub[metric].isna().all():
                    continue
                cells = [fmt(*ci(sub[sub.steps == n][metric])) for n in steps_list]
                out_lines.append(f"| {LABELS[arm]} | {int(sub.parameters.iloc[0])} | " + " | ".join(cells) + " |")


def contrasts(df, out_lines):
    from scipy import stats
    out_lines.append("\n## Paired contrasts (arm − baseline, per seed; Wilcoxon signed-rank)\n")
    out_lines.append("| level | N | contrast | metric | mean Δ | 95% CI | arm better | p |")
    out_lines.append("| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |")
    lower_better = {"nll_bits", "top_action_tv"}
    for (level, steps), part in df.groupby(["level", "steps"]):
        table = part.set_index(["arm", "seed"])
        for question, arm, base in CONTRASTS:
            if arm not in part.arm.values or base not in part.arm.values:
                continue
            for metric in ["nll_bits", "top_purity", "top_action_tv"]:
                if metric not in part:
                    continue
                a, b = table.xs(arm)[metric], table.xs(base)[metric]
                d = (a - b).dropna()
                if len(d) < 2:
                    continue
                mean, half = ci(d)
                better = int(((d < 0) if metric in lower_better else (d > 0)).sum())
                p = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.
                out_lines.append(f"| {level} | {steps} | {question} | {metric} | {mean:+.4f} | ±{half:.4f} | "
                                 f"{better}/{len(d)} | {p:.3g} |")


def curves(df, run):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for level, part in df.groupby("level"):
        metrics = [m for m in ["nll_bits", "top_purity", "top_action_tv", "top_pos_info_frac"] if m in part]
        fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.6))
        for ax, metric in zip(np.atleast_1d(axes), metrics):
            for arm in ARMS:
                sub = part[part.arm == arm]
                if sub.empty or sub[metric].isna().all():
                    continue
                stats_ = [ci(sub[sub.steps == n][metric]) for n in sorted(sub.steps.unique())]
                xs = sorted(sub.steps.unique()); m = np.array([s[0] for s in stats_]); h = np.array([s[1] for s in stats_])
                ax.plot(xs, m, marker="o", label=LABELS[arm], lw=1.5)
                ax.fill_between(xs, m - np.nan_to_num(h), m + np.nan_to_num(h), alpha=.15)
            if metric == "nll_bits" and "oracle" in part.attrs:
                ax.axhline(part.attrs["oracle"], color="k", ls=":", lw=1, label="oracle (GT tensor)")
            ax.set(xscale="log", xlabel="training observations", title=f"Level {level}: {metric}")
        np.atleast_1d(axes)[0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(run / f"curves_level{level}.png", dpi=140); plt.close(fig)


def spatial(run, level, seed, steps, arm):
    """Heatmaps of P(position | clone) for each clone of each layer (one case)."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path = run / f"level={level}" / f"seed={seed}" / f"steps={steps}" / arm / "spatial.npz"
    if not path.exists():
        return
    data = np.load(path)
    rc = data["positions"]; rows, cols = rc[:, 0].max() + 1, rc[:, 1].max() + 1
    for layer in [k for k in data.files if k != "positions"]:
        M = data[layer]
        used = np.flatnonzero(M.sum(1) > 0)
        n = len(used); width = min(10, n); height = int(np.ceil(n / width))
        fig, axes = plt.subplots(height, width, figsize=(1.3 * width, 1.0 * height + .4), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for ax, k in zip(axes.ravel(), used):
            grid = np.full((rows, cols), np.nan)
            grid[rc[:, 0], rc[:, 1]] = M[k]
            ax.imshow(grid, cmap="viridis", vmin=0, vmax=max(M[k].max(), 1e-9))
            ax.set_title(str(k), fontsize=6)
        fig.suptitle(f"L{level} seed {seed} N={steps} {arm}: {layer} P(position | clone)", fontsize=8)
        fig.tight_layout(); fig.savefig(run / f"spatial_L{level}_s{seed}_N{steps}_{arm}_{layer}.png", dpi=120)
        plt.close(fig)


def select_lr(sweep: Path):
    rows = []
    for run in sorted(p for p in sweep.iterdir() if p.is_dir()):
        manifest = json.loads((run / "experiment.json").read_text())
        df = load(run)
        if df.empty:
            continue
        for arm, part in df.groupby("arm"):
            rows.append(dict(arm=arm, run=run.name, epochs=manifest["epochs"],
                             learning_rate=manifest["learning_rates"][arm], val_nll_bits=part.nll_bits.mean(),
                             val_nll_sd=part.nll_bits.std(), n=len(part), train_seconds=part.train_seconds.mean()))
    table = pd.DataFrame(rows).sort_values(["arm", "val_nll_bits"])
    print(table.to_string(index=False))
    best = table.groupby("arm").first()
    print("\nselected:\n", best[["epochs", "learning_rate", "val_nll_bits"]].to_string())
    return table, best


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path)
    p.add_argument("--select-lr", type=Path)
    p.add_argument("--spatial-seed", type=int, default=0)
    args = p.parse_args()
    if args.select_lr:
        table, best = select_lr(args.select_lr)
        table.to_csv(args.select_lr / "selection.csv", index=False)
        (args.select_lr / "selected.json").write_text(json.dumps(
            {arm: dict(learning_rate=float(r.learning_rate), epochs=int(r.epochs)) for arm, r in best.iterrows()}, indent=2))
        return
    run = args.run
    df = load(run)
    lines = [f"# Deep-CSCG results: `{run.name}`\n",
             f"{len(df)} completed cases; values are seed means ± 95% t-interval half-width. "
             "NLL is the held-out next-observation NLL in bits per transition (prediction before the target).\n"]
    for level in df.level.unique():
        oracle = run / f"level={level}" / "oracle.json"
        if oracle.exists():
            value = json.loads(oracle.read_text())["oracle_nll_bits"]
            lines.append(f"* Level {level} oracle NLL (true-cell clones, empirical GT tensor): {value:.4f} bits")
    tables(df, lines)
    contrasts(df, lines)
    for level, part in df.groupby("level"):
        oracle = run / f"level={level}" / "oracle.json"
        if oracle.exists():
            part.attrs["oracle"] = json.loads(oracle.read_text())["oracle_nll_bits"]
        curves(part, run)
        for arm in ARMS:
            spatial(run, level, args.spatial_seed, int(part.steps.max()), arm)
    (run / "results.md").write_text("\n".join(lines) + "\n")
    df.to_csv(run / "rows.csv", index=False)
    print(f"Wrote {run / 'results.md'}")


if __name__ == "__main__":
    main()
