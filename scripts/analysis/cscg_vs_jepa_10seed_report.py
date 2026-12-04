"""Report for scripts/run_cscg_vs_jepa_10seed_p08.sh: EM vs EM-JEPA across levels, seeds and clone allocations.

PYTHONPATH=.:src .venv/bin/python scripts/analysis/cscg_vs_jepa_10seed_report.py \
    --sweep results/diagnostics/cscg_vs_jepa_10seed_20k_p0.8

Student model only; --decoder picks the decoder rows (default training_matched; others suffix every output).
Writes into --sweep:
  final_per_seed.csv        final-step metrics, one row per allocation x level x seed x arm
  summary.csv               mean, SD, 95% t-CI per allocation x level x arm x metric
  paired_differences.csv    EM-JEPA minus each EM arm, paired by seed (mean, 95% CI, Wilcoxon p, wins)
  learning_curves.csv       every checkpoint, all seeds
  learning_curves_<alloc>.png   mean and 95% t-CI per level (rows) x metric (columns)
  compute_per_seed.csv      final train_seconds and work_entries per case
  results.md                headline tables and computational cost
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ARMS = [  # (run folder, method, label, colour, line style) -- same palette as the colour-tile plots
    ("em_baselines", "short", "Short EM", "#2a78d6", (0, (1, 1.5))),
    ("em_baselines", "long", "Long EM", "#eb6834", (0, (4, 2))),
    ("jepa_mix1", "predictive", "EM-JEPA", "#1baf7a", "-"),
]
METRICS = [  # (column, label, higher is better)
    ("action_tv_similarity", "Action TV similarity", True),
    ("action_no_self_loop_tv_similarity", "Non-self-loop TV similarity", True),
    ("action_edge_f1_auc", "Action edge F1 AUC", True),
    ("action_no_self_loop_edge_f1_auc", "Non-self-loop edge F1 AUC", True),
    ("latent_precision", "Latent precision", True),
    ("latent_recall", "Concentration (latent recall)", True),
    ("eval_nll_bps", "Held-out NLL (bits/step)", False),
    ("state_coverage", "State coverage", True),
    ("clone_utilisation", "Clone utilisation", True),
]
PLOT_METRICS = ["action_tv_similarity", "action_no_self_loop_tv_similarity", "action_edge_f1_auc",
                "latent_precision", "latent_recall", "eval_nll_bps"]
HEADLINE = ["action_tv_similarity", "action_no_self_loop_tv_similarity", "action_edge_f1_auc",
            "latent_precision", "latent_recall", "eval_nll_bps"]
INK, MUTED, GRID = "#2b2b29", "#6b6a64", "#e4e3de"
LABEL = {m: l for m, l, _ in METRICS}
HIGHER = {m: h for m, _, h in METRICS}


def load(sweep: Path, evaluation: str, decoder: str) -> pd.DataFrame:
    frames = []
    for alloc_dir in sorted(p for p in sweep.iterdir() if p.is_dir()):
        for folder, method, label, *_ in ARMS:
            path = alloc_dir / folder / evaluation / "canonical_metrics_all.csv"
            if not path.exists():
                print(f"skip {alloc_dir.name}/{label}: no {path}")
                continue
            frame = pd.read_csv(path)
            frame = frame[(frame.method == method) & (frame.decoder == decoder)].copy()
            frame["allocation"], frame["arm"] = alloc_dir.name, label
            frames.append(frame)
    if not frames:
        raise SystemExit(f"no evaluations named {evaluation} under {sweep}")
    return pd.concat(frames, ignore_index=True)


METHOD_LABEL = {method: label for _, method, label, *_ in ARMS}


def compute(sweep: Path) -> pd.DataFrame:
    """Final-checkpoint training cost per case: wall-clock seconds and counted tensor-entry work."""
    rows = []
    for path in sorted(sweep.glob("*/*/level=*/seed=*/*/rows.json")):
        final = json.loads(path.read_text())[-1]
        if final["method"] not in METHOD_LABEL:
            continue
        rows.append(dict(allocation=path.relative_to(sweep).parts[0], level=final["level"], seed=final["seed"],
                         arm=METHOD_LABEL[final["method"]], train_seconds=final["train_seconds"],
                         work_entries=final["work_entries"]))
    return pd.DataFrame(rows)


def compute_markdown(cost: pd.DataFrame) -> str:
    out = ["## Computational cost (final checkpoint, mean over seeds)", "",
           "`train_seconds` is wall-clock with 8 concurrent processes on one machine (indicative only); "
           "`work_entries` is the runner's hardware-independent count of tensor entries touched.", ""]
    for alloc in sorted(cost.allocation.unique()):
        c = cost[cost.allocation == alloc]
        out += [f"### {alloc}", "",
                "| Level | Short EM s | Long EM s | EM-JEPA s | time JEPA/Long | Short EM work (M) | Long EM work (M) "
                "| EM-JEPA work (M) | work JEPA/Long |", "|---|---|---|---|---|---|---|---|---|"]
        for level in sorted(c.level.unique()):
            m = c[c.level == level].groupby("arm")[["train_seconds", "work_entries"]].mean()
            t, w = m.train_seconds, m.work_entries / 1e6
            get = lambda x, a: x.get(a, float("nan"))
            out.append(f"| {level} | {get(t, 'Short EM'):.1f} | {get(t, 'Long EM'):.1f} | {get(t, 'EM-JEPA'):.1f} | "
                       f"{get(t, 'EM-JEPA') / get(t, 'Long EM'):.2f} | {get(w, 'Short EM'):.1f} | {get(w, 'Long EM'):.1f} | "
                       f"{get(w, 'EM-JEPA'):.1f} | {get(w, 'EM-JEPA') / get(w, 'Long EM'):.2f} |")
        out.append("")
    return "\n".join(out)


def ci95(values):
    values = np.asarray(values, float)
    n = len(values)
    if n < 2:
        return np.nan
    return stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n)


def summarise(final: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (alloc, level, arm), group in final.groupby(["allocation", "level", "arm"]):
        for metric, *_ in METRICS:
            v = group[metric].dropna()
            rows.append(dict(allocation=alloc, level=level, arm=arm, metric=metric, n=len(v),
                             mean=v.mean(), sd=v.std(ddof=1), ci95=ci95(v)))
    return pd.DataFrame(rows)


def paired(final: pd.DataFrame) -> pd.DataFrame:
    rows = []
    wide = final.pivot_table(index=["allocation", "level", "seed"], columns="arm",
                             values=[m for m, *_ in METRICS])
    for baseline in ("Long EM", "Short EM"):
        for (alloc, level), group in wide.groupby(level=["allocation", "level"]):
            for metric, *_ in METRICS:
                if (metric, "EM-JEPA") not in group or (metric, baseline) not in group:
                    continue
                d = (group[(metric, "EM-JEPA")] - group[(metric, baseline)]).dropna().to_numpy()
                if len(d) == 0:
                    continue
                better = d > 0 if HIGHER[metric] else d < 0
                try:
                    p = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                except ValueError:
                    p = np.nan
                rows.append(dict(allocation=alloc, level=level, baseline=baseline, metric=metric, n=len(d),
                                 mean_diff=d.mean(), ci95=ci95(d), wilcoxon_p=p,
                                 jepa_wins=int(better.sum()), higher_is_better=HIGHER[metric]))
    return pd.DataFrame(rows)


def plot(curves: pd.DataFrame, alloc: str, path: Path, decoder: str):
    data = curves[curves.allocation == alloc]
    levels = sorted(data.level.unique())
    fig, axes = plt.subplots(len(levels), len(PLOT_METRICS), figsize=(3.1 * len(PLOT_METRICS), 2.3 * len(levels)),
                             squeeze=False, sharex=True)
    for i, level in enumerate(levels):
        for j, metric in enumerate(PLOT_METRICS):
            ax = axes[i, j]
            for _, method, label, colour, ls in ARMS:
                g = data[(data.level == level) & (data.arm == label)].groupby("step")[metric]
                if g.ngroups == 0:
                    continue
                m, half = g.mean(), g.agg(ci95).fillna(0)
                ax.plot(m.index, m.values, color=colour, ls=ls, lw=1.6, label=label)
                ax.fill_between(m.index, m - half, m + half, color=colour, alpha=0.15, lw=0)
            ax.grid(True, color=GRID, lw=0.6)
            ax.tick_params(colors=MUTED, labelsize=7.5)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if i == 0:
                ax.set_title(LABEL[metric] + (" ↑" if HIGHER[metric] else " ↓"), fontsize=9, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel(f"Level {level}", fontsize=9, color=INK)
            if i == len(levels) - 1:
                ax.set_xlabel("Observations", fontsize=8, color=MUTED)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0))
    n = data.groupby(["level", "arm"]).seed.nunique().min()
    fig.suptitle(f"EM vs EM-JEPA, {alloc} clones, {decoder} decoder: mean and 95% CI over {n} seeds", fontsize=10.5, color=INK, y=1.03)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150, facecolor="#fcfcfb", bbox_inches="tight")
    plt.close(fig)


def fmt(mean, ci):
    return f"{mean:.3f} ± {ci:.3f}" if np.isfinite(ci) else f"{mean:.3f}"


def markdown(summary, diffs, sweep, evaluation, decoder):
    out = [f"# EM vs EM-JEPA — {sweep.name}", "",
           f"Decoder `{decoder}`, student model, final checkpoint. Evaluation: `{evaluation}`. "
           "Cells are mean ± 95% t-CI over seeds. Paired differences are EM-JEPA − baseline by seed; "
           "wins count seeds where EM-JEPA is better (lower for NLL); p is two-sided Wilcoxon signed-rank.", ""]
    for alloc in sorted(summary.allocation.unique()):
        s = summary[summary.allocation == alloc]
        out += [f"## Clone allocation: {alloc}", ""]
        for metric in HEADLINE:
            out += [f"### {LABEL[metric]} {'↑' if HIGHER[metric] else '↓'}", "",
                    "| Level | n | Short EM | Long EM | EM-JEPA | Δ vs Long EM (wins, p) | Δ vs Short EM (wins, p) |",
                    "|---|---|---|---|---|---|---|"]
            for level in sorted(s.level.unique()):
                cell = {}
                for arm in ("Short EM", "Long EM", "EM-JEPA"):
                    r = s[(s.level == level) & (s.arm == arm) & (s.metric == metric)]
                    cell[arm] = fmt(r["mean"].iloc[0], r["ci95"].iloc[0]) if len(r) else "—"
                n = s[(s.level == level) & (s.metric == metric)].n.max()
                deltas = []
                for base in ("Long EM", "Short EM"):
                    r = diffs[(diffs.allocation == alloc) & (diffs.level == level) & (diffs.baseline == base)
                              & (diffs.metric == metric)]
                    if len(r):
                        r = r.iloc[0]
                        deltas.append(f"{r.mean_diff:+.3f} ± {r.ci95:.3f} ({r.jepa_wins}/{r.n}, p={r.wilcoxon_p:.3g})")
                    else:
                        deltas.append("—")
                out.append(f"| {level} | {n} | {cell['Short EM']} | {cell['Long EM']} | {cell['EM-JEPA']} | "
                           f"{deltas[0]} | {deltas[1]} |")
            out.append("")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sweep", type=Path, default=Path("results/diagnostics/cscg_vs_jepa_10seed_20k_p0.8"))
    p.add_argument("--evaluation", default="evaluation_v5_training_matched_walks10x1000_p0.8")
    p.add_argument("--decoder", default="training_matched",
                   help="Decoder rows to report, e.g. training_matched or viterbi100_pc0.001")
    args = p.parse_args()
    tag = "" if args.decoder == "training_matched" else f"_{args.decoder}"
    curves = load(args.sweep, args.evaluation, args.decoder)
    curves.to_csv(args.sweep / f"learning_curves{tag}.csv", index=False)
    final = curves[curves.step == curves.step.max()]
    final.to_csv(args.sweep / f"final_per_seed{tag}.csv", index=False)
    summary, diffs = summarise(final), paired(final)
    summary.to_csv(args.sweep / f"summary{tag}.csv", index=False)
    diffs.to_csv(args.sweep / f"paired_differences{tag}.csv", index=False)
    for alloc in sorted(curves.allocation.unique()):
        plot(curves, alloc, args.sweep / f"learning_curves_{alloc}{tag}.png", args.decoder)
    cost = compute(args.sweep)
    cost.to_csv(args.sweep / "compute_per_seed.csv", index=False)
    (args.sweep / f"results{tag}.md").write_text(markdown(summary, diffs, args.sweep, args.evaluation, args.decoder)
                                                 + "\n" + compute_markdown(cost) + "\n")
    print(f"wrote {args.sweep / f'results{tag}.md'}")


if __name__ == "__main__":
    main()
