"""Seed figure: existing metrics at the retained checkpoints, per environment x training size x arm (matched decoder).

Rows: canonical S_TV^A, interior purity, clone purity, held-out NLL (bits / symbol) -- canonical rows of room_eval.py --
and I_norm on the training stream (room_train.py assignment.jsonl). Columns: 8x5 (level 23) and 6x6 at 5k, 10k, 20k,
36k nested transitions. Leave-one-walk-in held-out similarity (final checkpoint only) is printed in each panel's corner
in the heat-map figure. -> em_rooms/dataset_size/seed{s}_trajectories.png (line plots) and seed{s}_heatmaps.png (the same
metrics as heat maps: rows arm x training size, columns retained checkpoints; plus final leave-one-walk-in held-out
similarity, arm x size, under the matched and the cross decoder).

PYTHONPATH=.:src .venv/bin/python scripts/em_prob/ablation_figure.py --seed 0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results/diagnostics/em_rooms"
ENVS = (("L23", "8x5 (level 23)"), ("N6", "6x6"), ("N7", "7x7"), ("R9x5", "9x5")); SIZES = (5000, 10000, 20000, 36000)
ARMS = ("nll", "hl040", "hl080", "hl160", "oracle")
COLOURS = dict(zip(ARMS, ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")))       # validated default slots 1-5
ROWS = (("S_TV_A", "S_TV^A"), ("interior_purity", "interior purity"), ("purity", "clone purity"),
        ("heldout_nll_bits", "held-out NLL (bits)"), ("I_norm", "I_norm (train)"))
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def series(d, arm):
    e, r = d / "eval" / arm, d / "runs" / arm
    if not (e / "canonical.json").exists():
        return None
    rows = json.loads((e / "canonical.json").read_text())["rows"]
    asg = {x["iteration"]: x for x in map(json.loads, (r / "assignment.jsonl").read_text().splitlines()) if x}
    h = json.loads((e / "heldout_loo.json").read_text())["stats"]["heldout_similarity"]["mean"] if (e / "heldout_loo.json").exists() else None
    out = {m: [(x["step"], x[m]) for x in rows if x["step"] > 0] for m, _ in ROWS if m != "I_norm"}
    out["I_norm"] = [(k, v["I_norm"]) for k, v in sorted(asg.items()) if k > 0]
    return out, h


def main():
    p = argparse.ArgumentParser(); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="+", help="across-seeds figures instead of one seed"); args = p.parse_args()
    if args.seeds:
        across_seeds(args.seeds); return
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False})
    cols = [(e, name, n) for e, name in ENVS for n in SIZES]
    fig, ax = plt.subplots(len(ROWS), len(cols), figsize=(2.15 * len(cols), 1.9 * len(ROWS) + 0.8), sharex=True, sharey="row")
    for j, (env, name, n) in enumerate(cols):
        d = OUT / f"{env}_n{n}" / f"seed={args.seed}"; held = []
        for a in ARMS:
            got = series(d, a)
            if not got:
                continue
            s, h = got; held.append((a, h))
            for i, (m, _) in enumerate(ROWS):
                pts = s[m]
                ax[i, j].plot([k for k, _ in pts], [v for _, v in pts], color=COLOURS[a], lw=1.8, marker="o", ms=3,
                              markeredgecolor="white", markeredgewidth=0.6, label=a if (i, j) == (0, 0) else None, zorder=3)
        ax[0, j].set_title(f"{name}\n{n // 1000}k transitions", color=INK, fontsize=8.5, loc="left")
    for i, (m, lab) in enumerate(ROWS):
        ax[i, 0].set_ylabel(lab)
        for j in range(len(cols)):
            A = ax[i, j]; A.set_xscale("log"); A.grid(axis="y", color=GRID, lw=0.7); A.set_axisbelow(True)
            if m == "heldout_nll_bits":
                A.set_yscale("log")
    for j in range(len(cols)):
        ax[-1, j].set_xlabel("EM iteration"); ax[-1, j].set_xticks([100, 1000, 10000])
    for j in range(len(cols)):                       # separate the two environments
        if j == len(SIZES):
            for i in range(len(ROWS)):
                ax[i, j].spines["left"].set_color(INK)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=9)
    fig.text(0.5, 0.004, f"seed {args.seed}; each arm's training-matched decoder (nll: full-walk posterior marginal; "
             "hlXXX, oracle: lag-1 predictive); retained checkpoints 50 ... 20,000",
             ha="center", color=INK2, fontsize=7)
    fig.tight_layout(rect=(0, 0.015, 1, 0.965))
    (OUT / "dataset_size").mkdir(parents=True, exist_ok=True)
    f = OUT / "dataset_size" / f"seed{args.seed}_trajectories.png"; fig.savefig(f, dpi=150); print(f); plt.close(fig)
    heatmaps(args.seed)


RAMP = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")         # blue 100 -> 700


def cross_heldout(d, arm):
    c = "lag1" if arm == "nll" else "full"; f = d / "eval" / arm / f"cross_decoder={c}" / "heldout_loo.json"
    return json.loads(f.read_text())["stats"]["heldout_similarity"]["mean"] if f.exists() else None


def heatmaps(seed):
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
    cmap = LinearSegmentedColormap.from_list("blue", RAMP); cmap.set_bad("#f2f2f2")
    steps = (50, 100, 250, 500, 1000, 2000, 5000, 10000, 20000)
    ylab = [f"{a}  {n // 1000}k" for a in ARMS for n in SIZES]
    fig = plt.figure(figsize=(21, 5.25 * len(ENVS)))
    gs = fig.add_gridspec(len(ENVS), len(ROWS) + 2, width_ratios=[1] * len(ROWS) + [0.6, 0.6], hspace=0.28, wspace=0.18)
    for i, (env, name) in enumerate(ENVS):
        data = {}
        for a in ARMS:
            for n in SIZES:
                got = series(OUT / f"{env}_n{n}" / f"seed={seed}", a)
                data[(a, n)] = got[0] if got else None
        for j, (m, lab) in enumerate(ROWS):
            M = np.full((len(ylab), len(steps)), np.nan)
            for r, (a, n) in enumerate((a, n) for a in ARMS for n in SIZES):
                if data[(a, n)]:
                    v = dict(data[(a, n)][m])
                    M[r] = [v.get(k, np.nan) for k in steps]
            A = fig.add_subplot(gs[i, j])
            norm = LogNorm(vmin=np.nanmin(M), vmax=np.nanmax(M)) if m == "heldout_nll_bits" else Normalize(vmin=np.nanmin(M), vmax=1.0)
            im = A.imshow(np.ma.masked_invalid(M), aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
            for b in range(1, len(ARMS)):
                A.axhline(b * len(SIZES) - 0.5, color="white", lw=2)
            A.set_xticks(range(len(steps))); A.set_xticklabels([f"{k:,}" if k < 1000 else f"{k // 1000}k" for k in steps], fontsize=6.5)
            A.set_yticks(range(len(ylab))); A.set_yticklabels(ylab if j == 0 else [], fontsize=7)
            A.tick_params(length=0)
            for sp in A.spines.values():
                sp.set_visible(False)
            A.set_title(f"{name}: {lab}" if j == 0 else lab, color=INK, fontsize=8.5, loc="left")
            if i == 1:
                A.set_xlabel("EM iteration")
            cb = fig.colorbar(im, ax=A, orientation="horizontal", fraction=0.04, pad=0.09 if i == 1 else 0.06)
            cb.ax.tick_params(labelsize=6, length=2); cb.outline.set_visible(False)
        for k, (title, get) in enumerate((("held-out sim.\nmatched decoder", lambda d, a: series(d, a)[1] if series(d, a) else None),
                                           ("held-out sim.\ncross decoder", cross_heldout))):
            H = np.full((len(ARMS), len(SIZES)), np.nan)
            for r, a in enumerate(ARMS):
                for c, n in enumerate(SIZES):
                    v = get(OUT / f"{env}_n{n}" / f"seed={seed}", a)
                    H[r, c] = np.nan if v is None else v
            A = fig.add_subplot(gs[i, len(ROWS) + k])
            A.imshow(np.ma.masked_invalid(H), aspect="auto", cmap=cmap, norm=Normalize(vmin=0.7, vmax=1.0), interpolation="nearest")
            for r in range(len(ARMS)):
                for c in range(len(SIZES)):
                    v = H[r, c]
                    A.text(c, r, "–" if np.isnan(v) else f"{v:.3f}", ha="center", va="center", fontsize=6.5,
                           color=INK2 if np.isnan(v) else ("white" if v > 0.88 else INK))
            A.set_xticks(range(len(SIZES))); A.set_xticklabels([f"{n // 1000}k" for n in SIZES], fontsize=7)
            A.set_yticks(range(len(ARMS))); A.set_yticklabels(ARMS if k == 0 else [], fontsize=7); A.tick_params(length=0)
            for sp in A.spines.values():
                sp.set_visible(False)
            A.set_title(title, color=INK, fontsize=8.5, loc="left")
            if i == 1:
                A.set_xlabel("training transitions")
    fig.text(0.5, 0.01, f"seed {seed}; colour: darker = larger value (held-out NLL on a log scale); grey / – = not yet available. "
             "Matched decoder: nll full-walk posterior marginal, hlXXX / oracle lag-1 predictive; cross = the other one. "
             "Held-out sim. = leave-one-walk-in, final checkpoint; colour range 0.70-1.00.", ha="center", color=INK2, fontsize=7.5)
    f = OUT / "dataset_size" / f"seed{seed}_heatmaps.png"; fig.savefig(f, dpi=150, bbox_inches="tight"); print(f); plt.close(fig)


def across_seeds(seeds):
    """Line plots: seed mean (bold) + each seed (thin); heat maps: seed means; final held-out: mean and recovered count."""
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False})
    steps = (50, 100, 250, 500, 1000, 2000, 5000, 10000, 20000)
    S = {}                                                    # (env, n, arm, seed) -> (series, own held-out, cross held-out)
    for env, _ in ENVS:
        for n in SIZES:
            for a in ARMS:
                for sd in seeds:
                    d = OUT / f"{env}_n{n}" / f"seed={sd}"; got = series(d, a)
                    if got:
                        S[(env, n, a, sd)] = (got[0], got[1], cross_heldout(d, a))

    def mean_curve(env, n, a, m):
        cur = [dict(S[(env, n, a, sd)][0][m]) for sd in seeds if (env, n, a, sd) in S]
        return [float(np.mean([c[k] for c in cur if k in c])) if any(k in c for c in cur) else np.nan for k in steps], cur, len(cur)

    tag = "-".join(map(str, seeds)); cols = [(e, name, n) for e, name in ENVS for n in SIZES]
    fig, ax = plt.subplots(len(ROWS), len(cols), figsize=(2.15 * len(cols), 1.9 * len(ROWS) + 0.8), sharex=True, sharey="row")
    for j, (env, name, n) in enumerate(cols):
        for a in ARMS:
            for i, (m, _) in enumerate(ROWS):
                mc, cur, k = mean_curve(env, n, a, m)
                if not k:
                    continue
                for c in cur:
                    ks = [x for x in steps if x in c]
                    ax[i, j].plot(ks, [c[x] for x in ks], color=COLOURS[a], lw=0.8, alpha=0.35, zorder=2)
                ax[i, j].plot(steps, mc, color=COLOURS[a], lw=2, marker="o", ms=3, markeredgecolor="white", markeredgewidth=0.6,
                              label=a if (i, j) == (0, 0) else None, zorder=3)
        ax[0, j].set_title(f"{name}\n{n // 1000}k transitions", color=INK, fontsize=8.5, loc="left")
    for i, (m, lab) in enumerate(ROWS):
        ax[i, 0].set_ylabel(lab)
        for j in range(len(cols)):
            A = ax[i, j]; A.set_xscale("log"); A.grid(axis="y", color=GRID, lw=0.7); A.set_axisbelow(True)
            if m == "heldout_nll_bits":
                A.set_yscale("log")
    for j in range(len(cols)):
        ax[-1, j].set_xlabel("EM iteration"); ax[-1, j].set_xticks([100, 1000, 10000])
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=9)
    fig.text(0.5, 0.004, f"seeds {', '.join(map(str, seeds))}: bold = mean over seeds, thin = individual seeds; each arm's training-matched decoder "
             "(nll: full-walk posterior marginal; hlXXX, oracle: lag-1 predictive); retained checkpoints 50 ... 20,000",
             ha="center", color=INK2, fontsize=7)
    fig.tight_layout(rect=(0, 0.015, 1, 0.965))
    f = OUT / "dataset_size" / f"seeds{tag}_trajectories.png"; fig.savefig(f, dpi=150); print(f); plt.close(fig)

    cmap = LinearSegmentedColormap.from_list("blue", RAMP); cmap.set_bad("#f2f2f2")
    ylab = [f"{a}  {n // 1000}k" for a in ARMS for n in SIZES]
    fig = plt.figure(figsize=(21, 5.25 * len(ENVS)))
    gs = fig.add_gridspec(len(ENVS), len(ROWS) + 2, width_ratios=[1] * len(ROWS) + [0.6, 0.6], hspace=0.28, wspace=0.18)
    for i, (env, name) in enumerate(ENVS):
        for j, (m, lab) in enumerate(ROWS):
            M = np.array([mean_curve(env, n, a, m)[0] for a in ARMS for n in SIZES])
            A = fig.add_subplot(gs[i, j])
            norm = LogNorm(vmin=np.nanmin(M), vmax=np.nanmax(M)) if m == "heldout_nll_bits" else Normalize(vmin=np.nanmin(M), vmax=1.0)
            im = A.imshow(np.ma.masked_invalid(M), aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
            for b in range(1, len(ARMS)):
                A.axhline(b * len(SIZES) - 0.5, color="white", lw=2)
            A.set_xticks(range(len(steps))); A.set_xticklabels([f"{k:,}" if k < 1000 else f"{k // 1000}k" for k in steps], fontsize=6.5)
            A.set_yticks(range(len(ylab))); A.set_yticklabels(ylab if j == 0 else [], fontsize=7); A.tick_params(length=0)
            for sp in A.spines.values():
                sp.set_visible(False)
            A.set_title(f"{name}: {lab}" if j == 0 else lab, color=INK, fontsize=8.5, loc="left")
            if i == 1:
                A.set_xlabel("EM iteration")
            cb = fig.colorbar(im, ax=A, orientation="horizontal", fraction=0.04, pad=0.09 if i == 1 else 0.06)
            cb.ax.tick_params(labelsize=6, length=2); cb.outline.set_visible(False)
        for k, (title, idx) in enumerate((("held-out sim., matched\nmean (recovered / seeds)", 1), ("held-out sim., cross decoder\nmean (recovered / seeds)", 2))):
            H = np.full((len(ARMS), len(SIZES)), np.nan); lab = {}
            for r, a in enumerate(ARMS):
                for c, n in enumerate(SIZES):
                    v = [S[(env, n, a, sd)][idx] for sd in seeds if (env, n, a, sd) in S and S[(env, n, a, sd)][idx] is not None]
                    if v:
                        H[r, c] = np.mean(v); lab[(r, c)] = f"{np.mean(v):.3f}\n{sum(x >= 0.99 for x in v)}/{len(v)}"
            A = fig.add_subplot(gs[i, len(ROWS) + k])
            A.imshow(np.ma.masked_invalid(H), aspect="auto", cmap=cmap, norm=Normalize(vmin=0.7, vmax=1.0), interpolation="nearest")
            for (r, c), t in lab.items():
                A.text(c, r, t, ha="center", va="center", fontsize=6.5, color="white" if H[r, c] > 0.88 else INK)
            A.set_xticks(range(len(SIZES))); A.set_xticklabels([f"{n // 1000}k" for n in SIZES], fontsize=7)
            A.set_yticks(range(len(ARMS))); A.set_yticklabels(ARMS if k == 0 else [], fontsize=7); A.tick_params(length=0)
            for sp in A.spines.values():
                sp.set_visible(False)
            A.set_title(title, color=INK, fontsize=8.5, loc="left")
            if i == 1:
                A.set_xlabel("training transitions")
    fig.text(0.5, 0.01, f"mean over seeds {', '.join(map(str, seeds))}; colour: darker = larger value (held-out NLL on a log scale). "
             "Matched decoder: nll full-walk posterior marginal, hlXXX / oracle lag-1 predictive; cross = the other one. "
             "Held-out sim. = leave-one-walk-in, final checkpoint; recovered = held-out >= 0.99; colour range 0.70-1.00.",
             ha="center", color=INK2, fontsize=7.5)
    f = OUT / "dataset_size" / f"seeds{tag}_heatmaps.png"; fig.savefig(f, dpi=150, bbox_inches="tight"); print(f); plt.close(fig)


if __name__ == "__main__":
    main()
