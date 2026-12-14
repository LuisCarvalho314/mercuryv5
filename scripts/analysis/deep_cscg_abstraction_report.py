"""Report for deep_cscg_abstraction_eval.py.

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_abstraction_report.py \
    --eval results/diagnostics/deep_cscg_l23_abstractions_v1 --steps 5000
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ARM_LABEL = {"readout_linear": "Linear readout", "readout_product": "Product readout", "product": "Product+output",
             "mono_gt": "Monolith GT-size", "mono_matched": "Monolith param-matched"}
REP_LABEL = {"expert1": "expert 1", "expert2": "expert 2", "joint_raw": "joint raw (T1⊗T2)",
             "joint_cond": "joint compatibility-conditioned", "output": "output CSCG", "mono": "monolith"}
EXPERT_ARMS = ["readout_linear", "readout_product", "product"]
MAIN = ["row", "col", "corner_region", "corner_distance", "horizontal_boundary_distance", "vertical_boundary_distance",
        "vertical_boundary_proximity_direction", "nearest_boundary_distance", "boundary_identity"]
SHORT = {"row": "row", "col": "col", "corner_identity": "corner id", "corner_region": "corner region",
         "corner_distance": "corner dist", "horizontal_boundary_distance": "N/S bdry dist",
         "vertical_boundary_distance": "W/E bdry dist", "horizontal_boundary_proximity_direction": "N/S prox-dir",
         "vertical_boundary_proximity_direction": "W/E prox-dir", "nearest_boundary_distance": "nearest bdry dist",
         "boundary_identity": "bdry identity", "row_x_col": "row×col", "row_x_vertical_boundary_proximity": "row×W/E prox",
         "col_x_horizontal_boundary_proximity": "col×N/S prox", "row_x_corner_region": "row×corner region",
         "horizontal_x_vertical_boundary_distance": "N/S×W/E dist", "physical": "physical"}


def ci(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) < 2:
        return (float(v[0]) if len(v) else np.nan), np.nan
    return float(v.mean()), float(stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def fmt(v, d=3):
    m, h = ci(v)
    return "—" if not np.isfinite(m) else (f"{m:.{d}f}" if not np.isfinite(h) else f"{m:.{d}f} ± {h:.{d}f}")


def load(path, steps):
    meta = json.loads(next(path.glob("level=*/abstractions.json")).read_text())
    rows = []
    for f in sorted(path.glob(f"level=*/seed=*/steps={steps}/*/case.json")):
        case = json.loads(f.read_text())
        for rep, e in case["representations"].items():
            for weighting, scores in e["scores"].items():
                for abst, s in scores.items():
                    rows.append(dict(seed=case["seed"], arm=case["arm"], rep=rep, weighting=weighting, abstraction=abst,
                                     best=e["best"], gain=e["gain"].get(abst), info=e["info"].get(abst),
                                     incompatible=e.get("incompatible_mass"), case_dir=str(f.parent), **{
                                         k: v for k, v in s.items() if not isinstance(v, list)},
                                     tv_by_action=s["tv_by_action"], preserve=s["preserve_probability"]))
    fails = list(path.glob(f"level=*/seed=*/steps={steps}/*/failure.json"))
    df = pd.DataFrame(rows)
    null = {a["name"]: a["null_obs_only_tv"] for a in meta["abstractions"]}
    if not df.empty:   # TV gain relative to the observation-only null, for every abstraction (eligible or not)
        df["gain"] = [(null[a] - t) / null[a] if null[a] > 0 else np.nan for a, t in zip(df.abstraction, df.tv)]
    return meta, df, fails


def catalogue(meta, lines, figdir):
    A = meta["abstractions"]
    lines += ["## 1. Ground-truth abstractions (built from the level-23 geometry only)\n",
              "Abstract tensors aggregate the physical tensor with uniform weights w(s | i, a) (primary) and with the "
              "evaluation-walk occupancy (secondary). Markov = strongly lumpable under every action. Ambiguity = mean TV "
              "between member cells' aggregated rows and the lumped row (0 iff Markov). 'Null TV' = canonical TV of the "
              "observation-only model (one state per observation class; best Markov model without latent information) "
              "under the same frozen-alignment protocol. Observable = a function of the wall-adjacency observation "
              "(not eligible as a learned abstraction). Obs-equivalent = identical partition once paired with the "
              "observation (every expert clone carries its observation, so these are indistinguishable).\n",
              "| abstraction | states | Markov (unif / occ) | ambiguity (unif / occ) | null TV | N | E | S | W | notes |",
              "| --- | ---: | --- | --- | ---: | --- | --- | --- | --- | --- |"]
    for a in A:
        roles = [f"{r['role']} ({r['preserve_probability']:.2f})" for r in a["uniform_roles"]]
        notes = []
        if a["observable"]: notes.append("observable")
        if a["duplicate_of"]: notes.append(f"= {a['duplicate_of']}")
        if a["obs_equivalent_to"]: notes.append(f"≡ {a['obs_equivalent_to']} given obs")
        lines.append(f"| {a['name']} | {a['n_states']} | {a['uniform_markov']} / {a['occupancy_markov']} | "
                     f"{a['uniform_ambiguity']:.3f} / {a['occupancy_ambiguity']:.3f} | {a['null_obs_only_tv']:.3f} | "
                     + " | ".join(roles) + f" | {'; '.join(notes)} |")
    lines.append("\nAction roles: preserve / change / mixed, with the occupancy-weighted probability of keeping the "
                 "abstract state in brackets.\n")
    lines += ["**Composite abstractions: is the factorisation dynamically valid?** TV between the directly built composite "
              "tensor and the Kronecker product of its constituents (uniform / occupancy weights), and Kronecker mass on "
              "constituent pairs that no cell realises.\n",
              "| composite | states | direct Markov | Kronecker TV (unif) | Kronecker TV (occ) | unrealised Kronecker mass (unif) |",
              "| --- | ---: | --- | ---: | ---: | ---: |"]
    for a in A:
        if a["kronecker"]:
            lines.append(f"| {a['name']} | {a['n_states']} | {a['kronecker']['direct_markov']} | {a['kronecker']['kron_tv']:.3f} | "
                         f"{a['kronecker_occupancy']['kron_tv']:.3f} | {a['kronecker']['kron_unrealised_mass']:.3f} |")
    # partition figure
    pos = np.array(meta["positions"]); r0, c0 = pos.min(0)
    n = len(A); cols = 6
    fig, axes = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(3.0 * cols, 2.2 * np.ceil(n / cols)))
    for ax, a in zip(axes.ravel(), A):
        grid = np.full((pos[:, 0].max() - r0 + 1, pos[:, 1].max() - c0 + 1), np.nan)
        lab = np.array(a["labels"])
        grid[pos[:, 0] - r0, pos[:, 1] - c0] = lab
        ax.imshow(grid, cmap="tab20" if a["n_states"] <= 20 else "nipy_spectral")
        if a["n_states"] <= 12:
            for (rr, cc), v in zip(pos, lab):
                ax.text(cc - c0, rr - r0, a["value_names"][v][:7], ha="center", va="center", fontsize=4.5)
        ax.set_title(f"{SHORT.get(a['name'], a['name'])} ({a['n_states']}{', M' if a['uniform_markov'] else ''})", fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Ground-truth abstraction partitions of the level-23 interior (M = Markov)", fontsize=9)
    fig.tight_layout(); fig.savefig(figdir / "abstraction_partitions.png", dpi=150); plt.close(fig)


def per_expert(df, meta, lines):
    amb = {a["name"]: a["uniform_ambiguity"] for a in meta["abstractions"]}
    null = {a["name"]: a["null_obs_only_tv"] for a in meta["abstractions"]}
    u = df[df.weighting == "uniform"]
    cols = ["row", "col", "corner_region", "corner_distance", "horizontal_boundary_distance", "vertical_boundary_distance",
            "nearest_boundary_distance"]
    lines += ["\n## 2. Individual experts against every candidate abstraction\n",
              "Canonical action-conditioned TV (uniform-weight reference; alignment fitted on calibration walks and "
              "frozen). Reference values: " + ", ".join(f"{SHORT[c]} null {null[c]:.2f} / ambiguity {amb[c]:.2f}" for c in cols) + ".\n",
              "Best-supported = finest eligible abstraction passing coverage ≥ 0.8, conditional information ≥ 0.25 and "
              "≥ 50% TV reduction relative to the observation-only null (validated on synthetic experts, including "
              "selective-but-random and action-scrambled degenerates). Gain in brackets.\n",
              "| arm | seed | expert | " + " | ".join(f"{SHORT[c]} TV" for c in cols) + " | best-supported (gain, coverage, info) |",
              "|" + " --- |" * (3 + len(cols) + 1)]
    for arm in EXPERT_ARMS:
        for seed in sorted(u.seed.unique()):
            for rep in ("expert1", "expert2"):
                q = u[(u.arm == arm) & (u.seed == seed) & (u.rep == rep)].set_index("abstraction")
                if q.empty:
                    continue
                best = q.best.iloc[0]
                tag = "none" if best == "none" else (f"**{SHORT[best]}** ({q.loc[best, 'gain']:.2f}, "
                                                    f"{q.loc[best, 'coverage']:.2f}, {q.loc[best, 'info']:.2f})")
                lines.append(f"| {ARM_LABEL[arm]} | {seed} | {rep[-1]} | " + " | ".join(f"{q.loc[c, 'tv']:.3f}" for c in cols)
                             + f" | {tag} |")


def joint_tables(df, meta, lines):
    u = df[df.weighting == "uniform"]
    cols = ["physical", "row", "col", "corner_region", "horizontal_boundary_distance", "vertical_boundary_distance",
            "horizontal_x_vertical_boundary_distance", "corner_distance"]
    lines += ["\n## 3. Joint representations, output CSCGs and monoliths\n",
              "Same protocol. 'physical' = row×col = the full environment (40 states). Seed mean ± 95% t-interval (n = 10); "
              "best-supported counts over seeds.\n",
              "| arm | representation | incompatible mass | " + " | ".join(f"{SHORT[c]} TV" for c in cols) + " | best-supported (count) |",
              "|" + " --- |" * (3 + len(cols) + 1)]
    order = [("mono_gt", "mono"), ("mono_matched", "mono"), ("readout_linear", "joint_raw"), ("readout_linear", "joint_cond"),
             ("readout_product", "joint_raw"), ("readout_product", "joint_cond"), ("product", "joint_raw"),
             ("product", "joint_cond"), ("product", "output")]
    for arm, rep in order:
        q = u[(u.arm == arm) & (u.rep == rep)]
        if q.empty:
            continue
        counts = Counter(q.drop_duplicates("seed").best)
        inc = fmt(q.drop_duplicates("seed").incompatible) if rep == "joint_raw" else "—"
        lines.append(f"| {ARM_LABEL[arm]} | {REP_LABEL[rep]} | {inc} | " +
                     " | ".join(fmt(q[q.abstraction == c].tv) for c in cols) + " | " +
                     ", ".join(f"{SHORT.get(k, k)} {v}" for k, v in counts.most_common()) + " |")
    lines += ["\n**Coverage and frozen purity on the physical environment**\n",
              "| arm | representation | coverage | purity | concentration | non-self TV |", "| --- | --- | --- | --- | --- | --- |"]
    for arm, rep in order:
        q = u[(u.arm == arm) & (u.rep == rep) & (u.abstraction == "physical")]
        if not q.empty:
            lines.append(f"| {ARM_LABEL[arm]} | {REP_LABEL[rep]} | {fmt(q.coverage)} | {fmt(q.purity)} | {fmt(q.concentration)} | {fmt(q.nonself_tv)} |")


def summary_by_abstraction(df, meta, lines):
    u = df[df.weighting == "uniform"]
    abst = [a["name"] for a in meta["abstractions"]]
    lines += ["\n## 4. Aggregate TV by representation × abstraction (uniform reference; occupancy reference in brackets)\n",
              "| representation | " + " | ".join(SHORT[a] for a in abst) + " |", "|" + " --- |" * (1 + len(abst))]
    o = df[df.weighting == "occupancy"]
    for arm in ["mono_gt", "mono_matched"] + EXPERT_ARMS:
        for rep in ("mono", "expert_row", "expert_other", "joint_raw", "joint_cond", "output"):
            if rep.startswith("expert_"):
                q, qo = split_experts(u, arm, rep), split_experts(o, arm, rep)
            else:
                q, qo = u[(u.arm == arm) & (u.rep == rep)], o[(o.arm == arm) & (o.rep == rep)]
            if q is None or q.empty:
                continue
            label = {"expert_row": "row-selective expert", "expert_other": "other expert"}.get(rep) or REP_LABEL[rep]
            lines.append(f"| {ARM_LABEL[arm]}: {label} | " + " | ".join(
                f"{ci(q[q.abstraction == a].tv)[0]:.2f} ({ci(qo[qo.abstraction == a].tv)[0]:.2f})" for a in abst) + " |")
    lines.append("| *observation-only null* | " + " | ".join(f"{a['null_obs_only_tv']:.2f}" for a in meta["abstractions"]) + " |")
    lines.append("| *irreducible ambiguity (unif)* | " + " | ".join(f"{a['uniform_ambiguity']:.2f}" for a in meta["abstractions"]) + " |")


def split_experts(u, arm, which):
    """Per seed: 'row' = the expert with the higher conditional row information."""
    q = u[(u.arm == arm) & u.rep.isin(["expert1", "expert2"])]
    if q.empty:
        return None
    info = q[q.abstraction == "row"].set_index(["seed", "rep"])["info"]
    keep = []
    for seed in q.seed.unique():
        r1, r2 = info.get((seed, "expert1"), 0) or 0, info.get((seed, "expert2"), 0) or 0
        row = "expert1" if r1 >= r2 else "expert2"
        keep.append((seed, row if which == "expert_row" else ("expert2" if row == "expert1" else "expert1")))
    idx = pd.MultiIndex.from_tuples(keep, names=["seed", "rep"])
    return q.set_index(["seed", "rep"]).loc[lambda d: d.index.isin(idx)].reset_index()


def selective_vs_dynamical(df, lines):
    u = df[df.weighting == "uniform"]
    lines += ["\n## 5. Selectivity versus dynamics (the central distinction)\n",
              "For each expert and abstraction: selective = conditional information ≥ 0.25; dynamical = TV gain ≥ 0.5 "
              "over the observation-only null with coverage ≥ 0.8. Counts over 20 experts (10 seeds × 2) per arm.\n",
              "| arm | abstraction | selective | dynamical | selective but not dynamical | mean TV gain of selective experts |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for arm in EXPERT_ARMS:
        for a in ["row", "col", "corner_region", "horizontal_boundary_distance", "corner_distance", "nearest_boundary_distance"]:
            q = u[(u.arm == arm) & u.rep.isin(["expert1", "expert2"]) & (u.abstraction == a)]
            if q.empty:
                continue
            sel = q["info"].fillna(0) >= 0.25
            dyn = (q.gain.fillna(-9) >= 0.5) & (q.coverage >= 0.8)
            lines.append(f"| {ARM_LABEL[arm]} | {SHORT[a]} | {int(sel.sum())} | {int(dyn.sum())} | {int((sel & ~dyn).sum())} | "
                         f"{fmt(q[sel].gain, 2)} |")
    lines += ["\n**Distribution of best-supported abstractions across seeds**\n",
              "| arm | representation | " + "best-supported abstraction counts |", "| --- | --- | --- |"]
    for arm in EXPERT_ARMS + ["mono_gt", "mono_matched"]:
        for rep in ("expert1", "expert2", "joint_cond", "joint_raw", "output", "mono"):
            q = u[(u.arm == arm) & (u.rep == rep)].drop_duplicates("seed")
            if not q.empty:
                lines.append(f"| {ARM_LABEL[arm]} | {REP_LABEL[rep]} | " +
                             ", ".join(f"{SHORT.get(k, k)} {v}" for k, v in Counter(q.best).most_common()) + " |")
    lines += ["\n**Expert-pair specialisation per seed** (best-supported of expert 1 / expert 2)\n",
              "| arm | " + " | ".join(f"s{s}" for s in sorted(u.seed.unique())) + " |", "|" + " --- |" * (1 + u.seed.nunique())]
    for arm in EXPERT_ARMS:
        cells = []
        for s in sorted(u.seed.unique()):
            b = [u[(u.arm == arm) & (u.seed == s) & (u.rep == r)].best for r in ("expert1", "expert2")]
            cells.append(" / ".join(SHORT.get(x.iloc[0], x.iloc[0]) if len(x) else "—" for x in b))
        lines.append(f"| {ARM_LABEL[arm]} | " + " | ".join(cells) + " |")


def paired(df, lines):
    u = df[df.weighting == "uniform"]
    lines += ["\n## 6. Paired comparisons (same seeds and walks; Wilcoxon signed-rank; Δ = first − second, lower TV better)\n",
              "| comparison | abstraction | Δ TV | first better | p |", "| --- | --- | --- | ---: | ---: |"]
    def series(arm, rep, a):
        if rep in ("expert_best",):
            q = u[(u.arm == arm) & u.rep.isin(["expert1", "expert2"]) & (u.abstraction == a)]
            return q.groupby("seed").tv.min()
        return u[(u.arm == arm) & (u.rep == rep) & (u.abstraction == a)].set_index("seed").tv
    comps = []
    for arm in EXPERT_ARMS:
        for a in ("physical", "row", "col", "corner_region", "horizontal_x_vertical_boundary_distance"):
            comps.append((f"{ARM_LABEL[arm]}: joint-cond vs better expert", (arm, "joint_cond"), (arm, "expert_best"), a))
        comps.append((f"{ARM_LABEL[arm]}: joint-raw vs joint-cond", (arm, "joint_raw"), (arm, "joint_cond"), "physical"))
    for arm in EXPERT_ARMS:
        for mono in ("mono_gt", "mono_matched"):
            comps.append((f"{ARM_LABEL[arm]} joint-cond vs {ARM_LABEL[mono]}", (arm, "joint_cond"), (mono, "mono"), "physical"))
    comps += [(f"Output CSCG vs {ARM_LABEL[m]}", ("product", "output"), (m, "mono"), "physical") for m in ("mono_gt", "mono_matched")]
    comps += [("Output CSCG vs its joint-cond", ("product", "output"), ("product", "joint_cond"), a)
              for a in ("physical", "row", "col")]
    comps += [("Product readout vs linear readout: row-selective expert", None, None, "row")]
    for title, A, B, a in comps:
        if A is None:
            x = split_experts(u[u.abstraction == a], "readout_product", "expert_row").set_index("seed").tv
            y = split_experts(u[u.abstraction == a], "readout_linear", "expert_row").set_index("seed").tv
        else:
            x, y = series(*A, a), series(*B, a)
        d = (x - y).dropna()
        if len(d) < 2:
            continue
        p = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.
        lines.append(f"| {title} | {SHORT[a]} | {fmt(d)} | {int((d < 0).sum())}/{len(d)} | {p:.3g} |")


def heatmaps(df, meta, figdir):
    u = df[df.weighting == "uniform"]
    abst = [a["name"] for a in meta["abstractions"] if not a["observable"] and not a["duplicate_of"]]
    for value, cmap, title, vmin, vmax in (("tv", "viridis_r", "canonical TV", 0, 1),
                                           ("gain", "RdBu", "TV gain vs observation-only null", -1, 1)):
        fig, axes = plt.subplots(1, 3, figsize=(16, 7), sharey=True)
        for ax, arm in zip(axes, EXPERT_ARMS):
            q = u[(u.arm == arm) & u.rep.isin(["expert1", "expert2"])]
            M = q.pivot_table(index=["seed", "rep"], columns="abstraction", values=value)[abst]
            im = ax.imshow(M.values, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_xticks(range(len(abst))); ax.set_xticklabels([SHORT[a] for a in abst], rotation=70, fontsize=7)
            ax.set_yticks(range(len(M))); ax.set_yticklabels([f"s{s} e{r[-1]}" for s, r in M.index], fontsize=6)
            best = q.drop_duplicates(["seed", "rep"]).set_index(["seed", "rep"]).best
            for i, key in enumerate(M.index):
                if best[key] in abst:
                    ax.add_patch(plt.Rectangle((abst.index(best[key]) - .5, i - .5), 1, 1, fill=False, ec="k", lw=1.2))
            ax.set_title(ARM_LABEL[arm], fontsize=9)
        fig.colorbar(im, ax=axes, shrink=0.6, label=title)
        fig.suptitle(f"Experts × abstractions: {title} (boxes = best-supported)", fontsize=10)
        fig.savefig(figdir / f"heatmap_experts_{value}.png", dpi=140, bbox_inches="tight"); plt.close(fig)


def representative(df, meta, path, figdir):
    """Per expert arm: the seed with median row TV of the row-selective expert; learned (projected) vs ground-truth
    row and column dynamics, raw tensor, and spatial clone activation map."""
    u = df[df.weighting == "uniform"]
    pos = np.array(meta["positions"]); r0, c0 = pos.min(0)
    tensors = np.load(next(path.glob("level=*/abstract_tensors.npz")))
    names = "NESW"
    for arm in EXPERT_ARMS:
        rowexp = split_experts(u[u.abstraction == "row"], arm, "expert_row")
        if rowexp is None or rowexp.empty:
            continue
        med = rowexp.sort_values("tv").iloc[len(rowexp) // 2]
        seed, rep = med.seed, med.rep
        other = "expert2" if rep == "expert1" else "expert1"
        data = np.load(Path(med.case_dir) / "figures.npz")
        fig, axes = plt.subplots(4, 9, figsize=(18, 8.5))
        for row_i, (r, a) in enumerate(((rep, "row"), (rep, "col"), (other, "row"), (other, "col"))):
            P = data[f"{r}__{a}__projected"]; G = tensors[f"{a}__uniform"]; V = G.shape[1]
            for k in range(4):
                axes[row_i, k].imshow(P[k], vmin=0, vmax=1, cmap="viridis")
                axes[row_i, k].set_title(f"{r} → {a} {names[k]}", fontsize=6)
                axes[row_i, 4 + k].imshow(np.c_[G[k], np.zeros(V)], vmin=0, vmax=1, cmap="viridis")
                axes[row_i, 4 + k].set_title(f"truth {a} {names[k]} (last col ⊥)", fontsize=6)
            S = data[f"{r}__spatial"]
            order = np.lexsort((S @ pos[:, 0], data[f"{r}__clone_obs"]))
            ax = axes[row_i, 8]
            ax.imshow(S[order], aspect="auto", cmap="magma")
            ax.set_title(f"{r}: P(cell | clone)", fontsize=6); ax.set_xlabel("cell (row-major)", fontsize=5)
            for x in axes[row_i]:
                x.set_xticks([]); x.set_yticks([])
        fig.suptitle(f"{ARM_LABEL[arm]}, seed {seed} (median row-expert TV): projected learned vs ground-truth abstract "
                     "dynamics (rows 1-2: row-selective expert; rows 3-4: other expert)", fontsize=9)
        fig.tight_layout(); fig.savefig(figdir / f"representative_{arm}.png", dpi=130); plt.close(fig)
        # spatial maps of every clone of the row expert, with its projected row dynamics
        S = data[f"{rep}__spatial"]
        K = S.shape[0]; cols = 7
        fig, axes = plt.subplots(int(np.ceil(K / cols)), cols, figsize=(2.2 * cols, 1.5 * np.ceil(K / cols)))
        for k, ax in enumerate(axes.ravel()):
            ax.set_xticks([]); ax.set_yticks([])
            if k >= K:
                ax.axis("off"); continue
            g = np.full((pos[:, 0].max() - r0 + 1, pos[:, 1].max() - c0 + 1), np.nan)
            g[pos[:, 0] - r0, pos[:, 1] - c0] = S[k]
            ax.imshow(g, cmap="magma", vmin=0)
            ax.set_title(f"clone {k} (obs {data[f'{rep}__clone_obs'][k]})", fontsize=5)
        fig.suptitle(f"{ARM_LABEL[arm]} seed {seed} {rep}: spatial clone activation maps", fontsize=8)
        fig.tight_layout(); fig.savefig(figdir / f"clone_maps_{arm}.png", dpi=130); plt.close(fig)


def best_distribution_plot(df, figdir):
    u = df[df.weighting == "uniform"].drop_duplicates(["arm", "seed", "rep"])
    q = u[u.rep.isin(["expert1", "expert2", "joint_cond", "output", "mono"])]
    tab = pd.crosstab([q.arm.map(ARM_LABEL), q.rep.map(REP_LABEL)], q.best.map(lambda x: SHORT.get(x, x)))
    ax = tab.plot.barh(stacked=True, figsize=(9, 4.5), colormap="tab20")
    ax.set_xlabel("count over seeds"); ax.legend(fontsize=6, loc="lower right"); ax.set_ylabel("")
    plt.tight_layout(); plt.savefig(figdir / "best_supported_distribution.png", dpi=140); plt.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval", type=Path, required=True)
    p.add_argument("--steps", type=int, default=5000)
    args = p.parse_args()
    meta, df, fails = load(args.eval, args.steps)
    figdir = args.eval / f"figures_N{args.steps}"; figdir.mkdir(exist_ok=True)
    lines = [f"# Deep-CSCG: emergent abstract transition models — level 23, N = {args.steps}\n",
             f"{df.drop_duplicates(['arm', 'seed']).shape[0]} checkpoints, {df.seed.nunique()} seeds, {len(fails)} failures. "
             "No retraining. All seeds are reported.\n"]
    catalogue(meta, lines, figdir)
    per_expert(df, meta, lines)
    joint_tables(df, meta, lines)
    summary_by_abstraction(df, meta, lines)
    selective_vs_dynamical(df, lines)
    paired(df, lines)
    heatmaps(df, meta, figdir)
    representative(df, meta, args.eval, figdir)
    best_distribution_plot(df, figdir)
    (args.eval / f"results_N{args.steps}.md").write_text("\n".join(lines) + "\n")
    df.drop(columns=["tv_by_action", "preserve"]).to_csv(args.eval / f"scores_N{args.steps}.csv", index=False)
    print(f"Wrote {args.eval / f'results_N{args.steps}.md'}")


if __name__ == "__main__":
    main()
