"""Model-quality landscapes on the fixed joint PC1-2 plane and metric evolution at actual vs projected checkpoints;
oracle-mapping sensitivity. Reads evolution/guidance/{metrics_<name>.json, minima_*.npz, mappings.*}.

Figures -> results/diagnostics/jepa_landscape_l23/figures/metrics/
PYTHONPATH=.:src .venv/bin/python scripts/analysis/landscape_metric_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LAND = ROOT / "results/diagnostics/jepa_landscape_l23"
EVO = LAND / "evolution"; GD = EVO / "guidance"; FIG = LAND / "figures" / "metrics"
MECH = ROOT / "results/diagnostics/jepa_mechanism_l23/test/mech"
RUNC = {"nll": "#257de0", "jepa": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#eeeeee"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 9, "legend.fontsize": 7, "legend.frameon": False, "axes.grid": True, "grid.color": GRID})
# key, label, higher-is-better
METRICS = [("top_purity", "physical-state purity", True), ("top_pos_info_frac", "position-information fraction (concentration)", True),
           ("top_node_recall", "state recovery (node recall)", True), ("top_state_coverage", "state coverage", True),
           ("mono_analytical_canonical_action_tv", "action-conditioned TV (canonical)", False),
           ("mono_analytical_canonical_nonself_tv", "TV without self-transitions", False),
           ("mono_analytical_soft_tv", "TV, soft projection", False),
           ("top_edge_precision", "edge precision", True), ("top_edge_recall", "edge recall", True), ("top_edge_f1", "edge F1", True),
           ("nll_bits", "held-out observation NLL (bits)", False),
           ("open1_mono_calibsoft_position_accuracy", "open-loop position accuracy, h=1", True),
           ("open2_mono_calibsoft_position_accuracy", "open-loop position accuracy, h=2", True),
           ("open4_mono_calibsoft_position_accuracy", "open-loop position accuracy, h=4", True),
           ("open8_mono_calibsoft_position_accuracy", "open-loop position accuracy, h=8", True),
           ("open4_mono_obs_nll_bits", "open-loop observation NLL, h=4 (bits)", False),
           ("open4_mono_row_accuracy", "open-loop row (abstraction) accuracy, h=4", True),
           ("open4_mono_col_accuracy", "open-loop column (abstraction) accuracy, h=4", True)]
MARK = (0, 100, 250, 500, 1000, 2500, 5000)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / f"{name}.png", dpi=115); plt.close(fig); print("wrote", name)


def load(name="coarse"):
    rows = json.load(open(GD / f"metrics_{name}.json")); grid = [r for r in rows if r["label"].startswith("grid")]
    n = int(round(np.sqrt(len(grid)))); P = np.load(GD / f"points_{name}.npz"); ga, gb = P["ga"], P["gb"]
    G = {k: np.full((n, n), np.nan) for k, _, _ in METRICS}
    for r in grid:
        _, i, j = r["label"].split(":")
        for k in G:
            G[k][int(i), int(j)] = r.get(k, np.nan)
    ck = {}
    for r in rows:
        if not r["label"].startswith("grid"):
            kind, run, it = r["label"].split(":"); ck.setdefault((kind, run), {})[int(it)] = r
    return ga, gb, G, ck


def validate(ck):
    """Actual checkpoints re-evaluated here vs the stored mechanism-study evaluations (same evaluator, same walks)."""
    diffs = {}
    for run in ("nll", "jepa"):
        for it, r in ck[("actual", run)].items():
            f1 = MECH / f"epoch={it}" / "level=23/seed=0/steps=5000" / f"{run}_student" / "row.json"
            f2 = MECH / f"epoch={it}" / "dynamics/level=23/seed=0/steps=5000" / f"{run}_student" / "case.json"
            for f in (f1, f2):
                if f.exists():
                    old = json.loads(f.read_text())
                    for k, _, _ in METRICS:
                        if k in old and k in r and isinstance(old[k], (int, float)):
                            diffs.setdefault(k, []).append(abs(old[k] - r[k]))
    out = {k: float(np.max(v)) for k, v in diffs.items()}
    (FIG.mkdir(parents=True, exist_ok=True), (FIG / "validation_vs_stored.json").write_text(json.dumps(out, indent=1)))
    print("max |new - stored| per metric:", {k: f"{v:.1e}" for k, v in out.items()})


def minima(run, kind="ema", obj="jepa"):
    f = GD / f"minima_{run}.npz"
    if not f.exists():
        return None, None
    m = np.load(f); cols = [str(c) for c in m["cols"]]; D = {str(k): dict(zip(cols, v)) for k, v in zip(m["keys"], m["vals"])}
    its = sorted(int(k.split("@")[1].split("|")[0]) for k in D if k.startswith(f"{kind}@") and k.endswith(f"|{obj}"))
    return its, np.array([[D[f"{kind}@{i}|{obj}"]["a"], D[f"{kind}@{i}|{obj}"]["b"]] for i in its]), D


def overlay(ax, Z, mins=True):
    for r in ("nll", "jepa"):
        xy = Z[f"equal_joint_proj_{r}"][:, :2]; its = Z[f"its_{r}"]
        ax.plot(xy[:, 0], xy[:, 1], "-o", color=RUNC[r], ms=2, lw=1.4, mec="white", mew=.3)
        ax.plot(*xy[-1], "o", color=RUNC[r], ms=7, mec="white")
        for (x_, y_), i in zip(xy, its):
            if int(i) in MARK:
                ax.annotate(str(int(i)), (x_, y_), xytext=(2, -7), textcoords="offset points", fontsize=5, color=INK)
        if mins:
            its_m, X, _ = minima(r)
            if X is not None:
                ax.plot(X[:, 0], X[:, 1], ":", color=RUNC[r], lw=1.2); ax.plot(X[:, 0], X[:, 1], "s", color=RUNC[r], ms=2.2, mfc="white")
    _, _, D = minima("nll")
    if D and "oracle:jepa5000:hard|jepa" in D:
        o = D["oracle:jepa5000:hard|jepa"]; ax.plot(o["a"], o["b"], "*", color="#d03b3b", ms=11, mec="white")


def fig_maps(ga, gb, G):
    Z = dict(np.load(EVO / "pca.npz")); n = len(METRICS); nc = 4; nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(5.2 * nc, 4.3 * nr), layout="constrained")
    best = {}
    for ax, (k, lab, hib) in zip(axs.ravel(), METRICS):
        F = G[k]
        if np.all(np.isnan(F)):
            ax.set_visible(False); continue
        cmap = "viridis" if hib else "viridis_r"
        cs = ax.contourf(ga, gb, F.T, levels=14, cmap=cmap); ax.contour(ga, gb, F.T, levels=14, colors=INK, linewidths=.2)
        i, j = np.unravel_index(np.nanargmax(F) if hib else np.nanargmin(F), F.shape); best[k] = (ga[i], gb[j], F[i, j])
        overlay(ax, Z); ax.plot(ga[i], gb[j], "P", color="#f47230", ms=11, mec="white")
        ax.set_title(f"{lab} ({'higher' if hib else 'lower'} = better)\nbest sampled {F[i, j]:.3g} at ({ga[i]:.0f}, {gb[j]:.0f})", fontsize=7.5)
        fig.colorbar(cs, ax=ax, shrink=.8); ax.set_aspect("equal"); ax.grid(False)
    for ax in axs.ravel()[n:]:
        ax.set_visible(False)
    fig.suptitle("Model quality across the fixed joint PC1×PC2 plane (15×15 grid, established evaluators, held-out walks). Lines: projected paths; "
                 "dotted squares: moving minima of NLL + EMA-teacher latent; ★ oracle-objective minimum; orange P: best sampled point", fontsize=10)
    save(fig, "m1_metric_landscapes")
    return best


def fig_evolution(ck):
    n = len(METRICS); nc = 6; nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(3.6 * nc, 3.1 * nr), layout="constrained")
    for ax, (k, lab, hib) in zip(axs.ravel(), METRICS):
        for run in ("nll", "jepa"):
            for kind, ls in (("actual", "-"), ("proj", ":")):
                d = ck[(kind, run)]; its = sorted(d)
                ax.plot(its, [d[i].get(k, np.nan) for i in its], ls, color=RUNC[run], lw=1.4 if kind == "actual" else 1,
                        label=f"{run.upper()} {'actual' if kind == 'actual' else 'projection'}")
        ax.set_xscale("symlog", linthresh=10); ax.axvspan(150, 500, color="#f47230", alpha=.08); ax.set_title(lab, fontsize=7.5)
    for ax in axs.ravel()[n:]:
        ax.set_visible(False)
    axs.ravel()[0].legend(fontsize=6)
    fig.suptitle("Metric evolution at actual checkpoints (solid) vs at their PCA projections (dotted); shaded = divergence window 150-500", fontsize=10)
    save(fig, "m2_metric_evolution")


def fig_agreement(G, best):
    keys = [k for k, _, _ in METRICS if not np.all(np.isnan(G[k]))]; sign = {k: (1 if h else -1) for k, _, h in METRICS}
    X = np.stack([sign[k] * G[k].ravel() for k in keys], 1); ok = ~np.isnan(X).any(1); X = X[ok]
    R = np.argsort(np.argsort(X, 0), 0).astype(float); Cm = np.corrcoef(R.T)
    fig, axs = plt.subplots(1, 2, figsize=(18, 7.5), layout="constrained")
    im = axs[0].imshow(Cm, cmap="RdBu_r", vmin=-1, vmax=1); axs[0].grid(False)
    lab = {k: l for k, l, _ in METRICS}
    axs[0].set_xticks(range(len(keys)), [lab[k] for k in keys], rotation=80, fontsize=6); axs[0].set_yticks(range(len(keys)), [lab[k] for k in keys], fontsize=6)
    for i in range(len(keys)):
        for j in range(len(keys)):
            axs[0].text(j, i, f"{Cm[i, j]:.2f}", ha="center", va="center", fontsize=4.5)
    fig.colorbar(im, ax=axs[0], shrink=.7, label="Spearman correlation across grid points (all oriented so + = better)")
    axs[0].set_title("Do the metrics agree on which regions are good?")
    Z = dict(np.load(EVO / "pca.npz")); overlay(axs[1], Z)
    for k, (x_, y_, v) in best.items():
        axs[1].plot(x_, y_, "P", ms=9, mec="white"); axs[1].annotate(lab[k], (x_, y_), fontsize=5.5, xytext=(3, 3), textcoords="offset points")
    axs[1].set_aspect("equal"); axs[1].set_title("best sampled point of every metric (grid resolution ≈ one cell)")
    save(fig, "m3_metric_agreement")


def fig_teacher_minima(ga, gb, G):
    """Metric value at the moving teacher minima (bilinear on the coarse grid) vs at the projected students."""
    from scipy.interpolate import RegularGridInterpolator
    Z = dict(np.load(EVO / "pca.npz")); sel = [m for m in METRICS if m[0] in ("top_purity", "top_node_recall", "mono_analytical_canonical_action_tv",
                                                                             "mono_analytical_canonical_nonself_tv", "top_edge_f1", "nll_bits",
                                                                             "open4_mono_calibsoft_position_accuracy", "top_pos_info_frac")]
    fig, axs = plt.subplots(2, 4, figsize=(20, 8), layout="constrained")
    for ax, (k, lab, hib) in zip(axs.ravel(), sel):
        f = RegularGridInterpolator((ga, gb), G[k], bounds_error=False)
        for run in ("nll", "jepa"):
            for kind, ls, nm in (("ema", "-", "EMA-teacher minimum (NLL + latent)"), ("self", "--", "self-smoothing minimum")):
                its, X, _ = minima(run, kind)
                if X is not None:
                    ax.plot(its, f(X), ls, color=RUNC[run], label=f"{run.upper()}: {nm}")
            P = Z[f"equal_joint_proj_{run}"][:, :2]; ax.plot(Z[f"its_{run}"], f(P), ":", color=RUNC[run], lw=1, label=f"{run.upper()}: projected student")
        ax.set_xscale("symlog", linthresh=10); ax.set_title(f"{lab} ({'↑' if hib else '↓'} better)", fontsize=8); ax.set_xlabel("teacher / student iteration")
    axs[0, 0].legend(fontsize=5.5)
    fig.suptitle("Is the teacher basin in better-model territory? Metric (interpolated on the plane) at the moving minima vs at the projected student", fontsize=10)
    save(fig, "m4_metrics_at_teacher_minima")


def fig_mappings():
    f = GD / "mappings.json"
    if not f.exists():
        return
    J = json.load(open(f)); Mz = np.load(GD / "mappings.npz"); keys = [str(k) for k in Mz["keys"]]; a, b = Mz["a"], Mz["b"]
    pl = np.load(EVO / "pcaplane" / "equal_joint_pc1-2" / "nll.npz"); N = pl["nll"]; Z = dict(np.load(EVO / "pca.npz"))
    fig, axs = plt.subplots(2, len(keys) + 1, figsize=(5 * (len(keys) + 1), 9.5), layout="constrained")
    for row, obj in enumerate(("lat", "jepa")):
        F = {k: Mz["lat"][i] + (N if obj == "jepa" else 0) for i, k in enumerate(keys)}
        allF = np.stack(list(F.values())); lv = np.unique(np.nanmin(allF) + (np.nanpercentile(allF, 97) - np.nanmin(allF)) * np.linspace(0, 1, 20) ** 2)
        for col, k in enumerate(keys):
            ax = axs[row, col]; ax.contourf(a, b, F[k].T, levels=lv, cmap="viridis_r", extend="both"); ax.contour(a, b, F[k].T, levels=lv, colors=INK, linewidths=.2)
            overlay(ax, Z, mins=False)
            for kk in keys:
                m = J["minima"][f"{kk}|{obj}"]["refined"]; ax.plot(m[0], m[1], "*", ms=10 if kk == k else 6, color="#d03b3b" if kk == k else "white", mec=INK, mew=.4)
            q = J["quality"][k]
            ax.set_title(f"{'oracle latent' if obj == 'lat' else 'NLL + oracle latent'} — mapping from {k} student\n"
                         f"matched mass {q['matched_mass_frac']:.2f}, clone purity {q['clone_purity']:.2f}, ambiguous pairs {q['pairs_regret_below_1pct']:.0%}",
                         fontsize=7.5)
            ax.set_aspect("equal"); ax.grid(False)
        ax = axs[row, -1]
        for k in keys:
            for run in ("nll", "jepa"):
                its = Z[f"its_{run}"]; ax.plot(its, J["checkpoint_losses"][f"{k}|{run}"], ["-", "--", ":", "-."][keys.index(k)], color=RUNC[run], lw=1.1,
                                               label=f"{run.upper()} run, mapping {k}")
        ax.set_xscale("symlog", linthresh=10); ax.set_yscale("log"); ax.set_title("oracle latent at the ACTUAL checkpoints"); ax.legend(fontsize=5)
    fig.suptitle("Oracle sensitivity to the clone↔cell mapping (each mapping fixed throughout). ★ red = this mapping's refined minimum; white = other mappings'", fontsize=10)
    save(fig, "m5_oracle_mapping_sensitivity")


def fig_refined(coarse):
    """Refinement windows (lower-right beyond the JEPA endpoint; upper-right edge-metric corner) on the coarse map."""
    Z = dict(np.load(EVO / "pca.npz")); ga0, gb0, G0 = coarse
    wins = [n for n in ("lowerright", "upperright") if (GD / f"metrics_{n}.json").exists()]
    if not wins:
        return {}
    sel = [m for m in METRICS if m[0] in ("top_purity", "top_pos_info_frac", "top_node_recall", "mono_analytical_canonical_action_tv",
                                          "mono_analytical_canonical_nonself_tv", "mono_analytical_soft_tv", "top_edge_precision", "top_edge_f1",
                                          "nll_bits", "open1_mono_calibsoft_position_accuracy", "open4_mono_calibsoft_position_accuracy",
                                          "open4_mono_col_accuracy")]
    W = {n: load(n)[:3] for n in wins}; best = {}
    fig, axs = plt.subplots(3, 4, figsize=(22, 15), layout="constrained")
    for ax, (k, lab, hib) in zip(axs.ravel(), sel):
        allv = np.concatenate([G0[k].ravel()] + [W[n][2][k].ravel() for n in wins]); allv = allv[~np.isnan(allv)]
        lv = np.linspace(allv.min(), allv.max(), 15); cmap = "viridis" if hib else "viridis_r"
        ax.contourf(ga0, gb0, G0[k].T, levels=lv, cmap=cmap, alpha=.45)
        cands = [(ga0, gb0, G0[k])]
        for n in wins:
            ga, gb, Gk = W[n][0], W[n][1], W[n][2][k]; cs = ax.contourf(ga, gb, Gk.T, levels=lv, cmap=cmap)
            ax.contour(ga, gb, Gk.T, levels=lv, colors=INK, linewidths=.2)
            ax.add_patch(plt.Rectangle((ga[0], gb[0]), ga[-1] - ga[0], gb[-1] - gb[0], fill=False, ec="white", lw=1)); cands.append((ga, gb, Gk))
        vals = [(F[np.unravel_index(np.nanargmax(F) if hib else np.nanargmin(F), F.shape)], a_, b_, F) for a_, b_, F in cands]
        v, a_, b_, F = max(vals, key=lambda t: t[0]) if hib else min(vals, key=lambda t: t[0])
        i, j = np.unravel_index(np.nanargmax(F) if hib else np.nanargmin(F), F.shape)
        edge = i in (0, len(a_) - 1) or j in (0, len(b_) - 1); best[k] = (float(a_[i]), float(b_[j]), float(v), bool(edge))
        overlay(ax, Z); ax.plot(a_[i], b_[j], "P", color="#f47230", ms=12, mec="white")
        ax.set_title(f"{lab}\nbest {v:.3g} at ({a_[i]:.0f}, {b_[j]:.0f}){' — still on a window edge' if edge else ''}", fontsize=8)
        fig.colorbar(cs, ax=ax, shrink=.75); ax.set_aspect("equal"); ax.grid(False)
        ax.set_xlim(min(ga0[0], *(W[n][0][0] for n in wins)), max(ga0[-1], *(W[n][0][-1] for n in wins)))
        ax.set_ylim(min(gb0[0], *(W[n][1][0] for n in wins)), max(gb0[-1], *(W[n][1][-1] for n in wins)))
    fig.suptitle("Refined / extended windows (white boxes, 13×13 lower-right, 9×9 upper-right) over the faded coarse map; P = best over all sampled points", fontsize=10)
    save(fig, "m6_refined_windows")
    return best


def main():
    fig_mappings()
    f = GD / "metrics_coarse.json"
    if f.exists():
        ga, gb, G, ck = load(); validate(ck); best = fig_maps(ga, gb, G); fig_evolution(ck); fig_agreement(G, best); fig_teacher_minima(ga, gb, G)
        (FIG / "best_points.json").write_text(json.dumps({k: list(map(float, v)) for k, v in best.items()}, indent=1))
        rb = fig_refined((ga, gb, G))
        if rb:
            (FIG / "best_points_refined.json").write_text(json.dumps(rb, indent=1))


if __name__ == "__main__":
    main()
