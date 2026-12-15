"""Lanczos view of the evolving Hessians (seed 0, both runs, all 28 checkpoints) and moving-window movies in adaptive
Hessian-aligned and fixed-PCA orientations. Reads results/diagnostics/jepa_landscape_l23/evolution/{lanczos/,
lanczos_validation.json, continuity_*.json, movie_adaptive/, pca.npz} (scripts/jax_landscape_evolution.py).

Figures -> results/diagnostics/jepa_landscape_l23/figures/lanczos/ and figures/movie/
PYTHONPATH=.:src .venv/bin/python scripts/analysis/landscape_lanczos_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import SymLogNorm  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LAND = ROOT / "results/diagnostics/jepa_landscape_l23"
EVO, FIG, MFIG = LAND / "evolution", LAND / "figures" / "lanczos", LAND / "figures" / "movie"
RUNC = {"nll": "#257de0", "jepa": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#eeeeee"
HN = {"nll": "H_NLL", "lat": "H_latent", "jepa": "H_JEPA"}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 9, "legend.fontsize": 7, "legend.frameon": False, "axes.grid": True, "grid.color": GRID})
LIN = 1e-6
LEVELS = np.concatenate([-np.logspace(0, -6, 13), [0.], np.logspace(-6, 0, 13)])
NORM = SymLogNorm(linthresh=LIN, vmin=-1., vmax=1., base=10)


def save(fig, name, d=None):
    d = d or FIG; d.mkdir(parents=True, exist_ok=True); fig.savefig(d / f"{name}.png", dpi=130); plt.close(fig); print("wrote", name)


def load():
    J, N = {}, {}
    for f in sorted((EVO / "lanczos").glob("*.json")):
        j = json.load(open(f)); J[(j["run"], j["iteration"])] = j; N[(j["run"], j["iteration"])] = f.with_suffix(".npz")
    return J, N


def its(J, r):
    return sorted(i for rr, i in J if rr == r)


def sx(ax, y="symlog", lt=1e-7):
    ax.set_xscale("symlog", linthresh=10); ax.set_xlabel("iteration")
    if y:
        ax.set_yscale(y, **({"linthresh": lt} if y == "symlog" else {}))


# --------------------------------------------------------------------------- h1 spectra edges
def fig_edges(J):
    fig, axs = plt.subplots(2, 3, figsize=(18, 9), layout="constrained")
    for col, h in enumerate(("nll", "lat", "jepa")):
        for r in ("nll", "jepa"):
            I = its(J, r)
            T = np.array([J[(r, i)]["lam"][h]["top"] for i in I]); Ng = np.array([J[(r, i)]["lam"][h]["neg"] for i in I])
            for j, ls in zip((0, 4, 19), ("-", "--", ":")):
                axs[0, col].plot(I, T[:, j], ls, color=RUNC[r], label=f"{r.upper()} run, λ{j + 1}")
                axs[1, col].plot(I, Ng[:, j], ls, color=RUNC[r], label=f"{r.upper()} run, {j + 1}-th most negative")
        sx(axs[0, col], "log"); axs[0, col].set_title(f"{HN[h]}: leading positive eigenvalues"); axs[0, col].legend(fontsize=6)
        sx(axs[1, col], "symlog", 1e-8); axs[1, col].axhline(0, color=INK, lw=.6); axs[1, col].set_title(f"{HN[h]}: most negative eigenvalues")
        axs[1, col].legend(fontsize=6)
    fig.suptitle("Spectral edges through training (Lanczos, 300 steps, full reorthogonalisation; teacher frozen at each checkpoint)", fontsize=11)
    save(fig, "h1_spectral_edges")


# --------------------------------------------------------------------------- h2 cancellation
def fig_cancel(J, N):
    fig, axs = plt.subplots(1, 3, figsize=(18, 4.8), layout="constrained")
    for r in ("nll", "jepa"):
        I = its(J, r); ratio, lifted, jn, nn = [], [], [], []
        for i in I:
            Z = np.load(N[(r, i)]); ln = Z["nll_neg_lam"]; m = ln < 0
            cl = Z["cross_lat_along_nll_neg"][m]; cj = Z["cross_jepa_along_nll_neg"][m]
            ratio.append(np.median(cl / -ln[m]) if m.any() else np.nan); lifted.append((cj > 0).mean() if m.any() else np.nan)
            jn.append(J[(r, i)]["lam"]["jepa"]["neg"][0]); nn.append(J[(r, i)]["lam"]["nll"]["neg"][0])
        axs[0].plot(I, ratio, "-o", ms=3, color=RUNC[r], label=f"{r.upper()} run")
        axs[1].plot(I, lifted, "-o", ms=3, color=RUNC[r], label=f"{r.upper()} run")
        axs[2].plot(I, nn, "-", color=RUNC[r], label=f"{r.upper()} run: λ_min(H_NLL)"); axs[2].plot(I, jn, "--", color=RUNC[r], label=f"{r.upper()} run: λ_min(H_JEPA)")
    sx(axs[0], "symlog", 1e-2); axs[0].axhline(1, color=INK2, lw=.6, ls=":"); axs[0].set_ylabel("median vᵀH_latent v / |λ_NLL|")
    axs[0].set_title("Latent curvature along the 20 most negative\nH_NLL Ritz vectors, relative to |λ_NLL| (1 = exact cancellation)"); axs[0].legend()
    sx(axs[1], None); axs[1].set_ylim(-.02, 1.02); axs[1].set_ylabel("fraction"); axs[1].set_title("fraction of those 20 directions with vᵀH_JEPA v > 0"); axs[1].legend()
    sx(axs[2], "symlog", 1e-8); axs[2].axhline(0, color=INK, lw=.6); axs[2].set_title("most negative eigenvalue: NLL vs JEPA Hessian"); axs[2].legend(fontsize=6)
    fig.suptitle("Curvature cancellation between the NLL and latent terms through training", fontsize=11)
    save(fig, "h2_cancellation")


# --------------------------------------------------------------------------- h3 continuity
def fig_continuity():
    fig, axs = plt.subplots(1, 3, figsize=(18, 4.8), layout="constrained")
    for r in ("nll", "jepa"):
        f = EVO / f"continuity_{r}.json"
        if not f.exists():
            continue
        C = json.load(open(f)); P = C["pairs"]; x = [p["to"] for p in P]
        axs[0].plot(x, [p["top1_abs_cos"] for p in P], ":o", ms=2, color=RUNC[r], label=f"{r.upper()} run: |cos| top-1 eigenvector")
        axs[0].plot(x, [p["top5_subspace"] for p in P], "--", color=RUNC[r], label=f"{r.upper()} run: top-5 subspace")
        axs[0].plot(x, [p["top20_subspace"] for p in P], "-", color=RUNC[r], label=f"{r.upper()} run: top-20 subspace")
        axs[1].plot(x, [p["neg_subspace"] if p["neg_subspace"] is not None else np.nan for p in P], "-o", ms=3, color=RUNC[r], label=f"{r.upper()} run: 20 most negative")
        axs[1].plot(x, [p["top20_matched_overlap_median"] for p in P], ":", color=RUNC[r], label=f"{r.upper()} run: matched |cos| (Hungarian), top-20")
        axs[1].plot(x, [p["top20_subspace_overlap_median"] for p in P], "-.", color=RUNC[r], label=f"{r.upper()} run: matched, degenerate groups as subspaces")
        V = C["vs_final"]; axs[2].plot([v["iteration"] for v in V], [v["top20"] for v in V], "-", color=RUNC[r], label=f"{r.upper()} run: top-20 vs final")
        axs[2].plot([v["iteration"] for v in V], [v["neg"] if v["neg"] is not None else np.nan for v in V], "--", color=RUNC[r], label=f"{r.upper()} run: negative-20 vs final")
    for ax, t in zip(axs, ("H_NLL top eigenvectors: consecutive checkpoints", "H_NLL negative edge and matched pairs: consecutive checkpoints",
                           "overlap with the iteration-5000 subspace")):
        sx(ax, None); ax.set_ylim(-.02, 1.02); ax.set_title(t); ax.legend(fontsize=6); ax.set_ylabel("overlap (1 = same)")
    fig.suptitle("Eigenvector continuity (sign-invariant overlaps; near-degenerate groups compared as subspaces)", fontsize=11)
    save(fig, "h3_continuity")


# --------------------------------------------------------------------------- h4 validation
def fig_validation():
    f = EVO / "lanczos_validation.json"
    if not f.exists():
        return
    V = json.load(open(f)); tags = list(V)
    fig, axs = plt.subplots(2, 3, figsize=(18, 8.5), layout="constrained")
    for col, h in enumerate(("nll", "lat", "jepa")):
        for t in tags:
            r = "nll" if t.startswith("nll") else "jepa"; it = t.split("it=")[1]; ls = {"250": "-", "500": "--", "5000": ":"}[it]
            for end, mk in (("top", "o"), ("neg", "s")):
                v = V[t][f"{h}_{end}"]
                axs[0, col].plot(range(1, 21), np.maximum(v["rel_err"], 1e-17), ls, marker=mk, ms=2, color=RUNC[r], lw=.9,
                                 label=f"{r.upper()} @{it} {end}" if end == "top" or col == 0 else None)
                axs[1, col].plot(range(1, 21), v["captured_by_exact40"], ls, marker=mk, ms=2, color=RUNC[r], lw=.9)
        axs[0, col].set_yscale("log"); axs[0, col].set_title(f"{HN[h]}: |λ_Lanczos − λ_exact| / |λ_exact| (o top, □ negative)")
        axs[0, col].set_xlabel("eigenvalue rank from the edge"); axs[0, col].legend(fontsize=5, ncol=2)
        axs[1, col].set_ylim(-.02, 1.02); axs[1, col].set_title(f"{HN[h]}: norm of each Ritz vector inside the exact 40-edge eigenspace")
        axs[1, col].set_xlabel("eigenvalue rank from the edge")
    fig.suptitle("Validation of Lanczos against the exact eigendecompositions (iterations 250, 500, 5000; both runs)", fontsize=11)
    save(fig, "h4_validation")
    rows = ["| tag | Hessian | end | rel. err λ1 | rel. err λ10 | max rel. err λ1-20 | subspace k=5 | k=10 | k=20 | min captured (40) |", "|---" * 10 + "|"]
    for t in tags:
        for h in ("nll", "lat", "jepa"):
            for end in ("top", "neg"):
                v = V[t][f"{h}_{end}"]
                rows.append(f"| {t} | {HN[h]} | {end} | {v['rel_err'][0]:.1e} | {v['rel_err'][9]:.1e} | {max(v['rel_err']):.1e} | {v['subspace_k5']:.3f} | "
                            f"{v['subspace_k10']:.3f} | {v['subspace_k20']:.3f} | {min(v['captured_by_exact40']):.3f} |")
    (FIG / "validation_table.md").write_text("\n".join(rows) + "\n")


# --------------------------------------------------------------------------- h5 PCA directions vs Ritz subspaces and divergence vs negative curvature
def fig_pc_vs_ritz(J, N):
    Pz = np.load(EVO / "pca.npz"); fig, axs = plt.subplots(2, 3, figsize=(18, 9), layout="constrained")
    for col, h in enumerate(("nll", "lat", "jepa")):
        for r in ("nll", "jepa"):
            I = its(J, r)
            for end, row in (("top", 0), ("neg", 1)):
                for j, ls in zip(range(3), ("-", "--", ":")):
                    axs[row, col].plot(I, [J[(r, i)]["pc_overlap"]["equal_joint"][f"{h}_{end}"][j] for i in I], ls, color=RUNC[r], label=f"{r.upper()} run, joint PC{j + 1}")
        for row, end in ((0, "top 20 positive"), (1, "20 most negative")):
            sx(axs[row, col], "log"); axs[row, col].axhline(20 / 6240, color=INK2, ls=":", lw=.8)
            axs[row, col].set_title(f"joint PCs inside the {end} {HN[h]} Ritz subspace"); axs[row, col].set_ylabel("‖P_S pc‖² (dotted = chance)")
            axs[row, col].legend(fontsize=6, ncol=2)
    fig.suptitle("Principal directions of travel versus local curvature eigenspaces (each run's own checkpoints)", fontsize=11)
    save(fig, "h5_pc_vs_ritz")
    # divergence PCs vs persistent (iteration-250 exact) and current (Lanczos) negative subspaces
    S250 = LAND / "geometry" / "subspaces" / "nll_seed=0_it=250.npz"
    Vneg250 = np.load(S250)["V_nll_neg"].astype(np.float64) if S250.exists() else None
    D = Pz["divergence_P"][:, :3]; fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), layout="constrained")
    for r in ("nll", "jepa"):
        I = its(J, r)
        cur = [((np.load(N[(r, i)])["nll_neg_V"].astype(np.float64).T @ D) ** 2).sum(0) for i in I]
        for j, ls in zip(range(3), ("-", "--", ":")):
            axs[0].plot(I, [c[j] for c in cur], ls, color=RUNC[r], label=f"at {r.upper()}-run checkpoints, divergence PC{j + 1}")
        top = [((np.load(N[(r, i)])["nll_top_V"].astype(np.float64).T @ D) ** 2).sum(0)[0] for i in I]
        axs[0].plot(I, top, "-.", color=RUNC[r], lw=.8, label=f"{r.upper()} run: PC1 in top-20 positive (reference)")
    sx(axs[0], "log"); axs[0].axhline(20 / 6240, color=INK2, ls=":", lw=.8)
    axs[0].set_title("divergence PCs inside the CURRENT 20 most negative H_NLL directions"); axs[0].legend(fontsize=6)
    if Vneg250 is not None:
        e = ((Vneg250.T @ Pz["divergence_P"][:, :10]) ** 2).sum(0)
        axs[1].bar(range(1, 11), e, color="#8e5cc4"); axs[1].axhline(Vneg250.shape[1] / 6240, color=INK2, ls=":", lw=1, label="chance (dim / 6240)")
        axs[1].set_xlabel("divergence PC"); axs[1].set_ylim(0, 1); axs[1].legend()
        axs[1].set_title(f"divergence PCs inside the PERSISTENT iteration-250 exact negative subspace ({Vneg250.shape[1]} dims, NLL run)")
    fig.suptitle("Is the JEPA−NLL divergence aligned with persistent or with current negative curvature?", fontsize=11)
    save(fig, "h6_divergence_vs_negative")


def fig_vectors(J):
    fig, axs = plt.subplots(2, 3, figsize=(18, 9), layout="constrained")
    for col, h in enumerate(("nll", "lat", "jepa")):
        for r in ("nll", "jepa"):
            I = its(J, r)
            for v, ls in (("g_nll", "-"), ("g_lat", "--"), ("adam", ":"), ("step_next", "-.")):
                for row, end in ((0, "top"), (1, "neg")):
                    y = [J[(r, i)]["energy"][h][end].get(v, np.nan) for i in I]
                    axs[row, col].plot(I, y, ls, color=RUNC[r], label=f"{r.upper()} run: {v}")
        for row, end in ((0, "top 20"), (1, "most negative 20")):
            sx(axs[row, col], "log"); axs[row, col].axhline(20 / 6240, color=INK2, ls=":", lw=.8)
            axs[row, col].set_title(f"fraction of each vector in the {end} {HN[h]} Ritz subspace"); axs[row, col].legend(fontsize=5, ncol=2)
    fig.suptitle("What the gradients, the Adam update and the actual step see of the spectral edges", fontsize=11)
    save(fig, "h7_vectors_in_edges")
    fig, axs = plt.subplots(1, 3, figsize=(18, 4.6), layout="constrained")
    for col, h in enumerate(("nll", "lat", "jepa")):
        for r in ("nll", "jepa"):
            I = its(J, r)
            for v, ls in (("g_nll", "-"), ("g_lat", "--"), ("adam", ":"), ("step_next", "-.")):
                axs[col].plot(I, [J[(r, i)]["directional_curvature"][h].get(v, np.nan) for i in I], ls, color=RUNC[r], label=f"{r.upper()} run: {v}")
        sx(axs[col], "symlog", 1e-8); axs[col].axhline(0, color=INK, lw=.6); axs[col].set_title(f"{HN[h]} curvature along the unit vector"); axs[col].legend(fontsize=5, ncol=2)
    save(fig, "h8_directional_curvature")


# --------------------------------------------------------------------------- moving-window movies (adaptive Hessian / fixed PCA orientation)
def arrow(ax, v, col, r, ls="-", lw=1.8, label=None):
    n = np.linalg.norm(v)
    if n > 0:
        v = v / n * 0.35 * r
        ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, ls=ls))
        if label:
            ax.plot([], [], color=col, ls=ls, lw=lw, label=label)


TITLES = {"nll": ("tracked top H_NLL eigenvector", "tracked most-negative H_NLL eigenvector"),
          "jepa": ("top H_JEPA eigenvector", "most-negative H_JEPA eigenvector"),
          "pca": ("joint PC1 (fixed)", "joint PC2 (fixed)")}


def render(d):
    M = {r: dict(np.load(d / f"{r}.npz")) for r in ("nll", "jepa") if (d / f"{r}.npz").exists()}
    if len(M) < 2:
        return
    Pz = np.load(EVO / "pca.npz"); basis = d.name.split("_r")[0]; t1, t2 = TITLES[basis]
    its = [int(i) for i in M["nll"]["its"]]; a = M["nll"]["a"]; c = len(a) // 2; R = a[-1]
    out = MFIG / "frames" / f"adaptive_{d.name}"; out.mkdir(parents=True, exist_ok=True); paths = []
    for k, it in enumerate(its):
        fig = plt.figure(figsize=(25, 10.5), layout="constrained"); gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 1.1])
        for row, r in enumerate(("nll", "jepa")):
            F = M[r]; S = {"nll": F["f_nll"][k], "lat": F["f_lat"][k]}; S["jepa"] = S["nll"] + S["lat"]
            S["teach"] = F["f_lat"][k] - F["f_lat_prev_teacher"][k]
            for col, (key, ttl) in enumerate((("nll", "Δ observation NLL"), ("lat", "Δ latent KL (own teacher, frozen)"), ("jepa", "Δ JEPA"),
                                              ("teach", "latent change from the teacher update alone"))):
                ax = fig.add_subplot(gs[row, col])
                Zs = S[key] - (S[key][c, c] if key != "teach" else 0)
                cs = ax.contourf(a, a, np.clip(Zs, -1, 1).T, levels=LEVELS, norm=NORM, cmap="RdBu_r", extend="both")
                ax.contour(a, a, Zs.T, levels=LEVELS, colors=INK, linewidths=.3)
                if key != "teach":
                    im = np.unravel_index(np.argmin(Zs), Zs.shape); ax.plot(a[im[0]], a[im[1]], "x", color=INK, ms=8, mew=1.5)
                ax.plot(0, 0, "o", color=RUNC[r], mec=INK, ms=8)
                if key != "teach":
                    arrow(ax, -F["arrow_g_nll"][k], "#257de0", R, label="−∇NLL" if col == 0 else None)
                    arrow(ax, -F["arrow_g_lat"][k], "#f47230", R, label="−∇latent" if col == 0 else None)
                    arrow(ax, F["arrow_adam"][k], INK, R, lw=2.4, label="Adam step" if col == 0 else None)
                    nx = F["arrow_next"][k]
                    arrow(ax, nx[:2], "#8e5cc4", R, ls="--", lw=1.6, label=f"to next checkpoint ({nx[2]:.0%} in plane)" if col == 0 else None)
                ax.set_aspect("equal"); ax.set_xlim(a[0], a[-1]); ax.set_ylim(a[0], a[-1])
                sub = (f"centre {S[key][c, c]:.4f} nats" if key != "teach" else
                       f"(teacher it {its[k - 1] if k else it} → {it}; same student grid) centre {Zs[c, c]:+.1e}")
                ax.set_title(f"{r.upper()} run — {ttl}\n{sub}", fontsize=8)
                if row == 1:
                    ax.set_xlabel(t1 + " (logit units)")
                if col == 0:
                    ax.set_ylabel(t2 + " (logit units)"); ax.legend(loc="lower left", fontsize=6)
                    note = str(F["info"][k])
                    if note:
                        ax.text(.02, .98, note, transform=ax.transAxes, va="top", fontsize=6, color="#c0392b")
        ax = fig.add_subplot(gs[0, 4])
        for r in ("nll", "jepa"):
            xy = Pz[f"equal_joint_proj_{r}"][:, :2]
            ax.plot(xy[:, 0], xy[:, 1], color=RUNC[r], lw=1, alpha=.35); ax.plot(xy[:k + 1, 0], xy[:k + 1, 1], color=RUNC[r], lw=2, label=f"{r.upper()} run")
            ax.plot(*xy[k], "o", color=RUNC[r], mec=INK, ms=9)
        ax.set_aspect("equal", "datalim"); ax.legend(); ax.set_xlabel("joint PC1"); ax.set_ylabel("joint PC2")
        ax.set_title("where the windows are: projected positions on the fixed joint PCA plane", fontsize=8)
        ax = fig.add_subplot(gs[1, 4])
        for r in ("nll", "jepa"):
            ax.plot(its[1:], M[r]["rot_v1"], "-o", ms=2, color=RUNC[r], label=f"{r.upper()} run: |cos(v1_t, v1_t−1)|")
            ax.plot(its[k], M[r]["rot_v1"][k - 1] if k else 1, "o", color=RUNC[r], mec=INK)
        ax.set_xscale("symlog", linthresh=10); ax.set_ylim(-.02, 1.02); ax.axvline(it, color=INK2, lw=.8); ax.legend(fontsize=6)
        ax.set_title("how much the window orientation rotated since the previous frame", fontsize=8); ax.set_xlabel("iteration")
        cb = fig.colorbar(cs, ax=fig.axes[:4] + fig.axes[4:8], location="bottom", shrink=.4, aspect=45, ticks=[-1, -1e-2, -1e-4, -1e-6, 0, 1e-6, 1e-4, 1e-2, 1])
        cb.ax.set_xticklabels(["−1", "−1e-2", "−1e-4", "−1e-6", "0", "1e-6", "1e-4", "1e-2", "1"])
        cb.set_label("Δ loss (nats; symmetric log; blue = lower)")
        fig.suptitle(f"iteration {it} — ±{R:g}-logit window around each run's current parameters; orientation: {t1} × {t2}"
                     + (" (recomputed at every checkpoint)" if basis != "pca" else ""), fontsize=11)
        p = out / f"it={it:05d}.png"; fig.savefig(p, dpi=72); plt.close(fig); paths.append(p)
    frames = [Image.open(p).convert("P", palette=Image.Palette.ADAPTIVE, colors=255) for p in paths]
    dur = [900] * len(frames); dur[-1] = 3000
    frames[0].save(MFIG / f"adaptive_{d.name}.gif", save_all=True, append_images=frames[1:], duration=dur, loop=0, optimize=True)
    print("wrote", MFIG / f"adaptive_{d.name}.gif")


def main():
    J, N = load()
    if J:
        fig_edges(J); fig_cancel(J, N); fig_continuity(); fig_validation(); fig_pc_vs_ritz(J, N); fig_vectors(J)
    for d in sorted((EVO / "movie_adaptive").glob("*")):
        render(d)


if __name__ == "__main__":
    main()
