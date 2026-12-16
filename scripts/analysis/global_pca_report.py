"""Figures for the single global joint-PCA plane (scripts/jax_global_pca.py).

global_landscapes.png: observation NLL, physical TV, off-plane displacement of the checkpoints, and the JEPA loss with the
  JEPA run's frozen teacher at iterations 500 / 1500 / 5000, all on one fixed plane with fixed axis limits and levels.
global_teacher.gif: frozen teacher varied over all checkpoints (JEPA run's teacher and the NLL run's diagnostic EMA teacher);
  basis, origin, axis limits and contour levels fixed.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LAND = ROOT / "results/diagnostics/jepa_landscape_l23"; FIG = LAND / "figures" / "perturbation"
RUN = {"nll": ("NLL-trained run", "o", "-"), "jepa": ("JEPA-trained run", "s", "--")}
FAM = {"random": "#bdbdbd", "nll_descent": "#257de0", "lat_descent": "#00b894", "tv_helpful": "#7048e8", "tv_harmful": "#e03131",
       "flat_lat": "#00b894", "flat_tv_helpful": "#7048e8", "flat_tv_harmful": "#e03131"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "legend.frameon": False, "legend.fontsize": 6.5})


def load():
    return dict(np.load(LAND / "perturbation" / "global" / "global.npz"))


def levels(G):
    jep = G["nll"][..., None, None] + G["lat"]
    return dict(nll=np.geomspace(G["nll"].min(), np.quantile(G["nll"], .98), 26),
                jepa=np.geomspace(jep.min(), np.quantile(jep, .98), 26), tv=np.linspace(G["tv"].min(), G["tv"].max(), 26))


def surface(ax, G, V, lev, cmap):
    g = G["grid"]
    cf = ax.contourf(g, g, V.T, levels=lev, cmap=cmap, norm=BoundaryNorm(lev, 256, extend="both"), extend="both")
    ax.contour(g, g, V.T, levels=lev[::2], colors="w", linewidths=.3, alpha=.55)
    ax.set_xlim(g[0], g[-1]); ax.set_ylim(g[0], g[-1]); ax.set_aspect("equal")
    return cf


def field(ax, G, V, stride=3, color="w"):
    """Projected descent field of a plane surface: -grad of the stored grid values (central finite differences on the
    existing grid, no new derivatives); unit arrows (direction only; magnitudes span orders of magnitude)."""
    g = G["grid"]; h = g[1] - g[0]; gx, gy = np.gradient(V, h, h); n = np.hypot(gx, gy) + 1e-300; sl = slice(None, None, stride)
    ax.quiver(g[sl], g[sl], (-gx / n)[sl, sl].T, (-gy / n)[sl, sl].T, color=color, alpha=.5, width=.0022, scale=38, zorder=2)


def overlay(ax, G, upto=None, hi=None, perturbations=True):
    xy = G["xy"]; meta = [str(m) for m in G["meta"]]; its = list(G["its"])
    for r, (lab, mk, ls) in RUN.items():
        idx = [n for n, m in enumerate(meta) if m.startswith(f"{r}|") and "|ckpt|" not in m] if perturbations else []
        for n in idx:
            f = meta[n].split("|")[2]; f = "random" if f.startswith("random") else f
            ax.scatter(*xy[n], s=6 if f == "random" else 12, marker=mk, facecolor="none" if f.startswith("flat") else FAM[f],
                       edgecolor=FAM[f], lw=.6, zorder=3)
        tj = [meta.index(f"{r}|ckpt|{it}") for it in its][: upto]
        ax.plot(xy[tj, 0], xy[tj, 1], ls, color="w", lw=3, zorder=4); ax.plot(xy[tj, 0], xy[tj, 1], ls, color="k", lw=1.3, zorder=5, label=lab)
        ax.scatter(xy[tj, 0], xy[tj, 1], s=14, marker=mk, color="w", edgecolor="k", lw=.7, zorder=6)
        for it in (0, 500, 1500, 5000):
            if it in its[: upto or None]:
                n = meta.index(f"{r}|ckpt|{it}"); ax.annotate(str(it), xy[n], xytext=(4, 4 if r == "jepa" else -9), textcoords="offset points", fontsize=6.5)
        if hi is not None:
            n = meta.index(f"{r}|ckpt|{its[hi]}"); ax.scatter(*xy[n], s=120, marker=mk, color="#ffd43b", edgecolor="k", lw=1.5, zorder=8)


def axis_labels(ax, S):
    ax.set_xlabel(f"global PC1 ({S['evr_balanced'][0]:.0%} of balanced variance)"); ax.set_ylabel(f"global PC2 ({S['evr_balanced'][1]:.0%})")


def static(G):
    S = json.loads(str(G["summary"])); lev = levels(G); its = list(G["its"])
    fig, axs = plt.subplots(2, 3, figsize=(17.5, 12), layout="constrained")
    cf = surface(axs[0, 0], G, G["nll"], lev["nll"], "magma_r"); fig.colorbar(cf, ax=axs[0, 0], shrink=.75, label="observation NLL")
    cf = surface(axs[0, 1], G, G["tv"], lev["tv"], "viridis"); fig.colorbar(cf, ax=axs[0, 1], shrink=.75, label="physical TV (darker = closer to truth)")
    for ax, t in ((axs[0, 0], "observation NLL"), (axs[0, 1], "physical TV (soft projection)")):
        overlay(ax, G); ax.set_title(t); axis_labels(ax, S)
    axs[0, 0].legend(loc="upper right")
    ax = axs[0, 2]; meta = [str(m) for m in G["meta"]]
    for r, (lab, mk, ls) in RUN.items():
        n = [meta.index(f"{r}|ckpt|{it}") for it in its]
        ax.plot(its, G["off"][n], ls, marker=mk, color="k", ms=3.5, label=f"{lab}: off-plane distance")
        ax.plot(its, np.linalg.norm(G["xy"][n], axis=1), ls, color="#999999", lw=1, label=f"{lab}: in-plane distance from origin")
    ax.set_xscale("symlog", linthresh=10); ax.set_xlabel("iteration"); ax.set_ylabel("distance in gauge-reduced logits")
    ax.set_title("how far each checkpoint lies off the plane\n(surface values at its marker are not its own losses)"); ax.legend(fontsize=6)
    for c, it in enumerate((500, 1500, 5000)):
        ax = axs[1, c]; k = its.index(it)
        cf = surface(ax, G, G["nll"] + G["lat"][..., 1, k], lev["jepa"], "magma_r"); overlay(ax, G)
        ax.set_title(f"JEPA loss with the JEPA run's teacher frozen at iteration {it}"); axis_labels(ax, S)
    fig.colorbar(cf, ax=axs[1, :], shrink=.5, label="JEPA loss = NLL + latent KL")
    op = S["off_plane"]
    fig.suptitle("One global unconstrained joint PCA of both complete training trajectories and all stage-1 perturbations (balanced by run x category; "
                 "local traces not included: their parameters were not stored).\n"
                 f"Explained variance (balanced): PC1 {S['evr_balanced'][0]:.1%}, PC2 {S['evr_balanced'][1]:.1%}; unweighted {S['evr_unweighted'][0]:.1%}, "
                 f"{S['evr_unweighted'][1]:.1%}. Mean off-plane distance: trajectories {op['nll:trajectory']['mean']:.0f} (NLL run) / "
                 f"{op['jepa:trajectory']['mean']:.0f} (JEPA run), perturbations {op['nll:perturbation']['mean']:.0f} / {op['jepa:perturbation']['mean']:.0f}. "
                 "Fixed axes and contour levels.", fontsize=9)
    FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / "global_landscapes.png", dpi=115); plt.close(fig); print("wrote global_landscapes")


def animate(G):
    S = json.loads(str(G["summary"])); lev = levels(G); its = list(G["its"]); frames = []
    for k, it in enumerate(its):
        fig, axs = plt.subplots(1, 4, figsize=(21, 5.9), layout="constrained")
        panels = [(G["nll"], "nll", "magma_r", "observation NLL (teacher-independent)"),
                  (G["nll"] + G["lat"][..., 1, k], "jepa", "magma_r", f"JEPA loss, JEPA run's teacher at {it}"),
                  (G["nll"] + G["lat"][..., 0, k], "jepa", "magma_r", f"JEPA loss, NLL run's diagnostic teacher at {it}"),
                  (G["tv"], "tv", "viridis", "physical TV (teacher-independent)")]
        for ax, (V, lk, cmap, t) in zip(axs, panels):
            surface(ax, G, V, lev[lk], cmap); overlay(ax, G, hi=k); ax.set_title(t); axis_labels(ax, S)
        axs[0].legend(loc="upper right")
        fig.suptitle(f"Frozen teacher at iteration {it} (yellow: both runs' checkpoints at that iteration). Basis, origin, axis limits and contour levels fixed.", fontsize=10)
        buf = io.BytesIO(); fig.savefig(buf, dpi=62, format="png"); plt.close(fig); buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
    frames += [frames[-1]] * 4
    frames[0].save(FIG / "global_teacher.gif", save_all=True, append_images=frames[1:], duration=600, loop=0); print("wrote global_teacher.gif")


if __name__ == "__main__":
    G = load(); static(G); animate(G)


def stage2(G):
    """Stage-2 recovery trajectories projected into the same global plane (no refit): fixed basis, origin, limits, levels.
    Row 1: NLL and TV landscapes with all recoveries + off-plane distance; row 2: JEPA loss with the JEPA run's teacher
    frozen at the start iteration and that iteration's recoveries; row 3: TV, view zoomed on each iteration's starts
    (same surface and levels; only the view window changes)."""
    import perturbation_report as pr
    S = json.loads(str(G["summary"])); lev = levels(G); its = list(G["its"]); R = dict(np.load(LAND / "perturbation/global/stage2_global.npz"))
    lab = [str(x) for x in R["labels"]]; g = G["grid"]
    fig, axs = plt.subplots(3, 3, figsize=(18, 17.5), layout="constrained")

    def traces(ax, which, lw=1.1):
        for run in ("nll", "jepa"):
            mk = RUN[run][1]
            for it in which:
                for kind, ls in (("nll", "-"), ("jepa", "--")):
                    xy = R[f"{run}|{it}|{kind}|xy"]
                    for n, l in enumerate(lab):
                        c = pr.S2C.get(l, "#888888")
                        ax.plot(xy[n, :, 0], xy[n, :, 1], ls, color=c, lw=lw, zorder=7)
                        ax.scatter(*xy[n, -1], s=14, marker=mk, color=c, edgecolor="k", lw=.4, zorder=8)
                    ax.scatter(xy[:, 0, 0], xy[:, 0, 1], s=22, marker=mk, facecolor="none", edgecolor="k", lw=.7, zorder=8)

    for ax, V, lv, cm, t in ((axs[0, 0], G["nll"], lev["nll"], "magma_r", "observation NLL"), (axs[0, 1], G["tv"], lev["tv"], "viridis", "physical TV (soft projection)")):
        surface(ax, G, V, lv, cm); field(ax, G, V); overlay(ax, G, perturbations=False); traces(ax, (500, 1500, 5000))
        ax.set_title(t + ": descent field + all Stage-2 recoveries"); axis_labels(ax, S)
    axs[0, 0].legend(loc="upper right", fontsize=7)
    ax = axs[0, 2]; x0 = 0
    for run in ("nll", "jepa"):
        for it in (500, 1500, 5000):
            for kind, hatch in (("nll", None), ("jepa", "//")):
                off = R[f"{run}|{it}|{kind}|off"]
                ax.bar(x0, off[:, 0].mean(), color="#cccccc", edgecolor="k", lw=.5, width=.8)
                ax.bar(x0, off[:, -1].mean() - off[:, 0].mean(), bottom=off[:, 0].mean(), color="#e8590c" if off[:, -1].mean() > off[:, 0].mean() else "#00b894",
                       edgecolor="k", lw=.5, width=.8, hatch=hatch)
                x0 += 1
            x0 += .6
    ticks = [f"{RUN[r][0].split('-')[0]} {it}\n(NLL | JEPA)" for r in ("nll", "jepa") for it in (500, 1500, 5000)]
    ax.set_xticks([.5 + 2.6 * i for i in range(6)]); ax.set_xticklabels(ticks, fontsize=7)
    ax.set_ylabel("mean distance from the plane over the 9 starts"); ax.set_title("off-plane displacement: grey = at the start; coloured = change over\n"
                                                                                  "300 resumed steps (orange up, green down; hatched = resumed under JEPA)")
    for c, it in enumerate((500, 1500, 5000)):
        ax = axs[1, c]; k = its.index(it)
        Vj = G["nll"] + G["lat"][..., 1, k]; surface(ax, G, Vj, lev["jepa"], "magma_r"); field(ax, G, Vj); overlay(ax, G, perturbations=False); traces(ax, (it,))
        ax.set_title(f"JEPA loss, JEPA-run teacher frozen at {it}: recoveries started at {it}"); axis_labels(ax, S)
        ax = axs[2, c]; surface(ax, G, G["tv"], lev["tv"], "viridis"); field(ax, G, G["tv"], stride=1); overlay(ax, G, perturbations=False); traces(ax, (it,), lw=1.6)
        P = np.concatenate([R[f"{r}|{it}|{q}|xy"].reshape(-1, 2) for r in ("nll", "jepa") for q in ("nll", "jepa")])
        lo, hi = P.min(0), P.max(0); pad = .15 * (hi - lo).max() + 2; cx = (lo + hi) / 2; h = (hi - lo).max() / 2 + pad
        ax.set_xlim(max(g[0], cx[0] - h), min(g[-1], cx[0] + h)); ax.set_ylim(max(g[0], cx[1] - h), min(g[-1], cx[1] + h))
        ax.set_title(f"physical TV, view zoomed on the starts at {it} (same plane and levels)"); axis_labels(ax, S)
    hs = [plt.Line2D([], [], color=pr.S2C.get(l, "#888888"), lw=2, label=l) for l in lab]
    hs += [plt.Line2D([], [], color="k", ls="-", label="resumed under NLL"), plt.Line2D([], [], color="k", ls="--", label="resumed under JEPA"),
           plt.Line2D([], [], marker="o", ls="", mfc="none", mec="k", label="start (circle: NLL-trained ckpt, square: JEPA-trained)")]
    fig.legend(handles=hs, loc="lower center", ncol=6, fontsize=7.5, bbox_to_anchor=(.5, -.03))
    fig.suptitle("Stage 2 recoveries (300 steps from perturbed checkpoints at 500 / 1500 / 5000) projected into the ONE global joint-PCA plane: "
                 "same basis, origin, axis limits and contour levels as global_landscapes.png; no refit.\n"
                 "White arrows: in-plane descent field of each surface (unit length). Recovery states lie 20-58 off the plane (bar panel); surface values at a projected point are not its own losses.", fontsize=9.5)
    fig.savefig(FIG / "global_stage2.png", dpi=105, bbox_inches="tight"); plt.close(fig); print("wrote global_stage2")


def stage2_gif(G):
    """Animated frozen-teacher landscapes with the Stage-2 recoveries: frame k freezes the JEPA run's teacher at checkpoint k;
    NLL | JEPA(teacher k) | TV, each with its descent field; fixed basis, origin, limits and levels. Recoveries started at
    iteration i appear once the teacher frame reaches i (solid: resumed under NLL, dashed: under JEPA)."""
    import perturbation_report as pr
    S = json.loads(str(G["summary"])); lev = levels(G); its = list(G["its"]); R = dict(np.load(LAND / "perturbation/global/stage2_global.npz"))
    lab = [str(x) for x in R["labels"]]; frames = []
    for k, it in enumerate(its):
        fig, axs = plt.subplots(1, 3, figsize=(18, 6.3), layout="constrained")
        Vj = G["nll"] + G["lat"][..., 1, k]
        for ax, V, lv, cm, t in ((axs[0], G["nll"], lev["nll"], "magma_r", "observation NLL (fixed)"),
                                 (axs[1], Vj, lev["jepa"], "magma_r", f"JEPA loss, JEPA-run teacher frozen at {it}"),
                                 (axs[2], G["tv"], lev["tv"], "viridis", "physical TV (fixed)")):
            surface(ax, G, V, lv, cm); field(ax, G, V); overlay(ax, G, hi=k, perturbations=False); ax.set_title(t); axis_labels(ax, S)
            for run in ("nll", "jepa"):
                for i0 in (500, 1500, 5000):
                    if i0 > it:
                        continue
                    for kind, ls in (("nll", "-"), ("jepa", "--")):
                        xy = R[f"{run}|{i0}|{kind}|xy"]
                        for n, l in enumerate(lab):
                            ax.plot(xy[n, :, 0], xy[n, :, 1], ls, color=pr.S2C.get(l, "#888888"), lw=1.2, zorder=7)
        fig.suptitle(f"Stage 2 recoveries on the fixed global plane; teacher frame {it} (yellow: both runs' checkpoints at {it}). "
                     "White arrows: in-plane descent fields. Fixed basis, origin, limits, levels.", fontsize=10)
        buf = io.BytesIO(); fig.savefig(buf, dpi=62, format="png"); plt.close(fig); buf.seek(0); frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
    frames += [frames[-1]] * 4
    frames[0].save(FIG / "global_stage2_teacher.gif", save_all=True, append_images=frames[1:], duration=600, loop=0); print("wrote global_stage2_teacher.gif")
