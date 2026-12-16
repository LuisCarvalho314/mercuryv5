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
