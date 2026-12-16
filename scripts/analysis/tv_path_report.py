"""Greedy-path hypothesis figures (scripts/jax_tv_path.py).

path1_full_dimensional.png  (no projection) cosine of each learning signal, Adam update and realised step with the full
  physical TV descent direction -grad TV; realised physical TV against cumulative parameter path length.
path2_plane.png  (projected geometry) TV surface on the fixed global plane with the in-plane descent field of the surface,
  the in-plane critical point, both trajectories and the projection of the full -grad TV at checkpoints; and TV on
  parallel slices shifted off the plane, with their in-plane critical points.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import global_pca_report as gp  # noqa: E402

GD = gp.LAND / "perturbation" / "global"; FIG = gp.FIG
RLS = {"nll": ("NLL-trained", "-", "o"), "jepa": ("JEPA-trained", "--", "s")}
SIGC = {"nll": ("-grad NLL", "#257de0"), "lat": ("-grad latent", "#00b894"), "jepa": ("-grad JEPA", "#191919"),
        "adam": ("Adam update", "#e8590c"), "step": ("realised step", "#8e44ad")}


def shade(ax):
    ax.axvspan(150, 500, color="#f2c94c", alpha=.2, lw=0); ax.set_xscale("symlog", linthresh=10); ax.set_xlabel("iteration")


def fig_full(R):
    tv = {r: {c["iteration"]: c["evaluation"]["soft_tv"] for c in json.loads((gp.LAND / "evolution/guidance/projection" / f"checkpoints_{r}.json").read_text())} for r in RLS}
    fig, axs = plt.subplots(1, 3, figsize=(19, 5.2), layout="constrained")
    for r, (lab, ls, mk) in RLS.items():
        rows = R[r]["rows"]; it = [x["iteration"] for x in rows]
        for k in ("nll", "lat", "jepa"):
            if r == "nll" and k != "nll":
                continue                                                         # NLL run: latent / JEPA gradients are not applied
            axs[0].plot(it, [x["cos"][k] for x in rows], ls, color=SIGC[k][1], lw=1.5, label=f"{lab}: {SIGC[k][0]}")
        for k in ("adam", "step"):
            axs[1].plot(it[:-1], [x["cos"][k] for x in rows[:-1]], ls, color=SIGC[k][1], lw=1.5, label=f"{lab}: {SIGC[k][0]}")
        L = np.concatenate([[0], np.cumsum([x["norms"]["step"] for x in rows[:-1]])])
        axs[2].plot(L, [tv[r][i] for i in it], ls, marker=mk, ms=3, color="k", lw=1.3, label=lab)
        for i, l in zip(it, L):
            if i in (250, 500, 750, 1000, 1500, 2000, 5000):
                axs[2].annotate(str(i), (l, tv[r][i]), xytext=(4, 4 if r == "jepa" else -10), textcoords="offset points", fontsize=6.5)
    for ax, t in ((axs[0], "raw learning signals that are applied: cosine with -grad TV"), (axs[1], "what training applies: cosine with -grad TV")):
        shade(ax); ax.axhline(0, color="#999", lw=.6); ax.set_ylim(-.45, 1); ax.set_title(t); ax.legend(fontsize=6.3); ax.set_ylabel("cosine (1 = locally greedy in TV)")
    axs[2].set_xlabel("cumulative parameter path length (gauge-reduced logits)"); axs[2].set_ylabel("physical TV (soft projection)")
    axs[2].set_title("realised physical TV against distance travelled"); axs[2].legend()
    fig.suptitle("Full-dimensional (no projection): how closely each signal and each realised update follows local physical-TV descent. "
                 "Shaded: 150-500 divergence window.", fontsize=10)
    fig.savefig(FIG / "path1_full_dimensional.png", dpi=120); plt.close(fig); print("wrote path1_full_dimensional")


def fig_plane(R):
    G = gp.load(); S = json.loads(str(G["summary"])); g = G["grid"]; V = G["tv"]; lev = gp.levels(G)["tv"]
    Sl = dict(np.load(GD / "tv_slices.npz")); cp = R["plane_critical_point"]
    fig = plt.figure(figsize=(19, 10.5), layout="constrained"); gs_ = fig.add_gridspec(2, 4, height_ratios=[1.7, 1])
    ax = fig.add_subplot(gs_[0, :2]); gp.surface(ax, G, V, lev, "viridis")
    h = g[1] - g[0]; gx, gy = np.gradient(V, h, h); sl = slice(None, None, 2)
    ax.quiver(g[sl], g[sl], -gx[sl, sl].T, -gy[sl, sl].T, color="w", alpha=.45, width=.0018)
    gp.overlay(ax, G, perturbations=False)
    meta = [str(m) for m in G["meta"]]
    for r, (lab, ls, mk) in RLS.items():
        for it in (250, 500, 750, 1000, 1500, 2000, 5000):
            p = G["xy"][meta.index(f"{r}|ckpt|{it}")]; d = np.array(R[r]["proj"][str(it)]["tv"]) if str(it) in R[r]["proj"] else np.array(R[r]["proj"][it]["tv"])
            ax.annotate("", xy=p + 60 * d, xytext=p, arrowprops=dict(arrowstyle="-|>", color="#ff6b6b", lw=1.6), zorder=9)
    ax.plot(*cp["xy"], "P", color="#ffd43b", mec="k", ms=14, zorder=10)
    ax.set_title("projected geometry: TV surface, its in-plane descent field (white), in-plane critical point (yellow +),\n"
                 "projection of the FULL -grad TV at checkpoints (red; length = 60 x in-plane fraction of a unit vector)")
    gp.axis_labels(ax, S); ax.legend(loc="upper left", fontsize=6.5)
    axt = fig.add_subplot(gs_[0, 2:]); axt.axis("off")
    rows = [("in-plane critical point (PC1, PC2)", f"({cp['xy'][0]:.0f}, {cp['xy'][1]:.0f}), TV {cp['tv_exact']:.3f}"),
            ("in-plane Hessian eigenvalues", f"{cp['hess_eigs'][0]:.1e}, {cp['hess_eigs'][1]:.1e}  (indefinite: a saddle of the slice)"),
            ("|in-plane gradient| there", f"{cp['inplane_grad_norm']:.1e}"),
            ("|FULL gradient| there", f"{cp['full_grad_norm']:.1e}  (median at checkpoints {cp['median_checkpoint_grad_norm']:.1e})"),
            ("in-plane share of the full gradient", f"{cp['inplane_grad_norm'] / cp['full_grad_norm']:.1%}  -> not a critical point of TV"),
            ("saddle in shifted slices", f"{sum(v is not None for v in R['slice_critical_points'].values())} of {len(R['slice_critical_points'])} (shifts +-15, +-30 off-plane)"),
            ("in-plane share of -grad TV at checkpoints", f"{np.median([x['inplane_fraction']['tv'] for r in RLS for x in R[r]['rows']]):.0%} median"),
            ("validation vs stored cosines", f"{R['validation_max_abs_cos_diff']:.0e}")]
    for i, (a, b) in enumerate(rows):
        axt.text(0, .95 - i * .11, a, fontsize=9, fontweight="bold", va="top"); axt.text(0, .95 - i * .11 - .045, b, fontsize=9, va="top")
    for c, key in enumerate(("offplane_tv_gradient__-30", "offplane_tv_gradient__30", "random_offplane__-30", "random_offplane__30")):
        ax = fig.add_subplot(gs_[1, c]); gsl = Sl["grid"]
        ax.contourf(gsl, gsl, Sl[key].T, levels=lev, cmap="viridis", extend="both"); ax.contour(gsl, gsl, Sl[key].T, levels=lev[::2], colors="w", linewidths=.3)
        k2 = key.replace("__", "|"); q = R["slice_critical_points"].get(k2)
        if q:
            ax.plot(*q["xy"], "P", color="#ffd43b", mec="k", ms=10)
        ax.plot(*cp["xy"], "x", color="r", ms=8, mew=2); ax.set_aspect("equal")
        ax.set_title(f"slice shifted {key.split('__')[1]} along {'the off-plane TV gradient' if 'tv' in key else 'a random off-plane direction'}", fontsize=7.5)
    fig.suptitle("Physical TV on the fixed global plane: is the saddle real? (top: projected geometry; bottom: parallel slices off the plane; "
                 "red x = critical point of the original slice)", fontsize=10)
    fig.savefig(FIG / "path2_plane.png", dpi=115); plt.close(fig); print("wrote path2_plane")


if __name__ == "__main__":
    R = json.loads((GD / "tv_path.json").read_text())
    fig_full(R); fig_plane(R)
