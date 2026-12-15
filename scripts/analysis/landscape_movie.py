"""Animated loss landscapes: moving window centred on the current parameters, fixed Hessian-derived orientation
(directions from H_NLL at iteration 250; see jax_landscape_geometry.py --stage movie). One frame per saved checkpoint;
both runs side by side; NLL / latent (each checkpoint's own frozen teacher) / JEPA on the same grid and colour scale.

Output: results/diagnostics/jepa_landscape_l23/figures/movie/<plane>_r<R>.gif (+ frames/)
PYTHONPATH=.:src .venv/bin/python scripts/analysis/landscape_movie.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import SymLogNorm  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LAND = ROOT / "results/diagnostics/jepa_landscape_l23"
MOV, FIG = LAND / "geometry" / "movie", LAND / "figures" / "movie"
RUNC = {"nll": "#257de0", "jepa": "#00b894"}
INK, INK2 = "#191919", "#666666"
LIN = 1e-6
LEVELS = np.concatenate([-np.logspace(0, -6, 13), [0.], np.logspace(-6, 0, 13)])
NORM = SymLogNorm(linthresh=LIN, vmin=-1., vmax=1., base=10)
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 9, "legend.fontsize": 7, "legend.frameon": False})


def arrow(ax, v, col, r, ls="-", lw=1.8, label=None):
    n = np.linalg.norm(v)
    if n > 0:
        v = v / n * 0.35 * r
        ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, ls=ls))
        if label:
            ax.plot([], [], color=col, ls=ls, lw=lw, label=label)


def render(plane_dir):
    M = {r: dict(np.load(plane_dir / f"{r}.npz")) for r in ("nll", "jepa") if (plane_dir / f"{r}.npz").exists()}
    if len(M) < 2:
        return
    its = [int(i) for i in M["nll"]["its"] if int(i) in set(int(j) for j in M["jepa"]["its"])]
    idx = {r: {int(i): k for k, i in enumerate(M[r]["its"])} for r in M}
    a = M["nll"]["a"]; c = len(a) // 2; R = a[-1]; lab1, lab2 = [str(x) for x in M["nll"]["labels"]]
    out = FIG / "frames" / plane_dir.name; out.mkdir(parents=True, exist_ok=True)
    paths = []
    for it in its:
        fig = plt.figure(figsize=(21, 10.5), layout="constrained")
        gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.15])
        for row, r in enumerate(("nll", "jepa")):
            k = idx[r][it]; F = M[r]
            surf = {"nll": F["f_nll"][k], "lat": F["f_lat"][k]}; surf["jepa"] = surf["nll"] + surf["lat"]
            for col, (key, ttl) in enumerate((("nll", "observation NLL"), ("lat", "latent KL (own frozen teacher)"), ("jepa", "JEPA = NLL + latent"))):
                ax = fig.add_subplot(gs[row, col]); Z = surf[key] - surf[key][c, c]
                cs = ax.contourf(a, a, np.clip(Z, -1, 1).T, levels=LEVELS, norm=NORM, cmap="RdBu_r", extend="both")
                ax.contour(a, a, Z.T, levels=LEVELS, colors=INK, linewidths=.3)
                im = np.unravel_index(np.argmin(Z), Z.shape); ax.plot(a[im[0]], a[im[1]], "x", color=INK, ms=8, mew=1.5)
                ax.plot(0, 0, "o", color=RUNC[r], mec=INK, ms=8)
                arrow(ax, -F["arrow_g_nll"][k], "#257de0", R, label="−∇NLL" if col == 0 else None)
                arrow(ax, -F["arrow_g_lat"][k], "#f47230", R, label="−∇latent" if col == 0 else None)
                arrow(ax, F["arrow_adam"][k], INK, R, lw=2.4, label="Adam step" if col == 0 else None)
                nx = F["arrow_next"][k]
                arrow(ax, nx[:2], "#8e5cc4", R, ls="--", lw=1.6, label=f"to next checkpoint ({nx[2]:.0%} of it in plane)" if col == 0 else None)
                ax.set_aspect("equal"); ax.set_xlim(a[0], a[-1]); ax.set_ylim(a[0], a[-1])
                ax.set_title(f"{r.upper()} run — Δ {ttl}\ncentre value {surf[key][c, c]:.4f} nats; in-window min Δ {Z.min():.1e}", fontsize=8)
                if row == 1:
                    ax.set_xlabel("v1 (logit units)")
                if col == 0:
                    ax.set_ylabel("v2 (logit units)"); ax.legend(loc="lower left", fontsize=6)
        # world map: both trajectories in the fixed plane through the iteration-250 NLL checkpoint
        ax = fig.add_subplot(gs[0, 3])
        for r in ("nll", "jepa"):
            Wd = M[r]["world"]; k = idx[r][it]
            ax.plot(Wd[:, 0], Wd[:, 1], color=RUNC[r], lw=1, alpha=.35)
            ax.plot(Wd[:k + 1, 0], Wd[:k + 1, 1], color=RUNC[r], lw=2, label=f"{r.upper()} run")
            ax.plot(*Wd[k], "o", color=RUNC[r], mec=INK, ms=9)
            ax.add_patch(plt.Rectangle(Wd[k] - R, 2 * R, 2 * R, fill=False, ec=RUNC[r], lw=.8, ls=":"))
        ax.set_aspect("equal"); ax.legend(loc="best"); ax.grid(True, color="#eeeeee")
        ax.set_title("where each window is: both paths projected on the same fixed plane\n(dotted squares = the windows shown; origin = NLL run at iteration 250)", fontsize=8)
        ax.set_xlabel(lab1, fontsize=6); ax.set_ylabel(lab2, fontsize=6)
        ax = fig.add_subplot(gs[1, 3])
        for r in ("nll", "jepa"):
            ii = [int(i) for i in M[r]["its"]]; C = M[r]["centre"]
            ax.plot(ii, C[:, 0], color=RUNC[r], lw=1.5, label=f"{r.upper()} run: train NLL"); ax.plot(ii, C[:, 1], color=RUNC[r], lw=1, ls="--", label=f"{r.upper()} run: latent KL")
            k = idx[r][it]; ax.plot(it, C[k, 0], "o", color=RUNC[r], mec=INK); ax.plot(it, C[k, 1], "o", color=RUNC[r], mec=INK)
        ax.set_xscale("symlog", linthresh=10); ax.set_yscale("log"); ax.axvline(it, color=INK2, lw=.8); ax.grid(True, color="#eeeeee")
        ax.legend(fontsize=6); ax.set_xlabel("iteration"); ax.set_title("loss at the window centre", fontsize=8)
        cb = fig.colorbar(cs, ax=fig.axes[:3] + fig.axes[4:7], location="bottom", shrink=.45, aspect=45,
                          ticks=[-1, -1e-2, -1e-4, -1e-6, 0, 1e-6, 1e-4, 1e-2, 1])
        cb.ax.set_xticklabels(["−1", "−1e-2", "−1e-4", "−1e-6", "0", "1e-6", "1e-4", "1e-2", "1"])
        cb.set_label("Δ loss relative to the window centre (nats; symmetric log; blue = lower)")
        fig.suptitle(f"iteration {it} — ±{R:g}-logit window around each run's current parameters; fixed orientation: {lab1}  ×  {lab2}",
                     fontsize=11)
        p = out / f"it={it:05d}.png"; fig.savefig(p, dpi=80); plt.close(fig); paths.append(p)
    frames = [Image.open(p).convert("P", palette=Image.Palette.ADAPTIVE, colors=255) for p in paths]
    dur = [900] * len(frames); dur[-1] = 3000
    frames[0].save(FIG / f"{plane_dir.name}.gif", save_all=True, append_images=frames[1:], duration=dur, loop=0, optimize=True)
    print("wrote", FIG / f"{plane_dir.name}.gif", len(frames), "frames")


def main():
    for d in sorted(MOV.glob("*")):
        render(d)


if __name__ == "__main__":
    main()
