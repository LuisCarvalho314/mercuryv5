"""Intrinsic temporal latent consistency (scripts/jax_self_consistency.py).

sc1_across_training.png: self-smoothed KL(q_theta || alpha_theta) vs the EMA-teacher latent KL, filtering / smoothing
  entropy, latent usage (effective clones, I(Z; t)), and self-KL against physical TV, for both runs at every checkpoint.
sc2_landscapes.png: observation NLL | intrinsic consistency C(theta) | physical TV on the fixed global joint-PCA plane
  (same basis, origin and axis limits as global_landscapes.png), both complete trajectories overlaid.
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
RUN = {"nll": ("NLL-trained", "#257de0", "-"), "jepa": ("JEPA-trained", "#00b894", "-")}


def shade(ax):
    ax.axvspan(150, 500, color="#f2c94c", alpha=.18, lw=0); ax.set_xscale("symlog", linthresh=10); ax.set_xlabel("iteration")


def fig_training():
    d = json.loads((GD / "self_consistency_ckpts.json").read_text())
    tv = {r: {c["iteration"]: c["evaluation"]["soft_tv"] for c in json.loads((gp.LAND / "evolution/guidance/projection" / f"checkpoints_{r}.json").read_text())} for r in RUN}
    fig, axs = plt.subplots(1, 4, figsize=(20, 4.8), layout="constrained")
    for r, (lab, col, _) in RUN.items():
        it = [x["iteration"] for x in d[r]]; g = lambda k: [x[k] for x in d[r]]                         # noqa: E731
        axs[0].plot(it, g("self_kl"), "-", color=col, lw=1.8, label=f"{lab}: self-smoothed KL(q_theta || alpha_theta)")
        axs[0].plot(it, g("ema_kl"), "--", color=col, lw=1.2, label=f"{lab}: KL to EMA teacher" + (" (diagnostic)" if r == "nll" else " (training term)"))
        axs[1].plot(it, g("H_filter"), "-", color=col, lw=1.8, label=f"{lab}: filtering entropy H(alpha)")
        axs[1].plot(it, g("H_smooth"), "--", color=col, lw=1.2, label=f"{lab}: smoothing entropy H(q)")
        axs[2].plot(it, g("eff_clones"), "-", color=col, lw=1.8, label=f"{lab}: effective clones (of 40)")
        ax2 = axs[2].twinx() if r == "nll" else ax2                                                    # noqa: F821
        ax2.plot(it, g("mi_time"), ":", color=col, lw=1.6, label=f"{lab}: I(Z; t) (nats, right)")
        axs[3].plot(g("self_kl"), [tv[r][i] for i in it], "-o", color=col, ms=3, lw=1.3, label=lab)
        for i, x in zip(it, d[r]):
            if i in (250, 500, 1000, 1500, 5000):
                axs[3].annotate(str(i), (x["self_kl"], tv[r][i]), xytext=(4, 3), textcoords="offset points", fontsize=6.5, color=col)
    for ax in axs[:3]:
        shade(ax)
    ax2.set_ylabel("I(Z; t) = H(mean q) - mean H(q)")
    axs[0].set_title("temporal inconsistency of the model's own inference\n(information future observations add to its beliefs)")
    axs[1].set_title("latent uncertainty (nats; posterior lives on the clones of the observed symbol)")
    axs[2].set_title("latent usage: collapse would lower both")
    axs[3].set_title("self-smoothed KL vs physical TV across training"); axs[3].set_xlabel("self-smoothed KL"); axs[3].set_ylabel("physical TV (soft projection)")
    axs[0].legend(fontsize=6); axs[1].legend(fontsize=6); axs[2].legend(loc="lower left", fontsize=6); ax2.legend(loc="lower right", fontsize=6); axs[3].legend(fontsize=6.5)
    fig.suptitle("Intrinsic temporal latent consistency, independent of the EMA teacher: every checkpoint of both runs (shaded: 150-500 divergence window)", fontsize=10)
    fig.savefig(FIG / "sc1_across_training.png", dpi=120); plt.close(fig); print("wrote sc1_across_training")


def fig_landscapes():
    G = gp.load(); S = json.loads(str(G["summary"])); C = dict(np.load(GD / "self_consistency_grid.npz")); lev = gp.levels(G)
    lc = np.geomspace(C["self_kl"].min(), np.quantile(C["self_kl"], .98), 26)
    fig, axs = plt.subplots(1, 3, figsize=(19, 6.4), layout="constrained")
    for ax, V, lv, cmap, t in ((axs[0], G["nll"], lev["nll"], "magma_r", "observation NLL"),
                               (axs[1], C["self_kl"], lc, "magma_r", "intrinsic latent inconsistency C(theta) = mean KL(q_theta || alpha_theta)"),
                               (axs[2], G["tv"], lev["tv"], "viridis", "physical TV (soft projection; darker = closer to truth)")):
        cf = gp.surface(ax, G, V, lv, cmap); gp.overlay(ax, G, perturbations=False); ax.set_title(t, fontsize=8.5); gp.axis_labels(ax, S)
        fig.colorbar(cf, ax=ax, shrink=.75, orientation="horizontal", pad=.01)
    axs[0].legend(loc="upper right")
    fig.suptitle("Same fixed global joint-PCA plane, origin and axis limits as global_landscapes.png. C(theta) recomputes filtering and forward-backward "
                 "smoothing at every grid point (no teacher).\nCheckpoints lie 13-56 off the plane: surface values at their markers are not their own values.", fontsize=9)
    fig.savefig(FIG / "sc2_landscapes.png", dpi=120); plt.close(fig); print("wrote sc2_landscapes")


if __name__ == "__main__":
    fig_training()
    if (GD / "self_consistency_grid.npz").exists():
        fig_landscapes()
