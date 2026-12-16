"""Stationary intrinsic objective L_int(theta) = NLL(theta) + KL(q_theta || alpha_theta) vs the evolving frozen-teacher JEPA
landscapes and physical TV, on the fixed global joint-PCA plane (stored surfaces only; no new evaluation).

Units: both terms are per-step means in nats with weight 1, as in the JEPA training loss (nll.mean() + latent.mean()).
Identity: freezing the teacher at the model's own parameters and evaluating at the same point gives
  J_{teacher = theta}(theta) = NLL(theta) + KL(q_theta || alpha_theta) = L_int(theta),
so L_int is the "teacher = self" landscape; J_k uses an external teacher fixed at checkpoint k.
Not equivalent dynamics: JEPA's update is grad NLL + grad_theta KL(q_teacher || alpha_theta) with the teacher held fixed
(stop-gradient, then EMA), which omits the dependence of the smoothed target on theta that grad L_int contains.

intr1_landscapes.png: NLL | L_int | TV (top), JEPA loss with the JEPA run's teacher at 500 / 1500 / 5000 (bottom),
  common contour levels for all loss panels; minima of every J_k marked on L_int.
intr2_comparison.png: L_int at the actual checkpoints across training; rank agreement of each landscape with L_int and with TV.
intr_teacher.gif: L_int (fixed) | J_k (teacher at checkpoint k) | TV, fixed levels.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import global_pca_report as gp  # noqa: E402

GD = gp.LAND / "perturbation" / "global"; FIG = gp.FIG
RUNC = {"nll": ("NLL-trained", "#257de0"), "jepa": ("JEPA-trained", "#00b894")}


def data():
    G = gp.load(); C = dict(np.load(GD / "self_consistency_grid.npz"))
    L = G["nll"] + C["self_kl"]; J = G["nll"][..., None] + G["lat"][..., 1, :]        # J[..., k]: JEPA run's teacher at checkpoint k
    allv = np.concatenate([G["nll"].ravel(), L.ravel(), J.ravel()])
    lev = np.geomspace(allv.min(), np.quantile(allv, .98), 28)
    return G, C, L, J, lev


def argmin_xy(G, V):
    i, j = np.unravel_index(np.argmin(V), V.shape); return G["grid"][i], G["grid"][j]


def fig_landscapes(G, C, L, J, lev):
    S = json.loads(str(G["summary"])); its = list(G["its"])
    fig, axs = plt.subplots(2, 3, figsize=(18, 12.5), layout="constrained")
    for ax, V, t in ((axs[0, 0], G["nll"], "observation NLL"), (axs[0, 1], L, "intrinsic objective L_int = NLL + KL(q_theta || alpha_theta)")):
        cf = gp.surface(ax, G, V, lev, "magma_r"); gp.overlay(ax, G, perturbations=False); ax.set_title(t); gp.axis_labels(ax, S)
    mins = np.array([argmin_xy(G, J[..., k]) for k in range(len(its))])
    axs[0, 1].scatter(mins[:, 0], mins[:, 1], c=np.log10(np.maximum(its, 1)), cmap="cool", s=30, marker="*", edgecolor="k", lw=.4, zorder=9)
    axs[0, 1].plot(*argmin_xy(G, L), "X", color="w", mec="k", ms=12, zorder=10)
    axs[0, 1].text(.02, .02, "stars: minimum of each frozen-teacher JEPA landscape (cyan = early teacher, magenta = late)\nX: minimum of L_int in the plane",
                   transform=axs[0, 1].transAxes, fontsize=6.5, color="w")
    cft = gp.surface(axs[0, 2], G, G["tv"], gp.levels(G)["tv"], "viridis"); gp.overlay(axs[0, 2], G, perturbations=False)
    axs[0, 2].set_title("physical TV (darker = closer to truth)"); gp.axis_labels(axs[0, 2], S); fig.colorbar(cft, ax=axs[0, 2], shrink=.7)
    for c, it in enumerate((500, 1500, 5000)):
        ax = axs[1, c]; gp.surface(ax, G, J[..., its.index(it)], lev, "magma_r"); gp.overlay(ax, G, perturbations=False)
        ax.set_title(f"JEPA loss, JEPA run's EMA teacher frozen at iteration {it}"); gp.axis_labels(ax, S)
    fig.colorbar(cf, ax=axs[:, :2], shrink=.45, label="loss (nats/step), common levels for all loss panels")
    axs[0, 0].legend(loc="upper right")
    fig.suptitle("Stationary intrinsic objective vs evolving frozen-teacher JEPA landscapes on the fixed global joint-PCA plane (same basis, origin, limits). "
                 "L_int equals the JEPA loss with the teacher set to the model itself.\nIts geometry is not JEPA's optimisation: JEPA follows a stop-gradient "
                 "update towards a moving EMA teacher. Checkpoints lie 13-56 off the plane.", fontsize=9.5)
    fig.savefig(FIG / "intr1_landscapes.png", dpi=115); plt.close(fig); print("wrote intr1_landscapes")


def fig_comparison(G, C, L, J):
    its = list(G["its"]); d = json.loads((GD / "self_consistency_ckpts.json").read_text())
    tvc = {r: {c["iteration"]: c["evaluation"]["soft_tv"] for c in json.loads((gp.LAND / "evolution/guidance/projection" / f"checkpoints_{r}.json").read_text())} for r in RUNC}
    fig, axs = plt.subplots(1, 3, figsize=(18, 4.9), layout="constrained")
    for r, (lab, col) in RUNC.items():
        it = [x["iteration"] for x in d[r]]
        axs[0].plot(it, [x["nll"] + x["self_kl"] for x in d[r]], "-", color=col, lw=1.9, label=f"{lab}: L_int")
        axs[0].plot(it, [x["nll"] for x in d[r]], ":", color=col, lw=1.2, label=f"{lab}: NLL part")
        axs[0].plot(it, [x["self_kl"] for x in d[r]], "--", color=col, lw=1.2, label=f"{lab}: KL(q_theta || alpha_theta) part")
        axs[2].plot([x["nll"] + x["self_kl"] for x in d[r]], [tvc[r][i] for i in it], "-o", color=col, ms=3, label=lab)
        for i, x in zip(it, d[r]):
            if i in (250, 500, 1000, 1500, 5000):
                axs[2].annotate(str(i), (x["nll"] + x["self_kl"], tvc[r][i]), xytext=(4, 3), textcoords="offset points", fontsize=6.5, color=col)
    axs[0].set_xscale("symlog", linthresh=10); axs[0].set_yscale("log"); axs[0].set_xlabel("iteration"); axs[0].set_ylabel("nats/step")
    axs[0].set_title("L_int at the actual checkpoints (exact, not the plane)"); axs[0].legend(fontsize=6)
    rho = lambda a, b: spearmanr(a.ravel(), b.ravel())[0]                                         # noqa: E731
    axs[1].plot(its, [rho(J[..., k], L) for k in range(len(its))], "-o", ms=3, color="#7048e8", label="JEPA_k vs L_int")
    axs[1].plot(its, [rho(J[..., k], G["tv"]) for k in range(len(its))], "-o", ms=3, color="#e8590c", label="JEPA_k vs physical TV")
    for V, lab, ls in ((L, "L_int vs physical TV", "--"), (G["nll"], "NLL vs physical TV", ":")):
        axs[1].axhline(rho(V, G["tv"]), color="k", ls=ls, lw=1.1, label=lab)
    axs[1].set_xscale("symlog", linthresh=10); axs[1].set_xlabel("iteration of the frozen JEPA-run teacher"); axs[1].set_ylim(-1, 1)
    axs[1].set_title("rank agreement of the plane landscapes (Spearman over the grid)"); axs[1].legend(fontsize=6.5)
    axs[2].set_xlabel("L_int at the checkpoint"); axs[2].set_ylabel("physical TV"); axs[2].set_title("L_int vs physical TV across training"); axs[2].legend()
    fig.suptitle("Intrinsic objective: values at the actual checkpoints, and how it relates to the frozen-teacher JEPA landscapes and to physical TV", fontsize=10)
    fig.savefig(FIG / "intr2_comparison.png", dpi=120); plt.close(fig); print("wrote intr2_comparison")


def animate(G, C, L, J, lev):
    S = json.loads(str(G["summary"])); its = list(G["its"]); frames = []
    for k, it in enumerate(its):
        fig, axs = plt.subplots(1, 3, figsize=(18, 6.1), layout="constrained")
        for ax, V, lv, cm, t in ((axs[0], L, lev, "magma_r", "intrinsic objective L_int (stationary)"),
                                 (axs[1], J[..., k], lev, "magma_r", f"JEPA loss, JEPA run's teacher frozen at {it}"),
                                 (axs[2], G["tv"], gp.levels(G)["tv"], "viridis", "physical TV")):
            gp.surface(ax, G, V, lv, cm); gp.overlay(ax, G, hi=k, perturbations=False); ax.set_title(t); gp.axis_labels(ax, S)
        axs[1].plot(*argmin_xy(G, J[..., k]), "*", color="w", mec="k", ms=14, zorder=10)
        fig.suptitle(f"Teacher at iteration {it} (yellow: both runs' checkpoints; star: minimum of the teacher landscape in the plane). Fixed basis, origin, limits, levels.", fontsize=10)
        buf = io.BytesIO(); fig.savefig(buf, dpi=62, format="png"); plt.close(fig); buf.seek(0); frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
    frames += [frames[-1]] * 4
    frames[0].save(FIG / "intr_teacher.gif", save_all=True, append_images=frames[1:], duration=600, loop=0); print("wrote intr_teacher.gif")


def numbers(G, C, L, J):
    its = list(G["its"]); d = json.loads((GD / "self_consistency_ckpts.json").read_text())
    out = {r: {x["iteration"]: round(x["nll"] + x["self_kl"], 4) for x in d[r] if x["iteration"] in (500, 1000, 1500, 3000, 5000)} for r in RUNC}
    tv = G["tv"]; q = lambda V, p: float(tv[V <= np.quantile(V, p)].mean())                                      # noqa: E731
    low = {name: dict(tv_in_lowest5pct=q(V, .05), argmin=[float(v) for v in argmin_xy(G, V)]) for name, V in
           (("NLL", G["nll"]), ("L_int", L), ("JEPA@500", J[..., its.index(500)]), ("JEPA@1500", J[..., its.index(1500)]), ("JEPA@5000", J[..., its.index(5000)]))}
    low["TV_min_in_plane"] = dict(tv=float(tv.min()), argmin=[float(v) for v in argmin_xy(G, tv)])
    rho = {name: float(spearmanr(V.ravel(), tv.ravel())[0]) for name, V in (("NLL", G["nll"]), ("L_int", L), ("JEPA@500", J[..., its.index(500)]), ("JEPA@5000", J[..., its.index(5000)]))}
    rhoL = {f"JEPA@{it}": float(spearmanr(J[..., its.index(it)].ravel(), L.ravel())[0]) for it in (250, 500, 1000, 1500, 5000)}
    res = dict(L_int_at_checkpoints=out, low_regions=low, spearman_with_TV=rho, spearman_with_L_int=rhoL)
    (GD / "intrinsic_summary.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    G, C, L, J, lev = data(); numbers(G, C, L, J); fig_landscapes(G, C, L, J, lev); fig_comparison(G, C, L, J); animate(G, C, L, J, lev)
