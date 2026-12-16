"""Transverse-learning figures (scripts/jax_transverse.py).

trans1_timeseries.png  (full-dimensional, JEPA run at its own checkpoints; NLL-run checkpoints as a same-parameter
  control in thin lines): size of the parallel / orthogonal latent components (raw, frozen-Adam-preconditioned) and the
  latent share of the actual Adam update; alignment with the increment of the JEPA-NLL separation; observation / latent /
  transition sensitivity of l_perp relative to n; immediate TV alignment; emergence of the TV advantage.
trans2_plane.png  (projected geometry) fixed global-PCA TV landscape with projected n and l_perp (preconditioned) at
  selected checkpoints; arrow length = 60 x in-plane fraction of the unit vector.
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
CN, CP, CU, CS = "#257de0", "#e8590c", "#191919", "#8e44ad"     # NLL direction, orthogonal latent, actual/latent update, separation


def col(R, run, key, sub=None):
    xs, ys = [], []
    for x in R[run]:
        v = x.get(key) if sub is None else x.get(key, {}).get(sub)
        if v is not None:
            xs.append(x["iteration"]); ys.append(v)
    return np.array(xs), np.array(ys)


def ratio(R, run, a, b):
    it = np.array([x["iteration"] for x in R[run]]); return it, np.array([x[a] / x[b] for x in R[run]])


def fig_timeseries(R):
    tv = {r: {c["iteration"]: c["evaluation"]["soft_tv"] for c in json.loads((gp.LAND / "evolution/guidance/projection" / f"checkpoints_{r}.json").read_text())} for r in ("nll", "jepa")}
    fig, axs = plt.subplots(5, 1, figsize=(10.5, 15.5), sharex=True, layout="constrained")
    a = axs[0]
    for (num, den, lab, c, ls) in (("l_perp|norm", "n|norm", "raw |l_perp| / |n|", CP, "-"), ("l_par|norm", "n|norm", "raw |l_par| / |n|", CN, "-"),
                                   ("Pl_perp|norm", "Pn|norm", "preconditioned |P l_perp| / |P n|", CP, "--"), ("Pl_par|norm", "Pn|norm", "preconditioned |P l_par| / |P n|", CN, "--"),
                                   ("du_lat|norm", "u_run|norm", "latent share of actual Adam update |du_lat| / |u|", CU, ":")):
        a.plot(*ratio(R, "jepa", num, den), ls, color=c, lw=1.8, label=lab)
    a.set_yscale("log"); a.set_ylabel("relative size"); a.legend(fontsize=7, ncol=2); a.axhline(1, color="#999", lw=.6)
    a.set_title("(1) size of the latent signal relative to the NLL signal (JEPA run, at its own checkpoints)")
    a = axs[1]
    for k, lab, c, ls in (("Pn", "P n (NLL descent)", CN, "--"), ("l_perp", "raw l_perp", CP, "-"), ("Pl_perp", "P l_perp", CP, "--"),
                          ("du_lat", "latent contribution to the actual update", CU, ":"), ("u_run", "actual JEPA Adam update", CU, "-")):
        a.plot(*col(R, "jepa", "cos_dsep", k), ls, color=c, lw=1.8, label=lab)
    a.plot(*col(R, "nll", "cos_dsep", "Pl_perp"), "--", color=CP, lw=.8, alpha=.6, label="P l_perp at NLL-run checkpoints (control)")
    a.axhline(0, color="#999", lw=.6); a.set_ylabel("cosine with separation increment"); a.legend(fontsize=7, ncol=2)
    a.set_title("(2) alignment with the increment of the JEPA - NLL separation, ds_k = s_{k+1} - s_k")
    a = axs[2]
    for q, lab, ls in (("F_obs", "observation Fisher", "-"), ("F_alpha", "filtered-latent Fisher", "--"), ("F_T", "transition Fisher", ":")):
        it, r1 = ratio(R, "jepa", f"l_perp|{q}", f"n|{q}"); a.plot(it, r1, ls, color=CP, lw=1.8, label=f"raw l_perp / n: {lab}")
        it, r2 = ratio(R, "jepa", f"Pl_perp|{q}", f"Pn|{q}"); a.plot(it, r2, ls, color=CS, lw=1.2, label=f"P l_perp / P n: {lab}")
    a.set_yscale("log"); a.axhline(1, color="#999", lw=.6); a.set_ylabel("sensitivity per unit length, ratio"); a.legend(fontsize=7, ncol=2)
    a.set_title("(3) what the orthogonal latent direction changes, relative to the NLL direction (unit directions)")
    a = axs[3]
    for k, lab, c, ls in (("n", "n", CN, "-"), ("Pn", "P n", CN, "--"), ("l_perp", "raw l_perp", CP, "-"), ("Pl_perp", "P l_perp", CP, "--"),
                          ("du_lat", "latent contribution to the actual update", CU, ":"), ("u_run", "actual JEPA Adam update", CU, "-")):
        it = np.array([x["iteration"] for x in R["jepa"]]); a.plot(it, [x[f"{k}|cosTV"] for x in R["jepa"]], ls, color=c, lw=1.8, label=lab)
    a.axhline(0, color="#999", lw=.6); a.set_ylabel("cosine with -grad TV"); a.legend(fontsize=7, ncol=3)
    a.set_title("(4) immediate physical TV descent of each component")
    a = axs[4]; its = sorted(tv["jepa"]); a.plot(its, [tv["nll"][i] - tv["jepa"][i] for i in its], "-o", ms=3, color=CU, lw=1.8)
    a.axhline(0, color="#999", lw=.6); a.set_ylabel("TV(NLL run) - TV(JEPA run)"); a.set_title("(5) emergence of the physical advantage")
    for a in axs:
        a.axvspan(150, 1000, color="#f2c94c", alpha=.18, lw=0); a.set_xscale("symlog", linthresh=10)
    axs[-1].set_xlabel("iteration")
    fig.suptitle("Transverse learning, full-dimensional (no projection). l = -grad latent, n = -grad NLL at the same parameters;\n"
                 "P = frozen Adam preconditioner of the checkpoint. Shaded: 150-1000.", fontsize=10)
    fig.savefig(FIG / "trans1_timeseries.png", dpi=115); plt.close(fig); print("wrote trans1_timeseries")


def fig_plane(R):
    G = gp.load(); S = json.loads(str(G["summary"])); meta = [str(m) for m in G["meta"]]
    fig, (ax, at) = plt.subplots(1, 2, figsize=(17, 8.6), layout="constrained", gridspec_kw=dict(width_ratios=[1.35, 1]))
    gp.surface(ax, G, G["tv"], gp.levels(G)["tv"], "viridis"); gp.overlay(ax, G, perturbations=False)
    sel = {"jepa": (150, 250, 500, 750, 1000, 1500), "nll": (500, 1000)}
    rows = []
    for run, its in sel.items():
        byit = {x["iteration"]: x for x in R[run]}
        for it in its:
            x = byit[it]; p = G["xy"][meta.index(f"{run}|ckpt|{it}")]
            for k, c in (("Pn", CN), ("Pl_perp", CP)):
                d = np.array(x["proj"][k]); ax.annotate("", xy=p + 60 * d, xytext=p, arrowprops=dict(arrowstyle="-|>", color=c, lw=2.0), zorder=9)
            rows.append((run, it, x["n|inplane"], x["Pn|inplane"], x["l_perp|inplane"], x["Pl_perp|inplane"], x["du_lat|inplane"], x.get("dsep_inplane", np.nan)))
    ax.plot([], [], color=CN, lw=2, label="projected P n (NLL descent, preconditioned)"); ax.plot([], [], color=CP, lw=2, label="projected P l_perp (orthogonal latent)")
    ax.legend(loc="upper left", fontsize=7); gp.axis_labels(ax, S)
    ax.set_title("projected geometry: physical TV on the fixed global plane; arrow length = 60 x in-plane fraction of a unit vector")
    at.axis("off"); hdr = ("run", "iter", "n", "P n", "l_perp", "P l_perp", "du_lat", "ds")
    tab = at.table(cellText=[[r, str(i)] + [f"{v:.0%}" for v in vals] for r, i, *vals in rows], colLabels=hdr, loc="upper center", cellLoc="center")
    tab.auto_set_font_size(False); tab.set_fontsize(9); tab.scale(1, 1.5)
    at.set_title("share of each full-dimensional direction lying in the plane\n(|B v| / |v|; ds = separation increment to the next checkpoint)", fontsize=9)
    fig.suptitle("Orthogonal latent signal on the fixed global joint-PCA physical-TV landscape (same basis, origin, limits)", fontsize=10)
    fig.savefig(FIG / "trans2_plane.png", dpi=115); plt.close(fig); print("wrote trans2_plane")


if __name__ == "__main__":
    R = json.loads((GD / "transverse.json").read_text()); fig_timeseries(R); fig_plane(R)
