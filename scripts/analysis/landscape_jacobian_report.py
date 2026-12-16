"""Figures for the Jacobian analysis (scripts/jax_jacobian.py). Directional stage first (j1-j5), dense stage (k*) when
available. Quantities per unit-norm parameter direction v (gauge-reduced logits):
  obs   = v^T F_obs v    (2 x KL rate of the observation predictions along the sequence)
  alpha = v^T F_alpha v  (filtered latent, the student side of the JEPA loss), pi = predictive latent
  T     = v^T F_T v      (occupancy-weighted change of the transition rows themselves)
  dyn   = |J_dyn v|^2    (occupancy-weighted change of the soft-projected cell dynamics), dTV = directional derivative of soft TV
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LAND = ROOT / "results/diagnostics/jepa_landscape_l23"; JD = LAND / "jacobian"; FIG = LAND / "figures" / "jacobian"
RUNC = {"nll": "#257de0", "jepa": "#00b894"}; INK, INK2 = "#191919", "#666666"
SIG = {"g_nll": ("-grad NLL", "#257de0", -1), "g_lat": ("-grad latent", "#00b894", -1), "g_jepa": ("-grad JEPA", INK, -1),
       "adam": ("Adam update", "#f47230", 1), "step_next": ("actual step", "#8e44ad", 1)}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "legend.fontsize": 6.5, "legend.frameon": False, "axes.grid": True,
                     "grid.color": "#eeeeee", "axes.edgecolor": INK2})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / f"{name}.png", dpi=115); plt.close(fig); print("wrote", name)


def shade(ax):
    ax.axvspan(150, 500, color="#f2c94c", alpha=.18, lw=0); ax.set_xscale("symlog", linthresh=10); ax.set_xlabel("iteration")


def load():
    D = {}
    for r in ("nll", "jepa"):
        f = JD / f"direct_{r}.json"
        if f.exists():
            D[r] = json.loads(f.read_text())["rows"]
    return D


def q(row, g, name):
    """Diagonal Gram entry (unit direction)."""
    if name not in row["names"]:
        return np.nan
    i = row["names"].index(name); return row["grams"][g][i][i]


def series(rows, g, name):
    return np.array([r["iteration"] for r in rows]), np.array([q(r, g, name) for r in rows])


def mcos(row, g, a, b):
    if a not in row["names"] or b not in row["names"]:
        return np.nan
    i, j = row["names"].index(a), row["names"].index(b); G = np.asarray(row["grams"][g]) if g != "euclid" else np.asarray(row["euclid"])
    s = SIG.get(a, ("", "", 1))[2] * SIG.get(b, ("", "", 1))[2]
    return s * G[i, j] / np.sqrt(G[i, i] * G[j, j])


# ------------------------------------------------------------------ j1 visibility of each learning signal
def fig_visibility(D):
    panels = [("obs", "T", "observation visibility / transition change\n(v'F_obs v / v'F_T v)"),
              ("alpha", "T", "filtered-latent visibility / transition change\n(v'F_alpha v / v'F_T v)"),
              ("obs", "pi", "fraction of predictive-latent change visible\nin observations (v'F_obs v / v'F_pi v)"),
              ("obs_inst", "obs", "instantaneous / sequence observation visibility\n(filter state frozen vs propagated)"),
              ("dyn", "T", "soft-projected dynamics change / transition change\n(|J_dyn v|^2 / v'F_T v)")]
    fig, axs = plt.subplots(2, len(panels), figsize=(4.4 * len(panels), 8), layout="constrained")
    for row, r in enumerate(("nll", "jepa")):
        if r not in D:
            continue
        for ax, (num, den, ttl) in zip(axs[row], panels):
            for nm, (lab, col, _) in SIG.items():
                it, a = series(D[r], num, nm); _, b = series(D[r], den, nm)
                ax.plot(it, a / b, "-", color=col, lw=1.4, label=lab)
            for nm, col, ls in (("div_pc1", INK2, ":"), ("H_nll_neg1", "#d63384", "--")):
                it, a = series(D[r], num, nm); _, b = series(D[r], den, nm); ax.plot(it, a / b, ls, color=col, lw=1, label=nm)
            ax.set_yscale("log"); shade(ax); ax.set_title(f"{r.upper()} run: {ttl}", fontsize=7.5)
        axs[row, 0].legend()
    fig.suptitle("What each learning signal changes, per unit parameter change (all checkpoints, exact JVPs)", fontsize=10)
    save(fig, "j1_visibility")


# ------------------------------------------------------------------ j2 alignment in different metrics
def fig_alignment(D):
    pairs = [("g_nll", "g_lat"), ("g_jepa", "g_lat"), ("adam", "step_next"), ("g_nll", "step_next"), ("g_lat", "step_next")]
    metrics = [("euclid", "parameter space"), ("obs", "observation-Fisher metric"), ("alpha", "filtered-latent Fisher metric"),
               ("T", "transition metric"), ("dyn", "soft-projected dynamics metric")]
    fig, axs = plt.subplots(2, len(metrics), figsize=(4.4 * len(metrics), 8), layout="constrained")
    cols = ["#d63384", INK, "#f47230", "#257de0", "#00b894"]
    for row, r in enumerate(("nll", "jepa")):
        if r not in D:
            continue
        its = [x["iteration"] for x in D[r]]
        for ax, (g, lab) in zip(axs[row], metrics):
            for (a, b), c in zip(pairs, cols):
                ax.plot(its, [mcos(x, g, a, b) for x in D[r]], color=c, lw=1.3, label=f"{SIG[a][0]} vs {SIG[b][0]}")
            ax.axhline(0, color=INK2, lw=.6); ax.set_ylim(-1.05, 1.05); shade(ax); ax.set_title(f"{r.upper()} run: cosine in {lab}")
        axs[row, 0].legend()
    fig.suptitle("Alignment of learning signals depends on the metric: parameters, observations, latents, transitions, physical dynamics", fontsize=10)
    save(fig, "j2_alignment")


# ------------------------------------------------------------------ j3 effect on the physical dynamics
def fig_dynamics(D):
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), layout="constrained")
    for r, ls in (("nll", "-"), ("jepa", "--")):
        if r not in D:
            continue
        its = [x["iteration"] for x in D[r]]
        for nm, (lab, col, sgn) in SIG.items():
            d = [x["dsoftTV"][x["names"].index(nm)] * sgn * -1 if nm in x["names"] else np.nan for x in D[r]]
            axs[0].plot(its, d, ls, color=col, lw=1.3, label=f"{r.upper()}: {lab}")
        for nm, col in (("g_nll", "#257de0"), ("g_lat", "#00b894")):
            it, a = series(D[r], "alpha", nm); _, b = series(D[r], "obs", nm)
            axs[1].plot(it, a / b, ls, color=col, lw=1.4, label=f"{r.upper()}: {SIG[nm][0]}")
            it, dn = series(D[r], "dyn", nm); _, o = series(D[r], "obs", nm)
            axs[2].plot(it, dn / o, ls, color=col, lw=1.4, label=f"{r.upper()}: {SIG[nm][0]}")
    axs[0].set_yscale("symlog", linthresh=1e-4); axs[0].axhline(0, color=INK2, lw=.6)
    axs[0].set_title("soft-TV improvement rate along each unit direction (>0 = closer to true dynamics)")
    axs[1].set_yscale("log"); axs[1].set_title("latent change per unit observation change (v'F_alpha v / v'F_obs v)")
    axs[2].set_yscale("log"); axs[2].set_title("physical-dynamics change per unit observation change (|J_dyn v|^2 / v'F_obs v)")
    for ax in axs:
        shade(ax); ax.legend(fontsize=5.5)
    save(fig, "j3_dynamics")


# ------------------------------------------------------------------ j4 first order vs actual
def fig_first_order(D):
    keys = [("kl_obs", "pred_obs", "observation KL"), ("kl_alpha", "pred_alpha", "filtered-latent KL"), ("kl_pi", "pred_pi", "predictive-latent KL"),
            ("dTV_actual", "dTV_pred", "soft TV change"), ("nll_actual", "nll_pred", "training NLL change")]
    fig, axs = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 4.4), layout="constrained")
    for r in ("nll", "jepa"):
        if r not in D:
            continue
        rows = [x for x in D[r] if "step_actual" in x]; its = [x["iteration"] for x in rows]
        for ax, (ka, kp, lab) in zip(axs, keys):
            ax.plot(its, [x["step_actual"][ka] for x in rows], "-o", ms=2.5, color=RUNC[r], label=f"{r.upper()} actual")
            ax.plot(its, [x["step_actual"][kp] for x in rows], ":", color=RUNC[r], lw=1.5, label=f"{r.upper()} first/second order")
            ax.set_title(lab); shade(ax)
            ax.set_yscale("symlog", linthresh=1e-6)
    axs[0].legend()
    fig.suptitle("Actual change between consecutive checkpoints vs the local (JVP) prediction: KLs use 1/2 v'Fv, TV and NLL use the gradient", fontsize=10)
    save(fig, "j4_first_order_vs_actual")


def main():
    D = load()
    if D:
        fig_visibility(D); fig_alignment(D); fig_dynamics(D); fig_first_order(D)


if __name__ == "__main__":
    main()
