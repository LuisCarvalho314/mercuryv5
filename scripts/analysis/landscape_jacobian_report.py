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
    save(fig, "s1_visibility_all_directions")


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
    save(fig, "s2_alignment_by_metric")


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
    save(fig, "s3_dynamics_per_observation_change")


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
    save(fig, "s4_first_order_vs_actual")


# ================================================================== main figures
OBJ = {"g_nll": ("NLL", "#257de0"), "g_lat": ("latent", "#00b894"), "g_jepa": ("JEPA = NLL + latent", "#191919")}
RLS = {"nll": ("-", "NLL-trained run"), "jepa": ("--", "JEPA-trained run")}


def arr(rows, f):
    return np.array([f(x) for x in rows])


def idx(x, n):
    return x["names"].index(n)


def ratio(x, num, den, n):
    i = idx(x, n); return x["grams"][num][i][i] / x["grams"][den][i][i]


def improvement_unit(x, n):
    """Physical improvement rate (decrease of soft TV) per unit parameter change along -g (gradients) or v (updates)."""
    sgn = SIG[n][2]; return -sgn * x["dsoftTV"][idx(x, n)] * -1 if sgn == -1 else -x["dsoftTV"][idx(x, n)]


def improvement_scaled(x, n):
    """Same, multiplied by the gradient norm: first-order TV decrease of a unit-learning-rate gradient step."""
    return improvement_unit(x, n) * x["norms"][idx(x, n)]


def references(ax_n, ax_t, D):
    Gc = {r: json.loads((LAND / "evolution/guidance" / f"checkpoints_{r}.json").read_text()) for r in D}
    Pc = {r: json.loads((LAND / "evolution/guidance/projection" / f"checkpoints_{r}.json").read_text()) for r in D}
    for r in D:
        ls, lab = RLS[r]
        ax_n.plot([g["iteration"] for g in Gc[r]], [g["values"]["nll"] for g in Gc[r]], ls, color=INK, lw=1.3, label=lab)
        ax_t.plot([x["iteration"] for x in D[r]], [x["softTV"] for x in D[r]], ls, color="#d63384", lw=1.3, label=f"{lab}: soft TV")
        ax_t.plot([c["iteration"] for c in Pc[r]], [c["evaluation"]["canonical_tv"] for c in Pc[r]], ls, color="#f47230", lw=1.1, label=f"{lab}: canonical TV")
    ax_n.set_title("reference: training observation NLL (nats/step)", fontsize=8); ax_t.set_title("reference: physical TV (lower = better)", fontsize=8)
    for ax in (ax_n, ax_t):
        shade(ax); ax.legend(fontsize=6)


def layout(ncols, title):
    fig = plt.figure(figsize=(5.2 * ncols, 8.6), layout="constrained")
    gs = fig.add_gridspec(2, ncols, height_ratios=[2.1, 1])
    top = [fig.add_subplot(gs[0, i]) for i in range(ncols)]
    bot = [fig.add_subplot(gs[1, i]) for i in range(ncols)]
    fig.suptitle(title, fontsize=10.5); return fig, top, bot


def fig_main1(D):
    fig, top, bot = layout(3, "S5 | Sensitivity (time series): how visible are the NLL and latent gradients to observations and to latent predictions?")
    for r in D:
        ls, lab = RLS[r]
        for n in ("g_nll", "g_lat"):
            nm, col = OBJ[n]
            top[0].plot([x["iteration"] for x in D[r]], arr(D[r], lambda x: ratio(x, "obs", "T", n)), ls, color=col, lw=1.6, label=f"{nm} gradient, {lab}")
            top[1].plot([x["iteration"] for x in D[r]], arr(D[r], lambda x: ratio(x, "alpha", "T", n)), ls, color=col, lw=1.6, label=f"{nm} gradient, {lab}")
            top[2].plot([x["iteration"] for x in D[r]], arr(D[r], lambda x: ratio(x, "obs", "pi", n)), ls, color=col, lw=1.6, label=f"{nm} gradient, {lab}")
    top[0].set_title("observation visibility  v'F_obs v / v'F_T v\n(observation-prediction change per unit change of the visited transition rows)")
    top[1].set_title("latent visibility  v'F_alpha v / v'F_T v\n(filtered-latent change per unit transition change)")
    top[2].set_title("share of predictive-latent change visible in observations\nv'F_obs v / v'F_pi v (1 = fully visible)")
    for ax in top:
        ax.set_yscale("log"); shade(ax)
    top[0].legend(fontsize=6.5)
    references(bot[0], bot[1], D)
    bot[2].axis("off")
    bot[2].text(0, .95, "Sensitivity, not improvement: these ratios say how much a step along the\ngradient changes observation or latent predictions, not whether the change\nbrings the model closer to the true dynamics (figure 2).\n\nThe latent gradient of the NLL run is a diagnostic: the NLL run never trains on it.\nShaded: 150-500 divergence window.", va="top", fontsize=7.5, color=INK2)
    save(fig, "s5_visibility_timeseries")


def fig_main2(D):
    fig, top, bot = layout(3, "S6 | Improvement (time series): does a step along each gradient bring the model closer to the true physical dynamics?")
    for r in D:
        ls, lab = RLS[r]; its = [x["iteration"] for x in D[r]]
        for n in ("g_nll", "g_lat", "g_jepa"):
            nm, col = OBJ[n]
            top[0].plot(its, arr(D[r], lambda x: improvement_unit(x, n)), ls, color=col, lw=1.5, label=f"{nm}, {lab}")
            top[1].plot(its, arr(D[r], lambda x: improvement_scaled(x, n)), ls, color=col, lw=1.5, label=f"{nm}, {lab}")
        top[2].plot(its, arr(D[r], lambda x: improvement_unit(x, "adam") * x["norms"][idx(x, "adam")]), ls, color="#f47230", lw=1.5, label=f"Adam update (predicted), {lab}")
        rows = [x for x in D[r] if "step_actual" in x]
        top[2].plot([x["iteration"] for x in rows], [-x["step_actual"]["dTV_actual"] for x in rows], ls, color="#8e44ad", lw=1.2, marker="o", ms=2, label=f"actual step (measured), {lab}")
    top[0].set_title("per unit parameter change: -d(soft TV) along the unit direction -g\n(direction quality, independent of gradient size)")
    top[1].set_title("at gradient scale: -d(soft TV) for the step -g (unit learning rate)\n(JEPA curve = NLL curve + latent curve exactly)")
    top[2].set_title("what the optimiser actually applies: Adam update (first order)\nand measured TV decrease between checkpoints")
    for ax in top:
        ax.set_yscale("symlog", linthresh=1e-7 if ax is not top[0] else 1e-5); ax.axhline(0, color=INK2, lw=.7); shade(ax)
        ax.text(.01, .98, "above 0: TV decreases (improves)", transform=ax.transAxes, va="top", fontsize=6.5, color=INK2)
    top[0].legend(fontsize=6); top[2].legend(fontsize=6)
    references(bot[0], bot[1], D); bot[2].axis("off")
    bot[2].text(0, .95, "Improvement = first-order decrease of the soft-projected physical TV\n(alignment recomputed with the model; validated against the established evaluator).", va="top", fontsize=7.5, color=INK2)
    save(fig, "s6_tv_improvement_timeseries")


def fig_main3(D):
    fig, top, bot = layout(3, "S7 | Competition (time series): when do the NLL and latent gradients start to cancel?")
    for r in D:
        ls, lab = RLS[r]; its = [x["iteration"] for x in D[r]]
        top[0].plot(its, arr(D[r], lambda x: x["euclid"][idx(x, "g_nll")][idx(x, "g_lat")]), ls, color="#d63384", lw=1.6, label=lab)
        top[1].plot(its, arr(D[r], lambda x: x["norms"][idx(x, "g_lat")] / x["norms"][idx(x, "g_nll")]), ls, color="#00b894", lw=1.6, label=f"|g_latent| / |g_NLL|, {lab}")
        top[2].plot(its, arr(D[r], lambda x: x["norms"][idx(x, "g_jepa")] / (x["norms"][idx(x, "g_nll")] + x["norms"][idx(x, "g_lat")])), ls, color=INK, lw=1.6,
                    label=f"|g_JEPA| / (|g_NLL| + |g_latent|), {lab}")
        top[2].plot(its, arr(D[r], lambda x: x["norms"][idx(x, "g_nll")]), ls, color="#257de0", lw=1.1, label=f"|g_NLL|, {lab}")
    top[0].set_title("cosine(NLL gradient, latent gradient) in parameter space"); top[0].set_ylim(-1.05, 1.05); top[0].axhline(0, color=INK2, lw=.6)
    top[0].axhline(-1, color=INK2, lw=.6, ls=":")
    top[1].set_title("gradient magnitude ratio"); top[1].set_yscale("log"); top[1].axhline(1, color=INK2, lw=.6, ls=":")
    top[2].set_title("cancellation index (1 = no cancellation, 0 = complete)\nand NLL-gradient magnitude"); top[2].set_yscale("log")
    for ax in top:
        shade(ax); ax.legend(fontsize=6)
    jr = D.get("jepa")
    if jr:
        t9 = next((x["iteration"] for x in jr if x["euclid"][idx(x, "g_nll")][idx(x, "g_lat")] < -0.9), None)
        for ax in top:
            ax.axvline(t9, color="#d63384", lw=.8, ls="--")
        top[0].annotate(f"JEPA run: cos < -0.9 from {t9}", (t9, -0.9), xytext=(-150, 20), textcoords="offset points", fontsize=7, arrowprops=dict(arrowstyle="->", lw=.6))
    references(bot[0], bot[1], D); bot[2].axis("off")
    bot[2].text(0, .95, "At any stationary point of NLL + latent, g_latent = -g_NLL: cosine -1 and ratio 1 are\nthe signature of convergence of the sum, not by themselves a mechanism.\nIt is genuine cancellation when |g_JEPA| << |g_NLL| while |g_NLL| stays large.", va="top", fontsize=7.5, color=INK2)
    save(fig, "s7_competition_timeseries")


def fig_main4(D):
    from matplotlib.colors import SymLogNorm
    fig, axs = plt.subplots(2, 2, figsize=(14, 12), layout="constrained")
    cases = [("step_next", "actual step between checkpoints"), (None, "gradient of the training objective")]
    allv = [improvement_unit(x, n) for r in D for x in D[r] for n in ("step_next", "g_nll", "g_jepa") if n in x["names"]]
    lim = np.nanmax(np.abs(allv)); norm = SymLogNorm(linthresh=1e-5, vmin=-lim, vmax=lim)
    for row, r in enumerate(("nll", "jepa")):
        if r not in D:
            continue
        for col, (n0, ttl) in enumerate(cases):
            ax = axs[row, col]; n = n0 or ("g_nll" if r == "nll" else "g_jepa")
            rows = [x for x in D[r] if n in x["names"]]
            X = arr(rows, lambda x: ratio(x, "obs", "T", n)); Y = arr(rows, lambda x: ratio(x, "alpha", "T", n)); C = arr(rows, lambda x: improvement_unit(x, n))
            ax.plot(X, Y, RLS[r][0], color=INK2, lw=.8, zorder=1)
            sc = ax.scatter(X, Y, c=C, cmap="RdBu", norm=norm, s=46, edgecolor=INK, linewidth=.4, zorder=2)
            for x_, y_, x in zip(X, Y, rows):
                if x["iteration"] in (0, 100, 250, 500, 1000, 2000, 3000, 4750, 5000):
                    ax.annotate(str(x["iteration"]), (x_, y_), xytext=(4, 3), textcoords="offset points", fontsize=7)
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("observation visibility  v'F_obs v / v'F_T v"); ax.set_ylabel("latent visibility  v'F_alpha v / v'F_T v")
            lo = min(X.min(), Y.min()); hi = max(X.max(), Y.max()); ax.plot([lo, hi], [lo, hi], ":", color=INK2, lw=.6)
            ax.set_title(f"{RLS[r][1]}: {ttl}" + (f" ({OBJ[n][0]})" if n0 is None else ""))
    cb = fig.colorbar(sc, ax=axs, shrink=.6); cb.set_label("physical improvement rate: -d(soft TV) per unit step (blue = closer to true dynamics)")
    fig.suptitle("4 | Phase space of the update direction: observation visibility vs latent visibility, coloured by physical improvement", fontsize=10.5)
    save(fig, "f4_phase_space")


def main_figs(D):
    fig_main1(D); fig_main2(D); fig_main3(D)  # fig_main4 superseded by landscape_jacobian_phase.p1


def main():
    D = load()
    if D:
        main_figs(D); fig_visibility(D); fig_alignment(D); fig_dynamics(D); fig_first_order(D)


if __name__ == "__main__":
    main()
