"""Phase-space diagrams of the Jacobian / learning-signal measurements (primary figures; time series are supplementary in
landscape_jacobian_report.py). Uses only stored results:
  jacobian/direct_{run}.json                      exact JVP quadratic forms, gradients, soft-TV directional derivatives
  evolution/guidance/projection/checkpoints_*.json  stored Hessian Rayleigh quotients along the same directions
  jepa_mechanism_l23/runs/*/diagnostics.jsonl       training-time gradient diagnostics and held-out NLL (every 10 its)
Each diagram is drawn by a function of `upto` (number of checkpoints shown) so the animation is the same figure revealed
checkpoint by checkpoint with fixed axes.

Empirical trajectories: connected markers with arrows (line colour = training run, marker fill = colour variable).
Theoretical relations: black dash-dot lines / grey contours, labelled as such. Light dotted lines are visual guides only.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm, Normalize, SymLogNorm  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LAND = ROOT / "results/diagnostics/jepa_landscape_l23"; FIG = LAND / "figures" / "jacobian"
MECH = ROOT / "results/diagnostics/jepa_mechanism_l23/runs"
RUNS = {"nll": ("NLL-trained run", "#257de0", "o"), "jepa": ("JEPA-trained run", "#e8590c", "s")}
INK, INK2 = "#191919", "#777777"
KEY = (0, 100, 250, 500, 1000, 1500, 2000, 3000, 5000)
CURV = {"g_nll": "-g_nll", "g_lat": "-g_lat_evolving", "adam": "adam", "step_next": "step_next",
        "H_nll_neg1": "nll_neg1", "H_jepa_neg1": "jepa_neg1"}
TITLE = {"g_nll": "NLL gradient", "g_lat": "latent gradient", "adam": "actual Adam update (pre-step)",
         "step_next": "actual step to next checkpoint", "H_nll_neg1": "most negative H_NLL eigendirection",
         "H_jepa_neg1": "most negative H_JEPA eigendirection"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 6.5, "legend.frameon": False,
                     "axes.grid": True, "grid.color": "#eeeeee", "axes.edgecolor": INK2})


# ------------------------------------------------------------------ data
def load():
    D = {}
    for r in RUNS:
        rows = json.loads((LAND / "jacobian" / f"direct_{r}.json").read_text())["rows"]
        P = {c["iteration"]: c for c in json.loads((LAND / "evolution/guidance/projection" / f"checkpoints_{r}.json").read_text())}
        diag = [json.loads(line) for line in open(MECH / r / "seed=0" / "diagnostics.jsonl")]
        dg = {d["iteration"]: d for d in diag}
        out = []
        for x in rows:
            it = x["iteration"]; n = x["names"]; g = {k: np.asarray(v) for k, v in x["grams"].items()}
            e = dict(it=it, softTV=x["softTV"], heldout=dg[it]["heldout_student_nll_bits"], canonTV=P[it]["evaluation"]["canonical_tv"])
            for d in n:
                i = n.index(d)
                e[d] = dict(norm=x["norms"][i], dTV=x["dsoftTV"][i], **{k: float(m[i, i]) for k, m in g.items()})
                if d in CURV and CURV[d] in P[it]["curvature"]:
                    c = P[it]["curvature"][CURV[d]]; e[d].update(H_nll=c["nll"], H_lat=c["lat_evolving"])
            i, j = n.index("g_nll"), n.index("g_lat"); e["cos"] = x["euclid"][i][j]
            out.append(e)
        D[r] = dict(rows=out, diag=diag)
    return D


def improve(e, d):
    """First-order decrease of soft TV per unit step along the descent direction (-g for gradients, +v for updates)."""
    return e[d]["dTV"] if d.startswith("g_") else -e[d]["dTV"]


# ------------------------------------------------------------------ drawing helpers
def trajectory(ax, X, Y, C, its, run, cmap, norm, upto, label=True, ms=34, key=KEY):
    lab, col, mk = RUNS[run]; X, Y, C = np.asarray(X)[:upto], np.asarray(Y)[:upto], np.asarray(C)[:upto]
    ok = np.isfinite(X) & np.isfinite(Y)
    ax.plot(X[ok], Y[ok], "-", color=col, lw=1.1, alpha=.75, zorder=2, label=lab if label else None)
    idx = np.flatnonzero(ok)
    for a, b in zip(idx[:-1], idx[1:]):
        ax.annotate("", xy=(X[b], Y[b]), xytext=(X[a], Y[a]), zorder=3,
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=.9, mutation_scale=7, shrinkA=3.5, shrinkB=3.5))
    sc = ax.scatter(X[ok], Y[ok], c=C[ok], cmap=cmap, norm=norm, s=ms, marker=mk, edgecolor=col, linewidth=1.1, zorder=4)
    for k in idx:
        if its[k] in key or k == idx[-1]:
            ax.annotate(str(its[k]), (X[k], Y[k]), xytext=(5, 4 if run == "jepa" else -9), textcoords="offset points",
                        fontsize=6.5, color=col, zorder=5, fontweight="bold" if k == idx[-1] else None)
    return sc


def theory(ax, x, y, label, **kw):
    ax.plot(x, y, ls=(0, (6, 2, 1, 2)), color=INK, lw=1.0, label=label, zorder=1, **kw)


def guide(ax, x, y, label):
    ax.plot(x, y, ":", color=INK2, lw=.8, label=label, zorder=1)


def finish(fig, upto, D, name, frames):
    if frames is not None:
        its = [e["it"] for e in D["nll"]["rows"]]
        fig.text(.995, .005, f"checkpoint {its[min(upto, len(its)) - 1]}", ha="right", va="bottom", fontsize=11, color=INK)
        buf = io.BytesIO(); fig.savefig(buf, dpi=62, format="png"); plt.close(fig); buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE)); return
    FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / f"{name}.png", dpi=115); plt.close(fig); print("wrote", name)


def limits(axs, lims):
    if lims is None:
        return [(a.get_xlim(), a.get_ylim()) for a in axs]
    for a, (xl, yl) in zip(axs, lims):
        a.set_xlim(xl); a.set_ylim(yl)
    return lims


def its_of(D, r):
    return [e["it"] for e in D[r]["rows"]]


def col(D, r, f):
    return np.array([f(e) if _safe(f, e) else np.nan for e in D[r]["rows"]], float)


def _safe(f, e):
    try:
        f(e); return True
    except KeyError:
        return False


# ------------------------------------------------------------------ P1 visibility
def p1(D, upto=None, lims=None, frames=None):
    dirs = ["g_nll", "g_lat", "adam", "step_next", "H_nll_neg1", "H_jepa_neg1"]
    fig, axs = plt.subplots(2, 3, figsize=(15.5, 10), layout="constrained"); axs = axs.ravel()
    vmin = min(e["softTV"] for r in D for e in D[r]["rows"]); vmax = max(e["softTV"] for r in D for e in D[r]["rows"])
    norm = Normalize(vmin, vmax); cmap = "viridis"
    for ax, d in zip(axs, dirs):
        for r in D:
            X = col(D, r, lambda e: e[d]["obs"] / e[d]["T"]); Y = col(D, r, lambda e: e[d]["alpha"] / e[d]["T"])
            sc = trajectory(ax, X, Y, col(D, r, lambda e: e["softTV"]), its_of(D, r), r, cmap, norm, upto or len(X))
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(TITLE[d] + ("  (NLL run: diagnostic, not trained on)" if d == "g_lat" else ""))
        ax.set_xlabel("observation visibility  v'F_obs v / v'F_T v"); ax.set_ylabel("latent visibility  v'F_alpha v / v'F_T v")
    lims = limits(axs, lims)
    for ax, (xl, yl) in zip(axs, lims):
        lo, hi = min(xl[0], yl[0]), max(xl[1], yl[1]); guide(ax, [lo, hi], [lo, hi], "guide: equal visibility (no theoretical meaning)")
        ax.set_xlim(xl); ax.set_ylim(yl)
    axs[0].legend(loc="lower right")
    fig.colorbar(sc, ax=axs, shrink=.5, label="soft-projected physical TV of the checkpoint (lower = closer to true dynamics)")
    fig.suptitle("P1 | Sensitivity phase space: how much a unit step along each direction changes observation predictions (x) and filtered latents (y),\n"
                 "per unit change of the visited transition rows. Sensitivity, not improvement. No regime boundary exists in this plane; "
                 "separate panels per direction type.", fontsize=9.5)
    finish(fig, upto or 99, D, "p1_visibility_phase", frames); return lims


# ------------------------------------------------------------------ P2 competition
def cancel_index(r, c):
    return np.sqrt(np.maximum(1 + r ** 2 + 2 * r * c, 0)) / (1 + r)


def p2(D, upto=None, lims=None, frames=None):
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.8), layout="constrained")
    hv = [e["heldout"] for r in D for e in D[r]["rows"]]; norm = LogNorm(min(hv), max(hv)); cmap = "magma_r"
    rr = np.logspace(-1.5, 2.6, 300); cc = np.linspace(-1, 1, 300); R_, C_ = np.meshgrid(rr, cc); K = cancel_index(R_, C_)
    its_all = its_of(D, "nll"); n = upto or len(its_all); itmax = its_all[min(n, len(its_all)) - 1]
    for k, ax in enumerate(axs):
        cs = ax.contour(R_, C_, K, levels=[.02, .05, .1, .2, .4, .7, .9], colors="#bbbbbb", linewidths=.7, zorder=0)
        ax.clabel(cs, fontsize=5.5, fmt="%.2g")
        ax.plot([1], [-1], marker="*", ms=13, color=INK, zorder=6, ls="none", label="theory: exact cancellation |g_NLL+g_lat| = 0 (r = 1, cos = -1)")
        for r in D:
            if k == 0:
                X = col(D, r, lambda e: e["g_lat"]["norm"] / e["g_nll"]["norm"]); Y = col(D, r, lambda e: e["cos"])
                C = col(D, r, lambda e: e["heldout"]); its = its_of(D, r); m = n
            else:
                dg = [d for d in D[r]["diag"] if d["iteration"] <= itmax]
                pre = "adam_" if k == 2 else ""
                X = [d[f"{pre}latent_norm"] / d[f"{pre}nll_norm"] if k == 2 else d["grad_latent_over_nll"] for d in dg]
                Y = [d[f"{pre}cos_nll_latent"] for d in dg]; C = [d["heldout_student_nll_bits"] for d in dg]; its = [d["iteration"] for d in dg]; m = len(X)
            sc = trajectory(ax, X, Y, C, its, r, cmap, norm, m, ms=34 if k == 0 else 9, key=KEY if k == 0 else (250, 1000, 2000, 5000))
        ax.set_xscale("log"); ax.set_ylim(-1.07, 1.07); ax.axhline(0, color=INK2, lw=.5)
        ax.set_xlabel("magnitude ratio |latent| / |NLL|"); ax.set_ylabel("cosine(NLL, latent)")
    axs[0].set_title("raw gradients at the 28 analysed checkpoints per run\n(grey contours, theory: cancellation index |g_NLL + g_lat| / (|g_NLL| + |g_lat|))")
    axs[1].set_title("raw gradients, training-time log (every 10 iterations)\nindependent record; equals the left panel to 1e-16")
    axs[2].set_title("Adam update from each gradient alone, same optimiser state\n(training-time log; not additive, contours do not apply)")
    lims = limits(axs, lims); axs[0].legend(loc="upper left", fontsize=6)
    fig.colorbar(sc, ax=axs, shrink=.8, label="held-out NLL (bits/step)")
    fig.suptitle("P2 | Objective competition: NLL-latent gradient cosine vs magnitude ratio. A point near the star is a stationary point of NLL + latent "
                 "with both components non-zero (genuine cancellation);\nthe star is a theoretical point, not an attractor shown by the data. "
                 "In the NLL-trained run the latent gradient is diagnostic (never applied).", fontsize=9.5)
    finish(fig, upto or 99, D, "p2_competition_phase", frames); return lims


# ------------------------------------------------------------------ P3 physical improvement
def p3(D, upto=None, lims=None, frames=None):
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.9), layout="constrained")
    itv = [e["it"] for e in D["nll"]["rows"]]; norm = LogNorm(10, max(itv)); cmap = "cividis"
    for r in D:
        C = [max(e["it"], 10) for e in D[r]["rows"]]; its = its_of(D, r)
        X = col(D, r, lambda e: improve(e, "g_nll")); Y = col(D, r, lambda e: improve(e, "g_lat"))
        sc = trajectory(axs[0], X, Y, C, its, r, cmap, norm, upto or len(X))
        X = col(D, r, lambda e: improve(e, "g_nll") * e["g_nll"]["norm"]); Y = col(D, r, lambda e: improve(e, "g_lat") * e["g_lat"]["norm"])
        trajectory(axs[1], X, Y, C, its, r, cmap, norm, upto or len(X))
        X = col(D, r, lambda e: improve(e, "adam") * e["adam"]["norm"])
        nxt = {e["it"]: e for e in D[r]["rows"]}; ks = list(nxt)
        Y = [-(nxt[ks[i + 1]]["softTV"] - nxt[ks[i]]["softTV"]) if i + 1 < len(ks) else np.nan for i in range(len(ks))]
        trajectory(axs[2], X, Y, C, its, r, cmap, norm, upto or len(X))
    for ax, lt in zip(axs, (1e-5, 1e-8, 1e-6)):
        ax.set_xscale("symlog", linthresh=lt); ax.set_yscale("symlog", linthresh=lt); ax.axhline(0, color=INK2, lw=.5); ax.axvline(0, color=INK2, lw=.5)
    axs[0].set_title("direction quality: -d(soft TV) per unit step along -g\n(quadrant I: both objectives' directions improve physics)")
    axs[1].set_title("contribution at gradient scale: -d(soft TV) for the step -g\n(the JEPA gradient's first-order effect is the sum x + y)")
    axs[2].set_title("what training applies: first-order TV decrease of the Adam update (x)\nvs measured TV decrease to the next checkpoint (y)")
    axs[0].set_xlabel("under NLL gradient"); axs[0].set_ylabel("under latent gradient")
    axs[1].set_xlabel("under NLL gradient"); axs[1].set_ylabel("under latent gradient")
    axs[2].set_xlabel("predicted (first order, one Adam step)"); axs[2].set_ylabel("measured over the checkpoint interval (many steps)")
    lims = limits(axs, lims)
    xl, yl = lims[1]; b = max(abs(xl[0]), abs(xl[1]), abs(yl[0]), abs(yl[1])); t = np.linspace(-b, b, 400)
    theory(axs[1], t, -t, "theory: x + y = 0, JEPA gradient leaves TV unchanged to first order\n(above: JEPA step improves TV; below: worsens)")
    axs[1].set_xlim(xl); axs[1].set_ylim(yl)
    axs[0].legend(loc="lower left"); axs[1].legend(loc="lower left", fontsize=6)
    axs[2].text(.02, .02, "x and y differ in step count: the interval spans many updates,\nso only signs and trends are comparable", transform=axs[2].transAxes, fontsize=6.5, color=INK2)
    fig.colorbar(sc, ax=axs, shrink=.8, label="training iteration")
    fig.suptitle("P3 | Physical improvement (not sensitivity): first-order change of the soft-projected TV to the true dynamics along each learning signal. "
                 "Positive = closer to the true dynamics.\nIn the NLL-trained run the latent gradient is diagnostic. Symmetric-log axes.", fontsize=9.5)
    finish(fig, upto or 99, D, "p3_tv_improvement_phase", frames); return lims


# ------------------------------------------------------------------ P4 Fisher vs residual curvature
def p4(D, upto=None, lims=None, frames=None):
    dirs = ["g_nll", "g_lat", "step_next", "H_nll_neg1", "H_jepa_neg1"]
    sides = [("observation (NLL Hessian)", lambda e, d: e[d]["obs"], lambda e, d: e[d]["H_nll"] - e[d]["obs"]),
             ("filtered latent (latent Hessian)", lambda e, d: e[d]["alpha"], lambda e, d: e[d]["H_lat"] - e[d]["alpha"]),
             ("JEPA total", lambda e, d: e[d]["obs"] + e[d]["alpha"], lambda e, d: e[d]["H_nll"] + e[d]["H_lat"] - e[d]["obs"] - e[d]["alpha"])]
    fig, axs = plt.subplots(3, 5, figsize=(21, 12.5), layout="constrained")
    vmin = min(e["softTV"] for r in D for e in D[r]["rows"]); vmax = max(e["softTV"] for r in D for e in D[r]["rows"]); norm = Normalize(vmin, vmax)
    for i, (sname, Ff, Rf) in enumerate(sides):
        for j, d in enumerate(dirs):
            ax = axs[i, j]
            for r in D:
                X = col(D, r, lambda e: Ff(e, d)); Y = col(D, r, lambda e: -Rf(e, d))
                sc = trajectory(ax, X, Y, col(D, r, lambda e: e["softTV"]), its_of(D, r), r, "viridis", norm, upto or len(X), ms=22)
            ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=1e-6)
            if i == 0:
                ax.set_title(TITLE[d])
            if j == 0:
                ax.set_ylabel(f"{sname}\n-R = -(H - F)   (> 0: residual removes curvature)")
            if i == 2:
                ax.set_xlabel("Fisher / Gauss-Newton curvature  v'Fv  (>= 0)")
    lims = limits(axs.ravel(), lims)
    for ax, (xl, yl) in zip(axs.ravel(), lims):
        t = np.logspace(np.log10(xl[0]), np.log10(xl[1]), 100)
        theory(ax, t, t, "theory: H = F + R = 0 (zero total curvature)")
        ax.fill_between(t, t, max(yl[1], t.max()), color="#d63384", alpha=.06, lw=0, zorder=0)
        ax.set_xlim(xl); ax.set_ylim(yl)
    axs[0, 0].legend(loc="lower right", fontsize=6)
    axs[0, 0].text(.03, .97, "shaded: negative total curvature", transform=axs[0, 0].transAxes, fontsize=6.5, color="#d63384", va="top")
    fig.colorbar(sc, ax=axs, shrink=.4, label="soft-projected physical TV of the checkpoint")
    fig.suptitle("P4 | Curvature decomposition along each direction: the stored Hessian Rayleigh quotient H = F + R, with F from exact JVPs (>= 0 by construction) and "
                 "R = H - F the nonlinear residual.\nAbove the dash-dot line the residual outweighs the Fisher term (negative curvature). Directions are unit vectors in "
                 "gauge-reduced logits; latent rows of the NLL-trained run are diagnostic.", fontsize=9.5)
    finish(fig, upto or 99, D, "p4_curvature_phase", frames); return lims


def animate(fn, D, name):
    lims = fn(D); frames = []; n = len(D["nll"]["rows"])
    for k in range(1, n + 1):
        fn(D, upto=k, lims=lims, frames=frames)
    frames += [frames[-1]] * 8
    frames[0].save(FIG / f"{name}.gif", save_all=True, append_images=frames[1:], duration=260, loop=0, optimize=True)
    print("wrote", name + ".gif")


def main():
    D = load()
    for fn, name in ((p1, "p1_visibility_phase"), (p2, "p2_competition_phase"), (p3, "p3_tv_improvement_phase"), (p4, "p4_curvature_phase")):
        animate(fn, D, name)


if __name__ == "__main__":
    main()
