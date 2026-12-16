"""Primary Jacobian figure: NLL and JEPA trajectories in a shared functional space (training observation NLL vs
soft-projected physical TV), with the local first-order descent directions at selected checkpoints. Existing results only.

Arrow = first-order change (dNLL, dTV) of one optimiser step at learning rate 0.01 (the training learning rate):
  gradient step -eta g_X:  dNLL = -eta g_NLL . g_X,  dTV = -eta |g_X| dTV/dv(g_X/|g_X|)
  Adam update u (already includes eta):  dNLL = g_NLL . u,  dTV = |u| dTV/dv(u/|u|)
All gradient inner products come from the exact JVP/VJP stage (jacobian/direct_{run}.json); training NLL from the
guidance evaluation of each checkpoint.
Within a checkpoint the three gradient arrows share one scale (so combined = NLL + latent exactly, as vectors). The
Adam step is orders of magnitude longer than eta * gradient, so it is drawn on its own scale with the factor printed.
Arrows are drawn in display space (log x), i.e. they show the direction the point would move on the plotted axes.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LAND = ROOT / "results/diagnostics/jepa_landscape_l23"; FIG = LAND / "figures" / "jacobian"
ETA = 0.01
OBJ = {"g_nll": ("NLL gradient", "#257de0"), "g_lat": ("latent gradient", "#00b894"),
       "g_jepa": ("combined (JEPA) gradient", "#191919"), "adam": ("actual Adam update (own scale)", "#e8590c")}
RUN = {"nll": ("NLL-trained run", "-", "o"), "jepa": ("JEPA-trained run", "--", "s")}
SEL = (0, 100, 250, 500, 1000, 2000, 5000)
LATE = (2000, 3000, 5000)
INK2 = "#888888"
plt.rcParams.update({"font.size": 8.5, "legend.frameon": False, "axes.grid": True, "grid.color": "#eeeeee", "axes.edgecolor": INK2})


def load():
    D = {}
    for r in RUN:
        rows = json.loads((LAND / "jacobian" / f"direct_{r}.json").read_text())["rows"]
        nll = {g["iteration"]: g["values"]["nll"] for g in json.loads((LAND / "evolution/guidance" / f"checkpoints_{r}.json").read_text())}
        out = []
        for x in rows:
            n = x["names"]; N = dict(zip(n, x["norms"])); E = np.asarray(x["euclid"]); i0 = n.index("g_nll")
            vec = {}
            for d in OBJ:
                j = n.index(d); dot = N["g_nll"] * N[d] * E[i0, j]; tv = x["dsoftTV"][j] * N[d]
                vec[d] = (-ETA * dot, -ETA * tv) if d.startswith("g_") else (dot, tv)
            out.append(dict(it=x["iteration"], nll=nll[x["iteration"]], tv=x["softTV"], vec=vec))
        D[r] = out
    return D


def to_axes(ax, x0, y0, dx, dy):
    """Displacement (dNLL, dTV) at (x0, y0) -> axes-fraction displacement on the log-x / linear-y axes."""
    xl, yl = ax.get_xlim(), ax.get_ylim()
    return dx / (x0 * np.log(10)) / np.log10(xl[1] / xl[0]), dy / (yl[1] - yl[0])  # first order, like the arrows


def arrows(ax, e, L):
    x0, y0 = e["nll"], e["tv"]
    disp = {d: np.array(to_axes(ax, x0, y0, *e["vec"][d])) for d in OBJ}
    g = max(np.hypot(*disp[d]) for d in ("g_nll", "g_lat", "g_jepa")); a = np.hypot(*disp["adam"])
    P = ax.transAxes.inverted().transform(ax.transData.transform((x0, y0)))
    for d in OBJ:
        s = L / (a if d == "adam" else g); v = disp[d] * s
        ax.annotate("", xy=P + v, xytext=P, xycoords="axes fraction", textcoords="axes fraction", zorder=5,
                    arrowprops=dict(arrowstyle="-|>", color=OBJ[d][1], lw=1.7 if d != "adam" else 1.3, mutation_scale=10,
                                    ls="--" if d == "adam" else "-", shrinkA=0, shrinkB=0))
    ax.annotate(str(e["it"]), P, xycoords="axes fraction", xytext=(6, 5), textcoords="offset points", fontsize=7.5,
                color="#333333", zorder=6, fontweight="bold")
    return a / g


def panel(ax, D, own, sel, lims, upto, only, L, title):
    ax.set_xscale("log"); ax.set_xlim(lims[0]); ax.set_ylim(lims[1])
    for r in RUN:
        rows = D[r][:upto] if upto else D[r]; lab, ls, mk = RUN[r]
        ax.plot([e["nll"] for e in rows], [e["tv"] for e in rows], ls, marker=mk, ms=3.5 if r == own else 2.5,
                color="#444444" if r == own else "#c8c8c8", lw=1.2 if r == own else .9, zorder=2 if r == own else 1,
                label=lab + ("" if r == own else " (for reference)"))
    rows = D[own][:upto] if upto else D[own]
    pick = [e for e in rows if (e["it"] in sel if only is None else e["it"] == only)]
    fac = [arrows(ax, e, L) for e in pick]
    ax.set_title(title, fontsize=9); ax.set_xlabel("training observation NLL (nats/step, log scale)")
    return fac


def draw(D, upto=None, only=None, L=0.10):
    fig, axs = plt.subplots(1, 3, figsize=(19, 6.6), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1, .8]))
    allx = [e["nll"] for r in D for e in D[r]]; ally = [e["tv"] for r in D for e in D[r]]
    full = ((min(allx) / 1.35, max(allx) * 1.35), (min(ally) - .05, max(ally) + .04))
    late = [e for e in D["jepa"] if e["it"] >= 1750]; lx = [e["nll"] for e in late]; ly = [e["tv"] for e in late]
    zoom = ((min(lx) / 1.06, max(lx) * 1.06), (min(ly) - .012, max(ly) + .008))
    fac = panel(axs[0], D, "nll", SEL, full, upto, only, L, "NLL-trained run (latent and combined gradients diagnostic: never applied)")
    fac += panel(axs[1], D, "jepa", SEL[:-1], full, upto, only if only is None or only < 2000 else -1, L, "JEPA-trained run (NLL + latent)")
    fac += panel(axs[2], D, "jepa", LATE, zoom, upto, only if only is None or only >= 2000 else -1, L * .9, "JEPA-trained run, late phase (zoom)")
    axs[1].indicate_inset_zoom(axs[2], edgecolor=INK2) if upto is None else None
    axs[0].set_ylabel("physical TV error (soft-projected transition TV to the true dynamics)")
    for d, (lab, c) in OBJ.items():
        axs[1].plot([], [], color=c, ls="--" if d == "adam" else "-", lw=1.7, label=lab)
    axs[1].legend(loc="upper left", fontsize=7.2)
    rng = f"{min(fac):.0e}-{max(fac):.0e}" if fac else "-"
    fig.suptitle("NLL and JEPA training in a shared functional space, with the local first-order effect of one step (lr 0.01) along each learning signal.\n"
                 "Gradient arrows share one scale per checkpoint (combined = NLL + latent exactly) and are comparable only within a checkpoint. "
                 f"The Adam arrow has its own scale: it is {rng} x longer than the gradient arrows shown.\nDown = closer to the true dynamics; left = lower NLL.",
                 fontsize=9)
    return fig


def main():
    D = load(); FIG.mkdir(parents=True, exist_ok=True)
    fig = draw(D); fig.savefig(FIG / "functional_space.png", dpi=130); plt.close(fig); print("wrote functional_space.png")
    frames = []
    for k, e in enumerate(D["nll"]):
        fig = draw(D, upto=k + 1, only=e["it"], L=0.12)
        fig.text(.995, .01, f"checkpoint {e['it']}", ha="right", fontsize=12)
        buf = io.BytesIO(); fig.savefig(buf, dpi=72, format="png"); plt.close(fig); buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
    frames += [frames[-1]] * 6
    frames[0].save(FIG / "functional_space.gif", save_all=True, append_images=frames[1:], duration=450, loop=0)
    print("wrote functional_space.gif")


if __name__ == "__main__":
    main()
