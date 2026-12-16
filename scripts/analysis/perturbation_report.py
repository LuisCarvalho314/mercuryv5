"""Figures for the two-stage perturbation study (scripts/jax_perturbation.py).

pert1_landscapes_it{I}: per checkpoint iteration, NLL- and JEPA-trained checkpoints (rows); exact change of observation NLL,
  JEPA loss (NLL + latent KL, teacher frozen at the checkpoint) and soft-projected physical TV (columns) on the checkpoint's
  joint-PCA plane, with the projected descent field (-gradient), the projected perturbation cloud and 100-step NLL / JEPA
  traces from the checkpoint.
pert2_cloud: change of NLL vs change of TV (and of latent KL) for every perturbation.
pert3_recovery: stage 2, soft TV and NLL relative to the unperturbed reference while optimisation resumes under NLL or JEPA.
pert4_endpoints: stage 2 endpoints: NLL, TV and parameter distance to the reference endpoint.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LAND = ROOT / "results/diagnostics/jepa_landscape_l23"; D = LAND / "perturbation"; FIG = LAND / "figures" / "perturbation"
RUNS = {"nll": "NLL-trained", "jepa": "JEPA-trained"}; ITS = (500, 1500, 5000)
FAM = {"random": ("random", "#9a9a9a"), "nll_descent": ("-grad NLL", "#257de0"), "lat_descent": ("-grad latent", "#00b894"),
       "tv_helpful": ("-grad TV (helpful)", "#7048e8"), "tv_harmful": ("+grad TV (harmful)", "#e03131"),
       "flat_lat": ("NLL-flat, -grad latent", "#00b894"), "flat_tv_helpful": ("NLL-flat, helpful", "#7048e8"),
       "flat_tv_harmful": ("NLL-flat, harmful", "#e03131")}
OBJ = {"nll": ("resumed under NLL", "#257de0"), "jepa": ("resumed under JEPA", "#00b894")}
S2C = {"reference": "#191919", "random_r10_a": "#bdbdbd", "random_r10_b": "#9a9a9a", "random_r30": "#666666",
       "obsflat_latsensitive": "#00b894", "obsflat_tv_harmful": "#f08c00", "obsflat_tv_helpful": "#7048e8",
       "tv_harmful": "#e03131", "tv_helpful": "#1c7ed6"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "legend.frameon": False, "legend.fontsize": 6.5})


def fam(p):
    n = p.split("|")[0]; return "random" if n.startswith("random") else n


def ld(run, it, s):
    f = D / run / f"it={it}" / f"{s}.npz"
    return dict(np.load(f)) if f.exists() else None


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / f"{name}.png", dpi=120); plt.close(fig); print("wrote", name)


def fig_landscapes(it):
    S = {r: ld(r, it, "s1") for r in RUNS}
    if not all(S.values()):
        return
    surf = [(0, "observation NLL"), (None, "JEPA loss (NLL + latent KL, teacher frozen)"), (2, "physical TV (soft projection)")]
    fig, axs = plt.subplots(2, 3, figsize=(16.5, 10.5), layout="constrained")
    for i, r in enumerate(RUNS):
        s = S[r]; g = s["grid"]; c = len(g) // 2; Gv = s["grid_vals"]; Gp = s["grid_gproj"]
        for j, (k, title) in enumerate(surf):
            ax = axs[i, j]
            V = Gv[..., 0] + Gv[..., 1] if k is None else Gv[..., k]; Gk = Gp[..., 0, :] + Gp[..., 1, :] if k is None else Gp[..., k, :]
            dV = V - V[c, c]; m = np.abs(dV).max()
            ax.contourf(g, g, dV.T, levels=21, cmap="RdBu_r", norm=TwoSlopeNorm(0, -m, m))
            ax.contour(g, g, dV.T, levels=11, colors="k", linewidths=.3, alpha=.45)
            sl = slice(None, None, 2)
            ax.quiver(g[sl], g[sl], -Gk[sl, sl, 0].T, -Gk[sl, sl, 1].T, color="#333333", alpha=.55, width=.0025, angles="xy")
            for p, (x, y) in zip(s["pts"], s["pts_xy"]):
                f_ = fam(str(p)); hollow = f_.startswith("flat")
                ax.scatter(x, y, s=10 + 4 * float(str(p).split("|")[1]) ** .8, facecolor="none" if hollow else FAM[f_][1],
                           edgecolor=FAM[f_][1], lw=1, zorder=4, label=FAM[f_][0] if str(p).endswith("|30") and not str(p).startswith(("random1", "random2", "random3", "random4", "random5", "random6", "random7", "random8", "random9")) else None)
            for kk, col in (("nll", "#257de0"), ("jepa", "#00b894")):
                xy = s[f"trace_{kk}_xy"]; ax.plot(xy[:, 0], xy[:, 1], "-", color=col, lw=2.2, zorder=5, label=f"100-step {kk.upper()} trace" if j == 0 else None)
                ax.plot(*xy[-1], ">", color=col, ms=6, zorder=6)
            ax.plot(0, 0, "x", color="k", ms=8, mew=2, zorder=7); ax.set_aspect("equal")
            ax.set_title(f"{RUNS[r]} checkpoint: {title}\nrange of change {dV.min():+.3g} .. {dV.max():+.3g}")
            if j == 0:
                ax.set_ylabel(f"PC2 ({s['evr'][1]:.0%} of cloud variance)")
            ax.set_xlabel(f"PC1 ({s['evr'][0]:.0%})")
    axs[0, 0].legend(loc="lower left", ncol=2, fontsize=5.8)
    fig.suptitle(f"Stage 1, iteration {it}: exact surfaces on each checkpoint's joint-PCA plane of its perturbation cloud and local traces "
                 f"(blue = lower, red = higher than at the checkpoint, black x).\nArrows: projected descent direction (-gradient) of the surface shown. "
                 f"Markers: perturbations (size = radius 1/3/10/30, hollow = first-order NLL-flat); only their projections are shown.", fontsize=9)
    save(fig, f"pert1_landscapes_it{it}")


def fig_cloud():
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.6), layout="constrained")
    for i, r in enumerate(RUNS):
        for j, it in enumerate(ITS):
            s = ld(r, it, "s1"); ax = axs[i, j]
            if s is None:
                continue
            d = s["vals"] - s["v0"]
            for p, x in zip(s["pts"], d):
                f_ = fam(str(p)); rad = float(str(p).split("|")[1])
                ax.scatter(x[0], x[2], s=8 + 3 * rad ** .9, facecolor="none" if f_.startswith("flat") else FAM[f_][1], edgecolor=FAM[f_][1], lw=1,
                           label=FAM[f_][0] if rad == 30 and (f_ != "random" or str(p).startswith("random0|")) else None)
            ax.axhline(0, color="#999", lw=.6); ax.axvline(0, color="#999", lw=.6)
            ax.set_xscale("symlog", linthresh=1e-3); ax.set_yscale("symlog", linthresh=1e-3)
            ax.set_title(f"{RUNS[r]}, iteration {it}"); ax.set_xlabel("change of observation NLL"); ax.set_ylabel("change of physical TV")
    axs[0, 0].legend(fontsize=6, ncol=2)
    fig.suptitle("Stage 1: what each perturbation does to the observations (x) and to the physical dynamics (y). Marker size = radius (1, 3, 10, 30); "
                 "hollow = first-order NLL-flat.\nUpper-left quadrant: NLL improves while physics worsens; points near x = 0: invisible to the NLL.", fontsize=9)
    save(fig, "pert2_cloud")


def fig_recovery():
    fig, axs = plt.subplots(6, 4, figsize=(17, 20), layout="constrained")
    for b, (r, it) in enumerate([(r, it) for r in RUNS for it in ITS]):
        s = ld(r, it, "s2")
        if s is None:
            continue
        lab = [str(x) for x in s["labels"]]; st = s["steps"]
        for j, kind in enumerate(("nll", "jepa")):
            V = s[f"{kind}_vals"]
            for q, (k, ttl) in enumerate(((2, "physical TV"), (0, "observation NLL"))):
                ax = axs[b, 2 * q + j]
                for n, l in enumerate(lab):
                    ax.plot(st, V[n, :, k] - V[0, :, k], color=S2C.get(l, "#cccccc"), lw=2.2 if l == "reference" else 1.3, label=l)
                ax.axhline(0, color="#999", lw=.6); ax.set_yscale("symlog", linthresh=1e-4)
                ax.set_title(f"{RUNS[r]} @ {it}: {ttl} minus reference, {OBJ[kind][0]}", fontsize=7.5)
                if b == 5:
                    ax.set_xlabel("steps after the perturbation")
    axs[0, 0].legend(fontsize=6)
    fig.suptitle("Stage 2: recovery from selected perturbations when optimisation resumes (exact training step, checkpoint Adam state and EMA teacher). "
                 "Curves show the gap to the unperturbed reference resumed under the same objective.", fontsize=9.5)
    save(fig, "pert3_recovery")


def fig_endpoints():
    fig, axs = plt.subplots(2, 3, figsize=(16, 8.8), layout="constrained")
    for i, r in enumerate(RUNS):
        for j, it in enumerate(ITS):
            s = ld(r, it, "s2"); ax = axs[i, j]
            if s is None:
                continue
            lab = [str(x) for x in s["labels"]]
            for kind, mk in (("nll", "o"), ("jepa", "s")):
                V = s[f"{kind}_vals"]; e = V[:, -1]; st = V[:, 0]
                for n, l in enumerate(lab):
                    an = ax.annotate("", xy=(e[n, 0], e[n, 2]), xytext=(st[n, 0], st[n, 2]),
                                     arrowprops=dict(arrowstyle="-|>", color=S2C.get(l, "#cccccc"), lw=.8, alpha=.6, ls="-" if kind == "nll" else "--"))
                    an.arrow_patch.set_clip_path(ax.patch)                     # starts often lie outside the endpoint-scaled panel
                    ax.scatter(e[n, 0], e[n, 2], marker=mk, s=40, color=S2C.get(l, "#cccccc"), edgecolor="k", lw=.5, zorder=4,
                               label=l if kind == "nll" else None)
                disp_tv = e[1:, 2].std(); disp_nll = e[1:, 0].std()
                ax.text(.02, .98 - .06 * (kind == "jepa"), f"{OBJ[kind][0]} ({'circles, solid' if kind == 'nll' else 'squares, dashed'}): "
                        f"endpoint spread TV {disp_tv:.4f}, NLL {disp_nll:.4f}", transform=ax.transAxes, va="top", fontsize=6.3)
            ax.set_xlabel("observation NLL"); ax.set_ylabel("physical TV"); ax.set_title(f"{RUNS[r]} checkpoint, iteration {it}")
    axs[0, 0].legend(fontsize=6, loc="lower right")
    fig.suptitle("Stage 2 endpoints: start (arrow tail) -> endpoint after resuming under NLL (circles) or JEPA (squares). "
                 "Spread = standard deviation over the perturbed starts. Panels are scaled to the endpoints; arrows are clipped (starts often lie outside).", fontsize=9.5)
    save(fig, "pert4_endpoints")


def main():
    for it in ITS:
        fig_landscapes(it)
    fig_cloud(); fig_recovery(); fig_endpoints(); fig_joint(); fig_joint(with_s2=True)



# ================================================================== joint plane (both checkpoints, shared basis and levels)
JD = D / "joint"
MODEL = {"nll": ("NLL-trained checkpoint", "o"), "jepa": ("JEPA-trained checkpoint", "s")}


def joint_levels(J):
    """Common contour levels per quantity across all iterations (absolute values)."""
    lev = {}
    for k, idx in (("nll", 0), ("jepa", None), ("tv", 3)):
        allv = np.concatenate([(j["vals"][..., 0] + j["vals"][..., 2] if idx is None else j["vals"][..., idx]).ravel() for j in J.values()])
        lo, hi = np.quantile(allv, .0), np.quantile(allv, .98)
        lev[k] = np.geomspace(lo, hi, 26) if k != "tv" else np.linspace(lo, hi, 26)
    return lev


def fig_joint(with_s2=False):
    from matplotlib.colors import BoundaryNorm
    J = {it: dict(np.load(JD / f"it={it}.npz")) for it in ITS if (JD / f"it={it}.npz").exists()}
    if not J:
        return
    lev = joint_levels(J); cols = [("nll", 0, "observation NLL"), ("jepa", None, "JEPA loss (NLL + latent KL, JEPA-run teacher frozen)"),
                                   ("tv", 3, "physical TV (soft projection)")]
    fig, axs = plt.subplots(len(J), 3, figsize=(17, 5.6 * len(J)), layout="constrained", squeeze=False)
    for i, (it, j) in enumerate(J.items()):
        g = j["grid"]; xy = j["xy"]; grp = [str(x) for x in j["grp"]]; meta = [str(x) for x in j["meta"]]; cap = json.loads(str(j["capture"]))
        for c, (k, idx, title) in enumerate(cols):
            ax = axs[i, c]; V = j["vals"][..., 0] + j["vals"][..., 2] if idx is None else j["vals"][..., idx]
            cmap = "viridis" if k == "tv" else "magma_r"; norm = BoundaryNorm(lev[k], 256, extend="both")
            cf = ax.contourf(g, g, V.T, levels=lev[k], cmap=cmap, norm=norm, extend="both")
            ax.contour(g, g, V.T, levels=lev[k][::2], colors="w", linewidths=.35, alpha=.6)
            for m, (mlab, mk) in MODEL.items():
                sel = [n for n, gg in enumerate(grp) if gg == f"{m}:random"]
                ax.scatter(xy[sel, 0], xy[sel, 1], s=7, marker=mk, color="#d9d9d9", edgecolor="k", lw=.3, zorder=3)
                for n in [n for n, gg in enumerate(grp) if gg == f"{m}:directed"]:
                    f_ = meta[n].split("|")[0]
                    ax.scatter(*xy[n], s=24, marker=mk, facecolor="none" if f_.startswith("flat") else FAM[f_][1], edgecolor=FAM[f_][1], lw=1, zorder=4)
                for obj, col in (("nll", "#257de0"), ("jepa", "#00b894")):
                    tr = [n for n, mm in enumerate(meta) if grp[n] == f"{m}:trace" and mm.startswith(f"trace_{obj}|")]
                    ax.plot(xy[tr, 0], xy[tr, 1], "-" if m == "nll" else "--", color=col, lw=2, zorder=5)
                tj = [n for n, gg in enumerate(grp) if gg == f"{m}:trajectory"]
                ax.plot(xy[tj, 0], xy[tj, 1], "-", color="w", lw=2.6, zorder=5); ax.plot(xy[tj, 0], xy[tj, 1], "-", color="k", lw=1.2, zorder=6)
                ax.annotate("", xy=xy[tj[-1]], xytext=xy[tj[-2]], arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2), zorder=6)
                cx, cy = j["ckpt_xy"][0 if m == "nll" else 1]
                ax.scatter(cx, cy, s=110, marker=mk, color="w", edgecolor="k", lw=1.8, zorder=8)
                if with_s2:
                    s2 = ld(m, it, "s2")
                    if s2 is not None and "nll_W" in s2:
                        Bm, mu = j["basis"], j["mu"]
                        for obj, col in (("nll", "#257de0"), ("jepa", "#00b894")):
                            W = s2[f"{obj}_W"].astype(float); W = W - W.mean(-1, keepdims=True)
                            P_ = W.reshape(W.shape[0], W.shape[1], -1) @ j["QB"] - mu @ Bm.T       # centred W = Q z exactly
                            for b in range(1, len(P_)):
                                p_ = P_[b]; ax.plot(p_[:, 0], p_[:, 1], ":", color=col, lw=1.1, zorder=7)
                                ax.plot(*p_[-1], ".", color=col, ms=5, zorder=7)
            ax.set_xlim(g[0], g[-1]); ax.set_ylim(g[0], g[-1]); ax.set_aspect("equal")
            if i == 0:
                ax.set_title(title)
            if c == 0:
                ax.set_ylabel(f"iteration {it}\naxis 2: leading balanced joint PC (orthogonal to axis 1)")
            ax.set_xlabel(f"axis 1: NLL -> JEPA checkpoint ({cap['constrained']:.0%} of balanced variance in plane; unconstrained top-2 PCs {cap['unconstrained']:.0%})", fontsize=6.8)
            if i == len(J) - 1:
                fig.colorbar(cf, ax=axs[:, c], orientation="horizontal", shrink=.7, pad=.01, label=title)
    h = [plt.Line2D([], [], marker="o", ls="none", color="w", mec="k", ms=9, label="NLL-trained checkpoint (circles: its perturbations)"),
         plt.Line2D([], [], marker="s", ls="none", color="w", mec="k", ms=9, label="JEPA-trained checkpoint (squares)"),
         plt.Line2D([], [], color="k", lw=1.2, label="neighbouring training checkpoints (arrow = direction of training)"),
         plt.Line2D([], [], color="#257de0", lw=2, label="100-step trace under NLL (solid: from NLL ckpt, dashed: from JEPA ckpt)"),
         plt.Line2D([], [], color="#00b894", lw=2, label="100-step trace under JEPA")]
    h += [plt.Line2D([], [], marker="o", ls="none", color=FAM[f][1], mfc="none" if f.startswith("flat") else FAM[f][1], label=FAM[f][0]) for f in FAM]
    if with_s2:
        h += [plt.Line2D([], [], ls=":", color="#257de0", label="stage 2: recovery under NLL"), plt.Line2D([], [], ls=":", color="#00b894", label="stage 2: recovery under JEPA")]
    fig.legend(handles=h, loc="outside lower center", ncol=4, fontsize=6.5)
    fig.suptitle("Both checkpoints on one shared plane per iteration: exact surfaces with common axis limits and contour levels "
                 "(absolute values, shared across iterations).\nPerturbations and traces are projections of off-plane points. TV: darker = closer to the true dynamics.", fontsize=9.5)
    save(fig, "pert5_joint_landscapes" + ("_recovery" if with_s2 else ""))



if __name__ == "__main__":
    main()
