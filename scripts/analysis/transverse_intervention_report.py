"""Figures for the transverse-latent intervention (scripts/jax_transverse_intervention.py, scripts/jax_transverse_eval.py).

tvi1_training.png  training curves of every arm (seed 0 thick, seeds 1-2 thin): observation NLL, canonical TV, soft TV,
  intrinsic latent consistency C, NLL-descent productivity cos(-grad NLL, -grad soft TV), and the per-step size of the
  applied latent component and of the Adam update (magnitude check).
tvi2_plane.png  seed-0 trajectories of all arms on the fixed global joint-PCA landscapes (physical TV, observation NLL)
  plus their off-plane distance (no refit).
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

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / "results/diagnostics/transverse_intervention_l23"; FIG = O / "figures"
MECH = ROOT / "results/diagnostics/jepa_mechanism_l23"
ARM = {"nll": ("NLL: n", "#257de0", "-"), "full": ("full JEPA: n + l", "#191919", "-"), "perp": ("transverse: n + l_perp", "#e8590c", "-"),
       "par": ("parallel: n + l_par", "#00b894", "-"), "perp2nll": ("transverse until 500, then NLL", "#8e44ad", "--"),
       "rand": ("control: n + |l_perp| x random orthogonal", "#999999", "-"), "rand2nll": ("control until 500, then NLL", "#999999", "--"),
       "iperp": ("inverse transverse: l + n_perp", "#c2255c", "-"), "ipar": ("inverse parallel: l + n_par", "#1098ad", "-"),
       "lat": ("latent only: l", "#f08c00", ":"),
       "sym": ("symmetric: n_perp + l_perp", "#5f3dc4", "-"), "symc": ("conflict-only symmetric", "#5f3dc4", "--"),
       "ofull": ("ORACLE full: n + l", "#191919", "-."), "operp": ("ORACLE transverse: n + l_perp", "#e8590c", "-."),
       "oiperp": ("ORACLE inverse transverse: l + n_perp", "#c2255c", "-."), "osym": ("ORACLE symmetric: n_perp + l_perp", "#5f3dc4", "-."),
       "olat": ("ORACLE latent only: l", "#f08c00", "-.")}
PAIRS = (("full", "ofull"), ("perp", "operp"), ("iperp", "oiperp"), ("sym", "osym"), ("lat", "olat"))


def hist(arm, seed):
    d = O / "runs" / arm / f"seed={seed}" / "history.jsonl"
    return [json.loads(l) for l in d.open()] if d.exists() else None


def fig_training(E, arms=None, name="tvi1_training", title=None):
    fig, axs = plt.subplots(2, 4, figsize=(21, 9.5), layout="constrained"); axs = axs.ravel()
    panels = (("nll", "observation NLL (nats/step)", True), ("canonical_tv", "canonical physical TV", False), ("soft_tv", "soft physical TV", False),
              ("self_kl", "intrinsic latent consistency C = KL(q || alpha)", False), ("nll_tv_cos", "NLL-descent productivity cos(-grad NLL, -grad soft TV)", False))
    for ax, (k, t, lg) in zip(axs, panels):
        for arm, (lab, c, ls) in ARM.items():
            if arms and arm not in arms:
                continue
            for seed in (0, 1, 2):
                rows = E.get(f"{arm}|{seed}")
                if rows:
                    ax.plot([r["iteration"] for r in rows], [r[k] for r in rows], ls, color=c, lw=2.0 if seed == 0 else .8, alpha=1 if seed == 0 else .55,
                            label=lab if seed == 0 else None)
        ax.set_title(t, fontsize=9); ax.set_xscale("symlog", linthresh=10); ax.axvspan(150, 1500, color="#f2c94c", alpha=.15, lw=0)
        if lg:
            ax.set_yscale("log")
    axs[0].legend(fontsize=7)
    for ax, (key, t) in zip(axs[5:7], (("rel", "applied latent component / |g_n| (seed 0, per step)"), ("adam_update", "|Adam update| per step (seed 0)"))):
        for arm, (lab, c, ls) in ARM.items():
            h = hist(arm, 0)
            if not h or (arms and arm not in arms):
                continue
            it = np.array([r["iteration"] for r in h])
            if key == "rel":
                comp = {"full": "g_l", "perp": "g_l_perp", "par": "g_l_par", "perp2nll": "g_l_perp", "rand": "g_l_perp", "rand2nll": "g_l_perp", "nll": None, "iperp": None, "ipar": None, "lat": None, "sym": None, "symc": None, "ofull": "g_l", "operp": "g_l_perp", "oiperp": None, "osym": None, "olat": None}[arm]
                if comp is None:
                    continue
                y = np.array([r[comp] / r["g_n"] * (r["mode"] != "nll") for r in h])
            else:
                y = np.array([r["adam_update"] for r in h])
            k = 10; ys = np.convolve(y, np.ones(k) / k, mode="same")
            ax.plot(it, ys, ls, color=c, lw=1.4, label=lab)
        ax.set_title(t, fontsize=9); ax.set_xscale("symlog", linthresh=10); ax.set_yscale("log"); ax.axvspan(150, 1500, color="#f2c94c", alpha=.15, lw=0)
    ax = axs[7]
    for arm, (lab, c, ls) in ARM.items():
        h = hist(arm, 0)
        if h and arm != "nll" and (not arms or arm in arms):
            it = np.array([r["iteration"] for r in h]); y = np.convolve([r["c"] for r in h], np.ones(10) / 10, mode="same")
            ax.plot(it, y, ls, color=c, lw=1.4, label=lab)
    ax.axhline(0, color="#999", lw=.6); ax.set_xscale("symlog", linthresh=10); ax.set_xlim(0, 5000); ax.set_ylim(-1.6, 1.0)
    ax.set_title("c = g_l . g_n / |g_n|^2 at the arm's own state (negative: latent opposes NLL)", fontsize=9)
    for ax in axs:
        ax.set_xlabel("iteration")
    fig.suptitle("Causal intervention on the latent gradient (level 23; identical init, sequence, lr, Adam, EMA teacher). "
                 "Seed 0 thick, seeds 1-2 thin; shaded 150-1500.", fontsize=10)
    if title:
        fig.suptitle(title, fontsize=10)
    FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / f"{name}.png", dpi=110); plt.close(fig); print("wrote", name)


PLANE_ARMS = ("nll", "full", "perp", "par", "perp2nll")


def fig_plane(E):
    G = gp.load(); S = json.loads(str(G["summary"])); g = G["grid"]
    fig, axs = plt.subplots(1, 3, figsize=(21, 7), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1, .8]))
    for ax, V, lev, cm, t in ((axs[0], G["tv"], gp.levels(G)["tv"], "viridis", "physical TV (soft)"),
                              (axs[1], G["nll"], gp.levels(G)["nll"], "magma_r", "observation NLL")):
        gp.surface(ax, G, V, lev, cm); gp.axis_labels(ax, S); ax.set_title(t + " on the fixed global plane; seed-0 arms projected")
        for arm, (lab, c, ls) in ARM.items():
            rows = E.get(f"{arm}|0")
            if not rows or arm not in PLANE_ARMS:
                continue
            xy = np.array([r["xy"] for r in rows]); ax.plot(xy[:, 0], xy[:, 1], ls, color=c, lw=2.2, label=lab, path_effects=None)
            ax.plot(xy[:, 0], xy[:, 1], "o", color=c, ms=3, mec="w", mew=.4)
            for r, p in zip(rows, xy):
                if r["iteration"] in (500, 1500, 5000):
                    ax.annotate(str(r["iteration"]), p, xytext=(3, 3), textcoords="offset points", fontsize=6.5, color="w")
        ax.set_xlim(g[0], g[-1]); ax.set_ylim(g[0], g[-1])
    axs[0].legend(fontsize=7, loc="upper left")
    for arm, (lab, c, ls) in ARM.items():
        rows = E.get(f"{arm}|0")
        if rows and arm in PLANE_ARMS:
            axs[2].plot([r["iteration"] for r in rows], [r["off"] for r in rows], ls, color=c, lw=1.8, label=lab)
    axs[2].set_xscale("symlog", linthresh=10); axs[2].set_xlabel("iteration"); axs[2].set_ylabel("distance from the plane")
    axs[2].set_title("off-plane displacement (plane values at a marker are not its own)"); axs[2].legend(fontsize=7)
    fig.savefig(FIG / "tvi2_plane.png", dpi=110); plt.close(fig); print("wrote tvi2_plane")


def table(E):
    keys = (150, 250, 500, 1000, 1500, 5000); out = {}
    for arm in ARM:
        for seed in (0, 1, 2):
            rows = {r["iteration"]: r for r in E.get(f"{arm}|{seed}", [])}
            if rows:
                out[f"{arm}|{seed}"] = {it: {k: round(rows[it][k], 4) for k in ("nll", "canonical_tv", "soft_tv", "self_kl", "nll_tv_cos", "okl") if k in rows[it]} for it in keys if it in rows}
    (O / "summary.json").write_text(json.dumps(out, indent=1)); return out



def fig_vs_ema(E):
    """Oracle vs EMA teacher, arm by arm (rows), per quantity (columns): EMA dashed, oracle solid, NLL baseline dotted.
    Seed 0 thick, seeds 1-2 thin. okl: oracle-conditioned latent KL with one alignment per trajectory."""
    cols = (("nll", "observation NLL", True), ("canonical_tv", "canonical TV", False), ("soft_tv", "soft TV", False),
            ("self_kl", "intrinsic consistency C", False), ("okl", "oracle-conditioned latent KL", True))
    fig, axs = plt.subplots(len(PAIRS), len(cols), figsize=(4.4 * len(cols), 3.3 * len(PAIRS)), layout="constrained", sharex=True)
    for r, (ema, ora) in enumerate(PAIRS):
        for j, (k, t, log) in enumerate(cols):
            ax = axs[r, j]
            for arm, style, base in (("nll", ":", True), (ema, "--", False), (ora, "-", False)):
                lab, c, _ = ARM[arm]
                for seed in (0, 1, 2):
                    rows = E.get(f"{arm}|{seed}")
                    if not rows or k not in rows[0]:
                        continue
                    ax.plot([x["iteration"] for x in rows], [x[k] for x in rows], style, color=c, lw=1.8 if seed == 0 else .7,
                            alpha=1 if seed == 0 else .6, label=(("NLL" if base else ("EMA " if arm == ema else "") + lab) if seed == 0 else None))
            ax.set_xscale("symlog", linthresh=10); ax.set_xlim(0, 5000)
            if log:
                ax.set_yscale("log")
            if r == 0:
                ax.set_title(t, fontsize=10)
            if j == 0:
                ax.legend(fontsize=6.5)
            if r == len(PAIRS) - 1:
                ax.set_xlabel("iteration")
    fig.suptitle("Fixed oracle teacher (solid) vs EMA teacher (dashed), same arm per row; NLL baseline dotted. Seed 0 thick, seeds 1-2 thin.", fontsize=10)
    fig.savefig(FIG / "tvo2_oracle_vs_ema.png", dpi=100); plt.close(fig); print("wrote tvo2_oracle_vs_ema")


def fig_alignment(ema=("nll", "full", "perp", "iperp", "sym", "lat"), ora=("ofull", "operp", "oiperp", "osym", "olat")):
    """Is the late oracle-KL rise a correspondence artefact? (scripts/jax_oracle_teacher.py optalign; no labels.)
    Oracle KL under the fixed final-checkpoint alignment (solid) and the checkpoint-specific KL-optimal within-symbol
    permutation (dashed); oracle arms also under the training correspondence (dotted). Penalty = fixed - optimal (>= 0).
    Re-matched = fraction of clones whose optimal partner differs from the fixed alignment. Seed 0 thick, seeds 1-2 thin."""
    R = json.loads((O / "oracle_kl_alignment.json").read_text())
    groups = [("EMA teacher", ema)] + ([("oracle teacher", ora)] if any(f"{a}|0" in R for a in ora) else [])
    cols = ("observation NLL", "canonical TV", "oracle KL: fixed (solid) vs checkpoint-optimal (dashed)", "alignment penalty: fixed - optimal", "fraction of clones re-matched vs fixed")
    fig, axs = plt.subplots(len(groups), len(cols), figsize=(5 * len(cols), 4.6 * len(groups)), layout="constrained", squeeze=False)
    for g, (gname, arms) in enumerate(groups):
        for arm in arms:
            lab, c, _ = ARM[arm]
            for seed in (0, 1, 2):
                rows = R.get(f"{arm}|{seed}")
                if not rows:
                    continue
                it = [r["iteration"] for r in rows]; kw = dict(color=c, lw=1.8 if seed == 0 else .7, alpha=1 if seed == 0 else .55)
                axs[g, 0].plot(it, [r["nll"] for r in rows], **kw, label=lab if seed == 0 else None)
                axs[g, 1].plot(it, [r["canonical_tv"] for r in rows], **kw)
                axs[g, 2].plot(it, [r["okl_fixed"] for r in rows], "-", **kw); axs[g, 2].plot(it, [r["okl_opt"] for r in rows], "--", **kw)
                if "okl_train" in rows[0]:
                    axs[g, 2].plot(it, [r["okl_train"] for r in rows], ":", **kw)
                axs[g, 3].plot(it, [max(r["okl_fixed"] - r["okl_opt"], 1e-6) for r in rows], **kw)
                axs[g, 4].plot(it, [r["rematched"] for r in rows], **kw)
        for j, t in enumerate(cols):
            ax = axs[g, j]; ax.set_xscale("symlog", linthresh=10); ax.set_xlim(0, 5000); ax.set_title(f"{gname}: {t}", fontsize=9); ax.set_xlabel("iteration")
            ax.axvspan(1000, 5000, color="0.93", zorder=0)
        axs[g, 0].set_yscale("log"); axs[g, 3].set_yscale("log"); axs[g, 0].legend(fontsize=7)
    fig.suptitle("Oracle KL under a fixed (final-checkpoint) vs checkpoint-specific KL-optimal within-symbol clone alignment (exact Hungarian on the KL; no physical labels). "
                 "Grey band: late phase (>= 1000). Oracle arms: dotted = training correspondence.", fontsize=10)
    fig.savefig(FIG / "tvo8_alignment.png", dpi=100); plt.close(fig); print("wrote tvo8_alignment")


def fig_joint_oracle(seed=0, name="tvo9_joint_oracle_ema", extra=None, tag=""):
    """Joint PCA per (EMA arm, oracle arm) pair (scripts/jax_pair_pca.py --relabel): the EMA trajectory is relabelled into
    the oracle's clone labelling with its single within-symbol permutation, then one balanced plane is fitted on both.
    Columns: observation NLL, oracle-conditioned latent KL, intrinsic consistency C, soft and canonical physical TV.
    Contour levels shared across rows per quantity. EMA dashed, oracle solid; dashed white: straight lines theta_0 -> theta_F."""
    from matplotlib.colors import BoundaryNorm
    sfx = (f"_{extra}" if extra else "") + tag
    Ds = {e: np.load(O / f"pca_{e}_{o}{sfx}_s{seed}.npz") for e, o in PAIRS if (O / f"pca_{e}_{o}{sfx}_s{seed}.npz").exists()}
    keys = [("nll", "observation NLL", "magma_r", True), ("okl", "oracle-conditioned latent KL", "magma_r", True), ("C", "intrinsic consistency C", "magma_r", True),
            ("tv", "physical TV (soft)", "viridis", False), ("can", "physical TV (canonical; stepwise)", "viridis", False)]
    keys = [k for k in keys if all(k[0] in D.files for D in Ds.values())]
    lev = {}
    for k, _, _, log in keys:
        allv = np.concatenate([D[k].ravel() for D in Ds.values()] + ([D["tv"].ravel() for D in Ds.values()] if k == "can" else []))
        lo, hi = np.quantile(allv, .01), np.quantile(allv, .97); lev[k] = np.geomspace(max(lo, 1e-4), hi, 24) if log else np.linspace(lo, hi, 24)
    if "can" in lev:
        lev["tv"] = lev["can"]
    fig, axs = plt.subplots(len(Ds), len(keys) + 1, figsize=(5.2 * len(keys) + 4.5, 5 * len(Ds)), layout="constrained", squeeze=False,
                            gridspec_kw=dict(width_ratios=[1] * len(keys) + [.8]))
    for r, (e, D) in enumerate(Ds.items()):
        o = dict(PAIRS)[e]; g = D["grid"]; xy, off, grp, evr = D["xy"], D["off"], D["grp"], D["evr"]
        trios = ((e, "--"), (o, "-")) + (((extra, ":"),) if extra else ())
        its = {q: list(D[f"its_{q}"]) for q in range(len(trios))}
        for col, (k, t, cm, _) in enumerate(keys):
            ax = axs[r, col]; V = D[k]; L = lev[k]
            cf = ax.contourf(g, g, V.T, levels=L, cmap=cm, norm=BoundaryNorm(L, 256, extend="both"), extend="both")
            ax.contour(g, g, V.T, levels=L[::2], colors="w", linewidths=.3, alpha=.5)
            if k != "can":
                h = g[1] - g[0]; gx, gy = np.gradient(V, h, h); n = np.hypot(gx, gy) + 1e-300; sl = slice(None, None, 3)
                ax.quiver(g[sl], g[sl], (-gx / n)[sl, sl].T, (-gy / n)[sl, sl].T, color="w", alpha=.4, width=.0022, scale=38)
            for q, (arm, st) in enumerate(trios):
                lab, c, _ = ARM[arm]; P = xy[grp == q]
                ax.plot(P[:, 0], P[:, 1], "-", color="w", lw=3.2); ax.plot(P[:, 0], P[:, 1], st, color=c if q else "#9a9a9a" if e == "full" else c, lw=1.8,
                                                                            label=("EMA " + lab) if q == 0 else lab)
                if q == 2:
                    ax.plot(P[:, 0], P[:, 1], "-", color=c, lw=1.4, alpha=.9)
                ax.scatter(P[:, 0], P[:, 1], s=10, color=c, edgecolor="w", lw=.4, zorder=5, marker=("s", "o", "^")[q])
                ax.plot(P[[0, -1], 0], P[[0, -1], 1], ":", color="w", lw=1.3, zorder=6)
                for it, pnt in zip(its[q], P):
                    if it in (0, 250, 500, 1000, 5000):
                        ax.annotate(str(it), pnt, xytext=(4, (-10, 4, 4)[q]), textcoords="offset points", fontsize=6.5, color="w")
            ax.set_aspect("equal"); ax.set_xlabel(f"pair PC1 ({evr[0]:.0%})"); ax.set_ylabel(f"pair PC2 ({evr[1]:.0%})")
            ax.set_title(f"{ARM[o][0].replace('ORACLE ', '')}: {t}", fontsize=8.5)
            if r == len(Ds) - 1:
                cb = fig.colorbar(cf, ax=axs[:, col], shrink=.6, location="bottom", format="%.3g", label=t, aspect=40); cb.set_ticks(L[::5])
        axs[r, 0].legend(fontsize=6.5, loc="upper left")
        ax = axs[r, -1]
        for q, (arm, st) in enumerate(trios):
            ax.plot(its[q], off[grp == q], st, color=ARM[arm][1], lw=1.8, label=("EMA", "oracle", "NLL")[q])
        ax.set_xscale("symlog", linthresh=10); ax.set_xlabel("iteration"); ax.set_ylabel("distance from the pair plane"); ax.legend(fontsize=7)
        ax.set_title(f"off-plane distance (PC1+PC2 {evr[0] + evr[1]:.0%})", fontsize=8.5)
    three = " and the NLL arm (blue, triangles)" if extra else ""
    note = ("NO clone relabelling: all trajectories in their own raw labels (common initialisation, so one shared start); oracle KL surface uses the oracle "
            "TRAINING correspondence, so EMA / NLL points include their labelling mismatch. ") if tag == "_raw" else \
        "Non-oracle trajectories relabelled into the oracle clone labelling (one within-symbol permutation each), so starts differ by that permutation. "
    fig.suptitle(f"Joint PCA of each EMA-teacher arm (dashed, squares) with its oracle-teacher counterpart (solid, circles){three}, seed {seed}, equal weight per trajectory.\n"
                 + note + "Shared levels per column; dotted white: straight lines.", fontsize=10)
    fig.savefig(FIG / f"{name}.png", dpi=90); plt.close(fig); print("wrote", name)


OBJ_STYLE = {"nll": ("NLL: n", "#257de0", ":", "^"), "full": ("EMA full JEPA: n + l", "#8a8a8a", "--", "s"), "ofull": ("ORACLE full: n + l", "#191919", "-", "o")}


def fig_objective_planes(refs=(0, 100, 250, 500, 5000)):
    """Objective-defined planes (scripts/jax_objective_plane.py): e1 = dominant eigenvector of E[g_n g_n^T], e2 = dominant
    eigenvector of E[g_perp g_perp^T] on the complement of e1, from gradients at isotropic perturbations of the NLL
    trajectory's reference checkpoint (oracle latent target, no relabelling). Same half-width on every plane; contour
    levels shared per column. Trajectories projected (not used to build the axes); star = reference point (origin)."""
    from matplotlib.colors import BoundaryNorm
    D0 = O / "objective_plane"
    Ds = {r: np.load(D0 / f"objective_plane_it{r}.npz") for r in refs if (D0 / f"objective_plane_it{r}.npz").exists()}
    J = json.loads((D0 / "objective_planes.json").read_text())
    keys = [("nll", "observation NLL", "magma_r", True), ("okl", "oracle-conditioned latent KL", "magma_r", True), ("C", "intrinsic consistency C", "magma_r", True),
            ("tv", "physical TV (soft)", "viridis", False), ("can", "physical TV (canonical; stepwise)", "viridis", False)]
    keys = [k for k in keys if all(k[0] in D.files for D in Ds.values())]
    lev = {}
    for k, _, _, log in keys:
        allv = np.concatenate([D[k].ravel() for D in Ds.values()] + ([D["tv"].ravel() for D in Ds.values()] if k == "can" else []))
        lo, hi = np.quantile(allv, .01), np.quantile(allv, .97); lev[k] = np.geomspace(max(lo, 1e-4), hi, 24) if log else np.linspace(lo, hi, 24)
    if "can" in lev:
        lev["tv"] = lev["can"]
    fig, axs = plt.subplots(len(Ds), len(keys) + 1, figsize=(5.0 * len(keys) + 4.5, 4.8 * len(Ds)), layout="constrained", squeeze=False,
                            gridspec_kw=dict(width_ratios=[1] * len(keys) + [.8]))
    for r_, (ref, D) in enumerate(Ds.items()):
        g = D["grid"]; e = J[str(ref)]["energy"]
        for col, (k, t, cm, _) in enumerate(keys):
            ax = axs[r_, col]; V = D[k]; L = lev[k]
            cf = ax.contourf(g, g, V.T, levels=L, cmap=cm, norm=BoundaryNorm(L, 256, extend="both"), extend="both")
            ax.contour(g, g, V.T, levels=L[::2], colors="w", linewidths=.3, alpha=.5)
            if k != "can":
                h = g[1] - g[0]; gx, gy = np.gradient(V, h, h); n = np.hypot(gx, gy) + 1e-300; sl = slice(None, None, 3)
                ax.quiver(g[sl], g[sl], (-gx / n)[sl, sl].T, (-gy / n)[sl, sl].T, color="w", alpha=.4, width=.0022, scale=38)
            for arm, (lab, c, ls, mk) in OBJ_STYLE.items():
                P = D[f"xy_{arm}_{ref}"]; its = list(D[f"its_{arm}"])
                ax.plot(P[:, 0], P[:, 1], "-", color="w", lw=3); ax.plot(P[:, 0], P[:, 1], ls, color=c, lw=1.7, label=lab)
                ax.scatter(P[:, 0], P[:, 1], s=9, color=c, edgecolor="w", lw=.3, zorder=5, marker=mk)
                for it, pnt in zip(its, P):
                    if it in (250, 500, 1000, 5000):
                        ax.annotate(str(it), pnt, xytext=(3, 3), textcoords="offset points", fontsize=6, color="w")
            ax.plot(0, 0, "*", color="#ffd43b", ms=12, mec="k", zorder=7)
            ax.set_xlim(g[0], g[-1]); ax.set_ylim(g[0], g[-1]); ax.set_aspect("equal")
            ax.set_xlabel("e1: dominant NLL-gradient direction"); ax.set_ylabel("e2: dominant transverse-latent direction")
            ax.set_title(f"ref it {ref}: {t}" if col else f"ref it {ref}: {t}\nC_n on e1 {e['C_n_e1']:.0%}, C_perp on plane {e['C_perp_plane']:.0%}", fontsize=8.5)
            if r_ == len(Ds) - 1:
                cb = fig.colorbar(cf, ax=axs[:, col], shrink=.6, location="bottom", format="%.3g", label=t, aspect=40); cb.set_ticks(L[::5])
        axs[r_, 0].legend(fontsize=6.5, loc="upper left")
        ax = axs[r_, -1]
        for arm, (lab, c, ls, _) in OBJ_STYLE.items():
            ax.plot(D[f"its_{arm}"], D[f"off_{arm}_{ref}"], ls, color=c, lw=1.8, label=lab.split(":")[0])
        ax.axvline(max(ref, 1), color="#ffd43b", lw=1); ax.set_xscale("symlog", linthresh=10); ax.set_xlim(0, 5000); ax.set_xlabel("iteration"); ax.set_ylabel("distance from the plane")
        tr = J[str(ref)]["traj"]; ax.set_title("off-plane distance; variance in plane " + " / ".join(f"{tr[a]['var_captured']:.0%}" for a in OBJ_STYLE), fontsize=8)
        ax.legend(fontsize=6.5)
    fig.suptitle("Objective-defined planes through the NLL trajectory's checkpoints (axes from gradient second moments at isotropic perturbations, radii 10/30/60; "
                 "oracle latent target; no relabelling; trajectories only projected). Identical axes and shared contour levels per column; star = reference point.", fontsize=10)
    fig.savefig(FIG / "tvo12_objective_planes.png", dpi=85); plt.close(fig); print("wrote tvo12_objective_planes")


def fig_objective_diagnostics():
    J = json.loads((O / "objective_plane" / "objective_planes.json").read_text()); refs = J["refs"]; x = np.arange(len(refs))
    fig, axs = plt.subplots(1, 4, figsize=(21, 4.8), layout="constrained")
    for k, lab, st in (("C_n_e1", "C_n energy on e1", "-o"), ("C_n_plane", "C_n energy on plane", "--o"), ("C_perp_e2", "C_perp energy on e2", "-s"), ("C_perp_plane", "C_perp energy on plane", "--s")):
        axs[0].plot(x, [J[str(r)]["energy"][k] for r in refs], st, label=lab)
    axs[0].set_title("captured gradient energy (fraction of the trace)"); axs[0].set_ylim(0, 1.02)
    for arm, (lab, c, ls, mk) in OBJ_STYLE.items():
        axs[1].plot(x, [J[str(r)]["traj"][arm]["var_captured"] for r in refs], ls, marker=mk, color=c, label=lab)
        axs[2].plot(x, [J[str(r)]["traj"][arm]["off_mean"] for r in refs], ls, marker=mk, color=c, label=lab + " (mean)")
        axs[2].plot(x, [J[str(r)]["traj"][arm]["off_max"] for r in refs], mk, color=c, mfc="none", ms=7)
    axs[1].set_title("trajectory variance captured by the plane"); axs[1].set_ylim(0, 1.02)
    axs[2].set_title("distance from the plane (line: mean; open marker: max)")
    for rad in J["radii"]:
        axs[3].plot(x, [max(J[str(r)]["radius"][str(rad)]["principal_angles_deg"]) for r in refs], "-o", label=f"radius {rad:g} only")
    axs[3].set_title("radius sensitivity: largest principal angle\nbetween the single-radius plane and the pooled plane (deg)")
    for ax in axs:
        ax.set_xticks(x); ax.set_xticklabels([f"ref {r}" for r in refs]); ax.legend(fontsize=7)
    fig.suptitle(f"Objective-defined planes: {J['n_per_radius']} isotropic perturbations per radius {J['radii']} around each NLL-trajectory reference; gradient SVD axes", fontsize=10)
    fig.savefig(FIG / "tvo13_objective_plane_diagnostics.png", dpi=105); plt.close(fig); print("wrote tvo13_objective_plane_diagnostics")


PERM_ARMS = (("nll", "NLL", "#257de0"), ("full", "EMA full JEPA", "#8a8a8a"), ("ofull", "ORACLE full", "#191919"))


def fig_perm_tracking():
    """Clone -> cell assignment tracking (scripts/jax_clone_permutation.py track; cells for evaluation only)."""
    T = json.loads((O / "clone_perm" / "track.json").read_text())
    panels = (("purity", "clone purity (sum_c max_cell M / total)", None), ("H_filter", "filtering-posterior entropy (nats)", None),
              ("changed", "clones whose Hungarian cell changed since the previous checkpoint", None), ("turn_deg", "turning angle between consecutive segments (deg)", None),
              ("c", "gradient interaction c = g_l.g_n / |g_n|^2", (-1.2, 1.2)), ("lam_min", "most negative stored Lanczos eigenvalue (NLL arm: H_NLL; EMA: H_JEPA)", None))
    fig, axs = plt.subplots(2, 3, figsize=(19, 9), layout="constrained"); axs = axs.ravel()
    for ax, (k, t, yl) in zip(axs, panels):
        for arm, lab, c in PERM_ARMS:
            rows = [r for r in T[arm] if r.get(k) is not None]
            if rows:
                ax.plot([r["iteration"] for r in rows], [r[k] for r in rows], "-o", ms=3, color=c, label=lab)
        ax.axvspan(100, 500, color="#fff3bf", zorder=0); ax.set_xscale("symlog", linthresh=10); ax.set_xlim(0, 5000); ax.set_title(t, fontsize=9); ax.set_xlabel("iteration")
        if yl:
            ax.set_ylim(*yl)
        ax.legend(fontsize=7)
    fig.suptitle("Clone-to-state assignment and its context through training (seed 0; shaded: iterations 100-500). 'changed' counts reassignments of the "
                 "within-symbol Hungarian clone->cell map; early values (purity < 0.3) reflect near-uniform posteriors.", fontsize=10)
    fig.savefig(FIG / "tvo14_clone_tracking.png", dpi=105); plt.close(fig); print("wrote tvo14_clone_tracking")


def fig_perm_geometry():
    """Pairwise within-symbol permutation directions vs matched random controls (scripts/jax_clone_permutation.py perm)."""
    fig, axs = plt.subplots(2, 3, figsize=(20, 10), layout="constrained"); axs = axs.ravel()
    for arm, lab, c in PERM_ARMS:
        R = json.loads((O / "clone_perm" / f"perm_{arm}.json").read_text()); its = sorted(map(int, R))
        g = lambda f: [f(R[str(i)]) for i in its]                                                  # noqa: E731
        for kind, st, nm in (("perm", "-o", "pair swaps"), ("sup", "--s", "support-matched random"), ("iso", ":^", "isotropic random")):
            axs[0].plot(its, g(lambda r: np.mean(np.array(r["ray_nll"][kind]) < 0)), st, color=c, ms=4, label=f"{lab}: {nm}")
            axs[1].plot(its, g(lambda r: np.median(r["ray_arm"][kind])), st, color=c, ms=4)
            if arm != "ofull":
                key = ("jepa" if arm == "full" else "nll") + "_neg"
                axs[2].plot(its, g(lambda r: np.mean(r["overlap"][key][kind])), st, color=c, ms=4)
        axs[2].plot(its, g(lambda r: 20 / 6240), "-", color="r", lw=.8) if arm == "nll" else None
        nx = [i for i in its if "next" in R[str(i)]]
        axs[3].plot(nx, [np.max(np.abs(R[str(i)]["next"]["cos_swaps"])) if R[str(i)]["next"]["cos_swaps"] else np.nan for i in nx], "-o", color=c, ms=4, label=f"{lab}: realised swaps")
        axs[3].plot(nx, [R[str(i)]["next"]["abs_cos_all_pairs_max"] for i in nx], "--s", color=c, ms=4, label=f"{lab}: best of all 189 pairs")
        axs[3].plot(nx, [R[str(i)]["next"]["abs_cos_sup_max"] for i in nx], ":^", color=c, ms=4, label=f"{lab}: best of 64 support-matched random")
        axs[4].plot(its, g(lambda r: np.mean(r["planes"]["own_pca"]["captured"])), "-o", color=c, ms=4, label=f"{lab}: own trajectory-PCA plane")
        axs[4].plot(its, g(lambda r: np.mean([np.mean(r["planes"][f"obj_{q}"]["captured"]) for q in (0, 100, 250, 500, 5000)])), "--s", color=c, ms=4, label=f"{lab}: objective planes (mean of 5)")
        axs[4].plot(its, g(lambda r: np.mean(r["planes"]["own_pca"]["captured_iso"])), ":", color=c, lw=1)
        axs[5].plot(its, g(lambda r: np.median(np.array(r["planes"]["own_pca"]["off_perm"]) - r["planes"]["own_pca"]["off_ckpt"])), "-o", color=c, ms=4, label=f"{lab}: own PCA")
        axs[5].plot(its, g(lambda r: np.median(r["norm"])), ":", color=c, lw=1.2, label=f"{lab}: median |d|")
    titles = ("fraction of directions with NEGATIVE NLL curvature (exact HVP Rayleigh quotients)", "median curvature of the arm's own objective along the direction",
              "overlap with the stored 20-dim negative-curvature eigenspace (red: random expectation 20/6240)", "|cos(next actual segment, direction)|",
              "fraction of |d|^2 captured by the plane (dotted: isotropic random)", "increase in off-plane distance of the permuted point (median) and median |d|")
    for ax, t in zip(axs, titles):
        ax.set_xscale("symlog", linthresh=10); ax.set_xlim(40, 5500); ax.set_title(t, fontsize=9); ax.set_xlabel("checkpoint iteration"); ax.axvspan(100, 500, color="#fff3bf", zorder=0)
    axs[1].set_yscale("symlog", linthresh=1e-6); axs[2].set_yscale("log"); axs[4].set_yscale("log")
    for ax in (axs[0], axs[3], axs[4], axs[5]):
        ax.legend(fontsize=6.5)
    fig.suptitle("Within-symbol pair permutations (all 189 pairs per checkpoint, gauge-reduced logits, no relabelling) vs norm-matched isotropic and support-matched random directions", fontsize=10)
    fig.savefig(FIG / "tvo15_permutation_geometry.png", dpi=100); plt.close(fig); print("wrote tvo15_permutation_geometry")


def fig_perm_paths(its=(100, 250, 500, 1000, 5000)):
    """Exact interpolation W -> W' (pair swap) along the actual high-dimensional straight path; 5 metrics."""
    keys = (("nll", "observation NLL"), ("okl", "oracle KL (fixed oracle correspondence)"), ("C", "intrinsic consistency C"), ("soft_tv", "soft TV"), ("canonical_tv", "canonical TV"))
    fig, axs = plt.subplots(len(PERM_ARMS), len(keys), figsize=(4.3 * len(keys), 3.6 * len(PERM_ARMS)), layout="constrained", squeeze=False)
    cm = plt.get_cmap("viridis")
    for r, (arm, lab, _) in enumerate(PERM_ARMS):
        R = json.loads((O / "clone_perm" / f"perm_{arm}.json").read_text())
        for q, it in enumerate(its):
            for pth in R[str(it)]["paths"]:
                for j, (k, t) in enumerate(keys):
                    y = np.array(pth[k]) - pth[k][0]
                    axs[r, j].plot(pth["s"], y, "-" if pth["realised"] else ":", color=cm(q / (len(its) - 1)), lw=1.4 if pth["realised"] else .9,
                                   label=f"it {it}" if (j == 0 and pth is R[str(it)]["paths"][0]) else None)
        for j, (k, t) in enumerate(keys):
            axs[r, j].set_title(f"{lab}: {t} - value at s = 0", fontsize=8.5); axs[r, j].set_xlabel("s (0: checkpoint, 1: pair-swapped)"); axs[r, j].axhline(0, color="k", lw=.5)
        axs[r, 0].legend(fontsize=7)
    fig.suptitle("Interpolation between each checkpoint and its pair-swapped copy (solid: swaps realised in the next interval; dotted: 4 cheapest pairs). "
                 "NLL, C, soft / canonical TV are permutation-invariant (equal endpoints): any bump is an interpolation barrier; the oracle KL is not invariant.", fontsize=10)
    fig.savefig(FIG / "tvo16_permutation_paths.png", dpi=100); plt.close(fig); print("wrote tvo16_permutation_paths")


def fig_perm_planes(it=250):
    """Permutation displacements drawn on existing landscapes: each arm's own trajectory-PCA plane and the iteration-250
    objective plane (NLL surface). Arrows: all 189 pair swaps from the checkpoint at `it`, true in-plane length."""
    fig, axs = plt.subplots(2, len(PERM_ARMS), figsize=(6.2 * len(PERM_ARMS), 11.5), layout="constrained", squeeze=False)
    OPz = np.load(O / "objective_plane" / "objective_plane_it250.npz")
    for col, (arm, lab, c) in enumerate(PERM_ARMS):
        R = json.loads((O / "clone_perm" / f"perm_{arm}.json").read_text())[str(it)]
        for row, (key, D) in enumerate((("own_pca", np.load(O / f"pca_{arm}_s0.npz")), ("obj_250", OPz))):
            ax = axs[row, col]; g = D["grid"]; V = D["nll"]; L = np.geomspace(V.min(), np.quantile(V, .97), 22)
            ax.contourf(g, g, V.T, levels=L, cmap="magma_r", extend="both"); ax.contour(g, g, V.T, levels=L[::2], colors="w", linewidths=.3, alpha=.5)
            xy = D["xy"] if key == "own_pca" else D[f"xy_{arm}_250"]
            ax.plot(xy[:, 0], xy[:, 1], "-", color="w", lw=3); ax.plot(xy[:, 0], xy[:, 1], "-", color=c, lw=1.5)
            P = R["planes"][key]; x0 = np.array(P["xy_ckpt"]); dxy = np.array(P["dxy"])
            ax.quiver(np.full(len(dxy), x0[0]), np.full(len(dxy), x0[1]), dxy[:, 0], dxy[:, 1], angles="xy", scale_units="xy", scale=1, color="#4dabf7", width=.003, zorder=6)
            ax.plot(*x0, "*", color="#ffd43b", ms=12, mec="k", zorder=7)
            cap = np.array(P["captured"]); off = np.array(P["off_perm"]) - P["off_ckpt"]
            ax.set_title(f"{lab}, it {it}: {'own trajectory-PCA plane' if key == 'own_pca' else 'objective plane (ref 250)'} (NLL)\n189 swaps: captured |Bd|^2/|d|^2 mean {cap.mean():.4f} (max {cap.max():.3f}); "
                         f"off-plane +{np.median(off):.0f} (median), |d| median {np.median(R['norm']):.0f}", fontsize=8.5)
            ax.set_aspect("equal")
    fig.suptitle(f"Pair-swap displacements at iteration {it} projected onto existing landscape planes (arrows at true in-plane scale; star: checkpoint)", fontsize=10)
    fig.savefig(FIG / "tvo17_permutation_on_planes.png", dpi=100); plt.close(fig); print("wrote tvo17_permutation_on_planes")


def _soft():
    return json.loads((O / "soft_assign" / "soft.json").read_text()), np.load(O / "soft_assign" / "soft.npz")


def fig_soft_tracking():
    """Soft responsibilities from filtering posteriors (scripts/jax_soft_assignment.py; no hard assignments)."""
    R, _ = _soft()
    panels = (("I_norm", "functional differentiation I(Z;S|X) / H(S|X)", None), ("H_filter", "filtering-posterior entropy (nats)", None),
              ("eff18", "effective clones used, 18-clone symbol (occupancy exp-entropy)", None), ("near_unused", "near-unused clones (occupancy < 0.1 / K_x of symbol)", None),
              ("drift_tv", "soft assignment drift (occupancy-weighted TV of P(s|z), clone ids fixed)", None), ("dist_G_true", "perm.-invariant distance to the true model |G - G_true|_F", None))
    fig, axs = plt.subplots(2, 4, figsize=(24, 9.5), layout="constrained"); axs = axs.ravel()
    for ax, (k, t, _) in zip(axs, panels):
        for arm, lab, c in PERM_ARMS:
            rows = R["arms"][arm]["rows"]
            y = [r["eff_clones_per_symbol"].get("8") if k == "eff18" else r.get(k) for r in rows]
            ax.plot([r["iteration"] for r in rows], [np.nan if v is None else v for v in y], "-o", ms=3, color=c, label=lab)
        ax.set_title(t, fontsize=9)
    ax = axs[6]; its = [r["iteration"] for r in R["arms"]["nll"]["rows"]]
    for (pair, v), st in zip(R["cross"].items(), ("-", "--", ":")):
        ax.plot(its, v, st, color="k", lw=1.6, label=pair.replace("|", " vs ").replace("ofull", "ORACLE").replace("full", "EMA").replace("nll", "NLL"))
    ax.set_title("permutation-invariant functional distance between arms |G_A - G_B|_F", fontsize=9)
    ax = axs[7]
    for arm, lab, c in PERM_ARMS:
        rows = R["arms"][arm]["rows"]; ax.plot([r["iteration"] for r in rows], [r["canonical_tv"] for r in rows], "-o", ms=3, color=c, label=lab)
    ax.set_title("canonical physical TV (reference)", fontsize=9)
    for ax in axs:
        ax.set_xscale("symlog", linthresh=10); ax.set_xlim(0, 5000); ax.axvspan(100, 500, color="#fff3bf", zorder=0); ax.set_xlabel("iteration"); ax.legend(fontsize=7)
    fig.suptitle(f"Soft clone -> state responsibilities J[z, s] = mean_t p_filter,t(z) [s_t = s] (seed 0; true cells for evaluation only). "
                 f"Ceiling H(S|X) = {R['H_S_given_X']:.3f} nats; the true model reaches I/H = {R['true_model']['I'] / R['H_S_given_X']:.3f}. Shaded: 100-500.", fontsize=10)
    fig.savefig(FIG / "tvo18_soft_assignment_tracking.png", dpi=100); plt.close(fig); print("wrote tvo18_soft_assignment_tracking")


def fig_soft_pca():
    """Trajectories in soft-assignment space (Hellinger embedding sqrt J) vs the existing parameter-PCA trajectories."""
    R, S = _soft()
    fig, axs = plt.subplots(2, 4, figsize=(24, 11), layout="constrained")
    for col, (arm, lab, c) in enumerate(PERM_ARMS):
        its = list(S[f"its_{arm}"])
        for row, (xy, t) in enumerate(((S[f"pca_{arm}"], f"soft-assignment PCA (own run; evr {R['arms'][arm]['pca_evr'][0]:.0%} / {R['arms'][arm]['pca_evr'][1]:.0%})"),
                                       (np.load(O / f"pca_{arm}_s0.npz")["xy"], "existing parameter PCA (own run, gauge-reduced logits)"))):
            ax = axs[row, col]; ax.plot(xy[:, 0], xy[:, 1], "-", color=c, lw=1.5); ax.scatter(xy[:, 0], xy[:, 1], c=np.log10(np.array(its) + 1), cmap="viridis", s=22, zorder=5)
            for it, p in zip(its, xy):
                if it in (100, 250, 500, 1000, 5000):
                    ax.annotate(str(it), p, xytext=(4, 4), textcoords="offset points", fontsize=7)
            ax.set_title(f"{lab}: {t}", fontsize=9)
    ax = axs[0, 3]
    for arm, lab, c in PERM_ARMS:
        P = S[f"joint_{arm}"]; its = list(S[f"its_{arm}"]); ax.plot(P[:, 0], P[:, 1], "-o", ms=3, color=c, label=lab)
        for it, p in zip(its, P):
            if it in (250, 500, 1000, 5000):
                ax.annotate(str(it), p, xytext=(4, 4), textcoords="offset points", fontsize=7, color=c)
    ax.plot(*S["joint_true"], "*", color="#ffd43b", ms=16, mec="k", label="true model"); ax.legend(fontsize=7)
    ax.set_title(f"joint soft-assignment PCA, raw clone labels (evr {R['joint_evr'][0]:.0%} / {R['joint_evr'][1]:.0%})", fontsize=9)
    ax = axs[1, 3]
    for arm, lab, c in PERM_ARMS:
        rows = [r for r in R["arms"][arm]["rows"] if r.get("turn_param_deg") is not None and r.get("turn_assign_deg") is not None]
        ax.scatter([r["turn_param_deg"] for r in rows], [r["turn_assign_deg"] for r in rows], color=c, s=25, label=lab)
        for r in rows:
            if r["iteration"] in (250, 500):
                ax.annotate(str(r["iteration"]), (r["turn_param_deg"], r["turn_assign_deg"]), xytext=(3, 3), textcoords="offset points", fontsize=7, color=c)
    ax.plot([0, 90], [0, 90], ":", color="k"); ax.set_xlabel("turning angle in parameter space (deg)"); ax.set_ylabel("turning angle in soft-assignment space (deg)")
    ax.set_title("turning points: parameter vs assignment trajectories (per checkpoint)", fontsize=9); ax.legend(fontsize=7)
    fig.suptitle("Optimisation trajectories replotted in soft clone-to-state assignment space (Hellinger embedding of J; colour = log iteration) against parameter-PCA trajectories", fontsize=10)
    fig.savefig(FIG / "tvo19_soft_assignment_pca.png", dpi=100); plt.close(fig); print("wrote tvo19_soft_assignment_pca")


def fig_sym_asym():
    """Clone-symmetric vs asymmetric parameter components (orbit averaging over within-symbol permutations)."""
    R, _ = _soft()
    panels = (("sym_disp", "|z_sym - z_sym(0)|: clone-symmetric displacement"), ("asym_disp", "|z_asym - z_asym(0)|: asymmetric displacement"),
              ("seg_asym_frac", "asymmetric fraction of each segment |dz_asym|^2 / |dz|^2"), ("turn_param_deg", "turning angle, full parameters (deg)"),
              ("turn_sym_deg", "turning angle, symmetric component (deg)"), ("turn_asym_deg", "turning angle, asymmetric component (deg)"))
    fig, axs = plt.subplots(2, 3, figsize=(19, 9), layout="constrained"); axs = axs.ravel()
    for ax, (k, t) in zip(axs, panels):
        for arm, lab, c in PERM_ARMS:
            rows = [r for r in R["arms"][arm]["rows"] if r.get(k) is not None]; ax.plot([r["iteration"] for r in rows], [r[k] for r in rows], "-o", ms=3, color=c, label=lab)
        ax.set_xscale("symlog", linthresh=10); ax.set_xlim(0, 5000); ax.axvspan(100, 500, color="#fff3bf", zorder=0); ax.set_title(t, fontsize=9); ax.set_xlabel("iteration"); ax.legend(fontsize=7)
    a0 = R["arms"]["nll"]["rows"][0]["asym_norm"]
    fig.suptitle(f"Gauge-reduced logits split into clone-symmetric (orbit average over all within-symbol permutations) and asymmetric parts. "
                 f"The common initialisation already has |z_asym| = {a0:.0f} with I(Z;S|X) ~ 0. Shaded: 100-500.", fontsize=10)
    fig.savefig(FIG / "tvo20_symmetric_asymmetric.png", dpi=105); plt.close(fig); print("wrote tvo20_symmetric_asymmetric")


def fig_differentiation_vs():
    """Functional differentiation against parameter asymmetry, iteration, gradient interaction, physical TV, Hessian curvature."""
    R, _ = _soft()
    xs = (("asym_disp", "asymmetric parameter displacement from init", "linear"), ("iteration", "iteration", "symlog"), ("c", "gradient interaction c (history)", "linear"),
          ("canonical_tv", "canonical physical TV", "linear"), ("lam_min", "most negative stored Hessian eigenvalue", "symlog"), ("seg_asym_frac", "asymmetric fraction of the segment ending here", "linear"))
    fig, axs = plt.subplots(2, 3, figsize=(19, 10), layout="constrained"); axs = axs.ravel()
    for ax, (k, t, sc) in zip(axs, xs):
        for arm, lab, c in PERM_ARMS:
            rows = [r for r in R["arms"][arm]["rows"] if r.get(k) is not None]
            x = [r[k] for r in rows]; y = [r["I_norm"] for r in rows]
            ax.plot(x, y, "-", color=c, lw=1, alpha=.6); ax.scatter(x, y, c=np.log10(np.array([r["iteration"] for r in rows]) + 1), cmap="viridis", s=26, edgecolor=c, lw=1, zorder=5, label=lab)
            for r in rows:
                if r["iteration"] in (100, 250, 500, 1000):
                    ax.annotate(str(r["iteration"]), (r[k], r["I_norm"]), xytext=(3, 3), textcoords="offset points", fontsize=6.5, color=c)
        ax.set_xscale(sc, **({"linthresh": 10} if sc == "symlog" and k == "iteration" else {"linthresh": 1e-5} if sc == "symlog" else {})); ax.set_xlabel(t); ax.set_ylabel("I(Z;S|X) / H(S|X)")
        if k == "c":
            ax.set_xlim(-2.5, 3.1)
        ax.legend(fontsize=7)
    fig.suptitle("Functional clone differentiation vs parameter asymmetry, time, gradient interaction, physical TV and stored Hessian curvature "
                 "(marker fill = log iteration; Hessian: NLL arm H_NLL, EMA arm H_JEPA, none for oracle)", fontsize=10)
    fig.savefig(FIG / "tvo21_differentiation_vs.png", dpi=100); plt.close(fig); print("wrote tvo21_differentiation_vs")


def fig_pair(a="perp", b="full", seed=0):
    """Landscapes on the joint PCA of two arms only (scripts/jax_pair_pca.py): observation NLL, intrinsic consistency C,
    physical TV; both trajectories overlaid; explained variance and off-plane distance."""
    from matplotlib.colors import BoundaryNorm
    D = np.load(O / f"pca_{a}_{b}_s{seed}.npz"); g = D["grid"]; xy, off, grp, evr = D["xy"], D["off"], D["grp"], D["evr"]
    its = {k: list(D[f"its_{k}"] if f"its_{k}" in D.files else D[("its", "its2")[k]]) for k in (0, 1)}
    cols = [("nll", "magma_r", "observation NLL", True), ("C", "magma_r", "intrinsic latent consistency C = KL(q || alpha)", True),
            ("tv", "viridis", "physical TV (soft)", False)] + ([("can", "viridis", "physical TV (canonical; stepwise)", False)] if "can" in D.files else [])
    fig, axs = plt.subplots(1, len(cols) + 1, figsize=(6.2 * len(cols) + 5, 6.4), layout="constrained", gridspec_kw=dict(width_ratios=[1] * len(cols) + [.75]))
    tvl = np.linspace(min(D["tv"].min(), D["can"].min() if "can" in D.files else 1), np.quantile(np.r_[D["tv"].ravel(), D["can"].ravel() if "can" in D.files else []], .98), 24)
    for ax, (k, cm, t, log) in zip(axs, cols):
        V = D[k]; lev = tvl if k in ("tv", "can") else (np.geomspace(V.min(), np.quantile(V, .98), 24) if log else np.linspace(V.min(), np.quantile(V, .98), 24))
        cf = ax.contourf(g, g, V.T, levels=lev, cmap=cm, norm=BoundaryNorm(lev, 256, extend="both"), extend="both")
        ax.contour(g, g, V.T, levels=lev[::2], colors="w", linewidths=.3, alpha=.55); fig.colorbar(cf, ax=ax, shrink=.8, format="%.3g")
        if k != "can":
            h = g[1] - g[0]; gx, gy = np.gradient(V, h, h); n = np.hypot(gx, gy) + 1e-300; sl = slice(None, None, 3)
            ax.quiver(g[sl], g[sl], (-gx / n)[sl, sl].T, (-gy / n)[sl, sl].T, color="w", alpha=.45, width=.0022, scale=38)
        for q, arm in enumerate((a, b)):
            lab, c, ls = ARM[arm]; P = xy[grp == q]
            ax.plot(P[:, 0], P[:, 1], ls, color="w", lw=3.2); ax.plot(P[:, 0], P[:, 1], ls, color=c, lw=1.8, label=lab)
            ax.scatter(P[:, 0], P[:, 1], s=12, color=c, edgecolor="w", lw=.4, zorder=5)
            for it, p in zip(its[q], P):
                if it in (0, 250, 500, 1000, 1500, 5000):
                    ax.annotate(str(it), p, xytext=(4, 4 if q == 0 else -10), textcoords="offset points", fontsize=7, color="w")
        ax.set_title(t); ax.set_xlabel(f"pair PC1 ({evr[0]:.0%} of balanced variance)"); ax.set_ylabel(f"pair PC2 ({evr[1]:.0%})"); ax.set_aspect("equal")
    axs[0].legend(fontsize=7, loc="upper left")
    for q, arm in enumerate((a, b)):
        lab, c, ls = ARM[arm]; axs[-1].plot(its[q], off[grp == q], ls, color=c, lw=1.8, label=lab)
    axs[-1].set_xscale("symlog", linthresh=10); axs[-1].set_xlabel("iteration"); axs[-1].set_ylabel("distance from the pair plane"); axs[-1].legend(fontsize=7)
    axs[-1].set_title(f"off-plane displacement (PC1+PC2 = {evr[0] + evr[1]:.0%}; PC3 = {evr[2]:.0%})")
    fig.suptitle(f"Joint PCA of only the {ARM[a][0]} and {ARM[b][0]} trajectories (seed {seed}; unconstrained, equal weight per arm; new plane, not the global one). "
                 "Exact surfaces on a 41 x 41 grid; white arrows: in-plane descent fields (unit length).", fontsize=10)
    fig.savefig(FIG / f"tvi3_pair_{a}_{b}_s{seed}.png", dpi=110); plt.close(fig); print("wrote", f"tvi3_pair_{a}_{b}_s{seed}")


def fig_own(arms, seed=0, name="tvi4_own_pca", okl=False):
    """Independent PCA per arm (scripts/jax_pair_pca.py --arms <arm>): each row is fitted on that arm's own trajectory only.
    Columns: observation NLL, intrinsic consistency C, physical TV (exact surfaces, own plane); contour levels shared across
    arms per quantity so colours are comparable; planes themselves are NOT comparable across rows."""
    from matplotlib.colors import BoundaryNorm
    Ds = {a: np.load(O / f"pca_{a}_s{seed}.npz") for a in arms if (O / f"pca_{a}_s{seed}.npz").exists()}
    keys = (("nll", "observation NLL", "magma_r", True), ("C", "intrinsic consistency C", "magma_r", True), ("tv", "physical TV (soft)", "viridis", False))
    if okl and all("okl" in D.files for D in Ds.values()):
        keys = keys[:1] + (("okl", "oracle-conditioned latent KL", "magma_r", True),) + keys[1:]
    if all("can" in D.files for D in Ds.values()):
        keys += (("can", "physical TV (canonical; stepwise, no descent field)", "viridis", False),)
    lev = {}
    for k, _, _, log in keys:
        allv = np.concatenate([D[k].ravel() for D in Ds.values()]); lo, hi = np.quantile(allv, .01), np.quantile(allv, .97)
        if k == "can":
            allv = np.concatenate([np.r_[D["tv"].ravel(), D["can"].ravel()] for D in Ds.values()]); lo, hi = np.quantile(allv, .01), np.quantile(allv, .97)
        lev[k] = np.geomspace(max(lo, 1e-4), hi, 24) if log else np.linspace(lo, hi, 24)
    if "can" in lev:
        lev["tv"] = lev["can"]                                              # soft and canonical TV on common levels
    fig, axs = plt.subplots(len(Ds), len(keys), figsize=(5.7 * len(keys), 5.2 * len(Ds)), layout="constrained", squeeze=False)
    for r, (arm, D) in enumerate(Ds.items()):
        g = D["grid"]; xy, off, evr, its = D["xy"], D["off"], D["evr"], list(D["its_0"]); lab, c, ls = ARM[arm]; fin = D["ckpt"][-1]
        for col, (k, t, cm, _) in enumerate(keys):
            ax = axs[r, col]; V = D[k]; L = lev[k]
            cf = ax.contourf(g, g, V.T, levels=L, cmap=cm, norm=BoundaryNorm(L, 256, extend="both"), extend="both")
            ax.contour(g, g, V.T, levels=L[::2], colors="w", linewidths=.3, alpha=.5)
            if k != "can":
                h = g[1] - g[0]; gx, gy = np.gradient(V, h, h); n = np.hypot(gx, gy) + 1e-300; sl = slice(None, None, 3)
                ax.quiver(g[sl], g[sl], (-gx / n)[sl, sl].T, (-gy / n)[sl, sl].T, color="w", alpha=.4, width=.0022, scale=38)
            ax.plot(xy[:, 0], xy[:, 1], "-", color="w", lw=3); ax.plot(xy[:, 0], xy[:, 1], ls, color=c, lw=1.7)
            ax.scatter(xy[:, 0], xy[:, 1], s=10, color=c, edgecolor="w", lw=.4, zorder=5)
            ax.plot(xy[[0, -1], 0], xy[[0, -1], 1], "--", color="w", lw=1.6, zorder=6)     # straight interpolation (projects exactly to this segment)
            for it, pnt in zip(its, xy):
                if it in (0, 250, 500, 1000, 1500, 5000):
                    ax.annotate(str(it), pnt, xytext=(4, 4), textcoords="offset points", fontsize=6.5, color="w")
            ax.set_aspect("equal"); ax.set_xlabel(f"own PC1 ({evr[0]:.0%})"); ax.set_ylabel(f"own PC2 ({evr[1]:.0%})")
            ax.set_title(f"{lab}: {t}" if col else f"{lab}: {t}\nPC1+PC2 {evr[0] + evr[1]:.0%}, off-plane mean {off.mean():.0f} / max {off.max():.0f}; "
                         f"final NLL {fin[0]:.3f}, TV {fin[1]:.3f}, C {fin[2]:.3f}", fontsize=8.5)
            if r == len(Ds) - 1:
                cb = fig.colorbar(cf, ax=axs[:, col], shrink=.6, location="bottom", format="%.3g", label=t, aspect=40); cb.set_ticks(L[::5])
    fig.suptitle(f"Independent PCA per arm (seed {seed}): each row uses a plane fitted on that arm's own trajectory only. "
                 "Contour levels are shared across rows per quantity; coordinates are not comparable across rows. White dashed: straight interpolation theta_0 -> theta_F.", fontsize=10)
    fig.savefig(FIG / f"{name}.png", dpi=95); plt.close(fig); print("wrote", name)


def fig_straight(arms=("nll", "full", "perp", "par", "perp2nll"), name="tvi5_straight", okl=False):
    """Straight interpolation theta_0 -> theta_F vs the realised trajectory (scripts/jax_straight_path.py; full-dimensional
    exact values). Left: against distance travelled from theta_0 (realised: cumulative checkpoint path, a lower bound;
    line: s |theta_F - theta_0|). Right: against observation NLL (matched-NLL view: at equal fit, how committed / how
    physical is the latent structure). Solid = realised checkpoints, dashed = straight line."""
    R = json.loads((O / "straight_path.json").read_text())
    rows = (("nll", "observation NLL", True), ("C", "intrinsic consistency C", False), ("canonical_tv", "canonical TV", False),
            ("soft_tv", "soft TV", False), ("eff_clones", "effective clones", False))
    if okl:
        rows = rows[:1] + (("okl", "oracle-conditioned latent KL", True),) + rows[1:]
    fig, axs = plt.subplots(len(rows), 2, figsize=(14, 3.4 * len(rows)), layout="constrained")
    for arm in arms:
        r = R.get(f"{arm}|0")
        if not r:
            continue
        lab, c, _ = ARM[arm]; dl = np.array(r["s"]) * r["chord"]; dr = np.array(r["cum_dist"])
        for i, (k, t, log) in enumerate(rows):
            ax = axs[i, 0]; ax.plot(dr, r["ckpt"][k], "-o", ms=2.5, color=c, lw=1.6, label=f"{lab}: realised"); ax.plot(dl, r["line"][k], "--", color=c, lw=1.4, label=f"{lab}: straight line")
            for it in (250, 500, 1000):
                j = r["its"].index(it); ax.annotate(str(it), (dr[j], r["ckpt"][k][j]), xytext=(3, 3), textcoords="offset points", fontsize=6, color=c)
            ax.set_ylabel(t); ax.set_yscale("log" if log else "linear")
            if k != "nll":
                ax = axs[i, 1]; ax.plot(r["ckpt"]["nll"], r["ckpt"][k], "-o", ms=2.5, color=c, lw=1.6); ax.plot(r["line"]["nll"], r["line"][k], "--", color=c, lw=1.4)
                ax.set_xscale("log"); ax.invert_xaxis(); ax.set_ylabel(t); ax.set_xlabel("observation NLL (training progresses to the right)")
    axs[-1, 0].set_xlabel("distance from theta_0 (gauge-reduced logits)"); axs[0, 0].legend(fontsize=6.5, ncol=2)
    axs[0, 1].axis("off")
    axs[0, 1].text(0, .95, "Straight line: theta(s) = theta_0 + s (theta_F - theta_0), exact values at 41 points.\n"
                   "Realised: the 28 checkpoints; distance = cumulative checkpoint path\n(lower bound on the true path length; see tortuosity figure).\n"
                   "Right column: values at matched observation NLL.", va="top", fontsize=9, transform=axs[0, 1].transAxes)
    for ax in axs[1:, 0]:
        ax.set_xlabel("distance from theta_0")
    fig.suptitle("Is the curved trajectory imposed by the landscape? Realised path vs straight interpolation between the same endpoints (seed 0, full-dimensional)", fontsize=10)
    fig.savefig(FIG / f"{name}.png", dpi=105); plt.close(fig); print("wrote", name)


def fig_arc(arms=("nll", "full", "perp", "par", "perp2nll", "rand2nll", "iperp", "ipar", "lat"), name="tvi6_arc", tau_arms=None):
    """Full-dimensional arc: excursion orthogonal to the chord vs progress along it, and tortuosity bounds for every arm and seed."""
    R = json.loads((O / "straight_path.json").read_text())
    fig, axs = plt.subplots(1, 3, figsize=(20, 6), layout="constrained")
    for arm in arms:
        r = R.get(f"{arm}|0")
        if not r:
            continue
        lab, c, ls = ARM[arm]
        axs[0].plot(np.array(r["progress"]) * r["chord"], r["excursion"], ls, marker="o", ms=2.5, color=c, lw=1.6, label=lab)
        for it in (250, 500, 1000, 1500):
            j = r["its"].index(it); axs[0].annotate(str(it), (r["progress"][j] * r["chord"], r["excursion"][j]), xytext=(3, 3), textcoords="offset points", fontsize=6.5, color=c)
        axs[1].plot(r["its"][:-1], r["seg_cos_chord"], ls, color=c, lw=1.5, label=lab)
    axs[0].set_xlabel("progress along the chord (distance)"); axs[0].set_ylabel("excursion orthogonal to the chord (distance)")
    axs[0].set_title("full-dimensional arc (no projection)"); axs[0].legend(fontsize=7); axs[0].set_aspect("equal")
    axs[1].set_xscale("symlog", linthresh=10); axs[1].set_xlabel("iteration (segment start)"); axs[1].set_ylabel("cos(segment displacement, chord)")
    axs[1].set_title("direction of each checkpoint segment relative to the final chord")
    x = 0; ticks = []
    for arm in ARM:
        for seed in (0, 1, 2):
            r = R.get(f"{arm}|{seed}")
            if not r or arm == "rand" or (tau_arms and arm not in tau_arms):
                continue
            lab, c, _ = ARM[arm]
            axs[2].plot([x, x], [r["tau_lower"], r["tau_upper"] or r["tau_lower"]], "-", color=c, lw=5, alpha=.5, solid_capstyle="butt")
            axs[2].plot(x, r["tau_lower"], "o", color=c, ms=5); axs[2].plot(x, r["L_ckpt_half"] / r["chord"], "v", color=c, ms=4, mfc="none")
            ticks.append((x, f"{arm} s{seed}")); x += 1
        x += .6
    axs[2].set_xticks([t[0] for t in ticks]); axs[2].set_xticklabels([t[1] for t in ticks], rotation=90, fontsize=6.5)
    axs[2].set_ylabel("tortuosity = path length / |theta_F - theta_0|")
    axs[2].set_title("tortuosity: o = checkpoint path (lower bound), v = half sampling,\nbar top = sum of per-step raw Adam update norms (upper bound)", fontsize=9)
    rr = R.get("rand|0")
    if rr:
        axs[2].text(.02, .98, f"random control (not shown): tau {rr['tau_lower']:.2f}, chord {rr['chord']:.0f}: a near-straight runaway", transform=axs[2].transAxes, va="top", fontsize=7)
    fig.savefig(FIG / f"{name}.png", dpi=110); plt.close(fig); print("wrote", name)


if __name__ == "__main__":
    E = json.loads((O / "eval.json").read_text())
    fig_training(E, arms=("nll", "full", "perp", "par", "perp2nll", "rand", "rand2nll"))
    fig_training(E, arms=("nll", "full", "perp", "iperp", "ipar", "lat"), name="tvi7_inverse",
                 title="Inverse interventions: full latent gradient kept, NLL projected (l + n_perp, l + n_par, l only) vs NLL / full / forward transverse. Seed 0 thick, seeds 1-2 thin.")
    fig_training(E, arms=("nll", "full", "perp", "iperp", "sym", "symc"), name="tvi8_symmetric",
                 title="Symmetric interventions: n_perp + l_perp (always / only under conflict) vs NLL / full / forward and inverse transverse. Seed 0 thick, seeds 1-2 thin.")
    fig_plane(E); T = table(E)
    new = [a for a in ("iperp", "ipar", "lat", "sym", "symc") if (O / f"pca_{a}_s0.npz").exists()]
    if new:
        fig_own(["nll", "full", "perp"] + new, name="tvi9_own_pca_inverse_symmetric")
    for k, v in T.items():
        print(k, " | ".join(f"{it}: nll {r['nll']:.3f} can {r['canonical_tv']:.3f} soft {r['soft_tv']:.3f} C {r['self_kl']:.3f} okl {r.get('okl', float('nan')):.3f}" for it, r in v.items()))
    if (O / "oracle_kl_alignment.json").exists():
        fig_alignment()
    if (O / "runs/ofull/seed=0/done.json").exists():
        fig_training(E, arms=("nll", "ofull", "operp", "oiperp", "osym", "olat"), name="tvo1_training",
                     title="ORACLE teacher (fixed exact ground-truth transitions, fixed clone correspondence): trajectories and gradient interaction. NLL baseline reused. Seed 0 thick, seeds 1-2 thin.")
        fig_vs_ema(E)
        if (O / "soft_assign" / "soft.json").exists():
            fig_soft_tracking(); fig_soft_pca(); fig_sym_asym(); fig_differentiation_vs()
        if (O / "clone_perm" / "perm_ofull.json").exists():
            fig_perm_tracking(); fig_perm_geometry(); fig_perm_paths(); fig_perm_planes()
        if (O / "objective_plane" / "objective_plane_it5000.npz").exists():
            fig_objective_planes(); fig_objective_diagnostics()
        if (O / "pca_full_ofull_s0.npz").exists():
            fig_joint_oracle()
        if (O / "pca_full_ofull_nll_s0.npz").exists():
            fig_joint_oracle(name="tvo10_joint_oracle_ema_nll", extra="nll")
        if (O / "pca_full_ofull_nll_raw_s0.npz").exists():
            fig_joint_oracle(name="tvo11_joint_oracle_ema_nll_raw", extra="nll", tag="_raw")
        if all((O / f"pca_{a}_s0.npz").exists() for a in ("ofull", "operp", "oiperp", "osym", "olat")):
            fig_own(["nll", "ofull", "operp", "oiperp", "osym", "olat"], name="tvo3_own_pca_oracle", okl=True)
            fig_own(["nll", "full", "perp", "iperp", "sym", "lat"], name="tvo4_own_pca_ema_okl", okl=True)
        R = json.loads((O / "straight_path.json").read_text())
        if "ofull|0" in R:
            fig_straight(("nll", "ofull", "operp", "oiperp", "osym", "olat"), name="tvo5_straight_oracle", okl=True)
            fig_straight(("nll", "full", "perp", "iperp", "sym", "lat"), name="tvo6_straight_ema_okl", okl=True)
            fig_arc(("nll", "full", "perp", "iperp", "sym", "ofull", "operp", "oiperp", "osym", "olat"), name="tvo7_arc",
                    tau_arms=("nll", "full", "perp", "iperp", "sym", "lat", "ofull", "operp", "oiperp", "osym", "olat"))
