"""Progressive figures for the EMA-coefficient sweep (scripts/jax_ema_sweep.py, scheduled by scripts/ema_sweep_dag.py).
Every panel draws whatever results exist, so the scheduler reruns this as nodes finish. Seed 0 throughout.
Arms: NLL, beta = 0 / 0.1 / 0.25 / 0.5 / 0.9 / 0.9828 (existing EMA arm, half-life 40), oracle teacher.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TI = ROOT / "results/diagnostics/transverse_intervention_l23"; MECH = ROOT / "results/diagnostics/jepa_mechanism_l23"
EVO = ROOT / "results/diagnostics/jepa_landscape_l23/evolution"; JAC = ROOT / "results/diagnostics/jepa_landscape_l23/jacobian"
HES = ROOT / "results/diagnostics/jepa_landscape_l23/hessians"
FIG = ROOT / "results/diagnostics/ema_sweep_l23/figures"
BETAS = (("ema000", 0.0), ("ema010", 0.1), ("ema025", 0.25), ("ema050", 0.5), ("ema090", 0.9), ("hl010", 2 ** -.1), ("hl020", 2 ** -.05),
         ("hl030", 2 ** (-1 / 30)), ("full", 2 ** (-1 / 40)), ("hl080", 2 ** (-1 / 80)), ("hl160", 2 ** (-1 / 160)))
HALF = {a: (0. if b == 0 else -1 / np.log2(b)) for a, b in BETAS}                  # teacher half-life in Adam steps
_cm = plt.get_cmap("Oranges")
STYLE = {"nll": dict(color="#257de0", ls="--", label="NLL"), "ofull": dict(color="#191919", ls="-.", label="oracle teacher"),
         **{a: dict(color=_cm(0.25 + 0.75 * k / (len(BETAS) - 1)), ls="-", label=f"EMA beta={b:.4g} (h {(0. if b == 0 else -1 / np.log2(b)):.3g})") for k, (a, b) in enumerate(BETAS)}}
ARMS = ("nll", *[a for a, _ in BETAS], "ofull")
MRUN = {"nll": "nll", "full": "jepa", **{a: a for a, _ in BETAS if a != "full"}}                 # mechanism / Lanczos run names
BETA = dict(BETAS)


def jl_(p):
    return [json.loads(l_) for l_ in open(p)] if Path(p).exists() else []


def jload(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def axfmt(ax, title, logx=True, shade=True):
    if logx:
        ax.set_xscale("symlog", linthresh=10); ax.set_xlim(0, 5000)
    if shade:
        ax.axvspan(100, 500, color="#fff3bf", zorder=0)
    ax.set_title(title, fontsize=9); ax.set_xlabel("iteration"); ax.grid(alpha=.25, lw=.5)


def plot(ax, arm, x, y, **kw):
    if len(x):
        ax.plot(x, y, lw=1.4, **{**STYLE[arm], **kw})


def diag(arm):
    """Every-10-iteration mechanism diagnostics; oracle arm: the transverse per-iteration history (subsampled)."""
    if arm == "ofull":
        H = jl_(TI / "runs/ofull/seed=0/history.jsonl")[::10]
        return [dict(iteration=r["iteration"], loss_nll=r["nll"], loss_latent=r["latent"], c=r["c"], grad_latent_over_nll=r["g_l"] / r["g_n"] if r["g_n"] else np.nan) for r in H]
    R = jl_(MECH / "runs" / MRUN[arm] / "seed=0/diagnostics.jsonl")
    for r in R:
        r["c"] = r["cos_nll_latent"] * r["grad_latent_norm"] / r["grad_nll_norm"] if r["grad_nll_norm"] > 0 else np.nan
    return R


def fig_training(E):
    keys = (("loss_nll", "training observation NLL (nats)", "log"), ("loss_latent", "latent loss KL(q_teacher || p~) (nats)", "log"),
            ("c", "gradient interaction c = g_l.g_n / |g_n|^2 (every 10 its)", None), ("grad_latent_over_nll", "|g_latent| / |g_NLL|", "log"),
            ("heldout_student_nll_bits", "held-out student NLL (bits)", "log"), ("heldout_student_filtered_clone_purity", "held-out filtered clone purity", None))
    ev = (("heldout_tv", "held-out physical TV", None), ("canonical_tv", "canonical physical TV", None), ("soft_tv", "soft TV", None),
          ("self_kl", "intrinsic consistency C", None), ("okl", "oracle KL (fixed final alignment)", "log"), ("nll", "observation NLL at checkpoints", "log"))
    fig, axs = plt.subplots(3, 4, figsize=(24, 14), layout="constrained"); axs = axs.ravel()
    for ax, (k, t, sc) in zip(axs, keys):
        for arm in ARMS:
            R = [r for r in diag(arm) if r.get(k) is not None]
            plot(ax, arm, [r["iteration"] for r in R], [r[k] for r in R])
        axfmt(ax, t)
        if sc:
            ax.set_yscale(sc)
        if k == "c":
            ax.set_ylim(-1.5, 3.2); ax.axhline(0, color="k", lw=.6)
    for ax, (k, t, sc) in zip(axs[6:], ev):
        for arm in ARMS:
            R = [r for r in E.get(f"{arm}|0", []) if r.get(k) is not None]
            plot(ax, arm, [r["iteration"] for r in R], [r[k] for r in R], marker="o", ms=2.5)
        axfmt(ax, t)
        if sc:
            ax.set_yscale(sc)
    for ax in axs[len(keys) + len(ev):]:
        ax.axis("off")
    axs[0].legend(fontsize=7.5)
    fig.suptitle("EMA-coefficient sweep: optimisation, gradient interaction and physical / held-out metrics (seed 0; shaded 100-500)", fontsize=11)
    fig.savefig(FIG / "tve1_training.png", dpi=95); plt.close(fig)


def fig_differentiation():
    S = jload(TI / "soft_assign/soft.json"); T = {a: jload(TI / f"ema_sweep/teacher_{a}.json") for a in ARMS}
    if not S:
        return
    panels = (("I_norm", "functional differentiation I(Z;S|X) / H(S|X)"), ("H_filter", "filtering-posterior entropy"), ("eff18", "effective clones, 18-clone symbol"),
              ("near_unused", "near-unused clones"), ("drift_tv", "soft assignment drift (clone ids fixed)"), ("dist_G_true", "perm.-invariant distance to true model"),
              ("seg_asym_frac", "asymmetric fraction of each parameter segment"), ("asym_disp", "asymmetric parameter displacement |z_a - z_a(0)|"),
              ("adam_asym", "asymmetric fraction of the Adam update (checkpoint)"), ("glat_asym", "asymmetric fraction of g_latent"),
              ("turn_assign_deg", "turning angle, soft-assignment trajectory"), ("turn_param", "turning angle, parameter trajectory"))
    fig, axs = plt.subplots(3, 4, figsize=(24, 14), layout="constrained"); axs = axs.ravel()
    for ax, (k, t) in zip(axs, panels):
        for arm in ARMS:
            if k in ("adam_asym", "glat_asym"):
                if T[arm]:
                    R = T[arm]["rows"]; kk = "adam" if k == "adam_asym" else "g_lat"
                    plot(ax, arm, [r["iteration"] for r in R], [r["asym_frac"][kk] for r in R], marker="o", ms=2.5)
                continue
            if arm not in S["arms"]:
                continue
            R = S["arms"][arm]["rows"]
            if k == "turn_param":
                Z = turn_param(arm)
                if Z is not None:
                    plot(ax, arm, Z[0], Z[1], marker="o", ms=2.5)
                continue
            y = [r["eff_clones_per_symbol"].get("8") if k == "eff18" else r.get(k) for r in R]
            plot(ax, arm, [r["iteration"] for r in R], [np.nan if v is None else v for v in y], marker="o", ms=2.5)
        axfmt(ax, t)
    axs[0].legend(fontsize=7.5)
    fig.suptitle("Latent-state differentiation, clone utilisation and symmetric / asymmetric decomposition across the EMA sweep (soft responsibilities, no hard assignment)", fontsize=11)
    fig.savefig(FIG / "tve2_differentiation.png", dpi=95); plt.close(fig)


def turn_param(arm):
    d = TI / "runs" / arm / "seed=0"; S = jload(TI / "soft_assign/soft.json")
    if not S or arm not in S["arms"]:
        return None
    R = [r for r in S["arms"][arm]["rows"] if r.get("turn_sym_deg") is not None]
    T = jload(TI / "clone_perm/track.json")
    if T and arm in T:
        R2 = [r for r in T[arm] if r.get("turn_deg") is not None]; return [r["iteration"] for r in R2], [r["turn_deg"] for r in R2]
    return None


def fig_teacher():
    keys = (("param_dist", "teacher-student |log T_t - log T_s| (gauge-reduced)", "log"), ("row_kl_occ", "occupancy-weighted row KL(T_s || T_t)", "log"),
            ("row_tv_occ", "occupancy-weighted row TV(T_s, T_t)", "log"), ("post_smooth_kl", "smoothed posterior KL(teacher || student)", "log"),
            ("post_filter_kl", "filtered posterior KL(teacher || student)", "log"), ("tms_asym", "asymmetric fraction of log T_t - log T_s", None))
    fig, axs = plt.subplots(2, 4, figsize=(24, 10), layout="constrained"); axs = axs.ravel()
    for ax, (k, t, sc) in zip(axs, keys):
        for arm in ARMS:
            T = jload(TI / f"ema_sweep/teacher_{arm}.json")
            if not T:
                continue
            R = T["rows"]; y = [r["asym_frac"]["teacher_minus_student"] if k == "tms_asym" else r[k] for r in R]
            y = [np.nan if (v is None or (sc and v <= 0)) else v for v in y]
            plot(ax, arm, [r["iteration"] for r in R], y, marker="o", ms=2.5)
        axfmt(ax, t)
        if sc:
            ax.set_yscale(sc)
    for ax, (k, t) in zip(axs[6:], (("kl_smoothed_teacher_filtered", "KL(teacher smoothed || teacher filtered): retrospective context"),
                                     ("transition_kl_weighted", "teacher-student transition KL (mechanism, every 10 its)"))):
        for arm in ARMS:
            R = [r for r in diag(arm) if r.get(k) is not None]
            plot(ax, arm, [r["iteration"] for r in R], [max(r[k], 1e-12) for r in R])
        axfmt(ax, t); ax.set_yscale("log")
    axs[0].legend(fontsize=7.5)
    fig.suptitle("Teacher-student divergence (checkpoint teacher; NLL arm: diagnostic EMA teacher, beta 0.9828; oracle arm: fixed oracle). beta = 0 keeps the "
                 "retrospective smoothing asymmetry with no parameter lag.", fontsize=11)
    fig.savefig(FIG / "tve3_teacher_student.png", dpi=95); plt.close(fig)


def lanczos(arm):
    if arm not in MRUN:
        return []
    out = []
    for f in sorted(EVO.glob(f"lanczos/{MRUN[arm]}_seed=0_it=*.json"), key=lambda p: int(p.stem.split("it=")[1])):
        d = json.loads(f.read_text()); out.append(d)
    return out


def fig_hessian():
    keys = (("nll", "neg", 0, "most negative eigenvalue of H_NLL"), ("jepa", "neg", 0, "most negative eigenvalue of H_objective (NLL + latent; NLL arm: H_NLL)"),
            ("nll", "top", 0, "largest eigenvalue of H_NLL"), ("lat", "top", 0, "largest eigenvalue of H_latent (checkpoint teacher)"),
            ("nneg", None, None, "# negative Ritz values of H_NLL below -1e-5 (of 20)"), ("cos", None, None, "cos(g_NLL, g_latent) (gauge-reduced)"),
            ("curv_step", None, None, "curvature of H_objective along the next step"), ("Falpha", None, None, "top eigenvalue of F_alpha (Jacobian, latent visibility)"))
    fig, axs = plt.subplots(2, 4, figsize=(24, 10), layout="constrained"); axs = axs.ravel()
    for ax, (h, end, i, t) in zip(axs, keys):
        for arm in ARMS:
            L = lanczos(arm)
            if h == "Falpha":
                J = jload(JAC / f"evolve_{MRUN.get(arm, 'x')}.json") if arm in MRUN else None
                if J:
                    plot(ax, arm, [r["iteration"] for r in J], [r["spectra"]["alpha"][0] for r in J], marker="o", ms=2.5)
                continue
            if not L:
                continue
            its = [d["iteration"] for d in L]
            if h == "nneg":
                y = [sum(v < -1e-5 for v in d["lam"]["nll"]["neg"]) for d in L]
            elif h == "cos":
                y = [d["cos_g_nll_g_lat"] for d in L]
            elif h == "curv_step":
                hk = "nll" if arm == "nll" else "jepa"; y = [d["directional_curvature"][hk].get("step_next", np.nan) for d in L]
            else:
                hk = "nll" if (arm == "nll" and h == "jepa") else h; y = [d["lam"][hk][end][i] for d in L]
            plot(ax, arm, its, y, marker="o", ms=2.5)
        axfmt(ax, t)
        if h in ("nll", "jepa") and end == "neg":
            ax.set_yscale("symlog", linthresh=1e-6)
        elif h in ("nll", "lat", "Falpha"):
            ax.set_yscale("log")
        elif h == "curv_step":
            ax.set_yscale("symlog", linthresh=1e-6)
    axs[0].legend(fontsize=7.5)
    fig.suptitle("Exact Hessian (Lanczos on exact HVPs, every checkpoint, checkpoint's own teacher), gradient alignment and Jacobian visibility across the EMA sweep", fontsize=11)
    fig.savefig(FIG / "tve4_hessian_gradients.png", dpi=95); plt.close(fig)


def fig_trajectories():
    have = [a for a in ARMS if (TI / f"pca_{a}_s0.npz").exists()]
    if not have:
        return
    nc = 4; nr = int(np.ceil((len(have) + 2) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(6 * nc, 5.4 * nr), layout="constrained", squeeze=False); axs = axs.ravel()
    for ax, arm in zip(axs, have):
        D = np.load(TI / f"pca_{arm}_s0.npz"); g = D["grid"]; V = D["nll"]; L = np.geomspace(max(V.min(), 1e-4), np.quantile(V, .97), 22)
        ax.contourf(g, g, V.T, levels=L, cmap="magma_r", extend="both"); xy = D["xy"]
        ax.plot(xy[:, 0], xy[:, 1], "-", color="w", lw=3); ax.plot(xy[:, 0], xy[:, 1], "-o", ms=2.5, color=STYLE[arm]["color"], lw=1.4)
        its = [0, 10, 25, 50, 75, 100, 150, 200, 250] + list(range(500, 5001, 250))
        for it, p in zip(its, xy):
            if it in (100, 250, 500, 1000, 5000):
                ax.annotate(str(it), p, xytext=(3, 3), textcoords="offset points", fontsize=7, color="w")
        ax.set_title(f"{STYLE[arm]['label']}: own trajectory-PCA plane, NLL (evr {D['evr'][0]:.0%}/{D['evr'][1]:.0%})", fontsize=9); ax.set_aspect("equal")
        single = plt.figure(figsize=(6.5, 6)); a2 = single.add_subplot(111); a2.contourf(g, g, V.T, levels=L, cmap="magma_r", extend="both")
        a2.plot(xy[:, 0], xy[:, 1], "-o", ms=3, color=STYLE[arm]["color"]); a2.set_title(ax.get_title(), fontsize=9); a2.set_aspect("equal")
        single.savefig(FIG / f"tve_arm_{arm}_pca.png", dpi=95); plt.close(single)
    ax = axs[len(have)]; OP = TI / "objective_plane/objective_plane_it250.npz"
    if OP.exists():
        D = np.load(OP); g = D["grid"]; V = D["nll"]; L = np.geomspace(max(V.min(), 1e-4), np.quantile(V, .97), 22); ax.contourf(g, g, V.T, levels=L, cmap="magma_r", extend="both")
        for arm in ARMS:
            P = jload(TI / f"ema_sweep/objproj_{arm}.json")
            if P:
                xy = np.array(P["refs"]["250"]["xy"]); ax.plot(xy[:, 0], xy[:, 1], **{**STYLE[arm], "lw": 1.6})
        ax.set_title("objective plane (ref 250; e1 = NLL gradient, e2 = transverse latent), NLL surface", fontsize=9); ax.legend(fontsize=6.5); ax.set_aspect("equal")
    ax = axs[len(have) + 1]; SP = jload(TI / "straight_path.json") or {}
    for arm in ARMS:
        r = SP.get(f"{arm}|0")
        if r:
            plot(ax, arm, r["its"], r["excursion"], marker="o", ms=2.5, label=f"{STYLE[arm]['label']} (tau {r['tau_lower']:.2f})")
    axfmt(ax, "excursion from the straight line z_0 -> z_F (tau = path / chord)"); ax.legend(fontsize=6.5)
    for ax in axs[len(have) + 2:]:
        ax.axis("off")
    fig.suptitle("Trajectories: each arm's own trajectory-PCA landscape, projections on the shared objective plane, and straight-line excursion", fontsize=11)
    fig.savefig(FIG / "tve5_trajectories.png", dpi=90); plt.close(fig)


METRICS = (("nll", "observation NLL", "log"), ("tv", "soft TV", "lin"), ("C", "intrinsic consistency C", "log"), ("can", "canonical TV", "lin"), ("okl", "oracle KL", "log"))


def _levels(vals, sc):
    lo, hi = np.quantile(vals, .002), np.quantile(vals, .97)
    return np.geomspace(max(lo, 1e-4), max(hi, 2e-4), 22) if sc == "log" else np.linspace(lo, hi, 22)


def _land(ax, D, k, L, arm, title):
    g = D["grid"]; ax.contourf(g, g, D[k].T, levels=L, cmap="magma_r", extend="both"); ax.contour(g, g, D[k].T, levels=L[::3], colors="w", linewidths=.3, alpha=.5)
    xy = D["xy"]; ax.plot(xy[:, 0], xy[:, 1], "-", color="w", lw=2.6); ax.plot(xy[:, 0], xy[:, 1], "-o", ms=2, color=STYLE[arm]["color"], lw=1.3)
    its = [0, 10, 25, 50, 75, 100, 150, 200, 250] + list(range(500, 5001, 250))
    for it, q in zip(its, xy):
        if it in (100, 250, 500, 1000, 5000):
            ax.annotate(str(it), q, xytext=(3, 3), textcoords="offset points", fontsize=6.5, color="w")
    ax.set_title(title, fontsize=8.5); ax.set_aspect("equal"); ax.tick_params(labelsize=7)


def fig_landscapes(compare=("nll", "ema000", "hl010", "hl030", "full", "hl080", "hl160", "ofull")):
    """Own trajectory-PCA landscapes, all five metrics (existing 41x41 grids). Per-arm figures, and a comparison grid with one
    colour scale per metric shared across arms."""
    D = {a: dict(np.load(TI / f"pca_{a}_s0.npz")) for a in ARMS if (TI / f"pca_{a}_s0.npz").exists()}
    if not D:
        return
    for a, d in D.items():
        fig, axs = plt.subplots(1, 5, figsize=(26, 5.6), layout="constrained")
        for ax, (k, t, sc) in zip(axs, METRICS):
            _land(ax, d, k, _levels(d[k], sc), a, f"{t} (own scale)")
        fig.suptitle(f"{STYLE[a]['label']}: own trajectory-PCA plane (evr {d['evr'][0]:.0%} / {d['evr'][1]:.0%}), five metrics evaluated exactly on the 41x41 grid", fontsize=10)
        fig.savefig(FIG / f"tve_arm_{a}_landscapes.png", dpi=90); plt.close(fig)
    arms = [a for a in compare if a in D]
    shared = {k: _levels(np.concatenate([D[a][k].ravel() for a in arms]), sc) for k, _, sc in METRICS}
    fig, axs = plt.subplots(len(arms), 5, figsize=(24, 4.6 * len(arms)), layout="constrained", squeeze=False)
    for r, a in enumerate(arms):
        for c, (k, t, sc) in enumerate(METRICS):
            _land(axs[r, c], D[a], k, shared[k], a, f"{STYLE[a]['label']}: {t}")
    fig.suptitle("Own trajectory-PCA landscapes across teacher half-lives (each arm in its own PCA plane; one colour scale per metric shared across arms)", fontsize=11)
    fig.savefig(FIG / "tve8_pca_landscapes.png", dpi=70); plt.close(fig)


def fig_joint():
    """All arms in ONE joint PCA plane (raw clone labels: shared initialisation and sequence; equal weight per arm),
    five metrics on the shared 41x41 grid, all trajectories overlaid."""
    pp = FIG.parent / "joint_pca_path.txt"
    if not pp.exists() or not (ROOT / pp.read_text().strip()).exists():
        return
    D = dict(np.load(ROOT / pp.read_text().strip())); arms = [str(a) for a in D["arms"]]; xy, grp, off = D["xy"], D["grp"], D["off"]
    have = [k for k, _, _ in METRICS if k in D]
    fig, axs = plt.subplots(2, 4, figsize=(28, 14.5), layout="constrained"); axs = axs.ravel()

    def draw(ax, zoom=None):
        for k, a in enumerate(arms):
            P = xy[grp == k]; st = STYLE[a]
            ax.plot(P[:, 0], P[:, 1], color="w", lw=2.8, zorder=4); ax.plot(P[:, 0], P[:, 1], ls=st["ls"], color=st["color"], lw=1.5, zorder=5, label=st["label"])
            its = list(D[f"its_{k}"])
            for it in (250, 500, 1000):
                if it in its:
                    ax.plot(*P[its.index(it)], "o", ms=4, color=st["color"], mec="w", mew=.6, zorder=6)
            ax.plot(*P[-1], "s", ms=4.5, color=st["color"], mec="w", mew=.6, zorder=6)
        ax.plot(*xy[0], "*", color="#ffd43b", ms=13, mec="k", zorder=7); ax.set_aspect("equal")
    for ax, k in zip(axs, have):
        t, sc = {m[0]: (m[1], m[2]) for m in METRICS}[k]; L = _levels(D[k], sc); g = D["grid"]
        ax.contourf(g, g, D[k].T, levels=L, cmap="magma_r", extend="both"); ax.contour(g, g, D[k].T, levels=L[::3], colors="w", linewidths=.3, alpha=.5)
        draw(ax); ax.set_title(f"{t} on the joint plane", fontsize=10)
    short = {"nll": "NLL", "ofull": "oracle", "full": "h 40"}
    for k, a in enumerate(arms):                                                 # direct end labels on the NLL panel
        P = xy[grp == k]; lab = short.get(a) or (f"h {HALF[a]:.3g}" if a in HALF else a)
        axs[0].annotate(lab, P[-1], xytext=(5, 0), textcoords="offset points", fontsize=8, color="k", va="center",
                        bbox=dict(boxstyle="round,pad=0.15", fc="w", ec=STYLE[a]["color"], lw=1.2, alpha=.9), zorder=8)
    handles = [plt.Line2D([], [], ls=STYLE[a]["ls"], color=STYLE[a]["color"], lw=2.5, label=STYLE[a]["label"]) for a in arms]
    handles += [plt.Line2D([], [], ls="", marker="*", color="#ffd43b", mec="k", ms=13, label="shared initialisation"),
                plt.Line2D([], [], ls="", marker="o", color="gray", mec="w", ms=7, label="iterations 250 / 500 / 1000"),
                plt.Line2D([], [], ls="", marker="s", color="gray", mec="w", ms=7, label="iteration 5000")]
    fig.legend(handles=handles, loc="outside right center", fontsize=10, title="arm (h = teacher half-life)", title_fontsize=10.5, frameon=True)
    ax = axs[5]; g = D["grid"]; L = _levels(D["nll"], "log"); ax.contourf(g, g, D["nll"].T, levels=L, cmap="magma_r", extend="both"); draw(ax)
    sel = np.concatenate([xy[grp == k][[i for i, it in enumerate(D[f"its_{k}"]) if 100 <= it <= 1000]] for k in range(len(arms))])
    pad = 8; ax.set_xlim(sel[:, 0].min() - pad, sel[:, 0].max() + pad); ax.set_ylim(sel[:, 1].min() - pad, sel[:, 1].max() + pad)
    ax.set_title("NLL, zoom on iterations 100-1000 (circles: 250 / 500 / 1000; squares: 5000; star: shared init)", fontsize=10)
    ax = axs[6]
    for k, a in enumerate(arms):
        plot(ax, a, list(D[f"its_{k}"]), off[grp == k], marker="o", ms=2.5)
    axfmt(ax, "off-plane distance of each checkpoint from the joint plane")
    ax = axs[7]; ev = D["evr"]; ax.bar(range(1, len(ev) + 1), ev, color=_cm(0.7)); ax.set_title(f"joint PCA explained variance (PC1 {ev[0]:.0%}, PC2 {ev[1]:.0%})", fontsize=10)
    ax.set_xlabel("component")
    fig.suptitle("All arms on ONE joint trajectory-PCA landscape (raw clone labels, shared initialisation and sequence; equal weight per arm; exact metrics on the 41x41 grid; seed 0)", fontsize=12)
    fig.savefig(FIG / "tve9_joint_landscape.png", dpi=80); plt.close(fig)


def fig_perm():
    have = {a: jload(TI / f"clone_perm/perm_{a}.json") for a in ARMS}; have = {a: v for a, v in have.items() if v}
    if not have:
        return
    fig, axs = plt.subplots(1, 4, figsize=(24, 5.5), layout="constrained")
    for arm, R in have.items():
        its = sorted(map(int, R))
        plot(axs[0], arm, its, [np.mean(np.array(R[str(i)]["ray_nll"]["perm"]) < 0) for i in its], marker="o", ms=3)
        plot(axs[1], arm, its, [np.median(R[str(i)]["ray_arm"]["perm"]) for i in its], marker="o", ms=3)
        k = "nll_neg" if arm == "nll" else "jepa_neg"
        if all("overlap" in R[str(i)] and k in R[str(i)]["overlap"] for i in its):
            plot(axs[2], arm, its, [np.mean(R[str(i)]["overlap"][k]["perm"]) / max(np.mean(R[str(i)]["overlap"][k]["sup"]), 1e-12) for i in its], marker="o", ms=3)
        plot(axs[3], arm, its, [max(max(np.array(p["C"]) - p["C"][0]) for p in R[str(i)]["paths"]) for i in its], marker="o", ms=3)
    for ax, t in zip(axs, ("fraction of pair swaps with negative NLL curvature", "median own-objective curvature along swaps",
                           "swap / support-matched-random overlap with the negative eigenspace", "max interpolation barrier in C along swap paths")):
        axfmt(ax, t)
    axs[1].set_yscale("symlog", linthresh=1e-6); axs[2].set_yscale("log"); axs[3].set_yscale("symlog", linthresh=1e-4); axs[0].legend(fontsize=7)
    fig.suptitle("Clone-permutation analysis across the EMA sweep (189 within-symbol pair swaps per checkpoint vs matched random controls)", fontsize=11)
    fig.savefig(FIG / "tve6_clone_permutation.png", dpi=95); plt.close(fig)


def summary(E):
    S = jload(TI / "soft_assign/soft.json") or {"arms": {}}; SP = jload(TI / "straight_path.json") or {}; out = {}
    for arm in ARMS:
        o = {}; ev = E.get(f"{arm}|0", []); sr = S["arms"].get(arm, {}).get("rows", []); D = diag(arm); L = lanczos(arm)
        if ev:
            f = ev[-1]; o.update(final_heldout_tv=f["heldout_tv"], final_canonical_tv=f["canonical_tv"], final_soft_tv=f["soft_tv"], final_nll=f["nll"], final_C=f["self_kl"], final_okl=f.get("okl"))
            o["first_canon_below_0.5"] = next((r["iteration"] for r in ev if r["canonical_tv"] < 0.5), None)
        if sr:
            o["onset_I_0.05"] = next((r["iteration"] for r in sr if r["I_norm"] >= 0.05), None); o["onset_I_0.25"] = next((r["iteration"] for r in sr if r["I_norm"] >= 0.25), None)
            o["final_I_norm"] = sr[-1]["I_norm"]; o["final_eff18"] = sr[-1]["eff_clones_per_symbol"].get("8"); o["final_unused"] = sr[-1]["near_unused"]
            o["I_at_250"] = next((r["I_norm"] for r in sr if r["iteration"] == 250), None); o["I_at_500"] = next((r["I_norm"] for r in sr if r["iteration"] == 500), None)
        if D:
            hd = [r for r in D if r.get("heldout_student_nll_bits") is not None]
            if hd:
                o["final_heldout_nll_bits"] = hd[-1]["heldout_student_nll_bits"]; o["final_heldout_purity"] = hd[-1]["heldout_student_filtered_clone_purity"]
            o["first_c_negative"] = next((r["iteration"] for r in D if r["iteration"] > 0 and r.get("c", 0) < 0), None)
        if L:
            o["min_lam_nll"] = min(d["lam"]["nll"]["neg"][0] for d in L); o["lam_nll_at_250"] = next((d["lam"]["nll"]["neg"][0] for d in L if d["iteration"] == 250), None)
        r = SP.get(f"{arm}|0")
        if r:
            o["tau"] = r["tau_lower"]; o["peak_excursion_it"] = r["its"][int(np.argmax(r["excursion"]))]
        T = jload(TI / f"ema_sweep/teacher_{arm}.json")
        if T:
            o["teacher_param_dist_250"] = next((x["param_dist"] for x in T["rows"] if x["iteration"] == 250), None)
        out[arm] = o
    (FIG.parent / "summary.json").write_text(json.dumps(out, indent=1)); return out


def fig_summary(Sm):
    keys = (("onset_I_0.05", "differentiation onset: first it with I/H >= 0.05", "log"), ("onset_I_0.25", "first it with I/H >= 0.25", "log"),
            ("final_I_norm", "final I(Z;S|X) / H(S|X)", None), ("final_heldout_tv", "final held-out physical TV", None), ("final_canonical_tv", "final canonical TV", None),
            ("final_heldout_nll_bits", "final held-out NLL (bits)", "log"), ("final_eff18", "final effective clones (18-clone symbol)", None), ("tau", "trajectory tortuosity tau", None),
            ("min_lam_nll", "most negative H_NLL eigenvalue over training", None), ("first_c_negative", "first iteration with c < 0", "log"),
            ("teacher_param_dist_250", "teacher-student distance at it 250", None), ("first_canon_below_0.5", "first it with canonical TV < 0.5", "log"))
    fig, axs = plt.subplots(3, 4, figsize=(22, 13), layout="constrained"); axs = axs.ravel()
    for ax, (k, t, sc) in zip(axs, keys):
        xs = [(HALF[a], Sm[a].get(k)) for a, b in BETAS if Sm.get(a, {}).get(k) is not None]
        if xs:
            ax.plot([x for x, _ in xs], [y for _, y in xs], "-", color=_cm(0.75), lw=1.2, zorder=1)
            for a, b in BETAS:
                if Sm.get(a, {}).get(k) is not None:
                    ax.scatter([HALF[a]], [Sm[a][k]], color=STYLE[a]["color"], s=55, zorder=3, edgecolor="k", lw=.5)
        for a in ("nll", "ofull"):
            if Sm.get(a, {}).get(k) is not None and not (a == "ofull" and k == "teacher_param_dist_250"):   # oracle log T has near-zero entries
                ax.axhline(Sm[a][k], **{**STYLE[a], "lw": 1.2})
        ax.set_title(t, fontsize=9); ax.set_xlabel("teacher half-life h (Adam steps; beta = 2^(-1/h), beta = 0 at h = 0)"); ax.set_xscale("symlog", linthresh=1); ax.set_xlim(-0.2, 220); ax.grid(alpha=.25, lw=.5)
        if sc and xs and all(y > 0 for _, y in xs):
            ax.set_yscale(sc)
    axs[0].legend(handles=[plt.Line2D([], [], **STYLE["nll"]), plt.Line2D([], [], **STYLE["ofull"])], fontsize=7.5)
    fig.suptitle("Summary vs teacher half-life (seed 0; points = sweep arms incl. existing h = 40; lines = NLL / oracle baselines). Missing points: not yet computed.", fontsize=11)
    fig.savefig(FIG / "tve7_summary_vs_beta.png", dpi=95); plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True); E = jload(TI / "eval.json") or {}
    for f in (lambda: fig_training(E), fig_differentiation, fig_teacher, fig_hessian, fig_trajectories, fig_landscapes, fig_joint, fig_perm, lambda: fig_summary(summary(E))):
        try:
            f()
        except Exception as e:                                                       # one broken panel must not block the rest
            import traceback; print("figure failed:", repr(e)); traceback.print_exc()
    print("rendered", sorted(p.name for p in FIG.glob("tve*.png")))


if __name__ == "__main__":
    main()
