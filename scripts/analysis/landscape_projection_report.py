"""Figures for the ground-truth dynamics reference by transition projection (scripts/jax_landscape_projection.py).

q1 landscapes of the projected TVs on the joint PC1-2 plane (+ paths, evolving teacher minima, ground-truth dynamics
   minima), q2 actual checkpoints vs projections, q3 teacher minima vs the ground-truth dynamics optimum, q4 gradient
   alignment, q5 curvature, q6 aggregation diagnostics, q7 H_soft Lanczos, validation.md.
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
import landscape_metric_report as mr  # noqa: E402

EVO, GD = mr.EVO, mr.GD; PR = GD / "projection"; FIG = mr.LAND / "figures" / "projection"
RUNC, INK, INK2 = mr.RUNC, mr.INK, mr.INK2
WIN = (150, 500)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / f"{name}.png", dpi=115); plt.close(fig); print("wrote", name)


def shade(ax):
    ax.axvspan(*WIN, color="#f2c94c", alpha=.18, lw=0); ax.set_xscale("symlog", linthresh=10)


def load():
    L = dict(np.load(PR / "landscape_dense.npz")); J = json.loads((PR / "landscape_dense.json").read_text())
    C = {r: json.loads((PR / f"checkpoints_{r}.json").read_text()) for r in ("nll", "jepa")}
    Gc = {r: json.loads((GD / f"checkpoints_{r}.json").read_text()) for r in ("nll", "jepa")}
    return L, J, C, Gc


def gt_minima(L, J):
    out = {}
    for k in ("canonical_tv", "soft_tv", "heldout_tv", "canonical_nonself_tv"):
        i, j = np.unravel_index(np.nanargmin(L[k]), L[k].shape); out[k] = (L["ga"][i], L["gb"][j], L[k][i, j])
    best = min(J["minima"], key=lambda m: m["f"]); out["soft_continuous"] = (*best["x"], best["f"])
    return out


def teacher_minima(J, run, kind="ema", obj="jepa"):
    D = {k.split(":", 1)[1]: v for k, v in J["at_teacher_minima"].items() if k.startswith(run + ":")}
    its = sorted(int(k.split("@")[1].split("|")[0]) for k in D if k.startswith(f"{kind}@") and k.endswith(f"|{obj}"))
    return its, [D[f"{kind}@{i}|{obj}"] for i in its]


# ------------------------------------------------------------------ q1 landscapes
def fig_landscapes(L, J):
    Z = dict(np.load(EVO / "pca.npz")); M = gt_minima(L, J); ga, gb = L["ga"], L["gb"]
    panels = [("canonical_tv", "canonical projected action TV (primary)"), ("soft_tv", "soft projected action TV"),
              ("heldout_tv", "held-out hard projected action TV"), ("canonical_nonself_tv", "canonical TV without self-transitions"),
              ("soft_minus_canonical", "soft TV - canonical TV"), ("canonical_coverage", "canonical state coverage (higher = better)")]
    fig, axs = plt.subplots(2, 3, figsize=(17, 10.5), layout="constrained")
    for ax, (k, lab) in zip(axs.ravel(), panels):
        F = L["soft_tv"] - L["canonical_tv"] if k == "soft_minus_canonical" else L[k]
        cmap = "RdBu_r" if k == "soft_minus_canonical" else ("viridis" if "coverage" in k else "viridis_r")
        kw = dict(vmin=-np.nanmax(abs(F)), vmax=np.nanmax(abs(F))) if k == "soft_minus_canonical" else {}
        cs = ax.contourf(ga, gb, F.T, levels=16, cmap=cmap, **kw); ax.contour(ga, gb, F.T, levels=16, colors=INK, linewidths=.15)
        mr.overlay(ax, Z)
        ax.plot(*M["canonical_tv"][:2], "*", color="#f47230", ms=15, mec="white", label=f"canonical-TV minimum (grid) {M['canonical_tv'][2]:.3f}")
        ax.plot(*M["soft_continuous"][:2], "P", color="#d63384", ms=11, mec="white", label=f"soft-TV minimum (continuous) {M['soft_continuous'][2]:.3f}")
        ax.set_title(lab, fontsize=8.5); fig.colorbar(cs, ax=ax, shrink=.8); ax.set_aspect("equal"); ax.grid(False)
        ax.set_xlim(ga[0], ga[-1]); ax.set_ylim(gb[0], gb[-1])
    axs[0, 0].legend(loc="lower left", fontsize=6.5)
    fig.suptitle("Ground-truth dynamics landscapes on the joint PC1-PC2 plane (61 x 61 points, alignment recomputed at every point; "
                 "lines = projected students, squares = in-plane minima of the evolving teacher's JEPA objective)", fontsize=9.5)
    save(fig, "q1_projected_tv_landscapes")
    return M


# ------------------------------------------------------------------ q2 checkpoints
def fig_checkpoints(C):
    rows = json.load(open(GD / "metrics_coarse.json")); st = {}
    for r in rows:
        if not r["label"].startswith("grid"):
            kind, run, it = r["label"].split(":"); st.setdefault((kind, run), {})[int(it)] = r
    fig, axs = plt.subplots(2, 4, figsize=(19, 8.5), layout="constrained")
    tvs = [("canonical_tv", "mono_analytical_canonical_action_tv", "canonical TV (primary)"),
           ("soft_tv", "mono_analytical_soft_tv", "soft TV"), ("heldout_tv", "mono_analytical_heldout_hard_tv", "held-out hard TV"),
           ("canonical_nonself_tv", "mono_analytical_canonical_nonself_tv", "canonical TV without self-transitions")]
    for ax, (k, sk, lab) in zip(axs[0], tvs):
        for run in ("nll", "jepa"):
            its = [r["iteration"] for r in C[run]]; ax.plot(its, [r["evaluation"][k] for r in C[run]], "-o", ms=2.5, color=RUNC[run], label=f"{run.upper()} actual")
            ax.plot(its, [st[("proj", run)][i][sk] for i in its], ":", color=RUNC[run], lw=1.2, label=f"{run.upper()} at PC1-2 projection")
        if k == "soft_tv":
            ax.axhline(0.0302, color=INK2, lw=.8, ls="--", label="true model (filtering floor)")
        shade(ax); ax.set_title(lab); ax.set_xlabel("iteration")
    axs[0, 0].legend()
    comp = [("top_purity", "purity"), ("top_pos_info_frac", "concentration (position-information fraction)"),
            ("top_state_coverage", "state coverage"), ("open4_mono_calibsoft_position_accuracy", "open-loop position accuracy h=1 (thin) / 4 (thick)")]
    for ax, (k, lab) in zip(axs[1], comp):
        for run in ("nll", "jepa"):
            its = sorted(st[("actual", run)])
            ax.plot(its, [st[("actual", run)][i].get(k, np.nan) for i in its], "-o", ms=2.5, lw=1.8, color=RUNC[run], label=run.upper())
            if k.startswith("open4"):
                ax.plot(its, [st[("actual", run)][i].get("open1_mono_calibsoft_position_accuracy", np.nan) for i in its], "-", lw=.8, color=RUNC[run])
        shade(ax); ax.set_title(lab); ax.set_xlabel("iteration")
    axs[1, 0].legend()
    fig.suptitle("Actual checkpoints (solid, independent of PCA) vs their PC1-PC2 projections (dotted); shaded = 150-500 divergence window", fontsize=10)
    save(fig, "q2_checkpoints")


# ------------------------------------------------------------------ q3 teacher minima vs ground-truth optimum
def fig_teacher_vs_gt(J, M, C, Gc):
    fig, axs = plt.subplots(1, 4, figsize=(20, 4.8), layout="constrained")
    for run in ("nll", "jepa"):
        for obj, ls in (("jepa", "-"), ("lat", "--")):
            its, D = teacher_minima(J, run, obj=obj)
            for ax, key in ((axs[0], "canonical_tv"), (axs[1], "soft_continuous")):
                d = [np.hypot(x["a"] - M[key][0], x["b"] - M[key][1]) for x in D]
                ax.plot(its, d, ls, color=RUNC[run], lw=1.4, label=f"{run.upper()} run, teacher minimum ({'NLL + latent' if obj == 'jepa' else 'latent'})")
            axs[2].plot(its, [x["canonical_tv"] for x in D], ls, color=RUNC[run], lw=1.3, label=f"{run.upper()} teacher minimum ({obj})")
            axs[3].plot(its, [x["soft_tv"] for x in D], ls, color=RUNC[run], lw=1.3)
        its = [r["iteration"] for r in Gc[run]]; P = np.array([r["proj"] for r in Gc[run]])
        for ax, key in ((axs[0], "canonical_tv"), (axs[1], "soft_continuous")):
            ax.plot(its, np.hypot(P[:, 0] - M[key][0], P[:, 1] - M[key][1]), ":", color=RUNC[run], lw=1.6, label=f"{run.upper()} projected student")
        axs[2].plot(its, [r["evaluation"]["canonical_tv"] for r in C[run]], ":", color=RUNC[run], lw=1.8, label=f"{run.upper()} actual student")
        axs[3].plot(its, [r["evaluation"]["soft_tv"] for r in C[run]], ":", color=RUNC[run], lw=1.8)
    axs[0].set_title(f"distance to the in-plane canonical-TV minimum ({M['canonical_tv'][0]:.0f}, {M['canonical_tv'][1]:.0f})")
    axs[1].set_title(f"distance to the in-plane soft-TV minimum ({M['soft_continuous'][0]:.0f}, {M['soft_continuous'][1]:.0f})")
    axs[2].set_title("canonical TV at teacher minima vs actual student"); axs[3].set_title("soft TV at teacher minima vs actual student")
    axs[2].axhline(M["canonical_tv"][2], color="#f47230", lw=.8, label="best sampled in-plane"); axs[3].axhline(M["soft_continuous"][2], color="#d63384", lw=.8)
    axs[2].axhline(0, color=INK, lw=.8, label="true model (off-plane)"); axs[3].axhline(0.0302, color=INK, lw=.8)
    for ax in axs:
        shade(ax); ax.set_xlabel("iteration (teacher)")
    axs[0].set_ylabel("PC units"); axs[0].legend(fontsize=6); axs[2].legend(fontsize=6)
    fig.suptitle("Do the evolving teacher's in-plane minima move towards the ground-truth dynamics optimum?", fontsize=10)
    save(fig, "q3_teacher_minima_vs_gt")


# ------------------------------------------------------------------ q4 gradients
def fig_gradients(C):
    fig, axs = plt.subplots(2, 3, figsize=(17, 8.5), layout="constrained")
    for row, run in enumerate(("nll", "jepa")):
        R = C[run]; its = [r["iteration"] for r in R]
        c = lambda a, b: [r["cos"].get(f"{min(a, b)}|{max(a, b)}", np.nan) for r in R]     # noqa: E731
        ax = axs[row, 0]
        for g, col, lab in (("nll", "#257de0", "NLL"), ("lat_evolving", "#00b894", "latent, evolving teacher"),
                            ("lat_self", "#8e44ad", "latent, own smoothed posterior"), ("lat_jepa_teacher@5000", "#f47230", "latent, final JEPA teacher"),
                            ("jepa_evolving", INK, "JEPA (NLL + latent, evolving)")):
            ax.plot(its, c("gt_soft_full", g), "-", color=col, lw=1.4, label=lab); ax.plot(its, c("gt_canonical", g), ":", color=col, lw=1.2)
        ax.axhline(0, color=INK2, lw=.6); ax.set_title(f"{run.upper()} run: cos(grad ground truth, grad objective)\nsolid = soft (full), dotted = canonical")
        ax = axs[row, 1]
        ax.plot(its, c("gt_soft_full", "gt_soft_frozen"), color="#d63384", label="soft full vs soft frozen-alignment")
        ax.plot(its, c("gt_soft_full", "gt_canonical"), color="#f47230", label="soft full vs canonical")
        ax.plot(its, c("gt_canonical", "gt_heldout"), color="#8e44ad", label="canonical vs held-out hard")
        ax.plot(its, [r["norms"]["gt_soft_frozen"] / r["norms"]["gt_soft_full"] for r in R], "--", color=INK2, label="|frozen| / |full|")
        ax.axhline(0, color=INK2, lw=.6); ax.set_title("ground-truth gradients: alignment dependence"); ax.set_ylim(-1.05, 2)
        ax = axs[row, 2]
        for v, ls in (("adam", "-"), ("step_next", ":")):
            for g, col in (("gt_canonical", "#f47230"), ("gt_soft_full", "#d63384")):
                ax.plot(its, [r["descent"].get(v, {}).get(g, np.nan) for r in R], ls, color=col, lw=1.3, label=f"{g} along {v}")
        ax.axhline(0, color=INK2, lw=.6); ax.set_yscale("symlog", linthresh=1e-4)
        ax.set_title("ground-truth descent rate along the actual update (>0 = improves)")
        for a in axs[row]:
            shade(a); a.set_xlabel("iteration")
        axs[row, 0].legend(fontsize=6); axs[row, 1].legend(fontsize=6); axs[row, 2].legend(fontsize=6)
    save(fig, "q4_gradient_alignment")


# ------------------------------------------------------------------ q5 curvature
def fig_curvature(C):
    from scipy.stats import spearmanr
    dirs = ("pc1", "pc2", "div_pc1", "nll_neg1", "jepa_neg1", "jepa_top1", "-g_gt_soft_full", "step_next")
    objs = (("gt_soft_full", "#d63384", "-"), ("gt_soft_frozen", "#d63384", ":"), ("gt_canonical", "#f47230", "-"),
            ("lat_evolving", "#00b894", "-"), ("nll", "#257de0", "-"), ("jepa_evolving", INK, "--"))
    fig, axs = plt.subplots(2, 5, figsize=(22, 8.5), layout="constrained")
    for row, run in enumerate(("nll", "jepa")):
        R = C[run]; its = [r["iteration"] for r in R]
        for ax, d in zip(axs[row, :4], dirs[::2] if row == 0 else dirs[1::2]):
            for o, col, ls in objs:
                ax.plot(its, [r["curvature"].get(d, {}).get(o, np.nan) for r in R], ls, color=col, lw=1.2, label=o)
            ax.set_yscale("symlog", linthresh=1e-6); ax.axhline(0, color=INK2, lw=.6); shade(ax); ax.set_title(f"{run.upper()} run: curvature along {d}")
        ax = axs[row, 4]
        for o, col in (("lat_evolving", "#00b894"), ("nll", "#257de0"), ("jepa_evolving", INK), ("lat_self", "#8e44ad")):
            rho = []
            for r in R:
                ks = [k for k in r["curvature"] if not k.startswith("-g") and k not in ("adam", "step_next")]
                rho.append(spearmanr([r["curvature"][k]["gt_soft_full"] for k in ks], [r["curvature"][k][o] for k in ks])[0])
            ax.plot(its, rho, color=col, lw=1.4, label=o)
        ax.axhline(0, color=INK2, lw=.6); shade(ax); ax.set_ylim(-1, 1)
        ax.set_title(f"{run.upper()}: Spearman over 17 fixed directions,\nsoft ground-truth curvature vs objective curvature")
        axs[row, 0].legend(fontsize=6); axs[row, 4].legend(fontsize=6)
    save(fig, "q5_curvature")


# ------------------------------------------------------------------ q6 aggregation
def fig_aggregation(C):
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), layout="constrained")
    for run in ("nll", "jepa"):
        R = C[run]; its = [r["iteration"] for r in R]; E = [r["evaluation"] for r in R]
        axs[0].plot(its, [e["soft_disagg"] - e["soft_tv"] for e in E], "-", color=RUNC[run], label=f"{run.upper()} soft")
        axs[0].plot(its, [e["canonical_disagg"] - e["canonical_tv"] for e in E], ":", color=RUNC[run], label=f"{run.upper()} canonical")
        axs[1].plot(its, [e["two_step_tv_projected"] for e in E], "-", color=RUNC[run], label=f"{run.upper()} project(T T)")
        axs[1].plot(its, [e["two_step_tv_composed"] for e in E], ":", color=RUNC[run], label=f"{run.upper()} P P (composed projections)")
        axs[2].plot(its, [e["two_step_tv_projected"] - e["two_step_tv_composed"] for e in E], "-", color=RUNC[run], label=run.upper())
    axs[0].set_title("aggregation gap: per-latent TV - aggregated TV\n(error cancelled by averaging latents of the same cell)")
    axs[1].set_title("two-step TV: projected two-step model vs composed one-step projections")
    axs[2].set_title("homomorphism defect (two-step): latent errors invisible to one-step TV")
    for ax in axs:
        shade(ax); ax.set_xlabel("iteration"); ax.legend(fontsize=6); ax.axhline(0, color=INK2, lw=.6)
    save(fig, "q6_aggregation")


def fig_lanczos():
    f = PR / "lanczos_gt.json"
    if not f.exists():
        return
    R = json.loads(f.read_text()); keys = list(R)
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.6), layout="constrained")
    for k in keys:
        run = k.split("@")[0]; it = int(k.split("@")[1]); ls = {250: ":", 500: "--", 1000: "-.", 5000: "-"}.get(it, "-")
        axs[0].plot(range(1, 11), R[k]["top"], ls, color=RUNC[run], label=k); axs[0].plot(range(1, 11), R[k]["neg"], ls, color=RUNC[run])
    axs[0].set_yscale("symlog", linthresh=1e-6); axs[0].set_title("H_soft (full derivative): 10 largest and 10 most negative Ritz values"); axs[0].legend(fontsize=6)
    labs = [l for l in R[keys[0]]["overlap"] if "random" not in l]
    M = np.array([[R[k]["overlap"][l] for l in labs] for k in keys])
    im = axs[1].imshow(M, cmap="viridis", vmin=0, vmax=max(.2, M.max())); axs[1].set_yticks(range(len(keys)), keys)
    axs[1].set_xticks(range(len(labs)), labs, rotation=70, fontsize=6); fig.colorbar(im, ax=axs[1])
    axs[1].set_title(f"overlap of H_soft edge subspaces with training-objective Ritz subspaces (random {R[keys[0]]['overlap']['gt_top10|random20']:.4f})")
    save(fig, "q7_lanczos_gt")


# ------------------------------------------------------------------ animation
def movie(L, J, C, M):
    """Per checkpoint: evolving teacher's JEPA landscape (left) vs the fixed canonical-TV landscape (middle), projected
    students and the teacher's in-plane minimum on both; right: canonical TV of actual student, projected student and
    teacher minimum over time with a cursor. Fixed plane, axes and colour scales."""
    import landscape_guidance_report as gr
    from PIL import Image
    Z, pl, S, Mg, _ = gr.data()
    a, b = pl["nll"]["a"], pl["nll"]["b"]; N = pl["nll"]["nll"]; its = [int(i) for i in pl["nll"]["its"]]
    Lj = gr.levels(np.stack([S[f"{r}:ema@{i}"] + N for r in ("nll", "jepa") for i in its]))
    ga, gb, F = L["ga"], L["gb"], L["canonical_tv"]; lvF = np.linspace(0.2, 1.0, 17)
    st = {}
    for r in json.load(open(GD / "metrics_coarse.json")):
        if r["label"].startswith("proj"):
            _, run, it = r["label"].split(":"); st[(run, int(it))] = r["mono_analytical_canonical_action_tv"]
    tm = {r: dict(zip(*teacher_minima(J, r, obj="jepa"))) for r in ("nll", "jepa")}
    out = FIG / "frames"; out.mkdir(parents=True, exist_ok=True); fr = []
    for k, it in enumerate(its):
        fig, axs = plt.subplots(2, 3, figsize=(20, 11.5), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.25, 1.1]))
        for row, r in enumerate(("nll", "jepa")):
            X = gr.minima_series(Mg, r, "ema", "jepa", its); p = Z[f"equal_joint_proj_{r}"][k, :2]
            ax = axs[row, 0]; T_ = S[f"{r}:ema@{it}"] + N
            ax.contourf(a, b, T_.T, levels=Lj, cmap="viridis_r", extend="both"); ax.contour(a, b, T_.T, levels=Lj, colors=INK, linewidths=.2)
            ax.set_title(f"{r.upper()} run: NLL + latent KL, teacher frozen at {it}", fontsize=8.5)
            ax2 = axs[row, 1]
            cs = ax2.contourf(ga, gb, F.T, levels=lvF, cmap="viridis_r", extend="both"); ax2.contour(ga, gb, F.T, levels=lvF, colors=INK, linewidths=.15)
            ax2.set_title("ground-truth dynamics: canonical projected action TV (fixed)", fontsize=8.5)
            if row == 0:
                fig.colorbar(cs, ax=ax2, shrink=.75, label="canonical TV")
            for ax in (ax, ax2):
                ax.grid(False); gr.paths(ax, Z, upto=it, labels=False)
                ax.plot(X[:k + 1, 0], X[:k + 1, 1], "-", color="#f47230", lw=1.3)
                ax.plot(*X[k, :2], "o", color="#f47230", ms=10, mec="white", mew=1.4, label="teacher's in-plane JEPA minimum")
                ax.annotate("", xy=X[k, :2], xytext=p, arrowprops=dict(arrowstyle="-|>", color="white", lw=1.4))
                ax.plot(*M["canonical_tv"][:2], "*", color="#f47230", ms=16, mec="white", label=f"in-plane canonical-TV minimum ({M['canonical_tv'][2]:.3f})")
                ax.set_aspect("equal")
            ax2.set_xlim(ga[0], ga[-1]); ax2.set_ylim(gb[0], gb[-1])
            ax = axs[row, 2]; R = C[r]; xs = [x["iteration"] for x in R]
            ax.plot(xs, [x["evaluation"]["canonical_tv"] for x in R], "-", color=RUNC[r], lw=1.8, label="actual student")
            ax.plot(xs, [st[(r, i)] for i in xs], ":", color=RUNC[r], lw=1.6, label="projected student")
            ax.plot(xs, [tm[r][i]["canonical_tv"] for i in xs], "-", color="#f47230", lw=1.4, label="teacher's in-plane minimum")
            ax.axhline(M["canonical_tv"][2], color="#f47230", lw=.7, ls="--", label="best in-plane"); ax.axhline(0, color=INK, lw=.7, label="true model (off-plane)")
            ax.axvline(max(it, .5), color=INK, lw=1); shade(ax); ax.set_ylim(-.02, 1.02)
            ax.plot(it, tm[r][it]["canonical_tv"], "o", color="#f47230", ms=8, mec="white"); ax.plot(it, st[(r, it)], "o", color=RUNC[r], ms=7, mec="white")
            ax.set_title(f"{r.upper()} run: canonical TV (lower = closer to the true dynamics)", fontsize=8.5); ax.set_xlabel("iteration")
        axs[0, 1].legend(fontsize=6.5, loc="lower left"); axs[0, 2].legend(fontsize=6.5, loc="lower left")
        fig.suptitle(f"iteration {it}: does the evolving teacher's basin point towards the true dynamics? "
                     "(joint PC1×PC2 plane, fixed axes and colour scales; arrow = projected student → teacher minimum)", fontsize=10.5)
        q = out / f"it={it:05d}.png"; fig.savefig(q, dpi=70); plt.close(fig); fr.append(q)
    frames = [Image.open(q).convert("P", palette=Image.Palette.ADAPTIVE, colors=255) for q in fr]; dur = [1000] * len(frames); dur[-1] = 3000
    frames[0].save(FIG / "teacher_vs_ground_truth.gif", save_all=True, append_images=frames[1:], duration=dur, loop=0, optimize=True)
    print("wrote teacher_vs_ground_truth.gif")


def write_validation(M, J):
    V = json.loads((PR / "validation.json").read_text()); E = json.loads((GD / "metrics_validation.json").read_text())
    L = ["| quantity | value |", "|---|---|"]
    for k, v in V["vs_established"].items():
        L.append(f"| JAX vs established evaluator, {k} ({v['n']} points) | max abs diff {v['max_abs']:.1e} (worst: {v['worst'][1] if v['worst'] else '-'}) |")
    for k, v in V["true_model"].items():
        L.append(f"| true model {k}: canonical / held-out / soft TV | {v['canonical_tv']:.2e} / {v['heldout_tv']:.2e} / {v['soft_tv']:.2e} |")
    for r in E:
        L.append(f"| established evaluator, {r['label']}: canonical / held-out / soft TV, purity | {r['mono_analytical_canonical_action_tv']:.4g} / "
                 f"{r['mono_analytical_heldout_hard_tv']:.4g} / {r['mono_analytical_soft_tv']:.4g}, {r['top_purity']:.4f} |")
    for k, v in V["permutation_max_abs"].items():
        L.append(f"| within-observation clone permutations (5), {k}: max change canonical / held-out / soft TV | "
                 f"{v['canonical_tv']:.1e} / {v['heldout_tv']:.1e} / {v['soft_tv']:.1e} |")
    for k in ("canonical_tv", "soft_continuous", "heldout_tv"):
        L.append(f"| best sampled in-plane {k} | {M[k][2]:.4f} at ({M[k][0]:.1f}, {M[k][1]:.1f}) |")
    FIG.mkdir(parents=True, exist_ok=True); (FIG / "validation.md").write_text("\n".join(L) + "\n"); print("wrote validation.md")


def main():
    L, J, C, Gc = load()
    M = fig_landscapes(L, J); fig_checkpoints(C); fig_teacher_vs_gt(J, M, C, Gc); fig_gradients(C); fig_curvature(C)
    fig_aggregation(C); fig_lanczos(); write_validation(M, J); movie(L, J, C, M)
    print(json.dumps({k: [round(float(x), 4) for x in v] for k, v in M.items()}))



# ================================================================== ground-truth transition NLL (stage gtnll)
def gtnll_load():
    F = dict(np.load(PR / "gtnll_dense.npz")); J = json.loads((PR / "gtnll.json").read_text()); return F, J


def canonical_key(F):
    """Floor-free canonical NLL if no grid point puts zero probability on a true target, else the 1e-12 floor."""
    return "canonical_nll_floor=0" if np.isfinite(F["canonical_nll_floor=0"]).all() else "canonical_nll_floor=1e-12"


def surfaces(F):
    ck = canonical_key(F)
    S = [("obs_nll", "observation NLL (training sequence, nats/step)"),
         (ck, "canonical ground-truth transition NLL (nats)"), ("soft_nll_floor=0", "soft ground-truth transition NLL (nats)"),
         ("canonical_tv", "canonical projected transition TV")]
    for t in ("jepa@250", "jepa@1000", "jepa@5000", "nll@5000"):
        S.append((f"lat_{t}", f"latent KL, {t.replace('@', ' teacher @')}"))
    for t in ("jepa@250", "jepa@1000", "jepa@5000", "nll@5000"):
        S.append((f"jepa_{t}", f"JEPA = obs NLL + latent, {t.replace('@', ' teacher @')}"))
    return S


def local_geometry(ga, gb, Z, i, j, h=3):
    """Quadratic fit in a (2h+1)^2 window around (i, j): curvature eigenvalues and orientation of the major axis."""
    I = range(max(i - h, 0), min(i + h + 1, len(ga))); Jr = range(max(j - h, 0), min(j + h + 1, len(gb)))
    X = np.array([[ga[p] - ga[i], gb[q] - gb[j]] for p in I for q in Jr]); y = np.array([Z[p, q] for p in I for q in Jr])
    A = np.c_[np.ones(len(X)), X, X[:, 0] ** 2 / 2, X[:, 0] * X[:, 1], X[:, 1] ** 2 / 2]
    c = np.linalg.lstsq(A, y, rcond=None)[0]; H = np.array([[c[3], c[4]], [c[4], c[5]]]); lam, V = np.linalg.eigh(H)
    return lam, float(np.degrees(np.arctan2(V[1, 0], V[0, 0])) % 180)


def fig_gtnll_contours(F):
    Z = dict(np.load(EVO / "pca.npz")); ga, gb = F["ga"], F["gb"]; S = surfaces(F); geo = {}
    mins = {}
    for k, _ in S:
        i, j = np.unravel_index(np.nanargmin(F[k]), F[k].shape); mins[k] = (i, j)
    ref = [(S[0][0], "o", "#ffffff", "obs-NLL min"), (S[1][0], "*", "#f47230", "canonical GT-NLL min"),
           (S[2][0], "P", "#d63384", "soft GT-NLL min"), ("canonical_tv", "X", "#ffd400", "canonical-TV min")]
    fig, axs = plt.subplots(3, 4, figsize=(21, 15), layout="constrained")
    for ax, (k, lab) in zip(axs.ravel(), S):
        Fk = F[k]; lv = np.unique(np.nanmin(Fk) + (np.nanpercentile(Fk, 97) - np.nanmin(Fk)) * np.linspace(0, 1, 20) ** 2)
        cs = ax.contourf(ga, gb, Fk.T, levels=lv, cmap="viridis_r", extend="max"); ax.contour(ga, gb, Fk.T, levels=lv, colors=INK, linewidths=.15)
        mr.overlay(ax, Z)
        for rk, mk, col, rl in ref:
            i, j = mins[rk]; ax.plot(ga[i], gb[j], mk, color=col, ms=12 if mk == "*" else 9, mec=INK, mew=.8, label=rl)
        i, j = mins[k]; lam, ang = local_geometry(ga, gb, Fk, i, j); geo[k] = dict(a=float(ga[i]), b=float(gb[j]), f=float(Fk[i, j]),
                                                                                  edge=bool(i in (0, len(ga) - 1) or j in (0, len(gb) - 1)),
                                                                                  curv=lam.tolist(), major_axis_deg=ang)
        ax.set_title(f"{lab}\nmin {Fk[i, j]:.3g} at ({ga[i]:.0f}, {gb[j]:.0f}){' — on the box edge' if geo[k]['edge'] else ''}", fontsize=8)
        fig.colorbar(cs, ax=ax, shrink=.75); ax.set_aspect("equal"); ax.grid(False); ax.set_xlim(ga[0], ga[-1]); ax.set_ylim(gb[0], gb[-1])
    axs[0, 0].legend(fontsize=6, loc="lower left")
    fig.suptitle("Observation NLL and JEPA landscapes vs the NLL we would obtain if physical transitions were observable "
                 "(joint PC1-PC2, 61 x 61; lines = projected students, squares = evolving-teacher JEPA minima)", fontsize=10.5)
    save(fig, "r1_gt_nll_contours")
    (FIG / "r_minima_geometry.json").write_text(json.dumps(geo, indent=1))
    return geo


def fig_gtnll_3d(F):
    from scipy.interpolate import RegularGridInterpolator
    Z = dict(np.load(EVO / "pca.npz")); ga, gb = F["ga"], F["gb"]; S = surfaces(F); S = [S[i] for i in (0, 1, 2, 3, 5, 9, 6, 10)]
    A, B = np.meshgrid(ga, gb, indexing="ij")
    fig = plt.figure(figsize=(22, 11), layout="constrained")
    for n_, (k, lab) in enumerate(S):
        ax = fig.add_subplot(2, 4, n_ + 1, projection="3d"); Fk = F[k]; top = np.nanpercentile(Fk, 97); Fc = np.minimum(Fk, top)
        ax.plot_surface(A, B, Fc, cmap="viridis_r", linewidth=0, antialiased=True, alpha=.85, rstride=1, cstride=1)
        f = RegularGridInterpolator((ga, gb), Fc, bounds_error=False, fill_value=np.nan)
        for r in ("nll", "jepa"):
            xy = Z[f"equal_joint_proj_{r}"][:, :2]; ax.plot(xy[:, 0], xy[:, 1], f(xy) + .01 * (top - np.nanmin(Fk)), "-o", color=RUNC[r], ms=2, lw=2)
        i, j = np.unravel_index(np.nanargmin(Fk), Fk.shape); ax.scatter([ga[i]], [gb[j]], [Fk[i, j]], marker="*", s=160, color="#f47230", edgecolor=INK)
        ax.set_title(lab, fontsize=8); ax.view_init(elev=38, azim=-125); ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    fig.suptitle("3-D surfaces (clipped at the 97th percentile; ★ = in-plane minimum; lines = projected students lifted onto each surface)", fontsize=10.5)
    save(fig, "r2_gt_nll_surfaces_3d")


def fig_gtnll_checkpoints(F, J):
    CK = J["checkpoints"]; fig, axs = plt.subplots(1, 4, figsize=(21, 4.8), layout="constrained")
    Gc = {r: json.loads((GD / f"checkpoints_{r}.json").read_text()) for r in ("nll", "jepa")}
    for r in ("nll", "jepa"):
        its = sorted(int(k.split(":")[2]) for k in CK if k.startswith(f"actual:{r}:"))
        for ax, m, key in ((axs[0], "canonical", "nll_floor=1e-12"), (axs[1], "soft", "nll_floor=0")):
            ax.plot(its, [CK[f"actual:{r}:{i}"][m][key] for i in its], "-o", ms=2.5, color=RUNC[r], label=f"{r.upper()} actual")
            ax.plot(its, [CK[f"proj:{r}:{i}"][m][key] for i in its], ":", color=RUNC[r], lw=1.5, label=f"{r.upper()} projected")
        axs[2].plot(its, [CK[f"actual:{r}:{i}"]["canonical"]["zero_mass"] for i in its], "-o", ms=2.5, color=RUNC[r], label=f"{r.upper()} actual")
        axs[2].plot(its, [CK[f"proj:{r}:{i}"]["canonical"]["zero_mass"] for i in its], ":", color=RUNC[r])
        axs[3].plot(its, [x["values"]["nll"] for x in Gc[r]], "-o", ms=2.5, color=RUNC[r], label=f"{r.upper()} observation NLL (actual)")
    axs[0].set_title("canonical ground-truth NLL (floor 1e-12), nats"); axs[1].set_title("soft ground-truth NLL, nats")
    axs[1].axhline(0.0312, color=INK2, ls="--", lw=.8, label="true model (filtering floor)")
    axs[2].set_title("canonical: occupancy mass with zero probability on the true target"); axs[3].set_title("observation NLL (training sequence), nats/step")
    for ax in axs:
        shade(ax); ax.set_xlabel("iteration"); ax.legend(fontsize=6)
    axs[0].set_yscale("log"); axs[1].set_yscale("log")
    save(fig, "r3_gt_nll_checkpoints")


def fig_gtnll_floor(F, J):
    ga, gb = F["ga"], F["gb"]; fl = ["canonical_nll_finite_rows"] + [k for k in F if k.startswith("canonical_nll_floor=") and k != "canonical_nll_floor=0"]
    fig, axs = plt.subplots(1, len(fl) + 1, figsize=(5 * (len(fl) + 1), 4.6), layout="constrained")
    Z = dict(np.load(EVO / "pca.npz"))
    cs = axs[0].contourf(ga, gb, F["canonical_zero_mass"].T, levels=12, cmap="magma_r"); fig.colorbar(cs, ax=axs[0], shrink=.8)
    axs[0].set_title("canonical: occupancy mass with P(true target) = 0", fontsize=8); mr.overlay(axs[0], Z, mins=False)
    for ax, k in zip(axs[1:], fl):
        Fk = F[k]; lv = np.unique(np.nanmin(Fk) + (np.nanpercentile(Fk, 97) - np.nanmin(Fk)) * np.linspace(0, 1, 20) ** 2)
        c2 = ax.contourf(ga, gb, Fk.T, levels=lv, cmap="viridis_r", extend="max"); fig.colorbar(c2, ax=ax, shrink=.8); mr.overlay(ax, Z, mins=False)
        i, j = np.unravel_index(np.nanargmin(Fk), Fk.shape); ax.plot(ga[i], gb[j], "*", color="#f47230", ms=13, mec=INK)
        ax.set_title(f"canonical GT NLL, {'finite rows only (conditional, no floor)' if 'finite' in k else k.split('_')[-1]}\nmin {Fk[i, j]:.3g} at ({ga[i]:.0f}, {gb[j]:.0f})", fontsize=8)
    for ax in axs:
        ax.set_aspect("equal"); ax.grid(False)
    fig.suptitle("Sensitivity of the canonical ground-truth NLL to the probability floor", fontsize=10)
    save(fig, "r4_gt_nll_floor_sensitivity")


def gtnll_main():
    F, J = gtnll_load(); geo = fig_gtnll_contours(F); fig_gtnll_3d(F); fig_gtnll_checkpoints(F, J); fig_gtnll_floor(F, J); gtnll_movie(F)
    print(json.dumps(geo, indent=0)); print(json.dumps(J["soft_minima"]))


def gtnll_movie(F):
    """Per checkpoint: evolving teacher's JEPA landscape (41 x 41 guidance plane, all 28 teachers) beside the fixed
    observation-NLL, soft and canonical ground-truth NLL surfaces (61 x 61); projected students, the teacher's in-plane
    JEPA minimum (with trail) and the fixed minima of each surface on every panel. Fixed axes and colour scales."""
    import landscape_guidance_report as gr
    from PIL import Image
    Z, pl, S, Mg, _ = gr.data()
    a, b = pl["nll"]["a"], pl["nll"]["b"]; N = pl["nll"]["nll"]; its = [int(i) for i in pl["nll"]["its"]]
    Lj = gr.levels(np.stack([S[f"{r}:ema@{i}"] + N for r in ("nll", "jepa") for i in its]))
    ga, gb = F["ga"], F["gb"]; ck = "canonical_nll_floor=1e-12"
    stat = [("obs_nll", "observation NLL (what is trained on)"), ("soft_nll_floor=0", "soft ground-truth transition NLL"),
            (ck, "canonical ground-truth transition NLL (floor 1e-12)")]
    lv = {k: np.unique(np.nanmin(F[k]) + (np.nanpercentile(F[k], 97) - np.nanmin(F[k])) * np.linspace(0, 1, 20) ** 2) for k, _ in stat}
    mins = {k: np.unravel_index(np.nanargmin(F[k]), F[k].shape) for k, _ in stat}
    marks = [("obs_nll", "o", "#ffffff", "observation-NLL min"), ("soft_nll_floor=0", "P", "#d63384", "soft GT-NLL min"),
             (ck, "*", "#f47230", "canonical GT-NLL min")]
    out = FIG / "frames_gtnll"; out.mkdir(parents=True, exist_ok=True); fr = []
    for k, it in enumerate(its):
        fig, axs = plt.subplots(2, 4, figsize=(22, 10.5), layout="constrained")
        for row, r in enumerate(("nll", "jepa")):
            X = gr.minima_series(Mg, r, "ema", "jepa", its); p = Z[f"equal_joint_proj_{r}"][k, :2]
            ax = axs[row, 0]; T_ = S[f"{r}:ema@{it}"] + N
            ax.contourf(a, b, T_.T, levels=Lj, cmap="viridis_r", extend="both"); ax.contour(a, b, T_.T, levels=Lj, colors=INK, linewidths=.2)
            ax.set_title(f"{r.upper()} run: JEPA loss, teacher frozen at {it}", fontsize=8.5)
            for ax_, (key, lab) in zip(axs[row, 1:], stat):
                ax_.contourf(ga, gb, F[key].T, levels=lv[key], cmap="viridis_r", extend="max"); ax_.contour(ga, gb, F[key].T, levels=lv[key], colors=INK, linewidths=.15)
                ax_.set_title(f"{lab} (fixed)", fontsize=8.5)
            for ax_ in axs[row]:
                ax_.grid(False); gr.paths(ax_, Z, upto=it, labels=False)
                for key, mk, col, lab in marks:
                    i, j = mins[key]; ax_.plot(ga[i], gb[j], mk, color=col, ms=12 if mk == "*" else 9, mec=INK, mew=.8, label=lab)
                ax_.plot(X[:k + 1, 0], X[:k + 1, 1], "-", color="#f47230", lw=1.3)
                ax_.plot(*X[k, :2], "o", color="#f47230", ms=10, mec="white", mew=1.4, label="teacher's in-plane JEPA minimum")
                ax_.annotate("", xy=X[k, :2], xytext=p, arrowprops=dict(arrowstyle="-|>", color="white", lw=1.4))
                ax_.set_xlim(ga[0], ga[-1]); ax_.set_ylim(gb[0], gb[-1]); ax_.set_aspect("equal")
        axs[0, 1].legend(fontsize=6, loc="lower left")
        fig.suptitle(f"iteration {it}: the training objective (left) vs the NLL we would get if physical transitions were observable "
                     "(joint PC1×PC2, fixed axes and colour scales; arrow = projected student → teacher minimum)", fontsize=10.5)
        q = out / f"it={it:05d}.png"; fig.savefig(q, dpi=68); plt.close(fig); fr.append(q)
    frames = [Image.open(q).convert("P", palette=Image.Palette.ADAPTIVE, colors=255) for q in fr]; dur = [1000] * len(frames); dur[-1] = 3000
    frames[0].save(FIG / "jepa_vs_ground_truth_nll.gif", save_all=True, append_images=frames[1:], duration=dur, loop=0, optimize=True)
    print("wrote jepa_vs_ground_truth_nll.gif")


if __name__ == "__main__":
    gtnll_main() if "--gtnll" in sys.argv else main()
