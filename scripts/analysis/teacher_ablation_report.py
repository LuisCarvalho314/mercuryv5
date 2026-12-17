"""Progressive figures for the teacher-formulation ablation (scripts/jax_teacher_ablation.py, scheduled by
scripts/teacher_ablation_dag.py). Every panel draws whatever exists. Seed 0."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts"))
import ablation_arms as AA  # noqa: E402

TI = ROOT / "results/diagnostics/transverse_intervention_l23"; AB = TI / "ablation"; FIG = AB / "figures"
MECH = ROOT / "results/diagnostics/jepa_mechanism_l23"; JAC = ROOT / "results/diagnostics/jepa_landscape_l23/jacobian"
BASE = {"nll": dict(color="#257de0", ls="--", label="NLL"), "full": dict(color="#f08c00", ls="-", label="EMA h40"),
        "hl080": dict(color="#c2410c", ls="-", label="EMA h80"), "hl160": dict(color="#7c2d12", ls="-", label="EMA h160"),
        "ofull": dict(color="#191919", ls="-.", label="hard oracle")}
FAMS = {"frozen": ("Purples", list(AA.FROZEN)), "entropy-matched group": ("Greens", [a for a in AA.ENTMATCH if a[2] == "g"]),
        "entropy-matched timestep": ("BuGn", [a for a in AA.ENTMATCH if a[2] == "t"]), "soft": ("Blues", list(AA.SOFT)),
        "noisy fixed": ("Reds", [a for a in AA.NOISY if a[2] == "f"]), "noisy resampled": ("RdPu", [a for a in AA.NOISY if a[2] == "r"]),
        "matched deterministic": ("Greys", list(AA.MATCHED)), "anneal": ("YlOrBr", list(AA.ANNEAL))}


def label(a):
    if a in BASE:
        return BASE[a]["label"]
    if a in AA.FROZEN:
        return f"frozen EMA h{int(a[2:])}"
    if a in AA.SOFT:
        return f"soft eps {AA.SOFT[a]}"
    if a in AA.NOISY:
        return f"noise sigma {AA.NOISY[a]['sigma']} ({'fixed' if a[2] == 'f' else 'resampled'})"
    if a in AA.MATCHED:
        return f"det. matched to sigma {AA.MATCHED[a]}"
    if a in AA.ANNEAL:
        k, T = AA.ANNEAL[a]; return f"anneal {k} {T}"
    if a in AA.ENTMATCH:
        return f"entropy-matched h{int(a[3:])} ({'group' if a[2] == 'g' else 'timestep'})"
    return a


STYLE = dict(BASE)
for fam, (cm, arms) in FAMS.items():
    for k, a in enumerate(arms):
        STYLE[a] = dict(color=plt.get_cmap(cm)(0.45 + 0.5 * k / max(len(arms) - 1, 1)), ls="-", label=label(a))


for k, a in enumerate(("ema000", "ema010", "ema025", "ema050", "ema090", "hl010", "hl020", "hl030")):
    STYLE[a] = dict(color=plt.get_cmap("Greys")(0.3 + 0.04 * k), ls="-", label=f"EMA {a}")


def logy(ax):
    """log y only when the panel holds positive data (panels fill progressively)."""
    if any(np.nanmax(np.r_[np.asarray(l_.get_ydata(), float), -1.]) > 0 for l_ in ax.lines):
        ax.set_yscale("log")


def jload(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def hist(arm):
    p = TI / "runs" / arm / "seed=0" / "history.jsonl"
    R = [json.loads(l_) for l_ in open(p)] if p.exists() else []
    if len(R) > 1000:
        return R[::10]
    mrun = {"hl080": "hl080", "hl160": "hl160"}.get(arm)
    if mrun:
        D = [json.loads(l_) for l_ in open(MECH / "runs" / mrun / "seed=0/diagnostics.jsonl")]
        return [dict(iteration=r["iteration"], nll=r["loss_nll"], latent=r["loss_latent"], c=r["cos_nll_latent"] * r["grad_latent_norm"] / r["grad_nll_norm"],
                     g_l=r["grad_latent_norm"], g_n=r["grad_nll_norm"]) for r in D]
    return R


def plot(ax, arm, x, y, **kw):
    if len(x):
        st = STYLE[arm]; ax.plot(x, y, lw=1.8 if arm in BASE else 1.3, **{**st, **kw})


def axfmt(ax, title):
    ax.set_xscale("symlog", linthresh=10); ax.set_xlim(0, 5000); ax.axvspan(100, 500, color="#fff3bf", zorder=0); ax.set_title(title, fontsize=8.5); ax.grid(alpha=.25, lw=.5)


def series(arm, key, E, S, T):
    """(iterations, values) of a named quantity for an arm."""
    if key in ("nll_train", "c", "lat_over_nll", "latent", "target_entropy"):
        R = hist(arm); f = {"nll_train": lambda r: r.get("nll"), "c": lambda r: r.get("c"), "latent": lambda r: r.get("latent"),
                            "lat_over_nll": lambda r: r["g_l"] / r["g_n"] if r.get("g_n") else None, "target_entropy": lambda r: r.get("target_entropy")}[key]
        R = [(r["iteration"], f(r)) for r in R if f(r) is not None]
        if key == "target_entropy" and not R and T.get(arm):
            R = [(r["iteration"], r["H_target"]) for r in T[arm]["rows"]]
        return [i for i, _ in R], [v for _, v in R]
    if key in ("heldout_tv", "canonical_tv", "soft_tv", "okl", "self_kl"):
        R = [r for r in E.get(f"{arm}|0", []) if r.get(key) is not None]; return [r["iteration"] for r in R], [r[key] for r in R]
    if key in ("I_norm", "eff18", "near_unused"):
        R = S.get("arms", {}).get(arm, {}).get("rows", []); g = (lambda r: r["eff_clones_per_symbol"].get("8")) if key == "eff18" else (lambda r: r[key])
        return [r["iteration"] for r in R], [g(r) for r in R]
    if key in ("kl_target_student_smooth", "g_lat", "cos_gn_gl", "target_purity"):
        R = T.get(arm, {}).get("rows", []) if T.get(arm) else []
        g = (lambda r: r["target_purity_localisation"][0]) if key == "target_purity" else (lambda r: r[key])
        return [r["iteration"] for r in R], [g(r) for r in R]
    return [], []


def fig_family_grid(name, keys, E, S, T):
    fams = list(FAMS); fig, axs = plt.subplots(len(keys), len(fams), figsize=(4.2 * len(fams), 3.0 * len(keys)), layout="constrained", squeeze=False)
    for c, fam in enumerate(fams):
        for r, (k, t, sc) in enumerate(keys):
            ax = axs[r, c]
            for a in [*BASE, *FAMS[fam][1]]:
                x, y = series(a, k, E, S, T)
                if sc == "log":
                    y = [v if v and v > 0 else np.nan for v in y]
                plot(ax, a, x, y)
            axfmt(ax, f"{fam}: {t}" if r == 0 else t)
            if sc and (sc != "log" or any(np.nanmax(np.r_[np.asarray(l_.get_ydata(), float), -1.]) > 0 for l_ in ax.lines)):
                ax.set_yscale(sc)
            if k == "c":
                ax.set_ylim(-1.5, 3.2); ax.axhline(0, color="k", lw=.5)
        axs[0, c].legend(fontsize=6, loc="best")
    fig.suptitle(f"Teacher ablation: {name} by family (columns), with the baselines NLL / EMA h40, h80, h160 / hard oracle in every panel (seed 0; shaded 100-500)", fontsize=11)
    return fig


def fig_alignment():
    arms = [a for a in ["nll", "full", "hl080", "ofull", "ema000", "ema050", "hl010", "hl030", *AA.PRIORITY] if (AB / f"align_{a}.json").exists()]
    if not arms:
        return
    D = {a: json.loads((AB / f"align_{a}.json").read_text()) for a in arms}
    fig, axs = plt.subplots(2, 4, figsize=(26, 11), layout="constrained"); axs = axs.ravel()
    mf = [np.mean([v["matched_fraction"] for v in D[a]["decomposition"].values()]) for a in arms]
    axs[0].bar(range(len(arms)), mf, color=[STYLE.get(a, {"color": "gray"})["color"] for a in arms]); axs[0].set_xticks(range(len(arms)), [label(a) for a in arms], rotation=90, fontsize=6.5)
    axs[0].set_title("final co-activation mass matched one-to-one to h160 clones (mean over multi-clone groups)", fontsize=8.5); axs[0].set_ylim(0, 1)
    mg = [sum(v["merges"] for v in D[a]["decomposition"].values()) for a in arms]; sp = [sum(v["splits"] for v in D[a]["decomposition"].values()) for a in arms]
    axs[1].bar(np.arange(len(arms)) - .2, mg, .4, label="merges (clone covers > 1.5 h160 clones)"); axs[1].bar(np.arange(len(arms)) + .2, sp, .4, label="splits (h160 clone covered by > 1.5 clones)")
    axs[1].set_xticks(range(len(arms)), [label(a) for a in arms], rotation=90, fontsize=6.5); axs[1].legend(fontsize=7); axs[1].set_title("different latent decompositions (occupancy-gated)", fontsize=8.5)
    for a in arms:
        R = D[a]["rows"]; its = [r["iteration"] for r in R]
        plot(axs[2], a, its, [r["coassign_dist"] for r in R]); plot(axs[3], a, its, [r["sigma_agreement"] for r in R])
        plot(axs[5], a, its, [np.mean(r["transition_tv_aligned"]) for r in R]); plot(axs[6], a, its, [r["eff_clones"].get("8") for r in R])
        Rr = [r for r in R if "dist_raw" in r]
        plot(axs[4], a, [r["iteration"] for r in Rr], [r["dist_raw"] for r in Rr]); plot(axs[4], a, [r["iteration"] for r in Rr], [r["dist_aligned"] for r in Rr], ls=":")
    for ax, t in zip(axs[2:7], ("permutation-invariant co-assignment distance to final h160 (held-out)", "checkpoint Hungarian match = final sigma (fraction of clones)",
                                "distance to h160 at the same iteration: raw (solid) vs aligned (dotted)", "aligned action-conditioned transition TV to h160 (ref-occupancy weighted)",
                                "effective clones, 18-clone symbol (held-out posteriors)")):
        axfmt(ax, t)
    ax = axs[7]
    for a in arms:
        f = D[a]["rows"][-1]; ax.scatter(f["dist_raw_to_ref_final"], f["dist_aligned_to_ref_final"], color=STYLE.get(a, {"color": "gray"})["color"], s=40, edgecolor="k", lw=.4)
    lim = ax.get_xlim(); ax.plot(lim, lim, "k:", lw=.8); ax.set_xlabel("raw distance to final h160"); ax.set_ylabel("aligned distance"); ax.set_title("final checkpoint: raw vs clone-aligned distance to final h160", fontsize=8.5)
    axs[2].legend(fontsize=5.5, ncol=2)
    fig.suptitle("Clone allocation and permutation symmetry: one within-symbol permutation per run from the final checkpoints (Hungarian on held-out co-activation with the converged h160 model), applied to the whole trajectory", fontsize=11)
    fig.savefig(FIG / "tab1_clone_alignment.png", dpi=85); plt.close(fig)


def fig_entmatch(T):
    fig, axs = plt.subplots(2, 4, figsize=(24, 10), layout="constrained"); axs = axs.ravel()
    for k, (h, src) in enumerate(AA.ENTSRC.items()):
        f = AB / f"entmatch_{h}.npz"
        if not f.exists():
            continue
        Z = np.load(f); its = Z["its"]; G = Z["groups"]
        for j, g in enumerate(G):
            if Z["H_group_target"][:, j].max() > 1e-9:
                axs[k].plot(its, Z["H_group_target"][:, j], "-", lw=1.6, label=f"symbol {g}: EMA target"); axs[k].plot(its, Z["H_group_achieved"][:, j], "k:", lw=1)
        axfmt(axs[k], f"h{int(h)}: per-group teacher entropy (solid) and softened-oracle match (dotted); max err {np.abs(Z['H_group_target'] - Z['H_group_achieved']).max():.1e}")
        axs[k].legend(fontsize=6)
        axs[3].plot(its, Z["eps_g"][:, list(G).index(8)], color=BASE[{"040": "full", "080": "hl080", "160": "hl160"}[h]]["color"], label=f"h{int(h)}: eps, symbol 8")
    axfmt(axs[3], "matched eps (18-clone symbol)"); axs[3].legend(fontsize=7)
    for ax, (key, t) in zip(axs[4:], (("target_entropy", "realised mean target entropy"), ("kl_target_student_smooth", "KL(target || student smoothed)"),
                                     ("g_lat", "|g_latent| (checkpoint)"), ("target_purity", "target purity w.r.t. cells"))):
        for a in ["full", "hl080", "hl160", *AA.ENTMATCH]:
            x, y = series(a, key, {}, {}, T); plot(ax, a, x, y)
        axfmt(ax, t + " - EMA sources vs entropy-matched oracles")
        if key in ("kl_target_student_smooth", "g_lat"):
            logy(ax)
    axs[4].legend(fontsize=6)
    fig.suptitle("Entropy-matched oracle targets: matching accuracy, and what entropy matching does NOT match (target-student divergence, latent gradient, target structure)", fontsize=11)
    fig.savefig(FIG / "tab3_entropy_matching.png", dpi=90); plt.close(fig)


def final(arm, E, S, key):
    if key in ("heldout_tv", "canonical_tv", "soft_tv", "okl", "self_kl", "nll"):
        R = E.get(f"{arm}|0"); return R[-1].get(key) if R else None
    R = S.get("arms", {}).get(arm, {}).get("rows")
    return (R[-1]["I_norm"] if key == "I_norm" else R[-1]["eff_clones_per_symbol"].get("8")) if R else None


def fig_noise(E, S):
    if not any(E.get(f"{a}|0") for a in [*AA.NOISY, *AA.MATCHED]):
        return
    keys = (("heldout_tv", "final held-out TV"), ("canonical_tv", "final canonical TV"), ("nll", "final training NLL"), ("I_norm", "final I(Z;S|X)/H(S|X)"))
    fig, axs = plt.subplots(1, 5, figsize=(27, 5.2), layout="constrained"); sig = list(AA.SIGMAS.values())
    for ax, (k, t) in zip(axs, keys):
        for pre, lab, c in (("qnf", "fixed noise", "#c92a2a"), ("qnr", "resampled noise", "#a61e4d"), ("qnm", "deterministic, matched entropy", "#495057")):
            y = [final(f"{pre}{s}", E, S, k) for s in AA.SIGMAS]; ax.plot(sig, [np.nan if v is None else v for v in y], "-o", color=c, label=lab)
        for b in BASE:
            v = final(b, E, S, k)
            if v is not None:
                ax.axhline(v, **{**BASE[b], "lw": 1})
        v = final("qs005", E, S, k)
        if v is not None:
            ax.axhline(v, color="#1c7ed6", ls=":", label="softened eps 0.05 (sigma = 0)")
        ax.set_xscale("log"); ax.set_xlabel("sigma"); ax.set_title(t, fontsize=9); ax.grid(alpha=.25)
    axs[0].legend(fontsize=7)
    ax = axs[4]
    for a in [a for a in AA.NOISY if a[2] == "r"]:
        R = hist(a); plot(ax, a, [r["iteration"] for r in R], [r.get("kl_from_expected") for r in R])
    axfmt(ax, "resampled: KL(noisy target || expected softened target) per iteration"); logy(ax); ax.legend(fontsize=6)
    fig.suptitle("Stochastic vs deterministic target uncertainty (base eps 0.05; noise seed separate from the shared initialisation)", fontsize=11)
    fig.savefig(FIG / "tab4_noise.png", dpi=90); plt.close(fig)


def fig_summary(E, S):
    arms = [a for a in [*BASE, *AA.PRIORITY] if E.get(f"{a}|0")]
    keys = (("heldout_tv", "final held-out TV"), ("canonical_tv", "final canonical TV"), ("nll", "final training NLL"), ("okl", "final oracle KL"),
            ("self_kl", "final intrinsic consistency C"), ("I_norm", "final I(Z;S|X)/H(S|X)"), ("eff18", "final effective clones (18-clone symbol)"))
    fig, axs = plt.subplots(len(keys), 1, figsize=(20, 3.1 * len(keys)), layout="constrained")
    for ax, (k, t) in zip(axs, keys):
        y = [final(a, E, S, k) for a in arms]; ax.bar(range(len(arms)), [np.nan if v is None else v for v in y], color=[STYLE[a]["color"] for a in arms], edgecolor="k", lw=.3)
        for b in ("nll", "full", "hl160", "ofull"):
            v = final(b, E, S, k)
            if v is not None:
                ax.axhline(v, color=BASE[b]["color"], ls=BASE[b]["ls"], lw=.9)
        ax.set_xticks(range(len(arms)), [label(a) for a in arms], rotation=90 if k == keys[-1][0] else 0, fontsize=6.5)
        if k != keys[-1][0]:
            ax.set_xticklabels([])
        ax.set_title(t + " (lines: NLL, EMA h40, h160, hard oracle)", fontsize=9)
        if k in ("okl", "nll", "self_kl"):
            logy(ax)
    fig.suptitle("Final (iteration 5000) metrics for every arm (seed 0)", fontsize=11)
    fig.savefig(FIG / "tab5_summary.png", dpi=85); plt.close(fig)


def _levels(V, log):
    lo, hi = np.quantile(V, .002), np.quantile(V, .97)
    return np.geomspace(max(lo, 1e-4), max(hi, 2e-4), 22) if log else np.linspace(lo, hi, 22)


def _cf(ax, g, V, L, log, lab):
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import FormatStrFormatter, LogLocator, MaxNLocator, NullFormatter
    cs = ax.contourf(g, g, V.T, levels=L, cmap="magma_r", extend="both", norm=LogNorm(L[0], L[-1]) if log else None)
    cb = ax.figure.colorbar(cs, ax=ax, shrink=.8, pad=.02); cb.set_label(lab, fontsize=7.5)
    if log:
        cb.ax.yaxis.set_major_locator(LogLocator(subs=(1., 2., 5.))); cb.ax.yaxis.set_major_formatter(FormatStrFormatter("%.3g")); cb.ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        cb.ax.yaxis.set_major_locator(MaxNLocator(6)); cb.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    cb.ax.tick_params(labelsize=7)


METRICS = (("nll", "observation NLL", True), ("tv", "soft TV", False), ("can", "canonical TV", False), ("C", "intrinsic consistency C", True), ("okl", "oracle KL", True))


def fig_joint(tag):
    f = AB / f"joint_{tag}.npz"
    if not f.exists() or "can" not in np.load(f).files:
        return
    D = dict(np.load(f)); arms = [str(a) for a in D["arms"]]; xy, grp, g = D["xy"], D["grp"], D["grid"]
    lv = {k: _levels(D[k], lg) for k, _, lg in METRICS}
    fams = [("baselines", [])] + [(fam, a) for fam, (_, a) in FAMS.items() if any(x in arms for x in a)]
    nc = 5; nr = int(np.ceil((len(METRICS) + len(fams)) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(6.2 * nc, 5.6 * nr), layout="constrained", squeeze=False); axs = axs.ravel()

    def draw(ax, sel):
        for k, a in enumerate(arms):
            if a not in sel:
                continue
            P = xy[grp == k]; st = STYLE[a]; ax.plot(P[:, 0], P[:, 1], color="w", lw=2.6, zorder=4); ax.plot(P[:, 0], P[:, 1], zorder=5, lw=1.5 if a in BASE else 1.2, **st)
            ax.plot(*P[-1], "s", ms=4, color=st["color"], mec="w", mew=.5, zorder=6)
        ax.set_aspect("equal")
    for ax, (k, t, lg) in zip(axs, METRICS):
        _cf(ax, g, D[k], lv[k], lg, t); draw(ax, arms); ax.set_title(f"{t}: all arms", fontsize=9)
    for ax, (fam, sel) in zip(axs[len(METRICS):], fams):
        _cf(ax, g, D["can"], lv["can"], False, "canonical TV"); draw(ax, [*BASE, *sel]); ax.set_title(f"{fam} (+ baselines) on canonical TV", fontsize=9); ax.legend(fontsize=6, loc="lower right")
    for ax in axs[len(METRICS) + len(fams):]:
        ax.axis("off")
    ev = D["evr"]
    fig.suptitle(f"Joint trajectory-PCA landscape, {'clone-aligned to h160' if bool(D.get('aligned', False)) else 'raw clone labels'} ({len(arms)} arms; equal weight per family; "
                 f"evr PC1 {ev[0]:.0%}, PC2 {ev[1]:.0%}; exact metrics on the 41x41 grid)", fontsize=11)
    fig.savefig(FIG / f"tab6_joint_{tag}.png", dpi=72); plt.close(fig)
    # exact checkpoint metrics vs surface at the projected location; off-plane displacement; 3-D projection
    from scipy.interpolate import RegularGridInterpolator
    fig = plt.figure(figsize=(26, 10), layout="constrained"); sub = fig.subfigures(1, 2, width_ratios=[1.4, 1])
    ax2 = sub[0].subplots(2, 3).ravel(); E = jload(TI / "eval.json") or {}
    for j, (k, t, lg) in enumerate((("nll", "NLL", True), ("tv", "soft TV", False), ("C", "C", True), ("okl", "oracle KL", True))):
        I = RegularGridInterpolator((g, g), D[k], bounds_error=False, fill_value=np.nan); sv = I(xy); ex = D["ckpt"][:, j]
        for a_i, a in enumerate(arms):
            m = grp == a_i; ax2[j].scatter(ex[m], sv[m], s=6, color=STYLE[a]["color"])
        lo, hi = np.nanmin([ex.min(), np.nanmin(sv)]), np.nanmax([ex.max(), np.nanmax(sv)]); ax2[j].plot([lo, hi], [lo, hi], "k:", lw=.8)
        ax2[j].set_xlabel(f"exact {t} at the checkpoint"); ax2[j].set_ylabel(f"{t} of the surface at its projection"); ax2[j].set_title(f"{t}: exact vs projected", fontsize=9)
        if lg:
            ax2[j].set_xscale("log"); ax2[j].set_yscale("log")
    for a_i, a in enumerate(arms):
        m = grp == a_i; its = D[f"its_{a_i}"]; plot(ax2[4], a, list(its), D["off"][m]); plot(ax2[5], a, list(its), D["off_rel"][m])
    axfmt(ax2[4], "absolute off-plane distance"); axfmt(ax2[5], "relative off-plane distance |r| / |z - mu|")
    ax3 = sub[1].add_subplot(111, projection="3d")
    if "z3" in D:
        for a_i, a in enumerate(arms):
            m = grp == a_i; ax3.plot(xy[m, 0], xy[m, 1], D["z3"][m], lw=1.8 if a in BASE else 1, **STYLE[a])
        ax3.set_xlabel("PC1"); ax3.set_ylabel("PC2"); ax3.set_zlabel("oracle residual axis e3"); ax3.view_init(elev=22, azim=-58)
        ax3.set_title("3-D: joint plane + dominant hard-oracle residual direction orthogonal to it", fontsize=9)
    fig.suptitle(f"Joint landscape ({tag}): exact checkpoint metrics vs projected surface values, off-plane displacement, and a third axis", fontsize=11)
    fig.savefig(FIG / f"tab7_joint_{tag}_diagnostics.png", dpi=75); plt.close(fig)


def fig_jacobian():
    keys = (("obs", "top eigenvalue of F_obs"), ("alpha", "top eigenvalue of F_alpha (latent posterior Jacobian)"))
    fig, axs = plt.subplots(1, 2, figsize=(16, 5.5), layout="constrained")
    for a in [*BASE, *AA.PRIORITY]:
        run = {"full": "jepa"}.get(a, a); J = jload(JAC / f"evolve_{run}.json")
        if J:
            for ax, (k, t) in zip(axs, keys):
                plot(ax, a, [r["iteration"] for r in J], [r["spectra"][k][0] for r in J], marker="o", ms=2.5)
    for ax, (k, t) in zip(axs, keys):
        axfmt(ax, t); logy(ax)
    axs[0].legend(fontsize=5.5, ncol=2)
    fig.suptitle("Jacobian visibility (teacher-independent Fisher spectra; new arms at iterations 0, 100, 250, 500, 1000, 2500, 5000)", fontsize=11)
    fig.savefig(FIG / "tab8_jacobian.png", dpi=90); plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True); E = jload(TI / "eval.json") or {}; S = jload(TI / "soft_assign/soft.json") or {}
    T = {a: jload(AB / f"target_{a}.json") for a in [*BASE, *AA.PRIORITY]}
    perf = (("nll_train", "training NLL", "log"), ("heldout_tv", "held-out TV", None), ("canonical_tv", "canonical TV", None), ("okl", "oracle KL", "log"), ("self_kl", "intrinsic consistency C", None))
    dyn = (("c", "gradient interaction c", None), ("lat_over_nll", "|g_latent| / |g_NLL|", "log"), ("target_entropy", "target entropy", None),
           ("kl_target_student_smooth", "KL(target || student smoothed)", "log"), ("I_norm", "I(Z;S|X)/H(S|X)", None), ("eff18", "effective clones (18-clone symbol)", None))
    for f in (fig_alignment, lambda: fig_family_grid("performance", perf, E, S, T).savefig(FIG / "tab2a_performance.png", dpi=60),
              lambda: fig_family_grid("dynamics and differentiation", dyn, E, S, T).savefig(FIG / "tab2b_dynamics.png", dpi=60),
              lambda: fig_entmatch(T), lambda: fig_noise(E, S), lambda: fig_summary(E, S), lambda: fig_joint("early_raw"), lambda: fig_joint("all_raw"),
              lambda: fig_joint("all_aligned"), fig_jacobian):
        try:
            f(); plt.close("all")
        except Exception as e:                                                     # one broken figure must not block the others
            import traceback; print("figure failed:", repr(e)); traceback.print_exc(); plt.close("all")
    print("rendered", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
