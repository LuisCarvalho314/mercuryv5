"""Figures and data tables for the Hessian-space loss-landscape geometry study (scripts/jax_landscape_geometry.py).

Reads results/diagnostics/jepa_landscape_l23/{geometry,hessian_landscapes}/ and writes
results/diagnostics/jepa_landscape_l23/figures/geometry/*.png and geometry/geometry_data.md.
PYTHONPATH=.:src .venv/bin/python scripts/analysis/landscape_geometry_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LAND = ROOT / "results/diagnostics/jepa_landscape_l23"
GEO, HL = LAND / "geometry", LAND / "hessian_landscapes"
FIG = LAND / "figures" / "geometry"
ITS = (250, 500, 5000)
TAGS = [f"{m}_seed=0_it={i}" for i in ITS for m in ("nll", "jepa")]
RUNC = {"nll": "#257de0", "jepa": "#00b894"}          # same entity colours as the other JEPA/NLL figures
HC = {"nll": "#257de0", "lat": "#f47230", "jepa": "#00b894"}
LS = {250: ":", 500: "--", 5000: "-"}
SETC = {"negative": "#ee7fac", "near_null": "#8c8c8c", "weak_positive": "#f2a600", "dominant": "#257de0"}
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 9, "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False,
                     "axes.spines.right": False, "grid.color": "#e6e6e6", "grid.linewidth": .6})


def lab(t):
    m, i = t.split("_seed=")[0], int(t.split("it=")[1])
    return f"{m.upper()} it {i}"


def run_it(t):
    return t.split("_seed=")[0], int(t.split("it=")[1])


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / f"{name}.png", dpi=170, bbox_inches="tight"); plt.close(fig)


def slog(x, lin=1e-9):
    return np.sign(x) * np.log10(1 + np.abs(x) / lin)


def slog_ticks(a, lin=1e-9, decades=(-8, -6, -4, -2)):
    v = [0.] + [s * 10. ** d for d in decades for s in (1, -1)]
    a.set_yticks([slog(x, lin) for x in v]); a.set_yticklabels(["0"] + [f"{'-' if s < 0 else ''}1e{d}" for d in decades for s in (1, -1)])


def load():
    J = {t: json.loads((GEO / "subspaces" / f"{t}.json").read_text()) for t in TAGS if (GEO / "subspaces" / f"{t}.json").exists()}
    Z = {t: np.load(GEO / "subspaces" / f"{t}.npz") for t in J}
    return J, Z


# --------------------------------------------------------------------------- G1 spectra evolution
def g1_spectra(J, Z):
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5), layout="constrained")
    for j, h in enumerate(("nll", "lat", "jepa")):
        a = ax[0, j]
        for t in Z:
            r, i = run_it(t); lam = np.sort(Z[t][f"lam_{h}"])[::-1]
            a.plot(np.arange(1, len(lam) + 1), slog(lam), color=RUNC[r], ls=LS[i], lw=1.3, label=lab(t))
        a.set_xscale("log"); slog_ticks(a); a.grid(True); a.set_xlabel("eigenvalue rank (descending)")
        a.set_title({"nll": "H_NLL", "lat": "H_latent (frozen own teacher)", "jepa": "H_JEPA = H_NLL + H_latent"}[h] + ": full spectrum")
        if j == 0:
            a.legend(ncol=2)
    for j, (key, ttl, logy) in enumerate((("n_negative", "negative eigenvalues (|λ| > 1e-6·λmax)", False),
                                           ("effective_rank", "effective rank exp(H(|λ|/Σ|λ|))", True),
                                           ("negative_mass", "negative mass Σ|λ<0| / Σ|λ|", False))):
        a = ax[1, j]
        for h in ("nll", "lat", "jepa"):
            for r in ("nll", "jepa"):
                ys = [J[f"{r}_seed=0_it={i}"]["spectra"][h][key] for i in ITS if f"{r}_seed=0_it={i}" in J]
                a.plot(ITS[:len(ys)], ys, color=HC[h], ls="-" if r == "nll" else "--", marker="o" if r == "nll" else "s", ms=4,
                       label=f"{h} Hessian, {r.upper()} run")
        a.set_xscale("log"); a.set_xticks(ITS); a.set_xticklabels(ITS); a.set_xlabel("checkpoint iteration"); a.set_title(ttl); a.grid(True)
        if logy:
            a.set_yscale("log")
        if j == 0:
            a.legend()
    save(fig, "g1_spectra_evolution")


# --------------------------------------------------------------------------- G2 curvature by NLL subspace
SETS = ("weak1", "weak5", "near_null", "negative", "weak_positive", "dominant")


def g2_subspace_curvature(J):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8), layout="constrained")
    w = 0.13; x = np.arange(len(SETS))
    for k, t in enumerate(J):
        r, i = run_it(t)
        en = [J[t]["sets"][s].get("latent_enrichment") or np.nan for s in SETS]
        ax[0].bar(x + (k - 2.5) * w, en, w * .92, color=RUNC[r], alpha={250: .35, 500: .65, 5000: 1.}[i], label=lab(t))
    ax[0].axhline(1, color=INK2, lw=.8, ls="--"); ax[0].set_yscale("log"); ax[0].set_xticks(x); ax[0].set_xticklabels(SETS)
    ax[0].set_title("latent curvature per direction in each H_NLL subspace\n(mean Rayleigh quotient / uniform share; dashed = uniform)")
    ax[0].legend(ncol=2)
    for k, t in enumerate(J):
        r, i = run_it(t); s = J[t]["sets"]["negative"]
        if s["dim"]:
            ax[1].bar(k, s["nll_sub_n_neg"], .4, color="#d0d0d0", label="H_NLL negative directions" if k == 0 else None)
            ax[1].bar(k, s["jepa_sub_n_neg"], .4, color=RUNC[r], label="H_JEPA negative directions inside them" if k == 0 else None)
            ax[1].text(k, s["nll_sub_n_neg"], f"{1 - s['jepa_sub_n_neg'] / s['nll_sub_n_neg']:.0%}\nremoved", ha="center", va="bottom", fontsize=7)
    ax[1].set_yscale("log"); ax[1].set_xticks(range(len(J))); ax[1].set_xticklabels([lab(t) for t in J], rotation=30)
    ax[1].set_title("does the latent term remove NLL negative curvature?\n(H_JEPA restricted to the H_NLL negative subspace)"); ax[1].legend()
    for k, t in enumerate(J):
        r, i = run_it(t)
        for j, s in enumerate(("weak1", "weak5")):
            d = J[t]["sets"][s]
            ax[2].bar(k + (j - .5) * .38, d["jepa_sub_n_neg"] - d["nll_sub_n_neg"], .36, color=RUNC[r], alpha=.45 if j == 0 else 1.,
                      label=("bottom 1 %" if j == 0 else "bottom 5 %") if k == 0 else None)
    ax[2].axhline(0, color=INK2, lw=.8); ax[2].set_xticks(range(len(J))); ax[2].set_xticklabels([lab(t) for t in J], rotation=30)
    ax[2].set_title("change in negative-direction count inside the weak H_NLL subspaces\n(H_JEPA minus H_NLL; >0 = latent adds negative curvature)")
    ax[2].legend()
    save(fig, "g2_latent_curvature_by_nll_subspace")


# --------------------------------------------------------------------------- G3 per-eigenvector scatter
def g3_scatter(J, Z):
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5), layout="constrained")
    for k, t in enumerate(Z):
        a = ax[k % 2, k // 2]; lam = Z[t]["lam_nll"]; ld = Z[t]["latent_diag_in_nll"]
        n = len(lam); w5 = np.argsort(np.abs(lam))[:int(round(.05 * n))]
        a.scatter(slog(lam), slog(ld), s=2, color="#b0b0b0", label="all H_NLL eigenvectors", rasterized=True)
        a.scatter(slog(lam[w5]), slog(ld[w5]), s=4, color="#f2a600", label="bottom 5 % |λ_NLL|", rasterized=True)
        neg = lam < -1e-6 * np.abs(lam).max()
        canc = neg & (lam + ld > 0)
        a.scatter(slog(lam[canc]), slog(ld[canc]), s=4, color="#ee7fac", label=f"negative, lifted by latent ({canc.sum()}/{neg.sum()})", rasterized=True)
        xs = np.linspace(-6e-3, 0, 200); a.plot(slog(xs), slog(-xs), color=INK2, lw=.8, ls="--", label="λ_lat = −λ_NLL (exact cancellation)")
        a.set_xlabel("λ_NLL (signed log, linear below 1e-9)"); a.set_ylabel("latent curvature along that eigenvector")
        a.set_title(lab(t)); a.grid(True); a.legend(fontsize=6, loc="upper left")
        ticks = [-1e-3, -1e-6, 0, 1e-6, 1e-3]; a.set_xticks(slog(np.array(ticks))); a.set_xticklabels([f"{v:g}" for v in ticks])
        a.set_yticks(slog(np.array(ticks))); a.set_yticklabels([f"{v:g}" for v in ticks])
    save(fig, "g3_latent_curvature_per_nll_eigenvector")


# --------------------------------------------------------------------------- G4 energy of gradients / updates
VECS = ("g_nll", "g_lat", "g_jepa", "adam_update", "displacement_native")


def g4_energy(J):
    fig, ax = plt.subplots(2, 3, figsize=(17, 8), layout="constrained")
    for k, t in enumerate(J):
        a = ax[k % 2, k // 2]; x = np.arange(len(VECS)); bottom = np.zeros(len(VECS))
        for s in ("negative", "near_null", "weak_positive", "dominant"):
            e = np.array([J[t]["sets"][s].get("energy", {}).get(v, 0.) for v in VECS])
            a.bar(x, e, .7, bottom=bottom, color=SETC[s], edgecolor="white", lw=1.5, label=s if k == 0 else None); bottom += e
        for j, (s, mk) in enumerate((("weak1", "v"), ("weak5", "D"))):
            e = [J[t]["sets"][s]["energy"].get(v, 0.) for v in VECS]
            a.scatter(x + .42, e, marker=mk, color=INK, s=18, zorder=3, label=f"share in bottom {s[4:]} % |λ_NLL|" if k == 0 else None)
        a.set_xticks(x); a.set_xticklabels([v.replace("_", "\n") for v in VECS]); a.set_ylim(0, 1); a.set_title(lab(t) + ": energy in H_NLL subspaces")
    h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncol=6)
    save(fig, "g4_gradient_update_energy")


# --------------------------------------------------------------------------- G5 eigenspace overlap across checkpoints
def g5_overlap():
    f = GEO / "overlap.json"
    if not f.exists():
        return
    O = json.loads(f.read_text()); tags = O["tags"]
    keys = ("nll_top10", "nll_top50", "lat_top50", "jepa_top50", "nll_negative", "nll_weak5")
    fig, ax = plt.subplots(2, 3, figsize=(16, 10), layout="constrained")
    for a, k in zip(ax.ravel(), keys):
        M = np.array(O["matrices"][k]); im = a.imshow(M, vmin=0, vmax=1, cmap="Blues")
        for i in range(len(tags)):
            for j in range(len(tags)):
                a.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] > .6 else INK)
        a.set_xticks(range(len(tags))); a.set_xticklabels([lab(t) for t in tags], rotation=40, ha="right")
        a.set_yticks(range(len(tags))); a.set_yticklabels([lab(t) for t in tags])
        rb = O["random"][k]
        a.set_title(f"{k}: mean cos² of principal angles" + (f" (random {rb:.3f})" if rb else "\n(unequal dims: chance ≈ larger dim / 6240; dims in data table)"))
    fig.colorbar(im, ax=ax, shrink=.5)
    save(fig, "g5_eigenspace_overlap")


# --------------------------------------------------------------------------- G6 trajectories in fixed Hessian planes
def g6_trajectories():
    for t in TAGS:
        d = GEO / "trajectory" / t
        if not (d / "summary.json").exists():
            continue
        Sm = json.loads((d / "summary.json").read_text()); names = list(Sm["planes"])
        fig, ax = plt.subplots(len(names), 4, figsize=(22, 5.3 * len(names)), layout="constrained", squeeze=False)
        for row, pn in enumerate(names):
            G = np.load(d / f"{pn}.npz"); a_, b_ = G["a"], G["b"]; its = G["its"]; desc = Sm["planes"][pn]["desc"]
            c = len(a_) // 2
            for col, (k, ttl) in enumerate((("nll", "observation NLL"), ("lat", "latent KL (anchor's frozen teacher)"), ("jepa", "JEPA total"))):
                a = ax[row, col]
                Z = G["train_nll"] if k == "nll" else G["latent"][..., 0] if k == "lat" else G["train_nll"] + G["latent"][..., 0]
                Zr = Z - Z[c, c]; Zl = np.log10(np.maximum(Zr - Zr.min(), 0) + 1e-4)
                cs = a.contourf(a_, b_, Zl.T, 18, cmap="Greys")
                q = G[f"quad_{k}"] - Z[c, c]; lv = np.linspace(Zr.min(), Zr.max(), 12)[1:-1]
                a.contour(a_, b_, q.T, levels=lv, colors="#f47230", linewidths=.7, linestyles="--")
                a.contour(a_, b_, Zr.T, levels=lv, colors="#191919", linewidths=.5)
                fig.colorbar(cs, ax=a, shrink=.8, label="log10(Δ − min + 1e-4)")
                for r in ("nll", "jepa"):
                    P = G[f"P_{r}"]; a.plot(P[:, 0], P[:, 1], color=RUNC[r], lw=1.6, marker="o", ms=2.5, label=f"{r.upper()} trajectory")
                    for it in (0, 250, 500, 1000, 5000):
                        if it in its:
                            j = list(its).index(it); a.annotate(str(it), P[j], fontsize=6, color=RUNC[r], xytext=(3, 3), textcoords="offset points")
                    sc = 0.06 * max(np.ptp(a_), np.ptp(b_))
                    for key, col_ in (("adam", RUNC[r]), ("g_lat", "#f47230")):
                        A = G[f"arrow_{r}_{key}"]; A = A if key == "adam" else -A
                        nrm = np.linalg.norm(A, axis=1, keepdims=True); A = A / np.maximum(nrm, 1e-300) * sc
                        sel = [list(its).index(i) for i in (0, 100, 250, 500, 1000, 2500, 5000) if i in its]
                        a.quiver(P[sel, 0], P[sel, 1], A[sel, 0], A[sel, 1], color=col_, angles="xy", scale_units="xy", scale=1,
                                 width=.004 if key == "adam" else .0025, alpha=.9)
                a.plot(0, 0, "k*", ms=11); a.set_title(f"{ttl}\nsolid: exact; orange dashed: 2nd-order Taylor at ★", fontsize=8)
                a.set_xlabel(desc["v1"], fontsize=7); a.set_ylabel(desc["v2"], fontsize=7)
                if col == 0:
                    a.legend(fontsize=6, loc="lower left")
            a = ax[row, 3]
            for r in ("nll", "jepa"):
                a.plot(its[1:], G[f"frac_{r}"][1:], color=RUNC[r], marker="o", ms=3, label=f"{r.upper()}: displacement from ★ in plane")
                a.plot(its[1:], G[f"arrowfrac_{r}_adam"][1:], color=RUNC[r], ls=":", label=f"{r.upper()}: Adam update in plane")
                a.plot(its[1:], G[f"arrowfrac_{r}_g_lat"][1:], color=RUNC[r], ls="--", lw=.8, label=f"{r.upper()}: latent gradient in plane")
            a.axhline(2 / 6240, color=INK2, lw=.8, ls="-.", label="random plane (2/6240)")
            a.set_xscale("symlog", linthresh=10); a.set_yscale("log"); a.set_ylim(1e-6, 1.2); a.grid(True); a.legend(fontsize=6)
            a.set_title(f"plane {pn}: fraction of squared norm captured"); a.set_xlabel("iteration")
        fig.suptitle(f"Both trajectories in fixed H_NLL-eigenvector planes of anchor {lab(t)} (★); arrows: Adam update (run colour), "
                     "−latent gradient (orange), direction only", fontsize=10)
        save(fig, f"g6_trajectory_planes_{t}")


# --------------------------------------------------------------------------- G7 displacement capture by subspace
def g7_capture():
    fig, ax = plt.subplots(2, 3, figsize=(17, 8.5), layout="constrained")
    for k, t in enumerate(TAGS):
        d = GEO / "trajectory" / t
        if not (d / "summary.json").exists():
            continue
        a = ax[k % 2, k // 2]; C = np.load(d / "capture_curves.npz")
        xs = np.unique(np.round(np.logspace(0, np.log10(6240), 60)).astype(int))
        sty = {"nll:0-250": (RUNC["nll"], ":"), "nll:250-500": (RUNC["nll"], "--"), "nll:500-1000": (RUNC["nll"], "-."), "nll:1000-5000": (RUNC["nll"], "-"),
               "jepa:0-250": (RUNC["jepa"], ":"), "jepa:250-500": (RUNC["jepa"], "--"), "jepa:500-1000": (RUNC["jepa"], "-."), "jepa:1000-5000": (RUNC["jepa"], "-"),
               "divergence@250": ("#f47230", ":"), "divergence@500": ("#f47230", "--"), "divergence@5000": ("#f47230", "-")}
        for key, (c, ls) in sty.items():
            if key in C.files:
                a.plot(xs, C[key], color=c, ls=ls, lw=1.3, label=key)
        a.plot(xs, xs / 6240, color=INK2, lw=.8, ls="-.", label="random subspace")
        a.set_xscale("log"); a.set_ylim(0, 1); a.grid(True); a.set_xlabel(f"top-k H_NLL eigenvectors of {lab(t)} (by λ, descending)")
        a.set_title(f"cumulative fraction of displacement captured ({lab(t)} basis)")
        if k == 0:
            a.legend(fontsize=6, ncol=2)
    save(fig, "g7_displacement_capture")


# --------------------------------------------------------------------------- G8 Taylor validity across all planes
def g8_taylor():
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), layout="constrained")
    rows = []
    for t in TAGS:
        r, i = run_it(t)
        for d in sorted((HL / t / "planes").glob("*_r1_dense")) if (HL / t / "planes").exists() else []:
            if not (d / "grid.npz").exists():
                continue
            G = np.load(d / "grid.npz"); a_, b_ = G["a"], G["b"]; c = len(a_) // 2
            A, B = np.meshgrid(a_, b_, indexing="ij"); rad = np.hypot(A, B)
            for j, k in enumerate(("nll", "lat", "jepa")):
                Z = G["train_nll"] if k == "nll" else G["latent"][..., 0] if k == "lat" else G["train_nll"] + G["latent"][..., 0]
                dz = Z - Z[c, c]; dq = G[f"quad_{k}"] - Z[c, c]; m = np.abs(dz) > 1e-12
                rel = np.abs(dz - dq)[m] / np.abs(dz)[m]
                bins = np.linspace(0, 1.45, 15); idx = np.digitize(rad[m], bins)
                med = [np.median(rel[idx == b]) if (idx == b).any() else np.nan for b in range(1, len(bins))]
                ax[j].plot(bins[1:], med, color=RUNC[r], ls=LS[i], lw=.9, alpha=.8)
                rows.append((t, d.name, k, float(np.nanmedian(rel[rad[m] <= .5])) if (rad[m] <= .5).any() else np.nan,
                             float(np.nanmedian(rel[rad[m] > 1.])) if (rad[m] > 1).any() else np.nan))
    for j, k in enumerate(("NLL", "latent", "JEPA")):
        ax[j].set_yscale("log"); ax[j].axhline(.1, color=INK2, ls="--", lw=.8); ax[j].grid(True); ax[j].set_xlabel("radius in plane (logit units)")
        ax[j].set_title(f"{k}: median |exact − quadratic| / |Δexact| per radius\n(all radius-1 planes; colour = run, line style = iteration)")
    save(fig, "g8_taylor_validity")
    return rows


# --------------------------------------------------------------------------- data tables
def tables(J, rows):
    L = ["# Loss-landscape geometry: data tables", ""]
    L += ["## Spectra", "", "| checkpoint | Hessian | λmax | λmin | #neg | #near-null | neg mass | eff. rank | participation rank | pos. condition |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for t in J:
        for h in ("nll", "lat", "jepa"):
            s = J[t]["spectra"][h]
            L.append(f"| {lab(t)} | {h} | {s['max']:.3g} | {s['min']:.3g} | {s['n_negative']} | {s['n_near_null']} | {s['negative_mass']:.3f} | "
                     f"{s['effective_rank']:.0f} | {s['participation_rank']:.0f} | {s['pos_condition']:.3g} |")
    L += ["", "## Latent and JEPA curvature inside H_NLL subspaces", "",
          "| checkpoint | subspace | dim | |λ_NLL| max / λmax | share near-null | latent enrichment | latent Rayleigh >0 / <0 | latent coupling out | "
          "#neg H_NLL | #neg H_JEPA | diag lift | E(g_nll) | E(g_lat) | E(adam) | E(displ.) | uniform |", "|" + "---|" * 17]
    for t in J:
        for s in SETS:
            d = J[t]["sets"][s]
            if not d["dim"]:
                L.append(f"| {lab(t)} | {s} | 0 |" + " – |" * 14); continue
            e = d["energy"]
            L.append(f"| {lab(t)} | {s} | {d['dim']} | {d['nll_abs_max_rel']:.2e} | {d['overlap_with_near_null']:.2f} | {d['latent_enrichment']:.3g} | "
                     f"{d['latent_rayleigh_pos_frac']:.2f} / {d['latent_rayleigh_neg_frac']:.2f} | {d['latent_coupling_out_share']:.3f} | "
                     f"{d['nll_sub_n_neg']} | {d['jepa_sub_n_neg']} | {d['diag_lift_frac']:.2f} | {e.get('g_nll', 0):.3f} | {e.get('g_lat', 0):.3f} | "
                     f"{e.get('adam_update', 0):.3f} | {e.get('displacement_native', 0):.3f} | {d['energy_uniform']:.3f} |")
    f = GEO / "overlap.json"
    if f.exists():
        O = json.loads(f.read_text())
        L += ["", "## Cross-Hessian overlaps at each checkpoint", "", "| checkpoint | NLL–latent top-50 | NLL–JEPA top-50 | latent top-50 inside NLL bottom-5 % | NLL-neg vs JEPA-neg (dims) |", "|---|---|---|---|---|"]
        for t, c in O["cross"].items():
            L.append(f"| {lab(t)} | {c['nll_lat_top50']:.3f} | {c['nll_jepa_top50']:.3f} | {c['lat_top50_in_nll_weak5']:.2e} | "
                     f"{c['nll_neg_vs_jepa_neg'] if c['nll_neg_vs_jepa_neg'] is None else round(c['nll_neg_vs_jepa_neg'], 3)} ({c['dims']['nll_neg']}, {c['dims']['jepa_neg']}) |")
        for k, M in O["matrices"].items():
            L += ["", f"### Overlap across checkpoints: {k} (random {O['random'][k]})", "", "| | " + " | ".join(lab(t) for t in O["tags"]) + " |",
                  "|---|" + "---|" * len(O["tags"])]
            L += [f"| {lab(a)} | " + " | ".join(f"{v:.3f}" for v in row) + " |" for a, row in zip(O["tags"], M)]
    L += ["", "## Trajectories in fixed planes", ""]
    for t in TAGS:
        f = GEO / "trajectory" / t / "summary.json"
        if not f.exists():
            continue
        Sm = json.loads(f.read_text())
        L += [f"### anchor {lab(t)}", "", "| plane | v1 | v2 | captured at 5000 (NLL / JEPA) | median captured | median step captured | median Adam captured (NLL / JEPA) |", "|---|---|---|---|---|---|---|"]
        for pn, p in Sm["planes"].items():
            L.append(f"| {pn} | {p['desc']['v1']} | {p['desc']['v2']} | {p['captured_final']['nll']:.2e} / {p['captured_final']['jepa']:.2e} | "
                     f"{p['captured_median']['nll']:.2e} / {p['captured_median']['jepa']:.2e} | {p['step_captured_median']['nll']:.2e} / {p['step_captured_median']['jepa']:.2e} | "
                     f"{p['arrow_captured_median']['nll_adam']:.2e} / {p['arrow_captured_median']['jepa_adam']:.2e} |")
        L += ["", "| displacement | " + " | ".join(SETS + ("top1", "top10", "top50", "top200", "top1000")) + " |", "|---|" + "---|" * 11]
        for k, c in Sm["capture"].items():
            L.append(f"| {k} | " + " | ".join(f"{c.get(s, float('nan')):.3f}" for s in SETS + ("top1", "top10", "top50", "top200", "top1000")) + " |")
        L.append("")
    for t in TAGS:
        f = GEO / "weak_slices" / f"{t}.json"
        if f.exists():
            W = json.loads(f.read_text())
            L += [f"### weak-direction slices, {lab(t)}", "", "| direction | λ_NLL | curv NLL | curv latent | slope latent | Taylor radius NLL / lat / JEPA |", "|---|---|---|---|---|---|"]
            for k, v in W.items():
                ev = "–" if v["eigenvalue"] is None else f"{v['eigenvalue']:.2e}"
                L.append(f"| {k} | {ev} | {v['curv_nll']:.2e} | {v['curv_lat']:.2e} | {v['slope_lat']:.2e} | "
                         f"{v['taylor_valid_radius_nll']:.2f} / {v['taylor_valid_radius_lat']:.2f} / {v['taylor_valid_radius_jepa']:.2f} |")
            L.append("")
    L += ["## Quadratic-model error on radius-1 planes (median relative error; r ≤ 0.5 / r > 1)", "", "| checkpoint | plane | objective | r ≤ 0.5 | r > 1 |", "|---|---|---|---|---|"]
    L += [f"| {lab(t)} | {p} | {k} | {a:.3f} | {b:.3f} |" for t, p, k, a, b in rows]
    FIG.mkdir(parents=True, exist_ok=True); (FIG / "geometry_data.md").write_text("\n".join(L))


def main():
    J, Z = load()
    g1_spectra(J, Z); g2_subspace_curvature(J); g3_scatter(J, Z); g4_energy(J); g5_overlap(); g6_trajectories(); g7_capture()
    rows = g8_taylor(); tables(J, rows)
    print("figures in", FIG)


if __name__ == "__main__":
    main()
