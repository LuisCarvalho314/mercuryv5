"""Figures + report for the exact-Hessian analysis at the final NLL / JEPA checkpoints (scripts/jax_landscape.py).

PYTHONPATH=.:src .venv/bin/python scripts/analysis/hessian_landscape_report.py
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
HL = LAND / "hessian_landscapes"
FIG = LAND / "figures"
TAGS = {"nll_seed=0_it=5000": "NLL solution", "jepa_seed=0_it=5000": "JEPA solution"}
HC = {"nll": "#257de0", "lat": "#f47230", "jepa": "#00b894"}          # validated categorical order
HN = {"nll": "H_NLL", "lat": "H_latent", "jepa": "H_JEPA"}
CLS = {"negative": "#ee7fac", "near_null": "#8c8c8c", "weak_positive": "#f2a600", "dominant": "#257de0"}
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 9, "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False,
                     "axes.spines.right": False, "grid.color": "#e6e6e6", "grid.linewidth": .6})


def avail():
    return [t for t in TAGS if (HL / t / "analysis.json").exists()]


def slog(x, lin=1e-12):
    return np.sign(x) * np.log10(1 + np.abs(x) / lin)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / f"{name}.png", dpi=180, bbox_inches="tight"); plt.close(fig)


def fig_spectra(tags):
    fig, ax = plt.subplots(1, len(tags), figsize=(6.5 * len(tags), 4.2), squeeze=False)
    for a, t in zip(ax[0], tags):
        for h in ("nll", "lat", "jepa"):
            lam = np.load(HL / t / f"eig_{h}.npz")["lam"]
            x = np.sign(lam) * np.log10(np.maximum(np.abs(lam), 1e-18))
            bins = np.linspace(-18, 2, 81)
            pos, neg = lam[lam > 0], lam[lam < 0]
            a.hist(np.log10(pos), bins=np.linspace(-18, 2, 81), histtype="step", lw=1.6, color=HC[h], label=f"{HN[h]}  λ > 0 ({len(pos)})")
            a.hist(np.log10(-neg), bins=np.linspace(-18, 2, 81), histtype="step", lw=1.2, ls="--", color=HC[h], label=f"{HN[h]}  λ < 0 ({len(neg)}), |λ|")
            del x, bins
        a.set_yscale("log"); a.set_xlabel("log10 |eigenvalue| (gauge-reduced logit coordinates, 6,240 eigenvalues)"); a.set_ylabel("count")
        a.set_title(f"{TAGS[t]}: complete spectra (solid positive, dashed negative)"); a.legend(fontsize=6); a.grid(True)
    save(fig, "fig1_spectra")


def fig_energy(tags, A):
    vecs = ["g_nll", "g_lat", "g_jepa", "adam_update", "displacement_native", "displacement_aligned"]
    thr = ["rel1e-08", "rel1e-06", "rel1e-04"]
    fig, ax = plt.subplots(len(thr), len(tags), figsize=(6.5 * len(tags), 3 * len(thr)), squeeze=False)
    for j, t in enumerate(tags):
        for i, th in enumerate(thr):
            a = ax[i, j]; bottom = np.zeros(len(vecs))
            for c, col in CLS.items():
                v = np.array([A[t]["projections"][f"nll/{k}"]["energy"][th][c] for k in vecs])
                a.bar(range(len(vecs)), v, bottom=bottom, color=col, label=c.replace("_", " "), edgecolor="white", lw=1)
                bottom += v
            a.set_xticks(range(len(vecs))); a.set_xticklabels([k.replace("_", "\n") for k in vecs], fontsize=6)
            a.set_ylim(0, 1); a.set_title(f"{TAGS[t]}: energy in H_NLL eigenspaces, near-null |λ| ≤ {th[3:]}·λmax")
            if i == 0 and j == 0:
                a.legend(fontsize=6, loc="upper right")
    save(fig, "fig2_gradient_energy")


def fig_coupling(tags):
    fig, ax = plt.subplots(2, len(tags), figsize=(6.5 * len(tags), 8), squeeze=False)
    for j, t in enumerate(tags):
        lam = np.load(HL / t / "eig_nll.npz")["lam"]; d = np.load(HL / t / "latent_diag_in_nll_basis.npy")
        a = ax[0, j]
        a.scatter(slog(lam), slog(d), s=2, alpha=.4, color=HC["lat"], rasterized=True)
        a.set_xlabel("NLL eigenvalue λ_i (signed log, lin 1e-12)"); a.set_ylabel("latent curvature v_iᵀ H_lat v_i (signed log)")
        a.set_title(f"{TAGS[t]}: latent curvature along each NLL eigenvector"); a.grid(True)
        a = ax[1, j]
        for name, col in (("latent_in_nll_null_eigs", HC["lat"]), ("jepa_in_nll_null_eigs", HC["jepa"])):
            f = HL / t / f"{name}.npy"
            if f.exists():
                e = np.sort(np.load(f))
                a.plot(np.arange(len(e)), slog(e), color=col, lw=1.6, label=name.replace("_in_nll_null_eigs", " Hessian restricted to H_NLL near-null subspace"))
        a.set_xlabel("index (sorted)"); a.set_ylabel("eigenvalue (signed log)"); a.legend(fontsize=6); a.grid(True)
        a.set_title(f"{TAGS[t]}: curvature inside the NLL near-null subspace (|λ| ≤ 1e-6 λmax)")
    save(fig, "fig3_latent_in_nll_basis")


def fig_clones(tags, A):
    fig, ax = plt.subplots(len(tags), 3, figsize=(15, 4.2 * len(tags)), squeeze=False)
    for i, t in enumerate(tags):
        C = A[t]["clones"]; occ = np.array([c["occupancy"] for c in C]); inact = np.array([c["inactive"] for c in C])
        for a, (k1, k2, lab) in zip(ax[i], (("grad_nll_in", "grad_lat_in", "incoming-logit gradient norm"),
                                             ("hdiag_nll_in", "hdiag_lat_in", "incoming diagonal Hessian (sum)"),
                                             ("block_nll_max", "block_lat_max", "max eigenvalue of outgoing-row block"))):
            for k, col, nm in ((k1, HC["nll"], "NLL"), (k2, HC["lat"], "latent")):
                y = np.abs(np.array([c[k] for c in C])) + 1e-20
                a.scatter(occ[~inact], y[~inact], s=14, color=col, label=f"{nm}, active")
                a.scatter(occ[inact], y[inact], s=14, facecolor="none", edgecolor=col, label=f"{nm}, inactive (< 0.1/N)")
            a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("clone occupancy (smoothed, training sequence)")
            a.set_title(f"{TAGS[t]}: |{lab}|"); a.grid(True)
        ax[i, 0].legend(fontsize=6)
    save(fig, "fig4_clones")


def fig_slices(tag):
    f = HL / tag / "slices.npz"
    if not f.exists():
        return
    S = np.load(f); J = json.loads((HL / tag / "slices.json").read_text())["directions"]; al = S["alphas"]
    names = list(J)
    fig, ax = plt.subplots(len(names), 4, figsize=(19, 3.4 * len(names)), squeeze=False, layout="constrained")
    for i, nm in enumerate(names):
        for j, (k, ex) in enumerate((("nll", S[f"{nm}/train_nll"]), ("lat", S[f"{nm}/latent"][:, 0]),
                                     ("jepa", S[f"{nm}/train_nll"] + S[f"{nm}/latent"][:, 0]))):
            a = ax[i, j]; c = len(al) // 2
            a.plot(al, ex - ex[c], color=HC[k], lw=1.8, label="exact")
            a.plot(al, S[f"{nm}/taylor2_{k}"] - ex[c], color=INK2, lw=1, ls="--", label="2nd-order Taylor (exact H)")
            a.set_xscale("symlog", linthresh=1e-2); a.set_yscale("symlog", linthresh=1e-8); a.grid(True)
            r = J[nm].get(f"taylor_valid_radius_{k}")
            if r:
                a.axvspan(-r, r, color="#e6e6e6", alpha=.5, lw=0)
            ev = J[nm].get("eigenvalue")
            a.set_title(f"{nm}{'' if ev is None else f' (λ={ev:.2e})'}: Δ{HN[k][2:]}", fontsize=7)
            if i == 0:
                a.legend(fontsize=6)
        a = ax[i, 3]
        a.plot(al, S[f"{nm}/effective_clones"], color=INK, lw=1.6, label="effective clones")
        a.plot(al, S[f"{nm}/active_clones"], color=INK2, lw=1, ls="--", label="active clones")
        a2 = a.inset_axes([0.62, 0.42, 0.36, 0.38]); a2.plot(al, S[f"{nm}/row_tv_max"], color=INK2, lw=1); a2.set_xscale("symlog", linthresh=1e-2)
        a2.set_title("max row TV", fontsize=6); a2.tick_params(labelsize=5)
        a.set_xscale("symlog", linthresh=1e-2); a.grid(True); a.set_title(f"{nm}: clone utilisation", fontsize=7)
        if i == 0:
            a.legend(fontsize=6, loc="lower left")
    for a in ax[-1]:
        a.set_xlabel("α (logit-space step, unit direction)")
    save(fig, f"fig5_slices_{tag.split('_')[0]}")


def fig_planes(tag):
    base = HL / tag / "planes"
    if not base.exists():
        return
    for d in sorted(base.glob("*_dense")):
        if not (d / "grid.npz").exists():
            continue
        G = np.load(d / "grid.npz"); a_, b_ = G["a"], G["b"]
        coarse = base / d.name.replace("_dense", "_coarse")
        St = np.load(coarse / "structure.npz") if (coarse / "structure.npz").exists() else None
        Gc = np.load(coarse / "grid.npz") if (coarse / "grid.npz").exists() else None
        fig, ax = plt.subplots(2, 4, figsize=(22, 10), layout="constrained")
        lat = G["latent"][..., 0]
        surf = (("train_nll", G["train_nll"], "observation NLL (nats)"), ("latent", lat, "latent KL, own frozen teacher"),
                ("jepa", G["train_nll"] + lat, "JEPA total"))
        for j, (k, Z, t) in enumerate(surf):
            a = ax[0, j]; Zr = Z - Z[len(a_) // 2, len(b_) // 2]
            lim = np.nanpercentile(np.abs(Zr), 99) or 1e-12
            cs = a.contourf(a_, b_, Zr.T, levels=21, cmap="RdBu_r", vmin=-lim, vmax=lim)
            qk = {"train_nll": "quad_nll", "latent": "quad_lat", "jepa": "quad_jepa"}[k]
            a.contour(a_, b_, (G[qk] - Z[len(a_) // 2, len(b_) // 2]).T, levels=cs.levels, colors=INK2, linewidths=.5, linestyles="--")
            fig.colorbar(cs, ax=a, fraction=.046); a.set_title(f"Δ {t}\n(dashed: 2nd-order Taylor, same levels)", fontsize=7)
            a.plot(0, 0, "k*", ms=9)
            for m, (vec, col, lab) in enumerate(((-G["grad_nll"], HC["nll"], "−∇NLL"), (-G["grad_lat"], HC["lat"], "−∇latent"), (G["adam"], INK, "Adam"))):
                n = np.linalg.norm(vec)
                if n > 0:
                    v = vec / n * a_[-1] * .35
                    a.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=col, lw=1.4))
                    a.annotate(lab, xy=v, xytext=(4, 4 + 9 * m), textcoords="offset points", color=INK, fontsize=6)
        a = ax[0, 3]
        for k, col in (("train_nll", HC["nll"]), ("latent", HC["lat"])):
            Z = G[k] if k == "train_nll" else lat
            Q = G["quad_nll"] if k == "train_nll" else G["quad_lat"]
            z0 = Z[len(a_) // 2, len(b_) // 2]
            rr = np.sqrt(a_[:, None] ** 2 + b_[None] ** 2).ravel()
            err = np.abs((Z - Q).ravel()) / np.maximum(np.abs((Z - z0).ravel()), 1e-15)
            a.scatter(rr, err, s=4, color=col, label=k)
        a.set_yscale("log"); a.set_xlabel("radius"); a.set_title("relative Taylor error |exact − quad| / |Δexact|"); a.grid(True); a.legend(fontsize=6)
        panels = [("effective_clones", G["effective_clones"], a_, b_, "effective clones"), ("row_tv_max", G["row_tv_max"], a_, b_, "max row TV vs origin")]
        if St is not None and Gc is not None:
            ac = Gc["a"]; n = len(ac)
            panels += [("tv", St["mono_analytical_canonical_action_tv"].reshape(n, n), ac, ac, "physical TV (held-out)"),
                       ("pur", St["mono_analytical_canonical_purity"].reshape(n, n), ac, ac, "canonical purity")]
        else:
            panels += [("heldout", G["heldout_nll_bits"], a_, b_, "held-out NLL (bits)"), ("mi", G["mi_within"], a_, b_, "within-class I(clone; t)")]
        for a, (k, Z, xa, xb, t) in zip(ax[1], panels):
            cs = a.contourf(xa, xb, Z.T, levels=15, cmap="Blues"); fig.colorbar(cs, ax=a, fraction=.046)
            a.plot(0, 0, "k*", ms=9); a.set_title(t, fontsize=8)
        dirs = json.loads((HL / tag / "planes.json").read_text()).get(d.name, {}).get("directions", ["d1", "d2"])
        for a in list(ax[0, :3]) + list(ax[1]):
            a.set_xlabel(f"α along {dirs[0]}"); a.set_ylabel(f"β along {dirs[1]}")
        fig.suptitle(f"{TAGS[tag]} — plane {d.name}", fontsize=10)
        save(fig, f"fig6_plane_{tag.split('_')[0]}_{d.name}")


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]


def f3(v):
    if v is None:
        return "–"
    return f"{v:.3g}" if 1e-3 <= abs(v) < 1e4 or v == 0 else f"{v:.2e}"


def report(tags, A):
    L = ["# Exact Hessian analysis at the final NLL and JEPA solutions (seed 0, iteration 5,000)", ""]
    for t in tags:
        a = A[t]; L += [f"## {TAGS[t]} ({t})", "", "### Validation", "", "```", json.dumps(a["checks"], indent=1), "```", ""]
        L += ["### Spectra (gauge-reduced, 6,240 dims)", ""]
        rows = []
        for h in ("nll", "lat", "jepa"):
            s = a[f"spectrum_{h}"]
            rows.append([HN[h], f3(s["max"]), f3(s["min"]), f3(s["trace"]), f3(s["frobenius"]), f3(s["effective_rank"]), f3(s["negative_mass"])]
                        + [f"{s[k]['positive']}/{s[k]['near_zero']}/{s[k]['negative']}" for k in ("rel1e-10", "rel1e-08", "rel1e-06", "rel1e-04")])
        L += table(["Hessian", "λmax", "λmin", "trace", "‖·‖F", "eff. rank", "neg. mass", "+/0/− @1e-10", "@1e-8", "@1e-6", "@1e-4"], rows)
        L += ["### Gradients", "", "```", json.dumps(a["gradients"]), "```", ""]
        L += ["### Energy fractions in H_NLL eigenspaces (negative / near-null / weak positive / dominant)", ""]
        rows = []
        for k in ("g_nll", "g_lat", "g_jepa", "adam_update", "displacement_native", "displacement_aligned"):
            p = a["projections"][f"nll/{k}"]
            rows.append([k] + ["/".join(f3(p["energy"][th][c]) for c in ("negative", "near_null", "weak_positive", "dominant"))
                               for th in ("rel1e-08", "rel1e-06", "rel1e-04")] + [f3(p["rayleigh"])])
        L += table(["vector", "@1e-8", "@1e-6", "@1e-4", "Rayleigh quotient in H_NLL"], rows)
        for b in ("lat", "jepa"):
            rows = []
            for k in ("g_nll", "g_lat", "g_jepa"):
                p = a["projections"][f"{b}/{k}"]
                rows.append([k] + ["/".join(f3(p["energy"][th][c]) for c in ("negative", "near_null", "weak_positive", "dominant")) for th in ("rel1e-08", "rel1e-06")])
            L += [f"Energy in {HN[b]} eigenspaces:", ""] + table(["vector", "@1e-8", "@1e-6"], rows)
        L += ["### Directional curvature (per unit length)", ""]
        L += table(["direction", "H_NLL", "H_latent", "H_JEPA"], [[k, f3(v["nll"]), f3(v["lat"]), f3(v["jepa"])] for k, v in a["directional_curvature"].items()])
        L += ["### Latent and JEPA curvature in the NLL near-null subspace", ""]
        L += table(["threshold", "dim", "latent diag mean", "latent eig min/max", "latent +/− frac", "JEPA +/− frac", "JEPA eig min", "coupling to rest ‖·‖F", "null block ‖·‖F / total"],
                   [[k, v["dim"], f3(v["latent_diag_mean"]), f"{f3(v['latent_sub_eig_min'])} / {f3(v['latent_sub_eig_max'])}",
                     f"{f3(v['latent_sub_positive_frac'])}/{f3(v['latent_sub_negative_frac'])}", f"{f3(v['jepa_sub_positive_frac'])}/{f3(v['jepa_sub_negative_frac'])}",
                     f3(v["jepa_sub_eig_min"]), f3(v["coupling_null_to_rest_frob"]), f3(v["latent_null_block_frob"] / v["latent_total_frob"])]
                    for k, v in a["nll_near_null_subspace"].items()])
        L += [f"Latent Hessian in the NLL eigenbasis: diagonal share of ‖·‖F² = {f3(a['latent_in_nll_basis']['diag_frobenius_share'])}.", ""]
        L += ["### Eigenspace overlap (mean squared cosine; random baseline k/6240)", ""]
        L += table(["pair", "value"], [[k, f3(v) if not isinstance(v, dict) else f"dims {v['dims']}: {f3(v['overlap'])}"] for k, v in a["overlap"].items()])
        L += ["### Inactive clones", "", f"Inactive (occupancy < 0.1/N): {a['inactive_clones']}; their share of a uniform direction's norm: "
              f"{f3(a['inactive_parameter_share'])}.", ""]
        rows = []
        for b, key in (("nll", "inactive_participation"), ("lat", "inactive_participation_lat_basis"), ("jepa", "inactive_participation_jepa_basis")):
            p = a[key]["rel1e-06"]
            rows.append([HN[b]] + [f3(p[c]) for c in ("negative", "near_null", "weak_positive", "dominant")])
        L += table(["eigenbasis", "negative", "near-null", "weak positive", "dominant"], rows)
        sj = HL / t / "slices.json"
        if sj.exists():
            J = json.loads(sj.read_text())["directions"]
            L += ["### 1-D slices along Hessian eigen-directions", "", "Slopes / curvatures per unit logit step; Taylor radius = smallest |α| "
                  "where the 2nd-order prediction of the change misses by > 10%.", ""]
            L += table(["direction", "λ", "slope NLL", "slope latent", "curv NLL", "curv latent", "curv JEPA", "Taylor radius NLL", "latent", "JEPA", "max row TV at α=1"],
                       [[k, f3(v.get("eigenvalue")), f3(v["slope_nll"]), f3(v["slope_lat"]), f3(v["curv_nll"]), f3(v["curv_lat"]), f3(v["curv_jepa"]),
                         f3(v["taylor_valid_radius_nll"]), f3(v["taylor_valid_radius_lat"]), f3(v["taylor_valid_radius_jepa"]), f3(v["row_tv_max_at_1"])]
                        for k, v in J.items()])
    (LAND / "hessian_report_data.md" if FIG == LAND / "figures" else FIG / "hessian_report_data.md").write_text("\n".join(L))
    return L


def main():
    global FIG, TAGS
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--iteration", type=int, default=5000)
    it = ap.parse_args().iteration
    if it != 5000:
        FIG = LAND / "figures" / f"it={it}"
        TAGS = {f"nll_seed=0_it={it}": f"NLL run, iteration {it}", f"jepa_seed=0_it={it}": f"JEPA run, iteration {it}"}
    tags = avail()
    A = {t: json.loads((HL / t / "analysis.json").read_text()) for t in tags}
    if tags:
        fig_spectra(tags); fig_energy(tags, A); fig_coupling(tags); fig_clones(tags, A)
    for t in tags:
        fig_slices(t); fig_planes(t)
    print("\n".join(report(tags, A)))


if __name__ == "__main__":
    main()
