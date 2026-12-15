"""Loss-landscape atlas: comparable contour maps, local-geometry maps, 3-D surfaces and cross-sections of the exact
NLL / latent / JEPA objectives on Hessian-derived planes (scripts/jax_landscape_geometry.py --stage atlas).

Local geometry of each 2-D surface is classified at every grid point from its own finite-difference gradient g and
2x2 Hessian (eigenvalues k1 >= k2, eigenvectors e1, e2), with a per-panel curvature scale s = 95th percentile of
max(|k1|, |k2|) and tau = 0.02 s:
  bowl   k2 > tau                      dome    k1 < -tau
  saddle k1 > tau and k2 < -tau
  valley k1 > tau, |k2| <= tau and the point is within one grid step of the minimum across the valley (|g.e1| <= k1 h)
  ridge  k2 < -tau, |k1| <= tau and within one grid step of the maximum across the ridge (|g.e2| <= |k2| h)
  plateau |k1|, |k2| <= tau and |g| <= 2 % of the panel's 95th-percentile |g|
  slope  everything else (flanks)
Anisotropy = log10(|k1| / |k2|) where both exceed 1e-3 tau.

Output: results/diagnostics/jepa_landscape_l23/figures/atlas/
PYTHONPATH=.:src .venv/bin/python scripts/analysis/landscape_atlas.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap, SymLogNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LAND = ROOT / "results/diagnostics/jepa_landscape_l23"
HL = LAND / "hessian_landscapes"
FIG = LAND / "figures" / "atlas"
TAGS = [f"{m}_seed=0_it={i}" for i in (250, 500, 5000) for m in ("nll", "jepa")]
PLANES = {"atlas_saddle": "H_NLL stiff (top-1) × most negative (neg-1)",
          "atlas_jepa_saddle": "H_JEPA top-1 × most negative",
          "atlas_stiff_weak5": "H_NLL top-1 × bottom-5 % |λ_NLL| eigenvector with largest latent-gradient component",
          "atlas_latent_weak5": "latent gradient projected on bottom-5 % |λ_NLL| × H_NLL top-1"}
RADII = (0.5, 3., 15.)
OBJ = (("nll", "observation NLL"), ("lat", "latent KL (frozen own teacher)"), ("jepa", "JEPA = NLL + latent"))
OBJC = {"nll": "#257de0", "lat": "#f47230", "jepa": "#00b894"}
CLASSES = ("bowl", "valley", "saddle", "ridge", "dome", "plateau", "slope")
CLC = {"bowl": "#257de0", "valley": "#00b894", "saddle": "#ee7fac", "ridge": "#f47230", "dome": "#8e5cc4",
       "plateau": "#bdbdbd", "slope": "#f3f3f3"}
INK, INK2 = "#191919", "#666666"
LIN = 1e-6
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 9, "legend.fontsize": 7, "legend.frameon": False, "grid.color": "#e6e6e6", "grid.linewidth": .6})


def lab(t):
    return f"{t.split('_seed=')[0].upper()} run, it {t.split('it=')[1]}"


def load(tag, plane, r):
    d = HL / tag / "planes" / f"{plane}_r{r:g}_dense"
    if not (d / "grid.npz").exists():
        return None
    G = dict(np.load(d / "grid.npz"))
    G["nll"] = G["train_nll"]; G["lat"] = G["latent"][..., 0]; G["jepa"] = G["nll"] + G["lat"]
    return G


def info(tag, plane, r):
    f = HL / tag / "planes.json"
    if not f.exists():
        return None
    return json.loads(f.read_text()).get(f"{plane}_r{r:g}_dense")


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight"); plt.close(fig)


# --------------------------------------------------------------------------- local geometry
def geometry(Z, a, b):
    h = a[1] - a[0]
    ga, gb = np.gradient(Z, a, b)
    haa = np.gradient(ga, a, axis=0); hbb = np.gradient(gb, b, axis=1); hab = 0.5 * (np.gradient(ga, b, axis=1) + np.gradient(gb, a, axis=0))
    tr, det = haa + hbb, haa * hbb - hab ** 2
    disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    k1, k2 = tr / 2 + disc, tr / 2 - disc
    th = 0.5 * np.arctan2(2 * hab, haa - hbb)                       # angle of e1 (largest eigenvalue)
    e1 = np.stack([np.cos(th), np.sin(th)], -1); e2 = np.stack([-np.sin(th), np.cos(th)], -1)
    g = np.stack([ga, gb], -1); gn = np.linalg.norm(g, axis=-1)
    s = np.percentile(np.maximum(np.abs(k1), np.abs(k2)), 95); tau = 0.02 * s
    gs = np.percentile(gn, 95)
    c = np.full(Z.shape, "slope", dtype=object)
    c[k2 > tau] = "bowl"; c[k1 < -tau] = "dome"; c[(k1 > tau) & (k2 < -tau)] = "saddle"
    val = (k1 > tau) & (np.abs(k2) <= tau) & (np.abs((g * e1).sum(-1)) <= k1 * h)
    rid = (k2 < -tau) & (np.abs(k1) <= tau) & (np.abs((g * e2).sum(-1)) <= np.abs(k2) * h)
    c[val] = "valley"; c[rid] = "ridge"
    c[(np.abs(k1) <= tau) & (np.abs(k2) <= tau) & (gn <= 0.02 * gs)] = "plateau"
    ok = (np.abs(k1) > 1e-3 * tau) & (np.abs(k2) > 1e-3 * tau)
    an = np.where(ok, np.log10(np.abs(k1) / np.where(ok, np.abs(k2), 1)), np.nan)
    an = np.where(np.abs(k1) >= np.abs(k2), an, -an)                 # always >= 0
    return dict(cls=c, k1=k1, k2=k2, aniso=np.abs(an), grad=gn, e1=e1, tau=tau, s=s)


def valley_path(Z, a, b):
    """Path of minima: for each position along the softer axis, argmin across the stiffer axis."""
    stiff_a = np.ptp(Z, axis=0).mean() > np.ptp(Z, axis=1).mean()   # Z varies more along a (axis 0)?
    if stiff_a:
        return a[np.argmin(Z, axis=0)], b
    return a, b[np.argmin(Z, axis=1)]


# --------------------------------------------------------------------------- 1. comparable contour maps
def fig_contours(plane, r):
    rows = [t for t in TAGS if load(t, plane, r) is not None]
    if not rows:
        return
    norm = SymLogNorm(linthresh=LIN, vmin=-1., vmax=1., base=10)
    levels = np.concatenate([-np.logspace(0, -6, 13), [0.], np.logspace(-6, 0, 13)])
    fig, ax = plt.subplots(len(rows), 4, figsize=(19, 4.3 * len(rows)), layout="constrained", squeeze=False)
    for i, t in enumerate(rows):
        G = load(t, plane, r); a, b = G["a"], G["b"]; c = len(a) // 2; inf = info(t, plane, r) or {}
        dirs = inf.get("directions", ["v1", "v2"])
        for j, (k, ttl) in enumerate(OBJ):
            A = ax[i, j]; Z = G[k] - G[k][c, c]
            cs = A.contourf(a, b, np.clip(Z, -1, 1).T, levels=levels, norm=norm, cmap="RdBu_r", extend="both")
            A.contour(a, b, Z.T, levels=levels, colors=INK, linewidths=.25)
            Zq = G[f"quad_{k}"] - G[k][c, c]
            A.contour(a, b, Zq.T, levels=levels[::2], colors="#f2a600", linewidths=.8, linestyles="--")
            pa, pb = valley_path(Z, a, b); A.plot(pa, pb, color=INK, lw=1.1, ls=":", label="path of minima across the stiffer axis")
            im = np.unravel_index(np.argmin(Z), Z.shape); A.plot(a[im[0]], b[im[1]], "x", color="white", ms=9, mew=2.2)
            A.plot(a[im[0]], b[im[1]], "x", color=INK, ms=7, mew=1, label=f"in-plane minimum (Δ={Z.min():.1e})")
            A.plot(0, 0, "*", color="#f2a600", mec=INK, ms=11)
            for key, col, nm in (("grad_nll", "#257de0", "−∇NLL"), ("grad_lat", "#f47230", "−∇latent")):
                v = -np.asarray(G[key]); n_ = np.linalg.norm(v)
                if n_ > 0:
                    v = v / n_ * 0.22 * r; A.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6))
            A.set_aspect("equal"); A.set_title(f"{lab(t)} — Δ {ttl}", fontsize=8)
            A.set_xlabel(dirs[0], fontsize=7); A.set_ylabel(dirs[1], fontsize=7)
            if i == 0 and j == 0:
                A.legend(fontsize=6, loc="lower left")
        geo = geometry(G["jepa"], a, b); A = ax[i, 3]
        idx = np.vectorize(CLASSES.index)(geo["cls"])
        A.pcolormesh(a, b, idx.T, cmap=ListedColormap([CLC[k] for k in CLASSES]), norm=BoundaryNorm(np.arange(-.5, len(CLASSES)), len(CLASSES)), shading="nearest")
        A.contour(a, b, (G["jepa"] - G["jepa"][c, c]).T, levels=levels, colors=INK, linewidths=.25)
        A.plot(0, 0, "*", color="#f2a600", mec=INK, ms=11); A.set_aspect("equal")
        A.set_title(f"{lab(t)} — local geometry of the JEPA surface", fontsize=8)
    tk = [-1, -1e-2, -1e-4, -1e-6, 0, 1e-6, 1e-4, 1e-2, 1]
    cb = fig.colorbar(cs, ax=ax[:, :3], location="bottom", shrink=.5, aspect=40, ticks=tk,
                      label="Δ loss relative to ★ (nats; symmetric log, linear below 1e-6; blue = lower than ★)")
    cb.ax.set_xticklabels(["−1", "−1e-2", "−1e-4", "−1e-6", "0", "1e-6", "1e-4", "1e-2", "1"])
    h = [plt.Rectangle((0, 0), 1, 1, color=CLC[k], ec=INK2, lw=.4) for k in CLASSES]
    fig.legend(h, CLASSES, loc="outside lower right", ncol=len(CLASSES))
    fig.suptitle(f"{PLANES[plane]} — radius {r:g} logit units. Filled: exact; orange dashed: 2nd-order Taylor at ★ (same levels); "
                 "arrows: −∇NLL (blue), −∇latent (orange)", fontsize=10)
    save(fig, f"contours_{plane}_r{r:g}")


# --------------------------------------------------------------------------- 2. local geometry maps for all three objectives
def fig_geometry(plane, r):
    rows = [t for t in TAGS if load(t, plane, r) is not None]
    if not rows:
        return []
    out = []
    fig, ax = plt.subplots(len(rows), 3, figsize=(14, 4.3 * len(rows)), layout="constrained", squeeze=False)
    cmap = ListedColormap([CLC[k] for k in CLASSES]); bn = BoundaryNorm(np.arange(-.5, len(CLASSES)), len(CLASSES))
    for i, t in enumerate(rows):
        G = load(t, plane, r); a, b = G["a"], G["b"]; c = len(a) // 2
        for j, (k, ttl) in enumerate(OBJ):
            A = ax[i, j]; geo = geometry(G[k], a, b)
            idx = np.vectorize(CLASSES.index)(geo["cls"])
            A.pcolormesh(a, b, idx.T, cmap=cmap, norm=bn, shading="nearest")
            cs = A.contour(a, b, geo["aniso"].T, levels=[1, 2, 3], colors=INK, linewidths=[.5, .8, 1.1])
            A.clabel(cs, fmt=lambda v: f"10^{v:.0f}", fontsize=6)
            q = slice(None, None, 3)
            A.quiver(a[q], b[q], geo["e1"][q, q, 0].T, geo["e1"][q, q, 1].T, color=INK2, headwidth=0, headlength=0, headaxislength=0,
                     pivot="middle", scale=28, width=.003)
            A.plot(0, 0, "*", color="#f2a600", mec=INK, ms=11); A.set_aspect("equal")
            fr = {kk: float((geo["cls"] == kk).mean()) for kk in CLASSES}
            A.set_title(f"{lab(t)} — {ttl}\n" + ", ".join(f"{kk} {v:.0%}" for kk, v in fr.items() if v >= .01), fontsize=7)
            Z = G[k] - G[k][c, c]
            out.append(dict(tag=t, plane=plane, r=r, obj=k, **fr, aniso_median=float(np.nanmedian(geo["aniso"])),
                            min_delta=float(Z.min()), max_delta=float(Z.max()),
                            argmin_radius=float(np.hypot(*np.array([a[np.unravel_index(np.argmin(Z), Z.shape)[0]], b[np.unravel_index(np.argmin(Z), Z.shape)[1]]]))),
                            taylor_err_median=float(np.median(np.abs(Z - (G[f'quad_{k}'] - G[k][c, c]))[np.abs(Z) > 1e-12] / np.abs(Z)[np.abs(Z) > 1e-12])),
                            k_at_anchor=[float(geo["k1"][c, c]), float(geo["k2"][c, c])]))
    h = [plt.Rectangle((0, 0), 1, 1, color=CLC[k], ec=INK2, lw=.4) for k in CLASSES]
    fig.legend(h, CLASSES, loc="outside lower center", ncol=len(CLASSES))
    fig.suptitle(f"Local geometry — {PLANES[plane]}, radius {r:g}. Black contours: anisotropy |κ1/κ2| = 10, 100, 1000; "
                 "grey ticks: stiffest in-plane direction", fontsize=9)
    save(fig, f"geometry_{plane}_r{r:g}")
    return out


# --------------------------------------------------------------------------- 3. 3-D surfaces
def fig_surfaces(plane):
    for t in TAGS:
        if load(t, plane, RADII[0]) is None:
            continue
        fig = plt.figure(figsize=(16, 13), layout="constrained")
        for i, r in enumerate(RADII):
            G = load(t, plane, r)
            if G is None:
                continue
            a, b = G["a"], G["b"]; c = len(a) // 2; A_, B_ = np.meshgrid(a, b, indexing="ij")
            for j, (k, ttl) in enumerate(OBJ):
                A = fig.add_subplot(len(RADII), 3, 3 * i + j + 1, projection="3d")
                Z = G[k] - G[k][c, c]; Zq = G[f"quad_{k}"] - G[k][c, c]
                hi = np.percentile(Z, 99); lo = Z.min(); Zc = np.clip(Z, lo, hi)
                A.plot_surface(A_, B_, Zc, cmap="viridis", rstride=1, cstride=1, linewidth=0, antialiased=True, alpha=.95)
                A.plot_wireframe(A_, B_, np.clip(Zq, lo, hi), rstride=3, cstride=3, color="#f47230", linewidth=.5, alpha=.7)
                A.contour(A_, B_, Zc, zdir="z", offset=lo, levels=12, cmap="viridis", linewidths=.6)
                A.scatter([0], [0], [0], color="#f2a600", edgecolor=INK, s=40, depthshade=False)
                A.set_zlim(lo, hi); A.view_init(elev=32, azim=-58)
                A.set_title(f"{ttl}, radius {r:g}\nΔ range [{Z.min():.1e}, {Z.max():.1e}] (z clipped at 99th pct)", fontsize=7)
                A.set_xlabel("v1", fontsize=7); A.set_ylabel("v2", fontsize=7); A.tick_params(labelsize=6)
        fig.suptitle(f"{lab(t)} — {PLANES[plane]}. Surface: exact Δ loss; orange wireframe: 2nd-order Taylor at ★", fontsize=10)
        save(fig, f"surface3d_{plane}_{t}")


# --------------------------------------------------------------------------- 4. cross-sections
def fig_profiles(plane):
    rows = [t for t in TAGS if load(t, plane, RADII[1]) is not None]
    if not rows:
        return
    fig, ax = plt.subplots(len(rows), 2 * len(RADII), figsize=(4 * 2 * len(RADII), 3.1 * len(rows)), layout="constrained", squeeze=False)
    for i, t in enumerate(rows):
        for jr, r in enumerate(RADII):
            G = load(t, plane, r)
            if G is None:
                continue
            a, b = G["a"], G["b"]; c = len(a) // 2
            for jd, (axis, nm, xs) in enumerate(((0, "along v1 (β = 0)", a), (1, "along v2 (α = 0)", b))):
                A = ax[i, 2 * jr + jd]
                for k, _ in OBJ:
                    Z = G[k] - G[k][c, c]; Zq = G[f"quad_{k}"] - G[k][c, c]
                    y, yq = (Z[:, c], Zq[:, c]) if axis == 0 else (Z[c, :], Zq[c, :])
                    A.plot(xs, y, color=OBJC[k], lw=1.5, label=f"{k} exact"); A.plot(xs, yq, color=OBJC[k], lw=.9, ls="--", label=f"{k} quadratic")
                A.set_yscale("symlog", linthresh=LIN); A.axhline(0, color=INK2, lw=.5); A.axvline(0, color=INK2, lw=.5); A.grid(True)
                A.set_title(f"{lab(t)}: {nm}, radius {r:g}", fontsize=7)
                if i == 0 and jr == 0 and jd == 0:
                    A.legend(fontsize=6, ncol=2)
    fig.suptitle(f"Cross-sections through ★ — {PLANES[plane]} (Δ loss, symmetric log, linear below 1e-6)", fontsize=10)
    save(fig, f"profiles_{plane}")


def table(rows):
    L = ["# Landscape atlas: local-geometry composition per plane, radius and objective", "",
         "Fractions of grid points in each local-geometry class (definitions in scripts/analysis/landscape_atlas.py), median anisotropy "
         "log10|κ1/κ2|, in-plane minimum Δ and its distance from ★, median relative error of the 2nd-order Taylor model, in-plane "
         "curvatures (κ1, κ2) at ★ (finite differences).", "",
         "| checkpoint | plane | r | objective | " + " | ".join(CLASSES) + " | aniso | min Δ | argmin r | Taylor err | κ at ★ |",
         "|---|---|---|---|" + "---|" * len(CLASSES) + "---|---|---|---|---|"]
    for d in rows:
        L.append(f"| {lab(d['tag'])} | {d['plane']} | {d['r']:g} | {d['obj']} | " + " | ".join(f"{d[k]:.2f}" for k in CLASSES)
                 + f" | {d['aniso_median']:.2f} | {d['min_delta']:.2e} | {d['argmin_radius']:.2f} | {d['taylor_err_median']:.2e} | "
                 f"{d['k_at_anchor'][0]:.2e}, {d['k_at_anchor'][1]:.2e} |")
    (FIG / "atlas_data.md").write_text("\n".join(L))


def main():
    rows = []
    for plane in PLANES:
        for r in RADII:
            fig_contours(plane, r); rows += fig_geometry(plane, r)
        fig_surfaces(plane); fig_profiles(plane)
    if rows:
        table(rows)
    print("atlas figures in", FIG, len(rows), "panels")


if __name__ == "__main__":
    main()
