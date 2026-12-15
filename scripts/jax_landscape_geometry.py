"""Loss-landscape geometry from the existing exact Hessians (no new Hessian computations, no PCA, no random directions).

Reuses results/diagnostics/jepa_landscape_l23/{hessians,hessian_landscapes}/<tag>/ (H_*_logit.npy, eig_*.npz,
coefficients.npz, analysis.json) for tags {nll,jepa}_seed=0_it={250,500,5000} and the mechanism-study checkpoints.
All coordinates are gauge-reduced (fixed Helmert basis Q, identical at every checkpoint, so eigenbases are comparable
across checkpoints). The latent objective is always evaluated against frozen teacher posteriors (the anchor checkpoint's
own teacher for surfaces; each checkpoint's own teacher for its gradient arrows).

Stages (jax env, XLA_FLAGS=--xla_cpu_multi_thread_eigen=false JAX_PLATFORMS=cpu):
  subspaces --tag T   weak (bottom 1 % / 5 % by |lambda_NLL|), strictly near-null, negative and dominant NLL subspaces:
                      latent and JEPA curvature inside each, coupling to the rest, vector energies; compact eigenvectors
  overlap             eigenspace overlap between all checkpoints (top-k, negative, weak subspaces)
  weak --tag T        stiff-weak and latent-in-weak-NLL planes (exact + 2nd-order Taylor) and 1-D slices along weak
                      directions, via jax_landscape.stage_planes with added directions
  trajectory --tag T  both optimisation trajectories in fixed Hessian-eigenvector planes of the anchor checkpoint T:
                      projections, captured displacement, gradient / Adam arrows, exact and quadratic surfaces,
                      subspace capture of the trajectory segments and of the NLL-JEPA divergence
Output: results/diagnostics/jepa_landscape_l23/geometry/
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax_hessian as jh  # noqa: E402
import jax_landscape as jl  # noqa: E402

GEO = jl.LAND / "geometry"
TAGS = [f"{m}_seed=0_it={i}" for i in (250, 500, 5000) for m in ("nll", "jepa")]
NULL_T, DOM_T = 1e-6, 1e-2
WEAK = {"weak1": 0.01, "weak5": 0.05}
KTOP = 200


def Qmat():
    W0 = np.load(jl.MECH / "problems" / "nll_seed=0.npz")["W0"]
    return jh.Coords(W0, W0.shape).Q()


def sets(lam):
    """Index sets of H_NLL eigenvectors. Weak sets are by absolute eigenvalue rank (gauge already removed)."""
    n = len(lam); amax = np.abs(lam).max(); order = np.argsort(np.abs(lam))
    S = {k: np.sort(order[:int(round(f * n))]) for k, f in WEAK.items()}
    S["near_null"] = np.flatnonzero(np.abs(lam) <= NULL_T * amax)
    S["negative"] = np.flatnonzero(lam < -NULL_T * amax)
    S["weak_positive"] = np.flatnonzero((lam > NULL_T * amax) & (lam <= DOM_T * amax))
    S["dominant"] = np.flatnonzero(lam > DOM_T * amax)
    return S


def spec_summary(lam):
    a = np.abs(lam); amax = a.max(); p = a / a.sum()
    pos = lam[lam > NULL_T * amax]
    return dict(n=len(lam), max=float(lam.max()), min=float(lam.min()), n_negative=int((lam < -NULL_T * amax).sum()),
                n_near_null=int((a <= NULL_T * amax).sum()), negative_mass=float(a[lam < 0].sum() / a.sum()),
                effective_rank=float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())),
                participation_rank=float(a.sum() ** 2 / (a ** 2).sum()),
                pos_condition=float(pos.max() / pos.min()) if len(pos) else None,
                quantiles={str(q): float(np.quantile(lam, q)) for q in (0, .01, .05, .25, .5, .75, .95, .99, 1)},
                abs_quantiles={str(q): float(np.quantile(a, q)) for q in (.01, .05, .5, .95)})


# =========================================================================== subspaces
def stage_subspaces(args):
    t0 = time.perf_counter(); tag = args.tag
    Q = Qmat(); out = GEO / "subspaces"; out.mkdir(parents=True, exist_ok=True)
    lam, V = jl.load_eig(tag, "nll"); lam_l, V_l = jl.load_eig(tag, "lat"); lam_j, V_j = jl.load_eig(tag, "jepa")
    Hn, Hl = jl.load_H(tag)
    Hl_r = Q.T @ Hl @ Q; del Hl, Hn
    L = V.T @ Hl_r @ V; L = 0.5 * (L + L.T)                          # latent Hessian in the NLL eigenbasis
    ld = np.diag(L).copy(); trL = float(np.trace(L)); n = len(lam)
    amax_n, amax_l = np.abs(lam).max(), np.abs(lam_l).max()
    co = np.load(jl.dest(tag) / "coefficients.npz")
    vecs = {k.split("__", 1)[1]: co[k] for k in co.files if k.startswith("nll__")}
    S = sets(lam); res = dict(tag=tag, spectra=dict(nll=spec_summary(lam), lat=spec_summary(lam_l), jepa=spec_summary(lam_j)), sets={})
    near = set(S["near_null"].tolist())
    for name, idx in S.items():
        r = dict(dim=int(len(idx)))
        if len(idx):
            Lss = L[np.ix_(idx, idx)]; ev_l = np.linalg.eigvalsh(Lss)
            ev_j = np.linalg.eigvalsh(np.diag(lam[idx]) + Lss)
            row = (L[idx] ** 2).sum(); inside = (Lss ** 2).sum()
            r.update(nll_range=[float(lam[idx].min()), float(lam[idx].max())],
                     nll_abs_max_rel=float(np.abs(lam[idx]).max() / amax_n),
                     overlap_with_near_null=float(len(near & set(idx.tolist())) / len(idx)),
                     latent_rayleigh_mean=float(ld[idx].mean()), latent_rayleigh_median=float(np.median(ld[idx])),
                     latent_rayleigh_pos_frac=float((ld[idx] > NULL_T * amax_l).mean()),
                     latent_rayleigh_neg_frac=float((ld[idx] < -NULL_T * amax_l).mean()),
                     latent_enrichment=float(ld[idx].mean() / (trL / n)),                       # 1 = uniform share
                     latent_trace_share=float(ld[idx].sum() / trL),
                     latent_sub_eig=[float(ev_l.min()), float(ev_l.max())],
                     latent_sub_n_pos=int((ev_l > NULL_T * amax_l).sum()), latent_sub_n_neg=int((ev_l < -NULL_T * amax_l).sum()),
                     latent_coupling_out_share=float(1 - inside / row) if row > 0 else None,
                     jepa_sub_eig=[float(ev_j.min()), float(ev_j.max())],
                     nll_sub_n_neg=int((lam[idx] < -NULL_T * amax_n).sum()),
                     jepa_sub_n_neg=int((ev_j < -NULL_T * amax_n).sum()),
                     jepa_sub_n_pos=int((ev_j > NULL_T * amax_n).sum()),
                     diag_lift_frac=float(((lam[idx] + ld[idx]) > 0).mean()),
                     energy={k: float((v[idx] ** 2).sum() / (v ** 2).sum()) for k, v in vecs.items()},
                     energy_uniform=float(len(idx) / n))
        res["sets"][name] = r
    # per-NLL-eigenvector curvature table (for scatter plots) and compact eigenvector sets for overlaps
    ol, oj = np.argsort(-lam_l), np.argsort(-lam_j); on = np.argsort(-lam)
    np.savez(out / f"{tag}.npz", lam_nll=lam, lam_lat=lam_l, lam_jepa=lam_j, latent_diag_in_nll=ld,
             V_nll_top=V[:, on[:KTOP]], V_lat_top=V_l[:, ol[:KTOP]], V_jepa_top=V_j[:, oj[:KTOP]],
             V_nll_neg=V[:, S["negative"]], V_nll_weak5=V[:, S["weak5"]], V_nll_weak1=V[:, S["weak1"]],
             V_jepa_neg=V_j[:, lam_j < -NULL_T * np.abs(lam_j).max()],
             **{f"coef_{k}": v for k, v in vecs.items()})
    res["seconds"] = time.perf_counter() - t0
    (out / f"{tag}.json").write_text(json.dumps(res, indent=1))
    print(tag, json.dumps({k: (v.get("dim"), v.get("latent_enrichment"), v.get("jepa_sub_n_neg"), v.get("nll_sub_n_neg"))
                           for k, v in res["sets"].items()}), f"{res['seconds']:.0f}s", flush=True)


# =========================================================================== overlap
def stage_overlap(args):
    out = GEO / "subspaces"; Z = {t: np.load(out / f"{t}.npz") for t in TAGS if (out / f"{t}.npz").exists()}
    tags = list(Z); n = Z[tags[0]]["lam_nll"].size; res = dict(tags=tags, n=n, matrices={}, random={})
    keys = [("nll_top10", "V_nll_top", 10), ("nll_top50", "V_nll_top", 50), ("nll_top200", "V_nll_top", 200),
            ("lat_top50", "V_lat_top", 50), ("jepa_top50", "V_jepa_top", 50), ("nll_negative", "V_nll_neg", None),
            ("nll_weak5", "V_nll_weak5", None), ("nll_weak1", "V_nll_weak1", None)]
    for name, key, k in keys:
        M = np.full((len(tags), len(tags)), np.nan)
        for i, a in enumerate(tags):
            for j, b in enumerate(tags):
                A = Z[a][key][:, :k] if k else Z[a][key]; B = Z[b][key][:, :k] if k else Z[b][key]
                M[i, j] = jl.subspace_overlap(A, B) if A.shape[1] and B.shape[1] else np.nan
        res["matrices"][name] = M.tolist()
        res["random"][name] = (k / n) if k else None
    # cross-Hessian overlaps at each checkpoint (NLL vs latent / JEPA top-50; NLL-negative vs JEPA-negative)
    res["cross"] = {t: dict(nll_lat_top50=jl.subspace_overlap(Z[t]["V_nll_top"][:, :50], Z[t]["V_lat_top"][:, :50]),
                            nll_jepa_top50=jl.subspace_overlap(Z[t]["V_nll_top"][:, :50], Z[t]["V_jepa_top"][:, :50]),
                            lat_top50_in_nll_weak5=float(np.linalg.norm(Z[t]["V_nll_weak5"].T @ Z[t]["V_lat_top"][:, :50]) ** 2 / 50),
                            nll_neg_vs_jepa_neg=(jl.subspace_overlap(Z[t]["V_nll_neg"], Z[t]["V_jepa_neg"])
                                                 if Z[t]["V_nll_neg"].shape[1] and Z[t]["V_jepa_neg"].shape[1] else None),
                            dims=dict(nll_neg=int(Z[t]["V_nll_neg"].shape[1]), jepa_neg=int(Z[t]["V_jepa_neg"].shape[1])))
                    for t in tags}
    (GEO / "overlap.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["cross"], indent=1))


# =========================================================================== weak-subspace planes and slices
WEAK_PLANES = {"nll_stiff_weak5": ("nll_top1", "nll_weak5_lat1"), "nll_stiff_weak1": ("nll_top1", "nll_weak1_lat1"),
               "latent_weak5_projection": ("latent_in_nll_weak5", "nll_top1"),
               "latent_weak1_projection": ("latent_in_nll_weak1", "nll_top1")}


def weak_directions(E, Q):
    D, info = ORIG_DIRECTIONS(E, Q)
    _, gl = E.grads(); cl = Q.T @ gl.ravel()
    lam, V = jl.load_eig(E.tag, "nll"); cb = V.T @ cl; S = sets(lam)

    def add(name, v, desc, idx=None):
        v = v / np.linalg.norm(v); v = -v if v @ cl > 0 else v
        D[name] = v; info[name] = dict(basis=desc, index=None if idx is None else int(idx),
                                       eigenvalue=None if idx is None else float(lam[idx]))
    for k in WEAK:
        idx = S[k]; i = idx[np.argmax(np.abs(cb[idx]))]
        add(f"nll_{k}_lat1", V[:, i], "nll", i)
        add(f"latent_in_nll_{k}", V[:, idx] @ cb[idx], f"projection of g_lat onto bottom {WEAK[k]:.0%} |lambda_NLL|")
    return D, info


ORIG_DIRECTIONS = jl.directions


def stage_weak(args):
    jl.directions = weak_directions; jl.PLANES = WEAK_PLANES
    jl.stage_planes(argparse.Namespace(tag=args.tag, radii=[1., 10.], grid=21, coarse=3, planes=None))
    # 1-D slices along the new weak directions only (same protocol as jax_landscape.stage_slices)
    jl.jd.setup(); E = jl.Engine(args.tag); Q = Qmat()
    Hn, Hl = jl.load_H(args.tag); Hs = dict(nll=Hn, lat=Hl, jepa=Hn + Hl)
    gn, gl = E.grads(); gs = dict(nll=gn, lat=gl, jepa=gn + gl)
    D, info = weak_directions(E, Q); D = {k: v for k, v in D.items() if "weak" in k}
    al = jl.slice_alphas(); res = {"alphas": al}; c = len(al) // 2
    for name, v in D.items():
        d = (Q @ v).reshape(E.shape); r = E.evaluate(E.W0[None] + al[:, None, None, None] * d[None])
        exact = dict(nll=r["train_nll"], lat=r["latent"][:, 0], jepa=r["train_nll"] + r["latent"][:, 0])
        for k in jl.HS:
            sl, cu = float(gs[k].ravel() @ d.ravel()), jl.quad(Hs[k], d)
            info[name][f"slope_{k}"] = sl; info[name][f"curv_{k}"] = cu
            res[f"{name}/taylor2_{k}"] = exact[k][c] + sl * al + 0.5 * cu * al ** 2
            dl = exact[k] - exact[k][c]; dq = res[f"{name}/taylor2_{k}"] - exact[k][c]
            rel = np.abs(dl - dq) / np.maximum(np.abs(dl), 1e-15)
            bad = np.abs(al)[(rel > 0.1) & (np.abs(dl) > 1e-13)]
            info[name][f"taylor_valid_radius_{k}"] = float(bad.min()) if len(bad) else float(np.abs(al).max())
        res.update({f"{name}/{k}": v_ for k, v_ in r.items()})
    out = GEO / "weak_slices"; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{args.tag}.npz", **res)
    (out / f"{args.tag}.json").write_text(json.dumps({k: info[k] for k in D}, indent=1))
    print("weak slices", json.dumps({k: {kk: info[k][kk] for kk in ("eigenvalue", "curv_nll", "curv_lat", "slope_lat")} for k in D}))


# =========================================================================== trajectories in fixed Hessian planes
def checkpoints(run):
    d = jl.MECH / "runs" / run / "seed=0"
    return sorted(int(f.stem.split("=")[1]) for f in d.glob("iteration=*.npz"))


def stage_trajectory(args):
    jax = jl.jd.setup(); import jax.numpy as jnp
    t0 = time.perf_counter(); tag = args.tag
    E = jl.Engine(tag); Q = Qmat(); lam, V = jl.load_eig(tag, "nll"); S = sets(lam); amax = np.abs(lam).max()
    Hn, Hl = jl.load_H(tag); Hs = dict(nll=Hn, lat=Hl, jepa=Hn + Hl)
    za = Q.T @ E.W0.ravel()
    its = sorted(set(checkpoints("nll")) & set(checkpoints("jepa")))
    traj, arrows = {}, {}
    for run in ("nll", "jepa"):
        Ws, gn_, gl_, ad_ = [], [], [], []
        for it in its:
            C = dict(np.load(jl.MECH / "runs" / run / "seed=0" / f"iteration={it}.npz"))
            W = np.asarray(C["W"]); Ws.append(W)
            lq = np.asarray(E.smooth(jnp.log(jnp.asarray(C["teacher"])))[1])
            g1 = np.asarray(E._gn(jnp.asarray(W))); g2 = np.asarray(E._gl(jnp.asarray(W), jnp.asarray(lq)))
            u = jh.adam_update(C, g1 if run == "nll" else g1 + g2)
            gn_.append(Q.T @ g1.ravel()); gl_.append(Q.T @ g2.ravel()); ad_.append(Q.T @ u)
        traj[run] = np.stack([Q.T @ W.ravel() for W in Ws]); traj[run + "_W"] = np.stack(Ws)
        arrows[run] = dict(g_nll=np.stack(gn_), g_lat=np.stack(gl_), adam=np.stack(ad_))
    # actual losses of every checkpoint under the anchor's frozen teacher
    actual = {run: E.evaluate(traj[run + "_W"]) for run in ("nll", "jepa")}
    # ---- subspace capture of displacements (anchor's NLL eigenbasis)
    def capture(d):
        c = V.T @ d; e = c ** 2; tot = e.sum()
        out = {k: float(e[idx].sum() / tot) for k, idx in S.items()}
        on = np.argsort(-lam); cum = np.cumsum(e[on]) / tot
        out.update({f"top{k}": float(cum[k - 1]) for k in (1, 2, 10, 50, 200, 1000)})
        return out, cum[np.unique(np.round(np.logspace(0, np.log10(len(lam)), 60)).astype(int)) - 1]
    ii = {it: k for k, it in enumerate(its)}
    segs = {}
    for run in ("nll", "jepa"):
        for a, b in ((0, 250), (250, 500), (500, 1000), (1000, 5000), (0, 5000)):
            segs[f"{run}:{a}-{b}"] = traj[run][ii[b]] - traj[run][ii[a]]
    for it in (100, 250, 500, 1000, 5000):
        segs[f"divergence@{it}"] = traj["jepa"][ii[it]] - traj["nll"][ii[it]]
    for run in ("nll", "jepa"):
        segs[f"{run}:anchor->5000"] = traj[run][ii[5000]] - za
    cap = {k: capture(d) for k, d in segs.items() if np.linalg.norm(d) > 0}
    # ---- fixed planes from the anchor's Hessian eigenvectors
    on = np.argsort(lam); top1 = V[:, on[-1]]
    div = np.stack([traj["jepa"][ii[it]] - traj["nll"][ii[it]] for it in its if it > 0])
    ediv = ((div @ V) ** 2 / (div ** 2).sum(1, keepdims=True)).mean(0)          # per-eigvec mean share of divergence
    dpair = np.argsort(-ediv)[:2]
    _, gl0 = E.grads(); cl = V.T @ (Q.T @ gl0.ravel()); w5 = S["weak5"]
    lat_w5 = V[:, w5] @ cl[w5]; lat_w5 /= np.linalg.norm(lat_w5)
    planes = {"stiff_negative": (top1, V[:, on[0]], dict(v1=f"nll_top1 (λ={lam[on[-1]]:.2e})", v2=f"nll_neg1 (λ={lam[on[0]]:.2e})")),
              "divergence_eigpair": (V[:, dpair[0]], V[:, dpair[1]],
                                     dict(v1=f"nll eigvec #{int(dpair[0])} (λ={lam[dpair[0]]:.2e}, {ediv[dpair[0]]:.1%} of divergence)",
                                          v2=f"nll eigvec #{int(dpair[1])} (λ={lam[dpair[1]]:.2e}, {ediv[dpair[1]]:.1%} of divergence)")),
              "latent_weak5_stiff": (lat_w5, top1, dict(v1="g_lat projected on bottom-5% |λ_NLL|", v2="nll_top1"))}
    # saddle-escape plane: projections onto the anchor's H_NLL negative-curvature subspace of the escape shared by both
    # runs (mean displacement anchor -> iteration 500) and of the split between them (JEPA - NLL at iteration 500)
    neg = S["negative"]; e500 = ii[500] if 500 in ii else None
    if len(neg) >= 2 and e500 is not None and tag.endswith(("it=250", "it=500")):
        ref = 1000 if tag.endswith("it=500") else 500
        Pn = lambda v: V[:, neg] @ (V[:, neg].T @ v)                                                    # noqa: E731
        common = Pn(0.5 * (traj["nll"][ii[ref]] + traj["jepa"][ii[ref]]) - za)
        split = Pn(traj["jepa"][ii[ref]] - traj["nll"][ii[ref]])
        planes["saddle_escape"] = (common, split, dict(v1=f"shared escape: H_NLL-negative part of mean displacement ★→{ref}",
                                                       v2=f"split: H_NLL-negative part of JEPA−NLL at {ref} (orthogonalised)"))
    if args.only:
        planes = {k: v for k, v in planes.items() if k in args.only}
    out = GEO / "trajectory" / tag; out.mkdir(parents=True, exist_ok=True)
    prev = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
    summary = dict(tag=tag, iterations=its, capture={k: v[0] for k, v in cap.items()}, planes=prev.get("planes", {}))
    np.savez(out / "capture_curves.npz", **{k: v[1] for k, v in cap.items()})
    for pname, (v1, v2, desc) in planes.items():
        v1 = v1 / np.linalg.norm(v1); cosv = float(v1 @ v2 / np.linalg.norm(v2)); v2 = v2 - (v1 @ v2) * v1; v2 /= np.linalg.norm(v2)
        P = {run: np.stack([(traj[run] - za) @ v1, (traj[run] - za) @ v2], 1) for run in ("nll", "jepa")}
        frac = {run: (P[run] ** 2).sum(1) / np.maximum(((traj[run] - za) ** 2).sum(1), 1e-300) for run in ("nll", "jepa")}
        step = {run: [float(((np.diff(traj[run], axis=0)[k] @ np.stack([v1, v2], 1)) ** 2).sum()
                            / max((np.diff(traj[run], axis=0)[k] ** 2).sum(), 1e-300)) for k in range(len(its) - 1)] for run in ("nll", "jepa")}
        ext = np.abs(np.concatenate([P["nll"], P["jepa"]])).max(0) * 1.15; ext = np.maximum(ext, 1.0)
        ga, gb = np.linspace(-ext[0], ext[0], args.grid), np.linspace(-ext[1], ext[1], args.grid)
        A, B = np.meshgrid(ga, gb, indexing="ij")
        l1, l2 = (Q @ v1).reshape(E.shape), (Q @ v2).reshape(E.shape)
        Ws = E.W0[None] + A.ravel()[:, None, None, None] * l1[None] + B.ravel()[:, None, None, None] * l2[None]
        r = E.evaluate(Ws); r = {k: v.reshape(A.shape + v.shape[1:]) for k, v in r.items()}
        c0 = E.evaluate(E.W0[None]); e0 = dict(nll=float(c0["train_nll"][0]), lat=float(c0["latent"][0, 0]))
        e0["jepa"] = e0["nll"] + e0["lat"]
        g0 = dict(nll=E.grads()[0], lat=gl0); g0["jepa"] = g0["nll"] + g0["lat"]
        quads = {f"quad_{k}": e0[k] + (g0[k].ravel() @ l1.ravel()) * A + (g0[k].ravel() @ l2.ravel()) * B
                 + 0.5 * jl.quad(Hs[k], l1) * A ** 2 + 0.5 * jl.quad(Hs[k], l2) * B ** 2 + jl.quad(Hs[k], l1, l2) * A * B for k in jl.HS}
        arr = {f"{run}_{k}": arrows[run][k] @ np.stack([v1, v2], 1) for run in ("nll", "jepa") for k in ("g_nll", "g_lat", "adam")}
        arr_frac = {f"{run}_{k}": ((arrows[run][k] @ np.stack([v1, v2], 1)) ** 2).sum(1) / np.maximum((arrows[run][k] ** 2).sum(1), 1e-300)
                    for run in ("nll", "jepa") for k in ("g_nll", "g_lat", "adam")}
        np.savez_compressed(out / f"{pname}.npz", a=ga, b=gb, **r, **quads, P_nll=P["nll"], P_jepa=P["jepa"], frac_nll=frac["nll"],
                            frac_jepa=frac["jepa"], its=np.asarray(its), **{f"arrow_{k}": v for k, v in arr.items()},
                            **{f"arrowfrac_{k}": v for k, v in arr_frac.items()},
                            **{f"actual_{run}_{k}": actual[run][k] for run in ("nll", "jepa") for k in ("train_nll", "heldout_nll_bits")},
                            **{f"actual_{run}_latent": actual[run]["latent"][:, 0] for run in ("nll", "jepa")})
        k5 = its.index(5000)
        summary["planes"][pname] = dict(desc=desc, cos_before_orthogonalisation=cosv, extent=ext.tolist(),
                                        captured_final={run: float(frac[run][k5]) for run in ("nll", "jepa")},
                                        captured_median={run: float(np.median(frac[run][1:])) for run in ("nll", "jepa")},
                                        step_captured_median={run: float(np.median(step[run])) for run in ("nll", "jepa")},
                                        arrow_captured_median={k: float(np.median(v)) for k, v in arr_frac.items()})
        print(pname, json.dumps(summary["planes"][pname]["captured_final"]), flush=True)
    summary["seconds"] = time.perf_counter() - t0
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"trajectory {tag} {summary['seconds']:.0f}s")


ATLAS_PLANES = {"atlas_saddle": ("nll_top1", "nll_neg1"), "atlas_jepa_saddle": ("jepa_top1", "jepa_neg1"),
                "atlas_stiff_weak5": ("nll_top1", "nll_weak5_lat1"), "atlas_latent_weak5": ("latent_in_nll_weak5", "nll_top1")}
ATLAS_RADII = [0.5, 3., 15.]


def stage_atlas(args):
    """Multi-scale 31x31 grids on four Hessian planes (exact NLL / latent / JEPA, frozen own teacher, plus 2nd-order
    Taylor models), written next to the other planes as hessian_landscapes/<tag>/planes/atlas_*_r<R>_dense."""
    jl.directions = weak_directions; jl.PLANES = ATLAS_PLANES
    jl.stage_planes(argparse.Namespace(tag=args.tag, radii=ATLAS_RADII, grid=31, coarse=3, planes=None))


# =========================================================================== movie: moving window, fixed orientation
def movie_directions(anchor="nll_seed=0_it=250"):
    """Fixed unit directions (gauge-reduced) from the iteration-250 H_NLL: the stiff x most-negative pair, and the
    saddle-escape pair (H_NLL-negative parts of the shared and split displacement to iteration 500)."""
    Q = Qmat(); lam, V = jl.load_eig(anchor, "nll"); S = sets(lam); on = np.argsort(lam)
    W = lambda run, it: np.asarray(np.load(jl.MECH / "runs" / run / "seed=0" / f"iteration={it}.npz")["W"])   # noqa: E731
    z = lambda run, it: Q.T @ W(run, it).ravel()                                                            # noqa: E731
    za = z("nll", 250); neg = S["negative"]; Pn = lambda v: V[:, neg] @ (V[:, neg].T @ v)                   # noqa: E731
    common = Pn(0.5 * (z("nll", 500) + z("jepa", 500)) - za); split = Pn(z("jepa", 500) - z("nll", 500))
    out = {}
    for name, (v1, v2, lab1, lab2) in {
            "stiff_negative": (V[:, on[-1]], V[:, on[0]], "H_NLL(250) stiffest eigenvector", "H_NLL(250) most negative eigenvector"),
            "saddle_escape": (common, split, "shared escape (H_NLL(250)-negative part of mean displacement 250→500)",
                              "split (H_NLL(250)-negative part of JEPA−NLL at 500, orthogonalised)")}.items():
        v1 = v1 / np.linalg.norm(v1); v2 = v2 - (v1 @ v2) * v1; v2 = v2 / np.linalg.norm(v2)
        out[name] = (v1, v2, lab1, lab2)
    return Q, za, out


def stage_movie(args):
    jax = jl.jd.setup(); import jax.numpy as jnp
    t0 = time.perf_counter(); run = args.run
    Q, za, D = movie_directions(); v1, v2, lab1, lab2 = D[args.plane]
    l1, l2 = (Q @ v1).reshape(4, 40, 40), (Q @ v2).reshape(4, 40, 40)
    E = jl.Engine(f"{run}_seed=0_it=250")                        # compiled evaluator; W0 / targets swapped per frame
    its = checkpoints(run); g = np.linspace(-args.radius, args.radius, args.grid); A, B = np.meshgrid(g, g, indexing="ij")
    frames = {k: [] for k in ("nll", "lat", "heldout", "eff")}
    arrows = {k: [] for k in ("g_nll", "g_lat", "adam", "next")}; world, centre = [], []
    for k, it in enumerate(its):
        C = dict(np.load(jl.MECH / "runs" / run / "seed=0" / f"iteration={it}.npz")); W = np.asarray(C["W"])
        lq = np.asarray(E.smooth(jnp.log(jnp.asarray(C["teacher"])))[1]); E.log_qs = np.stack([lq] * 4); E.W0 = W
        Ws = W[None] + A.ravel()[:, None, None, None] * l1[None] + B.ravel()[:, None, None, None] * l2[None]
        r = E.evaluate(Ws)
        frames["nll"].append(r["train_nll"].reshape(A.shape)); frames["lat"].append(r["latent"][:, 0].reshape(A.shape))
        frames["heldout"].append(r["heldout_nll_bits"].reshape(A.shape)); frames["eff"].append(r["effective_clones"].reshape(A.shape))
        gn = np.asarray(E._gn(jnp.asarray(W))); gl = np.asarray(E._gl(jnp.asarray(W), jnp.asarray(lq)))
        u = jh.adam_update(C, gn if run == "nll" else gn + gl)
        pr = lambda v: np.array([v.ravel() @ l1.ravel(), v.ravel() @ l2.ravel()])                              # noqa: E731
        arrows["g_nll"].append(pr(gn)); arrows["g_lat"].append(pr(gl)); arrows["adam"].append(pr(u))
        if k + 1 < len(its):
            Wn = np.asarray(np.load(jl.MECH / "runs" / run / "seed=0" / f"iteration={its[k + 1]}.npz")["W"]); d = jl.centre(Wn) - jl.centre(W)
            arrows["next"].append(np.append(pr(d), (pr(d) ** 2).sum() / max((d ** 2).sum(), 1e-300)))
        else:
            arrows["next"].append(np.array([0., 0., 0.]))
        zt = Q.T @ W.ravel(); world.append([(zt - za) @ v1, (zt - za) @ v2])
        centre.append([float(r["train_nll"].reshape(A.shape)[args.grid // 2, args.grid // 2]),
                       float(r["latent"][:, 0].reshape(A.shape)[args.grid // 2, args.grid // 2])])
        print(run, args.plane, it, f"{time.perf_counter() - t0:.0f}s", flush=True)
    out = GEO / "movie" / f"{args.plane}_r{args.radius:g}"; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{run}.npz", a=g, its=np.asarray(its), world=np.asarray(world), centre=np.asarray(centre),
                        labels=np.array([lab1, lab2]), **{f"f_{k}": np.stack(v) for k, v in frames.items()},
                        **{f"arrow_{k}": np.stack(v) for k, v in arrows.items()})
    print(f"movie {run} {args.plane} {time.perf_counter() - t0:.0f}s")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["subspaces", "overlap", "weak", "trajectory", "atlas", "movie"])
    p.add_argument("--tag", default="nll_seed=0_it=250")
    p.add_argument("--grid", type=int, default=25)
    p.add_argument("--only", nargs="*", help="trajectory stage: compute only these planes")
    p.add_argument("--run", default="nll"); p.add_argument("--plane", default="saddle_escape"); p.add_argument("--radius", type=float, default=3.)
    args = p.parse_args()
    dict(subspaces=stage_subspaces, overlap=stage_overlap, weak=stage_weak, trajectory=stage_trajectory, atlas=stage_atlas, movie=stage_movie)[args.stage](args)


if __name__ == "__main__":
    main()
