"""Loss-landscape evolution over all saved checkpoints of the seed-0 NLL and JEPA mechanism-study runs.

Hessian-derived analyses (Lanczos with full reorthogonalisation on exact Hessian-vector products of L_NLL, L_latent and
L_JEPA in gauge-reduced coordinates at every checkpoint, teacher targets frozen at each checkpoint's own teacher; no new
dense Hessians) and PCA-derived analyses (joint and per-run PCA of the gauge-reduced
trajectories) are computed separately; their relationship is computed in a final step.

Stages (jax env):
  pca                       joint / per-run PCA (checkpoint-equal and iteration-weighted), explained variance,
                            reconstruction error, projections                       -> evolution/pca.npz, pca.json
  lanczos --tag T [--m 300] leading K=20 positive / negative Ritz pairs of H_NLL, H_latent, H_JEPA with true residuals;
                            cross-curvature (cancellation), gradient / update / step energies, PCA-space Hessians
                            via HVPs                                               -> evolution/lanczos/T.npz, T.json
  validate                  Lanczos vs exact eigendecompositions at iterations 250, 500, 5000 (both runs)
  continuity --run R        eigenvector tracking between consecutive checkpoints (Hungarian on |overlap|, sign
                            alignment, degenerate clusters by subspace alignment); tracked movie directions
  movie --run R --basis B   adaptive Hessian-aligned moving windows (B = nll | jepa: tracked top-1 x most-negative)
  pcaplane --run R --plane P   exact NLL (static) and latent / JEPA under every checkpoint's own frozen teacher on a
                            fixed PCA plane (P = joint | own); teacher-driven change is separated from student motion
  steps --run R             student-vs-teacher decomposition of the change in each objective between checkpoints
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
import jax_landscape_geometry as jg  # noqa: E402

EVO = jl.LAND / "evolution"
KEEP = {f"{m}_seed=0_it={i}" for m in ("nll", "jepa") for i in (250, 500, 5000)}
NULL_T, DOM_T, KTOP, KPC = 1e-6, 1e-2, 200, 10


def its_of(run):
    return jg.checkpoints(run)


def load_W(run, it):
    return np.asarray(np.load(jl.MECH / "runs" / run / "seed=0" / f"iteration={it}.npz")["W"])


def weights(its):
    """Trapezoid weights: each checkpoint represents half the iteration interval to each neighbour."""
    t = np.asarray(its, float); w = np.zeros_like(t)
    w[1:] += 0.5 * np.diff(t); w[:-1] += 0.5 * np.diff(t)
    return w / w.sum()


def wpca(Z, w, k):
    mu = (w[:, None] * Z).sum(0); X = (Z - mu) * np.sqrt(w)[:, None]
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    var = s ** 2; return mu, Vt[:k].T, var / var.sum()


# =========================================================================== PCA (independent of any Hessian computation)
PHASES = {"initial": (0, 250), "divergence": (250, 1000), "late": (1000, 5000)}


def disp_weights(Z):
    """Displacement (arc-length) weights: each checkpoint represents half of the path length to each neighbour."""
    seg = np.linalg.norm(np.diff(Z, axis=0), axis=1); w = np.zeros(len(Z))
    w[1:] += 0.5 * seg; w[:-1] += 0.5 * seg
    return w / w.sum()


def upca(X, k):
    """Uncentred PCA (directions of movement / divergence vectors)."""
    U, s, Vt = np.linalg.svd(X, full_matrices=False); var = s ** 2
    return Vt[:k].T, var / var.sum()


def stage_pca(args):
    Q = jg.Qmat(); its = {r: its_of(r) for r in ("nll", "jepa")}
    Z = {r: np.stack([Q.T @ load_W(r, i).ravel() for i in its[r]]) for r in its}
    common = [i for i in its["nll"] if i in its["jepa"]]
    res, arr = {"iterations": {r: list(map(int, v)) for r, v in its.items()}}, {}

    def store(key, mu, P, ev, targets=("nll", "jepa"), filt=None):
        arr[f"{key}_mu"] = mu; arr[f"{key}_P"] = P; arr[f"{key}_ev"] = ev
        r_ = {"explained": ev[:KPC].tolist(), "cumulative": np.cumsum(ev)[:KPC].tolist()}
        for run in targets:
            Zr = Z[run] if filt is None else Z[run][filt(its[run])]
            D = Zr - mu; C = D @ P; tot = (D ** 2).sum(1)
            rec = np.stack([1 - (C[:, :k] ** 2).sum(1) / np.maximum(tot, 1e-300) for k in range(1, P.shape[1] + 1)], 1)
            arr[f"{key}_proj_{run}"] = C; arr[f"{key}_recerr_{run}"] = rec
            d0 = Zr - Z[run][0]; c0 = d0 @ P; t0 = (d0 ** 2).sum(1)
            arr[f"{key}_dispcap_{run}"] = np.stack([(c0[:, :k] ** 2).sum(1) / np.maximum(t0, 1e-300) for k in range(1, P.shape[1] + 1)], 1)
            arr[f"{key}_offplane2_{run}"] = np.sqrt(np.maximum(tot - (C[:, :2] ** 2).sum(1), 0))
            r_[f"recerr_k2_{run}_median"] = float(np.median(rec[:, 1])); r_[f"recerr_k2_{run}_max"] = float(rec[:, 1].max())
            r_[f"dispcap_k2_{run}_final"] = float(arr[f"{key}_dispcap_{run}"][-1, 1])
        res[key] = r_

    # position PCA with three weightings
    for scheme in ("equal", "iter", "disp"):
        wf = {"equal": lambda Zr, t: np.full(len(t), 1. / len(t)), "iter": lambda Zr, t: weights(t), "disp": lambda Zr, t: disp_weights(Zr)}[scheme]
        wj = {r: wf(Z[r], its[r]) for r in its}
        for name, (X, w) in {"joint": (np.concatenate([Z["nll"], Z["jepa"]]), np.concatenate([wj["nll"], wj["jepa"]]) / 2),
                             "nll": (Z["nll"], wj["nll"]), "jepa": (Z["jepa"], wj["jepa"])}.items():
            mu, P, ev = wpca(X, w, KPC); store(f"{scheme}_{name}", mu, P, ev)
    # phase-specific joint PCA (equal weights within the phase)
    for ph, (a, b) in PHASES.items():
        f = lambda t, a=a, b=b: np.array([a <= i <= b for i in t])                                         # noqa: E731
        X = np.concatenate([Z[r][f(its[r])] for r in ("nll", "jepa")])
        mu, P, ev = wpca(X, np.full(len(X), 1. / len(X)), KPC); store(f"phase_{ph}", mu, P, ev, filt=f)
    # movement-direction PCA (successive displacements; uncentred), raw and unit-normalised, joint and per run
    steps = {r: np.diff(Z[r], axis=0) for r in Z}
    for norm in ("raw", "unit"):
        for name, X in {"joint": np.concatenate([steps["nll"], steps["jepa"]]), "nll": steps["nll"], "jepa": steps["jepa"]}.items():
            Xn = X / np.linalg.norm(X, axis=1, keepdims=True) if norm == "unit" else X
            P, ev = upca(Xn, KPC); key = f"steps_{norm}_{name}"; arr[f"{key}_P"] = P; arr[f"{key}_ev"] = ev
            cap = {r: ((steps[r] @ P[:, :2]) ** 2).sum(1) / np.maximum((steps[r] ** 2).sum(1), 1e-300) for r in steps}
            for r in cap:
                arr[f"{key}_stepcap2_{r}"] = cap[r]
            res[key] = {"explained": ev[:KPC].tolist(), "cumulative": np.cumsum(ev)[:KPC].tolist(),
                        **{f"stepcap_k2_{r}_median": float(np.median(cap[r])) for r in cap}}
    # divergence PCA: JEPA - NLL at common checkpoints (uncentred)
    Dv = np.stack([Z["jepa"][its["jepa"].index(i)] - Z["nll"][its["nll"].index(i)] for i in common if i > 0])
    P, ev = upca(Dv, KPC); arr["divergence_P"] = P; arr["divergence_ev"] = ev; arr["divergence_its"] = np.asarray([i for i in common if i > 0])
    arr["divergence_cap2"] = ((Dv @ P[:, :2]) ** 2).sum(1) / (Dv ** 2).sum(1)
    res["divergence"] = {"explained": ev[:KPC].tolist(), "cumulative": np.cumsum(ev)[:KPC].tolist(), "norm": np.linalg.norm(Dv, axis=1).tolist()}
    # subspace comparisons between all variants (top-2 and top-5)
    keys = [k[:-2] for k in arr if k.endswith("_P")]
    for kk in (2, 5):
        res[f"variant_overlap_k{kk}"] = {"keys": keys, "matrix": [[jl.subspace_overlap(arr[a + "_P"][:, :kk], arr[b + "_P"][:, :kk]) for b in keys] for a in keys]}
    EVO.mkdir(parents=True, exist_ok=True)
    np.savez(EVO / "pca.npz", **{f"Z_{r}": Z[r] for r in Z}, **{f"its_{r}": np.asarray(its[r]) for r in its}, **arr)
    (EVO / "pca.json").write_text(json.dumps(res, indent=1))
    for k in ("equal_joint", "iter_joint", "disp_joint", "equal_nll", "equal_jepa", "phase_initial", "phase_divergence", "phase_late",
              "steps_raw_joint", "steps_unit_joint", "divergence"):
        print(k, [round(x, 3) for x in res[k]["cumulative"][:4]], {a: round(b, 3) for a, b in res[k].items() if isinstance(b, float)})


# =========================================================================== curvature inside the principal subspaces (HVPs)
PC_SETS = {"equal_joint": 5, "iter_joint": 5, "disp_joint": 5, "phase_initial": 3, "phase_divergence": 3, "phase_late": 3,
           "steps_raw_joint": 5, "steps_unit_joint": 5, "divergence": 5}


def stage_pcacurv(args):
    """P^T H P for H_NLL, H_latent (own frozen teacher) and H_JEPA at one checkpoint, from exact HVPs; alignment of
    the PCs with exact Hessian subspaces where a full eigendecomposition exists."""
    t0 = time.perf_counter(); tag = args.tag; run = tag.split("_seed=")[0]; it = int(tag.split("it=")[1])
    Q, C, H, (gn, gl) = make_hvp(run, it); Pz = np.load(EVO / "pca.npz")
    names, cols = [], []
    for key, k in PC_SETS.items():
        for j in range(k):
            names.append(f"{key}:{j + 1}"); cols.append(Pz[f"{key}_P"][:, j])
    its = its_of(run); k_ = its.index(it)
    if k_ + 1 < len(its):
        d = Q.T @ (load_W(run, its[k_ + 1]) - load_W(run, it)).ravel(); names.append("step_next"); cols.append(d / np.linalg.norm(d))
    Pm = np.stack(cols, 1); HP = {h: H(h, Pm) for h in ("nll", "lat")}; HP["jepa"] = HP["nll"] + HP["lat"]
    out = dict(tag=tag, run=run, iteration=it, names=names,
               rayleigh={h: np.einsum("ij,ij->j", Pm, HP[h]).tolist() for h in HP},
               blocks={h: {key: (Pm[:, [i for i, n_ in enumerate(names) if n_.startswith(key + ":")]].T
                                 @ HP[h][:, [i for i, n_ in enumerate(names) if n_.startswith(key + ":")]]).tolist() for key in PC_SETS} for h in HP},
               gradient_in_pcs={g: {key: float(np.sum((Pz[f"{key}_P"][:, :PC_SETS[key]].T @ (Q.T @ v.ravel())) ** 2) / max(np.sum((Q.T @ v.ravel()) ** 2), 1e-300))
                                    for key in PC_SETS} for g, v in (("g_nll", gn), ("g_lat", gl))})
    if tag in KEEP:                                           # exact subspaces available
        for h in ("nll", "lat", "jepa"):
            lam, V = jl.load_eig(tag, h); Sx = jg.sets(lam); Cp = V.T @ Pm; on = np.argsort(-lam)
            out.setdefault("exact_alignment", {})[h] = {
                **{name: (Cp[idx] ** 2).sum(0).tolist() for name, idx in Sx.items()},
                **{f"top{k}": (Cp[on[:k]] ** 2).sum(0).tolist() for k in (10, 50, 200)},
                "uniform": {name: len(idx) / len(lam) for name, idx in Sx.items()}}
    o = EVO / "pcacurv"; o.mkdir(parents=True, exist_ok=True); (o / f"{tag}.json").write_text(json.dumps(out))
    print(tag, f"{time.perf_counter() - t0:.0f}s", flush=True)


# =========================================================================== Lanczos on exact Hessian-vector products
M_STEPS, K_RITZ = 300, 20


def make_hvp(run, it):
    """Exact HVPs of L_NLL and L_latent (checkpoint's own frozen teacher) in gauge-reduced coordinates."""
    jax = jl.jd.setup(); import jax.numpy as jnp
    Q = jg.Qmat(); P = dict(np.load(jl.MECH / "problems" / f"{run}_seed=0.npz")); nll, latent, smooth = jh.objectives(P)
    C = dict(np.load(jl.MECH / "runs" / run / "seed=0" / f"iteration={it}.npz")); W = jnp.asarray(C["W"])
    lq = smooth(jnp.log(jnp.asarray(C["teacher"])))[1]
    fn = lambda w: nll(jax.nn.log_softmax(w, -1)); fl = lambda w: latent(jax.nn.log_softmax(w, -1), lq)   # noqa: E731
    gn, gl = jax.grad(fn), jax.grad(fl)
    hv = {k: jax.jit(jax.vmap(lambda v, g=g: jax.jvp(g, (W,), (v,))[1])) for k, g in (("nll", gn), ("lat", gl))}
    Qj = jnp.asarray(Q)

    def H(kind, Vr, chunk=16):
        """Vr: (n_red, b) -> H Vr in reduced coordinates. kind: nll | lat | jepa."""
        Vr = np.atleast_2d(Vr.T).T if Vr.ndim == 1 else Vr
        out = []
        for s in range(0, Vr.shape[1], chunk):
            V = (Qj @ jnp.asarray(Vr[:, s:s + chunk])).T.reshape(-1, *W.shape)
            r = sum(hv[k](V) for k in (("nll", "lat") if kind == "jepa" else (kind,)))
            out.append(np.asarray((Qj.T @ r.reshape(r.shape[0], -1).T)))
        return np.concatenate(out, 1)
    grads = (np.asarray(gn(W)), np.asarray(gl(W)))
    return Q, C, H, grads


def lanczos(Hv, n, m, seed):
    rng = np.random.default_rng(seed); q = rng.standard_normal(n); q /= np.linalg.norm(q)
    Qm = np.zeros((n, m)); al, be = np.zeros(m), np.zeros(m); qp = np.zeros(n); b = 0.
    for j in range(m):
        Qm[:, j] = q; w = Hv(q[:, None])[:, 0]; a = w @ q; w = w - a * q - b * qp
        for _ in range(2):
            w -= Qm[:, :j + 1] @ (Qm[:, :j + 1].T @ w)
        al[j] = a; b = np.linalg.norm(w); be[j] = b
        if b < 1e-14:
            m = j + 1; break
        qp, q = q, w / b
    T = np.diag(al[:m]) + np.diag(be[:m - 1], 1) + np.diag(be[:m - 1], -1)
    th, S = np.linalg.eigh(T)
    return th, Qm[:, :m] @ S, np.abs(be[m - 1] * S[-1, :])


def ritz(H, kind, n, m, seed=0):
    th, Y, est = lanczos(lambda v: H(kind, v), n, m, seed)
    o = np.argsort(th); top, neg = o[::-1][:K_RITZ], o[:K_RITZ]
    out = {}
    for name, idx in (("top", top), ("neg", neg)):
        Yk = Y[:, idx]; HY = H(kind, Yk); res = np.linalg.norm(HY - Yk * th[idx], axis=0)
        out[name] = dict(lam=th[idx], V=Yk, res=res, est=est[idx])
    return out, th


def stage_lanczos(args):
    t0 = time.perf_counter(); tag = args.tag; run = tag.split("_seed=")[0]; it = int(tag.split("it=")[1])
    Q, C, H, (gn, gl) = make_hvp(run, it); n = Q.shape[1]
    R, ritz_all = {}, {}
    for kind in ("nll", "lat", "jepa"):
        R[kind], ritz_all[kind] = ritz(H, kind, n, args.m)
    t1 = time.perf_counter() - t0
    # cross-curvature: latent along NLL Ritz vectors and NLL along latent Ritz vectors (cancellation)
    cross = {}
    for a_, b_ in (("nll", "lat"), ("lat", "nll"), ("nll", "jepa")):
        for end in ("top", "neg"):
            Y = R[a_][end]["V"]; cross[f"{b_}_along_{a_}_{end}"] = np.einsum("ij,ij->j", Y, H(b_, Y))
    u = jh.adam_update(C, gn if run == "nll" else gn + gl)
    its = its_of(run); k_ = its.index(it); W = np.asarray(C["W"])
    vecs = {"g_nll": Q.T @ gn.ravel(), "g_lat": Q.T @ gl.ravel(), "g_jepa": Q.T @ (gn + gl).ravel(), "adam": Q.T @ u}
    if k_ + 1 < len(its):
        vecs["step_next"] = Q.T @ (load_W(run, its[k_ + 1]) - W).ravel()
    if k_ > 0:
        vecs["step_prev"] = Q.T @ (W - load_W(run, its[k_ - 1])).ravel()
    names = list(vecs); Vv = np.stack([vecs[k] / max(np.linalg.norm(vecs[k]), 1e-300) for k in names], 1)
    dircurv = {h: dict(zip(names, np.einsum("ij,ij->j", Vv, H(h, Vv)).tolist())) for h in ("nll", "lat", "jepa")}
    energy = {h: {end: {k: float(np.sum((R[h][end]["V"].T @ Vv[:, i]) ** 2)) for i, k in enumerate(names)} for end in ("top", "neg")}
              for h in ("nll", "lat", "jepa")}
    # PCA-space Hessians via HVPs
    Pz = np.load(EVO / "pca.npz"); pca_h, pc_overlap = {}, {}
    for key in ("equal_joint", "equal_nll", "equal_jepa", "iter_joint"):
        Pk = Pz[f"{key}_P"]; HP = {h: H(h, Pk) for h in ("nll", "lat")}; HP["jepa"] = HP["nll"] + HP["lat"]
        pca_h[key] = {h: (Pk.T @ HP[h]).tolist() for h in HP}
        pc_overlap[key] = {f"{h}_{end}": [float(np.sum((R[h][end]["V"].T @ Pk[:, j]) ** 2)) for j in range(Pk.shape[1])]
                           for h in ("nll", "lat", "jepa") for end in ("top", "neg")}
    out = EVO / "lanczos"; out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{tag}.npz", **{f"{h}_{end}_{k}": (v.astype(np.float32) if k == "V" else v) for h in R for end in R[h] for k, v in R[h][end].items()},
             **{f"ritz_all_{h}": ritz_all[h] for h in ritz_all}, **{f"cross_{k}": v for k, v in cross.items()},
             **{f"vec_{k}": v for k, v in vecs.items()})
    js = dict(tag=tag, run=run, iteration=it, m=args.m, k=K_RITZ, seconds_lanczos=t1, seconds=time.perf_counter() - t0,
              lam={h: {end: R[h][end]["lam"].tolist() for end in ("top", "neg")} for h in R},
              residual_rel={h: {end: (R[h][end]["res"] / np.abs(R[h]["top"]["lam"][0])).tolist() for end in ("top", "neg")} for h in R},
              grad_norms={k: float(np.linalg.norm(v)) for k, v in vecs.items()},
              cos_g_nll_g_lat=float(vecs["g_nll"] @ vecs["g_lat"] / max(np.linalg.norm(vecs["g_nll"]) * np.linalg.norm(vecs["g_lat"]), 1e-300)),
              directional_curvature=dircurv, energy=energy, pca_hessian=pca_h, pc_overlap=pc_overlap,
              cross={k: v.tolist() for k, v in cross.items()})
    (out / f"{tag}.json").write_text(json.dumps(js))
    print(tag, f"lanczos {t1:.0f}s total {js['seconds']:.0f}s", "nll top", R["nll"]["top"]["lam"][:2], "neg", R["nll"]["neg"]["lam"][:2],
          "max rel res", max(max(js["residual_rel"][h][e][:5]) for h in R for e in ("top", "neg")), flush=True)


def stage_validate(args):
    """Lanczos vs the exact eigendecompositions at the six checkpoints with full Hessians."""
    res = {}
    for tag in sorted(KEEP):
        Z = np.load(EVO / "lanczos" / f"{tag}.npz"); r = {}
        for h in ("nll", "lat", "jepa"):
            lam, V = jl.load_eig(tag, h); o = np.argsort(lam); amax = np.abs(lam).max()
            for end, idx in (("top", o[::-1][:K_RITZ]), ("neg", o[:K_RITZ])):
                lz = Z[f"{h}_{end}_lam"]; Vz = Z[f"{h}_{end}_V"].astype(np.float64); le = lam[idx]
                C = np.abs(V[:, idx].T @ Vz)                                       # exact x ritz
                r[f"{h}_{end}"] = dict(
                    lam_exact=le[:10].tolist(), lam_lanczos=lz[:10].tolist(),
                    rel_err_vs_amax=(np.abs(lz - le) / amax).tolist(),
                    rel_err=(np.abs(lz - le) / np.maximum(np.abs(le), 1e-300)).tolist(),
                    residual_rel=(Z[f"{h}_{end}_res"] / amax).tolist(),
                    vec_abs_cos_diag=np.diag(C).tolist(),
                    vec_best_abs_cos=C.max(0).tolist(),
                    subspace_k5=float(np.linalg.norm(V[:, idx[:5]].T @ Vz[:, :5]) ** 2 / 5),
                    subspace_k10=float(np.linalg.norm(V[:, idx[:10]].T @ Vz[:, :10]) ** 2 / 10),
                    subspace_k20=float(np.linalg.norm(V[:, idx[:20]].T @ Vz[:, :20]) ** 2 / 20),
                    # recovery of each Ritz vector by the exact top/neg 40 (tolerates degeneracy and ordering swaps)
                    captured_by_exact40=np.linalg.norm(V[:, (o[::-1] if end == "top" else o)[:40]].T @ Vz, axis=0).tolist(),
                    gap_rel=(np.abs(np.diff(le[:11])) / amax).tolist())
        res[tag] = r
    (EVO / "lanczos_validation.json").write_text(json.dumps(res, indent=1))
    for tag, r in res.items():
        print(tag, " ".join(f"{k}: e1={v['rel_err'][0]:.1e} e10={v['rel_err'][9]:.1e} S10={v['subspace_k10']:.3f}" for k, v in r.items()))


# =========================================================================== continuity
def match(A, B, la, lb, gap=0.05):
    """Match columns of A (t) to B (t+1) by |overlap| (Hungarian); near-degenerate groups (relative eigenvalue gap
    < gap) in B are treated as subspaces: each A vector is compared with its projection onto the group span."""
    from scipy.optimize import linear_sum_assignment
    O = np.abs(A.T @ B); ri, ci = linear_sum_assignment(-O)
    order = np.argsort(-lb); groups = []; cur = [order[0]]
    for i in order[1:]:
        if abs(lb[i] - lb[cur[-1]]) <= gap * max(abs(lb[cur[-1]]), 1e-300):
            cur.append(i)
        else:
            groups.append(cur); cur = [i]
    groups.append(cur)
    gid = np.empty(len(lb), int)
    for g_, members in enumerate(groups):
        gid[members] = g_
    sub = np.array([np.linalg.norm(B[:, groups[gid[j]]].T @ A[:, i]) for i, j in zip(ri, ci)])
    return ri, ci, O[ri, ci], sub, np.array([len(groups[gid[j]]) for j in ci])


def stage_continuity(args):
    run = args.run; its = its_of(run); T = {i: np.load(EVO / "lanczos" / f"{run}_seed=0_it={i}.npz") for i in its}
    res = {"iterations": its, "pairs": []}
    tracked = {"top": [], "neg": []}
    prev = None
    for k, it in enumerate(its):
        Z = T[it]; Vt = Z["nll_top_V"].astype(np.float64); lt = Z["nll_top_lam"]
        negm = Z["nll_neg_lam"] < 0; Vn = Z["nll_neg_V"].astype(np.float64)[:, negm]; ln = Z["nll_neg_lam"][negm]
        # tracked movie directions: top-1 and most-negative, continued through near-degenerate groups by projection
        cand = {"top": (Vt[:, :5], lt[:5]), "neg": (Vn[:, np.argsort(ln)[:5]], np.sort(ln)[:5]) if Vn.shape[1] else (None, None)}
        for key in ("top", "neg"):
            Vc, lc = cand[key]
            if Vc is None:
                tracked[key].append(np.full(Vt.shape[0], np.nan)); continue
            if prev is None or np.isnan(prev[key]).any():
                v = Vc[:, 0]
            else:
                grp = [0] + [j for j in range(1, Vc.shape[1]) if abs(lc[j] - lc[0]) <= 0.05 * abs(lc[0])]
                p = Vc[:, grp] @ (Vc[:, grp].T @ prev[key])
                v = p if np.linalg.norm(p) > 0.3 else Vc[:, 0]        # keep identity inside a degenerate group
                v = v / np.linalg.norm(v)
                if v @ prev[key] < 0:
                    v = -v
            tracked[key].append(v)
        prev = {k_: tracked[k_][-1] for k_ in tracked}
        if k + 1 < len(its):
            Z2 = T[its[k + 1]]
            A, B = Vt, Z2["nll_top_V"].astype(np.float64)
            ri, ci, ov, sub, gs = match(A, B, lt, Z2["nll_top_lam"])
            e = {"from": it, "to": its[k + 1], "top20_matched_overlap_median": float(np.median(ov)),
                 "top20_subspace_overlap_median": float(np.median(sub)), "top20_degenerate_frac": float((gs > 1).mean()),
                 "top20_subspace": jl.subspace_overlap(A, B), "top5_subspace": jl.subspace_overlap(A[:, :5], B[:, :5]),
                 "top1_abs_cos": float(abs(A[:, 0] @ B[:, 0]))}
            m2 = Z2["nll_neg_lam"] < 0; Vn2 = Z2["nll_neg_V"].astype(np.float64)[:, m2]
            e["neg_subspace"] = jl.subspace_overlap(Vn, Vn2) if Vn.shape[1] and Vn2.shape[1] else None
            e["neg_dims"] = [int(Vn.shape[1]), int(Vn2.shape[1])]
            for h in ("lat", "jepa"):
                e[f"{h}_top20_subspace"] = jl.subspace_overlap(Z[f"{h}_top_V"].astype(np.float64), Z2[f"{h}_top_V"].astype(np.float64))
            e["matched_eigs"] = [[float(lt[i]), float(Z2["nll_top_lam"][j]), float(o)] for i, j, o in zip(ri, ci, ov)]
            res["pairs"].append(e)
        # overlap with the final checkpoint
        Zf = T[its[-1]]
        mf = Zf["nll_neg_lam"] < 0
        res.setdefault("vs_final", []).append(dict(iteration=it, top20=jl.subspace_overlap(Vt, Zf["nll_top_V"].astype(np.float64)),
                                                   neg=jl.subspace_overlap(Vn, Zf["nll_neg_V"].astype(np.float64)[:, mf]) if Vn.shape[1] and mf.any() else None))
    np.savez(EVO / f"tracked_{run}.npz", its=np.asarray(its), top=np.stack(tracked["top"]), neg=np.stack(tracked["neg"]))
    (EVO / f"continuity_{run}.json").write_text(json.dumps(res, indent=1))
    print(run, "pairs", len(res["pairs"]), "median top20 subspace", np.median([p["top20_subspace"] for p in res["pairs"]]))


# =========================================================================== light objective evaluator for planes
class Light:
    def __init__(self, run):
        jax = jl.jd.setup(); import jax.numpy as jnp
        self.jnp = jnp; P = dict(np.load(jl.MECH / "problems" / f"{run}_seed=0.npz")); self.nll, self.latent, self.smooth = jh.objectives(P)
        f = lambda W, lq: (lambda lt: (self.nll(lt), self.latent(lt, lq)))(jax.nn.log_softmax(W, -1))    # noqa: E731
        self._f = jax.jit(jax.vmap(f, in_axes=(0, None)))
        # many teachers in one student pass: the latent KL is linear in q given the student's filtered predictive
        x = jnp.asarray(P["x"], jnp.int32); a = jnp.asarray(P["a"], jnp.int32)
        mask = jnp.asarray(jl.jd.make_mask(P["clone_obs"], int(P["n_sym"])))
        from jax import lax
        from jax.scipy.special import logsumexp

        def multi(W, LQ):
            lt = jax.nn.log_softmax(W, -1); f0 = jl.jd.normalise(mask[x[0]])

            def step(f, inp):
                act, xn = inp; lp = logsumexp(f[:, None] + lt[act], axis=0); post = lp + mask[xn]; lpx = logsumexp(post)
                return post - lpx, (lp, lpx)
            _, (lps, lpx) = lax.scan(step, f0, (a, x[1:]))
            pt = lps + mask[x[1:]] - lpx[:, None]; lq = LQ[:, 1:]; q = jnp.exp(lq)
            return -lpx.mean(), jnp.sum(jnp.where(q > 0, q * (lq - pt[None]), 0.), axis=(-1,)).mean(-1)
        self._multi = jax.jit(jax.vmap(multi, in_axes=(0, None)))
        self._gn = jax.jit(jax.grad(lambda W: self.nll(jax.nn.log_softmax(W, -1))))
        self._gl = jax.jit(jax.grad(lambda W, lq: self.latent(jax.nn.log_softmax(W, -1), lq)))

    def eval_multi(self, Ws, LQ, chunk=32):
        a, b = [], []
        for s in range(0, len(Ws), chunk):
            x_, y_ = self._multi(self.jnp.asarray(Ws[s:s + chunk]), LQ); a.append(np.asarray(x_)); b.append(np.asarray(y_))
        return np.concatenate(a), np.concatenate(b)

    def lq(self, T):
        return self.smooth(self.jnp.log(self.jnp.asarray(T)))[1]

    def eval(self, Ws, lq, chunk=64):
        a, b = [], []
        for s in range(0, len(Ws), chunk):
            x, y = self._f(self.jnp.asarray(Ws[s:s + chunk]), lq); a.append(np.asarray(x)); b.append(np.asarray(y))
        return np.concatenate(a), np.concatenate(b)


def teacher(run, it):
    return np.asarray(np.load(jl.MECH / "runs" / run / "seed=0" / f"iteration={it}.npz")["teacher"])


# =========================================================================== adaptive Hessian-aligned movie
def stage_movie(args):
    t0 = time.perf_counter(); run = args.run; Q = jg.Qmat(); Lt = Light(run)
    if args.basis == "nll":
        Tr = np.load(EVO / f"tracked_{run}.npz"); D1, D2, its = Tr["top"], Tr["neg"], list(Tr["its"])
    elif args.basis == "pca":
        Pz = np.load(EVO / "pca.npz"); its = its_of(run); P = Pz["equal_joint_P"]
        D1, D2 = np.repeat(P[:, :1].T, len(its), 0), np.repeat(P[:, 1:2].T, len(its), 0)
    else:
        its = its_of(run); D1, D2 = [], []; p1 = p2 = None
        for it in its:
            Z = np.load(EVO / "lanczos" / f"{run}_seed=0_it={it}.npz"); v1 = Z["jepa_top_V"][:, 0].astype(np.float64)
            v2 = Z["jepa_neg_V"][:, 0].astype(np.float64) if Z["jepa_neg_lam"][0] < 0 else np.full_like(v1, np.nan)
            if p1 is not None and v1 @ p1 < 0:
                v1 = -v1
            if p2 is not None and not np.isnan(v2).any() and not np.isnan(p2).any() and v2 @ p2 < 0:
                v2 = -v2
            D1.append(v1); D2.append(v2); p1, p2 = v1, v2
        D1, D2 = np.stack(D1), np.stack(D2)
    g = np.linspace(-args.radius, args.radius, args.grid); A, B = np.meshgrid(g, g, indexing="ij")
    F = {k: [] for k in ("nll", "lat", "lat_prev_teacher")}; arrows = {k: [] for k in ("g_nll", "g_lat", "adam", "next")}; info = []
    for k, it in enumerate(its):
        v1 = D1[k]; v2 = D2[k]
        if np.isnan(v2).any():                    # no negative direction: use the second-stiffest NLL direction
            Z = np.load(EVO / "lanczos" / f"{run}_seed=0_it={it}.npz"); v2 = Z[f"{args.basis}_top_V"][:, 1].astype(np.float64)
            info.append("no negative eigenvalue: v2 = second-stiffest")
        else:
            info.append("")
        v2 = v2 - (v1 @ v2) * v1; v2 /= np.linalg.norm(v2)
        l1, l2 = (Q @ v1).reshape(4, 40, 40), (Q @ v2).reshape(4, 40, 40)
        C = dict(np.load(jl.MECH / "runs" / run / "seed=0" / f"iteration={it}.npz")); W = np.asarray(C["W"])
        lq = Lt.lq(C["teacher"]); lqp = Lt.lq(teacher(run, its[k - 1])) if k else lq
        Ws = W[None] + A.ravel()[:, None, None, None] * l1[None] + B.ravel()[:, None, None, None] * l2[None]
        a_, b_ = Lt.eval(Ws, lq); _, c_ = Lt.eval(Ws, lqp)
        F["nll"].append(a_.reshape(A.shape)); F["lat"].append(b_.reshape(A.shape)); F["lat_prev_teacher"].append(c_.reshape(A.shape))
        gn = np.asarray(Lt._gn(Lt.jnp.asarray(W))); gl = np.asarray(Lt._gl(Lt.jnp.asarray(W), lq))
        u = jh.adam_update(C, gn if run == "nll" else gn + gl)
        pr = lambda v: np.array([v.ravel() @ l1.ravel(), v.ravel() @ l2.ravel()])                            # noqa: E731
        arrows["g_nll"].append(pr(gn)); arrows["g_lat"].append(pr(gl)); arrows["adam"].append(pr(u))
        if k + 1 < len(its):
            d = load_W(run, its[k + 1]) - W; d = d - d.mean(-1, keepdims=True)
            arrows["next"].append(np.append(pr(d), (pr(d) ** 2).sum() / max((d ** 2).sum(), 1e-300)))
        else:
            arrows["next"].append(np.zeros(3))
        print(run, args.basis, it, f"{time.perf_counter() - t0:.0f}s", flush=True)
    out = EVO / "movie_adaptive" / f"{args.basis}_r{args.radius:g}"; out.mkdir(parents=True, exist_ok=True)
    rot = [float(abs(D1[k] @ D1[k + 1])) for k in range(len(its) - 1)]
    np.savez_compressed(out / f"{run}.npz", a=g, its=np.asarray(its), info=np.array(info), rot_v1=np.asarray(rot),
                        **{f"f_{k}": np.stack(v) for k, v in F.items()}, **{f"arrow_{k}": np.stack(v) for k, v in arrows.items()})
    print("movie", run, args.basis, f"{time.perf_counter() - t0:.0f}s")


# =========================================================================== fixed PCA planes (teacher-driven change)
def stage_pcaplane(args):
    t0 = time.perf_counter(); run = args.run; Q = jg.Qmat(); Pz = np.load(EVO / "pca.npz"); Lt = Light(run)
    key = args.plane; pcs = list(args.pcs)
    mu, P = Pz[f"{key}_mu"], Pz[f"{key}_P"][:, pcs]
    pr = {r: Pz[f"{key}_proj_{r}"][:, pcs] for r in ("nll", "jepa")}
    ext = np.abs(np.concatenate([pr["nll"], pr["jepa"]])).max(0) * 1.15
    ga, gb = np.linspace(-ext[0], ext[0], args.grid), np.linspace(-ext[1], ext[1], args.grid); A, B = np.meshgrid(ga, gb, indexing="ij")
    Zs = mu[None] + A.ravel()[:, None] * P[:, 0][None] + B.ravel()[:, None] * P[:, 1][None]
    Ws = (Zs @ Q.T).reshape(-1, 4, 40, 40)
    its = its_of(run); LQ = Lt.jnp.stack([Lt.lq(teacher(run, it)) for it in its])
    # check the multi-teacher evaluator against the reference objective on a few points
    a_ref, b_ref = Lt.eval(Ws[:3], LQ[5]); a_m, b_m = Lt.eval_multi(Ws[:3], LQ)
    assert np.allclose(a_ref, a_m, rtol=1e-9, atol=1e-12) and np.allclose(b_ref, b_m[:, 5], rtol=1e-8, atol=1e-12), (a_ref, a_m, b_ref, b_m[:, 5])
    a_, b_ = Lt.eval_multi(Ws, LQ); nll_s = a_.reshape(A.shape); lat = [b_[:, k].reshape(A.shape) for k in range(len(its))]
    print(run, args.plane, "grid done", f"{time.perf_counter() - t0:.0f}s", flush=True)
    # actual objective values at the actual checkpoints (own teacher) and at their projections onto the plane
    act, onp = [], []
    for k, it in enumerate(its):
        lq = Lt.lq(teacher(run, it)); W = load_W(run, it)
        z = Q.T @ W.ravel(); zp = mu + P @ (P.T @ (z - mu))
        a1, b1 = Lt.eval(np.stack([W, (Q @ zp).reshape(4, 40, 40)]), lq); act.append([a1[0], b1[0]]); onp.append([a1[1], b1[1]])
    out = EVO / "pcaplane" / f"{key}_pc{pcs[0] + 1}-{pcs[1] + 1}"; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{run}.npz", a=ga, b=gb, nll=nll_s, lat=np.stack(lat), its=np.asarray(its), proj_nll=pr["nll"], proj_jepa=pr["jepa"],
                        actual=np.asarray(act), on_plane=np.asarray(onp), pcs=np.asarray(pcs),
                        offplane_nll=np.linalg.norm(Pz["Z_nll"] - mu - (Pz["Z_nll"] - mu) @ P @ P.T, axis=1),
                        offplane_jepa=np.linalg.norm(Pz["Z_jepa"] - mu - (Pz["Z_jepa"] - mu) @ P @ P.T, axis=1))
    print("pcaplane", run, args.plane, f"{time.perf_counter() - t0:.0f}s")


# =========================================================================== student vs teacher decomposition along the trajectory
def stage_steps(args):
    run = args.run; Lt = Light(run); its = its_of(run); rows = []
    for k in range(1, len(its)):
        a, b = its[k - 1], its[k]; Wa, Wb = load_W(run, a), load_W(run, b); qa, qb = Lt.lq(teacher(run, a)), Lt.lq(teacher(run, b))
        n_, la = Lt.eval(np.stack([Wa, Wb]), qa); _, lb = Lt.eval(np.stack([Wa, Wb]), qb)
        rows.append(dict(frm=a, to=b, d_nll=float(n_[1] - n_[0]), d_lat_student=float(la[1] - la[0]), d_lat_teacher=float(lb[1] - la[1]),
                         d_lat_total=float(lb[1] - la[0]), teacher_shift_at_old_student=float(lb[0] - la[0])))
    (EVO / f"steps_{run}.json").write_text(json.dumps(rows, indent=1)); print(run, len(rows), "steps")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["pca", "pcacurv", "lanczos", "validate", "continuity", "movie", "pcaplane", "steps"])
    p.add_argument("--tag"); p.add_argument("--run", default="nll"); p.add_argument("--m", type=int, default=M_STEPS)
    p.add_argument("--basis", default="nll"); p.add_argument("--plane", default="equal_joint"); p.add_argument("--pcs", type=int, nargs=2, default=[0, 1])
    p.add_argument("--radius", type=float, default=3.); p.add_argument("--grid", type=int, default=25)
    args = p.parse_args()
    dict(pca=stage_pca, pcacurv=stage_pcacurv, lanczos=stage_lanczos, validate=stage_validate, continuity=stage_continuity, movie=stage_movie, pcaplane=stage_pcaplane, steps=stage_steps)[args.stage](args)


if __name__ == "__main__":
    main()
