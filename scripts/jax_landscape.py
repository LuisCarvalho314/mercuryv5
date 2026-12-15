"""Hessian-informed analysis and loss landscapes at the final (iteration 5,000) NLL and JEPA monoliths (seed 0).

Exact Hessians (scripts/jax_hessian.py, column-by-column forward-over-reverse HVPs, nothing approximated):
  H_nll     observation NLL
  H_lat     within-class latent KL against the checkpoint's own FROZEN teacher targets (NLL checkpoint: diagnostic EMA
            teacher; JEPA checkpoint: training EMA teacher); never differentiated through the teacher
  H_jepa    = H_nll + H_lat (derived; independently verified in the validation stage)
All analysis is in gauge-reduced logit coordinates: orthonormal Helmert basis Q of the complement of the 160
row-constant softmax gauge directions (H_red = Q^T H Q, 6,240 x 6,240; complete eigendecompositions). The primary
coordinate system at each checkpoint is the eigenbasis of H_nll there; H_lat and H_jepa are also expressed in it.

Landscape directions are eigenvectors of the three Hessians only (no PCA, random or independently constructed
gradient planes), plus the projection of the latent gradient into the near-null eigenspace of H_nll (reported
separately). Objectives along every direction / plane use identical coordinates: NLL, latent KL, JEPA = NLL + latent
under frozen targets; their exact values are compared with second-order Taylor predictions from the exact Hessians.

Frozen targets evaluated at every point (smoothed posteriors of the training sequence, computed once):
  own_teacher         checkpoint's own teacher (the objective of H_lat)
  own_student         softmax of the checkpoint student (EMA weight 0)
  other_teacher       final teacher of the other objective's run, native clone labels
  other_teacher_aln   same, clones relabelled within emission classes to this student (Hungarian on smoothed
                      posterior time-course correlation; never on any loss)
Cheap dense-grid metrics (JAX): held-out NLL, effective clones, active clones, within-class I(clone; t), held-out
clone purity, induced row TV. Coarse-grid structural metrics (physical / no-self TV, canonical purity,
localisation): scripts/run_hessian_landscape.py (PyTorch evaluators).

<jax venv>/bin/python scripts/jax_landscape.py --stage eig|slices|planes --tag nll_seed=0_it=5000
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax_deep_cscg as jd  # noqa: E402
import jax_hessian as jh  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MECH = ROOT / "results/diagnostics/jepa_mechanism_l23"
LAND = ROOT / "results/diagnostics/jepa_landscape_l23"
TARGETS = ("own_teacher", "own_student", "other_teacher", "other_teacher_aln")
REL = (1e-10, 1e-8, 1e-6, 1e-4, 1e-3)          # near-null: |lambda| <= t * max|lambda(H_nll)|
NULL_T = 1e-6                                   # default threshold for direction selection (sensitivity in eig stage)
HS = ("nll", "lat", "jepa")


def softmax(W):
    e = np.exp(W - W.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)


def centre(W):
    return W - W.mean(-1, keepdims=True)


def permute(W, perm):
    return W[:, perm][:, :, perm]


def align_clones(post_ref, post_other, clone_obs):
    from scipy.optimize import linear_sum_assignment
    perm = np.arange(len(clone_obs))
    for o in np.unique(clone_obs):
        idx = np.flatnonzero(clone_obs == o)
        if len(idx) == 1:
            continue
        A = post_ref[:, idx]; B = post_other[:, idx]
        A = (A - A.mean(0)) / (A.std(0) + 1e-12); B = (B - B.mean(0)) / (B.std(0) + 1e-12)
        r, c = linear_sum_assignment(-(A.T @ B) / len(A))
        perm[idx[r]] = idx[c]
    return perm


class Engine:
    def __init__(self, tag):
        self.jax = jax = jd.setup()
        import jax.numpy as jnp
        from jax import lax
        from jax.scipy.special import logsumexp
        self.jnp = jnp
        model, seed, it = tag.split("_seed=")[0], int(tag.split("seed=")[1].split("_")[0]), int(tag.split("it=")[1])
        self.tag, self.model, self.seed, self.it = tag, model, seed, it
        self.P = P = dict(np.load(MECH / "problems" / f"{model}_seed={seed}.npz"))
        Wk = dict(np.load(MECH / "problems" / "walks.npz"))
        self.C = dict(np.load(MECH / "runs" / model / f"seed={seed}" / f"iteration={it}.npz"))
        self.other = "jepa" if model == "nll" else "nll"
        self.C_other = dict(np.load(MECH / "runs" / self.other / f"seed={seed}" / f"iteration={it}.npz"))
        self.nll, self.latent, self.smooth = jh.objectives(P)
        self.clone_obs = np.asarray(P["clone_obs"]); self.shape = self.C["W"].shape
        x = jnp.asarray(P["x"], jnp.int32); a = jnp.asarray(P["a"], jnp.int32)
        mask = jnp.asarray(jd.make_mask(P["clone_obs"], int(P["n_sym"])))
        wx = jnp.asarray(Wk["x"], jnp.int32); wa = jnp.asarray(Wk["a"], jnp.int32); wpos = jnp.asarray(Wk["pos"], jnp.int32)
        n_pos = int(Wk["n_pos"]); obs = self.clone_obs; N = len(obs)
        member = jnp.asarray(np.arange(obs.max() + 1)[:, None] == obs[None, :], dtype=jnp.float64)

        def filt(log_T, xs, acts):
            f0 = jd.normalise(mask[xs[0]])

            def step(f, inp):
                act, xn = inp
                lp = logsumexp(f[:, None] + log_T[act], axis=0)
                post = lp + mask[xn]; lpx = logsumexp(post)
                return post - lpx, (post - lpx, lp, lpx)
            _, (fs, lps, lpx) = lax.scan(step, f0, (acts, xs[1:]))
            return jnp.concatenate([f0[None], fs]), lps, lpx

        def metrics(W, log_qs):
            log_T = jax.nn.log_softmax(W, -1)
            fs, lps, lpx = filt(log_T, x, a)
            pt = lps + mask[x[1:]] - lpx[:, None]

            def kl(lq):
                q = jnp.exp(lq[1:])
                return jnp.sum(jnp.where(q > 0, q * (lq[1:] - pt), 0.), axis=-1).mean()
            p = jnp.exp(fs); occ = p.mean(0)
            h_marg = -jnp.sum(jnp.where(occ > 0, occ * jnp.log(jnp.where(occ > 0, occ, 1.)), 0.))
            h_cond = -jnp.sum(jnp.where(p > 0, p * fs, 0.), axis=-1).mean()
            occ_c = member * occ[None, :]; mass = occ_c.sum(1); pc = occ_c / jnp.maximum(mass, 1e-300)[:, None]
            h_c = -jnp.sum(jnp.where(pc > 0, pc * jnp.log(jnp.where(pc > 0, pc, 1.)), 0.), axis=1)
            wf, _, wlpx = jax.vmap(lambda xs, acts: filt(log_T, xs, acts))(wx, wa)
            M = jax.ops.segment_sum(jnp.exp(wf).reshape(-1, N), wpos.reshape(-1), num_segments=n_pos).T
            return dict(train_nll=-lpx.mean(), latent=jax.vmap(kl)(log_qs), heldout_nll_bits=-wlpx.mean() / np.log(2),
                        effective_clones=jnp.exp(h_marg), mi_within=jnp.sum(mass * h_c) / mass.sum() - h_cond,
                        heldout_purity=M.max(1).sum() / M.sum(), active_clones=jnp.sum(occ > 0.1 / N), occ=occ)
        self._metrics = jax.jit(jax.vmap(metrics, in_axes=(0, None)))
        self._gn = jax.jit(jax.grad(lambda W: self.nll(jax.nn.log_softmax(W, -1))))
        self._gl = jax.jit(jax.grad(lambda W, lq: self.latent(jax.nn.log_softmax(W, -1), lq)))
        self.W0 = np.asarray(self.C["W"])
        post = lambda W: np.exp(np.asarray(self.smooth(jax.nn.log_softmax(jnp.asarray(W), -1))[1]))      # noqa: E731
        self.perm = align_clones(post(self.W0), post(self.C_other["W"]), self.clone_obs)
        lq = lambda T: np.asarray(self.smooth(jnp.log(jnp.asarray(T)))[1])                               # noqa: E731
        self.log_qs = np.stack([lq(self.C["teacher"]), lq(softmax(self.W0)), lq(self.C_other["teacher"]),
                                lq(permute(self.C_other["teacher"], self.perm))])
        self.W_other = {"native": np.asarray(self.C_other["W"]), "aligned": permute(np.asarray(self.C_other["W"]), self.perm)}

    def grads(self, W=None, target=0):
        jnp = self.jnp; W = self.W0 if W is None else W
        return np.asarray(self._gn(jnp.asarray(W))), np.asarray(self._gl(jnp.asarray(W), jnp.asarray(self.log_qs[target])))

    def evaluate(self, Ws, chunk=32):
        jnp = self.jnp; out = {}
        for s in range(0, len(Ws), chunk):
            r = self._metrics(jnp.asarray(Ws[s:s + chunk]), jnp.asarray(self.log_qs))
            for k, v in r.items():
                out.setdefault(k, []).append(np.asarray(v))
        out = {k: np.concatenate(v) for k, v in out.items()}
        T0 = softmax(self.W0)
        tv = np.stack([0.5 * np.abs(softmax(W) - T0).sum(-1) for W in Ws])
        out["row_tv_mean"] = tv.mean(axis=(1, 2)); out["row_tv_max"] = tv.max(axis=(1, 2))
        return out


def dest(tag):
    d = LAND / "hessian_landscapes" / tag; d.mkdir(parents=True, exist_ok=True); return d


def hdir(tag):
    return LAND / "hessians" / tag


def load_H(tag):
    Hn = np.load(hdir(tag) / "H_nll_logit.npy"); Hl = np.load(hdir(tag) / "H_latent_logit.npy")
    return 0.5 * (Hn + Hn.T), 0.5 * (Hl + Hl.T)


def load_eig(tag, which):
    z = np.load(dest(tag) / f"eig_{which}.npz"); return z["lam"], z["V"]


def classes(lam, amax, t):
    tau = t * amax
    return dict(negative=lam < -tau, near_null=np.abs(lam) <= tau, weak_positive=(lam > tau) & (lam <= 1e-2 * amax), dominant=lam > 1e-2 * amax)


def energy(c, lam, amax):
    e = c ** 2; tot = e.sum()
    return {f"rel{t:.0e}": {k: float(e[m].sum() / tot) for k, m in classes(lam, amax, t).items()} for t in REL}


def clone_mass(Q, V, shape):
    X = ((Q @ V) ** 2).reshape(*shape, -1)
    return 0.5 * (X.sum(axis=(0, 2)) + X.sum(axis=(0, 1)))      # per clone: half outgoing rows, half incoming columns


def subspace_overlap(A, B):
    """Mean squared cosine of principal angles between span(A) and span(B) (1 = identical, k/n = random)."""
    k = min(A.shape[1], B.shape[1])
    return float(np.linalg.norm(A.T @ B) ** 2 / k) if k else None


# =========================================================================== eig: spectra, coupling, projections
def stage_eig(args):
    jd.setup()
    t0 = time.perf_counter()
    E = Engine(args.tag); co = jh.Coords(E.W0, E.shape); Q = co.Q(); R, n = co.A * co.N, co.N
    Hn, Hl = load_H(args.tag); Ht = Hn + Hl
    out = dict(tag=args.tag, n_logits=Q.shape[0], n_gauge=R, n_reduced=Q.shape[1], seconds={})
    G = np.zeros((R, R * n))
    for r in range(R):
        G[r, r * n:(r + 1) * n] = 1 / np.sqrt(n)
    gn, gl = E.grads(); gt = gn + gl
    out["checks"] = dict(
        symmetry_rel={k: float(np.linalg.norm(H - H.T) / np.linalg.norm(H)) for k, H in (("nll", np.load(hdir(args.tag) / "H_nll_logit.npy")),
                                                                                            ("lat", np.load(hdir(args.tag) / "H_latent_logit.npy")))},
        gauge_H_rel={k: float(np.linalg.norm(H @ G.T) / np.linalg.norm(H)) for k, H in (("nll", Hn), ("lat", Hl))},
        gauge_grad_rel={k: float(np.linalg.norm(G @ g.ravel()) / np.linalg.norm(g)) for k, g in (("nll", gn), ("lat", gl))},
        Q_orthonormal_err=float(np.abs(Q.T @ Q - np.eye(Q.shape[1])).max()), Q_gauge_err=float(np.abs(G @ Q).max()))
    red = {"nll": Q.T @ Hn @ Q, "lat": Q.T @ Hl @ Q}; red["jepa"] = red["nll"] + red["lat"]
    eig = {}
    for k in HS:
        t = time.perf_counter(); lam, V = np.linalg.eigh(red[k]); out["seconds"][f"eigh_{k}"] = time.perf_counter() - t
        eig[k] = (lam, V)
        np.savez(dest(args.tag) / f"eig_{k}.npz", lam=lam, V=V if k == "nll" else V.astype(np.float32))
        out[f"spectrum_{k}"] = jh.spectrum_stats(lam)
        out["checks"][f"eig_residual_rel_{k}"] = float(np.linalg.norm(red[k] @ V[:, :20] - V[:, :20] * lam[:20]) / np.linalg.norm(red[k]))
    # logit-space spectra: exactly R zero eigenvalues from the gauge
    for k, H in (("nll", Hn), ("lat", Hl)):
        lw = np.linalg.eigvalsh(H); a = np.abs(lw).max()
        out[f"logit_{k}_abs_eigs_sorted_R-2..R+2"] = np.sort(np.abs(lw))[R - 3:R + 2].tolist()
        out[f"logit_{k}_count_abs_le_1e-13_rel"] = int((np.abs(lw) <= 1e-13 * a).sum())
    lam_n, Vn = eig["nll"]; amax = np.abs(lam_n).max()
    # latent / JEPA curvature in the NLL eigenbasis
    Ln = Vn.T @ red["lat"] @ Vn
    d = np.diag(Ln); off = Ln - np.diag(d)
    out["latent_in_nll_basis"] = dict(diag_frobenius_share=float(np.linalg.norm(d) ** 2 / np.linalg.norm(Ln) ** 2),
                                      offdiag_frobenius_share=float(np.linalg.norm(off) ** 2 / np.linalg.norm(Ln) ** 2))
    sub = {}
    for t in REL:
        cl = classes(lam_n, amax, t); S = cl["near_null"]; Sc = ~S
        if S.sum() == 0:
            continue
        LS = Ln[np.ix_(S, S)]; JS = LS + np.diag(lam_n[S])
        ev_l = np.linalg.eigvalsh(LS); ev_j = np.linalg.eigvalsh(JS)
        tau = t * amax
        sub[f"rel{t:.0e}"] = dict(dim=int(S.sum()), nll_eig_range=[float(lam_n[S].min()), float(lam_n[S].max())],
                                 latent_diag_mean=float(np.diag(LS).mean()), latent_diag_median=float(np.median(np.diag(LS))),
                                 latent_sub_eig_max=float(ev_l.max()), latent_sub_eig_min=float(ev_l.min()),
                                 latent_sub_positive_frac=float((ev_l > tau).mean()), latent_sub_negative_frac=float((ev_l < -tau).mean()),
                                 jepa_sub_positive_frac=float((ev_j > tau).mean()), jepa_sub_negative_frac=float((ev_j < -tau).mean()),
                                 jepa_sub_eig_min=float(ev_j.min()), jepa_sub_eig_max=float(ev_j.max()),
                                 coupling_null_to_rest_frob=float(np.linalg.norm(Ln[np.ix_(S, Sc)])),
                                 latent_null_block_frob=float(np.linalg.norm(LS)), latent_total_frob=float(np.linalg.norm(Ln)))
        if t == NULL_T:
            np.save(dest(args.tag) / "latent_in_nll_null_eigs.npy", ev_l); np.save(dest(args.tag) / "jepa_in_nll_null_eigs.npy", ev_j)
    out["nll_near_null_subspace"] = sub
    np.save(dest(args.tag) / "latent_diag_in_nll_basis.npy", d)
    # band-wise latent curvature (diagonal of Ln) against NLL eigenvalue: binned
    order = np.argsort(lam_n); bins = np.array_split(order, 24)
    out["latent_diag_by_nll_band"] = [dict(nll_lo=float(lam_n[b].min()), nll_hi=float(lam_n[b].max()), latent_diag_mean=float(d[b].mean()),
                                           offdiag_row_norm_mean=float(np.linalg.norm(off[b], axis=1).mean())) for b in bins]
    del Ln, off
    # gradient / update / displacement projections onto every eigenbasis
    u = jh.adam_update(E.C, gn if E.model == "nll" else gt)
    vecs = dict(g_nll=gn, g_lat=gl, g_jepa=gt, adam_update=u,
                **{f"g_lat[{TARGETS[i]}]": E.grads(target=i)[1] for i in range(1, len(TARGETS))},
                displacement_native=centre(E.W_other["native"]) - centre(E.W0), displacement_aligned=centre(E.W_other["aligned"]) - centre(E.W0))
    proj = {}
    coefs = {}
    for b in HS:
        lam_b, V_b = eig[b]; amax_b = np.abs(lam_b).max()
        for k, v in vecs.items():
            c = V_b.T.astype(np.float64) @ (Q.T @ v.ravel())
            coefs[f"{b}/{k}"] = c
            proj[f"{b}/{k}"] = dict(norm=float(np.linalg.norm(v)), gauge_share=float(1 - (c ** 2).sum() / np.linalg.norm(v) ** 2),
                                    energy=energy(c, lam_b, amax_b), rayleigh=float((c ** 2 * lam_b).sum() / (c ** 2).sum()),
                                    top10_share=float((c[np.argsort(-lam_b)[:10]] ** 2).sum() / (c ** 2).sum()),
                                    bottom10_share=float((c[np.argsort(lam_b)[:10]] ** 2).sum() / (c ** 2).sum()))
    out["projections"] = proj
    out["R_flat"] = {f"rel{t:.0e}": {k: proj[f"nll/{k}"]["energy"][f"rel{t:.0e}"]["near_null"] for k in vecs} for t in REL}
    out["directional_curvature"] = {k: {h: float(v.ravel() @ H @ v.ravel() / (v.ravel() @ v.ravel())) for h, H in (("nll", Hn), ("lat", Hl), ("jepa", Ht))}
                                    for k, v in vecs.items()}
    out["gradients"] = dict(nll_norm=float(np.linalg.norm(gn)), lat_norm=float(np.linalg.norm(gl)), ratio=float(np.linalg.norm(gl) / np.linalg.norm(gn)),
                            cos=float(gn.ravel() @ gl.ravel() / np.linalg.norm(gn) / np.linalg.norm(gl)))
    # eigenspace overlaps
    ov = {}
    for a_, b_ in (("nll", "lat"), ("nll", "jepa"), ("lat", "jepa")):
        la, Va = eig[a_]; lb, Vb = eig[b_]
        for k in (10, 50, 200, 1000):
            ov[f"{a_}-{b_}/top{k}"] = subspace_overlap(Va[:, np.argsort(-la)[:k]].astype(np.float64), Vb[:, np.argsort(-lb)[:k]].astype(np.float64))
        for t in (1e-8, 1e-6, 1e-4):
            Sa = np.abs(la) <= t * np.abs(la).max(); Sb = np.abs(lb) <= t * np.abs(lb).max()
            ov[f"{a_}-{b_}/null_rel{t:.0e}"] = dict(dims=[int(Sa.sum()), int(Sb.sum())],
                                                    overlap=subspace_overlap(Va[:, Sa].astype(np.float64), Vb[:, Sb].astype(np.float64)) if Sa.any() and Sb.any() else None)
    out["overlap"] = ov
    out["overlap_random_baseline"] = {f"top{k}": k / Q.shape[1] for k in (10, 50, 200, 1000)}
    # clone participation (NLL eigenbasis) and per-clone gradients / curvature
    occ = np.asarray(E.evaluate(E.W0[None])["occ"][0]); N = len(occ); inactive = occ < 0.1 / N
    mass = clone_mass(Q, Vn, E.shape); inact = mass[inactive].sum(0)
    out["occupancy"] = occ.tolist(); out["inactive_clones"] = np.flatnonzero(inactive).tolist()
    out["inactive_parameter_share"] = float(inact.mean())
    out["inactive_participation"] = {f"rel{t:.0e}": {k: float(inact[m].mean()) if m.any() else None for k, m in classes(lam_n, amax, t).items()} for t in REL}
    for b in ("lat", "jepa"):
        lam_b, V_b = eig[b]; m_b = clone_mass(Q, V_b.astype(np.float64), E.shape)[inactive].sum(0); a_b = np.abs(lam_b).max()
        out[f"inactive_participation_{b}_basis"] = {f"rel{t:.0e}": {k: float(m_b[m].mean()) if m.any() else None for k, m in classes(lam_b, a_b, t).items()} for t in REL}
        np.save(dest(args.tag) / f"inactive_mass_{b}.npy", m_b)
    np.save(dest(args.tag) / "inactive_mass_nll.npy", inact)
    T = softmax(E.W0); A_, N_ = E.shape[:2]
    per = []
    dn, dl = np.diag(Hn).reshape(E.shape), np.diag(Hl).reshape(E.shape)
    Gn, Gl = gn.reshape(E.shape), gl.reshape(E.shape)
    for j in range(N):
        rows = [a_ * N_ * N_ + j * N_ + k for a_ in range(A_) for k in range(N_)]
        blk_n = Hn[np.ix_(rows, rows)]; blk_l = Hl[np.ix_(rows, rows)]
        per.append(dict(clone=j, obs=int(E.clone_obs[j]), occupancy=float(occ[j]), inactive=bool(inactive[j]),
                        incoming_prob=float(T[:, :, j].mean()), self_prob=float(T[:, j, j].mean()),
                        out_max_prob=float(T[:, j, :].max(-1).mean()),
                        grad_nll_out=float(np.linalg.norm(Gn[:, j])), grad_lat_out=float(np.linalg.norm(Gl[:, j])),
                        grad_nll_in=float(np.linalg.norm(Gn[:, :, j])), grad_lat_in=float(np.linalg.norm(Gl[:, :, j])),
                        hdiag_nll_out=float(dn[:, j].sum()), hdiag_lat_out=float(dl[:, j].sum()),
                        hdiag_nll_in=float(dn[:, :, j].sum()), hdiag_lat_in=float(dl[:, :, j].sum()),
                        block_nll_max=float(np.linalg.eigvalsh(blk_n).max()), block_lat_max=float(np.linalg.eigvalsh(blk_l).max()),
                        block_lat_min=float(np.linalg.eigvalsh(blk_l).min()),
                        participation_nll_top20=float(mass[j, np.argsort(-lam_n)[:20]].mean()),
                        participation_nll_null=float(mass[j, classes(lam_n, amax, NULL_T)["near_null"]].mean()) if classes(lam_n, amax, NULL_T)["near_null"].any() else None))
    out["clones"] = per
    np.savez_compressed(dest(args.tag) / "coefficients.npz", **{k.replace("/", "__").replace("[", "_").replace("]", ""): v for k, v in coefs.items()})
    out["seconds"]["total"] = time.perf_counter() - t0; out["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
    (dest(args.tag) / "analysis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("checks", "gradients", "R_flat", "nll_near_null_subspace", "overlap", "inactive_participation")}, indent=1))
    for k in HS:
        s = out[f"spectrum_{k}"]; print(k, "min %.3e max %.3e" % (s["min"], s["max"]), s[f"rel{NULL_T:.0e}"])


# =========================================================================== directions, slices, planes
def directions(E, Q):
    """Eigen-directions of H_nll / H_lat / H_jepa (unit, gauge-free), signed so +alpha decreases the latent KL against
    the own frozen teacher to first order."""
    gn, gl = E.grads(); cl = Q.T @ gl.ravel(); D, info = {}, {}

    def add(name, v, b=None, idx=None, lam=None):
        v = np.asarray(v, np.float64); v = v / np.linalg.norm(v)
        if v @ cl > 0:
            v = -v
        D[name] = v; info[name] = dict(basis=b, index=None if idx is None else int(idx), eigenvalue=None if lam is None else float(lam[idx]))
    for b in HS:
        lam, V = load_eig(E.tag, b); amax = np.abs(lam).max(); o = np.argsort(lam)
        add(f"{b}_top1", V[:, o[-1]], b, o[-1], lam)
        if lam[o[0]] < -NULL_T * amax:
            add(f"{b}_neg1", V[:, o[0]], b, o[0], lam)
        null = np.flatnonzero(np.abs(lam) <= NULL_T * amax)
        if b == "nll" and len(null):
            cb = V.T @ cl
            nl = null[np.argsort(-np.abs(cb[null]))]
            add("nll_null_lat1", V[:, nl[0]], b, nl[0], lam); add("nll_null_lat2", V[:, nl[1]], b, nl[1], lam)
            add("nll_null_rep", V[:, null[np.argmin(np.abs(lam[null]))]], b, null[np.argmin(np.abs(lam[null]))], lam)
            p = V[:, null] @ cb[null]
            add("latent_in_nll_null", p, "nll-null projection of g_lat")
            weak = np.flatnonzero((lam > NULL_T * amax) & (lam <= 1e-3 * amax))
            if len(weak):
                add("nll_weak_lat1", V[:, weak[np.argmax(np.abs(cb[weak]))]], b, weak[np.argmax(np.abs(cb[weak]))], lam)
    return D, info


def quad(H, v, w=None):
    w = v if w is None else w
    return float(v.ravel() @ H @ w.ravel())


def slice_alphas():
    a = np.logspace(-3, np.log10(60), 34)
    return np.concatenate([-a[::-1], [0.], a])


def stage_slices(args):
    jd.setup()
    t0 = time.perf_counter()
    E = Engine(args.tag); co = jh.Coords(E.W0, E.shape); Q = co.Q()
    Hn, Hl = load_H(args.tag); Hs = dict(nll=Hn, lat=Hl, jepa=Hn + Hl)
    gn, gl = E.grads(); gs = dict(nll=gn, lat=gl, jepa=gn + gl)
    D, info = directions(E, Q)
    al = slice_alphas(); res = {"alphas": al}; c = len(al) // 2
    for name, v in D.items():
        d = (Q @ v).reshape(E.shape)
        r = E.evaluate(E.W0[None] + al[:, None, None, None] * d[None])
        exact = dict(nll=r["train_nll"], lat=r["latent"][:, 0], jepa=r["train_nll"] + r["latent"][:, 0])
        for k in HS:
            sl, cu = float(gs[k].ravel() @ d.ravel()), quad(Hs[k], d)
            info[name][f"slope_{k}"] = sl; info[name][f"curv_{k}"] = cu
            res[f"{name}/taylor2_{k}"] = exact[k][c] + sl * al + 0.5 * cu * al ** 2
            dl = exact[k] - exact[k][c]; dq = res[f"{name}/taylor2_{k}"] - exact[k][c]
            relerr = np.abs(dl - dq) / np.maximum(np.abs(dl), 1e-15)
            ok = np.abs(al)[(relerr <= 0.1) | (al == 0)]
            bad = np.abs(al)[(relerr > 0.1) & (np.abs(dl) > 1e-13)]
            info[name][f"taylor_valid_radius_{k}"] = float(bad.min()) if len(bad) else float(np.abs(al).max())
        res.update({f"{name}/{k}": v_ for k, v_ in r.items()})
        info[name]["row_tv_max_at_1"] = float(np.interp(1., al[c:], r["row_tv_max"][c:]))
        print(name, json.dumps(info[name]), flush=True)
    np.savez_compressed(dest(args.tag) / "slices.npz", **res)
    (dest(args.tag) / "slices.json").write_text(json.dumps(dict(directions=info, targets=TARGETS, null_threshold_rel=NULL_T,
                                                                 seconds=time.perf_counter() - t0), indent=1))
    print(f"slices {time.perf_counter() - t0:.0f}s")


PLANES = {"nll_strong_negative": ("nll_top1", "nll_neg1"), "nll_strong_weak": ("nll_top1", "nll_null_lat1"),
          "nll_null_latent": ("nll_null_lat1", "nll_null_lat2"), "latent_null_projection": ("latent_in_nll_null", "nll_top1"),
          "lat_dominant_negative": ("lat_top1", "lat_neg1"), "jepa_dominant_negative": ("jepa_top1", "jepa_neg1")}


def stage_planes(args):
    jd.setup()
    t0 = time.perf_counter()
    E = Engine(args.tag); co = jh.Coords(E.W0, E.shape); Q = co.Q()
    Hn, Hl = load_H(args.tag); Hs = dict(nll=Hn, lat=Hl, jepa=Hn + Hl)
    gn, gl = E.grads(); gs = dict(nll=gn, lat=gl, jepa=gn + gl)
    u = jh.adam_update(E.C, gn if E.model == "nll" else gn + gl)
    D, info = directions(E, Q)
    planes = dict(PLANES)
    if "nll_neg1" not in D:
        planes["nll_strong_negative"] = ("nll_top1", "nll_null_rep")
    summary = {}
    for pname, (k1, k2) in planes.items():
        if k1 not in D or k2 not in D or (args.planes and pname not in args.planes):
            continue
        v1 = (Q @ D[k1]).reshape(E.shape); v2 = (Q @ D[k2]).reshape(E.shape)
        cosv = float(v1.ravel() @ v2.ravel()); v2 = v2 - cosv * v1; v2 /= np.linalg.norm(v2)
        for radius in args.radii:
            for res_n, kind in ((args.grid, "dense"), (args.coarse, "coarse")):
                key = f"{pname}_r{radius:g}_{kind}"
                out = dest(args.tag) / "planes" / key
                if (out / "grid.npz").exists():
                    continue
                out.mkdir(parents=True, exist_ok=True)
                g = np.linspace(-radius, radius, res_n); A, B = np.meshgrid(g, g, indexing="ij")
                Ws = E.W0[None] + A.ravel()[:, None, None, None] * v1[None] + B.ravel()[:, None, None, None] * v2[None]
                t = time.perf_counter(); r = E.evaluate(Ws); el = time.perf_counter() - t
                r = {k: v.reshape(A.shape + v.shape[1:]) for k, v in r.items()}
                c = res_n // 2
                exact0 = dict(nll=r["train_nll"][c, c], lat=r["latent"][c, c, 0], jepa=r["train_nll"][c, c] + r["latent"][c, c, 0])
                quads = {f"quad_{k}": exact0[k] + (gs[k].ravel() @ v1.ravel()) * A + (gs[k].ravel() @ v2.ravel()) * B
                         + 0.5 * quad(Hs[k], v1) * A ** 2 + 0.5 * quad(Hs[k], v2) * B ** 2 + quad(Hs[k], v1, v2) * A * B for k in HS}
                proj = lambda w: np.array([w.ravel() @ v1.ravel(), w.ravel() @ v2.ravel()])                     # noqa: E731
                np.savez_compressed(out / "grid.npz", a=g, b=g, **r, **quads, grad_nll=proj(gn), grad_lat=proj(gl), adam=proj(u),
                                    other_native=proj(centre(E.W_other["native"]) - centre(E.W0)),
                                    other_aligned=proj(centre(E.W_other["aligned"]) - centre(E.W0)))
                if kind == "coarse":
                    np.save(out / "W.npy", Ws)
                summary[key] = dict(directions=[k1, k2], info=[info[k1], info[k2]], cos_before_orthogonalisation=cosv, radius=radius, grid=res_n,
                                    seconds=el, row_tv_max=float(r["row_tv_max"].max()), row_tv_mean_max=float(r["row_tv_mean"].max()))
                print(key, f"{el:.0f}s maxTV {summary[key]['row_tv_max']:.3f}", flush=True)
    f = dest(args.tag) / "planes.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    old.update(summary); f.write_text(json.dumps(old, indent=1))
    print(f"planes {time.perf_counter() - t0:.0f}s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30:.1f} GB")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["eig", "slices", "planes"])
    p.add_argument("--tag", default="nll_seed=0_it=5000")
    p.add_argument("--radii", type=float, nargs="+", default=[1., 10.])
    p.add_argument("--grid", type=int, default=21); p.add_argument("--coarse", type=int, default=11)
    p.add_argument("--planes", nargs="*")
    args = p.parse_args()
    dict(eig=stage_eig, slices=stage_slices, planes=stage_planes)[args.stage](args)


if __name__ == "__main__":
    main()
