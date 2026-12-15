"""Exact Hessians of the offline CSCG objectives (40-clone monolith, N = 5000, JAX CPU float64).

Objectives (identical to scripts/jax_jepa_mechanism.py; teacher targets FIXED, i.e. the objective actually used to
update the student, not differentiated through the teacher):
    L_NLL(T)     = mean_t -log P(x_{t+1} | x_{<=t})
    L_latent(T)  = mean_t KL(q_{t+1} || p~_{t+1}),  q = teacher smoothed posterior (constant)
    L_JEPA       = L_NLL + L_latent
as functions of the log transition tensor log T [A, N, N] (no learnable initial distribution: x_0 starts uniform on
its clones; no structural zeros: softmax keeps every entry positive).

Coordinates
  logit     w in R^{A*N*N} (6,400), log T = log_softmax(w) per row: the parameterisation Adam updates
  reduced   gauge-reduced logits: an orthonormal basis Q of the complement of the 160 row-constant directions
            (6,240); H_red = Q^T H_w Q exactly (linear reparameterisation, L(w + c 1_row) = L(w))
  simplex   tangent coordinates of the probability simplex rows: T_row = T0_row + U z_row (U orthonormal basis of
            1^perp, same Helmert basis); H_T = d^2 L / dz^2 at z = 0 (intrinsic: the simplex is affine).
            Relation (validated): H_w = M^T H_T M + B(g), M = blockdiag(U^T J_row), J_row = diag(p) - p p^T,
            B(g)_row = diag(h - gbar p) - h p^T - p h^T + 2 gbar p p^T, h = g * p, gbar = g . p, g = U g_z (the
            gradient-dependent second-order term of the nonlinear softmax map; zero only at stationary points).

Dense Hessians are assembled column by column from exact forward-over-reverse Hessian-vector products
(jax.jvp of jax.grad), vmapped over chunks of basis vectors. Nothing is approximated.

<jax venv>/bin/python scripts/jax_hessian.py --stage bench|validate|compute ...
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

ROOT = Path(__file__).resolve().parents[1]
MECH = ROOT / "results/diagnostics/jepa_mechanism_l23"
OUT = ROOT / "results/diagnostics/jepa_landscape_l23"
import os  # noqa: E402
TRUNCATE = int(os.environ.get("HESSIAN_SMOKE_STEPS", "0"))       # smoke tests only: truncate the training sequence
if TRUNCATE:
    OUT = OUT / "_smoke"


# =========================================================================== objectives
def objectives(P):
    import jax.numpy as jnp
    from jax import lax
    from jax.scipy.special import logsumexp
    x = jnp.asarray(P["x"], jnp.int32); a = jnp.asarray(P["a"], jnp.int32)
    mask = jnp.asarray(jd.make_mask(P["clone_obs"], int(P["n_sym"])))

    def filt(log_T):
        f0 = jd.normalise(mask[x[0]])

        def step(f, inp):
            act, xn = inp
            lp = logsumexp(f[:, None] + log_T[act], axis=0)
            post = lp + mask[xn]
            lpx = logsumexp(post)
            return post - lpx, (lp, lpx)
        _, (lps, lpx) = lax.scan(step, f0, (a, x[1:]))
        return lps, lpx

    def smooth(log_T):
        f0 = jd.normalise(mask[x[0]])

        def fwd(f, inp):
            act, xn = inp
            nf = jd.normalise(logsumexp(f[:, None] + log_T[act], axis=0) + mask[xn])
            return nf, nf
        _, al = lax.scan(fwd, f0, (a, x[1:]))
        al = jnp.concatenate([f0[None], al])

        def bwd(b, inp):
            act, xn = inp
            nb = logsumexp(log_T[act] + (mask[xn] + b)[None, :], axis=-1)
            nb = nb - logsumexp(nb)
            return nb, nb
        bT = jnp.zeros(log_T.shape[1])
        _, be = lax.scan(bwd, bT, (a, x[1:]), reverse=True)
        be = jnp.concatenate([be, bT[None]])
        return al, jd.normalise(al + be)

    def nll(log_T):
        return -filt(log_T)[1].mean()

    def latent(log_T, log_q):
        lps, lpx = filt(log_T)
        lq = log_q[1:]
        q = jnp.exp(lq)
        pt = lps + mask[x[1:]] - lpx[:, None]
        return jnp.sum(jnp.where(q > 0, q * (lq - pt), 0.), axis=-1).mean()

    return nll, latent, smooth


def helmert(n):
    """Orthonormal basis (n x n-1) of the complement of the constant vector."""
    H = np.zeros((n, n - 1))
    for k in range(1, n):
        H[:k, k - 1] = 1.0 / np.sqrt(k * (k + 1)); H[k, k - 1] = -k / np.sqrt(k * (k + 1))
    return H


# =========================================================================== coordinates
class Coords:
    def __init__(self, W, shape):
        self.shape = shape; self.A, self.N, _ = shape
        self.U = helmert(self.N)
        self.W = np.asarray(W)
        e = np.exp(self.W - self.W.max(-1, keepdims=True)); self.T = e / e.sum(-1, keepdims=True)

    def logit_fn(self, L):
        import jax
        shape = self.shape
        return lambda w, *args: L(jax.nn.log_softmax(w.reshape(shape), -1), *args)

    def simplex_fn(self, L):
        import jax.numpy as jnp
        T0 = jnp.asarray(self.T); U = jnp.asarray(self.U); A, N = self.A, self.N
        return lambda z, *args: L(jnp.log(T0 + jnp.einsum("rk,abk->abr", U, z.reshape(A, N, N - 1))), *args)

    def Q(self):
        """Gauge-reduced basis, 6400 x 6240, block-diagonal over rows."""
        R = self.A * self.N; n = self.N
        Q = np.zeros((R * n, R * (n - 1)))
        for r in range(R):
            Q[r * n:(r + 1) * n, r * (n - 1):(r + 1) * (n - 1)] = self.U
        return Q

    def M(self):
        """d z / d w at the current point: blockdiag(U^T J_row), 6240 x 6400."""
        R = self.A * self.N; n = self.N
        M = np.zeros((R * (n - 1), R * n))
        P = self.T.reshape(R, n)
        for r in range(R):
            p = P[r]; J = np.diag(p) - np.outer(p, p)
            M[r * (n - 1):(r + 1) * (n - 1), r * n:(r + 1) * n] = self.U.T @ J
        return M

    def B(self, g_z):
        """Gradient-dependent second-order term of the softmax map (block-diagonal, 6400 x 6400)."""
        R = self.A * self.N; n = self.N
        P = self.T.reshape(R, n); G = np.einsum("rk,ak->ar", self.U, g_z.reshape(R, n - 1))
        Bm = np.zeros((R * n, R * n))
        for r in range(R):
            p, g = P[r], G[r]; h = g * p; gb = g @ p
            Bm[r * n:(r + 1) * n, r * n:(r + 1) * n] = np.diag(h - gb * p) - np.outer(h, p) - np.outer(p, h) + 2 * gb * np.outer(p, p)
        return Bm


# =========================================================================== exact dense Hessian
def dense_hessian(f, x0, chunk=32, args=()):
    """Exact Hessian of f at x0 from forward-over-reverse HVPs on basis vectors (rows = H e_i)."""
    import jax
    import jax.numpy as jnp
    g = jax.grad(f)
    hvp = jax.jit(jax.vmap(lambda v: jax.jvp(lambda y: g(y, *args), (x0,), (v,))[1]))
    n = x0.size
    H = np.empty((n, n))
    t0 = time.perf_counter()
    for s in range(0, n, chunk):
        m = min(chunk, n - s)
        V = np.zeros((chunk, n)); V[np.arange(m), s + np.arange(m)] = 1.
        H[s:s + m] = np.asarray(hvp(jnp.asarray(V)))[:m]
    return H, time.perf_counter() - t0


def hvp_fn(f, x0, args=()):
    import jax
    g = jax.grad(f)
    return jax.jit(lambda v: jax.jvp(lambda y: g(y, *args), (x0,), (v,))[1])


# =========================================================================== loading
def load(model, seed, iteration, teacher_from=None):
    """Problem, student logits W, fixed teacher targets log q (from the checkpoint's teacher unless overridden)."""
    jd.setup()
    import jax.numpy as jnp
    P = dict(np.load(MECH / "problems" / f"{model}_seed={seed}.npz"))
    if TRUNCATE:
        P["x"], P["a"] = P["x"][:TRUNCATE], P["a"][:TRUNCATE - 1]
    C = np.load(MECH / "runs" / model / f"seed={seed}" / f"iteration={iteration}.npz")
    nll, latent, smooth = objectives(P)
    teacher = np.asarray(C["teacher"]) if teacher_from is None else teacher_from
    _, log_q = smooth(jnp.log(jnp.asarray(teacher)))
    return P, C, nll, latent, smooth, log_q


# =========================================================================== spectra
THR_ABS = (1e-12, 1e-10, 1e-8, 1e-6, 1e-4)
THR_REL = (1e-12, 1e-10, 1e-8, 1e-6, 1e-4)


def spectrum_stats(lam):
    lam = np.asarray(lam); amax = np.abs(lam).max()
    out = dict(n=len(lam), max=float(lam.max()), min=float(lam.min()), trace=float(lam.sum()), frobenius=float(np.sqrt((lam ** 2).sum())),
               spectral_norm=float(amax), negative_mass=float(-lam[lam < 0].sum()))
    p = np.abs(lam) / np.abs(lam).sum()
    out["effective_rank"] = float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))
    for kind, thr in (("abs", THR_ABS), ("rel", THR_REL)):
        for t in thr:
            tau = t if kind == "abs" else t * amax
            pos = lam[lam > tau]
            out[f"{kind}{t:.0e}"] = dict(positive=int((lam > tau).sum()), negative=int((lam < -tau).sum()),
                                        near_zero=int((np.abs(lam) <= tau).sum()),
                                        pos_condition=float(pos.max() / pos.min()) if len(pos) else None)
    return out


def energy_fractions(V, lam, g, rel=(1e-12, 1e-10, 1e-8, 1e-6, 1e-4), dominant=1e-2):
    """Fraction of ||g||^2 in negative / near-null / weak-positive / dominant-positive eigen-directions of H."""
    c = V.T @ g; e = c ** 2; tot = e.sum(); amax = np.abs(lam).max()
    out = {}
    for t in rel:
        tau = t * amax
        neg = lam < -tau; null = np.abs(lam) <= tau; dom = lam > dominant * amax; weak = (lam > tau) & ~dom
        out[f"rel{t:.0e}"] = dict(negative=float(e[neg].sum() / tot), near_null=float(e[null].sum() / tot),
                                  weak_positive=float(e[weak].sum() / tot), dominant=float(e[dom].sum() / tot))
    return out


# =========================================================================== stages
def bench(args):
    jax = jd.setup()
    import jax.numpy as jnp
    P, C, nll, latent, smooth, log_q = load("nll", 0, 5000)
    co = Coords(C["W"], C["W"].shape)
    fw = co.logit_fn(nll); w0 = jnp.asarray(C["W"].ravel())
    res = {}
    for chunk in args.chunks:
        g = jax.grad(fw)
        hvp = jax.jit(jax.vmap(lambda v: jax.jvp(g, (w0,), (v,))[1]))
        V = jnp.zeros((chunk, w0.size)).at[jnp.arange(chunk), jnp.arange(chunk)].set(1.)
        t = time.perf_counter(); hvp(V).block_until_ready(); comp = time.perf_counter() - t
        t = time.perf_counter()
        for _ in range(2):
            hvp(V).block_until_ready()
        per = (time.perf_counter() - t) / 2
        res[chunk] = dict(first_call_s=comp, per_chunk_s=per, per_column_s=per / chunk,
                          full_hessian_estimate_s=per / chunk * w0.size, peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30)
        print(chunk, json.dumps(res[chunk]), flush=True)
    t = time.perf_counter(); g = jax.jit(jax.grad(fw)); g(w0).block_until_ready(); g(w0).block_until_ready()
    t = time.perf_counter(); g(w0).block_until_ready(); res["gradient_s"] = time.perf_counter() - t
    H = np.random.default_rng(0).standard_normal((w0.size, w0.size)); H = H + H.T
    t = time.perf_counter(); np.linalg.eigh(H); res["eigh_6400_s"] = time.perf_counter() - t
    res["dense_hessian_bytes"] = w0.size ** 2 * 8
    print(json.dumps({k: v for k, v in res.items() if not isinstance(k, int)}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "benchmark.json").write_text(json.dumps({str(k): v for k, v in res.items()}, indent=2))


def validate(args):
    """Independent numerical tests at one checkpoint (default: NLL model, seed 0, iteration 5000)."""
    jax = jd.setup()
    import jax.numpy as jnp
    P, C, nll, latent, smooth, log_q = load(args.model, args.seed, args.iteration)
    co = Coords(C["W"], C["W"].shape)
    fwn, fwl = co.logit_fn(nll), co.logit_fn(latent)
    fwt = lambda w, lq: fwn(w) + fwl(w, lq)                                    # noqa: E731
    w0 = jnp.asarray(C["W"].ravel())
    out = {}
    Hn, tn = dense_hessian(fwn, w0, args.chunk)
    Hl, tl = dense_hessian(fwl, w0, args.chunk, (log_q,))
    Ht, tt = dense_hessian(fwt, w0, args.chunk, (log_q,))
    out["seconds"] = dict(H_nll=tn, H_latent=tl, H_jepa=tt)
    rel = lambda A, B: float(np.linalg.norm(A - B) / np.linalg.norm(B))       # noqa: E731
    out["symmetry_rel_err"] = dict(nll=rel(Hn, Hn.T), latent=rel(Hl, Hl.T), jepa=rel(Ht, Ht.T))
    out["additivity_rel_err"] = rel(Hn + Hl, Ht)
    rng = np.random.default_rng(0)
    hv_n = hvp_fn(fwn, w0); hv_l = hvp_fn(fwl, w0, (log_q,))
    gn = jax.jit(jax.grad(fwn)); gl = jax.jit(jax.grad(fwl))
    hvp_err, fd = [], {}
    for k in range(5):
        v = rng.standard_normal(w0.size); v /= np.linalg.norm(v)
        hvp_err.append(max(rel(Hn @ v, np.asarray(hv_n(jnp.asarray(v)))), rel(Hl @ v, np.asarray(hv_l(jnp.asarray(v))))))
        for eps in (1e-3, 1e-4, 1e-5, 1e-6):
            d = (np.asarray(gn(w0 + eps * v)) - np.asarray(gn(w0 - eps * v))) / (2 * eps)
            dl = (np.asarray(gl(w0 + eps * v, log_q)) - np.asarray(gl(w0 - eps * v, log_q))) / (2 * eps)
            fd.setdefault(f"{eps:.0e}", []).append(max(rel(d, Hn @ v), rel(dl, Hl @ v)))
    out["dense_vs_autodiff_hvp_rel_err_max"] = float(max(hvp_err))
    out["finite_difference_rel_err_max"] = {k: float(max(v)) for k, v in fd.items()}
    # gauge: H 1_row = 0, g . 1_row = 0
    R, n = co.A * co.N, co.N
    ones = np.zeros((R, R * n))
    for r in range(R):
        ones[r, r * n:(r + 1) * n] = 1. / np.sqrt(n)
    out["gauge_H_null_rel"] = dict(nll=float(np.linalg.norm(ones @ Hn) / np.linalg.norm(Hn)), latent=float(np.linalg.norm(ones @ Hl) / np.linalg.norm(Hl)))
    out["gauge_grad_rel"] = float(np.linalg.norm(ones @ np.asarray(gn(w0))) / np.linalg.norm(np.asarray(gn(w0))))
    # simplex coordinates and the nonlinear transformation identity
    fzn = co.simplex_fn(nll); z0 = jnp.zeros(R * (n - 1))
    Hz, tz = dense_hessian(fzn, z0, args.chunk)
    gz = np.asarray(jax.grad(fzn)(z0))
    M = co.M(); Bm = co.B(gz)
    out["simplex_symmetry_rel_err"] = rel(Hz, Hz.T)
    out["transformation_identity_rel_err"] = rel(M.T @ Hz @ M + Bm, Hn)
    out["transformation_without_gradient_term_rel_err"] = rel(M.T @ Hz @ M, Hn)
    out["grad_chain_rule_rel_err"] = rel(M.T @ gz, np.asarray(gn(w0)))
    out["seconds"]["H_simplex"] = tz
    # reproducibility across chunk sizes
    Hn2, _ = dense_hessian(fwn, w0, args.chunk // 2 or 1)
    out["chunk_size_bitwise_identical"] = bool(np.array_equal(Hn, Hn2)); out["chunk_size_max_abs_diff"] = float(np.abs(Hn - Hn2).max())
    out["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"validation_{args.model}_seed={args.seed}_it={args.iteration}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1), flush=True)


def adam_update(C, g):
    """The Adam update that the checkpoint's optimiser state would apply to gradient g (not committed)."""
    import jax.numpy as jnp
    import optax
    opt = optax.adam(0.01, b1=0.9, b2=0.999, eps=1e-7)
    params = {"W": jnp.asarray(C["W"])}
    st = opt.init(params)
    st = (st[0]._replace(count=jnp.asarray(C["adam_count"], dtype=st[0].count.dtype), mu={"W": jnp.asarray(C["adam_mu"])},
                         nu={"W": jnp.asarray(C["adam_nu"])}),) + tuple(st[1:])
    return np.asarray(opt.update({"W": jnp.asarray(g.reshape(C["W"].shape))}, st, params)[0]["W"]).ravel()


def compute(args):
    """Hessians of L_NLL and L_latent (logit and simplex coordinates; L_JEPA derived and, if --check-jepa, computed
    independently) at one checkpoint; spectra in logit / gauge-reduced / simplex coordinates; gradient-energy
    projections onto the H_NLL eigenbasis; directional curvatures; eigenspace overlaps; latent curvature inside the
    near-null subspace of H_NLL; per-clone diagnostics."""
    jax = jd.setup()
    import jax.numpy as jnp
    tag = f"{args.model}_seed={args.seed}_it={args.iteration}"
    dest = OUT / "hessians" / tag; dest.mkdir(parents=True, exist_ok=True)
    if (dest / "summary.json").exists():
        print("skip", tag); return
    t_all = time.perf_counter()
    P, C, nll, latent, smooth, log_q = load(args.model, args.seed, args.iteration)
    co = Coords(C["W"], C["W"].shape); R, n = co.A * co.N, co.N
    w0 = jnp.asarray(C["W"].ravel()); z0 = jnp.zeros(R * (n - 1))
    fwn, fwl = co.logit_fn(nll), co.logit_fn(latent); fzn, fzl = co.simplex_fn(nll), co.simplex_fn(latent)
    def cached(name, f, x, a=()):
        fp = dest / f"{name}.npy"
        if fp.exists():
            return np.load(fp), 0.
        H_, t_ = dense_hessian(f, x, args.chunk, a); np.save(fp, H_); return H_, t_
    Hn, t1 = cached("H_nll_logit", fwn, w0)
    if args.nll_only:
        Zn, _ = cached("H_nll_simplex", fzn, z0); print("nll-only Hessians saved", flush=True); return
    Hl, t2 = cached("H_latent_logit", fwl, w0, (log_q,))
    if args.hessians_only:
        print("NLL and latent logit Hessians saved", flush=True); return
    Hn = 0.5 * (Hn + Hn.T); Hl = 0.5 * (Hl + Hl.T); Ht = Hn + Hl
    Zn, t3 = cached("H_nll_simplex", fzn, z0); Zl, t4 = cached("H_latent_simplex", fzl, z0, (log_q,))
    Zn = 0.5 * (Zn + Zn.T); Zl = 0.5 * (Zl + Zl.T); Zt = Zn + Zl
    s = dict(tag=tag, model=args.model, seed=args.seed, iteration=args.iteration, seconds=dict(H_nll_w=t1, H_lat_w=t2, H_nll_z=t3, H_lat_z=t4),
             n_logits=int(w0.size), n_gauge=R, n_independent=int(w0.size - R))
    if args.check_jepa:
        fwt = lambda w, lq: fwn(w) + fwl(w, lq)                                # noqa: E731
        Ht_ind, t5 = dense_hessian(fwt, w0, args.chunk, (log_q,))
        s["jepa_independent_vs_sum_rel_err"] = float(np.linalg.norm(0.5 * (Ht_ind + Ht_ind.T) - Ht) / np.linalg.norm(Ht)); s["seconds"]["H_jepa_w"] = t5
    gn = np.asarray(jax.grad(fwn)(w0)); gl = np.asarray(jax.grad(fwl)(w0, log_q)); gt = gn + gl
    gzn = np.asarray(jax.grad(fzn)(z0)); gzl = np.asarray(jax.grad(fzl)(z0, log_q))
    s["loss"] = dict(nll=float(fwn(w0)), latent=float(fwl(w0, log_q)))
    Q = co.Q()
    t = time.perf_counter()
    spectra, vecs = {}, {}
    for name, H in (("nll", Hn), ("latent", Hl), ("jepa", Ht)):
        lam_w = np.linalg.eigvalsh(H)
        lam_r, V_r = np.linalg.eigh(Q.T @ H @ Q)
        spectra[f"logit_{name}"] = lam_w; spectra[f"reduced_{name}"] = lam_r; vecs[name] = V_r
    for name, Z in (("nll", Zn), ("latent", Zl), ("jepa", Zt)):
        lam_z, V_z = np.linalg.eigh(Z)
        spectra[f"simplex_{name}"] = lam_z; vecs[f"simplex_{name}"] = V_z
    s["seconds"]["eigh"] = time.perf_counter() - t
    s["spectra"] = {k: spectrum_stats(v) for k, v in spectra.items()}
    # gradient projections onto H_NLL eigenbases (reduced logit and simplex coordinates)
    actual = gn if args.model == "nll" else gt
    u = adam_update(C, actual)
    s["gradients"] = dict(nll_norm=float(np.linalg.norm(gn)), latent_norm=float(np.linalg.norm(gl)), jepa_norm=float(np.linalg.norm(gt)),
                          latent_over_nll=float(np.linalg.norm(gl) / np.linalg.norm(gn)), cos_nll_latent=float(gn @ gl / np.linalg.norm(gn) / np.linalg.norm(gl)),
                          simplex_nll_norm=float(np.linalg.norm(gzn)), simplex_latent_norm=float(np.linalg.norm(gzl)), adam_update_norm=float(np.linalg.norm(u)))
    proj = {}
    for basis, V, lam, gs in (("reduced", vecs["nll"], spectra["reduced_nll"], dict(nll=Q.T @ gn, latent=Q.T @ gl, jepa=Q.T @ gt, adam=Q.T @ u)),
                              ("simplex", vecs["simplex_nll"], spectra["simplex_nll"], dict(nll=gzn, latent=gzl, jepa=gzn + gzl))):
        for gname, g in gs.items():
            proj[f"{basis}_{gname}"] = energy_fractions(V, lam, g)
    s["energy_in_H_nll_eigenspaces"] = proj
    # directional curvature
    dc_ = {}
    for vname, v in (("g_nll", gn), ("g_latent", gl), ("g_jepa", gt), ("adam_update", u)):
        vv = v / np.linalg.norm(v)
        dc_[vname] = dict(H_nll=float(vv @ Hn @ vv), H_latent=float(vv @ Hl @ vv), H_jepa=float(vv @ Ht @ vv))
    s["directional_curvature"] = dc_
    # eigenspace overlap (reduced coordinates) and latent curvature inside the near-null subspace of H_NLL
    Vn, Vl = vecs["nll"], vecs["latent"]; ln, ll = spectra["reduced_nll"], spectra["reduced_latent"]
    ov = {}
    for k in (10, 50, 200, 1000):
        A_ = Vn[:, np.argsort(-ln)[:k]]; B_ = Vl[:, np.argsort(-ll)[:k]]
        ov[f"top{k}"] = float(np.linalg.norm(A_.T @ B_) ** 2 / k)
    s["eigenspace_overlap_top"] = ov
    amax = np.abs(ln).max(); Hl_r = Q.T @ Hl @ Q; Ht_r = Q.T @ Ht @ Q
    nullc = {}
    for t_ in (1e-10, 1e-8, 1e-6, 1e-4):
        idx = np.abs(ln) <= t_ * amax
        if idx.sum() == 0:
            continue
        Vs = Vn[:, idx]; sub = np.linalg.eigvalsh(Vs.T @ Hl_r @ Vs); subt = np.linalg.eigvalsh(Vs.T @ Ht_r @ Vs)
        nullc[f"rel{t_:.0e}"] = dict(dim=int(idx.sum()), latent_max=float(sub.max()), latent_min=float(sub.min()), latent_mean=float(sub.mean()),
                                    latent_positive_frac=float((sub > t_ * amax).mean()), jepa_positive_frac=float((subt > t_ * amax).mean()),
                                    R_flat=float(np.linalg.norm(Vs.T @ (Q.T @ gl)) ** 2 / np.linalg.norm(gl) ** 2),
                                    R_flat_nll=float(np.linalg.norm(Vs.T @ (Q.T @ gn)) ** 2 / np.linalg.norm(gn) ** 2))
    s["near_null_subspace_of_H_nll"] = nullc
    # per-clone diagnostics (destination clone j: incoming; source clone i: outgoing)
    al, lq = smooth(jnp.log(jnp.asarray(co.T)))
    occ = np.exp(np.asarray(lq)).mean(0)
    Wr = C["W"].reshape(co.A, co.N, co.N); T = co.T
    Gn = gn.reshape(Wr.shape); Gl = gl.reshape(Wr.shape)
    dn = np.diag(Hn).reshape(Wr.shape); dl = np.diag(Hl).reshape(Wr.shape)
    Gzn = np.einsum("rk,ak->ar", co.U, gzn.reshape(R, n - 1)).reshape(Wr.shape); Gzl = np.einsum("rk,ak->ar", co.U, gzl.reshape(R, n - 1)).reshape(Wr.shape)
    clones = []
    blocks_n = Hn.reshape(co.A, co.N, co.N, co.A, co.N, co.N)
    for j in range(co.N):
        out_blk = blocks_n[:, j, :, :, j, :].reshape(co.A * co.N, co.A * co.N)
        clones.append(dict(clone=j, obs=int(P["clone_obs"][j]), occupancy=float(occ[j]), incoming_prob=float(T[:, :, j].mean()),
                           outgoing_self=float(T[:, j, j].mean()),
                           grad_nll_out=float(np.linalg.norm(Gn[:, j, :])), grad_latent_out=float(np.linalg.norm(Gl[:, j, :])),
                           grad_nll_in=float(np.linalg.norm(Gn[:, :, j])), grad_latent_in=float(np.linalg.norm(Gl[:, :, j])),
                           simplex_grad_nll_in=float(np.linalg.norm(Gzn[:, :, j])), simplex_grad_latent_in=float(np.linalg.norm(Gzl[:, :, j])),
                           hdiag_nll_out=float(dn[:, j, :].sum()), hdiag_latent_out=float(dl[:, j, :].sum()),
                           hdiag_nll_in=float(dn[:, :, j].sum()), hdiag_latent_in=float(dl[:, :, j].sum()),
                           out_block_nll_max_eig=float(np.linalg.eigvalsh(out_blk).max())))
    s["clones"] = clones
    # participation of clones in extreme / near-null eigenvectors of H_NLL (reduced -> logit via Q)
    def participation(V):
        Wv = (Q @ V) ** 2
        return Wv.reshape(co.A, co.N, co.N, -1).sum(axis=(0, 2)).mean(-1)
    order = np.argsort(ln)
    s["clone_participation"] = dict(top20=participation(Vn[:, order[-20:]]).tolist(), bottom20=participation(Vn[:, order[:20]]).tolist(),
                                    near_null=participation(Vn[:, np.abs(ln) <= 1e-8 * amax]).tolist() if (np.abs(ln) <= 1e-8 * amax).any() else None)
    np.savez_compressed(dest / "spectra.npz", **spectra, g_nll=gn, g_latent=gl, adam_update=u, gz_nll=gzn, gz_latent=gzl, occupancy=occ)
    if args.save_dense:
        np.save(dest / "V_nll_reduced.npy", Vn); np.save(dest / "V_latent_reduced.npy", Vl.astype(np.float32))
    s["seconds"]["total"] = time.perf_counter() - t_all
    s["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
    (dest / "summary.json").write_text(json.dumps(s, indent=1))
    print(f"done {tag} in {s['seconds']['total']:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["bench", "validate", "compute"], required=True)
    p.add_argument("--model", default="nll"); p.add_argument("--seed", type=int, default=0); p.add_argument("--iteration", type=int, default=5000)
    p.add_argument("--chunk", type=int, default=32); p.add_argument("--chunks", type=int, nargs="+", default=[8, 16, 32, 64])
    p.add_argument("--check-jepa", action="store_true"); p.add_argument("--save-dense", action="store_true")
    p.add_argument("--nll-only", action="store_true"); p.add_argument("--hessians-only", action="store_true")
    args = p.parse_args()
    dict(bench=bench, validate=validate, compute=compute)[args.stage](args)


if __name__ == "__main__":
    main()
