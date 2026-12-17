"""Jacobians of CSCG predictions w.r.t. gauge-reduced logits: what observation NLL and latent (JEPA) prediction can see.

Model (deterministic emission, clone k emits o(k)); along the training sequence with actions a_t and symbols x_t:
  log T = log_softmax(W)                                     transition rows
  log pi_t(j)  = logsumexp_k alpha_{t-1}(k) + log T[a_{t-1}, k, j]   predictive latent           (lps in jax_hessian)
  log p_t(o)   = logsumexp_{j: o(j)=o} log pi_t(j)                observation prediction (p_t = E^T pi_t)
  log alpha_t  = log pi_t + mask[x_t] - log p_t(x_t)              filtered posterior (student latent in the JEPA loss)
Exact identities used below (clones j of the observed symbol x_t):
  log pi_t(j) = log p_t(x_t) + log alpha_t(j)        =>  J_logpi = 1 J_logp(x_t) + J_logalpha  on those clones
  NLL_t + KL(q_t || alpha_t) = -sum_j q_t(j) log pi_t(j) - H(q_t)   (JEPA = teacher cross-entropy on pi_t)
Gauss-Newton split with log-probability outputs and the log-sum-exp form of each loss:
  H_NLL = F_obs + R_obs,  F_obs = mean_t J_logp^T (diag p - p p^T) J_logp,  R_obs = mean_t sum_o (p_t(o) - [o = x_t]) Hess log p_t(o)
  H_lat = F_alpha + R_lat, F_alpha = mean_t J_logalpha^T (diag alpha - alpha alpha^T) J_logalpha (teacher-independent),
          R_lat = mean_t sum_j (alpha_t(j) - q_t(j)) Hess log alpha_t(j)
Instantaneous versions hold the filter state alpha_{t-1} fixed (only T's direct effect at step t).
F_T = sum_{a,k} occ(a,k) (diag T_ak - T_ak T_ak^T) on each row block: how much the transition rows themselves change on
visited rows (occupancy- and saturation-weighted); directions with F_T ~ 0 are trivially insensitive.

Stage `fisher --tag TAG`: dense F_obs / F_alpha / F_pi (sequence and instantaneous) and F_T in reduced coordinates
(batched JVP -> VJP), finite-difference checks, spectra, visibility analysis, learning signals, soft-projected dynamics
of selected directions, GGN / residual split of the stored exact Hessians. Stage `evolve --run`: matrix-free quantities
at all checkpoints.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax_landscape as jl  # noqa: E402
import jax_landscape_evolution as ev  # noqa: E402
import jax_landscape_geometry as jg  # noqa: E402
import jax_landscape_guidance as gd  # noqa: E402

OUT = jl.LAND / "jacobian"
TAGS = [f"{r}_seed=0_it={i}" for r in ("nll", "jepa") for i in (250, 500, 5000)]


class Model:
    def __init__(self, run):
        self.jax = jax = jl.jd.setup(); import jax.numpy as jnp
        from jax.scipy.special import logsumexp
        self.jnp = jnp
        P = dict(np.load(jl.MECH / "problems" / f"{run}_seed=0.npz")); self.P = P
        self.x = x = jnp.asarray(P["x"], jnp.int32); self.a = a = jnp.asarray(P["a"], jnp.int32)
        self.clone_obs = co = np.asarray(P["clone_obs"]); self.n_sym = ns = int(P["n_sym"]); self.K = K = len(co)
        mask = jnp.asarray(jl.jd.make_mask(co, ns)); self.mask = mask
        self.E = jnp.asarray((co[:, None] == np.arange(ns)[None]).astype(float))           # [K, n_sym]
        self.L = int(len(P["x"]) - 1); self.Q = jg.Qmat(); self.n = self.Q.shape[1]

        def outputs(W, inst=False):
            """log p_t [L, n_sym], log pi_t [L, K], log alpha_t [L, K] (masked entries very negative)."""
            logT = jax.nn.log_softmax(W, -1)
            f0 = jl.jd.normalise(mask[x[0]])

            def step(f, inp):
                act, xn = inp
                fin = jax.lax.stop_gradient(f) if inst else f
                lpi = logsumexp(fin[:, None] + logT[act], axis=0)
                lp = jnp.stack([logsumexp(jnp.where(co == o, lpi, -jnp.inf)) for o in range(ns)])
                la = lpi + mask[xn] - lp[xn]
                return la, (lp, lpi, la)
            _, (lp, lpi, la) = jax.lax.scan(step, f0, (a, x[1:]))
            return lp, lpi, la
        self.outputs = outputs
        self.f_seq = jax.jit(lambda W: outputs(W, False)); self.f_inst = jax.jit(lambda W: outputs(W, True))

    def W_of(self, W0, z):
        return W0 + (self.Q @ z).reshape(W0.shape)

    def fishers(self, W0, inst, B=96, log=None):
        """Dense reduced Fishers F_obs, F_alpha, F_pi (mean over steps) by batched JVP -> weight -> VJP."""
        jax, jnp = self.jax, self.jnp
        Qj = jnp.asarray(self.Q); W0j = jnp.asarray(W0)
        f = (lambda z: self.outputs(W0j + (Qj @ z).reshape(W0j.shape), inst))
        z0 = jnp.zeros(self.n)
        out, jvp = jax.linearize(f, z0)
        vjp = jax.linear_transpose(jvp, z0)
        lp, lpi, la = out; p, pi, al = jnp.exp(lp), jnp.exp(lpi), jnp.exp(la)

        def M(s, d):                                   # (diag s - s s^T) d, row-wise
            return s * d - s * jnp.sum(s * d, -1, keepdims=True)

        @jax.jit
        def batch(V):                                  # V [B, n]
            dlp, dlpi, dla = jax.vmap(jvp)(V)
            zl = jnp.zeros_like
            Fo = jax.vmap(lambda c: vjp((c, zl(dlpi[0]), zl(dla[0])))[0])(M(p, dlp))
            Fa = jax.vmap(lambda c: vjp((zl(dlp[0]), zl(dlpi[0]), c))[0])(M(al, dla))
            Fp = jax.vmap(lambda c: vjp((zl(dlp[0]), c, zl(dla[0])))[0])(M(pi, dlpi))
            return Fo, Fa, Fp
        F = {k: np.zeros((self.n, self.n)) for k in ("obs", "alpha", "pi")}
        I = np.eye(self.n); t0 = time.perf_counter()
        for s in range(0, self.n, B):
            V = jnp.asarray(I[s:s + B]); Fo, Fa, Fp = batch(V)
            F["obs"][s:s + B], F["alpha"][s:s + B], F["pi"][s:s + B] = np.asarray(Fo), np.asarray(Fa), np.asarray(Fp)
            if log and s == 0:
                log(f"  first batch {time.perf_counter() - t0:.1f}s")
        return {k: (v + v.T) / 2 / self.L for k, v in F.items()}, (np.asarray(p), np.asarray(pi), np.asarray(al))

    def F_T(self, W0, al):
        """Occupancy-weighted transition Fisher (closed form), reduced."""
        T = np.exp(np.asarray(self.jax.nn.log_softmax(self.jnp.asarray(W0), -1))); A, K, _ = T.shape
        a = np.asarray(self.a); occ = np.zeros((A, K)); np.add.at(occ, a, al[:-1] if len(al) == self.L + 1 else
                                                                 np.concatenate([np.exp(np.asarray(jl.jd.normalise(self.mask[self.x[0]])))[None], al[:-1]]))
        occ /= self.L
        Fl = np.zeros((A * K * K, A * K * K))
        for i in range(A):
            for k in range(K):
                t = T[i, k]; s = (i * K + k) * K
                Fl[s:s + K, s:s + K] = occ[i, k] * (np.diag(t) - np.outer(t, t))
        return self.Q.T @ Fl @ self.Q, occ, T


def eig(F):
    w, V = np.linalg.eigh(F); o = np.argsort(w)[::-1]; return w[o], V[:, o]


def eff_rank(w):
    w = np.clip(w, 0, None); p = w / w.sum(); p = p[p > 0]; return float(np.exp(-(p * np.log(p)).sum()))


def counts(w):
    m = w.max(); return {f"rel>{t:g}": int((w > t * m).sum()) for t in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12)}


def stage_probe(args):
    t0 = time.perf_counter(); run, it = args.tag.split("_seed=")[0], int(args.tag.split("it=")[1]); Mo = Model(run)
    W0 = gd.ckpt(run, it)["W"]; jax, jnp = Mo.jax, Mo.jnp
    # finite-difference validation of the output Jacobians (sequence and instantaneous)
    rng = np.random.default_rng(0); res = {}
    for inst in (False, True):
        f = (lambda z: Mo.outputs(jnp.asarray(Mo.W_of(W0, z)), inst))
        for r in range(3):
            v = rng.standard_normal(Mo.n); v /= np.linalg.norm(v)
            _, tan = jax.jvp(f, (jnp.zeros(Mo.n),), (jnp.asarray(v),))
            for h in (1e-4, 1e-5):
                fp, fm = f(jnp.asarray(h * v)), f(jnp.asarray(-h * v))
                for nm, k in (("logp", 0), ("logpi", 1)):
                    fd = (np.asarray(fp[k]) - np.asarray(fm[k])) / (2 * h); t_ = np.asarray(tan[k])
                    res.setdefault(f"{'inst' if inst else 'seq'}_{nm}", []).append(float(np.abs(fd - t_).max() / max(np.abs(t_).max(), 1e-300)))
    print(json.dumps({k: max(v) for k, v in res.items()}), f"{time.perf_counter() - t0:.0f}s", flush=True)
    F, _ = Mo.fishers(W0, False, B=args.B, log=print)
    print("dense Fisher", f"{time.perf_counter() - t0:.0f}s")


def fd_check(Mo, W0, rng):
    """JVP vs central finite differences: sequence outputs directly; instantaneous outputs with the filter state frozen
    at W0 (the definition of the instantaneous Jacobian)."""
    jax, jnp = Mo.jax, Mo.jnp
    from jax.scipy.special import logsumexp
    _, _, la0 = Mo.f_seq(jnp.asarray(W0)); f0 = jl.jd.normalise(Mo.mask[Mo.x[0]])
    prev = jnp.concatenate([f0[None], la0[:-1]])                                         # alpha_{t-1}
    def inst_fd(W):
        logT = jax.nn.log_softmax(W, -1)
        return jax.vmap(lambda f, act: logsumexp(f[:, None] + logT[act], axis=0))(prev, Mo.a)
    res = {}
    for r in range(3):
        v = rng.standard_normal(Mo.n); v /= np.linalg.norm(v); dv = jnp.asarray((Mo.Q @ v).reshape(W0.shape))
        for inst, ref in ((False, lambda W: Mo.f_seq(W)[1]), (True, inst_fd)):
            t_ = np.asarray(jax.jvp(lambda W: Mo.outputs(W, inst)[1], (jnp.asarray(W0),), (dv,))[1])
            for h in (1e-4, 1e-5):
                fd = (np.asarray(ref(jnp.asarray(W0) + h * dv)) - np.asarray(ref(jnp.asarray(W0) - h * dv))) / (2 * h)
                k = f"{'inst' if inst else 'seq'}_logpi_h={h:g}"
                res[k] = max(res.get(k, 0.), float(np.abs(fd - t_).max() / np.abs(t_).max()))
    return res


def kl_rows(lp_new, lp_old, w=None):
    """mean_t KL(new || old) for row-wise log-probability arrays (masked entries contribute 0)."""
    pn = np.exp(lp_new); d = np.where(pn > 0, pn * (lp_new - lp_old), 0.).sum(-1)
    return float(d.mean())


def stage_fisher(args):
    import jax_landscape_projection as lp_
    t0 = time.perf_counter(); tag = args.tag; run, it = tag.split("_seed=")[0], int(tag.split("it=")[1])
    log = lambda *m: print(f"[{time.perf_counter() - t0:6.0f}s]", *m, flush=True)            # noqa: E731
    Mo = Model(run); jax, jnp = Mo.jax, Mo.jnp; Q = Mo.Q; Cd = gd.ckpt(run, it); W0 = Cd["W"]; rng = np.random.default_rng(0)
    out = OUT / tag; out.mkdir(parents=True, exist_ok=True); R = dict(tag=tag)
    R["fd_check"] = fd_check(Mo, W0, rng); log("fd", R["fd_check"])
    Fs, (p, pi, al) = Mo.fishers(W0, False, B=args.B, log=log); log("sequence Fishers")
    Fi, _ = Mo.fishers(W0, True, B=args.B); log("instantaneous Fishers")
    F = {"obs": Fs["obs"], "alpha": Fs["alpha"], "pi": Fs["pi"], "obs_inst": Fi["obs"], "alpha_inst": Fi["alpha"], "pi_inst": Fi["pi"]}
    FT, occ, T = Mo.F_T(W0, al); F["T"] = FT
    # ---- second-order KL check of the Fisher (independent of the JVP/VJP code path)
    chk = {}
    for r in range(2):
        v = rng.standard_normal(Mo.n); v /= np.linalg.norm(v)
        for h in (1e-2, 3e-3):
            lp1, lpi1, la1 = (np.asarray(o) for o in Mo.f_seq(jnp.asarray(Mo.W_of(W0, h * v))))
            lp0, lpi0, la0 = np.log(p), np.log(pi), np.log(np.maximum(al, 1e-300))
            for nm, a_, b_ in (("obs", lp0, lp1), ("pi", lpi0, lpi1)):
                chk.setdefault(nm, []).append((2 * kl_rows(a_, b_) / h ** 2) / float(v @ F[nm] @ v))
    R["fisher_vs_kl_ratio"] = {k: [float(min(v)), float(max(v))] for k, v in chk.items()}; log("kl check", R["fisher_vs_kl_ratio"])
    # ---- spectra
    ev_ = {}; R["spectra"] = {}
    for k, M in F.items():
        w, V = eig(M); ev_[k] = (w, V if k in ("obs", "alpha", "T") else None)
        R["spectra"][k] = dict(top=w[:5].tolist(), trace=float(w.sum()), eff_rank=eff_rank(w), counts=counts(w), min=float(w[-1]))
    np.savez(out / "spectra.npz", **{k: v[0] for k, v in ev_.items()}); log("spectra")
    # ---- degeneracy accounting (F_T null): unvisited rows vs saturation
    wT, VT = ev_["T"]; occ_rel = occ / occ.max()
    R["degeneracy"] = dict(rows_unvisited={f"occ<{t:g}": int((occ_rel < t).sum()) for t in (1e-12, 1e-8, 1e-4)},
                           FT_null={f"rel<{t:g}": int((wT < t * wT.max()).sum()) for t in (1e-12, 1e-8, 1e-6, 1e-4)},
                           saturated_entries=int((T[occ_rel > 1e-4] < 1e-8).sum()))
    # ---- visibility relative to transition change: whiten by F_T on its range
    keep = wT > args.tT * wT.max(); Wt = VT[:, keep] / np.sqrt(wT[keep])
    A = {k: Wt.T @ F[k] @ Wt for k in ("obs", "alpha", "pi", "obs_inst", "alpha_inst")}
    vis = {}
    for k, M in A.items():
        w = np.linalg.eigvalsh((M + M.T) / 2)[::-1]; vis[k] = w
    R["visibility"] = {k: dict(dims=int(keep.sum()), quantiles=np.quantile(w, [0, .1, .25, .5, .75, .9, 1]).tolist(),
                               below={f"<{t:g}": int((w < t).sum()) for t in (1e-6, 1e-4, 1e-3, 1e-2, 1e-1)}) for k, w in vis.items()}
    np.savez(out / "visibility.npz", **vis)
    # obs-invisible (sequence) subspace, and latent visibility inside it
    wo, Uo = np.linalg.eigh((A["obs"] + A["obs"].T) / 2); hid = {}
    for tau in (1e-4, 1e-3, 1e-2):
        U = Uo[:, wo < tau]; B_ = U.T @ A["alpha"] @ U; wb = np.linalg.eigvalsh((B_ + B_.T) / 2)[::-1] if U.shape[1] else np.zeros(0)
        hid[f"tau={tau:g}"] = dict(obs_invisible_dims=int(U.shape[1]), alpha_visible={f">{t:g}": int((wb > t).sum()) for t in (1e-3, 1e-2, 1e-1, 1)},
                                   alpha_top=wb[:5].tolist())
    R["hidden"] = hid
    tau = 1e-3; U = Uo[:, wo < tau]; B_ = U.T @ A["alpha"] @ U; wb, Yb = np.linalg.eigh((B_ + B_.T) / 2); o = np.argsort(wb)[::-1]
    Hd = Wt @ U @ Yb[:, o[:10]]; Hd /= np.linalg.norm(Hd, axis=0)                           # parameter directions
    log("visibility", R["hidden"])
    # ---- learning signals and selected directions
    C = gd.Ctx(run); W = jnp.asarray(W0); lq = C.teacher_target(run, it)
    gn = Q.T @ np.asarray(C.vg_nll(W)[1]).ravel(); gl = Q.T @ np.asarray(C.vg_lat(W, lq)[1]).ravel()
    gj = gn + gl; upd = Q.T @ np.asarray(ev.jh.adam_update(Cd, ((gn if run == "nll" else gj) @ Q.T).reshape(W0.shape)))
    its = ev.its_of(run); k_ = its.index(it); step = Q.T @ (gd.ckpt(run, its[k_ + 1])["W"] - W0).ravel() if k_ + 1 < len(its) else None
    Pz = np.load(ev.EVO / "pca.npz"); Z = np.load(ev.EVO / "lanczos" / f"{tag}.npz")
    Hn = Q.T @ np.load(jl.LAND / "hessians" / tag / "H_nll_logit.npy") @ Q; Hl = Q.T @ np.load(jl.LAND / "hessians" / tag / "H_latent_logit.npy") @ Q
    Robs, Rlat = Hn - F["obs"], Hl - F["alpha"]
    # independent check of the residuals: HVP of sum c log p with c = stop_grad(p - onehot) equals R_obs
    xs = np.asarray(Mo.x[1:]); c_obs = p - np.eye(Mo.n_sym)[xs]; c_lat = al - np.exp(np.asarray(lq))[1:]
    def rq(fun, v):
        g = lambda z: fun(Mo.outputs(jnp.asarray(W0) + (jnp.asarray(Q) @ z).reshape(W0.shape)))           # noqa: E731
        return float(v @ np.asarray(jax.jvp(jax.grad(g), (jnp.zeros(Mo.n),), (jnp.asarray(v),))[1]))
    rchk = []
    for r in range(2):
        v = rng.standard_normal(Mo.n); v /= np.linalg.norm(v)
        a1 = rq(lambda o: jnp.sum(jnp.asarray(c_obs) * o[0]) / Mo.L, v)
        a2 = rq(lambda o: jnp.sum(jnp.where(jnp.asarray(al) > 0, jnp.asarray(c_lat) * o[2], 0.)) / Mo.L, v)
        rchk.append(dict(R_obs_hvp=a1, R_obs_dense=float(v @ Robs @ v), R_lat_hvp=a2, R_lat_dense=float(v @ Rlat @ v)))
    R["residual_check"] = rchk; log("residual check", rchk)
    dirs = {"g_nll": gn, "g_lat": gl, "g_jepa": gj, "adam": upd}
    if step is not None:
        dirs["step_next"] = step
    for j in range(3):
        dirs[f"joint_pc{j + 1}"] = Pz["equal_joint_P"][:, j]
    dirs["div_pc1"] = Pz["divergence_P"][:, 0]
    for j in range(3):
        dirs[f"H_nll_neg{j + 1}"] = Z["nll_neg_V"][:, j].astype(float); dirs[f"H_jepa_neg{j + 1}"] = Z["jepa_neg_V"][:, j].astype(float)
    for j in range(3):
        dirs[f"Fobs_top{j + 1}"] = ev_["obs"][1][:, j]; dirs[f"Falpha_top{j + 1}"] = ev_["alpha"][1][:, j]
    for j in range(5):
        dirs[f"hidden{j + 1}"] = Hd[:, j]
    for j in range(3):
        v = Wt @ rng.standard_normal(Wt.shape[1]); dirs[f"random_visited{j + 1}"] = v
    Pj = lp_.Proj(); tv0, ex0 = Pj.soft_full(jnp.asarray(W0)); gtv = Q.T @ np.asarray(Pj.soft_full_vg(jnp.asarray(W0))[1]).ravel()
    wP = Pj.w
    Hj = Hn + Hl
    tab = {}
    for nm, v in dirs.items():
        v = np.asarray(v, float); v = v / np.linalg.norm(v)
        dP = np.asarray(jax.jvp(lambda W_: Pj.soft_full(W_)[1]["P"], (jnp.asarray(W0),), (jnp.asarray((Q @ v).reshape(W0.shape)),))[1])
        tab[nm] = {k: float(v @ M @ v) for k, M in F.items()} | dict(
            H_nll=float(v @ Hn @ v), R_obs=float(v @ Robs @ v), H_lat=float(v @ Hl @ v), R_lat=float(v @ Rlat @ v), H_jepa=float(v @ Hj @ v),
            dyn_norm=float(np.sqrt((wP[..., None] * dP ** 2).sum())), dsoftTV=float(gtv @ v),
            obs_band={b: float(((ev_["obs"][1].T @ v) ** 2)[sl].sum()) for b, sl in band_slices(ev_["obs"][0]).items()})
    R["directions"] = tab; log("directions")
    # first-order vs actual for the actual step
    if step is not None:
        Wn = gd.ckpt(run, its[k_ + 1])["W"]; lpn, lpin, lan = (np.asarray(o) for o in Mo.f_seq(jnp.asarray(Wn)))
        tvn = float(Pj.soft_full(jnp.asarray(Wn))[0])
        R["step_first_vs_actual"] = dict(
            obs=dict(predicted=0.5 * float(step @ F["obs"] @ step), actual=kl_rows(np.log(p), lpn)),
            pi=dict(predicted=0.5 * float(step @ F["pi"] @ step), actual=kl_rows(np.log(pi), lpin)),
            alpha=dict(predicted=0.5 * float(step @ F["alpha"] @ step),
                       actual=float(np.where(al > 0, al * (np.log(np.maximum(al, 1e-300)) - np.where(al > 0, lan, 0.)), 0.).sum(-1).mean())),
            softTV=dict(predicted=float(gtv @ step), actual=tvn - float(tv0)), step_norm=float(np.linalg.norm(step)))
    # ---- Hessian split along H_NLL eigen-subspaces
    wn, Vn = np.linalg.eigh(Hn); neg = Vn[:, wn < 0]; o = np.argsort(wn)
    def sub(Vs):
        return {k: float(np.trace(Vs.T @ M @ Vs)) / Vs.shape[1] for k, M in (("F_obs", F["obs"]), ("R_obs", Robs), ("F_alpha", F["alpha"]),
                                                                           ("R_lat", Rlat), ("H_nll", Hn), ("H_lat", Hl))}
    mx = np.abs(wn).max()
    R["hessian_split"] = dict(n_negative=int((wn < 0).sum()), most_negative20=sub(Vn[:, o[:20]]), all_negative=sub(neg),
                              near_null=sub(Vn[:, np.abs(wn) < 1e-8 * mx]) if (np.abs(wn) < 1e-8 * mx).any() else None,
                              n_near_null=int((np.abs(wn) < 1e-8 * mx).sum()),
                              negative_eigs={k: int((np.linalg.eigvalsh(M) < -1e-12 * mx).sum()) for k, M in
                                             (("R_obs", Robs), ("R_lat", Rlat), ("R_obs+R_lat", Robs + Rlat), ("H_jepa", Hj), ("F_obs+F_alpha", F["obs"] + F["alpha"]))})
    # overlap: F_obs null vs near-null / weak H_NLL
    No = ev_["obs"][1][:, ev_["obs"][0] < 1e-8 * ev_["obs"][0].max()]
    ov = {}
    for t in (1e-8, 1e-6, 1e-4):
        Vw = Vn[:, np.abs(wn) < t * mx]
        if Vw.shape[1] and No.shape[1]:
            ov[f"|lam|<{t:g}"] = dict(dims=int(Vw.shape[1]), overlap=float(np.linalg.norm(No.T @ Vw) ** 2 / min(No.shape[1], Vw.shape[1])),
                                      chance=float(max(No.shape[1], Vw.shape[1]) / Mo.n))
    R["Fobs_null_vs_Hnll_weak"] = dict(Fobs_null_dims=int(No.shape[1]), overlaps=ov); log("hessian split", R["hessian_split"])
    # ---- representative perturbations: tangents of T, pi, p, alpha, P_soft along chosen directions (first 300 steps)
    rep = {}
    for nm in ("hidden1", "Fobs_top1", "Falpha_top1", "g_lat", "g_nll"):
        v = np.asarray(dirs[nm], float); v /= np.linalg.norm(v); dW = jnp.asarray((Q @ v).reshape(W0.shape))
        dT = np.asarray(jax.jvp(lambda W_: jnp.exp(jax.nn.log_softmax(W_, -1)), (jnp.asarray(W0),), (dW,))[1])
        _, (dlp, dlpi, dla) = jax.jvp(lambda W_: Mo.outputs(W_, False), (jnp.asarray(W0),), (dW,))
        dP = np.asarray(jax.jvp(lambda W_: Pj.soft_full(W_)[1]["P"], (jnp.asarray(W0),), (dW,))[1])
        rep[nm] = dict(dT=dT, dp=(p * np.asarray(dlp))[:300], dpi=(pi * np.asarray(dlpi))[:300], dalpha=(al * np.asarray(dla))[:300], dP=dP)
    np.savez(out / "perturbations.npz", **{f"{k}|{q}": v for k, d in rep.items() for q, v in d.items()}, p=p[:300], pi=pi[:300], alpha=al[:300],
             x=np.asarray(Mo.x[:301]), a=np.asarray(Mo.a[:300]), T=T, occ=occ, P0=np.asarray(ex0["P"]), clone_obs=Mo.clone_obs)
    np.savez(out / "directions.npz", names=np.array(list(dirs)), V=np.stack([np.asarray(v, float) / np.linalg.norm(v) for v in dirs.values()], 1))
    (out / "summary.json").write_text(json.dumps(R, indent=1)); log("done")


def stage_evolve(args):
    """All checkpoints of one run, matrix-free: Lanczos top spectra of F_obs / F_alpha (sequence), Rayleigh quotients of
    F_obs, F_alpha, F_pi, F_T, H_NLL, H_lat and the residuals along fixed direction sets."""
    t0 = time.perf_counter(); run = args.run; Mo = Model(run); jax, jnp = Mo.jax, Mo.jnp; Q = Mo.Q; Qj = jnp.asarray(Q)
    C = gd.Ctx(run); its_all = ev.its_of(run); Pz = np.load(ev.EVO / "pca.npz")
    its = [i for i in its_all if not args.its or i in args.its]                          # optional checkpoint subset

    @jax.jit
    def fvp(W0, v):
        f = lambda z: Mo.outputs(W0 + (Qj @ z).reshape(W0.shape))                          # noqa: E731
        (lp, lpi, la), jv = jax.linearize(f, jnp.zeros(Mo.n))
        vt = jax.linear_transpose(jv, jnp.zeros(Mo.n))
        dlp, dlpi, dla = jv(v); p, pi, al = jnp.exp(lp), jnp.exp(lpi), jnp.exp(la)
        M = lambda s_, d: s_ * d - s_ * jnp.sum(s_ * d, -1, keepdims=True)                   # noqa: E731
        z = jnp.zeros_like
        return (vt((M(p, dlp), z(dlpi), z(dla)))[0] / Mo.L, vt((z(dlp), z(dlpi), M(al, dla)))[0] / Mo.L,
                vt((z(dlp), M(pi, dlpi), z(dla)))[0] / Mo.L)
    rows = []
    for it in its:
        k = its_all.index(it); Cd = gd.ckpt(run, it); W0 = jnp.asarray(Cd["W"]); lq = C.teacher_target(run, it)
        _, _, la = Mo.f_seq(W0); FT, occ, T = Mo.F_T(Cd["W"], np.exp(np.asarray(la)))
        gn = Q.T @ np.asarray(C.vg_nll(W0)[1]).ravel(); gl = Q.T @ np.asarray(C.vg_lat(W0, lq)[1]).ravel()
        dirs = {"g_nll": gn, "g_lat": gl, "g_jepa": gn + gl,
                "adam": Q.T @ np.asarray(ev.jh.adam_update(Cd, ((gn if run == "nll" else gn + gl) @ Q.T).reshape(Cd["W"].shape)))}
        if k + 1 < len(its_all):
            dirs["step_next"] = Q.T @ (gd.ckpt(run, its_all[k + 1])["W"] - Cd["W"]).ravel()
        for j in range(2):
            dirs[f"joint_pc{j + 1}"] = Pz["equal_joint_P"][:, j]
        dirs["div_pc1"] = Pz["divergence_P"][:, 0]
        fl = ev.EVO / "lanczos" / f"{run}_seed=0_it={it}.npz"
        if fl.exists():                                                                # stored Hessian directions, when computed
            Zl = np.load(fl)
            for j in range(3):
                dirs[f"H_nll_neg{j + 1}"] = Zl["nll_neg_V"][:, j].astype(float); dirs[f"H_jepa_neg{j + 1}"] = Zl["jepa_neg_V"][:, j].astype(float)
            dirs["H_nll_top1"] = Zl["nll_top_V"][:, 0].astype(float)
        q = {}
        for nm, v in dirs.items():
            v = v / np.linalg.norm(v); vj = jnp.asarray(v); fo, fa, fp = (np.asarray(x_) for x_ in fvp(W0, vj))
            vw = jnp.asarray((Q @ v).reshape(Cd["W"].shape))
            hn = float(v @ (Q.T @ np.asarray(C.hvp_nll(W0, vw)).ravel())); hl = float(v @ (Q.T @ np.asarray(C.hvp_lat(W0, lq, vw)).ravel()))
            q[nm] = dict(F_obs=float(v @ fo), F_alpha=float(v @ fa), F_pi=float(v @ fp), F_T=float(v @ FT @ v), H_nll=hn, H_lat=hl,
                         R_obs=hn - float(v @ fo), R_lat=hl - float(v @ fa))
        spec = {}
        for nm, idx in (("obs", 0), ("alpha", 1)):
            th, _, _ = ev.lanczos(lambda V: np.stack([np.asarray(fvp(W0, jnp.asarray(c))[idx]) for c in V.T], 1), Mo.n, args.m, 0)
            spec[nm] = np.sort(th)[::-1][:args.m].tolist()
        wT = np.linalg.eigvalsh(FT)[::-1]
        rows.append(dict(iteration=it, rayleigh=q, spectra=spec, FT_top=wT[:args.m].tolist(), FT_trace=float(wT.sum()),
                         unvisited_rows=int((occ / occ.max() < 1e-8).sum())))
        print(run, it, f"Fobs top {spec['obs'][0]:.2e} Falpha top {spec['alpha'][0]:.2e}", f"{time.perf_counter() - t0:.0f}s", flush=True)
        (OUT / f"evolve_{run}.json").write_text(json.dumps(rows))


def stage_direct(args):
    """Lightweight directional analysis at every checkpoint of one run, one linearisation per checkpoint:
    Gram matrices of the selected directions in the observation / filtered-latent / predictive-latent Fisher metrics
    (sequence and instantaneous), the occupancy-weighted transition metric F_T, and the soft-projected dynamics;
    gradients from the transpose of the same linearisation; actual finite changes along the actual step."""
    import jax_landscape_projection as lp_
    from jax.scipy.special import logsumexp
    t_all = time.perf_counter(); run = args.run; Mo = Model(run); jax, jnp = Mo.jax, Mo.jnp; Q = Mo.Q; Qj = jnp.asarray(Q)
    C = gd.Ctx(run); Pj = lp_.Proj(); its = ev.its_of(run); Pz = np.load(ev.EVO / "pca.npz")
    co, ns, mask, x, a = Mo.clone_obs, Mo.n_sym, Mo.mask, Mo.x, Mo.a

    def both(W):                                        # one scan: sequence and instantaneous outputs
        logT = jax.nn.log_softmax(W, -1); f0 = jl.jd.normalise(mask[x[0]])
        def step(f, inp):
            act, xn = inp
            outs = []
            for fin in (f, jax.lax.stop_gradient(f)):
                lpi = logsumexp(fin[:, None] + logT[act], axis=0)
                lp = jnp.stack([logsumexp(jnp.where(co == o, lpi, -jnp.inf)) for o in range(ns)])
                outs.append((lp, lpi, lpi + mask[xn] - lp[xn]))
            return outs[0][2], outs
        _, outs = jax.lax.scan(step, f0, (a, x[1:]))
        return outs
    def dyn(W):
        tv, ex = Pj._soft(W, frozen=False); return ex["P"], tv
    xs = np.asarray(x[1:]); L = Mo.L; prof = {}
    out = OUT / f"direct_{run}.json"; rows = []
    def M(s_, d):
        return s_ * d - s_ * (s_ * d).sum(-1, keepdims=True)
    def gram(s_, D):                                    # D [B, L, K] tangents of log-probs -> B x B Fisher Gram
        MD = M(s_[None], D); return np.einsum("blk,clk->bc", D, MD) / L
    for k, it in enumerate(its):
        tm = {}; t0 = time.perf_counter()
        Cd = gd.ckpt(run, it); W0 = jnp.asarray(Cd["W"]); lq = C.teacher_target(run, it); q = np.exp(np.asarray(lq))[1:]
        tm["teacher"] = time.perf_counter() - t0; t0 = time.perf_counter()
        f = lambda z: both(W0 + (Qj @ z).reshape(W0.shape))                                   # noqa: E731
        outs, jv = jax.linearize(f, jnp.zeros(Mo.n)); vt = jax.linear_transpose(jv, jnp.zeros(Mo.n))
        (lp, lpi, la), _ = outs; p, pi, al = np.exp(np.asarray(lp)), np.exp(np.asarray(lpi)), np.exp(np.asarray(la))
        tm["linearize"] = time.perf_counter() - t0; t0 = time.perf_counter()
        z_ = lambda o: jnp.zeros_like(o)                                                     # noqa: E731
        zero = jax.tree_util.tree_map(z_, outs)
        c_nll = -np.eye(ns)[xs] / L; c_lat = np.where(q > 0, -q, 0.) / L
        gn = np.asarray(vt([(jnp.asarray(c_nll), zero[0][1], zero[0][2]), zero[1]])[0])
        gl = np.asarray(vt([(zero[0][0], zero[0][1], jnp.asarray(c_lat)), zero[1]])[0])
        tm["gradients(transpose)"] = time.perf_counter() - t0
        if k == 0:                                      # validate against the objective's own autodiff
            gref = Q.T @ np.asarray(C.vg_nll(W0)[1]).ravel(); lref = Q.T @ np.asarray(C.vg_lat(W0, lq)[1]).ravel()
            prof["grad_check"] = dict(nll=float(np.abs(gn - gref).max() / np.abs(gref).max()), lat=float(np.abs(gl - lref).max() / np.abs(lref).max()))
            print("grad check", prof["grad_check"], flush=True)
        gj = gn + gl
        upd = Q.T @ np.asarray(ev.jh.adam_update(Cd, ((gn if run == "nll" else gj) @ Q.T).reshape(Cd["W"].shape)))
        dirs = {"g_nll": gn, "g_lat": gl, "g_jepa": gj, "adam": upd}
        if k + 1 < len(its):
            dirs["step_next"] = Q.T @ (gd.ckpt(run, its[k + 1])["W"] - Cd["W"]).ravel()
        dirs["joint_pc1"], dirs["joint_pc2"], dirs["div_pc1"] = Pz["equal_joint_P"][:, 0], Pz["equal_joint_P"][:, 1], Pz["divergence_P"][:, 0]
        Zl = np.load(ev.EVO / "lanczos" / f"{run}_seed=0_it={it}.npz")
        dirs["H_nll_neg1"] = Zl["nll_neg_V"][:, 0].astype(float); dirs["H_jepa_neg1"] = Zl["jepa_neg_V"][:, 0].astype(float)
        names = list(dirs); V = np.stack([dirs[n_] for n_ in names]); norms = np.linalg.norm(V, axis=1); U = V / norms[:, None]
        t0 = time.perf_counter()
        tan = jax.vmap(jv)(jnp.asarray(U)); (dlp, dlpi, dla), (ilp, ilpi, ila) = [[np.asarray(t_) for t_ in g] for g in tan]
        tm["jvp_batch"] = time.perf_counter() - t0; t0 = time.perf_counter()
        G = dict(obs=gram(p, dlp), pi=gram(pi, dlpi), alpha=gram(al, np.where(al[None] > 0, dla, 0.)),
                 obs_inst=gram(p, ilp), pi_inst=gram(pi, ilpi), alpha_inst=gram(al, np.where(al[None] > 0, ila, 0.)))
        # transition metric: occupancy-weighted Fisher of the rows
        T = np.exp(np.asarray(jax.nn.log_softmax(W0, -1))); f0 = np.exp(np.asarray(jl.jd.normalise(mask[x[0]])))
        prev = np.concatenate([f0[None], al[:-1]]); occ = np.zeros((4, Mo.K)); np.add.at(occ, np.asarray(a), prev); occ /= L
        dW = (U @ Q.T).reshape(len(U), 4, Mo.K, Mo.K); dlT = dW - (T[None] * dW).sum(-1, keepdims=True)
        MT = T[None] * dlT - T[None] * (T[None] * dlT).sum(-1, keepdims=True)
        G["T"] = np.einsum("bakj,cakj,ak->bc", dlT, MT, occ)
        tm["grams"] = time.perf_counter() - t0; t0 = time.perf_counter()
        (P0, tv0), djv = jax.linearize(lambda z: dyn(W0 + (Qj @ z).reshape(W0.shape)), jnp.zeros(Mo.n))
        dP, dtv = (np.asarray(t_) for t_ in jax.vmap(djv)(jnp.asarray(U)))
        G["dyn"] = np.einsum("bas j,cas j,as->bc".replace(" ", ""), dP, dP, Pj.w)
        tm["dynamics"] = time.perf_counter() - t0; t0 = time.perf_counter()
        row = dict(iteration=it, names=names, norms=norms.tolist(), euclid=(U @ U.T).tolist(), grams={g: m.tolist() for g, m in G.items()},
                   dsoftTV=dtv.tolist(), softTV=float(tv0))
        if "step_next" in dirs:                         # actual finite changes along the actual step
            Wn = jnp.asarray(gd.ckpt(run, its[k + 1])["W"]); (nlp, nlpi, nla), _ = jax.jit(both)(Wn)
            nlp, nlpi, nla = np.asarray(nlp), np.asarray(nlpi), np.asarray(nla)
            i = names.index("step_next"); s2 = norms[i] ** 2
            row["step_actual"] = dict(
                kl_obs=kl_rows(np.log(p), nlp), kl_pi=kl_rows(np.log(pi), nlpi),
                kl_alpha=float(np.where(al > 0, al * (np.log(np.maximum(al, 1e-300)) - np.where(al > 0, nla, 0.)), 0.).sum(-1).mean()),
                pred_obs=0.5 * s2 * G["obs"][i][i], pred_pi=0.5 * s2 * G["pi"][i][i], pred_alpha=0.5 * s2 * G["alpha"][i][i],
                dTV_actual=float(Pj.soft_full(Wn)[0]) - float(tv0), dTV_pred=float(norms[i] * dtv[i]),
                nll_actual=float(-(np.take_along_axis(nlp, xs[:, None], 1)).mean() + np.take_along_axis(np.log(p), xs[:, None], 1).mean()),
                nll_pred=float(gn @ dirs["step_next"]))
        tm["actual_step"] = time.perf_counter() - t0; row["timing"] = tm; rows.append(row)
        out.write_text(json.dumps(dict(profile=prof, rows=rows)))
        print(run, it, " ".join(f"{k_}={v:.1f}s" for k_, v in tm.items()), f"total {time.perf_counter() - t_all:.0f}s", flush=True)


class JLand:
    """Jacobian-derived planes (matrix-free) and exact loss / physical-TV surfaces on them, one checkpoint at a time."""

    def __init__(self, run, pen=100.):
        import jax_landscape_projection as lp_
        self.Mo = Mo = Model(run); self.run = run; self.pen = pen
        self.jax, self.jnp = jax, jnp = Mo.jax, Mo.jnp; self.Qj = jnp.asarray(Mo.Q); self.Pj = Pj = lp_.Proj(); self.C = gd.Ctx(run)
        xs = jnp.asarray(np.asarray(Mo.x[1:]))

        def losses(W, q, lq):
            lp, _, la = Mo.outputs(W, False)
            nll = -jnp.take_along_axis(lp, xs[:, None], 1).mean()
            lat = jnp.sum(jnp.where(q > 0, q * (lq - jnp.where(q > 0, la, 0.)), 0.), -1).mean()
            return nll, lat, Pj._soft(W, frozen=False)[0]
        self._grid = jax.jit(jax.vmap(losses, in_axes=(0, None, None)))

    def directions(self, it, v0=None, tol=1e-7):
        from scipy.sparse.linalg import LinearOperator, eigsh
        jax, jnp, Mo, Qj = self.jax, self.jnp, self.Mo, self.Qj; t0 = time.perf_counter(); n = Mo.n; L = Mo.L
        Cd = gd.ckpt(self.run, it); W0 = jnp.asarray(Cd["W"]); lq = np.asarray(self.C.teacher_target(self.run, it))
        Wz = lambda z: W0 + (Qj @ z).reshape(W0.shape)                                   # noqa: E731
        (lp, lpi, la), jv = jax.linearize(lambda z: Mo.outputs(Wz(z), False), jnp.zeros(n)); vt = jax.linear_transpose(jv, jnp.zeros(n))
        p, al = jnp.exp(lp), jnp.exp(la); ok = al > 0; Z = (jnp.zeros_like(lp), jnp.zeros_like(lpi), jnp.zeros_like(la))
        def dyn(z):
            tv, ex = self.Pj._soft(Wz(z), frozen=False); return ex["P"], tv
        (P0, tv0), dj = jax.linearize(dyn, jnp.zeros(n))
        dt = jax.linear_transpose(dj, jnp.zeros(n)); wP = jnp.asarray(self.Pj.w)[..., None]
        M = lambda s_, d: s_ * d - s_ * jnp.sum(s_ * d, -1, keepdims=True)                 # noqa: E731

        @jax.jit
        def op(v, co, ca, cd):                                   # (ca F_alpha + co F_obs + cd F_dyn) v
            dlp, _, dla = jv(v); dP, _ = dj(v)
            r = vt((co * M(p, dlp) / L, Z[1], ca * jnp.where(ok, M(al, jnp.where(ok, dla, 0.)), 0.) / L))[0]
            return r + cd * dt((wP * dP, jnp.zeros(())))[0]
        nmv = [0]

        def top(co, ca, cd, start):
            def mv(v):
                nmv[0] += 1; return np.asarray(op(jnp.asarray(v.ravel()), co, ca, cd))
            w, V = eigsh(LinearOperator((n, n), matvec=mv, dtype=float), k=1, which="LA", tol=tol, v0=start, ncv=40)
            return float(w[0]), V[:, 0]
        st = lambda k: None if v0 is None else v0[k]                                       # noqa: E731
        lo, uo = top(1., 0., 0., st("obs")); la_, ua = top(0., 1., 0., st("alpha")); ld, ud = top(0., 0., 1., st("dyn"))
        c1 = self.pen * la_ / lo; c2 = self.pen * ld / lo
        _, uh = top(-c1, 1., 0., st("lat_hidden")); _, uq = top(-c2, 0., 1., st("dyn_hidden"))
        gn = np.asarray(vt((-jax.nn.one_hot(np.asarray(Mo.x[1:]), Mo.n_sym) / L, Z[1], Z[2]))[0])
        q = np.exp(lq)[1:]; gl = np.asarray(vt((Z[0], Z[1], jnp.asarray(np.where(q > 0, -q, 0.) / L)))[0])
        D = dict(obs=uo, alpha=ua, dyn=ud, lat_hidden=uh, dyn_hidden=uq)
        D["obs"] *= -np.sign(gn @ D["obs"]) or 1.; D["alpha"] *= -np.sign(gl @ D["alpha"]) or 1.
        D["dyn"] *= -np.sign(gn @ D["dyn"]) or 1.; D["lat_hidden"] *= -np.sign(gl @ D["lat_hidden"]) or 1.
        D["dyn_hidden"] *= -np.sign(gl @ D["dyn_hidden"]) or 1.
        qf = {}
        for k, v in D.items():
            qf[k] = dict(obs=float(v @ np.asarray(op(jnp.asarray(v), 1., 0., 0.))), alpha=float(v @ np.asarray(op(jnp.asarray(v), 0., 1., 0.))),
                         dyn=float(v @ np.asarray(op(jnp.asarray(v), 0., 0., 1.))))
        info = dict(lam=dict(obs=lo, alpha=la_, dyn=ld), quad=qf, penalty=dict(lat=c1, dyn=c2), matvecs=nmv[0],
                    seconds=time.perf_counter() - t0)
        return D, info, (W0, q, lq[1:], gn, gl)

    def grid(self, W0, v1, v2, q, lq, radius, res, chunk=16):
        jnp = self.jnp; g = np.linspace(-radius, radius, res); A, B = np.meshgrid(g, g, indexing="ij")
        d1 = np.asarray((self.Mo.Q @ v1).reshape(W0.shape)); d2 = np.asarray((self.Mo.Q @ v2).reshape(W0.shape))
        Ws = np.asarray(W0)[None] + A.ravel()[:, None, None, None] * d1[None] + B.ravel()[:, None, None, None] * d2[None]
        out = [[], [], []]
        for s in range(0, len(Ws), chunk):
            r = self._grid(jnp.asarray(Ws[s:s + chunk]), jnp.asarray(q), jnp.asarray(lq))
            for o, v in zip(out, r):
                o.append(np.asarray(v))
        nll, lat, tv = (np.concatenate(o).reshape(A.shape) for o in out)
        return dict(a=g, nll=nll, lat=lat, jepa=nll + lat, tv=tv)


def stage_jland(args):
    """Per checkpoint: matrix-free top directions of F_obs, F_alpha, F_dyn and of the observation-penalised F_alpha - c F_obs
    (latent-visible, observation-insensitive) and F_dyn - c F_obs; exact NLL / latent KL (teacher fixed at the checkpoint) /
    JEPA / soft-TV surfaces on the planes (obs, lat_hidden) [primary] and (obs, dyn_hidden)."""
    J = JLand(args.run, pen=args.pen); its = ev.its_of(args.run) if not args.its else args.its
    out = OUT / "jland" / args.run; out.mkdir(parents=True, exist_ok=True); prev = None
    for it in its:
        f = out / f"it={it}.npz"
        if f.exists() and not args.force:
            continue
        D, info, (W0, q, lq, gn, gl) = J.directions(it, prev, tol=args.tol); prev = D; t0 = time.perf_counter()
        res = {}
        for pname, (k1, k2) in (("lat", ("obs", "lat_hidden")), ("dyn", ("obs", "dyn_hidden"))):
            v1 = D[k1]; v2 = D[k2] - (D[k2] @ v1) * v1; v2 /= np.linalg.norm(v2)
            info[f"cos_{pname}"] = float(D[k2] @ v1)
            for r in args.radii:
                G = J.grid(W0, v1, v2, q, lq, r, args.res)
                res.update({f"{pname}_r{r:g}_{k}": v for k, v in G.items()})
                res[f"{pname}_r{r:g}_grad_nll"] = np.array([gn @ v1, gn @ v2]); res[f"{pname}_r{r:g}_grad_lat"] = np.array([gl @ v1, gl @ v2])
        info["grid_seconds"] = time.perf_counter() - t0
        np.savez_compressed(f, **res, **{f"dir_{k}": v for k, v in D.items()}, info=json.dumps(info))
        print(args.run, it, f"dirs {info['seconds']:.0f}s ({info['matvecs']} matvecs) grids {info['grid_seconds']:.0f}s",
              {k: {a: f"{b:.2e}" for a, b in v.items()} for k, v in info["quad"].items() if k in ("obs", "lat_hidden", "dyn_hidden")}, flush=True)


def band_slices(w):
    m = w.max(); idx = np.arange(len(w))
    return {"top(>1e-2)": idx[w > 1e-2 * m], "mid(1e-2..1e-5)": idx[(w <= 1e-2 * m) & (w > 1e-5 * m)],
            "weak(1e-5..1e-8)": idx[(w <= 1e-5 * m) & (w > 1e-8 * m)], "null(<1e-8)": idx[w <= 1e-8 * m]}


def main():
    p = argparse.ArgumentParser(); p.add_argument("--stage", required=True); p.add_argument("--tag", default="jepa_seed=0_it=500")
    p.add_argument("--B", type=int, default=96); p.add_argument("--run"); p.add_argument("--tT", type=float, default=1e-10); p.add_argument("--m", type=int, default=40)
    p.add_argument("--pen", type=float, default=100.); p.add_argument("--radii", type=float, nargs="+", default=[3.]); p.add_argument("--res", type=int, default=31)
    p.add_argument("--its", type=int, nargs="*"); p.add_argument("--force", action="store_true"); p.add_argument("--tol", type=float, default=1e-4)
    a = p.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    {"probe": stage_probe, "fisher": stage_fisher, "evolve": stage_evolve, "direct": stage_direct, "jland": stage_jland}[a.stage](a)


if __name__ == "__main__":
    main()
