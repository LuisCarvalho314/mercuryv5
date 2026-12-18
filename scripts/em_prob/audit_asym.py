"""Audit: do the existing exact (patch) EM, the detached MM and the mechanism-study gradient objective optimise the same
asymmetric CSCG objective? Where do parameter-dependent normalisations create signed transition statistics?

All objectives are written ONCE here as dense JAX functions of an UNCONSTRAINED nonnegative tensor T[a, i, j] using
exactly the operations of the audited code (rows normalised only by the caller), so that the "count statistics"
    S_J(T) = -T * dJ/dT          (sum-reduced J; the coefficient of log T in the first-order expansion)
are defined by the code's own polynomial extension off the simplex. On the simplex, S is unique only up to
S + lambda_ai T_ai. (adding -lambda log rowsum terms changes nothing on the simplex); the extension used is the one the
code computes (p_{t+1} = f_t T without renormalisation over j). Tangent-space gradients are representation-free.

Objectives (n transitions, uniform prior on C(x_0), deterministic emissions, natural log, SUM over transitions):
  mech   sum_t KL(q_{t+1} || f_t(T) T[a_t])            jax_deep_cscg.mono_jepa (x n); f differentiated, q fixed
  nll    -sum_t log P(x_{t+1} | x_{<=t})
  lat    mech - nll = sum_t KL(q_{t+1} || f_{t+1})      post-observation latent term alone
  det    sum_t CE(q_{t+1}, f_t(T0) T[a_t])             f frozen at T0 (em_core resp / distillation.replay_terms D)
  smooth -log P(X) + w sum_t KL(qt_{t+1} || q^S_t T)  whole-sequence smoothed student source (patch context, one patch)
  patch  -log P(X) + c sum_t KL(r_t || q^S_t T)        offline_jepa.jepa_patch_statistics, r_t = q^R_t R[a_t]
  causalw -log P(X) + c sum_t CE(q_{t+1}, f_t T)      causal (MM) context with the patch weight c
Decompositions for mech: N+ = sum_t E_q E[C_{0:t+1} | x_{0:t}, z_{t+1}] (clamped prefixes), N- = sum_t E[C_{0:t} | x_{0:t}]
(free prefixes), S_mech = N+ - N- (computed by forward-backward recursions; checked by enumeration).

Stages: small (enumerable CSCG: everything vs brute force and the numpy implementations), ckpt (level-23 checkpoints).
Output: <out>/audit/audit_small.json, audit_ckpt.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "scripts")]
import em_core as ec  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402
from smallcase import rand_T, reference_modules  # noqa: E402

OUT = ROOT / "results/diagnostics/em_prob_space_l23"


class Obj:
    """Dense reference implementation of every audited objective for one sequence."""

    def __init__(self, x, a, co):
        co = np.asarray(co); K = len(co); self.K = K; self.n = len(a)
        e = (co[None, :] == np.arange(co.max() + 1)[:, None]).astype(float)
        self.ex = jnp.asarray(e[np.asarray(x)]); self.a = jnp.asarray(a); self.x = np.asarray(x); self.co = co
        self.pi0 = self.ex[0] / self.ex[0].sum()

        def forward(T):
            def step(f, inp):
                act, en = inp
                p = f @ T[act]                       # predicted latent over ALL clones (pre-observation)
                c = jnp.sum(p * en)                  # P(x_{t+1} | x_{<=t}): conditioning normaliser
                return p * en / c, (f, p, c)         # f_{t+1} = P(z_{t+1} | x_{0:t+1}): post-observation
            f0 = self.pi0 * self.ex[0]; f0 = f0 / f0.sum()
            fN, (fs, ps, cs) = lax.scan(step, f0, (self.a, self.ex[1:]))
            return fs, ps, cs, fN

        def smooth(T):
            fs, ps, cs, fN = forward(T)
            def bstep(b, inp):
                act, en, c = inp
                nb = T[act] @ (en * b) / c
                return nb, b
            bN = jnp.ones(K)
            b0, bn = lax.scan(bstep, bN, (self.a, self.ex[1:], cs), reverse=True)
            fnext = jnp.concatenate([fs[1:], fN[None]])
            betas = jnp.concatenate([b0[None], bn])                      # beta_t, t = 0..n
            alphas = jnp.concatenate([fs, fN[None]])
            qs = alphas * betas; qs = qs / qs.sum(-1, keepdims=True)
            loglik = jnp.log(cs).sum()
            return qs, loglik, fs, ps, cs
        self.forward, self.smooth = jax.jit(forward), jax.jit(smooth)

        def kl(q, p):
            return jnp.sum(jnp.where(q > 0, q * (jnp.log(jnp.where(q > 0, q, 1.)) - jnp.log(jnp.where(q > 0, p, 1.))), 0.))

        def ce(q, p):
            return -jnp.sum(jnp.where(q > 0, q * jnp.log(jnp.where(q > 0, p, 1.)), 0.))

        def mech(T, qn):
            _, ps, _, _ = forward(T); return jax.vmap(kl)(qn, ps).sum()

        def nll(T):
            return -jnp.log(forward(T)[2]).sum()

        def lat(T, qn):
            return mech(T, qn) - nll(T)

        def det(T, qn, fs0):
            ps = jnp.einsum("ti,tij->tj", fs0, T[self.a]); return jax.vmap(ce)(qn, ps).sum()

        def smooth_obj(T, qn, w):                   # target q_{t+1} (teacher smoothed z_{t+1}); student branch from q^S_t
            qs, ll, _, _, _ = smooth(T); pr = jnp.einsum("ti,tij->tj", qs[:-1], T[self.a])
            return -ll + w * jax.vmap(kl)(qn, pr).sum()

        def patch(T, r, c):                          # offline_jepa objective, one patch = the whole sequence
            qs, ll, _, _, _ = smooth(T); pr = jnp.einsum("ti,tij->tj", qs[:-1], T[self.a])
            return -ll + c * jax.vmap(kl)(r, pr).sum()

        def causalw(T, qn, c):
            _, ps, cs, _ = forward(T); return -jnp.log(cs).sum() + c * jax.vmap(ce)(qn, ps).sum()

        self.fns = dict(mech=mech, nll=nll, lat=lat, det=det, smooth=smooth_obj, patch=patch, causalw=causalw)
        self.val = {k: jax.jit(f) for k, f in self.fns.items()}
        self.grad = {k: jax.jit(jax.grad(f)) for k, f in self.fns.items()}

        def teacher_q(R):
            return smooth(R)[0]
        self.teacher_q = jax.jit(teacher_q)

        def targets_patch(R):                        # offline_jepa.teacher_targets: r_t = q^R_t R[a_t]
            qs = smooth(R)[0]; return jnp.einsum("ti,tij->tj", qs[:-1], R[self.a])
        self.targets_patch = jax.jit(targets_patch)

        def npm(T, qn):
            """N+ and N- of mech by recursions (as em_core.resp_exact, split)."""
            fs, ps, cs, _ = forward(T); ratio = jnp.where(qn > 0, qn / jnp.where(ps > 0, ps, 1.), 0.)
            B = T[self.a]
            D = fs[:, :, None] * B * ratio[:, None, :]
            w = jnp.einsum("tij,tj->ti", B, ratio)
            ones = self.ex[:-1]

            def step(carry, inp):
                G, H = carry; blk, wu, cu, one, en = inp
                # G, H are carried on z_{u+1}; pairs at u see G_{u+1}, H_{u+1} restricted by emission of x_{u+1}
                return (wu + blk @ (en * G) / cu, one + blk @ (en * H) / cu), ((en * G) / cu, (en * H) / cu)
            z = jnp.zeros(K)
            _, (Gn, Hn) = lax.scan(step, (z, z), (B, w, cs, ones, self.ex[1:]), reverse=True)
            Np = D + fs[:, :, None] * B * Gn[:, None, :]; Nm = fs[:, :, None] * B * Hn[:, None, :]
            acc = lambda S: jnp.zeros_like(T).at[self.a].add(S)          # noqa: E731
            return acc(Np), acc(Nm), acc(D)
        self.npm = jax.jit(npm)

    def S(self, name, T, *args):
        return -np.asarray(T) * np.asarray(self.grad[name](jnp.asarray(T), *args))


def rownorm(C):
    return C / C.sum(-1, keepdims=True)


def tangent_grad(S, T):
    """Representation-free gradient of J on the simplex in logit coordinates: g_W = rowsum(S) T - S  (= -T dJ/dT projected)."""
    return S.sum(-1, keepdims=True) * T - S


def lam_min(S, T):
    """Smallest per-row lambda >= 0 with S + lambda T >= 0 (extended Baum-Welch-type shift); its max over rows."""
    lam = np.max(np.where(S < 0, -S / np.maximum(T, 1e-300), 0.), -1); return float(lam.max()), int(np.sum(lam > 0))


def random_tangents(T, rng, k):
    out = []
    for _ in range(k):
        g = rng.standard_normal(T.shape); u = np.sqrt(T); g -= np.sum(g * u, -1, keepdims=True) * u; v = 2 * u * g
        out.append(v / np.sqrt(np.sum(v ** 2 / T)))
    return out


def directional_fd(O, name, T, args_, v, eps=1e-5):
    f = lambda t: float(O.val[name](jnp.asarray(t), *args_))                 # noqa: E731
    return (f(T + eps * v) - f(T - eps * v)) / (2 * eps)


def brute_mech(T, qn, x, a, co):
    """Enumeration: J_mech, N+, N- (sum-reduced)."""
    groups = [np.flatnonzero(co == s) for s in range(co.max() + 1)]; K = len(co); n = len(a)
    J = 0.; Np = np.zeros_like(T); Nm = np.zeros_like(T)
    for t in range(n):
        pre = list(itertools.product(*[groups[s] for s in x[:t + 1]]))
        w = np.array([np.prod([T[a[u], z[u], z[u + 1]] for u in range(t)]) / len(groups[x[0]]) for z in pre])
        Px = w.sum(); post = w / Px
        p = np.zeros(K)
        for z, wz in zip(pre, post):
            p += wz * T[a[t], z[-1]]
        m = qn[t] > 0; J += float(np.sum(qn[t][m] * np.log(qn[t][m] / p[m])))
        for z, wz in zip(pre, post):                                          # free prefix counts
            for u in range(t):
                Nm[a[u], z[u], z[u + 1]] += wz
            for j in range(K):                                                # clamped: weight q_j P(z|x, z_{t+1}=j)
                if qn[t][j] > 0:
                    wj = qn[t][j] * wz * T[a[t], z[-1], j] / p[j]
                    for u in range(t):
                        Np[a[u], z[u], z[u + 1]] += wj
                    Np[a[t], z[-1], j] += wj
    return J, Np, Nm


# ================================================================================================== small
def stage_small(out):
    oj, ds = reference_modules(); res = {}
    rng = np.random.default_rng(7); co = np.repeat(np.arange(3), [2, 3, 2]); K = len(co)
    x = rng.integers(0, 3, 8); a = rng.integers(0, 4, 7); n = len(a); groups = ds.clone_groups(np.bincount(co))
    O = Obj(x, a, co); E = ec.EM(ec.layout(x, a, co))
    cases = []
    for trial in range(4):
        T = rand_T(rng, K, [1.0, 0.3, 0.1, 2.0][trial]); R = rand_T(rng, K, 0.5)
        qn = np.asarray(O.teacher_q(jnp.asarray(R)))[1:]
        r = dict(trial=trial)
        # mechanism objective: dense audit implementation vs em_core vs enumeration
        J = float(O.val["mech"](jnp.asarray(T), jnp.asarray(qn))); Jb, Npb, Nmb = brute_mech(T, qn, x, a, co)
        I = E.infer(jnp.asarray(T)); kl, nl = E.kl_terms(I, E.infer(jnp.asarray(R))["q_next"])
        r.update(J_mech=J, J_mech_enum_err=abs(J - Jb), J_mech_emcore_err=abs(J - float(kl.sum())))
        Np, Nm, Dd = (np.asarray(z) for z in O.npm(jnp.asarray(T), jnp.asarray(qn)))
        S_auto = O.S("mech", T, jnp.asarray(qn)); S_core = np.asarray(E.scatter(E.resp_exact(I, E.infer(jnp.asarray(R))["q_next"])))
        r.update(Nplus_enum_err=float(np.abs(Np - Npb).max()), Nminus_enum_err=float(np.abs(Nm - Nmb).max()),
                 S_autodiff_vs_Nplus_minus=float(np.abs(S_auto - (Np - Nm)).max()), S_emcore_vs_autodiff=float(np.abs(S_core - S_auto).max()),
                 min_Nplus=float(Np.min()), min_Nminus=float(Nm.min()), min_S=float(S_auto.min()),
                 mass_Nplus=float(Np.sum()), mass_Nminus=float(Nm.sum()), mass_expected=(n * (n + 1) / 2, n * (n - 1) / 2))
        # predictions and conditional clone distributions vs replay_terms / CarriedFilter
        filt = ds.CarriedFilter(np.bincount(co)); bel = []
        for t in range(len(x)):
            pr, b, _ = filt.step(T, int(x[t]), int(a[t - 1]) if t else None); bel.append(b)
        fs, ps, cs, _ = (np.asarray(z) for z in O.forward(jnp.asarray(T)))
        r["filter_vs_CarriedFilter"] = float(np.abs(fs - np.asarray(bel[:-1])).max())
        pred, _, obs, D_np, _ = ds.replay_terms(T, bel[:-1], a, [groups[int(v)] for v in x[1:]], list(qn))
        r["prediction_obs_vs_replay"] = abs(float(-np.log(cs).mean()) - obs); r["mech_vs_replay_mean_kl"] = abs(J / n - pred)
        S_det = O.S("det", T, jnp.asarray(qn), jnp.asarray(fs))
        r["S_det_vs_replay_D"] = float(np.abs(S_det - D_np * n).max()); r["S_det_vs_Dterm"] = float(np.abs(S_det - Dd).max())
        # gradients: representation-free, against finite differences along random valid tangents
        vs = random_tangents(T, rng, 3)
        fd = [directional_fd(O, "mech", T, (jnp.asarray(qn),), v) for v in vs]
        an = [float(-np.sum(S_auto * v / T)) for v in vs]; dn = [float(-np.sum(S_det * v / T)) for v in vs]
        r["fd_vs_S_mech_max_abs"] = float(np.max(np.abs(np.array(fd) - an))); r["fd_vs_S_mech_max_rel"] = float(np.max(np.abs(np.array(fd) - an) / np.maximum(np.abs(fd), 1e-12))); r["fd_vs_S_det_max_abs"] = float(np.max(np.abs(np.array(fd) - dn)))
        # patch EM (offline_jepa) vs the same objective written here; lambda = 1, one patch = whole sequence
        targ = oj.teacher_targets(R, groups, x, a); c = 1.0 / n
        Cp, vals = oj.jepa_patch_statistics(T, groups, x, a, targ, c)
        Lp = float(O.val["patch"](jnp.asarray(T), jnp.asarray(targ), c))
        S_patch = O.S("patch", T, jnp.asarray(targ), c)
        r.update(patch_objective_err=abs(Lp + np.log(K / np.sum(co == x[0])) - vals["loss"]),  # offline_jepa includes log P(z_0 in C(x_0)) = log(|C(x_0)|/K)
                  patch_counts_vs_S_patch=float(np.abs(Cp - S_patch).max()),
                 patch_min_count=float(Cp.min()), targets_patch_vs_code=float(np.abs(np.asarray(O.targets_patch(jnp.asarray(R))) - targ).max()))
        Tn = rownorm(Cp + 1e-300)
        r["patch_em_decrease"] = Lp - float(O.val["patch"](jnp.asarray(Tn), jnp.asarray(targ), c))
        # ablations: signed statistics of every variant
        ab = {}
        for name, args_ in dict(mech=(jnp.asarray(qn),), lat=(jnp.asarray(qn),), det=(jnp.asarray(qn), jnp.asarray(fs)),
                                smooth_w1=(jnp.asarray(qn), 1.0), smooth_w1n=(jnp.asarray(qn), 1.0 / n),
                                patch=(jnp.asarray(targ), c), causal_c1n=(jnp.asarray(qn), 1.0 / n), nll=()).items():
            base = name.split("_")[0] if name not in ("causal_c1n",) else "causalw"
            Sx = O.S(base, T, *args_)
            ab[name] = dict(min_S=float(Sx.min()), n_negative=int(np.sum(Sx < -1e-12)), mass=float(Sx.sum()))
        r["ablations"] = ab
        cases.append(r); print(json.dumps({k: v for k, v in r.items() if k != "ablations"}), flush=True); print("   ablations", ab, flush=True)
    res["cases"] = cases
    (out / "audit_small.json").write_text(json.dumps(res, indent=1, default=float))


# ================================================================================================== checkpoints
def softmax(W):
    e = np.exp(W - W.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)


def stage_ckpt(out, which):
    import jax_deep_cscg as jd
    P = np.load(OUT / "problem_seed=0.npz"); rows = []
    MECH = ROOT / "results/diagnostics/jepa_mechanism_l23"
    sets = []
    if which in ("adam", "all"):
        Pm = dict(np.load(MECH / "problems" / "jepa_seed=0.npz"))
        for it in (0, 50, 250, 500, 750, 1500, 5000):
            z = np.load(MECH / "runs" / "jepa" / "seed=0" / f"iteration={it}.npz")
            sets.append(("adam_hl040", it, softmax(z["W"]), np.asarray(z["teacher"]), 5000, z["W"], Pm))
    if which in ("em", "all"):
        d = OUT / "runs" / "hl080"; its = sorted(int(f.stem.split("=")[1]) for f in d.glob("iteration=*.npz"))
        for it in [i for i in (0, 50, 250, 500, 750, 1500, 5000, 10000, 20000) if i in its]:
            z = np.load(d / f"iteration={it}.npz"); sets.append(("em_hl080", it, z["T"], z["R"], len(P["x"]), None, None))
    objs = {}
    for name, it, T, R, n_obs, W, Pm in sets:
        t0 = time.perf_counter()
        if n_obs not in objs:
            objs[n_obs] = (Obj(P["x"][:n_obs], P["a"][:n_obs - 1], P["clone_obs"]), ec.EM(ec.layout(P["x"][:n_obs], P["a"][:n_obs - 1], P["clone_obs"])))
        O, E = objs[n_obs]; n = O.n; Tj = jnp.asarray(T)
        qn = O.teacher_q(jnp.asarray(R))[1:]
        J = float(O.val["mech"](Tj, qn)); NLL = float(O.val["nll"](Tj))
        Np, Nm, Dd = (np.asarray(z) for z in O.npm(Tj, qn)); S = O.S("mech", T, qn)
        fs = O.forward(Tj)[0]; S_det = O.S("det", T, qn, fs)
        r = dict(arm=name, iteration=it, transitions=n, J_mech_per_transition=J / n, nll_per_transition=NLL / n,
                 latent_per_transition=(J - NLL) / n, S_vs_Nplus_minus=float(np.abs(S - (Np - Nm)).max()),
                 S_det_vs_D=float(np.abs(S_det - Dd).max()),
                 min_Nplus=float(Np.min()), min_Nminus=float(Nm.min()), min_S=float(S.min()), n_negative_S=int(np.sum(S < -1e-9)),
                 negative_mass_S=float(-S[S < 0].sum()), mass_Nplus=float(Np.sum()), mass_Nminus=float(Nm.sum()),
                 min_D=float(Dd.min()))
        r["lambda_min_max"], r["rows_needing_shift"] = lam_min(S, T)
        if W is not None:                                                     # the mechanism code itself
            loss = jd.mono_jepa(Pm); val, g = jax.value_and_grad(lambda w: loss({"W": w}, jnp.log(jnp.asarray(R)))[0])(jnp.asarray(W))
            gS = tangent_grad(S, T) / n
            r.update(J_vs_mechanism_code=abs(float(val) - J / n), grad_vs_mechanism_code=float(np.abs(np.asarray(g) - gS).max()),
                     grad_norm=float(np.linalg.norm(np.asarray(g))))
        g_full, g_det = tangent_grad(S, T), tangent_grad(S_det, T)
        r["cos_full_detached_logit"] = float(np.sum(g_full * g_det) / np.linalg.norm(g_full) / np.linalg.norm(g_det))
        r["detached_over_full_norm"] = float(np.linalg.norm(g_det) / np.linalg.norm(g_full))
        rng = np.random.default_rng(it); vs = random_tangents(T, rng, 2)
        fd = [directional_fd(O, "mech", T, (qn,), v, eps=1e-6) for v in vs]
        r["fd_vs_S_rel"] = float(max(abs(f_ - float(-np.sum(S * v / T))) / max(abs(f_), 1e-12) for f_, v in zip(fd, vs)))
        r["fd_vs_detached_rel"] = float(max(abs(f_ - float(-np.sum(S_det * v / T))) / max(abs(f_), 1e-12) for f_, v in zip(fd, vs)))
        # one update of each kind from the same T (pseudocount 0.002), evaluated on the frozen-teacher objectives
        kap = 0.002; upd = dict(baum_welch=rownorm(np.asarray(E.counts_nll(Tj)) + kap), detached_mm=rownorm(Dd + kap))
        if S.min() + kap > 0:
            upd["exact_S"] = rownorm(S + kap)
        lam, _ = lam_min(S, T); upd["shifted_S"] = rownorm(S + (lam + 1e-9) * T + kap)
        r["updates"] = {}
        for k, Tn in upd.items():
            Tn_ = jnp.asarray(Tn)
            r["updates"][k] = dict(dJ_mech_per_transition=(float(O.val["mech"](Tn_, qn)) - J) / n,
                                   dJ_det_per_transition=(float(O.val["det"](Tn_, qn, fs)) - float(O.val["det"](Tj, qn, fs))) / n,
                                   dNLL_per_transition=(float(O.val["nll"](Tn_)) - NLL) / n)
        # ablations: sign of statistics per variant (patch targets r_t = q^R_t R[a_t])
        targ = O.targets_patch(jnp.asarray(R)); ab = {}
        for vname, base, args_ in (("lat", "lat", (qn,)), ("smooth_w1", "smooth", (qn, 1.0)), ("smooth_w1n", "smooth", (qn, 1.0 / n)),
                                   ("patch_lambda1", "patch", (targ, 1.0 / n)), ("causal_c1n", "causalw", (qn, 1.0 / n))):
            Sx = O.S(base, T, *args_); ab[vname] = dict(min_S=float(Sx.min()), n_negative=int(np.sum(Sx < -1e-9)),
                                                        negative_mass=float(-Sx[Sx < 0].sum()))
        r["ablations"] = ab; r["seconds"] = time.perf_counter() - t0
        rows.append(r)
        print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items() if k not in ("ablations", "updates")}), flush=True)
        print("   updates", {k: {q: round(x_, 6) for q, x_ in v.items()} for k, v in r["updates"].items()}, flush=True)
        print("   ablations", ab, flush=True)
        (out / f"audit_ckpt_{which}.json").write_text(json.dumps(rows, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["small", "ckpt"], required=True)
    ap.add_argument("--which", default="all"); args = ap.parse_args()
    out = OUT / "audit"; out.mkdir(parents=True, exist_ok=True)
    stage_small(out) if args.stage == "small" else stage_ckpt(out, args.which)


if __name__ == "__main__":
    main()
