"""Analyses C (matched counterfactual EM updates) and D (directional Fisher / missing information) at one checkpoint.

Counterfactual updates, each ONE EM iteration from the SAME student T, teacher held fixed, never chained:
  nll     T' = rowNorm(Cbar(T) + kappa)                         (Baum-Welch)
  ema     T' = rowNorm(D(T; R_saved) + kappa)                   (the checkpoint's saved EMA teacher)
  imm     T' = rowNorm(D(T; T) + kappa)                         (identically == nll: D(T;T) = xi(T); verified)
  oracle  T' = rowNorm(D(T; R_oracle aligned) + kappa)          (oracle tensor relabelled into the student's clone ids
          by one within-symbol Hungarian assignment on the student / oracle smoothed-posterior co-occurrence; the
          alignment confidence = matched co-occurrence mass per node is reported; 1 means a perfect correspondence)
Displacements v = T' - T; corrections v_corr = v_ssl - v_nll (operational difference, NOT an additive decomposition).
Magnitude matching: T + s v (0 < s <= 1, valid by convexity) with s chosen by bisection so that the uniform
Fisher-Rao distance equals d* = the smallest FR distance among the compared updates.

Directional quantities (exact, JAX forward-mode derivatives through full-sequence forward-backward; nats). For a
tangent v (rows sum to zero) at interior T, linear perturbation T + eps v:
  S_v(Z)  = sum_aij C_aij(Z) v_aij / T_aij      complete-data directional score
  M(v)    = Var_{Z | D, T}[S_v]  = d/deps sum Cbar(T + eps v) v / T        (missing information; trajectory posterior
            Fisher information: KL(q_T || q_{T+eps v}) = eps^2 M / 2 + O(eps^3))
  Cc(v)   = sum Cbar v^2 / T^2                  conditional complete-data information
  Iobs(v) = Cc - M  = -d^2/deps^2 log p_{T+eps v}(D)  (Louis; checked against the direct second derivative)
  Mmarg   = mean_t sum_i (dq_t,i)^2 / q_t,i     (node-marginal Fisher, per node; KL_marg ~ eps^2 Mmarg / 2)
  Mpair   = mean_t sum_ij (dxi_t,ij)^2 / xi_t,ij (pair-marginal Fisher, per transition)
  slopes  d/deps of training NLL (per transition), held-out NLL (bits / transition), soft TV, canonical TV (frozen
          alignment, exact almost everywhere)
Directions are scaled to unit uniform Fisher norm ||v||_F^2 = sum v^2 / T = 1 (so M is "posterior Fisher information
per unit reference-metric displacement"); the occupancy-weighted norm of the same unit direction is also reported.
Random directions (reproducible, rng seed fixed per checkpoint): per row w = g - (g . sqrt(T_row)) sqrt(T_row),
g ~ N(0, I); v_row = 2 sqrt(T_row) w (an isotropic Gaussian in the Fisher metric's tangent space; family "iso"); family
"occ" additionally scales row (a, i) by sqrt(occupancy weight) before normalisation (directions concentrated on
visited rows).
Finite-scale check (subset of directions): eps in Fisher-norm units {0.3, 0.1, 0.03, 0.01}, both signs when valid
(feasible iff T + eps v >= 0 entrywise; recorded); estimates 2 KL(q_T || q_{T +- eps v}) / eps^2 and their mean.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "scripts")]
import em_core as ec  # noqa: E402
import prob_core as pc  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

OUT = ROOT / "results/diagnostics/em_prob_space_l23"


# ---------------------------------------------------------------------------------------------- directions
def random_tangent(T, rng, w=None):
    T = np.asarray(T); u = np.sqrt(T); g = rng.standard_normal(T.shape)
    g = g - np.sum(g * u, -1, keepdims=True) * u
    v = 2 * u * g
    if w is not None:
        v = v * np.sqrt(w)[..., None]
    return v


def unit(v, T):
    n = pc.fisher_norm(v, T); return v / n if n > 0 else v


def feasible_eps(T, v):
    """Largest eps with T + eps v >= 0 (inf if v >= 0 everywhere)."""
    neg = v < 0
    return float(np.min(T[neg] / -v[neg])) if np.any(neg) else np.inf


def match_scale(T, v, d):
    """s in (0, 1] with FR(T, T + s v) = d (bisection; FR is increasing along the chord for these steps)."""
    if pc.fisher_rao(T, T + v) <= d:
        return 1.0
    lo, hi = 0., 1.
    for _ in range(60):
        mid = (lo + hi) / 2
        if pc.fisher_rao(T, T + mid * v) < d:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------------------------------------------------------------------------------------------- exact derivatives
class Directional:
    def __init__(self, E: ec.EM, walks=None, proj=None):
        self.E = E; L = E.L; n = E.n; self.walks = walks or []; self.proj = proj

        def stats(T):
            I = E.infer(T); xi = E.resp(I, I["q_next"])
            return E.scatter(xi), I["q_next"], I["q0"], xi, I["logc"].sum()
        self._stats = jax.jit(stats)

        def jv(T, v):
            return jax.jvp(stats, (T,), (v,))
        self._jvp = jax.jit(jv)

        def ll_curv(T, v):
            f = lambda e: E.infer(T + e * v)["logc"].sum()                # noqa: E731
            return jax.jacfwd(jax.jacfwd(f))(0.)
        self._ll_curv = jax.jit(ll_curv)

        if self.walks:
            def hl(T):
                return sum(Ew.infer(T)["logc"].sum() for Ew in self.walks), sum(Ew.n for Ew in self.walks)
            self._hl_jvp = jax.jit(lambda T, v: jax.jvp(lambda t: hl(t)[0], (T,), (v,))[1])
            self._hl_n = sum(Ew.n for Ew in self.walks)

    def base(self, T):
        T = jnp.asarray(T); C, qn, q0, xi, ll = self._stats(T)
        self.T = np.asarray(T); self.C = np.asarray(C); self.qn = np.asarray(qn); self.q0 = np.asarray(q0)
        self.xi = np.asarray(xi); self.ll = float(ll); self.Tj = T
        if self.proj is not None:
            W = np.log(np.maximum(self.T, 1e-300)); P = self.proj
            _, self.g_soft = P.soft_full_vg(P.jnp.asarray(W)); self.g_soft = np.asarray(self.g_soft)
            Mc, Om, _ = P.hard_objects(W, "canonical")
            _, gc = P.hard_vg(P.jnp.asarray(W), P.jnp.asarray(Mc), P.jnp.asarray(Om)); self.g_canon = np.asarray(gc)
        return self

    def quantities(self, v, curvature_check=False):
        """Exact directional quantities of tangent v at the base T (v need not be unit)."""
        T, n = self.T, self.E.n
        (C, qn, q0, xi, ll), (dC, dqn, dq0, dxi, dll) = self._jvp(self.Tj, jnp.asarray(v))
        dC, dqn, dq0, dxi = (np.asarray(z) for z in (dC, dqn, dq0, dxi))
        pos = T > 0; r = np.where(pos, v / np.where(pos, T, 1.), 0.)
        M = float(np.sum(dC * r)); Cc = float(np.sum(self.C * r ** 2))

        def fisher(q, dq):
            m = q > 1e-300; return float(np.sum(np.where(m, dq ** 2 / np.where(m, q, 1.), 0.)))
        Mmarg = (fisher(self.q0, dq0) + fisher(self.qn, dqn)) / (n + 1); Mpair = fisher(self.xi, dxi) / n
        out = dict(M=M, M_per_transition=M / n, Cc=Cc, Iobs_louis=Cc - M, Mmarg=Mmarg, Mpair=Mpair,
                   slope_train_nll=-float(dll) / n, fisher_norm=pc.fisher_norm(v, T),
                   fisher_norm_occ=pc.fisher_norm(v, T, pc.occupancy_weights_from(self.C)))
        if curvature_check:
            out["Iobs_direct"] = -float(self._ll_curv(self.Tj, jnp.asarray(v)))
        if self.walks:
            out["slope_heldout_nll_bits"] = -float(self._hl_jvp(self.Tj, jnp.asarray(v))) / self._hl_n / np.log(2)
        if self.proj is not None:
            dW = r
            out["slope_soft_tv"] = float(np.sum(self.g_soft * dW)); out["slope_canonical_tv"] = float(np.sum(self.g_canon * dW))
        return out


def _occ_from_counts(C):
    o = np.asarray(C).sum(-1); return o.size * o / o.sum()


pc.occupancy_weights_from = _occ_from_counts


# ---------------------------------------------------------------------------------------------- oracle alignment
def full_marginals(Lx, q0, qn):
    K = Lx.n_states; n = len(qn); Q = np.zeros((n + 1, K))
    Q[0, Lx.src[0][Lx.vsrc[0]]] = q0[Lx.vsrc[0]]
    rows = np.repeat(np.arange(1, n + 1), Lx.M); np.add.at(Q, (rows, Lx.dst.ravel()), (qn * Lx.vdst).ravel())
    return Q


def align_oracle(E, T, R_or, clone_obs):
    from scipy.optimize import linear_sum_assignment
    I = E.infer(jnp.asarray(T)); IO = E.infer(jnp.asarray(R_or))
    QS = full_marginals(E.L, np.asarray(I["q0"]), np.asarray(I["q_next"])); QO = full_marginals(E.L, np.asarray(IO["q0"]), np.asarray(IO["q_next"]))
    Mx = QS.T @ QO; sigma = np.full(len(clone_obs), -1)
    for s in np.unique(clone_obs):
        cs = np.flatnonzero(clone_obs == s); r, c = linear_sum_assignment(-Mx[np.ix_(cs, cs)]); sigma[cs[r]] = cs[c]
    conf = float(Mx[np.arange(len(sigma)), sigma].sum() / len(QS))
    return np.asarray(R_or)[:, sigma][:, :, sigma], sigma, conf


# ---------------------------------------------------------------------------------------------- one checkpoint
def em_update(E, T, q_target=None):
    T = jnp.asarray(T); I = E.infer(T)
    C = E.scatter(E.resp(I, I["q_next"] if q_target is None else q_target))
    return np.asarray(E.m_step(C)), np.asarray(C), I


def row_stats(C, kappa):
    rs = C.sum(-1); K = C.shape[-1]
    return dict(row_mass_min=float(rs.min()), row_mass_median=float(np.median(rs)),
                rows_pseudocount_dominated=int(np.sum(rs < kappa * K)), rows_below_1=int(np.sum(rs < 1)),
                pseudocount_total=float(kappa * C.size), count_total=float(C.sum()))


def analyse(E, D, Mt, T, R, R_oracle, clone_obs, rng, n_random=32, kappa=0.002, finite=True, save_npz=None):
    res = dict(); base = pc.Post(E, T); D.base(T); m0 = Mt.all(T) if Mt else {}
    res["base"] = dict(train_nll=-base.loglik / E.n, **{k: v for k, v in m0.items() if k != "eff_clones_per_symbol"})
    upd, store = {}, {}
    Tn, Cn, I = em_update(E, T); upd["nll"] = (Tn, Cn)
    if R is not None:
        qR = E.infer(jnp.asarray(R))["q_next"]; upd["ema"] = em_update(E, T, qR)[:2]
        store["teacher_q_next"] = np.asarray(qR, np.float32)
    Ti, Ci, _ = em_update(E, T, I["q_next"]); res["imm_identity_max_abs"] = float(np.abs(Ti - Tn).max())
    if R_oracle is not None:
        Ra, sigma, conf = align_oracle(E, T, R_oracle, clone_obs)
        qO = E.infer(jnp.asarray(Ra))["q_next"]; upd["oracle"] = em_update(E, T, qO)[:2]
        res["oracle_alignment"] = dict(sigma=sigma.tolist(), confidence=conf, identity_fraction=float(np.mean(sigma == np.arange(len(sigma)))))
        store["oracle_q_next"] = np.asarray(qO, np.float32)
    store["student_q_next"] = np.asarray(I["q_next"], np.float32)
    res["updates"] = {}
    for k, (T2, C2) in upd.items():
        P2 = pc.Post(E, T2); r = pc.summary(base, P2)
        r.update(row_stats(C2, kappa)); r["fisher_norm"] = pc.fisher_norm(T2 - T, T)
        if Mt:
            m2 = Mt.all(T2); r["metric_change"] = {q: m2[q] - m0[q] for q in m0 if q != "eff_clones_per_symbol" and m2.get(q) is not None}
        res["updates"][k] = r; store[f"T_{k}"] = T2; store[f"C_{k}"] = C2
    d_star = min(r["fr_uniform"] for r in res["updates"].values())
    res["matched"] = dict(d_star=d_star)
    for k, (T2, _) in upd.items():
        s = match_scale(T, T2 - T, d_star); Tm = T + s * (T2 - T); Pm = pc.Post(E, Tm); r = pc.summary(base, Pm); r["scale"] = s
        if Mt:
            mm = Mt.all(Tm); r["metric_change"] = {q: mm[q] - m0[q] for q in m0 if q != "eff_clones_per_symbol" and mm.get(q) is not None}
        res["matched"][k] = r
    # ------------------------------------------------------------------ directions
    dirs = {f"v_{k}": T2 - T for k, (T2, _) in upd.items()}
    for k in ("ema", "oracle"):
        if k in upd:
            dirs[f"corr_{k}"] = upd[k][0] - upd["nll"][0]
    res["corr_imm_fisher_norm"] = pc.fisher_norm(Ti - Tn, T)
    w = _occ_from_counts(D.C)
    for j in range(n_random):
        dirs[f"rand_iso_{j}"] = random_tangent(T, rng)
    for j in range(n_random):
        dirs[f"rand_occ_{j}"] = random_tangent(T, rng, w)
    res["directions"] = {}
    for k, v in dirs.items():
        raw_norm, raw_occ = pc.fisher_norm(v, T), pc.fisher_norm(v, T, w)
        q = D.quantities(unit(v, T), curvature_check=not k.startswith("rand") or k.endswith("_0"))
        q.update(raw_fisher_norm=raw_norm, raw_fisher_norm_occ=raw_occ); res["directions"][k] = q
    # cosines between learning directions in the Fisher metric
    def fcos(u, v):
        r = np.where(T > 0, u * v / np.where(T > 0, T, 1.), 0.).sum(); return float(r / pc.fisher_norm(u, T) / pc.fisher_norm(v, T))
    names = [k for k in dirs if not k.startswith("rand")]
    res["fisher_cosines"] = {f"{a}|{b}": fcos(dirs[a], dirs[b]) for i, a in enumerate(names) for b in names[i + 1:]}
    if finite:
        res["finite"] = {}
        for k in [k for k in names] + ["rand_iso_0", "rand_iso_1", "rand_occ_0", "rand_occ_1"]:
            u = unit(dirs[k], T); rows = []
            for eps in (0.3, 0.1, 0.03, 0.01):
                r = dict(eps=eps, feasible_plus=bool(eps <= feasible_eps(T, u)), feasible_minus=bool(eps <= feasible_eps(T, -u)))
                for sgn, ok in ((1, r["feasible_plus"]), (-1, r["feasible_minus"])):
                    if ok:
                        Tp = T + sgn * eps * u; kl = pc.trajectory_kl(base, pc.Post(E, Tp))
                        r["plus" if sgn > 0 else "minus"] = 2 * kl / eps ** 2; r["fr_realised_" + ("plus" if sgn > 0 else "minus")] = pc.fisher_rao(T, Tp)
                if "plus" in r and "minus" in r:
                    r["symmetric"] = (r["plus"] + r["minus"]) / 2
                rows.append(r)
            res["finite"][k] = dict(exact_M=res["directions"][k]["M"], sweep=rows)
    if save_npz:
        np.savez_compressed(save_npz, T=T, R=R if R is not None else np.zeros(0), **store)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="em"); ap.add_argument("--arm", required=True)
    ap.add_argument("--iterations", default="0,50,100,250,500,1500,5000,20000"); ap.add_argument("--random", type=int, default=32)
    args = ap.parse_args()
    import evolution as evo
    import metrics as mt
    P = np.load(OUT / "problem_seed=0.npz"); n_obs = len(P["x"]) if args.source in ("em", "grad") else 5000
    x, a, pos = P["x"][:n_obs], P["a"][:n_obs - 1], P["pos"][:n_obs]
    E = ec.EM(ec.layout(x, a, P["clone_obs"])); Mt = mt.Metrics(P["clone_obs"], x, a, pos, P["sym_of_pos"])
    D = Directional(E, walks=Mt.walks, proj=Mt.proj)
    R_or = ec.oracle_tensor(P["T_true"], P["pi"])
    d = OUT / "counterfactual" / f"{args.source}_{args.arm}"; d.mkdir(parents=True, exist_ok=True)
    have = set(evo.iterations(args.source, args.arm))
    for it in [int(s) for s in args.iterations.split(",")]:
        f = d / f"iteration={it}.json"
        if f.exists() or it not in have:
            continue
        t0 = time.perf_counter(); T, R = evo.load(args.source, args.arm, it)
        if (args.source in ("em", "grad") and args.arm == "nll") or args.arm == "oracle":
            R = None                                  # NLL arm has no training teacher; oracle arm's teacher is the oracle
        res = analyse(E, D, Mt, T, R, R_or, P["clone_obs"], np.random.default_rng([0, it]), n_random=args.random,
                      save_npz=d / f"iteration={it}_tensors.npz")
        res.update(source=args.source, arm=args.arm, iteration=it, seconds=time.perf_counter() - t0, transitions=E.n)
        f.write_text(json.dumps(res, default=float))
        u = res["updates"]
        print(f"{args.source}/{args.arm} it {it}: " + " | ".join(
            f"{k}: KL {u[k]['traj_kl_ab_per_transition']:.3g}/tr FR {u[k]['fr_uniform']:.3g}" for k in u)
            + " || matched d*=%.3g: " % res["matched"]["d_star"]
            + " ".join(f"{k} {res['matched'][k]['traj_kl_ab_per_transition']:.3g}" for k in u)
            + f" | {res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
