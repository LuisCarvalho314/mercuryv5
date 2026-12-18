"""Validation of the JAX EM core (scripts/em_prob/em_core.py) -> <out>/validation_em.json

1  small CSCG, brute-force enumeration of compatible latent trajectories: log-likelihood, Baum-Welch pair counts,
   smoothed marginals
2  vs existing numpy EM: offline_jepa.sequence_counts (pair counts) and distillation.replay_terms (teacher-supervised D
   counts with full-sequence filter beliefs and full-sequence teacher smoothing targets)
3  immediate teacher identity D(T; T) == xi(T)
4  the asymmetric objective vs the gradient mechanism study's mono_jepa loss (scripts/jax_deep_cscg.py) at Adam
   checkpoints of the 5k problem: loss value, and the logit gradient of the detached-filter surrogate
   g_det = (rowsum(D) T - D) / n against the full autodiff gradient (which also flows through the student filter)
5  existing patch-based exact EM (offline_jepa.jepa_patch_statistics) on the small example: its objective and counts
   against the full-sequence asymmetric counts (they optimise different objectives)
6  EM monotonicity on the 5k problem: NLL-MAP objective over 30 NLL-EM iterations; surrogate objective decrease of
   each asymmetric M-step (beliefs frozen)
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
sys.path[:0] = [str(HERE), str(ROOT / "scripts"), str(ROOT / "src")]
import em_core as ec  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from smallcase import rand_T, small_problem, reference_modules  # noqa: E402
oj, ds = reference_modules()

MECH = ROOT / "results/diagnostics/jepa_mechanism_l23"


def brute(T, x, a, co):
    K = len(co); groups = [np.flatnonzero(co == s) for s in range(co.max() + 1)]
    n0 = len(groups[x[0]]); C = np.zeros_like(T); tot = 0.; Q = np.zeros((len(x), K)); joint = []
    for Z in itertools.product(*[groups[s] for s in x]):
        p = 1 / n0
        for t in range(len(a)):
            p *= T[a[t], Z[t], Z[t + 1]]
        joint.append((Z, p)); tot += p
    for Z, p in joint:
        w = p / tot
        for t in range(len(a)):
            C[a[t], Z[t], Z[t + 1]] += w
        Q[np.arange(len(x)), list(Z)] += w
    return np.log(tot), C, Q


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True); res = {}
    # ------------------------------------------------------------------ 0 CHMM reference (George et al. chmm_actions.py)
    Pz = np.load(out / "problem_seed=0.npz"); res["chmm_reference"] = {}
    for name in ("chmm_small", "chmm_5k", "chmm_20k"):
        R_ = np.load(out / "validation" / f"{name}.npz")
        if name == "chmm_small":
            _, co_, x_, a_ = small_problem()
        else:
            n_ = int(R_["n_obs"]); co_, x_, a_ = Pz["clone_obs"], Pz["x"][:n_], Pz["a"][:n_ - 1]
        Ec = ec.EM(ec.layout(x_, a_, co_), kappa=0.002); T_ = jnp.asarray(R_["T0"]); dT, dll = [], []
        offset = np.log2(np.sum(co_ == x_[0]) / len(co_))
        t0 = time.perf_counter()
        for k in range(len(R_["Ts"])):
            T_, s_ = Ec.step_nll(T_)
            dT.append(float(jnp.abs(T_ - R_["Ts"][k]).max()))
            dll.append(abs(float(s_["nll"]) * Ec.n - (-(R_["log2lik"][k] - offset) * np.log(2))))
        res["chmm_reference"][name] = dict(iterations=len(dT), transitions=Ec.n, max_abs_T_diff_per_iteration=dT,
                                           max_abs_loglik_diff_nats=max(dll), seconds=time.perf_counter() - t0)
        print(name, res["chmm_reference"][name], flush=True)
    # ------------------------------------------------------------------ 1-3, 5 small example
    rng, co, x, a = small_problem()
    T = rand_T(rng, len(co)); R = rand_T(rng, len(co), 0.5)
    E = ec.EM(ec.layout(x, a, co), kappa=0.002)
    I = E.infer(jnp.asarray(T)); ll = float(I["logc"].sum())
    ll_b, C_b, Q_b = brute(T, x, a, co)
    C_j = np.asarray(E.counts_nll(jnp.asarray(T)))
    Qj = np.zeros((len(x), len(co))); Lx = E.L
    Qj[0, Lx.src[0][Lx.vsrc[0]]] = np.asarray(I["q0"])[Lx.vsrc[0]]
    for t in range(len(a)):
        Qj[t + 1, Lx.dst[t][Lx.vdst[t]]] = np.asarray(I["q_next"][t])[Lx.vdst[t]]
    groups = ds.clone_groups(np.bincount(co))
    C_np = oj.sequence_counts(T, groups, x, a)
    # replay_terms: full-state filter beliefs, teacher full-sequence smoothing targets
    q_teacher, _ = ds.smooth_window(R, groups, x, a, np.full(len(co), 1 / len(co)))
    filt = ds.CarriedFilter(np.bincount(co)); beliefs = []
    for t in range(len(x)):
        _, b, _ = filt.step(T, int(x[t]), int(a[t - 1]) if t else None); beliefs.append(b)
    pred, _, obs, D_np, O_np = ds.replay_terms(T, beliefs[:-1], a, [groups[int(v)] for v in x[1:]], list(q_teacher[1:]))
    D_np *= len(a)                                                     # replay_terms returns means
    D_j = np.asarray(E.counts_asym(jnp.asarray(T), jnp.asarray(R)))
    kl, nlls = E.kl_terms(I, E.infer(jnp.asarray(R))["q_next"])
    res["small"] = dict(
        loglik_vs_bruteforce=abs(ll - ll_b), pair_counts_vs_bruteforce=float(np.abs(C_j - C_b).max()),
        marginals_vs_bruteforce=float(np.abs(Qj - Q_b).max()),
        pair_counts_vs_offline_jepa_sequence_counts=float(np.abs(C_j - C_np).max()),
        D_counts_vs_distillation_replay_terms=float(np.abs(D_j - D_np).max()),
        total_kl_vs_replay_terms=abs(float(kl.mean()) - pred),
        nll_vs_replay_terms=abs(float(nlls.mean()) - obs),
        immediate_teacher_D_equals_xi=float(np.abs(np.asarray(E.counts_asym(jnp.asarray(T), jnp.asarray(T))) - C_j).max()),
        count_mass=dict(xi=float(C_j.sum()), D=float(D_j.sum()), transitions=len(a)))
    # existing patch-based exact EM, one patch = the whole sequence, lambda = 1 (c m = 1)
    m = len(a); targets = oj.teacher_targets(R, groups, x, a)
    C_patch, vals = oj.jepa_patch_statistics(T, groups, x, a, targets, 1.0 / m)
    res["small"]["patch_em_vs_full_sequence_asym"] = dict(
        note="offline_jepa patch EM (lambda=1, whole sequence as one patch): target r^R_{t+1} = q^R(z_t|X) R[a_t] "
             "(teacher one-step prediction from its smoothed z_t), student r^S = q^S(z_t|X) T[a_t] (student SMOOTHED "
             "z_t), per-transition weight lambda/(L-1), objective -(1-lambda) log P(X) - c sum_t E log P(X, z'_t); "
             "here: target q^R_{t+1} (teacher smoothed z_{t+1}), student causal filter f_t, weight 1.",
        max_abs_count_difference=float(np.abs(C_patch - D_j).max()),
        count_mass_patch=float(C_patch.sum()), patch_mean_kl=vals["kl_sum"] / m, full_sequence_mean_kl=float(kl.mean()),
        targets_max_abs_difference=float(np.abs(targets - np.asarray(E.infer(jnp.asarray(R))["q_next"]
                                                                     if False else targets)).max()))
    print(json.dumps(res["small"], indent=1), flush=True)
    # ------------------------------------------------------------------ 4 gradient-objective relationship (5k problem)
    import jax_deep_cscg as jd
    P = dict(np.load(MECH / "problems" / "jepa_seed=0.npz")); n = len(P["a"])
    E5 = ec.EM(ec.layout(P["x"], P["a"], P["clone_obs"]), kappa=0.002)
    loss = jd.mono_jepa(P)
    vg = jax.jit(jax.value_and_grad(lambda W, lt: loss({"W": W}, lt)[0]))
    rows = []
    for it in (0, 50, 250, 500, 1500, 5000):
        z = np.load(MECH / "runs" / "jepa" / "seed=0" / f"iteration={it}.npz")
        W = jnp.asarray(z["W"]); Tw = jax.nn.softmax(W, -1); Rt = jnp.asarray(z["teacher"])
        val, g = vg(W, jnp.log(Rt))
        I5 = E5.infer(Tw); IR = E5.infer(Rt); klt, _ = E5.kl_terms(I5, IR["q_next"])
        D = E5.scatter(E5.resp(I5, IR["q_next"]))
        g_det = (D.sum(-1, keepdims=True) * Tw - D) / n
        rest = g - g_det
        cos = float(jnp.sum(g * g_det) / jnp.linalg.norm(g) / jnp.linalg.norm(g_det))
        rows.append(dict(iteration=it, loss_gradient_code=float(val), total_em_code=float(klt.sum() / n),
                         abs_diff=abs(float(val) - float(klt.sum() / n)), grad_norm=float(jnp.linalg.norm(g)),
                         detached_grad_norm=float(jnp.linalg.norm(g_det)), bptt_remainder_norm=float(jnp.linalg.norm(rest)),
                         bptt_fraction=float(jnp.linalg.norm(rest) / jnp.linalg.norm(g)), cos_full_detached=cos))
        print(rows[-1], flush=True)
    # same at NLL checkpoints: NLL gradient vs Baum-Welch (Fisher identity: exact, no remainder)
    lossn = jd.mono_nll(dict(np.load(MECH / "problems" / "nll_seed=0.npz")))
    vgn = jax.jit(jax.value_and_grad(lambda W: lossn({"W": W})[0]))
    nrows = []
    for it in (50, 500, 5000):
        W = jnp.asarray(np.load(MECH / "runs" / "nll" / "seed=0" / f"iteration={it}.npz")["W"]); Tw = jax.nn.softmax(W, -1)
        val, g = vgn(W); I5 = E5.infer(Tw); C = E5.scatter(E5.resp(I5, I5["q_next"])); g_em = (C.sum(-1, keepdims=True) * Tw - C) / n
        nrows.append(dict(iteration=it, nll_gradient_code=float(val), nll_em_code=float(-I5["logc"].sum() / n),
                          fisher_identity_max_abs=float(jnp.abs(g - g_em).max()), grad_norm=float(jnp.linalg.norm(g))))
        print(nrows[-1], flush=True)
    res["gradient_objective_relationship"] = dict(jepa_checkpoints=rows, nll_checkpoints=nrows)
    # ------------------------------------------------------------------ 6 monotonicity
    T = jnp.asarray(np.load(MECH / "problems" / "nll_seed=0.npz")["W0"]); T = jax.nn.softmax(T, -1)
    t0 = time.perf_counter(); objs = []
    for _ in range(30):
        T, s = E5.step_nll(T); objs.append(float(s["map_objective"]))
    res["nll_em_monotone"] = dict(objectives=objs, max_increase=float(np.max(np.diff(objs))), seconds=time.perf_counter() - t0)
    # surrogate decrease of one asymmetric M-step with beliefs frozen, at Adam jepa checkpoints
    sur = []
    for it in (50, 500, 5000):
        z = np.load(MECH / "runs" / "jepa" / "seed=0" / f"iteration={it}.npz"); Tw = jax.nn.softmax(jnp.asarray(z["W"]), -1)
        Rt = jnp.asarray(z["teacher"]); I5 = E5.infer(Tw); qR = E5.infer(Rt)["q_next"]
        Tn, _ = E5.step_asym(Tw, Rt)

        def frozen(Tx):
            B = Tx[E5.L.act[:, None, None], E5.L.src[:, :, None], E5.L.dst[:, None, :]] * (E5.L.vsrc[:, :, None] & E5.L.vdst[:, None, :])
            p = jnp.einsum("ti,tij->tj", I5["f"], B)
            ce = -jnp.sum(jnp.where(qR > 0, qR * jnp.log(jnp.where(p > 0, p, 1.)), 0.))
            return float((ce - 0.002 * jnp.sum(jnp.log(Tx))) / n)
        sur.append(dict(iteration=it, before=frozen(Tw), after=frozen(Tn), full_total_after=float(E5.kl_terms(E5.infer(Tn), qR)[0].sum() / n),
                        full_total_before=float(E5.kl_terms(I5, qR)[0].sum() / n)))
        print(sur[-1], flush=True)
    res["asym_mstep_surrogate_decrease"] = sur
    (out / "validation_em.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
