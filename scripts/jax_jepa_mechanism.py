"""Mechanism diagnostics for offline JEPA-CSCG vs NLL-CSCG (40-clone monolith, level 23, N = 5000, JAX CPU float64).

Training is EXACTLY the offline protocol of scripts/jax_deep_cscg.py: the same make_step() update (one full-sequence
Adam iteration, lr 0.01, eps 1e-7; JEPA teacher = EMA of the student's T, half-life 40 Adam steps). Every diagnostic
is a separate jitted function of the pre-update state (parameters, Adam state, teacher) whose outputs never feed back
into training. For the NLL model a diagnostic EMA teacher (same half-life, same rule) is maintained outside the step.

Decomposition (exact): the student predictive over all clones p_{t+1} = f_t T[a_t] factors as P(x_{t+1}) p~_{t+1},
p~ = p renormalised over the clones of x_{t+1}; the teacher posterior q_{t+1} lives on those clones, so
    KL(q || p) = -log P(x_{t+1}) + KL(q || p~)      i.e.  L_JEPA = L_NLL + L_latent   (means over the 4,999 steps)
and, with q held fixed (stop-gradient, as in training), g_JEPA = g_NLL + g_latent.

Per iteration   observation NLL, latent KL, JEPA total, latent / NLL ratio (pre-update state), optimisation time
Every 10 its    gradients (norms, ratio, cosines, decomposition error), actual Adam update and counterfactual Adam
                updates of each component from the SAME optimiser state (not committed), entropies of teacher
                smoothed / teacher filtered / student filtered posteriors, KL(smoothed || filtered) (information from
                future observations), KL(teacher smoothed || student filtered), KL(teacher filtered || student
                filtered), teacher-student transition divergence, clone utilisation (marginal and within class,
                conditional entropy, mutual information with time), training NLL under the teacher; on the held-out
                walks (ground-truth cells): clone purity and cell concentration of the three posteriors
Checkpoints     W, teacher, Adam state at every evaluation iteration

<jax venv>/bin/python scripts/jax_jepa_mechanism.py --problem p.npz --walks walks.npz --out run_dir --iterations 5000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax_deep_cscg as jd  # noqa: E402

LN2 = np.log(2)


def eval_iterations(n, schedule="mechanism"):
    if schedule == "switch":                       # dense immediately after an objective switch
        return sorted({0, 1, 5, 10, 25, 50, 100, 200, 250, 500} | set(range(750, n + 1, 250)))
    return sorted({0, 10, 25, 50, 75, 100, 150, 200, 250, 500} | set(range(750, n + 1, 250)))


def build(P, W_):
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.scipy.special import logsumexp
    x = jnp.asarray(P["x"], jnp.int32); a = jnp.asarray(P["a"], jnp.int32)
    mask = jnp.asarray(jd.make_mask(P["clone_obs"], int(P["n_sym"])))
    obs = np.asarray(P["clone_obs"]); n_cls = int(obs.max()) + 1
    member = jnp.asarray(np.arange(n_cls)[:, None] == obs[None, :], dtype=jnp.float64)       # [C, N]
    n = len(P["a"])
    wx = jnp.asarray(W_["x"], jnp.int32); wa = jnp.asarray(W_["a"], jnp.int32); wpos = jnp.asarray(W_["pos"], jnp.int32)
    n_pos = int(W_["n_pos"])

    def filt(log_T, xs, acts):
        """Causal filter: log f_t [L, N], predictive over all clones lp_{t+1} [L-1, N], log P(x_{t+1}|past) [L-1]."""
        f0 = jd.normalise(mask[xs[0]])

        def step(f, inp):
            act, xn = inp
            lp = logsumexp(f[:, None] + log_T[act], axis=0)
            post = lp + mask[xn]
            lpx = logsumexp(post)
            return post - lpx, (post - lpx, lp, lpx)
        _, (fs, lps, lpx) = lax.scan(step, f0, (acts, xs[1:]))
        return jnp.concatenate([f0[None], fs]), lps, lpx

    def smooth(log_T, xs, acts):
        """Teacher: filtered log alpha_t and smoothed log q_t [L, N] (exact forward-backward)."""
        alphas, _, lpx = filt(log_T, xs, acts)

        def bwd(b, inp):
            act, xn = inp
            nb = logsumexp(log_T[act] + (mask[xn] + b)[None, :], axis=-1)
            nb = nb - logsumexp(nb)
            return nb, nb
        bT = jnp.zeros(log_T.shape[1])
        _, betas = lax.scan(bwd, bT, (acts, xs[1:]), reverse=True)
        betas = jnp.concatenate([betas, bT[None]])
        return alphas, jd.normalise(alphas + betas), lpx

    def terms(W, log_q):
        """Per-step NLL and within-class latent KL of the student against fixed teacher posteriors."""
        log_T = jax.nn.log_softmax(W, -1)
        _, lps, lpx = filt(log_T, x, a)
        lq = log_q[1:]
        q = jnp.exp(lq)
        p_tilde = lps + mask[x[1:]] - lpx[:, None]
        lat = jnp.sum(jnp.where(q > 0, q * (lq - p_tilde), 0.), axis=-1)
        return -lpx, lat

    def losses(W, log_q):
        nll, lat = terms(W, jax.lax.stop_gradient(log_q))
        return nll.mean(), lat.mean()

    def l_nll(W, log_q):
        return losses(W, log_q)[0]

    def l_lat(W, log_q):
        return losses(W, log_q)[1]

    def l_tot(W, log_q):
        a_, b_ = losses(W, log_q)
        return a_ + b_

    def H(lp):
        p = jnp.exp(lp)
        return -jnp.sum(jnp.where(p > 0, p * lp, 0.), axis=-1)

    def KL(lp, lq):
        p = jnp.exp(lp)
        return jnp.sum(jnp.where(p > 0, p * (lp - lq), 0.), axis=-1)

    def utilisation(lpost, xs):
        """Effective clones: marginal over all steps and within each observation class (class-conditional occupancy,
        exp entropy / class size, averaged over classes); conditional entropy and I(Z; t) (= marginal - conditional
        entropy, global and within class). Entropy drop with high I(Z;t) = disambiguation; with falling marginal
        utilisation = collapse."""
        p = jnp.exp(lpost)
        occ = p.mean(0)
        h_marg = -jnp.sum(jnp.where(occ > 0, occ * jnp.log(occ), 0.))
        h_cond = H(lpost).mean()
        occ_c = member * occ[None, :]                                          # [C, N]
        mass_c = occ_c.sum(1)
        pc = occ_c / jnp.maximum(mass_c, 1e-300)[:, None]
        h_c = -jnp.sum(jnp.where(pc > 0, pc * jnp.log(jnp.where(pc > 0, pc, 1.)), 0.), axis=1)
        size_c = member.sum(1)
        within = jnp.sum(mass_c * jnp.exp(h_c) / size_c) / mass_c.sum()
        h_within = jnp.sum(mass_c * h_c) / mass_c.sum()
        return dict(effective_clones=jnp.exp(h_marg), within_class_effective_fraction=within,
                    conditional_entropy=h_cond, mi_time=h_marg - h_cond, mi_time_within_class=h_within - h_cond)

    def purity(lpost, pos):
        """Clone purity: mass-weighted mean over clones of max_cell P(cell | clone); cell concentration: mass-weighted
        mean over cells of max_clone P(clone | cell)."""
        p = jnp.exp(lpost).reshape(-1, lpost.shape[-1])
        M = jax.ops.segment_sum(p, pos.reshape(-1), num_segments=n_pos).T     # [N, cells]
        tot = M.sum()
        return M.max(1).sum() / tot, M.max(0).sum() / tot

    tau = jd.ema_tau(P)

    def cheap(W, teacher):
        _, log_q, _ = smooth(jnp.log(teacher), x, a)
        nll, lat = terms(W, log_q)
        return nll.mean(), lat.mean()

    def full(W, teacher, state, opt):
        log_Tt = jnp.log(teacher); log_Ts = jax.nn.log_softmax(W, -1)
        alphas, log_q, lpx_t = smooth(log_Tt, x, a)
        fs, _, _ = filt(log_Ts, x, a)
        (v_n, g_n) = jax.value_and_grad(l_nll)(W, log_q)
        (v_l, g_l) = jax.value_and_grad(l_lat)(W, log_q)
        (v_t, g_t) = jax.value_and_grad(l_tot)(W, log_q)
        d = {}
        nrm = lambda v: jnp.sqrt(jnp.sum(v ** 2))                               # noqa: E731
        cos = lambda u, v: jnp.sum(u * v) / (nrm(u) * nrm(v))                  # noqa: E731
        d.update(loss_nll=v_n, loss_latent=v_l, loss_total=v_t, loss_decomposition_abs_err=jnp.abs(v_t - v_n - v_l),
                 grad_nll_norm=nrm(g_n), grad_latent_norm=nrm(g_l), grad_total_norm=nrm(g_t),
                 grad_latent_over_nll=nrm(g_l) / nrm(g_n), cos_nll_latent=cos(g_n, g_l), cos_nll_total=cos(g_n, g_t),
                 cos_latent_total=cos(g_l, g_t), grad_decomposition_rel_err=nrm(g_t - g_n - g_l) / nrm(g_t))
        params = {"W": W}
        upd = {k: opt.update({"W": g}, state, params)[0]["W"] for k, g in (("nll", g_n), ("latent", g_l), ("total", g_t))}
        for k, u in upd.items():
            d[f"adam_{k}_norm"] = nrm(u)
        d.update(adam_cos_nll_latent=cos(upd["nll"], upd["latent"]), adam_cos_nll_total=cos(upd["nll"], upd["total"]),
                 adam_cos_latent_total=cos(upd["latent"], upd["total"]))
        # posteriors on the training sequence
        Hq, Ha, Hf = H(log_q).mean(), H(alphas).mean(), H(fs).mean()
        d.update(teacher_smoothed_entropy=Hq, teacher_filtered_entropy=Ha, student_filtered_entropy=Hf,
                 kl_smoothed_teacher_filtered=KL(log_q, alphas).mean(),
                 kl_smoothed_student_filtered=KL(log_q, fs).mean(),
                 kl_teacher_filtered_student_filtered=KL(alphas, fs).mean(),
                 teacher_train_nll_bits=-lpx_t.mean() / LN2)
        # teacher-student transition divergence, rows weighted by the teacher's smoothed (action, clone) occupancy
        q = jnp.exp(log_q[:-1])
        occ = jax.ops.segment_sum(q, a, num_segments=log_Tt.shape[0])            # [A, N]
        row_kl = jnp.sum(teacher * (log_Tt - log_Ts), axis=-1)                   # [A, N]
        d.update(transition_kl_weighted=jnp.sum(occ * row_kl) / occ.sum(), transition_kl_uniform=row_kl.mean(),
                 transition_l1_weighted=jnp.sum(occ * jnp.abs(teacher - jnp.exp(log_Ts)).sum(-1)) / occ.sum())
        for name, lp in (("teacher_smoothed", log_q), ("teacher_filtered", alphas), ("student_filtered", fs)):
            for k, v in utilisation(lp, x).items():
                d[f"{name}_{k}"] = v
        # held-out walks (ground truth cells)
        wa_, wq, _ = jax.vmap(lambda xs, acts: smooth(log_Tt, xs, acts))(wx, wa)
        wf, _, wlpx = jax.vmap(lambda xs, acts: filt(log_Ts, xs, acts))(wx, wa)
        for name, lp in (("teacher_smoothed", wq), ("teacher_filtered", wa_), ("student_filtered", wf)):
            pu, co = purity(lp, wpos)
            d[f"heldout_{name}_clone_purity"] = pu; d[f"heldout_{name}_cell_concentration"] = co
        d["heldout_student_nll_bits"] = -wlpx.mean() / LN2
        # per-clone occupancy (vectors): soft posterior mass and argmax frequency on the training sequence
        for name, lp in (("teacher_smoothed", log_q), ("teacher_filtered", alphas), ("student_filtered", fs)):
            d[f"occ_{name}"] = jnp.exp(lp).mean(0)
            d[f"occ_hard_{name}"] = jnp.zeros(lp.shape[1]).at[jnp.argmax(lp, axis=1)].add(1.) / lp.shape[0]
        d["_log_q"] = log_q
        return d

    def ema(teacher, W):
        return tau * teacher + (1 - tau) * jax.nn.softmax(W, -1)

    return cheap, full, ema


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--problem", required=True)
    p.add_argument("--walks", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--iterations", type=int, default=5000)
    p.add_argument("--diag-every", type=int, default=10)
    p.add_argument("--no-diagnostics", action="store_true", help="training only (trajectory-identity check)")
    p.add_argument("--init", help="checkpoint npz (W, teacher, adam_mu, adam_nu, adam_count) to start from")
    p.add_argument("--reset-adam", action="store_true", help="fresh Adam state instead of the checkpoint's")
    p.add_argument("--teacher-init", choices=["saved", "student"], default="saved",
                   help="teacher at the start: the checkpoint's (EMA) teacher, or softmax of the checkpoint's student W")
    p.add_argument("--schedule", choices=["mechanism", "switch"], default="mechanism")
    args = p.parse_args()
    jax = jd.setup()
    import jax.numpy as jnp
    P = dict(np.load(args.problem)); Wk = dict(np.load(args.walks))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    params, opt, loss_fn, update, jepa, tau, _ = jd.make_step(P)
    cheap, full, ema = build(P, Wk)
    state = opt.init(params)
    teacher = jax.nn.softmax(params["W"], -1)                  # JEPA: the training teacher; NLL: diagnostic teacher
    if args.init:
        C = np.load(args.init)
        params = {"W": jnp.asarray(C["W"])}
        if not args.reset_adam:
            st = state[0]._replace(count=jnp.asarray(C["adam_count"], dtype=state[0].count.dtype),
                                   mu={"W": jnp.asarray(C["adam_mu"])}, nu={"W": jnp.asarray(C["adam_nu"])})
            state = (st,) + tuple(state[1:])
        else:
            state = opt.init(params)
        teacher = jnp.asarray(C["teacher"]) if args.teacher_init == "saved" else jax.nn.softmax(params["W"], -1)
        (out / "config.json").write_text(json.dumps(dict(problem=args.problem, kind=str(P["kind"]), init=args.init,
                                                         reset_adam=args.reset_adam, teacher_init=args.teacher_init,
                                                         iterations=args.iterations, schedule=args.schedule)))
    step = jax.jit(update)
    cheap_j = jax.jit(cheap); ema_j = jax.jit(ema)
    full_j = jax.jit(lambda W, T, s: full(W, T, s, opt))
    evals = set(eval_iterations(args.iterations, args.schedule))
    prev_q = None

    def save(it):
        mu, nu = state[0].mu["W"], state[0].nu["W"]
        tmp = out / f".iteration={it}.npz.tmp"                     # atomic: downstream jobs start on file appearance
        with open(tmp, "wb") as fh:
            np.savez(fh, W=np.asarray(params["W"]), teacher=np.asarray(teacher), adam_mu=np.asarray(mu),
                     adam_nu=np.asarray(nu), adam_count=np.asarray(state[0].count))
        tmp.replace(out / f"iteration={it}.npz")

    log = (out / "history.jsonl").open("w"); dlog = (out / "diagnostics.jsonl").open("w")
    t_opt = t_diag = 0.
    for it in range(0, args.iterations + 1):
        if not args.no_diagnostics:
            t = time.perf_counter()
            if it % args.diag_every == 0 or it in evals:
                raw = full_j(params["W"], teacher, state)
                lq = np.asarray(raw.pop("_log_q"))
                d = {k: (np.asarray(v).tolist() if np.ndim(v) else float(v)) for k, v in raw.items()}
                if prev_q is not None:                     # drift of the smoothed targets since the last diagnostic
                    d["target_drift_tv"] = float(0.5 * np.abs(np.exp(lq) - np.exp(prev_q)).sum(1).mean())
                prev_q = lq
                d["iteration"] = it
                dlog.write(json.dumps(d) + "\n"); dlog.flush()
            if not jepa:
                cn, cl = cheap_j(params["W"], teacher)
                cn, cl = float(cn), float(cl)
            t_diag += time.perf_counter() - t
        if it in evals:
            save(it)
        if it == args.iterations:
            break
        t = time.perf_counter()
        params, state, new_teacher, value, aux, ok, gnorm = step(params, state, teacher if jepa else jnp.zeros(()))
        value = float(value)
        t_opt += time.perf_counter() - t
        if not bool(ok):
            raise FloatingPointError(f"non-finite at iteration {it + 1}")
        if jepa:
            teacher = new_teacher
            rec = dict(nll=float(aux["nll"]), latent=float(aux["latent_kl"]), total=value)
        else:
            t = time.perf_counter()
            teacher = ema_j(teacher, params["W"])
            if not args.no_diagnostics:
                rec = dict(nll=value, latent=cl, total=value + cl)
                assert abs(cn - value) <= 1e-12 * abs(value), (cn, value)        # diagnostic NLL = training NLL
            else:
                rec = dict(nll=value)
            t_diag += time.perf_counter() - t
        rec.update(iteration=it, grad_norm=float(gnorm), optimisation_seconds=t_opt, diagnostic_seconds=t_diag)
        if "latent" in rec:
            rec["latent_over_nll"] = rec["latent"] / rec["nll"]
        log.write(json.dumps(rec) + "\n")
        if (it + 1) % 250 == 0:
            log.flush()
            print(f"it {it + 1}: nll {rec['nll'] / LN2:.4f} bits latent {rec.get('latent', float('nan')):.4f} "
                  f"opt {t_opt:.0f}s diag {t_diag:.0f}s", flush=True)
    log.close(); dlog.close()
    (out / "done.json").write_text(json.dumps(dict(kind=str(P["kind"]), iterations=args.iterations, optimisation_seconds=t_opt,
                                                   diagnostic_seconds=t_diag, diagnostics=not args.no_diagnostics,
                                                   evaluation_iterations=sorted(evals)), indent=2))


if __name__ == "__main__":
    main()
