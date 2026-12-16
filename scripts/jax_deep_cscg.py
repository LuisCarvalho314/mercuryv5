"""Deep-CSCG under the corrected offline protocol in JAX (CPU, float64): full-sequence, full-dataset Adam iterations.

Each iteration filters the whole N = 5000 training trajectory causally under the current parameters, differentiates
through every transition (no truncation, no detachment) and takes ONE Optax Adam step (lr 0.01, b1 0.9, b2 0.999,
eps 1e-7, Keras defaults = torch.optim.Adam). Objectives, parameterisations, initialisations and clone allocations are
those of the PyTorch modules (deep_cscg, deep_cscg_jepa, deep_cscg_composer, deep_cscg_sensory); this file only
re-expresses their recursions inside jax.lax.scan. Validated against the PyTorch float64 implementation
(scripts/validate_jax_deep_cscg.py).

Problem kinds (npz written by scripts/run_deep_cscg_jax.py):
  mono_nll      DeepCSCG('monolithic') on a symbol stream (raw observations, or a sensor / row-column channel
                projection: the Phase 10-13 experts were pretrained exactly so). Loss = mean -log P(x_{t+1} | past).
  mono_jepa     deep_cscg_jepa objective 'mono': KL(q_{t+1} || p_{t+1}) over all clones, q = EMA-teacher posterior
                (exact forward-backward over the WHOLE trajectory: the offline limit of window + lookahead smoothing),
                p = f_t T[a_t] (causal student). Teacher: EMA of the student's T after every Adam step, half-life 40
                steps (unchanged). The 'unrestricted' product objective is exactly separable, so each expert of a
                JEPA product is trained as one mono_jepa problem (identical gradients and Adam updates).
  product_nll   DeepCSCG('readout_product'): two full-observation experts, normalised product readout (not separable).
  composer_nll  deep_cscg_sensory.SensoryModel + MultiComposer('gaussian_obs'): four single-sensor experts (filtered
                independently, or observation-only), composer prediction of x_{t+1} from its own transition BEFORE any
                layer sees x_{t+1}, then Gaussian prototype evidence from the experts' filtered beliefs and the raw
                mask. Loss = composer next-observation NLL only. Trainable: composer W, theta (+ experts' W unless
                frozen). Frozen experts are constants (no gradient), as set_frozen(True).

Usage:  <jax venv>/bin/python scripts/jax_deep_cscg.py --problem p.npz --out run_dir [--iterations 1000]
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

NEG = -1.0e10


def setup():
    import jax
    jax.config.update("jax_enable_x64", True)
    return jax


def normalise(v):
    from jax.scipy.special import logsumexp
    return v - logsumexp(v, axis=-1, keepdims=True)


def make_mask(classes_of_clone, n_sym):
    return np.where(np.arange(n_sym)[:, None] == np.asarray(classes_of_clone)[None, :], 0., NEG)


# =========================================================================== objectives
def mono_nll(P):
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.scipy.special import logsumexp
    x = jnp.asarray(P["x"], jnp.int32); a = jnp.asarray(P["a"], jnp.int32)
    mask = jnp.asarray(make_mask(P["clone_obs"], int(P["n_sym"])))
    n = len(P["a"])

    def loss(params):
        log_T = jax.nn.log_softmax(params["W"], -1)
        f0 = normalise(mask[x[0]])

        def step(f, inp):
            act, xn = inp
            pred = logsumexp(f[:, None] + log_T[act], axis=0)
            post = pred + mask[xn]
            lp = logsumexp(post)
            return post - lp, lp
        _, lps = lax.scan(step, f0, (a, x[1:]))
        nll = -lps.sum() / n
        return nll, dict(nll=nll)
    return loss



def product_nll(P):
    """DeepCSCG('readout_product'): two experts over the raw vocabulary filtered independently; prediction
    log P(x') = o_1[x'] + o_2[x'] - logsumexp_x (o_1[x] + o_2[x]), o_k[x] = logsumexp_{C_k(x)} pred_k."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.scipy.special import logsumexp
    x = jnp.asarray(P["x"], jnp.int32); a = jnp.asarray(P["a"], jnp.int32)
    n_obs = int(P["n_sym"]); n = len(P["a"])
    masks = [jnp.asarray(make_mask(P[f"clone_obs_{k}"], n_obs)) for k in range(2)]

    def loss(params):
        logs = [jax.nn.log_softmax(W, -1) for W in params["Ws"]]
        f0 = [normalise(m[x[0]]) for m in masks]

        def step(fs, inp):
            act, xn = inp
            preds = [logsumexp(f[:, None] + lT[act], axis=0) for f, lT in zip(fs, logs)]
            obs = [logsumexp(pr[None, :] + m, axis=1) for pr, m in zip(preds, masks)]
            joint = obs[0] + obs[1]
            lp = joint[xn] - logsumexp(joint)
            return [normalise(pr + m[xn]) for pr, m in zip(preds, masks)], lp
        _, lps = lax.scan(step, f0, (a, x[1:]))
        nll = -lps.sum() / n
        return nll, dict(nll=nll)
    return loss


def teacher_posteriors(log_Tt, mask, x, a):
    """Exact smoothing of the whole trajectory under the teacher (deep_cscg_jepa.teacher_smooth with the window = the
    trajectory): log posteriors [n + 1, N]."""
    from jax import lax
    from jax.scipy.special import logsumexp
    f0 = normalise(mask[x[0]])

    def fwd(f, inp):
        act, xn = inp
        nf = normalise(logsumexp(f[:, None] + log_Tt[act], axis=0) + mask[xn])
        return nf, nf
    _, alphas = lax.scan(fwd, f0, (a, x[1:]))
    import jax.numpy as jnp
    alphas = jnp.concatenate([f0[None], alphas])

    def bwd(b, inp):
        act, xn = inp
        nb = logsumexp(log_Tt[act] + (mask[xn] + b)[None, :], axis=-1)
        nb = nb - logsumexp(nb)
        return nb, nb
    bT = jnp.zeros_like(f0)
    _, betas = lax.scan(bwd, bT, (a, x[1:]), reverse=True)
    betas = jnp.concatenate([betas, bT[None]])
    return normalise(alphas + betas)


def mono_jepa(P):
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.scipy.special import logsumexp
    x = jnp.asarray(P["x"], jnp.int32); a = jnp.asarray(P["a"], jnp.int32)
    mask = jnp.asarray(make_mask(P["clone_obs"], int(P["n_sym"])))
    n = len(P["a"])

    def loss(params, teacher_log_T):
        log_q = jax.lax.stop_gradient(teacher_posteriors(teacher_log_T, mask, x, a))      # [n + 1, N]
        log_T = jax.nn.log_softmax(params["W"], -1)
        f0 = normalise(mask[x[0]])

        def step(f, inp):
            act, xn, lq = inp
            lp = logsumexp(f[:, None] + log_T[act], axis=0)                               # p over all clones
            q = jnp.exp(lq)
            kl = jnp.sum(jnp.where(q > 0, q * (lq - lp), 0.))
            log_px = logsumexp(lp + mask[xn])
            return normalise(lp + mask[xn]), (kl, log_px)
        _, (kls, lpx) = lax.scan(step, f0, (a, x[1:], log_q[1:]))
        return kls.sum() / n, dict(nll=-lpx.sum() / n, latent_kl=(kls + lpx).sum() / n)
    return loss


def composer_nll(P):
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.scipy.special import logsumexp
    x = jnp.asarray(P["x"], jnp.int32); a = jnp.asarray(P["a"], jnp.int32)
    n = len(P["a"]); E = int(P["n_experts"]); n_obs = int(P["n_obs"])
    emask = [jnp.asarray(make_mask(P[f"eclass_{k}"], int(P[f"eclass_{k}"].max()) + 1)[np.asarray(P[f"chan_{k}"])]) for k in range(E)]
    sizes = [len(P[f"eclass_{k}"]) for k in range(E)]
    cmask = jnp.asarray(make_mask(P["comp_obs"], n_obs))
    mask_mu = jnp.asarray(P["mask_mu"]); clone_proto = jnp.asarray(P["clone_proto"], jnp.int32)
    s2 = float(P["sigma2"]); fixed = bool(P["fixed_experts"]); K = len(P["comp_obs"])
    bounds = np.r_[0, np.cumsum(sizes)]

    def mu_of(theta):
        z = theta + mask_mu
        return jnp.concatenate([jax.nn.softmax(z[:, s:e], -1) for s, e in zip(bounds[:-1], bounds[1:])], axis=1)

    def update(log_pred, lfs, xx, mu):
        h = jnp.concatenate([jnp.exp(l) for l in lfs])
        ev = -jnp.sum((h[None, :] - mu) ** 2, -1) / (2 * s2)
        e = ev[clone_proto] + cmask[xx]
        return normalise(jnp.maximum(log_pred + e, 2 * NEG))

    def loss(params, frozen):
        Ws = params["experts"] if "experts" in params else frozen["experts"]
        logs = [jax.nn.log_softmax(W, -1) for W in Ws]
        log_U = jax.nn.log_softmax(params["Wc"], -1)
        mu = mu_of(params["theta"])
        lf0 = [normalise(m[x[0]]) for m in emask]
        lc0 = update(jnp.full((K,), -np.log(K)), lf0, x[0], mu)

        def step(c, inp):
            lfs, lc = c
            act, xn = inp
            lp = logsumexp(lc[:, None] + log_U[act], axis=0)
            log_px = logsumexp(lp + cmask[xn])
            if fixed:
                nfs = [normalise(m[xn]) for m in emask]
            else:
                nfs = [normalise(logsumexp(l[:, None] + lT[act], axis=0) + m[xn]) for l, lT, m in zip(lfs, logs, emask)]
            return (nfs, update(lp, nfs, xn, mu)), log_px
        _, lpx = lax.scan(step, (lf0, lc0), (a, x[1:]))
        nll = -lpx.sum() / n
        return nll, dict(nll=nll)
    return loss


# =========================================================================== training
def ema_tau(P):
    """EMA teacher coefficient: explicit `ema_beta` (sweep problems; 0 = teacher is the current student, no averaging)
    if present, else 2^(-1 / half_life)."""
    return float(P["ema_beta"]) if "ema_beta" in P else 2 ** (-1 / float(P["half_life"]))


def make_step(P):
    """The training step shared by train() and the mechanism diagnostics (scripts/jax_jepa_mechanism.py): returns
    (params, opt, loss_fn, update, jepa, tau, frozen). update(params, state, teacher) is the ONE Adam iteration."""
    jax = setup()
    import jax.numpy as jnp
    import optax
    kind = str(P["kind"])
    opt = optax.adam(float(P["learning_rate"]), b1=0.9, b2=0.999, eps=1e-7)
    frozen = None
    if kind == "composer_nll":
        E = int(P["n_experts"])
        params = dict(Wc=jnp.asarray(P["Wc0"]), theta=jnp.asarray(P["theta0"]))
        experts = [jnp.asarray(P[f"We0_{k}"]) for k in range(E)]
        trainable_experts = bool(P["experts_trainable"])
        if trainable_experts:
            params["experts"] = experts
        frozen = dict(experts=experts)
        lf = composer_nll(P)
        loss_fn = lambda p, aux: lf(p, frozen)                               # noqa: E731
    elif kind == "mono_jepa":
        params = dict(W=jnp.asarray(P["W0"]))
        loss_fn = mono_jepa(P)
    elif kind == "product_nll":
        params = dict(Ws=[jnp.asarray(P[f"W0_{k}"]) for k in range(2)])
        lf = product_nll(P)
        loss_fn = lambda p, aux: lf(p)                                       # noqa: E731
    else:
        params = dict(W=jnp.asarray(P["W0"]))
        lf = mono_nll(P)
        loss_fn = lambda p, aux: lf(p)                                       # noqa: E731
    jepa = kind == "mono_jepa"
    tau = ema_tau(P) if jepa else 0.

    def update(params, state, teacher):
        aux_in = jnp.log(teacher) if jepa else None
        (value, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(params, aux_in)
        u, state = opt.update(g, state, params)
        params = optax.apply_updates(params, u)
        if jepa:
            teacher = tau * teacher + (1 - tau) * jax.nn.softmax(params["W"], -1)
        leaves = jax.tree_util.tree_leaves(g)
        ok = jnp.isfinite(value) & jnp.all(jnp.asarray([jnp.all(jnp.isfinite(v)) for v in leaves]))
        gnorm = jnp.sqrt(sum(jnp.sum(v ** 2) for v in leaves))
        return params, state, teacher, value, aux, ok, gnorm

    return params, opt, loss_fn, update, jepa, tau, frozen


def train(P, out: Path, iterations=None, checkpoints=None, grad_only=False):
    jax = setup()
    import jax.numpy as jnp
    kind = str(P["kind"])
    iterations = int(iterations or P["iterations"])
    checkpoints = sorted(set(int(c) for c in (checkpoints if checkpoints is not None else P["checkpoints"])) | {0})
    out.mkdir(parents=True, exist_ok=True)
    params, opt, loss_fn, update, jepa, tau, frozen = make_step(P)
    state = opt.init(params)
    teacher = jax.nn.softmax(params["W"], -1) if jepa else jnp.zeros(())
    if grad_only:
        (value, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(params, jnp.log(teacher) if jepa else None)
        named = {}
        for k, v in g.items():
            if isinstance(v, list):
                for j, w in enumerate(v):
                    named[f"{k}_{j}"] = np.asarray(w)
            else:
                named[k] = np.asarray(v)
        np.savez(out / "grad_at_init.npz", loss=float(value), **named)
        return dict(loss=float(value), names=sorted(named))
    t = time.perf_counter(); f = jax.jit(update).lower(params, state, teacher).compile(); compile_s = time.perf_counter() - t

    def save(it, params, teacher):
        arrays = {}
        if "W" in params:
            arrays["W"] = np.asarray(params["W"])
        if "Ws" in params:
            for k, W in enumerate(params["Ws"]):
                arrays[f"W_{k}"] = np.asarray(W)
        if "Wc" in params:
            arrays["Wc"] = np.asarray(params["Wc"]); arrays["theta"] = np.asarray(params["theta"])
            for k, W in enumerate(params["experts"] if "experts" in params else frozen["experts"]):
                arrays[f"We_{k}"] = np.asarray(W)
        if jepa:
            arrays["teacher"] = np.asarray(teacher)
        np.savez(out / f"iteration={it}.npz", **arrays)

    save(0, params, teacher)
    history, started = [], time.perf_counter()
    log = (out / "history.jsonl").open("w")
    for it in range(1, iterations + 1):
        params, state, teacher, value, aux, ok, gnorm = f(params, state, teacher)
        if not bool(ok):
            raise FloatingPointError(f"non-finite loss or gradient at iteration {it} ({kind})")
        rec = dict(iteration=it, adam_steps=it, loss=float(value), nll_bits=float(aux["nll"]) / np.log(2),
                   grad_norm=float(gnorm), train_seconds=time.perf_counter() - started)
        if "latent_kl" in aux:
            rec["latent_kl"] = float(aux["latent_kl"])
        history.append(rec); log.write(json.dumps(rec) + "\n")
        if it in checkpoints:
            save(it, params, teacher); log.flush()
    log.close()
    summary = dict(kind=kind, iterations=iterations, adam_steps=iterations, compile_seconds=compile_s,
                   train_seconds=history[-1]["train_seconds"], seconds_per_iteration=history[-1]["train_seconds"] / iterations,
                   final_loss=history[-1]["loss"], final_nll_bits=history[-1]["nll_bits"], jax=jax.__version__,
                   peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, checkpoints=checkpoints)
    (out / "done.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--problem", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--iterations", type=int)
    p.add_argument("--checkpoints", type=int, nargs="*")
    p.add_argument("--grad-only", action="store_true")
    args = p.parse_args()
    s = train(np.load(args.problem), Path(args.out), args.iterations, args.checkpoints, args.grad_only)
    print(json.dumps(s), flush=True)


if __name__ == "__main__":
    sys.exit(main())
