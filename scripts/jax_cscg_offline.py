"""JAX / Optax grad-CSCG under the offline full-sequence objective: monolith and two-expert product (benchmark / port).

Same models and objectives as deep_cscg.DeepCSCG trained by deep_cscg.train with window = N - 1, segment_length = N:
T_k = softmax_row(W_k) (T[a, i, j] = P(z' = j | z = i, a)), deterministic clone emissions, causal log-space filtering
from the clone prior restricted to C(x_0), loss = mean over the N - 1 transitions of -log P(x_{t+1} | x_{<=t}, a_{<=t}),
one Optax Adam step per iteration (Keras defaults: b1 0.9, b2 0.999, eps 1e-7 outside the square root, bias corrected,
as torch.optim.Adam). Exact log_softmax (no log(T + 1e-10)); finite mask value -1e10 as in the PyTorch code (masked
-inf branches would give NaN gradients through jnp.where).

Architectures (--problem npz field 'arm'):
  monolithic       one layer; log P(x' | past) = logsumexp over C(x') of the predicted belief.
  readout_product  two full-observation experts filtered independently on their own clones; prediction =
                   normalised product of the experts' observation predictives:
                   log P(x') = o_1[x'] + o_2[x'] - logsumexp_x (o_1[x] + o_2[x]),  o_k[x] = logsumexp_{C_k(x)} pred_k.

Recursions inside one jax.lax.scan:
  dense  - the PyTorch computation: [N] beliefs, logsumexp over all N sources.
  block  - the block-sparse primitive of SynapticSage/cscg_toolkit (jax/chmm_jax/message_passing.forward): the belief
           is carried only on C(x_t) and the rows log T[a, C(x_t), :] are sliced from a padded log T with
           lax.dynamic_slice (M = max clones per observation). Monolith: destinations sliced to C(x_{t+1}) as well
           ([M, M] block). Product: all destinations are kept ([M, N]), because o_k needs the full observation predictive.
           Exact: clones outside C(x_t) carry zero belief.

Standalone (numpy, jax, optax only).
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time

import numpy as np

NEG = -1.0e10


def build(P, dt, variant):
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.scipy.special import logsumexp

    arm = str(P["arm"])
    K = int(P["n_layers"])
    x = np.asarray(P["x"]); a = np.asarray(P["a"]); n_trans = len(a)
    n_obs = int(P["n_obs"])
    X = jnp.asarray(x, dtype=jnp.int32); A = jnp.asarray(a, dtype=jnp.int32)
    layers = []
    for k in range(K):
        co = np.asarray(P[f"clone_obs_{k}"])
        counts = np.bincount(co, minlength=n_obs); starts = np.r_[0, np.cumsum(counts)][:-1]
        assert np.array_equal(co, np.repeat(np.arange(n_obs), counts)), "clones must be contiguous per observation"
        layers.append(dict(N=len(co), M=int(counts.max()), C=jnp.asarray(counts, dtype=jnp.int32),
                           S=jnp.asarray(starts, dtype=jnp.int32), log_c=jnp.asarray(np.log(np.maximum(counts, 1)), dtype=dt),
                           mask=jnp.asarray(np.where(np.arange(n_obs)[:, None] == co[None, :], 0., NEG), dtype=dt)))

    def init(k):
        L = layers[k]
        if variant == "dense":
            return jnp.maximum(L["mask"][X[0]] - L["log_c"][X[0]], NEG)
        return jnp.where(jnp.arange(L["M"]) < L["C"][X[0]], -L["log_c"][X[0]], NEG)

    def pad(log_T, M):
        return jnp.pad(log_T, ((0, 0), (0, M - 1), (0, M - 1)), constant_values=NEG)

    def advance(k, log_T, alpha, act, xs, xn, full):
        """Returns (pred over destinations, o[n_obs] or None, new alpha). full: keep all destinations (product)."""
        L = layers[k]; M = L["M"]; ar = jnp.arange(M)
        if variant == "dense":
            pred = logsumexp(alpha[:, None] + log_T[act], axis=0)                       # [N]
            o = logsumexp(pred[None, :] + L["mask"], axis=1) if full else None          # [n_obs]
            post = pred + L["mask"][xn]
            lp = logsumexp(post)
            return lp, o, post - lp
        valid_i = ar < L["C"][xs]; valid_j = ar < L["C"][xn]
        a_src = jnp.where(valid_i, alpha, NEG)
        if not full:
            block = lax.dynamic_slice(log_T[act], (L["S"][xs], L["S"][xn]), (M, M))
            block = jnp.where(valid_i[:, None] & valid_j[None, :], block, NEG)
            pred = jnp.where(valid_j, logsumexp(a_src[:, None] + block, axis=0), NEG)
            lp = logsumexp(pred)
            return lp, None, jnp.where(valid_j, pred - lp, NEG)
        rows = lax.dynamic_slice(log_T[act], (L["S"][xs], jnp.int32(0)), (M, L["N"] + M - 1))      # [M, N + pad]
        rows = jnp.where(valid_i[:, None], rows, NEG)
        pred = logsumexp(a_src[:, None] + rows, axis=0)                                  # [N + pad]; pad entries ~NEG
        o = logsumexp(pred[None, :L["N"]] + L["mask"], axis=1)                          # [n_obs]
        nxt = lax.dynamic_slice(pred, (L["S"][xn],), (M,))
        return o[xn], o, jnp.where(valid_j, nxt - o[xn], NEG)

    def loss_fn(params):
        logs = [jax.nn.log_softmax(W, axis=-1) for W in params]
        if variant == "block":
            logs = [pad(lT, L["M"]) for lT, L in zip(logs, layers)]
        full = arm != "monolithic"

        def step(carry, inp):
            act, xs, xn = inp
            outs = [advance(k, logs[k], carry[k], act, xs, xn, full) for k in range(K)]
            if arm == "monolithic":
                lp = outs[0][0]
            else:
                joint = outs[0][1] + outs[1][1]
                lp = joint[xn] - logsumexp(joint)
            return tuple(o[2] for o in outs), lp
        _, lps = lax.scan(step, tuple(init(k) for k in range(K)), (A, X[:-1], X[1:]))
        return -lps.sum() / n_trans

    return loss_fn, layers, n_trans


def flat(params):
    return np.concatenate([np.asarray(p, dtype=np.float64).ravel() for p in params])


def unflat(v, shapes):
    out, i = [], 0
    for s in shapes:
        n = int(np.prod(s)); out.append(np.asarray(v[i:i + n]).reshape(s)); i += n
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--problem", required=True)
    p.add_argument("--dtype", choices=["float32", "float64"], required=True)
    p.add_argument("--variant", choices=["dense", "block"], required=True)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--record", type=int, nargs="+", default=[0, 10, 50, 100])
    p.add_argument("--gradient-points", default=None, help="npz of reference flat parameter vectors at which to report gradients")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    import jax
    if args.dtype == "float64":
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import optax

    dt = jnp.float64 if args.dtype == "float64" else jnp.float32
    P = np.load(args.problem)
    loss_fn, layers, n_trans = build(P, dt, args.variant)
    shapes = [tuple(P[f"W0_{k}"].shape) for k in range(int(P["n_layers"]))]
    params0 = [jnp.asarray(P[f"W0_{k}"], dtype=dt) for k in range(len(shapes))]
    opt = optax.adam(float(P["learning_rate"]), b1=0.9, b2=0.999, eps=1e-7)

    def update(params, state):
        loss, g = jax.value_and_grad(loss_fn)(params)
        u, state = opt.update(g, state, params)
        params = optax.apply_updates(params, u)
        ok = jnp.isfinite(loss) & jnp.all(jnp.asarray([jnp.all(jnp.isfinite(x)) for x in g]))
        return params, state, loss, ok

    state0 = opt.init(params0)
    comp = {}
    t = time.perf_counter(); f_loss = jax.jit(loss_fn).lower(params0).compile(); comp["forward"] = time.perf_counter() - t
    t = time.perf_counter(); f_vg = jax.jit(jax.value_and_grad(loss_fn)).lower(params0).compile(); comp["forward_backward"] = time.perf_counter() - t
    t = time.perf_counter(); f_upd = jax.jit(update).lower(params0, state0).compile(); comp["iteration"] = time.perf_counter() - t

    for _ in range(2):                                  # warm-up (excluded)
        f_loss(params0).block_until_ready(); jax.block_until_ready(f_vg(params0)); jax.block_until_ready(f_upd(params0, state0))
    reps = 10
    t = time.perf_counter()
    for _ in range(reps):
        f_loss(params0).block_until_ready()
    fwd = (time.perf_counter() - t) / reps
    t = time.perf_counter()
    for _ in range(reps):
        jax.block_until_ready(f_vg(params0))
    fb = (time.perf_counter() - t) / reps

    params, state = params0, state0
    rec = {0: flat(params0)}
    losses, times, unstable = [], [], None
    for it in range(1, args.iterations + 1):
        t = time.perf_counter()
        params, state, loss, ok = f_upd(params, state)
        loss = float(loss.block_until_ready())
        times.append(time.perf_counter() - t); losses.append(loss)
        if not bool(ok) and unstable is None:
            unstable = it
        if it in args.record:
            rec[it] = flat(params)

    grads = {}
    if args.gradient_points:
        G = np.load(args.gradient_points)
        for k in G.files:
            l, g = f_vg([jnp.asarray(w, dtype=dt) for w in unflat(G[k], shapes)])
            grads[k] = flat(g); grads[f"{k}_loss"] = np.asarray(float(l))

    steady = np.asarray(times[1:]) if len(times) > 1 else np.asarray(times)
    summary = dict(backend=f"jax_cpu_{args.dtype}_{args.variant}", arm=str(P["arm"]), jax=jax.__version__, optax=optax.__version__,
                   device=str(jax.devices()[0]), states=[L["N"] for L in layers], max_block=[L["M"] for L in layers],
                   transitions=n_trans, compile_seconds=comp, forward_seconds=fwd, forward_backward_seconds=fb,
                   backward_seconds=fb - fwd, iteration_seconds_mean=float(steady.mean()),
                   iteration_seconds_median=float(np.median(steady)), iteration_seconds_first=times[0],
                   iterations_per_second=float(1 / steady.mean()), transitions_per_second=float(n_trans / steady.mean()),
                   adam_steps=args.iterations, first_nonfinite_iteration=unstable,
                   peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)
    np.savez(args.out, losses=np.asarray(losses), times=np.asarray(times),
             **{f"W_{k}": v for k, v in rec.items()}, **{f"grad_{k}": v for k, v in grads.items()})
    with open(args.out.replace(".npz", ".json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary), file=sys.stdout, flush=True)


if __name__ == "__main__":
    main()
