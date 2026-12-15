"""Latency decomposition of the offline grad-CSCG Adam iteration on a JAX GPU plugin (jax-mps).

Model: GT-sized monolith (problem.npz), block-sparse recursion, float32, B identical models (vmap) started from the
SAME initial logits, so every model's loss trajectory must equal the float64 CPU reference (--reference-losses).

Measured per batch size B:
  compile_s           lower + compile of the one-iteration function (no execution)
  first_exec_s        first execution after compilation (synchronised)
  iter_2_21_s         20 individually synchronised iterations
  steady_sync_*       iterations 21-100, each synchronised: mean, median
  steady_pipelined_s  iterations 21-100 dispatched back to back, ONE synchronisation at the end (mean per iteration)
  dispatch_s          host time for a call to return without synchronising (median over steady iterations)
  fused[k]            k = 10, 50, 100 Adam iterations inside one compiled call (lax.scan over iterations; identical
                      trajectory): compile, first call, steady per-iteration time
Per-timestep microbenchmarks (B given), scan length T in (100, 1000, 5000):
  trivial   carry + 1 (loop machinery only)
  forward   the CSCG filtering step (loss only)
  grad      value_and_grad of the CSCG loss
  slope (s / step) and intercept (s) by least squares; and
  parallel  the same per-step arithmetic for all T steps at once with no recurrence (vmap over time): a lower bound
            on the arithmetic cost of one forward pass.

<plugin venv>/bin/python scripts/jax_mps_latency_profile.py --problem problem.npz --reference-losses ref_losses.npy \
    --batches 1 8 32 128 --out profile.json
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--problem", required=True)
    p.add_argument("--reference-losses", required=True)
    p.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32, 128])
    p.add_argument("--fused", type=int, nargs="+", default=[10, 50, 100])
    p.add_argument("--micro-batches", type=int, nargs="+", default=[1, 32])
    p.add_argument("--variant", default="block")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    import jax
    jax.config.update("jax_default_matmul_precision", "highest")
    import jax.numpy as jnp
    import optax
    from jax import lax
    from jax.scipy.special import logsumexp
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import jax_cscg_offline as jc

    dt = jnp.float32
    P = np.load(args.problem)
    ref = np.load(args.reference_losses)
    loss_fn, layers, n_trans = jc.build(P, dt, args.variant)
    opt = optax.adam(float(P["learning_rate"]), b1=0.9, b2=0.999, eps=1e-7)
    W0 = np.asarray(P["W0_0"])
    res = dict(platform=jax.default_backend(), devices=[str(d) for d in jax.devices()], jax=jax.__version__,
               async_dispatch=os.environ.get("JAX_MPS_ASYNC_DISPATCH", "0"), variant=args.variant, batches={})

    def one(c, _):
        prm, st = c
        l, g = jax.value_and_grad(loss_fn)(prm)
        u, st = opt.update(g, st, prm)
        return (optax.apply_updates(prm, u), st), l

    def on_gpu(x):
        devs = {d.platform for leaf in jax.tree_util.tree_leaves(x) for d in leaf.devices()}
        assert "cpu" not in devs, devs
        return sorted(devs)

    def sync(x):
        jax.block_until_ready(x)

    for B in args.batches:
        r = {}
        params = [jnp.asarray(np.stack([W0] * B), dtype=dt)]
        st0 = jax.vmap(opt.init)(params)
        step = jax.jit(jax.vmap(lambda prm, st: one((prm, st), None)))
        t = time.perf_counter(); fc = step.lower(params, st0).compile(); r["compile_s"] = time.perf_counter() - t
        prm, st = params, st0
        losses = []
        t = time.perf_counter(); (prm, st), l = fc(prm, st); sync(prm); r["first_exec_s"] = time.perf_counter() - t
        losses.append(np.asarray(l))
        r["platforms"] = on_gpu(prm)
        it = []
        for _ in range(20):                                   # iterations 2..21, each synchronised
            t = time.perf_counter(); (prm, st), l = fc(prm, st); sync(prm); it.append(time.perf_counter() - t)
            losses.append(np.asarray(l))
        r["iter_2_21_s"] = it
        snap = (prm, st)
        # iterations 22..100 individually synchronised (+ dispatch time = return of the call before sync)
        sy, disp = [], []
        for _ in range(79):
            t = time.perf_counter(); (prm, st), l = fc(prm, st); t1 = time.perf_counter(); sync(prm)
            sy.append(time.perf_counter() - t); disp.append(t1 - t)
            losses.append(np.asarray(l))
        r["iter_22_100_sync_s"] = sy
        r["steady_sync_mean_s"] = float(np.mean(sy)); r["steady_sync_median_s"] = float(np.median(sy))
        r["dispatch_median_s"] = float(np.median(disp))
        L = np.stack(losses)                                  # [100, B]
        r["loss_rel_err_max"] = float(np.max(np.abs(L - ref[:100, None]) / ref[:100, None]))
        r["loss_spread_across_models"] = float(np.max(L.max(1) - L.min(1)))
        r["finite"] = bool(np.isfinite(L).all())
        # same 79 iterations, pipelined: ONE synchronisation at the end
        prm, st = snap
        t = time.perf_counter()
        for _ in range(79):
            (prm, st), l = fc(prm, st)
        sync(prm); r["steady_pipelined_mean_s"] = (time.perf_counter() - t) / 79
        # fused iterations inside one compiled call
        r["fused"] = {}
        for k in args.fused:
            f = jax.jit(jax.vmap(lambda a, b, k=k: lax.scan(one, (a, b), None, length=k)))
            t = time.perf_counter(); fk = f.lower(params, st0).compile(); ck = time.perf_counter() - t
            t = time.perf_counter(); (pk, sk), lk = fk(params, st0); sync(pk); first = time.perf_counter() - t
            ok = float(np.max(np.abs(np.asarray(lk).T - ref[:k]) / ref[:k]))       # lk [B, k]
            t = time.perf_counter(); (pk, sk), _ = fk(pk, sk); sync(pk); steady = time.perf_counter() - t
            r["fused"][k] = dict(compile_s=ck, first_call_s=first, steady_call_s=steady, per_iteration_s=steady / k,
                                 loss_rel_err_max=ok, platforms=on_gpu(pk))
        r["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
        res["batches"][B] = r
        print(json.dumps(dict(B=B, compile=r["compile_s"], first=r["first_exec_s"], it2=it[0], it21=it[-1],
                              steady_sync_median=r["steady_sync_median_s"], pipelined=r["steady_pipelined_mean_s"],
                              dispatch=r["dispatch_median_s"], err=r["loss_rel_err_max"],
                              fused={k: v["per_iteration_s"] for k, v in r["fused"].items()})), flush=True)

    # ------------------------------------------------------------------ per-timestep microbenchmarks
    L0 = layers[0]
    x = np.asarray(P["x"]); a = np.asarray(P["a"])
    res["micro"] = {}
    for B in args.micro_batches:
        W = jnp.asarray(np.stack([W0] * B), dtype=dt)
        rows = {}
        for T in (100, 1000, 5000):
            Pt = dict(P); Pt["x"] = x[:T + 1]; Pt["a"] = a[:T]
            lf, _, _ = jc.build(Pt, dt, args.variant)
            fns = dict(trivial=jax.jit(jax.vmap(lambda w, T=T: lax.scan(lambda c, _: (c + 1., None), w[0, 0, 0], None, length=T)[0])),
                       forward=jax.jit(jax.vmap(lambda w, lf=lf: lf([w]))),
                       grad=jax.jit(jax.vmap(jax.value_and_grad(lambda w, lf=lf: lf([w])))))
            for name, f in fns.items():
                fcm = f.lower(W).compile(); sync(fcm(W))
                times = []
                for _ in range(5):
                    t = time.perf_counter(); sync(fcm(W)); times.append(time.perf_counter() - t)
                rows.setdefault(name, {})[T] = float(np.median(times))
        # arithmetic without recurrence: one block step for all T = 5000 steps at once (vmap over time)
        M = L0["M"]; S = L0["S"]; C = L0["C"]; ar = jnp.arange(M)
        X = jnp.asarray(x, jnp.int32); A = jnp.asarray(a, jnp.int32)

        def par(w):
            log_T = jnp.pad(jax.nn.log_softmax(w, -1), ((0, 0), (0, M - 1), (0, M - 1)), constant_values=jc.NEG)
            alpha = jnp.zeros((M,), dt)

            def body(act, xs, xn):
                block = lax.dynamic_slice(log_T[act], (S[xs], S[xn]), (M, M))
                vi = ar < C[xs]; vj = ar < C[xn]
                block = jnp.where(vi[:, None] & vj[None, :], block, jc.NEG)
                pred = jnp.where(vj, logsumexp(jnp.where(vi, alpha, jc.NEG)[:, None] + block, axis=0), jc.NEG)
                return logsumexp(pred)
            return -jax.vmap(body)(A, X[:-1], X[1:]).sum()
        fp = jax.jit(jax.vmap(par)).lower(W).compile(); sync(fp(W))
        fg = jax.jit(jax.vmap(jax.value_and_grad(par))).lower(W).compile(); sync(fg(W))
        tp, tg = [], []
        for _ in range(5):
            t = time.perf_counter(); sync(fp(W)); tp.append(time.perf_counter() - t)
            t = time.perf_counter(); sync(fg(W)); tg.append(time.perf_counter() - t)
        Ts = np.array([100, 1000, 5000])
        fit = {k: dict(zip(("slope_s_per_step", "intercept_s"), map(float, np.polyfit(Ts, [v[T] for T in Ts], 1)))) for k, v in rows.items()}
        res["micro"][B] = dict(times=rows, fit=fit, parallel_forward_5000_s=float(np.median(tp)),
                               parallel_grad_5000_s=float(np.median(tg)))
        print(json.dumps(dict(B=B, micro=fit, parallel_fwd=float(np.median(tp)), parallel_grad=float(np.median(tg)))), flush=True)
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()
