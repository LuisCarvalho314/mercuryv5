"""Reduced jax-mps profile: per batch size B, compile (timed alone), 5 warm-up iterations (individually timed),
10 measured iterations (individually synchronised, and pipelined with one synchronisation), one fused call of 10
Adam iterations (lax.scan over iterations). B identical models from the same initial logits; float32 losses are
checked against the float64 CPU reference with a relative tolerance (default 1e-4: float32 rounding accumulated over
4,999 filtering steps and the Adam trajectory; PyTorch CPU float32 drifted 5.8e-6 over 100 iterations).

JAX_PLATFORMS=mps [JAX_MPS_ASYNC_DISPATCH=1] <jax-mps venv>/bin/python scripts/jax_mps_quick_profile.py \
    --problem problem.npz --reference-losses ref_losses.npy --out quick.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--problem", required=True)
    p.add_argument("--reference-losses", required=True)
    p.add_argument("--batches", type=int, nargs="+", default=[1, 32, 128])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--measure", type=int, default=10)
    p.add_argument("--fused", type=int, default=10)
    p.add_argument("--tolerance", type=float, default=1e-4)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    import jax
    jax.config.update("jax_default_matmul_precision", "highest")
    import jax.numpy as jnp
    import optax
    from jax import lax
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import jax_cscg_offline as jc

    P = np.load(args.problem); ref = np.load(args.reference_losses)
    loss_fn, _, _ = jc.build(P, jnp.float32, "block")
    opt = optax.adam(float(P["learning_rate"]), b1=0.9, b2=0.999, eps=1e-7)
    W0 = np.asarray(P["W0_0"])

    def one(c, _):
        prm, st = c
        l, g = jax.value_and_grad(loss_fn)(prm)
        u, st = opt.update(g, st, prm)
        return (optax.apply_updates(prm, u), st), l

    sync = jax.block_until_ready
    out = dict(platform=jax.default_backend(), devices=[str(d) for d in jax.devices()], jax=jax.__version__,
               async_dispatch=os.environ.get("JAX_MPS_ASYNC_DISPATCH", "0"), tolerance=args.tolerance, batches={})
    for B in args.batches:
        r = {}
        params = [jnp.asarray(np.stack([W0] * B), dtype=jnp.float32)]
        st0 = jax.vmap(opt.init)(params)
        f = jax.jit(jax.vmap(lambda a, b: one((a, b), None)))
        t = time.perf_counter(); fc = f.lower(params, st0).compile(); r["compile_s"] = time.perf_counter() - t
        prm, st, losses, warm = params, st0, [], []
        for _ in range(args.warmup):
            t = time.perf_counter(); (prm, st), l = fc(prm, st); sync(prm); warm.append(time.perf_counter() - t)
            losses.append(np.asarray(l))
        snap = (prm, st)
        meas = []
        for _ in range(args.measure):
            t = time.perf_counter(); (prm, st), l = fc(prm, st); sync(prm); meas.append(time.perf_counter() - t)
            losses.append(np.asarray(l))
        prm, st = snap
        t = time.perf_counter()
        for _ in range(args.measure):
            (prm, st), _ = fc(prm, st)
        sync(prm); pipe = (time.perf_counter() - t) / args.measure
        devs = sorted({d.platform for d in prm[0].devices()})
        L = np.stack(losses); n = len(L)
        err = float(np.max(np.abs(L - ref[:n, None]) / ref[:n, None]))
        fk = jax.jit(jax.vmap(lambda a, b: lax.scan(one, (a, b), None, length=args.fused)))
        t = time.perf_counter(); fkc = fk.lower(params, st0).compile(); fcomp = time.perf_counter() - t
        t = time.perf_counter(); (pk, sk), lk = fkc(params, st0); sync(pk); ffirst = time.perf_counter() - t
        t = time.perf_counter(); (pk, sk), _ = fkc(pk, sk); sync(pk); fsteady = time.perf_counter() - t
        LK = np.asarray(lk).T; ferr = float(np.max(np.abs(LK - ref[:args.fused, None]) / ref[:args.fused, None])); assert LK.shape == (args.fused, B)
        r.update(warmup_s=warm, measured_sync_s=meas, measured_sync_mean_s=float(np.mean(meas)),
                 measured_sync_median_s=float(np.median(meas)), measured_pipelined_mean_s=pipe,
                 model_updates_per_s=B / min(pipe, float(np.median(meas))),
                 fused_compile_s=fcomp, fused_first_call_s=ffirst, fused_steady_call_s=fsteady,
                 fused_per_iteration_s=fsteady / args.fused, fused_model_updates_per_s=B * args.fused / fsteady,
                 loss_rel_err_max=err, fused_loss_rel_err_max=ferr, within_tolerance=bool(err < args.tolerance and ferr < args.tolerance),
                 finite=bool(np.isfinite(L).all()), result_platforms=devs)
        out["batches"][B] = r
        print(json.dumps(dict(B=B, compile=round(r["compile_s"], 3), warmup=[round(v, 3) for v in warm],
                              sync_median=round(r["measured_sync_median_s"], 3), pipelined=round(pipe, 3),
                              updates_per_s=round(r["model_updates_per_s"], 2), fused_per_it=round(r["fused_per_iteration_s"], 3),
                              err=f"{err:.1e}", fused_err=f"{ferr:.1e}", ok=r["within_tolerance"], device=devs)), flush=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
