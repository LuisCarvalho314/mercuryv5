"""Aggregate throughput of B independent CSCG models trained together (jax.vmap over parameters, data and Adam state).

One compiled function = one full-sequence Adam iteration for all B models (filtering, value_and_grad, Optax Adam).
Optionally k consecutive iterations per compiled call (lax.scan over iterations: identical trajectory).
Models differ by their initial logits (independent perturbations of the problem's W0); data = the problem trajectory.

<venv>/bin/python scripts/jax_batched_throughput.py --problem problem.npz --dtype float32 --variants dense block \
    --batches 1 4 8 16 32 --out throughput.json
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
    p.add_argument("--dtype", choices=["float32", "float64"], required=True)
    p.add_argument("--variants", nargs="+", default=["dense", "block"])
    p.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    p.add_argument("--steps-per-call", type=int, nargs="+", default=[1])
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    import jax
    if args.dtype == "float64":
        jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_default_matmul_precision", "highest")
    import jax.numpy as jnp
    import optax
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import jax_cscg_offline as jc

    dt = jnp.float64 if args.dtype == "float64" else jnp.float32
    P = np.load(args.problem)
    K = int(P["n_layers"])
    rng = np.random.default_rng(0)
    opt = optax.adam(float(P["learning_rate"]), b1=0.9, b2=0.999, eps=1e-7)
    rows = []
    for variant in args.variants:
        loss_fn, _, n_trans = jc.build(P, dt, variant)

        def one(c, _):
            prm, st = c
            l, g = jax.value_and_grad(loss_fn)(prm)
            u, st = opt.update(g, st, prm)
            return (optax.apply_updates(prm, u), st), l

        for k in args.steps_per_call:
            def many(prm, st):
                return jax.lax.scan(one, (prm, st), None, length=k)
            for B in args.batches:
                params = [jnp.asarray(np.stack([P[f"W0_{j}"] + 0.01 * rng.normal(size=P[f"W0_{j}"].shape) for _ in range(B)]), dtype=dt)
                          for j in range(K)]
                f = jax.jit(jax.vmap(many))
                st = jax.vmap(opt.init)(params)
                try:
                    t = time.perf_counter(); fc = f.lower(params, st).compile(); comp = time.perf_counter() - t
                    (prm, s2), ls = fc(params, st); jax.block_until_ready(prm)                       # warm-up
                    calls = max(1, args.iterations // k)
                    t = time.perf_counter()
                    for _ in range(calls):
                        (prm, s2), ls = fc(prm, s2)
                    jax.block_until_ready(prm)
                    el = time.perf_counter() - t
                    its = calls * k
                    ok = bool(np.isfinite(np.asarray(ls)).all())
                    row = dict(variant=variant, batch=B, steps_per_call=k, compile_s=comp, seconds_per_iteration=el / its,
                               model_updates_per_s=B * its / el, transitions_per_s=B * its * n_trans / el, finite=ok,
                               device=str(prm[0].devices()), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)
                except Exception as e:  # noqa: BLE001
                    row = dict(variant=variant, batch=B, steps_per_call=k, error=f"{type(e).__name__}: {e}"[:500])
                rows.append(row)
                print(json.dumps(row), flush=True)
    with open(args.out, "w") as fh:
        json.dump(rows, fh, indent=2)


if __name__ == "__main__":
    main()
