"""Compatibility suite for JAX GPU plugins on Apple Silicon (jax-mps, jax-metallib, applejax, jax-metal).

Every check runs in a fresh subprocess (a plugin abort is attributed to that check, not to the suite) with
JAX_PLATFORMS set to the GPU platform ONLY, so no CPU backend exists to fall back to; each check also asserts that
its result lives on a non-CPU device. float32 on the GPU; matmul precision 'highest' (no implicit reduced precision).
References are NumPy float64 (elementwise checks) and the JAX CPU float64 CSCG loss / gradient (5,000-step scan).

Driver:  <plugin-venv>/bin/python scripts/jax_backend_compat.py --platform mps --reference ref.npz --problem problem.npz --out compat.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback

CHECKS = ["devices", "jit", "scan", "vmap", "value_and_grad", "logsumexp", "gather", "scatter", "masked_reduction",
          "optax_adam", "scan_grad_5000_dense", "scan_grad_5000_block", "adam_iteration_block", "vmap_scan_grad_block",
          "multi_step_fori"]


def run_check(name, args):
    import numpy as np
    import jax
    jax.config.update("jax_default_matmul_precision", "highest")
    import jax.numpy as jnp
    from jax.scipy.special import logsumexp

    rng = np.random.default_rng(0)
    out = {}

    def on_gpu(x):
        devs = {d.platform for leaf in jax.tree_util.tree_leaves(x) for d in leaf.devices()}
        out["result_platforms"] = sorted(devs)
        assert devs and "cpu" not in devs, f"result on {devs}"

    def close(a, b, tol):
        err = float(np.max(np.abs(np.asarray(a, dtype=np.float64) - b)) / max(1e-30, float(np.max(np.abs(b)))))
        out["rel_err"] = err
        assert err < tol, f"relative error {err:.2e} >= {tol:.0e}"

    if name == "devices":
        out.update(devices=[str(d) for d in jax.devices()], default_backend=jax.default_backend(), jax=jax.__version__)
        assert jax.default_backend() != "cpu"
        x = jnp.ones(3); on_gpu(x)
    elif name == "jit":
        f = jax.jit(lambda x: jnp.tanh(x @ x.T) * 2 + 1)
        x = rng.normal(size=(64, 64)).astype(np.float32); y = f(x); on_gpu(y)
        close(y, np.tanh(x.astype(np.float64) @ x.T.astype(np.float64)) * 2 + 1, 1e-5)
    elif name == "scan":
        x = rng.normal(size=1000).astype(np.float32)
        y = jax.jit(lambda v: jax.lax.scan(lambda c, e: (c * 0.99 + e, c), 0., v))(x); on_gpu(y)
        ref = []; c = 0.
        for e in x.astype(np.float64):
            ref.append(c); c = c * 0.99 + e
        close(y[1], np.asarray(ref), 1e-4)
    elif name == "vmap":
        x = rng.normal(size=(8, 32, 32)).astype(np.float32)
        y = jax.jit(jax.vmap(lambda m: jnp.linalg.norm(m @ m, axis=-1)))(x); on_gpu(y)
        close(y, np.linalg.norm(np.einsum("bij,bjk->bik", x.astype(np.float64), x.astype(np.float64)), axis=-1), 1e-5)
    elif name == "value_and_grad":
        x = rng.normal(size=50).astype(np.float32)
        v, g = jax.jit(jax.value_and_grad(lambda w: jnp.sum(jnp.sin(w) ** 2)))(x); on_gpu(g)
        close(g, np.sin(2 * x.astype(np.float64)), 1e-5)
    elif name == "logsumexp":
        x = (rng.normal(size=(16, 40)) * 5).astype(np.float32); x[:, 10:] = -1e10
        y = jax.jit(lambda v: logsumexp(v, axis=1))(x); on_gpu(y)
        close(y, np.log(np.exp(x[:, :10].astype(np.float64)).sum(1)), 1e-5)
    elif name == "gather":
        T = rng.normal(size=(4, 40, 40)).astype(np.float32); idx = rng.integers(0, 4, 500); rows = rng.integers(0, 40, 500)
        y = jax.jit(lambda t, a, r: t[a, r])(T, idx, rows); on_gpu(y)
        close(y, T[idx, rows].astype(np.float64), 0)
        s = jax.jit(lambda t, i: jax.lax.dynamic_slice(t, (i, jnp.int32(3)), (5, 7)))(T[0], jnp.int32(11)); on_gpu(s)
        close(s, T[0, 11:16, 3:10].astype(np.float64), 0)
    elif name == "scatter":
        x = np.zeros(40, np.float32); idx = rng.integers(0, 40, 200); v = rng.normal(size=200).astype(np.float32)
        y = jax.jit(lambda z, i, u: z.at[i].add(u))(x, idx, v); on_gpu(y)
        ref = np.zeros(40); np.add.at(ref, idx, v.astype(np.float64)); close(y, ref, 1e-5)
    elif name == "masked_reduction":
        x = rng.normal(size=(64, 40)).astype(np.float32); m = rng.random((64, 40)) > 0.5
        y = jax.jit(lambda v, k: jnp.where(k, v, 0.).sum(1) + jnp.where(k, v, -jnp.inf).max(1))(x, m); on_gpu(y)
        close(y, np.where(m, x, 0).sum(1) + np.where(m, x, -np.inf).max(1), 1e-5)
    elif name == "optax_adam":
        import optax
        opt = optax.adam(0.01, b1=0.9, b2=0.999, eps=1e-7)
        w = rng.normal(size=100).astype(np.float32); st = opt.init(jnp.asarray(w))
        g = rng.normal(size=100).astype(np.float32)

        @jax.jit
        def upd(w, st):
            u, st = opt.update(jnp.asarray(g), st, w)
            return optax.apply_updates(w, u), st
        w2, _ = upd(jnp.asarray(w), st); on_gpu(w2)
        mhat = g.astype(np.float64); vhat = mhat ** 2
        close(w2, w - 0.01 * mhat / (np.sqrt(vhat) + 1e-7), 1e-5)
    else:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import jax_cscg_offline as jc
        P = np.load(args.problem); R = np.load(args.reference)
        variant = "dense" if "dense" in name else "block"
        loss_fn, layers, _ = jc.build(P, jnp.float32, variant)
        K = int(P["n_layers"]); params = [jnp.asarray(P[f"W0_{k}"], dtype=jnp.float32) for k in range(K)]
        if name.startswith("scan_grad_5000"):
            t = time.perf_counter(); f = jax.jit(jax.value_and_grad(loss_fn)).lower(params).compile(); out["compile_s"] = time.perf_counter() - t
            l, g = f(params); jax.block_until_ready(g); on_gpu(g)
            t = time.perf_counter(); l, g = f(params); jax.block_until_ready(g); out["seconds"] = time.perf_counter() - t
            out["loss_rel_err"] = abs(float(l) - float(R["loss"])) / abs(float(R["loss"]))
            gr = jc.flat(g)
            out["grad_rel_err"] = float(np.linalg.norm(gr - R["grad"]) / np.linalg.norm(R["grad"]))
            out["finite"] = bool(np.isfinite(gr).all())
            assert out["finite"] and out["loss_rel_err"] < 1e-4 and out["grad_rel_err"] < 1e-3, out
        elif name == "adam_iteration_block":
            import optax
            opt = optax.adam(float(P["learning_rate"]), b1=0.9, b2=0.999, eps=1e-7)

            @jax.jit
            def upd(p, s):
                l, g = jax.value_and_grad(loss_fn)(p)
                u, s = opt.update(g, s, p)
                return optax.apply_updates(p, u), s, l
            p, s = params, opt.init(params)
            for _ in range(3):
                p, s, l = upd(p, s)
            jax.block_until_ready(p); on_gpu(p)
            out["losses_vs_ref"] = float(l), float(R["loss3"])
            out["loss_rel_err"] = abs(float(l) - float(R["loss3"])) / float(R["loss3"])
            assert out["loss_rel_err"] < 1e-4, out
        elif name == "vmap_scan_grad_block":
            B = 4
            stacked = [jnp.stack([w] * B) for w in params]
            vg = jax.jit(jax.vmap(jax.value_and_grad(loss_fn)))
            l, g = vg(stacked); jax.block_until_ready(g); on_gpu(g)
            out["loss_rel_err"] = float(np.max(np.abs(np.asarray(l) - float(R["loss"]))) / float(R["loss"]))
            assert out["loss_rel_err"] < 1e-4, out
        elif name == "multi_step_fori":
            import optax
            opt = optax.adam(float(P["learning_rate"]), b1=0.9, b2=0.999, eps=1e-7)

            def one(c, _):
                p, s = c
                l, g = jax.value_and_grad(loss_fn)(p)
                u, s = opt.update(g, s, p)
                return (optax.apply_updates(p, u), s), l
            f = jax.jit(lambda p, s: jax.lax.scan(one, (p, s), None, length=3))
            (p, s), ls = f(params, opt.init(params)); jax.block_until_ready(p); on_gpu(p)
            out["loss_rel_err"] = abs(float(ls[-1]) - float(R["loss3"])) / float(R["loss3"])
            assert out["loss_rel_err"] < 1e-4, out
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--platform", required=True)
    p.add_argument("--problem", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--check")
    p.add_argument("--timeout", type=int, default=900)
    args = p.parse_args()
    if args.check:
        try:
            res = dict(ok=True, **run_check(args.check, args))
        except Exception as e:  # noqa: BLE001
            res = dict(ok=False, error=f"{type(e).__name__}: {e}"[:2000], traceback=traceback.format_exc()[-3000:])
        print("RESULT " + json.dumps(res), flush=True)
        return
    env = {**os.environ, "JAX_PLATFORMS": args.platform}
    results = {}
    for c in CHECKS:
        t = time.perf_counter()
        try:
            r = subprocess.run([sys.executable, os.path.abspath(__file__), "--platform", args.platform, "--problem", args.problem,
                                "--reference", args.reference, "--out", args.out, "--check", c],
                               capture_output=True, text=True, timeout=args.timeout, env=env)
            line = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
            res = json.loads(line[-1][7:]) if line else dict(ok=False, error=f"process exited {r.returncode} without a result",
                                                             stderr_tail=r.stderr[-3000:])
        except subprocess.TimeoutExpired:
            res = dict(ok=False, error=f"timeout after {args.timeout}s")
        res["wall_s"] = time.perf_counter() - t
        results[c] = res
        print(f"{c:24s} {'OK ' if res['ok'] else 'FAIL'} {res.get('error', '')[:160]}", flush=True)
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
