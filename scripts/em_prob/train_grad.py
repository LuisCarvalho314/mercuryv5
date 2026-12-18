"""Full-batch offline grad-CSCG training arms (level 23, seed 0, 19,999 transitions) -> <out>/runs_grad/<arm>/

Same study as train_em.py (same problem, initial tensor T_0, arms, teachers, EMA rule, pseudocount, checkpoint schedule),
with the EM M-step replaced by ONE Adam step per iteration on transition logits W, T = softmax(W), as in
src/mercury_runs/algorithms/cscg/torch_gradient.py (GradCSCG): W_0 = log T_0, standard Adam (b1 0.9, b2 0.999,
eps 1e-7, torch.optim.Adam semantics), loss per transition

  G(W) = [ data(log T) - kappa * sum log T ] / n
  nll     data = -sum_t log P(x_{t+1} | x_{<=t})                         (GradCSCG.window_term, full sequence)
  asym    data = sum_t KL(q^R_{t+1} || b_t T[a_t])  over C(x_{t+1})      (GradCSCG.jepa_term, rho = 1)
          b_t = the student's causal filter at the current iterate, FROZEN (GradCSCG's detached source beliefs),
          q^R = teacher full-trajectory smoothed posterior.

The gradient is evaluated exactly through the Fisher identity, dG/dlog T = -(C + kappa) / n with C the pair counts
(xi for nll, D for asym; em_core, validated against CHMM), then dG/dW = dG/dlog T - rowsum(dG/dlog T) * T.
validate_grad.py checks it against torch autodiff of GradCSCG itself. Iteration k = one Adam step; EMA teacher
R <- beta R + (1 - beta) T_new after every step (probability space), beta = 2^(-1/half-life).

<jax python> scripts/em_prob/train_grad.py --arm nll --iterations 20000 [--lr 0.01]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import em_core as ec  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from train_em import KAPPA, OUT, arm_config, schedule  # noqa: E402

B1, B2, EPS = 0.9, 0.999, 1e-7


def make_step(E, cfg, lr, qO=None):
    n = E.n; beta = cfg["beta"]

    def grad_W(W, R):
        T = jax.nn.softmax(W, -1); I = E.infer(T)
        if cfg["method"] == "nll":
            C = E.scatter(E.resp(I, I["q_next"])); nll = -I["logc"].sum() / n
            s = dict(nll=nll, map_objective=nll - KAPPA * jnp.sum(jnp.log(T)) / n)
        else:
            q = qO if cfg["teacher"] == "oracle" else E.infer(R)["q_next"]
            C = E.scatter(E.resp(I, q)); kl, nlls = E.kl_terms(I, q); total, nll = kl.sum() / n, nlls.sum() / n
            s = dict(nll=nll, total=total, latent=total - nll, surrogate_map_objective=total - KAPPA * jnp.sum(jnp.log(T)) / n)
        gl = -(C + KAPPA) / n
        return gl - gl.sum(-1, keepdims=True) * T, T, s

    def step(W, m, v, t, R):
        g, T, s = grad_W(W, R)
        t = t + 1; m = B1 * m + (1 - B1) * g; v = B2 * v + (1 - B2) * g * g
        W = W - lr / (1 - B1 ** t) * m / (jnp.sqrt(v) / jnp.sqrt(1 - B2 ** t) + EPS)
        Tn = jax.nn.softmax(W, -1)
        bc = jnp.clip(jnp.sum(jnp.sqrt(T * Tn), -1), 0., 1.)
        s = dict(s, step_fr=jnp.sqrt(jnp.sum((2 * jnp.arccos(bc)) ** 2)), step_maxabs=jnp.abs(Tn - T).max(),
                 grad_norm=jnp.sqrt(jnp.sum(g * g)), teacher_student_tv=0.5 * jnp.abs(R - T).sum(-1).mean())
        Rn = beta * R + (1 - beta) * Tn if cfg["teacher"] == "ema" else R
        return W, m, v, t, Rn, s
    return jax.jit(grad_W), jax.jit(step)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True); p.add_argument("--iterations", type=int, default=20000)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--out", default=str(OUT)); p.add_argument("--benchmark", type=int, default=0)
    args = p.parse_args()
    P = dict(np.load(Path(args.out) / "problem_seed=0.npz")); cfg = arm_config(args.arm)
    d = Path(args.out) / "runs_grad" / args.arm; d.mkdir(parents=True, exist_ok=True)
    L = ec.layout(P["x"], P["a"], P["clone_obs"]); E = ec.EM(L, kappa=KAPPA); n = E.n
    init = np.zeros(L.n_states); init[L.src[0][L.vsrc[0]]] = L.init[L.vsrc[0]]
    config = dict(arm=args.arm, **cfg, optimiser="Adam on logits W, T = softmax(W) (GradCSCG)", learning_rate=args.lr,
                  betas=[B1, B2], eps=EPS, kappa=KAPPA, iterations=args.iterations, transitions=n, observations=len(P["x"]),
                  loss="per transition: [data(log T) - kappa sum log T] / n; asym = KL(q^R || frozen-filter T), rho = 1",
                  initial_student="W0 = log T0 (softmax(W0) = T0 of the EM arms)", ema_space="probability",
                  ema_rule="R <- beta R + (1 - beta) softmax(W_new) after every Adam step",
                  initial_teacher="T_0" if cfg["teacher"] == "ema" else cfg["teacher"],
                  reference="src/mercury_runs/algorithms/cscg/torch_gradient.py GradCSCG", float="float64",
                  jax=jax.__version__, checkpoints=schedule(args.iterations))
    (d / "config.json").write_text(json.dumps(config, indent=1))
    qO = None
    if cfg["teacher"] == "oracle":
        qO = E.infer(jnp.asarray(ec.oracle_tensor(P["T_true"], P["pi"])))["q_next"]
    _, step = make_step(E, cfg, args.lr, qO)
    W = jnp.log(jnp.asarray(P["T0"])); m = jnp.zeros_like(W); v = jnp.zeros_like(W); t = jnp.zeros(()); R = jax.nn.softmax(W, -1)
    if cfg["teacher"] == "oracle":
        R = jnp.asarray(ec.oracle_tensor(P["T_true"], P["pi"]))
    start = 0
    saved = sorted(int(f.stem.split("=")[1]) for f in d.glob("iteration=*.npz"))
    if saved and not args.benchmark:
        start = saved[-1]; z = np.load(d / f"iteration={start}.npz")
        W, m, v, t, R = (jnp.asarray(z[k]) for k in ("W", "adam_m", "adam_v", "adam_t", "R"))
        lines = (d / "history.jsonl").read_text().splitlines() if (d / "history.jsonl").exists() else []
        lines = [l for l in lines if l.strip() and json.loads(l)["iteration"] < start]
        (d / "history.jsonl").write_text("".join(l + "\n" for l in lines))
    t0 = time.perf_counter(); comp = step.lower(W, m, v, t, R).compile(); compile_s = time.perf_counter() - t0
    if args.benchmark:
        out = comp(W, m, v, t, R); jax.block_until_ready(out[0]); t0 = time.perf_counter(); st = (W, m, v, t, R)
        for _ in range(args.benchmark):
            st = comp(*st)[:5]
        jax.block_until_ready(st[0]); per = (time.perf_counter() - t0) / args.benchmark
        print(json.dumps(dict(arm=args.arm, compile_seconds=compile_s, seconds_per_iteration=per,
                              projected_hours_20000=per * 20000 / 3600)), flush=True)
        return
    ckpts = set(config["checkpoints"]); log = (d / "history.jsonl").open("a"); started = time.perf_counter()

    def save(k, W, m, v, t, R, s):
        tmp = d / f".iteration={k}.tmp.npz"
        np.savez(tmp, T=np.asarray(jax.nn.softmax(W, -1)), W=np.asarray(W), adam_m=np.asarray(m), adam_v=np.asarray(v),
                 adam_t=np.asarray(t), R=np.asarray(R), init=init, iteration=k,
                 objectives=json.dumps({key: float(val) for key, val in (s or {}).items()}))
        os.replace(tmp, d / f"iteration={k}.npz")

    if start == 0:
        save(0, W, m, v, t, R, None)
    for k in range(start, args.iterations):
        W, m, v, t, R, s = comp(W, m, v, t, R)
        rec = {key: float(val) for key, val in s.items()}
        rec.update(iteration=k, seconds=time.perf_counter() - started)          # objectives of T_k (pre-update)
        if not np.isfinite(rec["nll"]):
            raise FloatingPointError(f"non-finite objective at iteration {k}")
        log.write(json.dumps(rec) + "\n")
        if k + 1 in ckpts:
            save(k + 1, W, m, v, t, R, rec); log.flush()
    log.close()
    (d / "done.json").write_text(json.dumps(dict(iterations=args.iterations, compile_seconds=compile_s,
                                                 train_seconds=time.perf_counter() - started), indent=1))


if __name__ == "__main__":
    main()
