"""Full-batch offline EM training arms (level 23, seed 0, 19,999 transitions) -> <out>/runs/<arm>/

Arms
  nll      conventional Baum-Welch EM:                 T' = rowNorm(sum_t xi_t(T) + kappa)
  imm      asymmetric EM, immediate teacher (beta = 0) T' = rowNorm(sum_t D_t(T; R = T) + kappa)   (== nll exactly)
  hlXXX    asymmetric EM, EMA teacher, half-life XXX EM iterations, beta = 2^(-1/XXX)
  oracle   asymmetric EM, stationary oracle teacher R = T_true[a, pi(c), pi(c')] (exact zeros kept)
D_t = f_t(i) T_ij q^R_{t+1}(j) / p_{t+1}(j): student causal filter f (detached, recomputed every E-step), teacher
full-trajectory smoothed posterior q^R (retrospective teacher). See em_core.py for the objective.

EMA teacher (as the Adam study): R_0 = T_0; after every EM iteration R <- beta R + (1 - beta) T_new, in PROBABILITY
space (not log-probabilities, not logits). The E-step of iteration k + 1 uses R_k.
Pseudocount kappa = 0.002 added to every count entry before row normalisation in every arm (a Dirichlet(1 + kappa)
MAP prior on each row: objective - (kappa / n) sum log T added to the NLL resp. the surrogate cross-entropy).

Every iteration processes the whole sequence. history.jsonl: one line per iteration (pre-update objectives of the
iterate T_k with teacher R_k, and the update size). Checkpoints iteration=K.npz: T (student), R (teacher), init
(initial-state distribution, fixed), iteration, objectives; config.json carries everything needed to reproduce.
Resumable: restarts from the last checkpoint and truncates history after it (training is deterministic).

<jax python> scripts/em_prob/train_em.py --arm nll --iterations 20000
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

OUT = ROOT / "results/diagnostics/em_prob_space_l23"
KAPPA = 0.002
BASE = {0, 1, 5, 10, 25, 50, 100, 150, 200, 250, 350, 500, 750, 1000, 1500, 2000, 3000, 5000, 7500, 10000, 15000, 20000}


def schedule(n):
    return sorted(c for c in BASE | set(range(0, 2001, 100)) | set(range(2000, n + 1, 500)) | {n} if c <= n)


def arm_config(arm):
    if arm == "nll":
        return dict(method="nll", teacher=None, beta=None, half_life=None)
    if arm == "imm":
        return dict(method="asym", teacher="ema", beta=0.0, half_life=0.0)
    if arm == "oracle":
        return dict(method="asym", teacher="oracle", beta=None, half_life=None)
    if arm.startswith("hl"):
        h = float(arm[2:]); return dict(method="asym", teacher="ema", beta=2 ** (-1 / h), half_life=h)
    raise ValueError(arm)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True); p.add_argument("--iterations", type=int, default=20000)
    p.add_argument("--out", default=str(OUT)); p.add_argument("--benchmark", type=int, default=0)
    args = p.parse_args()
    P = dict(np.load(Path(args.out) / "problem_seed=0.npz")); cfg = arm_config(args.arm)
    d = Path(args.out) / "runs" / args.arm; d.mkdir(parents=True, exist_ok=True)
    L = ec.layout(P["x"], P["a"], P["clone_obs"]); E = ec.EM(L, kappa=KAPPA); n = E.n
    init = np.zeros(L.n_states); init[L.src[0][L.vsrc[0]]] = L.init[L.vsrc[0]]
    config = dict(arm=args.arm, **cfg, kappa=KAPPA, iterations=args.iterations, transitions=n, observations=len(P["x"]),
                  problem=str((Path(args.out) / "problem_seed=0.npz").resolve()), initial_student="softmax(W0) of the Adam mechanism problem",
                  initial_teacher="T_0" if cfg["teacher"] == "ema" else cfg["teacher"],
                  ema_space="probability", ema_rule="R <- beta R + (1 - beta) T_new after every EM iteration",
                  initial_state="uniform over C(x_0), fixed", normalisation="rows per (action, source clone)",
                  student_inference="full-sequence causal filter (detached) + full-sequence pair posterior",
                  teacher_inference="full-sequence smoothing (retrospective)", float="float64", jax=jax.__version__,
                  checkpoints=schedule(args.iterations))
    (d / "config.json").write_text(json.dumps(config, indent=1))
    T = jnp.asarray(P["T0"]); R = T
    if cfg["teacher"] == "oracle":
        R = jnp.asarray(ec.oracle_tensor(P["T_true"], P["pi"]))
        qO = E.infer(R)["q_next"]; oracle_nll = float(-E.infer(R)["logc"].sum() / n)
    beta = cfg["beta"]

    @jax.jit
    def iterate(T, R):
        if cfg["method"] == "nll":
            Tn, s = E.step_nll(T)
        elif cfg["teacher"] == "oracle":
            I = E.infer(T); C = E.scatter(E.resp(I, qO)); kl, nlls = E.kl_terms(I, qO)
            total, nll = kl.sum() / n, nlls.sum() / n
            Tn = E.m_step(C); s = dict(nll=nll, total=total, latent=total - nll, surrogate_map_objective=total - KAPPA * jnp.sum(jnp.log(T)) / n)
        else:
            Tn, s = E.step_asym(T, R)
        bc = jnp.clip(jnp.sum(jnp.sqrt(T * Tn), -1), 0., 1.)
        s = dict(s, step_fr=jnp.sqrt(jnp.sum((2 * jnp.arccos(bc)) ** 2)), step_maxabs=jnp.abs(Tn - T).max(),
                 teacher_student_tv=0.5 * jnp.abs(R - T).sum(-1).mean())
        if cfg["teacher"] == "ema":
            Rn = beta * R + (1 - beta) * Tn
        else:
            Rn = R
        return Tn, Rn, s

    start = 0
    saved = sorted(int(f.stem.split("=")[1]) for f in d.glob("iteration=*.npz"))
    if saved and not args.benchmark:
        start = saved[-1]; z = np.load(d / f"iteration={start}.npz"); T, R = jnp.asarray(z["T"]), jnp.asarray(z["R"])
        lines = (d / "history.jsonl").read_text().splitlines() if (d / "history.jsonl").exists() else []
        lines = [l for l in lines if l.strip() and json.loads(l)["iteration"] < start]
        (d / "history.jsonl").write_text("".join(l + "\n" for l in lines))
    t0 = time.perf_counter(); comp = iterate.lower(T, R).compile(); compile_s = time.perf_counter() - t0
    if args.benchmark:
        jax.block_until_ready(comp(T, R)); t0 = time.perf_counter(); Tb, Rb = T, R
        for _ in range(args.benchmark):
            Tb, Rb, s = comp(Tb, Rb)
        jax.block_until_ready(Tb); per = (time.perf_counter() - t0) / args.benchmark
        print(json.dumps(dict(arm=args.arm, compile_seconds=compile_s, seconds_per_iteration=per,
                              projected_hours_20000=per * 20000 / 3600)), flush=True)
        return
    ckpts = set(config["checkpoints"]); log = (d / "history.jsonl").open("a"); started = time.perf_counter()

    def save(k, T, R, s):
        tmp = d / f".iteration={k}.tmp.npz"
        np.savez(tmp, T=np.asarray(T), R=np.asarray(R), init=init, iteration=k,
                 objectives=json.dumps({key: float(v) for key, v in (s or {}).items()}))
        os.replace(tmp, d / f"iteration={k}.npz")

    if start == 0:
        save(0, T, R, None)
    for k in range(start, args.iterations):
        Tn, Rn, s = comp(T, R)
        rec = {key: float(v) for key, v in s.items()}
        rec.update(iteration=k, seconds=time.perf_counter() - started)          # objectives of T_k (pre-update)
        if not np.isfinite(rec["nll"]):
            raise FloatingPointError(f"non-finite objective at iteration {k}")
        log.write(json.dumps(rec) + "\n")
        T, R = Tn, Rn
        if k + 1 in ckpts:
            save(k + 1, T, R, rec); log.flush()
    log.close()
    (d / "done.json").write_text(json.dumps(dict(iterations=args.iterations, compile_seconds=compile_s,
                                                 train_seconds=time.perf_counter() - started), indent=1))


if __name__ == "__main__":
    main()
