"""Exploratory (standalone): asymmetric EM with an EMA teacher where only the teacher carries the pseudocount.

Baseline (room_train hl080):  T' = rowNorm(C + kappa),  R' = beta R + (1 - beta) T'
Teacher-only pseudocount:     T' = rowNorm(C)  (rows with zero mass keep the previous student row),
                              R' = beta R + (1 - beta) rowNorm(C + kappa)
C = sum_t D_t(T; R): em_core.EMPacked's counts of the causal-filter student and teacher-smoothed targets, unchanged.
kappa = 0.002, beta = 2^(-1/80), T0 = problem T0, float32 CPU, 20,000 iterations, room_train's retained checkpoints.

  .venv-jax/bin/python train_teacher_kappa.py <problem dir of the source run> <out dir>
"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = next(_p for _p in Path(__file__).resolve().parents if (_p / "pyproject.toml").exists()); sys.path.insert(0, str(ROOT / "scripts/em_prob"))
import em_core as ec  # noqa: E402  (CPU, single-thread XLA flags)
import jax, jax.numpy as jnp  # noqa: E402
jax.config.update("jax_enable_x64", False)
KAPPA, H, ITERS = 0.002, 80.0, 20000; BETA = 2 ** (-1 / H)
RETAIN = (0, 50, 100, 250, 500, 1000, 2000, 5000, 10000, 20000)

src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
BASELINE = len(sys.argv) > 3 and sys.argv[3] == "baseline"   # validation: shared pseudocount (room_train hl080 rule)
if BASELINE:
    ITERS = int(sys.argv[4])
KS = float(sys.argv[3].split("=")[1]) if len(sys.argv) > 3 and sys.argv[3].startswith("student_kappa=") else 0.0   # student pseudocount (0 = none)
P = dict(np.load(src / "problem.npz")); E = ec.EMPacked(ec.layout(P["x"], P["a"], P["clone_obs"]), kappa=KAPPA, stats="gemm"); n = E.n


@jax.jit
def iterate(T, R):
    I = E.infer(T); IR = E.infer(R); C = E.counts(I, IR["q_next"])
    kl, nlls = E.kl_terms(I, IR["q_next"])
    rs = C.sum(-1, keepdims=True); zero_row = rs[..., 0] <= 0
    Ck = C + KAPPA; Tk = Ck / Ck.sum(-1, keepdims=True)
    if BASELINE:
        Tn = Tk
    elif KS > 0:
        Cs = C + KS; Tn = Cs / Cs.sum(-1, keepdims=True)                   # student: its own smaller pseudocount
    else:
        Tn = jnp.where(rs > 0, C / jnp.where(rs > 0, rs, 1.), T)            # student: no pseudocount
    Rn = BETA * R + (1 - BETA) * Tk                                        # teacher: smoothed target
    s = dict(nll=nlls.sum() / n, teacher_nll=-IR["logc"].sum() / n, latent=(kl.sum() - nlls.sum()) / n,
             step_maxabs=jnp.abs(Tn - T).max(), teacher_step_maxabs=jnp.abs(Rn - R).max(),
             zero_rows=zero_row.sum(), student_zero_entries=(Tn == 0).sum(), student_min_positive=jnp.where(Tn > 0, Tn, 1.).min(),
             teacher_student_tv=0.5 * jnp.abs(R - T).sum(-1).mean())
    return Tn, Rn, s


T = R = jnp.asarray(P["T0"], jnp.float32); hist = []; t0 = time.perf_counter()
cfg = dict(rule="shared pseudocount (validation)" if BASELINE else (f"student pseudocount {KS:g}, teacher pseudocount {KAPPA:g}" if KS > 0 else "teacher-only pseudocount"),
           student=f"rowNorm(C + {KS:g})" if KS > 0 else "rowNorm(C), zero-mass rows keep the previous row", student_kappa=KS, teacher="beta R + (1 - beta) rowNorm(C + kappa)",
           kappa=KAPPA, half_life=H, beta=BETA, iterations=ITERS, float="float32", source_problem=str(src / "problem.npz"),
           initial="T0 of the problem (same as the baseline run)", retained=list(RETAIN))
(out / "config.json").write_text(json.dumps(cfg, indent=1))
for k in range(ITERS + 1):
    if k in RETAIN:
        np.savez_compressed(out / f"iteration={k}.npz", T=np.asarray(T), R=np.asarray(R), iteration=k)
    if k == ITERS:
        break
    Tn, Rn, s = iterate(T, R)
    if k in RETAIN or k == ITERS - 1 or k % 1000 == 0:
        s = {q: float(v) for q, v in s.items()}; s["iteration"] = k; hist.append(s)
        if not np.isfinite(s["nll"]):
            raise FloatingPointError(f"non-finite training NLL at iteration {k}: {s}")
    T, R = Tn, Rn
(out / "history.json").write_text(json.dumps(hist, indent=1))
(out / "done.json").write_text(json.dumps(dict(iterations=ITERS, seconds=time.perf_counter() - t0)))
print("done", round(time.perf_counter() - t0, 1), "s;", {q: hist[-1][q] for q in ("nll", "teacher_nll", "zero_rows", "student_zero_entries", "student_min_positive")})
