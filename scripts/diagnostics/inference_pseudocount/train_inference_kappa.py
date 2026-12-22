"""Exploratory (standalone): inference-only pseudocount for SSL-CSCG (asymmetric EM, EMA teacher HL 80), with tracking.

Derived from results/diagnostics/teacher_pseudocount/train_teacher_kappa.py (validated bitwise against room_train hl080).
C_{k+1} = em_core.EMPacked counts of (student inference tensor, teacher R_k) — causal-filter student, teacher-smoothed targets.

arms
  inference_kappa   stored  S_{k+1}  = rowNorm(C_{k+1})            (rows with zero mass keep the previous stored row)
                    infer   Ti_{k+1} = rowNorm(C_{k+1} + kappa)    (the tensor every E-step / count computation uses)
                    teacher R_{k+1}  = beta R_k + (1 - beta) rowNorm(C_{k+1} + kappa)   (unchanged)
                    S_0 = Ti_0 = T0 (no counts exist before the first update)
                    A shared-pseudocount baseline is iterated in lockstep from the same T0; counts, inference tensors and
                    teachers are compared every iteration.
  inference_kappa_nll  conventional EM: C = counts of the inference tensor with its own posterior; S = rowNorm(C), Ti = rowNorm(C + kappa);
                    lockstep baseline = em_core step_nll from the same T0
  shared            S = Ti = rowNorm(C + kappa)                     (room_train hl080)
  teacher_only      S = Ti = rowNorm(C)  (zero-mass rows keep the previous row); teacher target rowNorm(C + kappa)
  student_kappa_2e-5  S = Ti = rowNorm(C + 2e-5); teacher target rowNorm(C + kappa)

Tracked every iteration: exact zeros of the stored student and of C; stored entries 0 -> positive (recruitment) and
positive -> 0 (pruning); entries ever recruited. Checkpoints keep S, Ti, R and C.

  .venv-jax/bin/python train_inference_kappa.py <arm> <source problem dir> <out dir>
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
ARM, src, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
assert ARM in ("inference_kappa", "inference_kappa_nll", "shared", "teacher_only", "student_kappa_2e-5"), ARM
KS = dict(shared=KAPPA, teacher_only=0.0, **{"student_kappa_2e-5": 2e-5}).get(ARM)
P = dict(np.load(src / "problem.npz")); E = ec.EMPacked(ec.layout(P["x"], P["a"], P["clone_obs"]), kappa=KAPPA, stats="gemm"); n = E.n


def counts(Ti, R):
    I = E.infer(Ti); IR = E.infer(R); C = E.counts(I, IR["q_next"]); kl, nlls = E.kl_terms(I, IR["q_next"])
    return C, dict(nll=nlls.sum() / n, teacher_nll=-IR["logc"].sum() / n)


def norm(C, prev):
    rs = C.sum(-1, keepdims=True); return jnp.where(rs > 0, C / jnp.where(rs > 0, rs, 1.), prev), (rs[..., 0] <= 0).sum()


def smooth(C, k):
    Ck = C + k; return Ck / Ck.sum(-1, keepdims=True)


@jax.jit
def iterate(S, Ti, R, Tb, Rb, ever):
    C, s = counts(Ti, R); Rn = BETA * R + (1 - BETA) * smooth(C, KAPPA)              # teacher: unchanged rule
    if ARM == "inference_kappa_nll":                                              # conventional EM, own posterior; no teacher
        I = E.infer(Ti); C = E.counts(I, I["q_next"]); s = dict(nll=-I["logc"].sum() / n, teacher_nll=jnp.nan)
        Sn, zr = norm(C, S); Tin = smooth(C, KAPPA); Rn = Tin
        Tbn, _ = E.step_nll(Tb); Rbn = Tbn                                           # lockstep: em_core's own EM step
        s = dict(s, eq_counts_maxabs=jnp.asarray(0.), eq_infer_maxabs=jnp.abs(Tin - Tbn).max(), eq_teacher_maxabs=jnp.asarray(0.), eq_counts_max_rel=jnp.asarray(0.))
    elif ARM == "inference_kappa":
        Sn, zr = norm(C, S); Tin = smooth(C, KAPPA)
        Cb, _ = counts(Tb, Rb); Tbn = smooth(Cb, KAPPA); Rbn = BETA * Rb + (1 - BETA) * Tbn   # lockstep shared baseline
        s = dict(s, eq_counts_maxabs=jnp.abs(C - Cb).max(), eq_infer_maxabs=jnp.abs(Tin - Tbn).max(), eq_teacher_maxabs=jnp.abs(Rn - Rbn).max(),
                 eq_counts_max_rel=(jnp.abs(C - Cb) / jnp.maximum(jnp.abs(Cb), 1e-30)).max())
    else:
        Tb, Rb = S, R; Tbn, Rbn = S, R
        if KS > 0:
            Sn = smooth(C, KS); zr = jnp.asarray(0)
        else:
            Sn, zr = norm(C, S)
        Tin = Sn
    rec = (S == 0) & (Sn > 0); prn = (S > 0) & (Sn == 0); ever = ever | rec
    s = dict(s, zero_rows=zr, stored_zero=(Sn == 0).sum(), count_zero=(C == 0).sum(), recruited=rec.sum(), pruned=prn.sum(),
             ever_recruited=ever.sum(), stored_min_positive=jnp.where(Sn > 0, Sn, 1.).min(), infer_min=Ti.min(),
             step_maxabs=jnp.abs(Sn - S).max())
    return Sn, Tin, Rn, Tbn, Rbn, ever, C, s


T0 = jnp.asarray(P["T0"], jnp.float32); S = Ti = R = Tb = Rb = T0; ever = jnp.zeros(T0.shape, bool); C = jnp.zeros_like(T0)
cfg = dict(arm=ARM, kappa_teacher=KAPPA, kappa_student_stored=None if ARM.startswith("inference_kappa") else KS,
           kappa_inference=KAPPA if ARM.startswith("inference_kappa") else KS, half_life=H, beta=BETA, iterations=ITERS, float="float32",
           source_problem=str(src / "problem.npz"), initial="S_0 = Ti_0 = R_0 = T0", retained=list(RETAIN), doc=__doc__)
(out / "config.json").write_text(json.dumps(cfg, indent=1))
hist, tot = [], dict(recruited=0, pruned=0); eqmax = dict(eq_counts_maxabs=0., eq_infer_maxabs=0., eq_teacher_maxabs=0., eq_counts_max_rel=0.)
t0 = time.perf_counter()
for k in range(ITERS + 1):
    if k in RETAIN:
        np.savez_compressed(out / f"iteration={k}.npz", S=np.asarray(S), Ti=np.asarray(Ti), R=np.asarray(R), C=np.asarray(C), iteration=k,
                            **({"T_shared_lockstep": np.asarray(Tb), "R_shared_lockstep": np.asarray(Rb)} if ARM.startswith("inference_kappa") else {}))
    if k == ITERS:
        break
    S, Ti, R, Tb, Rb, ever, C, s = iterate(S, Ti, R, Tb, Rb, ever)
    s = {q: float(v) for q, v in s.items()}
    tot["recruited"] += int(s["recruited"]); tot["pruned"] += int(s["pruned"])
    for q in eqmax:
        if q in s:
            eqmax[q] = max(eqmax[q], s[q])
    if not np.isfinite(s["nll"]):
        raise FloatingPointError(f"non-finite training NLL at iteration {k}: {s}")
    if k + 1 in RETAIN or k % 500 == 0 or s["recruited"] or s["zero_rows"]:
        hist.append(dict(s, iteration=k + 1, cum_recruited=tot["recruited"], cum_pruned=tot["pruned"]))
(out / "history.json").write_text(json.dumps(hist))
done = dict(iterations=ITERS, seconds=time.perf_counter() - t0, totals=tot, ever_recruited=int(ever.sum()),
            **({"lockstep_max_over_all_iterations": eqmax} if ARM.startswith("inference_kappa") else {}))
(out / "done.json").write_text(json.dumps(done, indent=1)); print(json.dumps(done))
