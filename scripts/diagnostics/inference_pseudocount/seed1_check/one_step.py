"""Stored (rowNorm C) and smoothed (rowNorm(C + kappa)) maps from existing room_train checkpoints by one E-step:
C = counts(T_k, R_k) (SSL hl080, teacher targets) or counts(T_k) (EM). Equals the inference-only arm at iteration k + 1.
  .venv-jax/bin/python one_step.py <problem dir> <tag> <out dir> [validate <trained inference_kappa run dir>]"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(next(_p for _p in Path(__file__).resolve().parents if (_p / "pyproject.toml").exists()) / "scripts/em_prob"))
import em_core as ec, jax, jax.numpy as jnp  # noqa: E401,E402
jax.config.update("jax_enable_x64", False); KAPPA = 0.002
src, tag, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
P = np.load(src / "problem.npz"); E = ec.EMPacked(ec.layout(P["x"], P["a"], P["clone_obs"]), kappa=KAPPA, stats="gemm")
cnt = {"hl080": jax.jit(lambda T, R: E.counts(E.infer(T), E.infer(R)["q_next"])), "nll": jax.jit(lambda T, R: (lambda I: E.counts(I, I["q_next"]))(E.infer(T)))}
for rule in ("hl080", "nll"):
    for k in (1000, 2000, 5000, 20000):
        z = np.load(src / f"runs/{rule}/iteration={k}.npz"); T = jnp.asarray(z["T"], jnp.float32); R = jnp.asarray(z["R"], jnp.float32) if "R" in z.files else T
        C = np.asarray(cnt[rule](T, R)); rs = C.sum(-1, keepdims=True); assert (rs > 0).all()
        Ck = C + KAPPA; np.savez_compressed(out / f"{tag}_{rule}_{k}.npz", S=(C / rs).astype(np.float32), Ti=(Ck / Ck.sum(-1, keepdims=True)).astype(np.float32), C=C)
        if len(sys.argv) > 5 and rule == "hl080" and k == 20000:
            S_tr = np.load(Path(sys.argv[5]) / "iteration=20000.npz")["S"]; S1 = C / rs
            print("validation vs trained arm at 20000: max|S_onestep - S_trained| =", float(np.abs(S1 - S_tr).max()), "| zero sets equal:", bool(np.array_equal(S1 == 0, S_tr == 0)))
        print(tag, rule, k, "stored zeros", int((C == 0).sum()), flush=True)
