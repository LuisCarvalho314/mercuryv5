"""JAX side of validate_grad.py: grad-CSCG gradients and 5-step Adam trajectories on the 20k problem, with the frozen
beliefs and teacher targets each step used, -> validation/grad_dump.npz (compared against torch GradCSCG)."""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import em_core as ec, train_grad as tg  # noqa: E402
import jax, jax.numpy as jnp  # noqa: E402
from train_em import OUT, arm_config  # noqa: E402

P = dict(np.load(OUT / "problem_seed=0.npz")); L = ec.layout(P["x"], P["a"], P["clone_obs"]); E = ec.EM(L, kappa=tg.KAPPA)
out = {}
N = len(L.src); rows = np.arange(N)[:, None]


def dense(blk, idx, valid):                       # [n, M] block layout -> [n, K] dense clones
    Dn = np.zeros((N, L.n_states)); b = np.asarray(blk)
    Dn[np.broadcast_to(rows, idx.shape)[valid], idx[valid]] = b[valid]; return Dn


F = lambda f: dense(f, L.src, L.vsrc); Q = lambda q: dense(q, L.dst, L.vdst)
pts = dict(T0=(P["T0"], P["T0"]))
for nm, (arm, it) in dict(nll50=("nll", 50), hl500=("hl080", 500), hl1500=("hl080", 1500)).items():
    z = np.load(OUT / "runs" / arm / f"iteration={it}.npz"); pts[nm] = (z["T"], z["R"])
for nm, (T, R) in pts.items():
    W = jnp.log(jnp.asarray(T)); I = E.infer(jnp.asarray(T)); q = E.infer(jnp.asarray(R))["q_next"]
    for arm in ("nll", "hl080"):
        g, _, _ = tg.make_step(E, arm_config(arm), 0.01)[0](W, jnp.asarray(R)); out[f"g_{nm}_{arm}"] = np.asarray(g)
    out[f"W_{nm}"] = np.asarray(W); out[f"f_{nm}"] = F(I["f"]); out[f"q_{nm}"] = Q(q)
for arm in ("nll", "hl080"):
    cfg = arm_config(arm); _, step = tg.make_step(E, cfg, 0.01)
    W = jnp.log(jnp.asarray(P["T0"])); m = v = jnp.zeros_like(W); t = jnp.zeros(()); R = jax.nn.softmax(W, -1)
    fs, qs, Ts = [], [], []
    for k in range(5):
        T = jax.nn.softmax(W, -1); fs.append(F(E.infer(T)["f"])); qs.append(Q(E.infer(R)["q_next"]))
        W, m, v, t, R, s = step(W, m, v, t, R); Ts.append(np.asarray(jax.nn.softmax(W, -1)))
    out[f"traj_{arm}_f"], out[f"traj_{arm}_q"], out[f"traj_{arm}_T"] = np.stack(fs), np.stack(qs), np.stack(Ts)
np.savez(OUT / "validation/grad_dump.npz", **out); print("dumped", len(out))
