"""Intrinsic temporal latent consistency, independent of the EMA teacher.

C(theta) = (1/T) sum_t KL(q_theta,t || alpha_theta,t): smoothed (forward-backward) vs filtered posterior of the SAME model
(the information that future observations add to the model's own beliefs). Same convention as the JEPA latent term
(t = 1..T, on the clones of the observed symbol), with the teacher replaced by the model itself.

Stage `ckpt`: every checkpoint of both runs: C, the EMA-teacher latent KL (the JEPA training term / the NLL run's
diagnostic), filtering and smoothing entropy, effective clones (exp entropy of the mean smoothed occupancy) and
I(Z; t) = H(mean q) - mean H(q).
Stage `grid`: C on the existing global joint-PCA grid (perturbation/global/global.npz: same basis, origin, limits);
filtering and smoothing recomputed at every grid point. Forward passes only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax_hessian as jh  # noqa: E402
import jax_landscape as jl  # noqa: E402
import jax_landscape_evolution as ev  # noqa: E402
import jax_landscape_geometry as jg  # noqa: E402

OUT = jl.LAND / "perturbation" / "global"


def build():
    jax = jl.jd.setup(); import jax.numpy as jnp
    P = dict(np.load(jl.MECH / "problems" / "nll_seed=0.npz")); nll, latent, smooth = jh.objectives(P)

    def H(lp):
        p = jnp.exp(lp); return -jnp.sum(jnp.where(p > 0, p * lp, 0.), -1)

    def metrics(W, lq_teacher):
        lT = jax.nn.log_softmax(W, -1); la, lq = smooth(lT)
        q = jnp.exp(lq[1:]); occ = q.mean(0)
        h_marg = -jnp.sum(jnp.where(occ > 0, occ * jnp.log(jnp.where(occ > 0, occ, 1.)), 0.))
        return dict(self_kl=latent(lT, jax.lax.stop_gradient(lq)), ema_kl=latent(lT, lq_teacher), nll=nll(lT),
                    H_filter=H(la[1:]).mean(), H_smooth=H(lq[1:]).mean(), eff_clones=jnp.exp(h_marg), mi_time=h_marg - H(lq[1:]).mean())
    return jax, jnp, smooth, metrics


def stage_ckpt():
    jax, jnp, smooth, metrics = build(); f = jax.jit(metrics); res = {}
    for r in ("nll", "jepa"):
        rows = []
        for it in ev.its_of(r):
            C = np.load(jl.MECH / "runs" / r / "seed=0" / f"iteration={it}.npz")
            lqt = smooth(jnp.log(jnp.asarray(C["teacher"])))[1]
            rows.append(dict(iteration=it, **{k: float(v) for k, v in f(jnp.asarray(C["W"]), lqt).items()}))
        res[r] = rows; print(r, rows[-1], flush=True)
    (OUT / "self_consistency_ckpts.json").write_text(json.dumps(res, indent=1))


def metrics_self_factory():
    jax = jl.jd.setup(); import jax.numpy as jnp
    P = dict(np.load(jl.MECH / "problems" / "nll_seed=0.npz")); _, latent, smooth = jh.objectives(P)

    def m(W):
        lT = jax.nn.log_softmax(W, -1); la, lq = smooth(lT)
        q = jnp.exp(lq[1:]); occ = q.mean(0)
        h_marg = -jnp.sum(jnp.where(occ > 0, occ * jnp.log(jnp.where(occ > 0, occ, 1.)), 0.))
        Hq = -jnp.sum(jnp.where(q > 0, q * lq[1:], 0.), -1).mean()
        pa = jnp.exp(la[1:]); Ha = -jnp.sum(jnp.where(pa > 0, pa * la[1:], 0.), -1).mean()
        return jnp.stack([latent(lT, lq), Ha, Hq, jnp.exp(h_marg)])
    return jax, jnp, m


def stage_grid_run():
    jax, jnp, m = metrics_self_factory(); t0 = time.perf_counter()
    G = dict(np.load(OUT / "global.npz")); Q = jg.Qmat(); g = G["grid"]; A, B = np.meshgrid(g, g, indexing="ij")
    mu, Bs = G["mu"], G["basis"]
    Wg = np.stack([(Q @ (mu + a * Bs[0] + b * Bs[1])).reshape(4, 40, 40) for a, b in zip(A.ravel(), B.ravel())])
    F = jax.jit(jax.vmap(m))
    V = np.concatenate([np.asarray(F(jnp.asarray(Wg[s:s + 16]))) for s in range(0, len(Wg), 16)]).reshape(A.shape + (4,))
    np.savez_compressed(OUT / "self_consistency_grid.npz", grid=g, self_kl=V[..., 0], H_filter=V[..., 1], H_smooth=V[..., 2], eff_clones=V[..., 3])
    print(f"grid {len(Wg)} points {time.perf_counter() - t0:.0f}s, self-KL range {V[..., 0].min():.4f} .. {V[..., 0].max():.4f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--stage", required=True); a = p.parse_args()
    {"ckpt": stage_ckpt, "grid": stage_grid_run}[a.stage]()
