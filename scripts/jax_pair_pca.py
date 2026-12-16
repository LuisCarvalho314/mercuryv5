"""Joint PCA of one or more intervention arms (default: transverse-only vs full JEPA, seed 0) and exact landscapes on it.
With a single arm: an independent PCA of that arm's own trajectory.

Fit: all checkpoints of both arms in gauge-reduced coordinates, equal total weight per arm, centred at the weighted mean,
unconstrained SVD (top-2 directions). Grid: 41 x 41, half-width 1.08 x max |in-plane coordinate|.
Surfaces at every grid point (forward passes only): observation NLL, soft physical TV, intrinsic latent consistency
C = KL(q_theta || alpha_theta) (self-smoothed, filtering and forward-backward recomputed). Also exact values at the
checkpoints, explained variance and off-plane distances.
Output: results/diagnostics/transverse_intervention_l23/pca_{arm[_arm...]}_s{seed}.npz
--relabel (oracle vs EMA pairs): every non-oracle trajectory is first relabelled into the oracle's clone labelling with
its ONE within-symbol permutation (oracle_align.json; W'[a, sigma(c), sigma(c')] = W[a, c, c']), so both arms share
a labelling; NLL, C and TV are permutation-invariant, and the oracle KL surface `okl` uses the single oracle target.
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
import jax_landscape_geometry as jg  # noqa: E402
import jax_landscape_projection as lp_  # noqa: E402
import jax_transverse_eval as te  # noqa: E402


def main():
    p = argparse.ArgumentParser(); p.add_argument("--arms", nargs="+", default=["perp", "full"]); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--res", type=int, default=41); p.add_argument("--relabel", action="store_true")
    p.add_argument("--okl", action="store_true", help="oracle KL surface with the oracle training correspondence (implied by --relabel)")
    p.add_argument("--tag", default=""); a = p.parse_args(); a.okl = a.okl or a.relabel
    jax = jl.jd.setup(); import jax.numpy as jnp
    t0 = time.perf_counter(); Q = jg.Qmat(); Pj = lp_.Proj()
    P = dict(np.load(jl.MECH / "problems" / f"nll_seed={a.seed}.npz")); nll, latent, smooth = jh.objectives(P)
    Z, grp, its = [], [], {}
    if a.okl:
        import jax_oracle_teacher as jo
        AL = json.loads((te.OUT / "oracle_align.json").read_text()); Or = jo.Oracle(a.seed); lq_or = jnp.asarray(Or.lq)

    def relabel(W, arm):
        if not a.relabel or arm in jo.ORACLE_ARMS:
            return W
        sg = np.asarray(AL[f"{arm}|{a.seed}"]["sigma"]); Wp = np.empty_like(W); Wp[:, sg[:, None], sg[None, :]] = W; return Wp
    for k, arm in enumerate(a.arms):
        d = te.run_dir(arm, a.seed); its[arm] = te.its_of(d)
        for it in its[arm]:
            Z.append(relabel(np.load(d / f"iteration={it}.npz")["W"], arm).ravel() @ Q); grp.append(k)
    Z = np.array(Z); grp = np.array(grp); w = np.array([1 / (grp == g).sum() for g in grp]); w /= w.sum()
    mu = w @ Z; X = (Z - mu) * np.sqrt(w)[:, None]
    _, s, Vt = np.linalg.svd(X, full_matrices=False); B = Vt[:2]; evr = (s ** 2 / (s ** 2).sum())
    xy = (Z - mu) @ B.T; off = np.linalg.norm(Z - mu - xy @ B, axis=1)
    h = 1.08 * np.abs(xy).max(); g = np.linspace(-h, h, a.res); A, Bm = np.meshgrid(g, g, indexing="ij")

    def m(W):
        lT = jax.nn.log_softmax(W, -1); v = [nll(lT), Pj._soft(W, frozen=False)[0], latent(lT, smooth(lT)[1])]
        return jnp.stack(v + ([latent(lT, lq_or)] if a.okl else []))
    F = jax.jit(jax.vmap(m))
    Wg = np.stack([(Q @ (mu + x * B[0] + y * B[1])).reshape(4, 40, 40) for x, y in zip(A.ravel(), Bm.ravel())])
    V = np.concatenate([np.asarray(F(jnp.asarray(Wg[i:i + 16]))) for i in range(0, len(Wg), 16)]).reshape(A.shape + (-1,))
    Wc = np.stack([(Q @ z).reshape(4, 40, 40) for z in Z]); C = np.concatenate([np.asarray(F(jnp.asarray(Wc[i:i + 16]))) for i in range(0, len(Wc), 16)])
    out = Path(te.OUT) / f"pca_{'_'.join(a.arms)}{a.tag}_s{a.seed}.npz"
    np.savez_compressed(out, grid=g, nll=V[..., 0], tv=V[..., 1], C=V[..., 2], xy=xy, off=off, grp=grp, evr=evr[:5], B=B, mu=mu,
                        ckpt=C, arms=np.array(a.arms), relabelled=a.relabel, **({"okl": V[..., 3]} if a.okl else {}), **{f"its_{k}": np.array(its[arm]) for k, arm in enumerate(a.arms)})
    print(json.dumps(dict(evr=evr[:4].round(4).tolist(), off_mean=[float(off[grp == k].mean()) for k in range(len(a.arms))],
                          off_max=[float(off[grp == k].max()) for k in range(len(a.arms))], half_width=float(h))), f"{time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
