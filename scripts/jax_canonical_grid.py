"""Add the canonical physical TV surface to existing PCA landscape files (scripts/jax_pair_pca.py outputs): same grid,
basis and origin; canonical alignment (hard argmax on the test walks) recomputed at every grid point and checkpoint.
Stores `can` [res, res] in the same npz (checkpoint canonical TV is in eval.json).
<jax python> scripts/jax_canonical_grid.py results/diagnostics/transverse_intervention_l23/pca_<arms>_s0.npz ...
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax_landscape as jl  # noqa: E402
import jax_landscape_geometry as jg  # noqa: E402
import jax_landscape_projection as lp_  # noqa: E402


def main():
    jax = jl.jd.setup(); import jax.numpy as jnp
    Pj = lp_.Proj(); Q = jg.Qmat()

    def can(z):
        W = (Q @ z).reshape(4, 40, 40); M, Om, _ = Pj.hard_objects(W, "canonical")
        return float(Pj.hard_all(jnp.asarray(W), jnp.asarray(M), jnp.asarray(Om))[0])
    for f in sys.argv[1:]:
        t0 = time.perf_counter(); D = dict(np.load(f)); g, B, mu = D["grid"], D["B"], D["mu"]
        D["can"] = np.array([[can(mu + x * B[0] + y * B[1]) for y in g] for x in g])
        np.savez_compressed(f, **D); print(Path(f).name, f"canonical range {D['can'].min():.3f}..{D['can'].max():.3f}", f"{time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
