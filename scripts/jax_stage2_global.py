"""Project the Stage-2 recovery trajectories (perturbation/{run}/it={it}/s2.npz, {kind}_W) into the ONE fixed global
joint-PCA plane (perturbation/global/global.npz: basis B, origin mu; no refit). Writes perturbation/global/stage2_global.npz
with, per (run, iteration, resumed objective): in-plane coordinates xy [n_starts, n_steps, 2] and off-plane distance
|z - mu - B^T xy| [n_starts, n_steps], plus labels, steps and the recorded [nll, latent, softTV] values.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax_landscape as jl  # noqa: E402
import jax_landscape_geometry as jg  # noqa: E402

D = jl.LAND / "perturbation"


def main():
    G = dict(np.load(D / "global" / "global.npz")); B, mu = G["basis"], G["mu"]; Q = jg.Qmat(); out = {}
    for run in ("nll", "jepa"):
        for it in (500, 1500, 5000):
            s = np.load(D / run / f"it={it}" / "s2.npz"); out["labels"] = s["labels"]; out["steps"] = s["steps"]
            for kind in ("nll", "jepa"):
                W = s[f"{kind}_W"].astype(float); sh = W.shape[:2]
                z = W.reshape(-1, W.shape[-3] * W.shape[-2] * W.shape[-1]) @ Q - mu; xy = z @ B.T
                off = np.linalg.norm(z - xy @ B, axis=1)
                out[f"{run}|{it}|{kind}|xy"] = xy.reshape(sh + (2,)); out[f"{run}|{it}|{kind}|off"] = off.reshape(sh)
                out[f"{run}|{it}|{kind}|vals"] = s[f"{kind}_vals"]
                print(run, it, kind, "start off", off.reshape(sh)[:, 0].round(1), "end off", off.reshape(sh)[:, -1].round(1), flush=True)
    np.savez_compressed(D / "global" / "stage2_global.npz", **out)


if __name__ == "__main__":
    main()
