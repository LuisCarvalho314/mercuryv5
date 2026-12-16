"""Contour plots of the Jacobian-derived landscapes (scripts/jax_jacobian.py --stage jland).

Plane at each checkpoint (unit directions in gauge-reduced logits, radius 10, the same scale as the Hessian landscapes):
  x = top eigenvector of the observation Fisher F_obs (observation-visible direction; + = NLL descent)
  y = top eigenvector of F_alpha - c F_obs, orthogonalised to x (latent-visible, observation-insensitive; + = latent descent)
Secondary plane: y = top eigenvector of F_dyn - c F_obs (soft-projected physical dynamics, observation-insensitive).
Surfaces are exact: training observation NLL, latent KL with the teacher fixed at the checkpoint, JEPA = NLL + latent,
and soft-projected physical TV. Each panel shows the change from the checkpoint itself (origin, white cross); colour
limits are shared by the two runs in each column so the runs can be compared directly.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LAND = ROOT / "results/diagnostics/jepa_landscape_l23"; JD = LAND / "jacobian" / "jland"; FIG = LAND / "figures" / "jacobian"
SURF = [("nll", "observation NLL"), ("lat", "latent KL (teacher fixed)"), ("jepa", "JEPA loss = NLL + latent"), ("tv", "physical TV (soft projection)")]
RUNS = {"nll": "NLL-trained", "jepa": "JEPA-trained"}
YLAB = {"lat": "latent-visible, observation-insensitive direction", "dyn": "dynamics-visible, observation-insensitive direction"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5})


def load(run, it):
    f = JD / run / f"it={it}.npz"
    return dict(np.load(f)) if f.exists() else None


def its_common():
    s = [{int(f.stem.split("=")[1]) for f in (JD / r).glob("it=*.npz")} for r in RUNS]
    return sorted(set.intersection(*s)) if all(s) else []


def draw(it, plane="lat", r=10, dpi=110, save=True):
    Z = {run: load(run, it) for run in RUNS}
    fig, axs = plt.subplots(2, 4, figsize=(17, 8.2), layout="constrained")
    for j, (k, title) in enumerate(SURF):
        D = {}
        for run in RUNS:
            z = Z[run]; S = z[f"{plane}_r{r:g}_{k}"]; c = S.shape[0] // 2; D[run] = S - S[c, c]
        m = max(np.abs(D[run]).max() for run in RUNS) or 1e-12
        norm = TwoSlopeNorm(0., -m, m)
        for i, run in enumerate(RUNS):
            ax = axs[i, j]; g = Z[run][f"{plane}_r{r:g}_a"]
            cf = ax.contourf(g, g, D[run].T, levels=21, cmap="RdBu_r", norm=norm)
            ax.contour(g, g, D[run].T, levels=11, colors="k", linewidths=.35, alpha=.5)
            ax.plot(0, 0, "x", color="white", ms=7, mew=2); ax.plot(0, 0, "x", color="k", ms=5, mew=1)
            ax.set_aspect("equal")
            if i == 0:
                ax.set_title(f"{title}\nchange from the checkpoint")
            if j == 0:
                ax.set_ylabel(f"{RUNS[run]} run\n{YLAB[plane]}")
            if i == 1:
                ax.set_xlabel("observation-visible direction")
        fig.colorbar(cf, ax=axs[:, j], shrink=.6, orientation="horizontal", pad=.02, format="%.2g")
    info = {run: json.loads(str(Z[run]["info"])) for run in RUNS}
    hid = "lat_hidden" if plane == "lat" else "dyn_hidden"
    sub = "; ".join(f"{RUNS[run]}: obs-visibility x {info[run]['quad']['obs']['obs']:.1e}, y {info[run]['quad'][hid]['obs']:.1e}" for run in RUNS)
    fig.suptitle(f"Jacobian-derived plane at iteration {it} (radius {r:g} in gauge-reduced logits; blue = lower, red = higher than at the checkpoint)\n"
                 f"x: top observation-Fisher direction; y: top {'latent' if plane == 'lat' else 'physical-dynamics'}-Fisher direction "
                 f"with observation sensitivity penalised.  {sub}", fontsize=9)
    if save:
        FIG.mkdir(parents=True, exist_ok=True); name = f"jplane_{plane}_it{it}"
        fig.savefig(FIG / f"{name}.png", dpi=dpi); plt.close(fig); print("wrote", name)
        return None
    return fig


def animate(plane="lat"):
    frames = []
    for it in its_common():
        fig = draw(it, plane, save=False); buf = io.BytesIO(); fig.savefig(buf, dpi=60, format="png"); plt.close(fig); buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
    if frames:
        frames += [frames[-1]] * 3
        frames[0].save(FIG / f"jplane_{plane}.gif", save_all=True, append_images=frames[1:], duration=900, loop=0)
        print("wrote", f"jplane_{plane}.gif")


def main():
    its = its_common()
    for it in (500, 1000, 1500):
        if it in its:
            draw(it, "lat")
    if 1000 in its:
        draw(1000, "dyn")
    animate("lat"); animate("dyn")


if __name__ == "__main__":
    main()
