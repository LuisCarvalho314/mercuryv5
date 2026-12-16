"""Is NLL locally greedy in physical TV, and does JEPA trade immediate TV descent for a better basin?

Full-dimensional, at every checkpoint of both runs (gauge-reduced coordinates):
  -grad soft TV (physical descent), -grad NLL, -grad latent (EMA teacher at the checkpoint), -grad JEPA = sum,
  the Adam update the checkpoint's optimiser would apply, and the realised displacement to the next checkpoint;
  cosines with -grad TV and first-order TV decrease. Validated against the stored guidance cosines.
Plane geometry (fixed global joint-PCA plane): projections of all these vectors; the in-plane critical point of the TV
surface and its in-plane Hessian; the full-dimensional TV gradient at that point; TV on parallel slices shifted off the
plane along (i) the off-plane part of the full TV gradient at the critical point and (ii) a random off-plane direction.
Forward TV evaluations and first derivatives only.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax_landscape as jl  # noqa: E402
import jax_landscape_evolution as ev  # noqa: E402
import jax_landscape_geometry as jg  # noqa: E402
import jax_landscape_guidance as gd  # noqa: E402
import jax_landscape_projection as lp_  # noqa: E402

GD = jl.LAND / "perturbation" / "global"


def critical_point(g, V):
    """Interior grid point with the smallest in-plane gradient norm whose finite-difference Hessian is indefinite."""
    h = g[1] - g[0]; gx, gy = np.gradient(V, h, h); gxx = np.gradient(gx, h, axis=0); gyy = np.gradient(gy, h, axis=1); gxy = np.gradient(gx, h, axis=1)
    gn = np.hypot(gx, gy); best = None
    for i in range(2, len(g) - 2):
        for j in range(2, len(g) - 2):
            H = np.array([[gxx[i, j], gxy[i, j]], [gxy[i, j], gyy[i, j]]]); w = np.linalg.eigvalsh(H)
            if w[0] < 0 < w[1] and (best is None or gn[i, j] < best[0]):
                best = (gn[i, j], i, j, w)
    if best is None:
        return None
    gm, i, j, w = best
    return dict(xy=[float(g[i]), float(g[j])], grad_norm=float(gm), hess_eigs=w.tolist(), typical_grad=float(np.median(gn)), V=float(V[i, j]))


def main():
    t0 = time.perf_counter(); jax = jl.jd.setup(); import jax.numpy as jnp
    Q = jg.Qmat(); Pj = lp_.Proj(); G = dict(np.load(GD / "global.npz")); B, mu, QB = G["basis"], G["mu"], G["QB"]
    red = lambda W: np.asarray(W).ravel() @ Q                                              # noqa: E731
    res = {}
    for r in ("nll", "jepa"):
        C = gd.Ctx(r); its = ev.its_of(r); rows = []; P = {}
        for k, it in enumerate(its):
            Cd = gd.ckpt(r, it); W = jnp.asarray(Cd["W"]); lq = C.teacher_target(r, it)
            gt = red(Pj.soft_full_vg(W)[1]); gn = red(C.vg_nll(W)[1]); gl = red(C.vg_lat(W, lq)[1]); gj = gn + gl
            u = red(ev.jh.adam_update(Cd, (gn if r == "nll" else gj) @ Q.T))
            s = red(gd.ckpt(r, its[k + 1])["W"] - Cd["W"]) if k + 1 < len(its) else None
            un = lambda v: v / np.linalg.norm(v)                                           # noqa: E731
            cos = lambda v: float(un(v) @ un(-gt))                                         # noqa: E731
            row = dict(iteration=it, tv_grad_norm=float(np.linalg.norm(gt)),
                       cos=dict(nll=cos(-gn), lat=cos(-gl), jepa=cos(-gj), adam=cos(u), step=cos(s) if s is not None else None),
                       first_order_tv_decrease=dict(adam=float(-gt @ u), step=float(-gt @ s) if s is not None else None),
                       greedy_bound=dict(adam=float(np.linalg.norm(gt) * np.linalg.norm(u)), step=float(np.linalg.norm(gt) * np.linalg.norm(s)) if s is not None else None),
                       norms=dict(adam=float(np.linalg.norm(u)), step=float(np.linalg.norm(s)) if s is not None else None),
                       inplane_fraction={k_: float(np.linalg.norm(B @ v) / np.linalg.norm(v)) for k_, v in (("tv", gt), ("adam", u))})
            rows.append(row)
            P[it] = {k_: (B @ v).tolist() for k_, v in (("tv", -un(gt)), ("nll", -un(gn)), ("lat", -un(gl)), ("jepa", -un(gj)), ("adam", un(u)))}
        res[r] = dict(rows=rows, proj=P); print(r, "done", f"{time.perf_counter() - t0:.0f}s", flush=True)
    # validation against the stored guidance cosines
    chk = []
    for r in ("nll", "jepa"):
        st = {c["iteration"]: c for c in json.loads((ev.EVO / "guidance/projection" / f"checkpoints_{r}.json").read_text())}
        for row in res[r]["rows"]:
            c = st[row["iteration"]]["cos"]
            chk += [abs(row["cos"]["nll"] - c["gt_soft_full|nll"]), abs(row["cos"]["jepa"] - c["gt_soft_full|jepa_evolving"])]
    res["validation_max_abs_cos_diff"] = float(max(chk))
    # saddle on the plane and its full-dimensional status
    g = G["grid"]; cp = critical_point(g, G["tv"]); res["plane_critical_point"] = cp
    if cp:
        z = mu + cp["xy"][0] * B[0] + cp["xy"][1] * B[1]; Wc = jnp.asarray((Q @ z).reshape(4, 40, 40))
        tvc, gfull = Pj.soft_full_vg(Wc); gfull = red(gfull); gin = B @ gfull
        off = gfull - B.T @ gin
        typ = float(np.median([x["tv_grad_norm"] for r in ("nll", "jepa") for x in res[r]["rows"]]))
        cp.update(tv_exact=float(tvc), full_grad_norm=float(np.linalg.norm(gfull)), inplane_grad_norm=float(np.linalg.norm(gin)),
                  median_checkpoint_grad_norm=typ)
        rng = np.random.default_rng(0); rnd = rng.standard_normal(len(z)); rnd -= B.T @ (B @ rnd); rnd /= np.linalg.norm(rnd)
        dirs = {"offplane_tv_gradient": off / np.linalg.norm(off), "random_offplane": rnd}
        gs = np.linspace(g[0], g[-1], 21); A_, B_ = np.meshgrid(gs, gs, indexing="ij"); F = jax.jit(jax.vmap(lambda W: Pj._soft(W, frozen=False)[0]))
        slices = {}
        for name, d in dirs.items():
            for sft in (-30., -15., 15., 30.):
                Ws = np.stack([(Q @ (mu + sft * d + a * B[0] + b * B[1])).reshape(4, 40, 40) for a, b in zip(A_.ravel(), B_.ravel())])
                V = np.concatenate([np.asarray(F(jnp.asarray(Ws[i:i + 16]))) for i in range(0, len(Ws), 16)]).reshape(A_.shape)
                slices[f"{name}|{sft:g}"] = V; cps = critical_point(gs, V)
                res.setdefault("slice_critical_points", {})[f"{name}|{sft:g}"] = cps
        np.savez_compressed(GD / "tv_slices.npz", grid=gs, **{k.replace("|", "__"): v for k, v in slices.items()})
    (GD / "tv_path.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("nll", "jepa")}, indent=1), f"{time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
