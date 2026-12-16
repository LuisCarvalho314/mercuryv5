"""One global, unconstrained joint PCA plane for the NLL and JEPA runs, and exact landscapes on it.

Fit points (gauge-reduced coordinates of row-centred logits): the complete training trajectories of both runs (all 28
checkpoints each) and all stage-1 perturbations (scripts/jax_perturbation.py: 92 per checkpoint at 500 / 1500 / 5000,
reconstructed exactly from the stored directions). The stage-1 local traces are not included: their parameters were not
stored, and re-running them would be new training. Groups (run x {trajectory, perturbations}) carry equal total weight.
The plane is the weighted mean + span of the top two weighted principal directions; nothing is constrained.

Surfaces on a fixed grid: observation NLL and soft-projected physical TV (teacher-independent), and the latent KL of
the student's filtered posterior against every frozen teacher (both runs, every checkpoint), computed from one filter pass
per grid point. Off-plane displacement of every fit point and the losses at the actual checkpoints are stored.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax_jacobian as jj  # noqa: E402
import jax_landscape as jl  # noqa: E402
import jax_landscape_evolution as ev  # noqa: E402
import jax_landscape_projection as lp_  # noqa: E402

OUT = jl.LAND / "perturbation" / "global"; RUNS = ("nll", "jepa"); S1_ITS = (500, 1500, 5000)


def ckpt(run, it):
    return dict(np.load(jl.MECH / "runs" / run / "seed=0" / f"iteration={it}.npz"))


def main(grid=41, margin=1.08):
    t0 = time.perf_counter(); OUT.mkdir(parents=True, exist_ok=True)
    Mo = jj.Model("nll"); jax, jnp = Mo.jax, Mo.jnp; Q = Mo.Q; Pj = lp_.Proj(); shp = (4, 40, 40)
    zc = lambda W: (np.asarray(W) - np.asarray(W).mean(-1, keepdims=True)).reshape(-1, Q.shape[0]) @ Q      # noqa: E731
    its = ev.its_of("nll"); assert its == ev.its_of("jepa")
    Z, grp, meta = [], [], []
    for r in RUNS:
        for it in its:
            Z.append(zc(ckpt(r, it)["W"])[0]); grp.append(f"{r}:trajectory"); meta.append(f"{r}|ckpt|{it}")
        for it in S1_ITS:
            s1 = dict(np.load(jl.LAND / "perturbation" / r / f"it={it}" / "s1.npz")); names = [str(n) for n in s1["names"]]
            W0 = ckpt(r, it)["W"]
            for p in s1["pts"]:
                n, rad = str(p).split("|")
                Z.append(zc(W0 + float(rad) * (Q @ s1["Z"][names.index(n)]).reshape(shp))[0]); grp.append(f"{r}:perturbation"); meta.append(f"{r}|{it}|{p}")
    Z = np.stack(Z); grp = np.array(grp); groups = sorted(set(grp))
    w = np.array([1. / (grp == g).sum() / len(groups) for g in grp]); mu = (w[:, None] * Z).sum(0)
    Y = np.sqrt(w)[:, None] * (Z - mu); _, S, Vt = np.linalg.svd(Y, full_matrices=False); B = Vt[:2]
    evr = (S ** 2 / (S ** 2).sum())
    _, Su, _ = np.linalg.svd(Z - Z.mean(0), full_matrices=False); evr_u = Su ** 2 / (Su ** 2).sum()
    xy = (Z - mu) @ B.T; off = np.linalg.norm((Z - mu) - xy @ B, axis=1); inpl = np.linalg.norm(xy, axis=1)
    half = margin * np.abs(xy).max(); g = np.linspace(-half, half, grid); A, Bm = np.meshgrid(g, g, indexing="ij")
    # teachers: both runs, every checkpoint
    lqs = []
    for r in RUNS:
        Lt = ev.Light(r)
        lqs += [np.asarray(Lt.lq(ckpt(r, it)["teacher"])) for it in its]
    LQ = jnp.asarray(np.stack(lqs)[:, 1:]); QQ = jnp.exp(LQ); xs = jnp.asarray(np.asarray(Mo.x[1:]))
    cross = jnp.sum(jnp.where(QQ > 0, QQ * LQ, 0.), axis=(1, 2)) / Mo.L                            # sum q log q / L per teacher

    def f(W):
        lp, _, la = Mo.outputs(W, False)
        nll = -jnp.take_along_axis(lp, xs[:, None], 1).mean()
        lat = cross - jnp.einsum("tlk,lk->t", jnp.where(QQ > 0, QQ, 0.), jnp.where(QQ.sum(0) > 0, la, 0.)) / Mo.L
        return nll, Pj._soft(W, frozen=False)[0], lat
    F = jax.jit(jax.vmap(f))
    Wg = np.stack([(Q @ (mu + a * B[0] + b * B[1])).reshape(shp) for a, b in zip(A.ravel(), Bm.ravel())])
    outs = [[], [], []]
    for s in range(0, len(Wg), 8):
        for o, v in zip(outs, F(jnp.asarray(Wg[s:s + 8]))):
            o.append(np.asarray(v))
    nll, tv, lat = (np.concatenate(o) for o in outs)
    Wc = np.stack([ckpt(r, it)["W"] for r in RUNS for it in its]); cn, ct, cl = (np.asarray(v) for v in F(jnp.asarray(Wc)))
    # validation: latent KL of the JEPA checkpoint at 500 against its own teacher, vs the established objective
    C = jj.gd.Ctx("jepa"); k = its.index(500)
    ref = float(C.vg_lat(jnp.asarray(ckpt("jepa", 500)["W"]), C.teacher_target("jepa", 500))[0])
    check = dict(latent_ours=float(cl[len(its) + k, len(its) + k]), latent_reference=ref,
                 nll_ours=float(cn[len(its) + k]), nll_reference=float(C.vg_nll(jnp.asarray(ckpt("jepa", 500)["W"]))[0]))
    summ = dict(n_points=len(Z), groups={g_: int((grp == g_).sum()) for g_ in groups}, evr_balanced=evr[:6].tolist(), evr_unweighted=evr_u[:6].tolist(),
                off_plane={g_: dict(mean=float(off[grp == g_].mean()), max=float(off[grp == g_].max()),
                                    mean_ratio_to_in_plane=float((off[grp == g_] / np.maximum(inpl[grp == g_], 1e-12)).mean())) for g_ in groups},
                half_width=float(half), check=check, traces_included=False, seconds=time.perf_counter() - t0)
    np.savez_compressed(OUT / "global.npz", basis=B, mu=mu, xy=xy, off=off, grp=grp, meta=np.array(meta), grid=g, its=np.array(its),
                        nll=nll.reshape(A.shape), tv=tv.reshape(A.shape), lat=lat.reshape(A.shape + (2, len(its))),
                        ckpt_nll=cn.reshape(2, len(its)), ckpt_tv=ct.reshape(2, len(its)), ckpt_lat=cl.reshape(2, len(its), 2, len(its)),
                        QB=Q @ B.T, summary=json.dumps(summ))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
