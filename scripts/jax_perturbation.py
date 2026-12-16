"""Two-stage perturbation study of NLL- and JEPA-trained CSCG checkpoints (iterations 500, 1500, 5000).

Stage 1 (`--stage s1 --run R`), per checkpoint:
  directions (unit, gauge-reduced logits, applied as W0 + r * Q z):
    random0..15                 isotropic controls (same seeds for every checkpoint)
    nll_descent, lat_descent    -grad of observation NLL / latent KL (teacher frozen at the checkpoint)
    tv_helpful, tv_harmful      -/+ grad of soft-projected physical TV
    flat_lat, flat_tv_helpful, flat_tv_harmful   the same with the NLL gradient projected out (first-order NLL-flat)
  radii 1, 3, 10, 30 -> exact NLL, latent KL, JEPA = NLL + latent, soft TV and their gradients at every point;
  short local traces from the checkpoint (100 exact training steps under NLL and under JEPA, Adam state and EMA teacher
  resumed); a 2-D PCA basis of {perturbed points, trace points} (shared by all surfaces of the checkpoint); exact surfaces
  and gradients on a grid in that plane.
Stage 2 (`--stage s2 --run R`): a few perturbations per checkpoint selected from stage 1 (random controls,
  observation-flat / latent-sensitive, physically harmful / helpful, harmful-but-NLL-flat), plus the unperturbed
  checkpoint as reference; optimisation resumed from each under NLL and under JEPA (exact training step:
  same Adam state and EMA teacher rule) for a short horizon; NLL, latent KL to the frozen checkpoint teacher, soft TV and
  distance to the reference trajectory recorded.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax_deep_cscg as jd  # noqa: E402
import jax_hessian as jh  # noqa: E402
import jax_landscape as jl  # noqa: E402
import jax_landscape_evolution as ev  # noqa: E402
import jax_landscape_geometry as jg  # noqa: E402
import jax_landscape_projection as lp_  # noqa: E402

OUT = jl.LAND / "perturbation"
ITS = (500, 1500, 5000)
RADII = (1., 3., 10., 30.)
N_RANDOM = 16


class Lab:
    def __init__(self):
        self.jax = jax = jd.setup(); import jax.numpy as jnp
        import optax
        self.jnp = jnp; self.optax = optax
        self.P = {k: dict(np.load(jl.MECH / "problems" / f"{k}_seed=0.npz")) for k in ("nll", "jepa")}
        nll, latent, self.smooth = jh.objectives(self.P["nll"])
        self.Q = jg.Qmat(); self.Pj = Pj = lp_.Proj()

        def f3(W, lq):
            lT = jax.nn.log_softmax(W, -1)
            return jnp.stack([nll(lT), latent(lT, lq), Pj._soft(W, frozen=False)[0]])
        self.vals = jax.jit(jax.vmap(f3, in_axes=(0, None)))
        self.vjac = jax.jit(jax.vmap(lambda W, lq: (f3(W, lq), jax.jacrev(f3)(W, lq)), in_axes=(0, None)))
        self.lq_of = jax.jit(lambda T: self.smooth(jnp.log(T))[1])
        self.steps = {}
        for k in ("nll", "jepa"):
            _, opt, _, update, _, _, _ = jd.make_step(self.P[k]); self.opt = opt
            self.steps[k] = jax.jit(jax.vmap(lambda p, s, t, u=update: u(p, s, t)[:3]))

    def state(self, C, B):
        jnp = self.jnp; st = self.opt.init({"W": jnp.asarray(C["W"])})
        rep = lambda a: jnp.repeat(jnp.asarray(a)[None], B, 0)                         # noqa: E731
        s0 = st[0]._replace(count=rep(np.asarray(C["adam_count"], dtype=np.int32)), mu={"W": rep(C["adam_mu"])}, nu={"W": rep(C["adam_nu"])})
        return (s0,) + tuple(jax_tree_rep(self.jax, s, B) for s in st[1:])

    def evaluate(self, Ws, lq, grads=True, chunk=8):
        jnp = self.jnp; V, G = [], []
        for s in range(0, len(Ws), chunk):
            if grads:
                v, g = self.vjac(jnp.asarray(Ws[s:s + chunk]), lq); G.append(np.asarray(g).reshape(len(v), 3, -1))
            else:
                v = self.vals(jnp.asarray(Ws[s:s + chunk]), lq)
            V.append(np.asarray(v))
        return np.concatenate(V), (np.concatenate(G) if grads else None)

    def run(self, kind, W, C, teacher, n_steps, every):
        """Exact training steps from a batch of starting W [B, 4, K, K] with the checkpoint's Adam state and teacher."""
        jnp = self.jnp; B = len(W); params = {"W": jnp.asarray(W)}; st = self.state(C, B)
        T = jnp.repeat(jnp.asarray(teacher)[None], B, 0); rec = [np.asarray(W)]
        for i in range(1, n_steps + 1):
            params, st, T2 = self.steps[kind](params, st, T)
            if kind == "jepa":
                T = T2
            if i % every == 0:
                rec.append(np.asarray(params["W"]))
        return np.stack(rec, 1)                                                          # [B, n_rec, 4, K, K]


def jax_tree_rep(jax, s, B):
    return jax.tree_util.tree_map(lambda a: jax.numpy.repeat(jax.numpy.asarray(a)[None], B, 0), s)


def ckpt(run, it):
    return dict(np.load(jl.MECH / "runs" / run / "seed=0" / f"iteration={it}.npz"))


def centre(W):
    return W - W.mean(-1, keepdims=True)


def stage_s1(args, lab=None):
    lab = lab or Lab(); jnp = lab.jnp; Q = lab.Q; shp = (4, 40, 40)
    rng = np.random.default_rng(0); R = rng.standard_normal((N_RANDOM, Q.shape[1])); R /= np.linalg.norm(R, axis=1, keepdims=True)
    for it in args.its:
        out = OUT / args.run / f"it={it}"; out.mkdir(parents=True, exist_ok=True); t0 = time.perf_counter()
        C = ckpt(args.run, it); W0 = C["W"]; lq = lab.lq_of(jnp.asarray(C["teacher"]))
        v0, g0 = lab.evaluate(W0[None], lq); gz = g0[0] @ Q                              # [3, n] reduced gradients
        un = lambda v: v / np.linalg.norm(v)                                           # noqa: E731
        perp = lambda g: g - (g @ un(gz[0])) * un(gz[0])                                # noqa: E731
        D = {f"random{i}": R[i] for i in range(N_RANDOM)}
        D.update(nll_descent=-un(gz[0]), lat_descent=-un(gz[1]), tv_helpful=-un(gz[2]), tv_harmful=un(gz[2]),
                 flat_lat=-un(perp(gz[1])), flat_tv_helpful=-un(perp(gz[2])), flat_tv_harmful=un(perp(gz[2])))
        names = list(D); Z = np.stack([D[k] for k in names])
        pts = [(n, r) for n in names for r in RADII]
        Ws = np.stack([W0 + r * (Q @ D[n]).reshape(shp) for n, r in pts])
        vals, grads = lab.evaluate(Ws, lq); t1 = time.perf_counter()
        tr = {k: lab.run(k, W0[None], C, C["teacher"], args.trace, 10)[0] for k in ("nll", "jepa")}
        t2 = time.perf_counter()
        # PCA basis of displacements (reduced coordinates): perturbed points and trace points
        disp = np.concatenate([np.array([r * D[n] for n, r in pts]),
                               *[(centre(tr[k]) - centre(W0)[None]).reshape(len(tr[k]), -1) @ Q for k in tr]])
        _, S, Vt = np.linalg.svd(disp, full_matrices=False); B2 = Vt[:2]
        ev_ = (S ** 2 / (S ** 2).sum())[:5]
        prj = lambda z: z @ B2.T                                                        # noqa: E731
        lim = 1.15 * np.abs(prj(disp)).max(); g = np.linspace(-lim, lim, args.grid); A, Bm = np.meshgrid(g, g, indexing="ij")
        Wg = np.stack([W0 + (Q @ (a * B2[0] + b * B2[1])).reshape(shp) for a, b in zip(A.ravel(), Bm.ravel())])
        gv, gg = lab.evaluate(Wg, lq); t3 = time.perf_counter()
        np.savez_compressed(out / "s1.npz", names=np.array(names), radii=np.array(RADII), Z=Z, pts=np.array([f"{n}|{r:g}" for n, r in pts]),
                            v0=v0[0], g0=gz, vals=vals, gproj=grads @ Q @ B2.T, gnorm=np.linalg.norm(grads @ Q, axis=-1),
                            basis=B2, evr=ev_, pts_xy=prj(np.array([r * D[n] for n, r in pts])),
                            trace_nll_xy=prj((centre(tr["nll"]) - centre(W0)[None]).reshape(len(tr["nll"]), -1) @ Q),
                            trace_jepa_xy=prj((centre(tr["jepa"]) - centre(W0)[None]).reshape(len(tr["jepa"]), -1) @ Q),
                            trace_nll_vals=lab.evaluate(tr["nll"], lq, grads=False)[0], trace_jepa_vals=lab.evaluate(tr["jepa"], lq, grads=False)[0],
                            grid=g, grid_vals=gv.reshape(A.shape + (3,)), grid_gproj=(gg @ Q @ B2.T).reshape(A.shape + (3, 2)))
        print(args.run, it, f"cloud {len(pts)} pts {t1 - t0:.0f}s, traces {t2 - t1:.0f}s, grid {args.grid}^2 {t3 - t2:.0f}s, "
              f"PCA var {np.round(ev_[:3], 3).tolist()}", flush=True)


def select(s1):
    """Stage-2 subset, by named family (stage-1 values are reported alongside): radius-matched random controls, a larger
    random control with a functional change comparable to the structured directions, first-order NLL-flat
    latent-sensitive and physically harmful / helpful directions, and the full-gradient physically harmful / helpful ones."""
    pts = [str(p) for p in s1["pts"]]
    want = {"random_r10_a": "random0|10", "random_r10_b": "random1|10", "random_r30": "random2|30",
            "obsflat_latsensitive": "flat_lat|10", "obsflat_tv_harmful": "flat_tv_harmful|10", "obsflat_tv_helpful": "flat_tv_helpful|10",
            "tv_harmful": "tv_harmful|10", "tv_helpful": "tv_helpful|10"}
    return {k: pts.index(v) for k, v in want.items()}


def stage_s2(args, lab=None):
    lab = lab or Lab(); Q = lab.Q; shp = (4, 40, 40)
    for it in args.its:
        out = OUT / args.run / f"it={it}"; s1 = dict(np.load(out / "s1.npz")); t0 = time.perf_counter()
        C = ckpt(args.run, it); W0 = C["W"]; lq = lab.lq_of(lab.jnp.asarray(C["teacher"]))
        pick = select(s1); labels = ["reference"] + list(pick); pts = [str(p) for p in s1["pts"]]; names = [str(n) for n in s1["names"]]
        Ws = [W0]
        for k in pick:
            n, r = pts[pick[k]].split("|"); Ws.append(W0 + float(r) * (Q @ s1["Z"][names.index(n)]).reshape(shp))
        Ws = np.stack(Ws); res = {}
        for kind in ("nll", "jepa"):
            tr = lab.run(kind, Ws, C, C["teacher"], args.horizon, args.every)            # [B, n_rec, ...]
            B, n_rec = tr.shape[:2]
            vals = lab.evaluate(tr.reshape((-1,) + shp), lq, grads=False)[0].reshape(B, n_rec, 3)
            dist = np.linalg.norm((centre(tr) - centre(tr[:1])).reshape(B, n_rec, -1), axis=-1)
            xy = ((centre(tr) - centre(W0)).reshape(B, n_rec, -1) @ Q) @ s1["basis"].T
            res[f"{kind}_vals"], res[f"{kind}_dist"], res[f"{kind}_xy"] = vals, dist, xy
            res[f"{kind}_W"] = tr.astype(np.float32)                                    # for re-projection
        np.savez_compressed(out / "s2.npz", labels=np.array(labels), picks=np.array([pts[pick[k]] for k in pick]),
                            steps=np.arange(0, args.horizon + 1, args.every), **res)
        print(args.run, it, "stage 2", {k: pts[i] for k, i in pick.items()}, f"{time.perf_counter() - t0:.0f}s", flush=True)


NEIGH = {500: (250, 500, 750), 1500: (1250, 1500, 1750), 5000: (4500, 4750, 5000)}


def zc(Q, W):
    """Absolute gauge-reduced coordinates of W (any leading batch shape)."""
    return centre(np.asarray(W)).reshape(-1, Q.shape[0]) @ Q


def stage_joint(args, lab=None):
    """Per iteration, one plane shared by the NLL- and JEPA-trained checkpoints. Points: each model's stage-1 random and
    directed perturbations, its 100-step NLL and JEPA traces (re-run exactly as in stage 1), and its neighbouring training
    checkpoints. Groups (model x category) are balanced to equal total weight. Axis 1 = the NLL -> JEPA checkpoint vector
    (both checkpoints lie exactly in the plane); axis 2 = the leading balanced joint principal direction orthogonal to it.
    Exact NLL, latent KL for both checkpoints' frozen teachers, and soft TV on a common grid."""
    lab = lab or Lab(); jnp, jax = lab.jnp, lab.jax; Q = lab.Q; shp = (4, 40, 40)
    nll, latent, _ = jh.objectives(lab.P["nll"]); Pj = lab.Pj

    def f4(W, lq1, lq2):
        lT = jax.nn.log_softmax(W, -1)
        return jnp.stack([nll(lT), latent(lT, lq1), latent(lT, lq2), Pj._soft(W, frozen=False)[0]])
    F = jax.jit(jax.vmap(f4, in_axes=(0, None, None)))
    out = OUT / "joint"; out.mkdir(parents=True, exist_ok=True)
    for it in args.its:
        t0 = time.perf_counter(); pts, grp, meta = [], [], []; C = {}; lq = {}
        for m in ("nll", "jepa"):
            C[m] = ckpt(m, it); W0 = C[m]["W"]; lq[m] = lab.lq_of(jnp.asarray(C[m]["teacher"]))
            s1 = dict(np.load(OUT / m / f"it={it}" / "s1.npz")); names = [str(n) for n in s1["names"]]
            for p_ in s1["pts"]:
                n, r = str(p_).split("|"); W = W0 + float(r) * (Q @ s1["Z"][names.index(n)]).reshape(shp)
                pts.append(zc(Q, W)[0]); grp.append(f"{m}:{'random' if n.startswith('random') else 'directed'}"); meta.append(str(p_))
            for k in ("nll", "jepa"):
                tr = lab.run(k, W0[None], C[m], C[m]["teacher"], args.trace, 10)[0]
                for i, W in enumerate(tr):
                    pts.append(zc(Q, W)[0]); grp.append(f"{m}:trace"); meta.append(f"trace_{k}|{i * 10}")
            for j in NEIGH[it]:
                pts.append(zc(Q, ckpt(m, j)["W"])[0]); grp.append(f"{m}:trajectory"); meta.append(f"ckpt|{j}")
        X = np.stack(pts); grp = np.array(grp); groups = sorted(set(grp))
        w = np.array([1. / (grp == g).sum() / len(groups) for g in grp])
        za, zb = zc(Q, C["nll"]["W"])[0], zc(Q, C["jepa"]["W"])[0]; mu = (za + zb) / 2
        d = (zb - za) / np.linalg.norm(zb - za)
        Y = np.sqrt(w)[:, None] * (X - mu)
        _, Sf, Vf = np.linalg.svd(Y, full_matrices=False)                               # unconstrained balanced PCA
        Yp = Y - np.outer(Y @ d, d); _, _, Vp = np.linalg.svd(Yp, full_matrices=False)
        B = np.stack([d, Vp[0]]); tot = (Y ** 2).sum()
        cap = dict(constrained=float(((Y @ B.T) ** 2).sum() / tot), unconstrained=float((Sf[:2] ** 2).sum() / tot),
                   cos_pc1_sep=float(abs(Vf[0] @ d)))
        xy = (X - mu) @ B.T; off = np.linalg.norm((X - mu) - xy @ B, axis=1)
        g = np.linspace(-args.half, args.half, args.grid); A, Bm = np.meshgrid(g, g, indexing="ij")
        Wg = np.stack([(Q @ (mu + a * B[0] + b * B[1])).reshape(shp) for a, b in zip(A.ravel(), Bm.ravel())])
        V = np.concatenate([np.asarray(F(jnp.asarray(Wg[s:s + 8]), lq["nll"], lq["jepa"])) for s in range(0, len(Wg), 8)])
        np.savez_compressed(out / f"it={it}.npz", basis=B, mu=mu, xy=xy, off=off, grp=grp, meta=np.array(meta), grid=g,
                            vals=V.reshape(A.shape + (4,)), capture=json.dumps(cap), ckpt_xy=np.array([(za - mu) @ B.T, (zb - mu) @ B.T]),
                            ckpt_vals=np.stack([np.asarray(F(jnp.asarray(C[m]["W"][None]), lq["nll"], lq["jepa"]))[0] for m in ("nll", "jepa")]))
        print("joint", it, f"{len(X)} points, separation {np.linalg.norm(zb - za):.1f}, capture {cap}, {time.perf_counter() - t0:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--stage", required=True); p.add_argument("--run", default="nll")
    p.add_argument("--its", type=int, nargs="+", default=list(ITS)); p.add_argument("--grid", type=int, default=21)
    p.add_argument("--trace", type=int, default=100); p.add_argument("--horizon", type=int, default=300); p.add_argument("--every", type=int, default=10)
    p.add_argument("--half", type=float, default=110.)
    a = p.parse_args(); lab = Lab()
    if a.stage in ("s1", "both"):
        stage_s1(a, lab)
    if a.stage in ("s2", "both"):
        stage_s2(a, lab)
    if a.stage == "joint":
        stage_joint(a, lab)


if __name__ == "__main__":
    main()
