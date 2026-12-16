"""Transverse learning: decomposition of the latent descent direction l = -grad L_latent into parts parallel and
orthogonal to the NLL descent direction n = -grad L_NLL, at every checkpoint of both runs.

Both gradients are evaluated at the SAME parameters (the checkpoint), each run with its own EMA teacher at that checkpoint
(for the NLL run this is the diagnostic teacher; its latent term is never applied in training).
Raw:            l_par = (l.n / |n|^2) n,  l_perp = l - l_par   (gauge-reduced coordinates).
Preconditioned: P = diag(1 / (sqrt(nu_hat) + eps)) frozen from the checkpoint's Adam state (W coordinates, no momentum);
                Pl and Pn decomposed the same way.
Compared with: the actual Adam update of the run (with momentum), the latent contribution to the actual optimiser,
                du_lat = adam(g_nll + g_lat) - adam(g_nll) at the same state (JEPA run), and realised displacements.
Directional quantities only (JVPs of the existing Jacobian model): per unit direction, observation Fisher energy,
filtered-latent Fisher energy, occupancy-weighted transition Fisher energy and first-order soft-TV change.
Separation: s_k = z_JEPA(k) - z_NLL(k); its increment ds_k = s_{k+1} - s_k.
Plane: fraction of each direction inside the fixed global joint-PCA plane.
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
import jax_landscape_guidance as gd  # noqa: E402
import jax_landscape_projection as lp_  # noqa: E402

GD = jl.LAND / "perturbation" / "global"


def decompose(l, n):
    c = float(l @ n / (n @ n)); par = c * n; return par, l - par, c


def main():
    t0 = time.perf_counter(); G = dict(np.load(GD / "global.npz")); B = G["basis"]; Pj = lp_.Proj(); out = {}
    for run in ("nll", "jepa"):
        Mo = jj.Model(run); jax, jnp = Mo.jax, Mo.jnp; Q = Mo.Q; Qj = jnp.asarray(Q); C = gd.Ctx(run); its = ev.its_of(run); rows = []
        xs = np.asarray(Mo.x[1:]); L = Mo.L
        for k, it in enumerate(its):
            Cd = gd.ckpt(run, it); W0 = jnp.asarray(Cd["W"]); lq = C.teacher_target(run, it)
            red = lambda W: np.asarray(W).ravel() @ Q                                                   # noqa: E731
            full = lambda z: np.asarray(Q @ z).reshape(Cd["W"].shape)                                    # noqa: E731
            gn = red(C.vg_nll(W0)[1]); gl = red(C.vg_lat(W0, lq)[1]); gt = red(Pj.soft_full_vg(W0)[1])
            n, l = -gn, -gl
            cnt = float(Cd["adam_count"]); nuh = np.asarray(Cd["adam_nu"]) / (1 - 0.999 ** cnt) if cnt > 0 else None
            Pre = (lambda z: red(full(z) / (np.sqrt(nuh) + 1e-7))) if nuh is not None else (lambda z: z.copy())  # noqa: E731
            Pn, Pl = Pre(n), Pre(l)
            lpar, lperp, c = decompose(l, n); Plpar, Plperp, cP = decompose(Pl, Pn)
            u_nll = red(ev.jh.adam_update(Cd, full(gn))); u_jepa = red(ev.jh.adam_update(Cd, full(gn + gl)))        # optax update = actual step
            u_run = u_nll if run == "nll" else u_jepa; du_lat = u_jepa - u_nll
            step = red(gd.ckpt(run, its[k + 1])["W"] - Cd["W"]) if k + 1 < len(its) else None
            dirs = dict(n=n, l=l, l_par=lpar, l_perp=lperp, Pn=Pn, Pl=Pl, Pl_par=Plpar, Pl_perp=Plperp, u_run=u_run, du_lat=du_lat)
            if step is not None:
                dirs["step"] = step
            names = list(dirs); V = np.stack([dirs[m] for m in names]); nr = np.linalg.norm(V, axis=1); U = V / np.maximum(nr, 1e-300)[:, None]
            # directional sensitivities (unit directions)
            outs, jv = jax.linearize(lambda z: Mo.outputs(W0 + (Qj @ z).reshape(W0.shape), False), jnp.zeros(Mo.n))
            lp, lpi, la = (np.asarray(o) for o in outs); p, al = np.exp(lp), np.exp(la)
            dlp, _, dla = (np.asarray(t) for t in jax.vmap(jv)(jnp.asarray(U)))
            fe = lambda s_, D: np.einsum("blk,blk->b", D, s_[None] * D - s_[None] * (s_[None] * D).sum(-1, keepdims=True)) / L  # noqa: E731
            F_obs = fe(p, dlp); F_alpha = fe(al, np.where(al[None] > 0, dla, 0.))
            T = np.exp(np.asarray(jax.nn.log_softmax(W0, -1))); f0 = np.exp(np.asarray(jl.jd.normalise(Mo.mask[Mo.x[0]])))
            prev = np.concatenate([f0[None], al[:-1]]); occ = np.zeros((4, Mo.K)); np.add.at(occ, np.asarray(Mo.a), prev); occ /= L
            dW = (U @ Q.T).reshape(len(U), 4, Mo.K, Mo.K); dlT = dW - (T[None] * dW).sum(-1, keepdims=True)
            F_T = np.einsum("bakj,bakj,ak->b", dlT, T[None] * dlT - T[None] * (T[None] * dlT).sum(-1, keepdims=True), occ)
            dTV_unit = U @ gt                                                                                     # first-order TV change per unit length
            cosTV = -dTV_unit / np.linalg.norm(gt)
            row = dict(iteration=it, c_raw=c, c_pre=cP, tv_grad_norm=float(np.linalg.norm(gt)),
                       **{f"{m}|{q}": float(v) for m, nrm, fo, fa, ft, dt, ct, inpl in
                          zip(names, nr, F_obs, F_alpha, F_T, dTV_unit, cosTV, np.linalg.norm(U @ B.T, axis=1))
                          for q, v in (("norm", nrm), ("F_obs", fo), ("F_alpha", fa), ("F_T", ft), ("dTV_unit", dt), ("cosTV", ct), ("inplane", inpl))},
                       proj={m: (B @ U[i]).tolist() for i, m in enumerate(names) if m in ("n", "Pn", "l_perp", "Pl_perp", "du_lat")})
            rows.append(row)
        out[run] = rows; print(run, f"{time.perf_counter() - t0:.0f}s", flush=True)
        if run == "nll":
            zN = {it: gd.ckpt("nll", it)["W"].ravel() @ Q for it in its}
    zJ = {it: gd.ckpt("jepa", it)["W"].ravel() @ Q for it in its}
    sep = {it: zJ[it] - zN[it] for it in its}; its = list(its)
    for run in ("nll", "jepa"):
        for k, row in enumerate(out[run]):
            it = row["iteration"]; s = sep[it]; row["sep_norm"] = float(np.linalg.norm(s))
            if k + 1 < len(its):
                ds = sep[its[k + 1]] - s; row["dsep_norm"] = float(np.linalg.norm(ds)); row["dsep_inplane"] = float(np.linalg.norm(B @ ds) / max(np.linalg.norm(ds), 1e-300))
    # cosines with the separation increment need the vectors again: recompute cheaply from stored gradients is not possible,
    # so a second light loop evaluates them (gradients only, no JVPs)
    for run in ("nll", "jepa"):
        C = gd.Ctx(run); Q = jj.jg.Qmat()
        for k, row in enumerate(out[run][:-1]):
            it = row["iteration"]; Cd = gd.ckpt(run, it); W0 = Cd["W"]; lq = C.teacher_target(run, it)
            gn = np.asarray(C.vg_nll(W0)[1]).ravel() @ Q; gl = np.asarray(C.vg_lat(W0, lq)[1]).ravel() @ Q
            _, lperp, _ = decompose(-gl, -gn); ds = sep[its[k + 1]] - sep[it]
            cnt = float(Cd["adam_count"]); nuh = np.asarray(Cd["adam_nu"]) / (1 - 0.999 ** cnt) if cnt > 0 else np.ones_like(W0)
            Pre = lambda z: ((Q @ z).reshape(W0.shape) / (np.sqrt(nuh) + 1e-7)).ravel() @ Q                     # noqa: E731
            _, Plperp, _ = decompose(Pre(-gl), Pre(-gn))
            u_nll = (ev.jh.adam_update(Cd, (Q @ gn).reshape(W0.shape)) @ Q); u_j = (ev.jh.adam_update(Cd, (Q @ (gn + gl)).reshape(W0.shape)) @ Q)
            cs = lambda a, b: float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-300))                 # noqa: E731
            row["cos_dsep"] = dict(n=cs(-gn, ds), l_perp=cs(lperp, ds), Pn=cs(Pre(-gn), ds), Pl_perp=cs(Plperp, ds), du_lat=cs(u_j - u_nll, ds),
                                   u_run=cs(u_nll if run == "nll" else u_j, ds))
        print(run, "sep", f"{time.perf_counter() - t0:.0f}s", flush=True)
    (GD / "transverse.json").write_text(json.dumps(out, indent=1)); print("wrote transverse.json", f"{time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
