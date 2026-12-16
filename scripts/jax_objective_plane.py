"""Objective-defined joint observation / transverse-latent planes (no trajectory displacements, no clone relabelling).

Reference points: the seed-0 NLL trajectory at iterations REFS (common reference for every arm).
At each reference z_ref (gauge-reduced logits, Q of jax_landscape_geometry) we sample independent isotropic directions
u ~ N(0, I) / |.| at radii RADII (N_PER per radius) and evaluate, at z_ref + r u:
  g_n     gradient of the observation NLL
  g_l     gradient of the latent KL against the FIXED oracle target (jax_oracle_teacher: exact ground-truth transitions,
          the oracle's own training correspondence; no relabelling of anything)
  g_perp  g_l - (g_l.g_n / |g_n|^2) g_n
(gradients of log-softmax objectives are row-centred, so z-gradients are exactly Q^T g_W).
Axes (gradient SVD, matrix-free in the 6240-dim space):
  e1 = dominant eigenvector of C_n = E[g_n g_n^T]      (top right-singular vector of the stacked g_n)
  e2 = dominant eigenvector of P C_perp P, P = I - e1 e1^T (top right-singular vector of stacked g_perp with e1 removed)
  orientation: mean descent direction (-g_n resp. -g_perp) has a positive component.
Diagnostics: captured gradient energy (fraction of tr C_n on e1 and on the plane; of tr C_perp on e2 and on the plane),
per-radius planes and their principal angles to the pooled plane, trajectory projections (NLL, EMA full JEPA, oracle full),
trajectory variance captured, off-plane distances from the affine plane through z_ref.
Stages
  axes                 all reference planes + diagnostics; common grid half-width   -> objective_planes.npz / .json
  grid --ref IT        41 x 41 grid on one plane: NLL, soft TV, C, oracle KL        -> objective_plane_it{IT}.npz
                       (canonical TV: scripts/jax_canonical_grid.py on the same file)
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
import jax_oracle_teacher as jo  # noqa: E402
import jax_transverse_eval as te  # noqa: E402

REFS = (0, 100, 250, 500, 5000)
RADII = (10., 30., 60.)
N_PER = 48
TRAJ = ("nll", "full", "ofull")
OUT = te.OUT / "objective_plane"


def setup():
    jax = jl.jd.setup(); import jax.numpy as jnp
    P = dict(np.load(jl.MECH / "problems" / "nll_seed=0.npz")); nll, latent, smooth = jh.objectives(P)
    Or = jo.Oracle(0); lq = jnp.asarray(Or.lq); Q = jg.Qmat()
    return jax, jnp, nll, latent, smooth, lq, Q


def stage_axes(a):
    jax, jnp, nll, latent, smooth, lq, Q = setup(); Qj = jnp.asarray(Q)
    grads = jax.jit(jax.vmap(lambda z: (lambda W: (jax.grad(lambda w: nll(jax.nn.log_softmax(w, -1)))(W).ravel() @ Qj,
                                                    jax.grad(lambda w: latent(jax.nn.log_softmax(w, -1), lq))(W).ravel() @ Qj))((Qj @ z).reshape(4, 40, 40))))
    Z = {arm: np.stack([np.load(te.run_dir(arm, 0) / f"iteration={it}.npz")["W"].ravel() @ Q for it in te.its_of(te.run_dir(arm, 0))]) for arm in TRAJ}
    its = {arm: te.its_of(te.run_dir(arm, 0)) for arm in TRAJ}
    rng = np.random.default_rng(a.seed); res, store = {}, {}
    t0 = time.perf_counter()

    def axes(Gn, Gp):
        e1 = np.linalg.svd(Gn, full_matrices=False)[2][0]
        Gp1 = Gp - np.outer(Gp @ e1, e1); e2 = np.linalg.svd(Gp1, full_matrices=False)[2][0]; e2 -= (e2 @ e1) * e1; e2 /= np.linalg.norm(e2)
        e1 = e1 * np.sign(-(Gn @ e1).mean() or 1.); e2 = e2 * np.sign(-(Gp @ e2).mean() or 1.)
        return np.stack([e1, e2])

    for ref in REFS:
        zr = Z["nll"][its["nll"].index(ref)]; Gn, Gp, rad = [], [], []
        for r in RADII:
            U = rng.standard_normal((N_PER, zr.size)); U /= np.linalg.norm(U, axis=1, keepdims=True)
            gn, gl = (np.asarray(v) for v in grads(jnp.asarray(zr + r * U)))
            dot = (gl * gn).sum(1); nn = (gn * gn).sum(1); gp = gl - np.where(nn > 1e-30, dot / np.maximum(nn, 1e-30), 0.)[:, None] * gn
            Gn.append(gn); Gp.append(gp); rad += [r] * N_PER
        Gn, Gp, rad = np.concatenate(Gn), np.concatenate(Gp), np.array(rad); B = axes(Gn, Gp)
        en = lambda G, V: float(((G @ V.T) ** 2).sum() / (G ** 2).sum())                                 # noqa: E731
        row = dict(energy=dict(C_n_e1=en(Gn, B[:1]), C_n_plane=en(Gn, B), C_perp_e2=en(Gp, B[1:]), C_perp_plane=en(Gp, B),
                               C_n_top_eig_frac=float(np.linalg.svd(Gn, compute_uv=False)[0] ** 2 / (Gn ** 2).sum())),
                   radius={})
        for r in RADII:                                                                                  # per-radius planes
            m = rad == r; Br = axes(Gn[m], Gp[m]); s = np.linalg.svd(B @ Br.T, compute_uv=False)
            row["radius"][str(r)] = dict(principal_angles_deg=np.degrees(np.arccos(np.clip(s, -1, 1))).tolist(), e1_abs_cos=float(abs(B[0] @ Br[0])),
                                         e2_abs_cos=float(abs(B[1] @ Br[1])), C_n_plane=en(Gn[m], B), C_perp_plane=en(Gp[m], B),
                                         gn_norm_mean=float(np.linalg.norm(Gn[m], axis=1).mean()), gperp_norm_mean=float(np.linalg.norm(Gp[m], axis=1).mean()))
        row["traj"] = {}
        for arm in TRAJ:
            D = Z[arm] - zr; xy = D @ B.T; off = np.linalg.norm(D - xy @ B, axis=1); Dc = Z[arm] - Z[arm].mean(0)
            row["traj"][arm] = dict(var_captured=float(((Dc @ B.T) ** 2).sum() / (Dc ** 2).sum()), off_mean=float(off.mean()), off_max=float(off.max()),
                                    off_final=float(off[-1]), xy_final=xy[-1].tolist())
            store[f"xy_{arm}_{ref}"] = xy; store[f"off_{arm}_{ref}"] = off
        store[f"B_{ref}"] = B; store[f"zref_{ref}"] = zr; res[str(ref)] = row
        e = row["energy"]; print(f"ref {ref}: C_n on e1 {e['C_n_e1']:.3f} plane {e['C_n_plane']:.3f} | C_perp on e2 {e['C_perp_e2']:.3f} plane {e['C_perp_plane']:.3f} | "
                                 + " ".join(f"{k} var {v['var_captured']:.2f} off {v['off_mean']:.0f}/{v['off_max']:.0f}" for k, v in row["traj"].items())
                                 + " | radius angles " + " ".join(f"{r}:{max(v['principal_angles_deg']):.0f}deg" for r, v in row["radius"].items()), f"{time.perf_counter() - t0:.0f}s", flush=True)
    h = 1.08 * max(np.abs(store[f"xy_{arm}_{ref}"]).max() for arm in TRAJ for ref in REFS)
    res["half_width"] = h; res["radii"] = list(RADII); res["n_per_radius"] = N_PER; res["refs"] = list(REFS)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "objective_planes.npz", half_width=h, **store, **{f"its_{arm}": np.array(its[arm]) for arm in TRAJ})
    (OUT / "objective_planes.json").write_text(json.dumps(res, indent=1)); print("common half-width", round(h, 1))


def stage_grid(a):
    jax, jnp, nll, latent, smooth, lq, Q = setup()
    import jax_landscape_projection as lp_
    Pj = lp_.Proj(); S = np.load(OUT / "objective_planes.npz"); B, zr, h = S[f"B_{a.ref}"], S[f"zref_{a.ref}"], float(S["half_width"])
    g = np.linspace(-h, h, a.res); t0 = time.perf_counter()

    def m(W):
        lT = jax.nn.log_softmax(W, -1); return jnp.stack([nll(lT), Pj._soft(W, frozen=False)[0], latent(lT, smooth(lT)[1]), latent(lT, lq)])
    F = jax.jit(jax.vmap(m))
    Wg = np.stack([(Q @ (zr + x * B[0] + y * B[1])).reshape(4, 40, 40) for x in g for y in g])
    V = np.concatenate([np.asarray(F(jnp.asarray(Wg[i:i + 16]))) for i in range(0, len(Wg), 16)]).reshape(len(g), len(g), 4)
    out = OUT / f"objective_plane_it{a.ref}.npz"
    np.savez_compressed(out, grid=g, B=B, mu=zr, nll=V[..., 0], tv=V[..., 1], C=V[..., 2], okl=V[..., 3], ref=a.ref,
                        **{k: S[k] for k in S.files if k.endswith(f"_{a.ref}") and (k.startswith("xy_") or k.startswith("off_"))},
                        **{k: S[k] for k in S.files if k.startswith("its_")})
    print(out.name, f"nll {V[..., 0].min():.3f}..{V[..., 0].max():.3f} okl {V[..., 3].min():.3f}..{V[..., 3].max():.3f}", f"{time.perf_counter() - t0:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument("stage", choices=["axes", "grid"]); p.add_argument("--ref", type=int, default=0)
    p.add_argument("--res", type=int, default=41); p.add_argument("--seed", type=int, default=0); a = p.parse_args()
    {"axes": stage_axes, "grid": stage_grid}[a.stage](a)


if __name__ == "__main__":
    main()
