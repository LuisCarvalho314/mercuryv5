"""EMA-coefficient sweep: per-arm stages that connect new runs to the existing analysis suite, plus new diagnostics.

Arms ema000 / ema010 / ema025 / ema050 / ema090: teacher coefficient beta = 0, 0.1, 0.25, 0.5, 0.9, trained by
scripts/jax_jepa_mechanism.py with problems/ema{b}_seed=0.npz (= jepa_seed=0.npz plus `ema_beta`; jax_deep_cscg.ema_tau).
Everything else is identical to the existing EMA arm (beta = 2^(-1/40) = 0.9828, the mechanism `jepa` run = transverse
`full` arm): initialisation, sequence, Adam lr 0.01, smoothing context (teacher forward-backward smoothing vs student
filtering), stop-gradient on the teacher target, teacher update after every Adam step. beta = 0: teacher = the current
student (post-update), so the retrospective smoothing asymmetry remains while parameter averaging is removed.

Stages (jax env):
  link --arm A      transverse run directory runs/A/seed=0 (checkpoint symlinks) + history.jsonl with the transverse
                    gradient statistics (nll, latent, c = g_l.g_n/|g_n|^2, norms, Adam update) at every checkpoint,
                    computed exactly as jax_transverse_intervention.stats(mode="full")
  objproj --arm A   projection of the trajectory onto the five existing objective planes (no new planes)
  teacher --arm A   teacher-student divergence at every checkpoint: gauge-reduced log-transition distance, occupancy-
                    weighted row KL(T_student || T_teacher), smoothed / filtered posterior KL(teacher || student), and
                    clone-symmetric / asymmetric fractions (orbit averaging) of g_NLL, g_latent, the applied gradient,
                    the Adam update and the teacher-student difference. nll arm: diagnostic EMA teacher; ofull: oracle.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax_hessian as jh  # noqa: E402
import jax_landscape as jl  # noqa: E402
import jax_landscape_geometry as jg  # noqa: E402
import jax_oracle_teacher as jo  # noqa: E402
import jax_soft_assignment as sa  # noqa: E402
import jax_transverse_eval as te  # noqa: E402

SWEEP = {"ema000": 0.0, "ema010": 0.1, "ema025": 0.25, "ema050": 0.5, "ema090": 0.9,
         **{f"hl{h:03d}": 2 ** (-1 / h) for h in (10, 20, 30, 80, 160)}}          # half-life arms: beta = 2^(-1/h)
BETA = {**SWEEP, "full": 2 ** (-1 / 40)}
OUT = te.OUT / "ema_sweep"
KEYS = ("nll", "latent", "c", "g_n", "g_l", "g_l_par", "g_l_perp", "g_applied", "adam_update")


def mech_dir(arm):
    return jl.MECH / "runs" / arm / "seed=0"


def stage_link(a):
    jax = jl.jd.setup(); import jax.numpy as jnp
    src = mech_dir(a.arm); assert (src / "done.json").exists(), "training not finished"
    dst = te.OUT / "runs" / a.arm / "seed=0"; dst.mkdir(parents=True, exist_ok=True)
    P = dict(np.load(jl.MECH / "problems" / f"{a.arm}_seed=0.npz")); _, _, loss_j, _, _, tau, _ = jl.jd.make_step(P)
    assert abs(tau - SWEEP[a.arm]) < 1e-15

    def two(W, T):
        v, aux = loss_j({"W": W}, jnp.log(T)); return jnp.stack([v, aux["nll"]])
    J = jax.jit(jax.jacrev(two)); V = jax.jit(two)
    rows = []
    for f in sorted(src.glob("iteration=*.npz"), key=lambda p: int(p.stem.split("=")[1])):
        it = int(f.stem.split("=")[1]); link = dst / f.name
        if not link.exists():
            os.symlink(f.resolve(), link)
        C = dict(np.load(f)); W, T = jnp.asarray(C["W"]), jnp.asarray(C["teacher"])
        vals = np.asarray(V(W, T)); Jm = np.asarray(J(W, T)); gt, gn = Jm[0], Jm[1]; gl = gt - gn
        nn = float((gn * gn).sum()); c = float((gl * gn).sum() / nn) if nn > 1e-30 else 0.; gpar = c * gn; gperp = gl - gpar
        u = jh.adam_update(C, gt); nrm = lambda v: float(np.sqrt((v * v).sum()))                       # noqa: E731
        rows.append(dict(iteration=it, mode="full", **dict(zip(KEYS, (float(vals[1]), float(vals[0] - vals[1]), c, nrm(gn), nrm(gl), nrm(gpar), nrm(gperp), nrm(gt), nrm(u))))))
    (dst / "history.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (dst / "config.json").write_text(json.dumps(dict(arm=a.arm, ema_beta=SWEEP[a.arm], source=str(src), note="checkpoint-only history (transverse stats at checkpoints)")))
    (dst / "done.json").write_text(json.dumps(dict(arm=a.arm, seed=0, linked=len(rows))))
    print(a.arm, "linked", len(rows), "checkpoints; c at 250/500:", [round(r["c"], 3) for r in rows if r["iteration"] in (250, 500)])


def stage_objproj(a):
    Q = jg.Qmat(); S = np.load(te.OUT / "objective_plane" / "objective_planes.npz"); d = te.run_dir(a.arm, 0); its = te.its_of(d)
    Z = np.stack([np.load(d / f"iteration={it}.npz")["W"].ravel() @ Q for it in its]); res = dict(its=its, refs={}); store = {}
    for ref in (0, 100, 250, 500, 5000):
        B, zr = S[f"B_{ref}"], S[f"zref_{ref}"]; D = Z - zr; xy = D @ B.T; off = np.linalg.norm(D - xy @ B, axis=1); Dc = Z - Z.mean(0)
        res["refs"][str(ref)] = dict(var_captured=float(((Dc @ B.T) ** 2).sum() / (Dc ** 2).sum()), off_mean=float(off.mean()), off_max=float(off.max()),
                                     off_final=float(off[-1]), xy_final=xy[-1].tolist(), xy=xy.tolist(), off=off.tolist())
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"objproj_{a.arm}.json").write_text(json.dumps(res))
    print(a.arm, "objective-plane projection:", {r: round(v["var_captured"], 3) for r, v in res["refs"].items()})


def stage_teacher(a):
    jax = jl.jd.setup(); import jax.numpy as jnp
    Q = jg.Qmat(); Or = jo.Oracle(0); co = Or.clone_obs
    P = dict(np.load(jl.MECH / "problems" / "nll_seed=0.npz")); nll, latent, smooth = jh.objectives(P); acts = np.asarray(P["a"])
    lsm = jax.jit(lambda lT: smooth(lT)[1])
    gn_f = jax.jit(jax.grad(lambda W: nll(jax.nn.log_softmax(W, -1))))
    gl_f = jax.jit(jax.grad(lambda W, lq: latent(jax.nn.log_softmax(W, -1), lq)))
    d = te.run_dir(a.arm, 0); rows = []

    def asym_frac(V):
        V = V - V.mean(-1, keepdims=True); S = sa.sym_project(V, co); A = V - S; t = float((V * V).sum())
        return float((A * A).sum() / t) if t > 0 else None

    def kl(lp, lq_):                                                                                 # mean_t KL(p || q), log inputs
        p = np.exp(lp); return float(np.mean(np.sum(np.where(p > 0, p * (lp - lq_), 0.), -1)))
    for it in te.its_of(d):
        C = dict(np.load(d / f"iteration={it}.npz")); W = C["W"]; T = C["teacher"]; lTs = np.asarray(jax.nn.log_softmax(jnp.asarray(W), -1)); lTt = np.log(T)
        diff = lTt - lTs
        lqs, lqt = np.asarray(lsm(jnp.asarray(lTs))), np.asarray(lsm(jnp.asarray(lTt)))
        lfs, lft = np.asarray(Or.filt_post(jnp.asarray(W))), np.asarray(Or.filt_post(jnp.asarray(lTt)))
        pf = np.exp(lfs); L = len(acts); occ = np.zeros(T.shape[:2])
        np.add.at(occ, acts, pf[:L]); occ /= occ.sum()                                               # visited (action, source clone) rows
        rowkl = np.sum(np.exp(lTs) * (lTs - lTt), -1)
        gn = np.asarray(gn_f(jnp.asarray(W))); gl = np.asarray(gl_f(jnp.asarray(W), jnp.asarray(lqt)))
        g = gn if a.arm == "nll" else gn + gl; u = np.asarray(jh.adam_update(C, g)).reshape(W.shape)
        rows.append(dict(iteration=it, param_dist=float(np.linalg.norm(diff.ravel() @ Q)), row_kl_occ=float((occ * rowkl).sum()), row_kl_max_visited=float(rowkl[occ > 1e-4 / occ.size].max()),
                         row_tv_occ=float((occ * 0.5 * np.abs(np.exp(lTs) - T).sum(-1)).sum()),
                         post_smooth_kl=kl(lqt, lqs), post_filter_kl=kl(lft, lfs),
                         asym_frac=dict(g_nll=asym_frac(gn), g_lat=asym_frac(gl), g_applied=asym_frac(g), adam=asym_frac(u), teacher_minus_student=asym_frac(diff)),
                         norms=dict(g_nll=float(np.linalg.norm(gn)), g_lat=float(np.linalg.norm(gl)), adam=float(np.linalg.norm(u)))))
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"teacher_{a.arm}.json").write_text(json.dumps(dict(arm=a.arm, beta=BETA.get(a.arm), rows=rows)))
    r = {x["iteration"]: x for x in rows}
    print(a.arm, "teacher-student: param dist 250/500/5000", [round(r[i]["param_dist"], 3) for i in (250, 500, 5000) if i in r],
          "| post smooth KL", [round(r[i]["post_smooth_kl"], 4) for i in (250, 500, 5000) if i in r])


def main():
    p = argparse.ArgumentParser(); p.add_argument("stage", choices=["link", "objproj", "teacher"]); p.add_argument("--arm", required=True)
    a = p.parse_args(); {"link": stage_link, "objproj": stage_objproj, "teacher": stage_teacher}[a.stage](a)


if __name__ == "__main__":
    main()
