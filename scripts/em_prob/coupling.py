"""Analysis E: directional teacher-student coupling of asymmetric EM at one checkpoint (student fixed, teacher perturbed).

F(R) = rowNorm(D(T; q^R) + kappa) is the asymmetric EM update of the UNCHANGED checkpoint student T under teacher R.
For a teacher direction u (tangent at R, unit uniform Fisher norm at R):
  teacher posterior change   M_R(u), Mmarg_R(u), Mpair_R(u)          (directional.Directional at base R; exact)
  student update change      dT' = d/deps F(R + eps u)                 (exact jvp), ||dT'||_F at T' = F(R)
  student posterior change   M_T'(dT'), Mmarg_T'(dT')                 (posterior of the UPDATED student, exact)
  gain                       sqrt(M_T'(dT') / M_R(u)): trajectory-posterior change of the updated student per unit
                             trajectory-posterior change of the teacher (both in Fisher units)
  consequences               slopes of training / held-out NLL, soft / canonical TV of T' along dT'
Directions
  actual_step   F(R_k) - R_k: the exact direction of the EMA teacher's NEXT one-step update
                (R_{k+1} - R_k = (1 - beta)(F(R_k) - R_k)), reconstructed deterministically from the checkpoint
  coarse        R_k - R_prev (previous saved checkpoint; aggregates k - prev updates; labelled with the interval)
  to_student    T_k - R_k
  to_oracle     R_oracle(aligned to the student's clone ids) - R_k     (alignment confidence reported)
  rand_iso_j    32 Fisher-isotropic random tangents at R (as directional.random_tangent)
Finite check (actual_step, to_student, rand_iso_0/1): eps in {0.1, 0.03, 0.01} when feasible: ||F(R + eps u) - F(R)||_F
/ eps vs ||dT'||_F and 2 KL(q_T' || q_F(R + eps u)) / eps^2 vs M_T'(dT').
This is a local, directional probe of the coupled map; not a joint Jacobian, attractor or stability analysis.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "scripts")]
import em_core as ec  # noqa: E402
import prob_core as pc  # noqa: E402
import directional as dr  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

OUT = ROOT / "results/diagnostics/em_prob_space_l23"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--source", default="em"); ap.add_argument("--arm", default="hl080")
    ap.add_argument("--iterations", default="50,100,250,500,1500,5000,20000"); ap.add_argument("--random", type=int, default=32)
    args = ap.parse_args()
    import evolution as evo
    import metrics as mt
    P = np.load(OUT / "problem_seed=0.npz"); n_obs = len(P["x"]) if args.source == "em" else 5000
    x, a, pos = P["x"][:n_obs], P["a"][:n_obs - 1], P["pos"][:n_obs]
    E = ec.EM(ec.layout(x, a, P["clone_obs"])); Mt = mt.Metrics(P["clone_obs"], x, a, pos, P["sym_of_pos"])
    DS = dr.Directional(E, walks=Mt.walks, proj=Mt.proj); DR = dr.Directional(E)
    R_or = ec.oracle_tensor(P["T_true"], P["pi"])
    out = OUT / "coupling" / f"{args.source}_{args.arm}"; out.mkdir(parents=True, exist_ok=True)
    have = evo.iterations(args.source, args.arm)

    for it in [int(s) for s in args.iterations.split(",")]:
        f = out / f"iteration={it}.json"
        if f.exists() or it not in have:
            continue
        t0 = time.perf_counter(); T, R = evo.load(args.source, args.arm, it); Tj = jnp.asarray(T)
        assert R is not None, "coupling needs a teacher"
        F = jax.jit(lambda Rx: E.m_step(E.scatter(E.resp(E.infer(Tj), E.infer(Rx)["q_next"]))))
        Fj = jax.jit(lambda Rx, u: jax.jvp(F, (Rx,), (u,)))
        Tp = np.asarray(F(jnp.asarray(R)))
        DS.base(Tp); DR.base(R)
        prev = max([i for i in have if i < it], default=None)
        dirs = {"actual_step": Tp - R, "to_student": T - R}
        if prev is not None:
            dirs["coarse"] = R - evo.load(args.source, args.arm, prev)[1]
        Ra, sigma, conf = dr.align_oracle(E, T, R_or, P["clone_obs"]); dirs["to_oracle"] = Ra - R
        rng = np.random.default_rng([1, it])
        for j in range(args.random):
            dirs[f"rand_iso_{j}"] = dr.random_tangent(R, rng)
        res = dict(source=args.source, arm=args.arm, iteration=it, coarse_interval=(it - prev) if prev is not None else None,
                   oracle_alignment_confidence=conf, actual_step_fisher_norm=pc.fisher_norm(Tp - R, R),
                   student_update_fr=pc.fisher_rao(T, Tp), teacher_student_fr=pc.fisher_rao(R, T), directions={})
        for k, v in dirs.items():
            nv = pc.fisher_norm(v, R)
            if not np.isfinite(nv) or nv == 0:
                res["directions"][k] = dict(raw_fisher_norm=nv, skipped=True); continue
            u = v / nv
            qt = DR.quantities(u)
            _, dTp = Fj(jnp.asarray(R), jnp.asarray(u)); dTp = np.asarray(dTp)
            ns = pc.fisher_norm(dTp, Tp)
            qs = DS.quantities(dTp)
            r = dict(raw_fisher_norm=nv, teacher_M_per_transition=qt["M_per_transition"], teacher_Mmarg=qt["Mmarg"],
                     teacher_Mpair=qt["Mpair"], student_update_change_fisher=ns,
                     student_M_per_transition=qs["M_per_transition"], student_Mmarg=qs["Mmarg"], student_Mpair=qs["Mpair"],
                     gain=float(np.sqrt(max(qs["M"], 0) / qt["M"])) if qt["M"] > 0 else None,
                     slope_train_nll=qs["slope_train_nll"], slope_heldout_nll_bits=qs.get("slope_heldout_nll_bits"),
                     slope_soft_tv=qs.get("slope_soft_tv"), slope_canonical_tv=qs.get("slope_canonical_tv"))
            if k in ("actual_step", "to_student", "rand_iso_0", "rand_iso_1", "to_oracle"):
                PTp = pc.Post(E, Tp); sweep = []
                for eps in (0.1, 0.03, 0.01):
                    ok = eps <= dr.feasible_eps(R, u); s = dict(eps=eps, feasible=bool(ok))
                    if ok:
                        Tq = np.asarray(F(jnp.asarray(R + eps * u)))
                        s.update(update_change_fd=pc.fisher_norm(Tq - Tp, Tp) / eps,
                                 student_posterior_fd=2 * pc.trajectory_kl(PTp, pc.Post(E, Tq)) / eps ** 2,
                                 teacher_posterior_fd=2 * pc.trajectory_kl(pc.Post(E, R), pc.Post(E, R + eps * u)) / eps ** 2)
                    sweep.append(s)
                r["finite"] = dict(exact_update_change=ns, exact_student_M=qs["M"], exact_teacher_M=qt["M"], sweep=sweep)
            res["directions"][k] = r
        res["seconds"] = time.perf_counter() - t0
        f.write_text(json.dumps(res, default=float))
        D_ = res["directions"]; rnd = [D_[k] for k in D_ if k.startswith("rand") and not D_[k].get("skipped")]
        med = lambda q: float(np.median([d[q] for d in rnd]))                    # noqa: E731
        print(f"{args.source}/{args.arm} it {it}: " + " | ".join(
            f"{k}: tM {D_[k]['teacher_M_per_transition']:.3g} dT' {D_[k]['student_update_change_fisher']:.3g} gain {D_[k]['gain']:.3g}"
            for k in ("actual_step", "coarse", "to_student", "to_oracle") if k in D_ and not D_[k].get("skipped"))
            + f" | random med: tM {med('teacher_M_per_transition'):.3g} dT' {med('student_update_change_fisher'):.3g} gain {med('gain'):.3g}"
            + f" | {res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
