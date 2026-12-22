"""EMPacked on a real room problem (room_prepare.py) against the established numba / numpy routines, where em_core.EM
no longer fits in memory: one-pass expected counts vs CHMM updateC (xi) and distillation.replay_terms (D, EMA-style
teacher and oracle teacher), and an NLL-EM trajectory vs CHMM learn_em_T started at the same T0.
<jax python> scripts/em_prob/validate_room.py --N 12 [--iterations 20]  -> results/diagnostics/em_rooms/validation/room_N{N}.json
"""
import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(HERE))
OUT = ROOT / "results/diagnostics/em_rooms"; PROJECT_PY = ROOT / ".venv/bin/python" if (ROOT / ".venv/bin/python").exists() else ROOT.parents[2] / ".venv/bin/python"

def chmm_trajectory(path, iterations):
    sys.path[:0] = [str((ROOT if (ROOT / "external/naturecomm_cscg").exists() else ROOT.parents[2]) / "external/naturecomm_cscg")]; import chmm_actions as ch
    z = dict(np.load(path)); x, a = z["x"].astype(np.int64), z["a"].astype(np.int64)
    m = ch.CHMM(np.bincount(z["clone_obs"]).astype(np.int64), x, np.r_[a, 0], pseudocount=0.002, dtype=np.float64, seed=0)
    m.T = z["T_xi"].copy(); t0 = time.perf_counter()
    m.learn_em_T(x, np.r_[a, 0], n_iter=iterations, term_early=False)
    np.savez(path.with_name("chmm_traj_out.npz"), T=m.T, seconds=(time.perf_counter() - t0) / iterations)

def main():
    p = argparse.ArgumentParser(); p.add_argument("--N", type=int); p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--chmm-trajectory"); args = p.parse_args()
    if args.chmm_trajectory:
        chmm_trajectory(Path(args.chmm_trajectory), args.iterations); return
    import em_core as ec, jax, jax.numpy as jnp
    P = dict(np.load(OUT / f"N{args.N}/seed=0/problem.npz")); L = ec.layout(P["x"], P["a"], P["clone_obs"])
    E = ec.EMPacked(L, kappa=0.002, stats="gemm"); Es = ec.EMPacked(L, kappa=0.002, stats="scan")
    T0 = jnp.asarray(P["T0"]); Ra = E.step_nll(E.step_nll(T0)[0])[0]; Ta = T0          # a distinct teacher
    R_or = jnp.asarray(ec.oracle_tensor(P["T_true"], P["pi"]))
    tmp = OUT / "validation" / f"room_N{args.N}_refs.npz"
    np.savez(tmp, x=P["x"], a=P["a"], clone_obs=P["clone_obs"], T_xi=np.asarray(T0), T_asym=np.asarray(Ta), R_asym=np.asarray(Ra),
             T_oracle=np.asarray(T0), R_oracle=np.asarray(R_or))
    t0 = time.perf_counter()
    subprocess.run([str(PROJECT_PY), str(HERE / "validate_packed.py"), "--references", str(tmp)], check=True)
    ref_s = time.perf_counter() - t0; est = dict(np.load(tmp.with_name("references_out.npz"))); res = dict(N=args.N, reference_seconds=ref_s)
    for tag, EE in (("gemm", E), ("scan", Es)):
        for name, T, R, key in (("xi", T0, None, "chmm_xi"), ("asym", Ta, Ra, "replay_asym"), ("oracle", T0, R_or, "replay_oracle")):
            I = EE.infer(T); q = I["q_next"] if R is None else EE.infer(R)["q_next"]
            C = np.asarray(EE.counts(I, q)); ref = est[key]
            res[f"{tag}_{name}_counts_max_abs"] = float(np.abs(C - ref).max())
            res[f"{tag}_{name}_counts_max_rel"] = float(np.abs(C - ref).max() / np.abs(ref).max())
            Tn = np.asarray(EE.m_step(jnp.asarray(C))); Tr = (ref + 0.002) / (ref + 0.002).sum(-1, keepdims=True)
            res[f"{tag}_{name}_update_max_abs"] = float(np.abs(Tn - Tr).max())
    subprocess.run([str(PROJECT_PY), __file__, "--chmm-trajectory", str(tmp), "--iterations", str(args.iterations)], check=True)
    ct = np.load(tmp.with_name("chmm_traj_out.npz")); step = jax.jit(lambda T: E.step_nll(T)[0]); T = T0
    for _ in range(args.iterations):
        T = step(T)
    res.update(nll_trajectory_iterations=args.iterations, nll_trajectory_max_abs_T=float(np.abs(np.asarray(T) - ct["T"]).max()),
               chmm_seconds_per_iteration=float(ct["seconds"]))
    (OUT / "validation" / f"room_N{args.N}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
