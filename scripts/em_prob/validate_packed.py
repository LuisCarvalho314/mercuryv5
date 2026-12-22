"""Numerical equivalence of em_core.EMPacked (no [n, M, M] arrays) -> <out>/validation_packed.json

Level 23 (the 20k problem) and a 6 x 6 empty room (exact grid dynamics, cardinal-distance range-1 symbols = wall
pattern, p0.8 policy as maze_environment.random_policy, 36,000 transitions; random initial tensor rowNorm(U + kappa)).
For every accumulator ('gemm', 'chunked' at several chunk sizes, 'scan'):
  counts      NLL xi(T0), asymmetric D(T, R) with a mid-training EMA teacher, oracle D(T0; R_oracle)
              vs em_core.EM.scatter(EM.resp(...))                     (level 23 and 6 x 6)
              vs CHMM updateC (xi, unnormalised per transition) and distillation.replay_terms (D * n)  (level 23)
  update      one EM step of each arm vs EM.step_nll / step_asym / oracle step
  trajectory  the train_em.py iteration (EM M-step, then EMA R <- beta R + (1 - beta) T_new in probability space)
              level 23: vs the stored training checkpoints runs/{nll,hl040,oracle}/iteration=k (k <= 200)
              6 x 6: vs the same iteration run with em_core.EM, 200 iterations
Run with the jax interpreter; the numba / numpy references are computed in a subprocess of the project venv
(scripts/em_prob/validate_packed.py --references <npz> with .venv/bin/python).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
OUT = ROOT / "results/diagnostics/em_prob_space_l23"
KAPPA = 0.002
VARIANTS = (("gemm", 0), ("chunked", 256), ("chunked", 1024), ("chunked", 4096), ("scan", 0))
DELTAS = ((-1, 0), (0, 1), (1, 0), (0, -1))


def room_problem(N=6, seed=0, rand_prob=0.8, per_state=1000):
    """Exact N x N room: cells, deterministic dynamics (walls -> stay), wall-pattern symbols, p0.8 policy stream."""
    cells = [(r, c) for r in range(N) for c in range(N)]; idx = {c: i for i, c in enumerate(cells)}
    T_true = np.zeros((4, len(cells), len(cells)))
    for k, (dr, dc) in enumerate(DELTAS):
        for i, (r, c) in enumerate(cells):
            T_true[k, i, idx.get((r + dr, c + dc), i)] = 1.
    pattern = [tuple(int((r + dr, c + dc) not in idx) for dr, dc in DELTAS) for r, c in cells]
    vocab = sorted(set(pattern)); sym_of_pos = np.array([vocab.index(p) for p in pattern])
    rng = np.random.default_rng(seed); n = per_state * len(cells)
    pos = np.empty(n + 1, int); pos[0] = rng.integers(len(cells)); a = np.empty(n, int); act = rng.integers(4); hit = True
    for t in range(n):                              # maze_environment.random_policy: keep heading unless blocked or p
        if hit or rng.random() < rand_prob:
            act = rng.integers(4)
        a[t] = act; pos[t + 1] = int(T_true[act, pos[t]].argmax()); hit = pos[t + 1] == pos[t]
    order = np.argsort(sym_of_pos, kind="stable")                  # clones contiguous per symbol, pi = cell order
    clone_obs = sym_of_pos[order]; pi = order
    T0 = np.random.RandomState(seed).rand(4, len(cells), len(cells)) + KAPPA; T0 /= T0.sum(-1, keepdims=True)
    return dict(x=sym_of_pos[pos], a=a, clone_obs=clone_obs, T0=T0, T_true=T_true, pi=pi, n_sym=len(vocab))


def references(path):
    """Project venv: CHMM updateC counts and distillation.replay_terms D for the saved cases."""
    sys.path[:0] = [str(ROOT / "src"), str(ROOT), str((ROOT if (ROOT / "external/naturecomm_cscg").exists() else ROOT.parents[2]) / "external/naturecomm_cscg")]
    import chmm_actions as ch
    from mercury_runs.algorithms.cscg import distillation as ds
    z = dict(np.load(path)); x, a = z["x"].astype(np.int64), z["a"].astype(np.int64)
    counts = np.bincount(z["clone_obs"]).astype(np.int64); n = len(a); out = {}
    m = ch.CHMM(counts, x, np.r_[a, 0], pseudocount=KAPPA, dtype=np.float64, seed=0); T = z["T_xi"]
    ll, mf = ch.forward(T.transpose(0, 2, 1), m.Pi_x, m.n_clones, x, np.r_[a, 0], store_messages=True)
    mb = ch.backward(T, m.n_clones, x, np.r_[a, 0]); C = np.zeros_like(T)
    ch.updateC(C, T, m.n_clones, mf, mb, x, np.r_[a, 0]); out["chmm_xi"] = C
    groups = ds.clone_groups(counts); prior = np.zeros(len(z["clone_obs"])); prior[groups[x[0]]] = 1. / counts[x[0]]
    for name in ("asym", "oracle"):
        T, R = z[f"T_{name}"], z[f"R_{name}"]
        _, beliefs, _ = ds.CarriedFilter(counts).batch(T, x[:-1], np.r_[0, a[:-1]])
        q, _ = ds.smooth_window(R, groups, x, a, prior)
        out[f"replay_{name}"] = ds.replay_terms(T, beliefs, a, [groups[int(v)] for v in x[1:]], q[1:])[3] * n
    np.savez(path.with_name("references_out.npz"), **out)


def iterate_fn(E, P, cfg, counts_of):
    """train_em.py's iteration for one arm (same branches, same EMA ordering); counts_of(I, q) = expected counts."""
    import jax
    import jax.numpy as jnp
    import em_core as ec
    n = E.n; T = jnp.asarray(P["T0"]); R = T
    if cfg["teacher"] == "oracle":
        R = jnp.asarray(ec.oracle_tensor(P["T_true"], P["pi"])); qO = E.infer(R)["q_next"]

    @jax.jit
    def it(T, R):
        if cfg["method"] == "nll":
            Tn, s = E.step_nll(T)
        elif cfg["teacher"] == "oracle":
            I = E.infer(T); C = counts_of(I, qO); kl, nlls = E.kl_terms(I, qO)
            Tn = E.m_step(C); s = dict(nll=nlls.sum() / n, total=kl.sum() / n)
        else:
            Tn, s = E.step_asym(T, R)
        Rn = cfg["beta"] * R + (1 - cfg["beta"]) * Tn if cfg["teacher"] == "ema" else R
        return Tn, Rn, s
    return T, R, it


ARMS = dict(nll=dict(method="nll", teacher=None, beta=None), hl040=dict(method="asym", teacher="ema", beta=2 ** (-1 / 40)),
            oracle=dict(method="asym", teacher="oracle", beta=None))


def main():
    p = argparse.ArgumentParser(); p.add_argument("--out", default=str(OUT)); p.add_argument("--references")
    p.add_argument("--iterations", type=int, default=200)
    args = p.parse_args()
    if args.references:
        references(Path(args.references)); return
    sys.path.insert(0, str(HERE))
    import em_core as ec
    import jax.numpy as jnp
    res = {}
    lvl = dict(np.load(OUT / "problem_seed=0.npz")); room = room_problem()
    for case, P in (("level23", lvl), ("room6", room)):
        L = ec.layout(P["x"], P["a"], P["clone_obs"]); E0 = ec.EM(L, kappa=KAPPA); n = E0.n
        R_or = jnp.asarray(ec.oracle_tensor(P["T_true"], P["pi"])); T0 = jnp.asarray(P["T0"])
        if case == "level23":
            z = np.load(OUT / "runs/hl040/iteration=100.npz"); Ta, Ra = jnp.asarray(z["T"]), jnp.asarray(z["R"])
        else:
            Ta, Ra = T0, jnp.asarray(E0.step_nll(E0.step_nll(T0)[0])[0])              # a distinct teacher
        cases = dict(xi=(T0, None), asym=(Ta, Ra), oracle=(T0, R_or))
        ref = {}
        for name, (T, R) in cases.items():
            I = E0.infer(T); q = I["q_next"] if R is None else E0.infer(R)["q_next"]
            ref[name] = np.asarray(E0.scatter(E0.resp(I, q)))
        if case == "level23":                                     # established numba / numpy references
            tmp = OUT / "validation" / "packed_refs.npz"; tmp.parent.mkdir(parents=True, exist_ok=True)
            np.savez(tmp, x=P["x"], a=P["a"], clone_obs=P["clone_obs"], T_xi=np.asarray(T0), T_asym=np.asarray(Ta),
                     R_asym=np.asarray(Ra), T_oracle=np.asarray(T0), R_oracle=np.asarray(R_or))
            subprocess.run([str(ROOT / ".venv/bin/python" if (ROOT / ".venv/bin/python").exists() else ROOT.parents[2] / ".venv/bin/python"), __file__, "--references", str(tmp)], check=True)
            est = dict(np.load(tmp.with_name("references_out.npz")))
            res[f"{case}_em_vs_established"] = dict(
                xi_vs_chmm_updateC=float(np.abs(ref["xi"] - est["chmm_xi"]).max()),
                asym_D_vs_replay_terms=float(np.abs(ref["asym"] - est["replay_asym"]).max()),
                oracle_D_vs_replay_terms=float(np.abs(ref["oracle"] - est["replay_oracle"]).max()))
        steps = {arm: None for arm in ARMS}
        for vname, ch_ in VARIANTS:
            key = f"{case}_{vname}{ch_ or ''}"; E = ec.EMPacked(L, kappa=KAPPA, stats=vname, chunk=ch_ or 1024); r = {}
            for name, (T, R) in cases.items():
                I = E.infer(T); q = I["q_next"] if R is None else E.infer(R)["q_next"]
                C = np.asarray(E.counts(I, q)); r[f"counts_{name}_max_abs"] = float(np.abs(C - ref[name]).max())
                r[f"counts_{name}_max_rel"] = float((np.abs(C - ref[name]) / np.maximum(np.abs(ref[name]), 1e-300)).max())
                if case == "level23":
                    r[f"counts_{name}_vs_established"] = float(np.abs(C - (est["chmm_xi"] if name == "xi" else est[f"replay_{name}"])).max())
            Tn0, s0 = E0.step_nll(T0); Tn, s = E.step_nll(T0)
            r["update_nll_max_abs"] = float(np.abs(Tn - Tn0).max()); r["nll_objective_diff"] = float(abs(s["nll"] - s0["nll"]))
            Tn0, s0 = E0.step_asym(Ta, Ra); Tn, s = E.step_asym(Ta, Ra)
            r["update_asym_max_abs"] = float(np.abs(Tn - Tn0).max()); r["asym_total_diff"] = float(abs(s["total"] - s0["total"]))
            for arm, cfg in ARMS.items():
                T, R, it = iterate_fn(E, P, cfg, E.counts)
                if case == "level23":
                    cks = sorted(k for k in (1, 5, 10, 25, 50, 100, 150, 200) if k <= args.iterations)
                    ref_at = {k: np.load(OUT / f"runs/{arm}/iteration={k}.npz") for k in cks}
                else:
                    cks = sorted({1, 5, 10, 25, 50, 100, args.iterations}); ref_at = {}
                    if steps[arm] is None:                       # em_core.EM trajectory of this arm (once)
                        T_, R_, it_ = iterate_fn(E0, P, cfg, lambda I, q: E0.scatter(E0.resp(I, q))); traj = {}
                        for k in range(1, args.iterations + 1):
                            T_, R_, _ = it_(T_, R_)
                            if k in cks:
                                traj[k] = dict(T=np.asarray(T_), R=np.asarray(R_))
                        steps[arm] = traj
                    ref_at = steps[arm]
                rows = []
                for k in range(1, args.iterations + 1):
                    T, R, _ = it(T, R)
                    if k in cks:
                        rows.append(dict(iteration=k, max_abs_T=float(np.abs(np.asarray(T) - ref_at[k]["T"]).max()),
                                         max_abs_R=float(np.abs(np.asarray(R) - ref_at[k]["R"]).max())))
                r[f"trajectory_{arm}"] = rows
            res[key] = r
            worst = max(max(x["max_abs_T"] for x in r[f"trajectory_{a}"]) for a in ARMS)
            print(key, {k: f"{v:.1e}" for k, v in r.items() if isinstance(v, float)}, f"trajectory max |dT| {worst:.1e}", flush=True)
    (Path(args.out) / "validation_packed.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
