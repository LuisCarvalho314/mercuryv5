"""Reference EM trajectories from the original CHMM implementation (external/naturecomm_cscg/chmm_actions.py,
George et al. 2021), float64, for validating the JAX EM core.

CHMM conventions: a[t] is the action taken at t (x[t] -> x[t+1]), same length as x (last entry unused); Pi_x uniform
over ALL clones (log-likelihood offset by log(|C(x_0)| / N) relative to the restricted uniform prior; identical
posteriors); T normalised over axis 2 (per action and source clone); T = rowNorm(C + pseudocount).

For each case the CHMM is started from the given T0 (its random initial C is overwritten) and run for `iters` EM
iterations with term_early=False; T after every iteration and the per-iteration log2-likelihood are saved.

.venv/bin/python scripts/em_prob/ref_chmm.py --out results/diagnostics/em_prob_space_l23/validation
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MAIN = ROOT.parents[2] if (ROOT.parent.name == "worktrees") else ROOT
sys.path.insert(0, str(MAIN / "external" / "naturecomm_cscg"))
import chmm_actions as ch  # noqa: E402


def run(T0, x, a, co, iters, kappa):
    n_clones = np.bincount(co).astype(np.int64)
    x = np.asarray(x, np.int64); a_full = np.r_[np.asarray(a, np.int64), 0]
    m = ch.CHMM(n_clones, x, a_full, pseudocount=kappa, dtype=np.float64, seed=0)
    m.T = np.asarray(T0, np.float64).copy()
    Ts, lls = [], []
    for _ in range(iters):
        log2_lik, mess_fwd = ch.forward(m.T.transpose(0, 2, 1), m.Pi_x, m.n_clones, x, a_full, store_messages=True)
        mess_bwd = ch.backward(m.T, m.n_clones, x, a_full)
        ch.updateC(m.C, m.T, m.n_clones, mess_fwd, mess_bwd, x, a_full)
        m.update_T()
        Ts.append(m.T.copy()); lls.append(float(log2_lik.sum()))
    return np.asarray(Ts), np.asarray(lls)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--out", required=True); args = p.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from smallcase import small_problem, rand_T
    rng, co, x, a = small_problem(); T = rand_T(rng, len(co))
    Ts, ll = run(T, x, a, co, 5, 0.002)
    np.savez(out / "chmm_small.npz", T0=T, Ts=Ts, log2lik=ll)
    P = np.load(ROOT / "results/diagnostics/em_prob_space_l23/problem_seed=0.npz")
    for name, n in (("chmm_5k", 5000), ("chmm_20k", len(P["x"]))):
        Ts, ll = run(P["T0"], P["x"][:n], P["a"][:n - 1], P["clone_obs"], 5 if n > 5000 else 20, 0.002)
        np.savez(out / f"{name}.npz", T0=P["T0"], Ts=Ts, log2lik=ll, n_obs=n)
        print(name, "log2lik per iteration", ll, flush=True)


if __name__ == "__main__":
    main()
