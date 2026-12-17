"""Stationary oracle teacher for the transverse-intervention study: exact ground-truth level-23 CSCG transitions.

Construction (no physical-state labels enter the teacher):
  T_true     exact deterministic dynamics over the 40 cells from the grid geometry: action a moves by DELTAS[a] if the
             target cell is open, otherwise stays. (Positions of the seed-0 stream are used ONLY to validate it.)
  pi         fixed one-to-one student <-> oracle clone correspondence within each observation class: the k-th clone
             (index order) of symbol s <-> the k-th cell (index order) of symbol s. Fixed before training; it supplies
             privileged latent correspondence on top of correct dynamics.
  teacher    log T_oracle[a, c, c'] = log T_true[a, pi(c), pi(c')] (zeros floored at 1e-300); the oracle target is the
             smoothed posterior of each seed's own observations and actions under T_oracle (jax_hessian.objectives).
Oracle-conditioned latent KL: the JEPA latent objective (target || student filtering posterior) with the oracle target.
EMA / NLL trajectories carry arbitrary within-symbol clone labels, so each TRAJECTORY gets one within-symbol Hungarian
alignment, fixed at its final checkpoint, from the co-occurrence of the student's and the oracle's smoothed posteriors
(label-free). That single permutation is used for every checkpoint, the straight line and every landscape grid point.

Stages (jax env):
  validate   T_true vs the seed-0 stream, true-model NLL on every seed, zero oracle KL at T_oracle, oracle posterior
             purity (seed 0), one oracle-teacher step == jd.make_step with that teacher    -> oracle_validate.json
  align      per-trajectory alignment + oracle KL at every checkpoint (into eval.json rows: okl; oracle arms also
             okl_fixed and the alignment's agreement with pi)                               -> oracle_align.json
  optalign   per checkpoint: oracle KL under (i) the fixed final-checkpoint alignment, (ii) the checkpoint-specific
             KL-optimal within-symbol permutation (exact: the target entropy is permutation-invariant, so the
             KL is linear in the permutation; Hungarian on cost[c, c'] = -sum_t q_oracle,t(c') log p_filter,t(c)),
             (iii) oracle arms: the training correspondence; plus the fraction of clones re-matched relative to
             the fixed alignment. No labels.                                    -> oracle_kl_alignment.json
  grid F...  add the `okl` surface to existing PCA npz files (same plane; the arm's single alignment)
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
import jax_landscape_evolution as ev  # noqa: E402

DELTAS = ((-1, 0), (0, 1), (1, 0), (0, -1))                 # action -> (row, col) move, inferred from the seed-0 stream
OUT = Path(__file__).resolve().parents[1] / "results/diagnostics/transverse_intervention_l23"
ORACLE_ARMS = ("ofull", "operp", "oiperp", "osym", "olat")
import ablation_arms as _AA  # noqa: E402
ORACLE_ARMS = ORACLE_ARMS + _AA.ORACLE_TARGET          # teacher-ablation q* arms keep the fixed oracle clone correspondence


def true_cells():
    D = np.load(ev.EVO / "train_positions.npz"); C = D["positions"]; idx = {tuple(c): i for i, c in enumerate(C)}
    T = np.zeros((4, len(C), len(C)))
    for a, (dr, dc) in enumerate(DELTAS):
        for i, (r, c) in enumerate(C):
            T[a, i, idx.get((r + dr, c + dc), i)] = 1.
    return T, D["sym_of_pos"]


def fixed_map(clone_obs, sym_of_pos):
    pi = np.full(len(clone_obs), -1)                                     # pi[clone] = cell
    for s in np.unique(clone_obs):
        cs, ps = np.flatnonzero(clone_obs == s), np.flatnonzero(sym_of_pos == s); assert len(cs) == len(ps); pi[cs] = ps
    return pi


def oracle_logT(clone_obs):
    T, sym = true_cells(); pi = fixed_map(np.asarray(clone_obs), sym)
    return np.log(np.maximum(T[:, pi][:, :, pi], 1e-300))


class Oracle:
    """Oracle target and oracle-conditioned latent KL for one seed's training sequence."""

    def __init__(self, seed):
        self.jax = jax = jl.jd.setup(); import jax.numpy as jnp
        self.jnp = jnp
        self.P = P = dict(np.load(jl.MECH / "problems" / f"nll_seed={seed}.npz")); self.clone_obs = np.asarray(P["clone_obs"])
        self.nll, self.latent, self.smooth = jh.objectives(P)
        self.lT = oracle_logT(self.clone_obs); self.lq = np.asarray(self.smooth(jnp.asarray(self.lT))[1])     # [N, K]
        self.post = jax.jit(lambda W: self.smooth(jax.nn.log_softmax(W, -1))[1])
        self.okl = jax.jit(lambda W, lq: self.latent(jax.nn.log_softmax(W, -1), lq))
        from jax.scipy.special import logsumexp
        x, a = jnp.asarray(P["x"], jnp.int32), jnp.asarray(P["a"], jnp.int32); mask = jnp.asarray(jl.jd.make_mask(P["clone_obs"], int(P["n_sym"])))

        def filt_post(W):                                                # student filtering posterior log p_t, t >= 1 (as jh.objectives.latent)
            lT = jax.nn.log_softmax(W, -1)

            def step(f, inp):
                act, xn = inp; post = logsumexp(f[:, None] + lT[act], axis=0) + mask[xn]; post = post - logsumexp(post); return post, post
            return jax.lax.scan(step, jl.jd.normalise(mask[x[0]]), (a, x[1:]))[1]
        self.filt_post = jax.jit(filt_post)

    def align(self, W):
        """sigma[c] = oracle clone matched to student clone c (within-symbol Hungarian on posterior co-occurrence)."""
        from scipy.optimize import linear_sum_assignment
        M = np.exp(np.asarray(self.post(self.jnp.asarray(W)))).T @ np.exp(self.lq)                       # [K student, K oracle]
        sigma = np.full(len(self.clone_obs), -1)
        for s in np.unique(self.clone_obs):
            cs = np.flatnonzero(self.clone_obs == s); r, c = linear_sum_assignment(-M[np.ix_(cs, cs)]); sigma[cs[r]] = cs[c]
        return sigma

    def align_kl(self, W):
        """Checkpoint-specific KL-optimal within-symbol permutation (exact linear assignment)."""
        from scipy.optimize import linear_sum_assignment
        lp = np.asarray(self.filt_post(self.jnp.asarray(W))); q = np.exp(self.lq[1:])
        lp = np.where(np.isfinite(lp), lp, -1e300)
        G = lp.T @ q                                                     # G[c, c'] = sum_t log p_t(c) q_t(c')
        sigma = np.full(len(self.clone_obs), -1)
        for s in np.unique(self.clone_obs):
            cs = np.flatnonzero(self.clone_obs == s); r, c = linear_sum_assignment(-G[np.ix_(cs, cs)]); sigma[cs[r]] = cs[c]
        return sigma

    def target(self, sigma=None):
        return self.lq if sigma is None else self.lq[:, sigma]


def stage_validate(args):
    jax = jl.jd.setup(); import jax.numpy as jnp
    T, sym = true_cells(); D = np.load(ev.EVO / "train_positions.npz"); pos = D["pos"]
    P0 = dict(np.load(jl.MECH / "problems" / "jepa_seed=0.npz")); a0 = P0["a"]
    res = dict(stream_transitions_match=bool(np.all(T[a0, pos[:-1], pos[1:]] == 1)), rows=int(T.shape[0] * T.shape[1]),
               observations_match=bool(np.all(sym[pos] == P0["x"])))
    for seed in (0, 1, 2):
        O = Oracle(seed); res[f"seed{seed}"] = dict(true_model_nll=float(O.nll(jnp.asarray(O.lT))),
                                                     oracle_kl_at_oracle=float(O.latent(jnp.asarray(O.lT), jnp.asarray(O.lq))),
                                                     identity_alignment_at_oracle=bool(np.all(O.align(O.lT) == np.arange(40))))
        if seed == 0:
            pi = fixed_map(O.clone_obs, sym); q = np.exp(O.lq); res["seed0"]["oracle_purity_vs_true_cells"] = float(q[np.arange(len(pos)), np.argsort(pi)[pos]].mean())
    # one oracle-teacher step == jd.make_step's update with the same (fixed) teacher
    params, opt, loss_j, upd_j, _, tau, _ = jl.jd.make_step(P0); st = opt.init(params); Tor = jnp.exp(jnp.asarray(oracle_logT(P0["clone_obs"])))
    p1 = upd_j(params, st, Tor)[0]["W"]
    g = jax.grad(lambda W: loss_j({"W": W}, jnp.log(Tor))[0])(params["W"]); u, _ = opt.update({"W": g}, st, params)
    res["oracle_step_matches_make_step_maxdiff"] = float(jnp.abs(p1 - (params["W"] + u["W"])).max())
    (OUT / "oracle_validate.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


def stage_align(args):
    import jax_transverse_eval as te
    E = json.loads((OUT / "eval.json").read_text()); A = json.loads((OUT / "oracle_align.json").read_text()) if (OUT / "oracle_align.json").exists() else {}
    t0 = time.perf_counter()
    for seed in (0, 1, 2):
        O = Oracle(seed); jnp = O.jnp
        for arm in args.arms:
            d = te.run_dir(arm, seed); key = f"{arm}|{seed}"
            if not (d / "done.json").exists() or key not in E or (key in A and not args.force):
                continue
            its = te.its_of(d); sigma = O.align(np.load(d / f"iteration={its[-1]}.npz")["W"]); lqp = jnp.asarray(O.target(sigma))
            fixed = arm in ORACLE_ARMS
            for r in E[key]:
                W = jnp.asarray(np.load(d / f"iteration={r['iteration']}.npz")["W"]); r["okl"] = float(O.okl(W, lqp))
                if fixed:
                    r["okl_fixed"] = float(O.okl(W, jnp.asarray(O.lq)))
            A[key] = dict(sigma=sigma.tolist(), agreement_with_pi=float((sigma == np.arange(40)).mean()) if fixed else None)
            print(key, f"okl final {E[key][-1]['okl']:.4f}", f"agreement {A[key]['agreement_with_pi']}" if fixed else "", f"{time.perf_counter() - t0:.0f}s", flush=True)
            (OUT / "eval.json").write_text(json.dumps(E)); (OUT / "oracle_align.json").write_text(json.dumps(A))


def stage_optalign(args):
    import jax_transverse_eval as te
    E = json.loads((OUT / "eval.json").read_text()); A = json.loads((OUT / "oracle_align.json").read_text())
    f = OUT / "oracle_kl_alignment.json"; R = json.loads(f.read_text()) if f.exists() else {}; t0 = time.perf_counter(); worst = 0.
    for seed in (0, 1, 2):
        O = Oracle(seed); jnp = O.jnp
        for arm in args.arms:
            d = te.run_dir(arm, seed); key = f"{arm}|{seed}"
            if not (d / "done.json").exists() or key not in E or (key in R and not args.force):
                continue
            if key not in A:
                A[key] = dict(sigma=O.align(np.load(d / f"iteration={te.its_of(d)[-1]}.npz")["W"]).tolist(), agreement_with_pi=None)
                (OUT / "oracle_align.json").write_text(json.dumps(A))
            sf = np.asarray(A[key]["sigma"]); lqf = jnp.asarray(O.target(sf)); ev_ = {r["iteration"]: r for r in E[key]}; rows = []
            for it in te.its_of(d):
                W = jnp.asarray(np.load(d / f"iteration={it}.npz")["W"]); so = O.align_kl(W)
                row = dict(iteration=it, okl_fixed=float(O.okl(W, lqf)), okl_opt=float(O.okl(W, jnp.asarray(O.target(so)))),
                           rematched=float((so != sf).mean()), nll=ev_[it]["nll"], canonical_tv=ev_[it]["canonical_tv"])
                if arm in ORACLE_ARMS:
                    row["okl_train"] = float(O.okl(W, jnp.asarray(O.lq))); row["rematched_vs_train"] = float((so != np.arange(len(so))).mean())
                worst = max(worst, row["okl_opt"] - row["okl_fixed"], row["okl_opt"] - row.get("okl_train", np.inf)); rows.append(row)
            R[key] = rows; f.write_text(json.dumps(R))
            a_, b_ = rows[-1], min(rows, key=lambda r: r["okl_opt"])
            print(key, f"final fixed {a_['okl_fixed']:.3f} opt {a_['okl_opt']:.3f} | opt min {b_['okl_opt']:.3f} at {b_['iteration']} | max rematched {max(r['rematched'] for r in rows):.2f}",
                  f"optimality violation {worst:.1e}", f"{time.perf_counter() - t0:.0f}s", flush=True)


def stage_grid(args):
    from jax_landscape_geometry import Qmat
    A = json.loads((OUT / "oracle_align.json").read_text()); Q = Qmat()
    for f in args.files:
        t0 = time.perf_counter(); D = dict(np.load(f)); arms = [str(s) for s in D["arms"]]; assert len(arms) == 1, "own-PCA files only"
        seed = int(Path(f).stem.split("_s")[-1]); O = Oracle(seed); jax, jnp = O.jax, O.jnp
        lqp = jnp.asarray(O.target(np.asarray(A[f"{arms[0]}|{seed}"]["sigma"])))
        F = jax.jit(jax.vmap(lambda W: O.latent(jax.nn.log_softmax(W, -1), lqp)))
        g, B, mu = D["grid"], D["B"], D["mu"]
        Wg = np.stack([(Q @ (mu + x * B[0] + y * B[1])).reshape(4, 40, 40) for x in g for y in g])
        D["okl"] = np.concatenate([np.asarray(F(jnp.asarray(Wg[i:i + 16]))) for i in range(0, len(Wg), 16)]).reshape(len(g), len(g))
        np.savez_compressed(f, **D); print(Path(f).name, f"okl range {D['okl'].min():.3f}..{D['okl'].max():.3f}", f"{time.perf_counter() - t0:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument("stage", choices=["validate", "align", "optalign", "grid"])
    p.add_argument("--arms", nargs="+", default=["nll", "full", "perp", "iperp", "sym", "lat", *ORACLE_ARMS])  # optalign: pass all arms
    p.add_argument("--force", action="store_true"); p.add_argument("files", nargs="*"); a = p.parse_args()
    {"validate": stage_validate, "align": stage_align, "optalign": stage_optalign, "grid": stage_grid}[a.stage](a)


if __name__ == "__main__":
    main()
