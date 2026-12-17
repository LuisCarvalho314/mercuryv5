"""Clone allocation / permutation-symmetry analysis against the converged half-life-160 EMA model (reference).

Held-out sequence: the 10 common held-out walks (problems/walks.npz, 10 x 500 steps; ground-truth cells for evaluation).
Posterior activation profiles: forward-backward smoothed clone posteriors of each model on every walk.
Per arm (stage `arm --arm A`):
  * one within-symbol permutation sigma (Hungarian on clone co-activation mass with the reference, per observation
    group) from the FINAL checkpoints; applied to the whole trajectory on both transition dimensions,
    W'[a, sigma(i), sigma(j)] = W[a, i, j] (W is the only clone-indexed parameter; emissions are fixed by symbol)
  * checks: training NLL and held-out NLL unchanged, permuted posteriors identical
  * decomposition: matched co-activation fraction per group; clones of A spread over > 1.5 effective reference clones
    (merge) and reference clones spread over > 1.5 effective clones of A (split), occupancy-gated (> 0.1 / K_x)
  * every checkpoint: raw and aligned distance to the reference trajectory at the same iteration and to its final
    point (gauge-reduced logits); permutation-invariant co-assignment distance |S_A - S_ref|_F / |S_ref|_F with
    S = Pi Pi^T on 600 held-out timesteps; clone -> cell matrix distance (aligned) and kernel distance (invariant);
    effective clone usage per group; checkpoint-specific Hungarian match vs the final sigma (assignment stability);
    action-conditioned transition rows: reference-occupancy-weighted TV between aligned T_A[a] and T_ref[a]
                                                                                   -> ablation/align_{A}.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax_hessian as jh  # noqa: E402
import jax_landscape as jl  # noqa: E402
import jax_landscape_geometry as jg  # noqa: E402
import jax_transverse_eval as te  # noqa: E402

OUT = te.OUT / "ablation"; REF = "hl160"


class Held:
    def __init__(self):
        jax = jl.jd.setup(); import jax.numpy as jnp
        self.jnp = jnp; P = dict(np.load(jl.MECH / "problems" / "jepa_seed=0.npz")); Wk = np.load(jl.MECH / "problems" / "walks.npz")
        self.co = np.asarray(P["clone_obs"]); self.groups = np.unique(self.co); self.x = Wk["x"].ravel(); self.pos = Wk["pos"].ravel()
        self.fns = []
        for k in range(Wk["x"].shape[0]):
            Pk = dict(P, x=Wk["x"][k], a=Wk["a"][k]); nll, _, smooth = jh.objectives(Pk)
            self.fns.append(jax.jit(lambda W, s=smooth, n=nll: (lambda lT: (s(lT)[1], n(lT)))(jax.nn.log_softmax(W, -1))))
        P0 = dict(P); n0, _, _ = jh.objectives(P0); self.train_nll = jax.jit(lambda W: n0(jax.nn.log_softmax(W, -1)))
        self.sub = np.arange(0, len(self.x), len(self.x) // 600)[:600]; self.cells = np.eye(int(Wk["n_pos"]))[self.pos]

    def post(self, W):
        out = [f(self.jnp.asarray(W)) for f in self.fns]
        return np.exp(np.concatenate([np.asarray(o[0]) for o in out])), float(np.mean([float(o[1]) for o in out]))


def permute(W, sg):
    Wp = np.empty_like(W); Wp[:, sg[:, None], sg[None, :]] = W; return Wp


def hungarian(A, R, co, groups):
    sg = np.arange(len(co)); info = {}
    for g in groups:
        I = np.flatnonzero(co == g); O = A[:, I].T @ R[:, I]; r, c = linear_sum_assignment(-O); sg[I[r]] = I[c]
        info[int(g)] = (O, float(O[r, c].sum() / max(O.sum(), 1e-300)))
    return sg, info


def stage_arm(a):
    H = Held(); Q = jg.Qmat(); dA, dR = te.run_dir(a.arm, 0), te.run_dir(REF, 0); itsA, itsR = te.its_of(dA), te.its_of(dR)
    WR = {it: np.load(dR / f"iteration={it}.npz")["W"] for it in itsR}; R, _ = H.post(WR[itsR[-1]]); zR = {it: WR[it].ravel() @ Q for it in itsR}
    WF = np.load(dA / f"iteration={itsA[-1]}.npz")["W"]; A, hn = H.post(WF); sg, info = hungarian(A, R, H.co, H.groups)
    Wp = permute(WF, sg); Ap, hnp = H.post(Wp)
    check = dict(train_nll_diff=float(H.train_nll(H.jnp.asarray(Wp)) - H.train_nll(H.jnp.asarray(WF))), heldout_nll_diff=hnp - hn,
                 posterior_max_diff=float(np.abs(Ap[:, sg] - A).max()))
    dec = {}
    for g in H.groups:
        O, mf = info[int(g)]; I = np.flatnonzero(H.co == g); K = len(I)
        if K == 1:
            continue
        occA, occR = O.sum(1) / max(O.sum(), 1e-300), O.sum(0) / max(O.sum(), 1e-300)
        eA = np.exp(-np.sum(np.where(O > 0, (O / O.sum(1, keepdims=True).clip(1e-300)) * np.log((O / O.sum(1, keepdims=True).clip(1e-300)).clip(1e-300)), 0), 1))
        eR = np.exp(-np.sum(np.where(O > 0, (O / O.sum(0, keepdims=True).clip(1e-300)) * np.log((O / O.sum(0, keepdims=True).clip(1e-300)).clip(1e-300)), 0), 0))
        dec[int(g)] = dict(K=K, matched_fraction=mf, merges=int(((eA > 1.5) & (occA > 0.1 / K)).sum()), splits=int(((eR > 1.5) & (occR > 0.1 / K)).sum()),
                           eff_ref_per_arm_clone=eA.tolist(), occupancy_arm=occA.tolist(), occupancy_ref=occR.tolist())
    SR = R[H.sub] @ R[H.sub].T; nS = np.linalg.norm(SR); JR = R.T @ H.cells; GR = np.sqrt(JR).T @ np.sqrt(JR)
    TR = np.exp(np.asarray(jl.jd.setup().nn.log_softmax(H.jnp.asarray(WR[itsR[-1]]), -1))); occR = R.mean(0)
    rows = []
    for it in itsA:
        W = np.load(dA / f"iteration={it}.npz")["W"]; Wa = permute(W, sg); P_, _ = H.post(W); Pa = P_[:, np.argsort(sg)]
        z, za = W.ravel() @ Q, Wa.ravel() @ Q; S = P_[H.sub] @ P_[H.sub].T; J = P_.T @ H.cells; Ja = Pa.T @ H.cells
        sg_it, inf_it = hungarian(P_, R, H.co, H.groups)
        Ta = np.exp(np.asarray(jl.jd.setup().nn.log_softmax(H.jnp.asarray(Wa), -1)))
        tv = [float((occR * 0.5 * np.abs(Ta[act] - TR[act]).sum(-1)).sum() / occR.sum()) for act in range(Ta.shape[0])]
        eff = {}
        for g in H.groups:
            I = np.flatnonzero(H.co == g); o = P_[:, I].sum(0); o = o / max(o.sum(), 1e-300); eff[int(g)] = float(np.exp(-np.sum(np.where(o > 0, o * np.log(o.clip(1e-300)), 0))))
        r = dict(iteration=it, coassign_dist=float(np.linalg.norm(S - SR) / nS), cell_dist_aligned=float(np.linalg.norm(Ja - JR)),
                 kernel_dist=float(np.linalg.norm(np.sqrt(J).T @ np.sqrt(J) - GR)), eff_clones=eff, sigma_agreement=float((sg_it == sg).mean()),
                 matched_fraction_it={int(g): v[1] for g, v in inf_it.items() if (H.co == g).sum() > 1}, transition_tv_aligned=tv)
        if it in zR:
            r.update(dist_raw=float(np.linalg.norm(z - zR[it])), dist_aligned=float(np.linalg.norm(za - zR[it])))
        r.update(dist_raw_to_ref_final=float(np.linalg.norm(z - zR[itsR[-1]])), dist_aligned_to_ref_final=float(np.linalg.norm(za - zR[itsR[-1]])))
        rows.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"align_{a.arm}.json").write_text(json.dumps(dict(arm=a.arm, ref=REF, sigma=sg.tolist(), n_moved=int((sg != np.arange(len(sg))).sum()), check=check, decomposition=dec, rows=rows)))
    f = rows[-1]; print(a.arm, "moved", int((sg != np.arange(len(sg))).sum()), "| check", {k: f"{v:.1e}" for k, v in check.items()},
                        "| matched", {g: round(v["matched_fraction"], 3) for g, v in dec.items()}, "| merges/splits", sum(v["merges"] for v in dec.values()), sum(v["splits"] for v in dec.values()),
                        f"| final raw {f['dist_raw_to_ref_final']:.1f} aligned {f['dist_aligned_to_ref_final']:.1f} coassign {f['coassign_dist']:.3f}", flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument("stage", choices=["arm"]); p.add_argument("--arm", required=True); a = p.parse_args(); stage_arm(a)


if __name__ == "__main__":
    main()
