"""Transition-emergence diagnostics: counterfactual arithmetic vs geodesic teacher updates along an actual EMA run.

Replays an arithmetic (hlXXX[_frlog]) or geodesic (geo_hlXXX) EMA run deterministically from its iteration-0 state with
room_train.build (same compiled iteration, same flags), verifying the replay against the run's retained checkpoints
(bit for bit). At every iteration k, from the actual (R_k, T_{k+1}) and the run's own lambda = 1 - beta:
    R_arith = (1 - lambda) R_k + lambda T_{k+1}        R_geo = Geo(R_k, T_{k+1}; lambda)
(one of the two is the actual update; the trajectory is never changed). Aggregates, per teacher-probability decade of
R_k[a, i, j] (edges 0, 1e-4, 1e-3, 1e-2, 1e-1, 1; the pseudocount floor here is ~2e-5, so no entry is exactly zero):
    entries; emerging entries (T_{k+1} > R_k) and strongly emerging (T_{k+1} > 10 R_k);
    gap = sum over emerging of (T_{k+1} - R_k); gain_arith, gain_geo = sum over emerging of (R' - R_k);
    net_arith, net_geo = signed sum over all entries of (R' - R_k)   (mass flow into the decade).
Plus D_FR(R_k, T_{k+1}), D_FR(R', T_{k+1}) and contraction D_FR(R', T_{k+1}) / D_FR(R_k, T_{k+1}) for both rules, the
row-angle median and the fraction of rows with theta > 0.1, and (every 250 iterations) the training-stream assignment
statistics (I_norm, interior-symbol I_norm and effective clones, near-unused).
Output: results/diagnostics/em_rooms/fr_teacher/emergence/seed={s}/{arm}.jsonl (+ _assignment.jsonl), compact.

XLA_FLAGS=... <jax python> scripts/em_prob/fr_emergence.py --problem <dir> --arm geo_hl080 [--until 5000]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import em_core as ec  # noqa: E402
import fisher_rao as fr  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from room_train import RETAIN, Assignment, build, run_config  # noqa: E402
from train_em import KAPPA  # noqa: E402

EDGES = (0., 1e-4, 1e-3, 1e-2, 1e-1, 1.0 + 1e-12)
OUT = ROOT / "results/diagnostics/em_rooms/fr_teacher/emergence"


def diagnostics(lam):
    edges = jnp.asarray(EDGES)

    @jax.jit
    def f(R, Tn):
        Ra = (1 - lam) * R + lam * Tn; Rg = fr.geodesic(R, Tn, lam)
        b = jnp.clip(jnp.searchsorted(edges, R, side="right") - 1, 0, len(EDGES) - 2)
        onehot = jax.nn.one_hot(b, len(EDGES) - 1)                                 # [A, K, K, bins]
        em = (Tn > R)[..., None] * onehot; em10 = (Tn > 10 * R)[..., None] * onehot
        bs = lambda w, x: jnp.sum(w * x[..., None], (0, 1, 2))
        th = fr.row_angle(R, Tn); d0 = fr.distance(R, Tn); da = fr.distance(Ra, Tn); dg = fr.distance(Rg, Tn)
        return dict(entries=onehot.sum((0, 1, 2)), emerging=em.sum((0, 1, 2)), emerging10=em10.sum((0, 1, 2)),
                    gap=bs(em, Tn - R), gain_arith=bs(em, Ra - R), gain_geo=bs(em, Rg - R),
                    gap10=bs(em10, Tn - R), gain10_arith=bs(em10, Ra - R), gain10_geo=bs(em10, Rg - R),
                    net_arith=bs(onehot, Ra - R), net_geo=bs(onehot, Rg - R),
                    sep_before=d0, sep_after_arith=da, sep_after_geo=dg, contraction_arith=da / d0, contraction_geo=dg / d0,
                    move_arith=fr.distance(R, Ra), move_geo=fr.distance(R, Rg),
                    theta_median=jnp.median(th), rows_theta_gt_0p1=jnp.mean(th > 0.1)), Ra, Rg
    return f


def main():
    p = argparse.ArgumentParser(); p.add_argument("--problem", required=True); p.add_argument("--arm", required=True)
    p.add_argument("--until", type=int, default=5000); p.add_argument("--assign-every", type=int, default=250)
    args = p.parse_args()
    pd = Path(args.problem).resolve(); P = dict(np.load(pd / "problem.npz")); cfg = run_config(args.arm)
    assert cfg["teacher"] in ("ema", "geo") and cfg["beta"] is not None, args.arm
    lam = 1 - cfg["beta"]; run = pd / "runs" / args.arm
    L = ec.layout(P["x"], P["a"], P["clone_obs"]); E = ec.EMPacked(L, kappa=KAPPA, stats="gemm")
    T, R, iterate = build(E, P, cfg); A = Assignment(E, P)
    z = np.load(run / "iteration=0.npz"); assert np.array_equal(z["T"], np.asarray(T)) and np.array_equal(z["R"], np.asarray(R))
    interior = int(np.argmax(np.bincount(np.asarray(P["clone_obs"]))))
    f = diagnostics(lam); comp = iterate.lower(T, R).compile()
    seed = int(P["seed"]) if "seed" in P else int(pd.name.split("=")[1])
    out = OUT / f"seed={seed}"; out.mkdir(parents=True, exist_ok=True)
    fh = (out / f"{args.arm}.jsonl").open("w"); fa = (out / f"{args.arm}_assignment.jsonl").open("w")
    checked = {}
    for k in range(args.until):
        if k % args.assign_every == 0:
            a = A(T); fa.write(json.dumps(dict(iteration=k, I_norm=a["I_norm"], interior_I_norm=a["I_norm_per_symbol"][interior],
                                               interior_eff_clones=a["eff_clones_per_symbol"][interior],
                                               interior_clones=int(np.sum(np.asarray(P["clone_obs"]) == interior)),
                                               near_unused=a["near_unused"])) + "\n")
        Tn, Rn, _ = comp(T, R)
        g, Ra, Rg = f(R, Tn)
        actual = Ra if cfg["teacher"] == "ema" else Rg
        rec = dict(iteration=k, actual_rule="arith" if cfg["teacher"] == "ema" else "geo",
                   actual_matches=float(jnp.abs(actual - Rn).max()))
        rec.update({key: (np.asarray(v).tolist()) for key, v in g.items()})
        fh.write(json.dumps(rec) + "\n")
        T, R = Tn, Rn
        if k + 1 in RETAIN:
            c = np.load(run / f"iteration={k + 1}.npz")
            checked[k + 1] = float(max(np.abs(c["T"] - np.asarray(T)).max(), np.abs(c["R"] - np.asarray(R)).max()))
    a = A(T); fa.write(json.dumps(dict(iteration=args.until, I_norm=a["I_norm"], interior_I_norm=a["I_norm_per_symbol"][interior],
                                       interior_eff_clones=a["eff_clones_per_symbol"][interior], near_unused=a["near_unused"])) + "\n")
    fh.close(); fa.close()
    (out / f"{args.arm}_meta.json").write_text(json.dumps(dict(arm=args.arm, lam=lam, edges=EDGES, until=args.until,
                                                              replay_max_abs_diff_vs_checkpoints=checked), indent=1))
    print(json.dumps(dict(arm=args.arm, replay_vs_checkpoints=checked)))
    assert all(v == 0 for v in checked.values()), "replay differs from the stored run"


if __name__ == "__main__":
    main()
