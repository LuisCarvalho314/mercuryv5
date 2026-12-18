"""Validation of the exact directional quantities (directional.Directional) on a small CSCG by enumeration:
M(v) = Var_{Z|D}[S_v(Z)], Cc(v) = E[sum C(Z) v^2 / T^2], Louis Iobs = Cc - M vs the direct second derivative of
log p(D), 2 KL(q_T || q_{T+eps v}) / eps^2 -> M, marginal Fisher vs 2 KL_marg / eps^2 -> -> <out>/validation_directional.json"""
from __future__ import annotations

import argparse, itertools, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import em_core as ec  # noqa: E402
import prob_core as pc  # noqa: E402
import directional as dr  # noqa: E402
from smallcase import rand_T  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); args = ap.parse_args()
    rng = np.random.default_rng(3); co = np.repeat(np.arange(3), [2, 3, 2]); K = len(co)
    x = rng.integers(0, 3, 9); a = rng.integers(0, 4, 8); E = ec.EM(ec.layout(x, a, co)); D = dr.Directional(E)
    groups = [np.flatnonzero(co == s) for s in range(3)]; rows = []
    for trial in range(5):
        T = rand_T(rng, K, 0.7); v = dr.unit(dr.random_tangent(T, rng), T); D.base(T); q = D.quantities(v, curvature_check=True)
        Z = list(itertools.product(*[groups[s] for s in x])); p = np.empty(len(Z)); S = np.empty(len(Z)); Cc = 0.
        for k, z in enumerate(Z):
            w = 1 / len(groups[x[0]]); s_ = 0.; c_ = 0.
            for t in range(len(a)):
                w *= T[a[t], z[t], z[t + 1]]; s_ += v[a[t], z[t], z[t + 1]] / T[a[t], z[t], z[t + 1]]
                c_ += (v[a[t], z[t], z[t + 1]] / T[a[t], z[t], z[t + 1]]) ** 2
            p[k], S[k] = w, s_; Cc += w * c_
        Cc /= p.sum(); p /= p.sum(); var = float(p @ S ** 2 - (p @ S) ** 2)
        base = pc.Post(E, T); fin = {}
        for eps in (1e-2, 1e-3):
            Pp = pc.Post(E, T + eps * v); fin[eps] = dict(traj=2 * pc.trajectory_kl(base, Pp) / eps ** 2,
                                                         marg=2 * pc.marginal_kl_fast(base, Pp) / eps ** 2,
                                                         pair=2 * pc.pairwise_kl(base, Pp) / eps ** 2)
        r = dict(M_jvp=q["M"], M_enum=var, M_abs_err=abs(q["M"] - var), Cc_jvp=q["Cc"], Cc_enum=Cc,
                 louis=q["Iobs_louis"], direct=q["Iobs_direct"], louis_abs_err=abs(q["Iobs_louis"] - q["Iobs_direct"]),
                 finite_traj_1em3=fin[1e-3]["traj"], Mmarg_x_nodes=q["Mmarg"] * (E.n + 1), finite_marg_1em3=fin[1e-3]["marg"] * (E.n + 1),
                 Mpair_x_n=q["Mpair"] * E.n, finite_pair_1em3=fin[1e-3]["pair"] * E.n)
        rows.append(r); print(json.dumps(r), flush=True)
    res = dict(trials=rows, max_M_abs_err=max(r["M_abs_err"] for r in rows), max_louis_abs_err=max(r["louis_abs_err"] for r in rows),
               max_Cc_abs_err=max(abs(r["Cc_jvp"] - r["Cc_enum"]) for r in rows),
               max_rel_finite_traj=max(abs(r["finite_traj_1em3"] / r["M_enum"] - 1) for r in rows),
               max_rel_finite_marg=max(abs(r["finite_marg_1em3"] / r["Mmarg_x_nodes"] - 1) for r in rows),
               max_rel_finite_pair=max(abs(r["finite_pair_1em3"] / r["Mpair_x_n"] - 1) for r in rows))
    print({k: v for k, v in res.items() if k != "trials"})
    (Path(args.out) / "validation_directional.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
