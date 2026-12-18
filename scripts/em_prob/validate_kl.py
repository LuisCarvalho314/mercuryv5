"""Validation of the exact full-trajectory posterior KL (prob_core.trajectory_kl) by explicit enumeration of every
compatible latent trajectory of small CSCGs -> <out>/validation_kl.json (nats)."""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import em_core as ec  # noqa: E402
import prob_core as pc  # noqa: E402
from smallcase import rand_T  # noqa: E402


def posterior(T, pi, x, a, co):
    groups = [np.flatnonzero(co == s) for s in range(co.max() + 1)]
    Z = list(itertools.product(*[groups[s] for s in x])); p = np.empty(len(Z))
    for k, z in enumerate(Z):
        v = pi[z[0]]
        for t in range(len(a)):
            v *= T[a[t], z[t], z[t + 1]]
        p[k] = v
    return Z, p / p.sum() if p.sum() > 0 else p


def brute_kl(A, B):
    m = A > 0
    if np.any(B[m] <= 0):
        return np.inf
    return float(np.sum(A[m] * np.log(A[m] / B[m])))


def brute_marginals(Z, p, n, K):
    q = np.zeros((n, K))
    for z, w in zip(Z, p):
        q[np.arange(n), list(z)] += w
    return q


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); args = ap.parse_args()
    rng = np.random.default_rng(1); co = np.repeat(np.arange(3), [2, 3, 2]); K = len(co); res = {"cases": []}
    x = rng.integers(0, 3, 8); a = rng.integers(0, 4, 7)
    E = ec.EM(ec.layout(x, a, co))
    uni = np.zeros(K); g0 = np.flatnonzero(co == x[0]); uni[g0] = 1 / len(g0)

    def case(name, TA, TB, piA=None, piB=None):
        PA, PB = pc.Post(E, TA, piA), pc.Post(E, TB, piB)
        ZA, pA = posterior(TA, PA.pi, x, a, co); ZB, pB = posterior(TB, PB.pi, x, a, co)
        r = dict(case=name)
        for tag, (P1, P2, b1, b2) in dict(ab=(PA, PB, pA, pB), ba=(PB, PA, pB, pA)).items():
            exact, brute = pc.trajectory_kl(P1, P2), brute_kl(b1, b2)
            r[f"kl_{tag}"], r[f"brute_{tag}"] = exact, brute
            r[f"abs_err_{tag}"] = 0. if (np.isinf(exact) and np.isinf(brute)) else abs(exact - brute)
        qA = brute_marginals(ZA, pA, len(x), K); qB = brute_marginals(ZB, pB, len(x), K)
        mk = np.mean([brute_kl(u, v) for u, v in zip(qA, qB)]); ex = pc.marginal_kl_fast(PA, PB)
        r["marginal_kl"], r["marginal_abs_err"] = ex, (0. if np.isinf(mk) and np.isinf(ex) else abs(ex - mk))
        res["cases"].append(r); print(json.dumps(r), flush=True)
        return r

    T1, T2 = rand_T(rng, K), rand_T(rng, K, 0.3)
    case("identical", T1, T1)
    case("random_pair", T1, T2)
    pi1 = rng.dirichlet(np.ones(K)); pi2 = rng.dirichlet(np.ones(K))
    case("different_initial", T1, T2, pi1, pi2)
    # consistent within-symbol clone permutation of both models
    perm = np.arange(K)
    for s in range(3):
        g = np.flatnonzero(co == s); perm[g] = rng.permutation(g)
    Pm = lambda T: T[:, perm][:, :, perm]                                # noqa: E731
    r0 = case("permuted_reference", T1, T2, pi1, pi2); r1 = case("permuted_both", Pm(T1), Pm(T2), pi1[perm], pi2[perm])
    res["permutation_invariance_abs"] = abs(r0["kl_ab"] - r1["kl_ab"])
    # zeros: T3 = T1 with entries zeroed (rows renormalised); T3 as reference is finite, as comparison may be infinite
    T3 = T1.copy(); T3[T3 < np.quantile(T3, 0.3)] = 0; T3 /= T3.sum(-1, keepdims=True)
    case("zeros_in_reference", T3, T1); case("zeros_in_comparison", T1, T3)
    # initial support mismatch: pi' zero on a clone with posterior mass at t = 0
    pib = uni.copy(); pib[g0[0]] = 0; pib /= pib.sum()
    case("incompatible_initial_support", T1, T1, uni, pib)
    # nonnegativity over many random pairs
    vals = []
    for _ in range(200):
        A_, B_ = rand_T(rng, K, rng.uniform(0.1, 2)), rand_T(rng, K, rng.uniform(0.1, 2))
        vals.append(pc.trajectory_kl(pc.Post(E, A_), pc.Post(E, B_)))
    res["nonnegativity"] = dict(n=len(vals), min=float(np.min(vals)), max=float(np.max(vals)))
    res["max_abs_err_finite"] = max(max(c["abs_err_ab"], c["abs_err_ba"]) for c in res["cases"])
    res["infinite_agreement"] = all(np.isinf(c[f"kl_{t}"]) == np.isinf(c[f"brute_{t}"]) for c in res["cases"] for t in ("ab", "ba"))
    print({k: v for k, v in res.items() if k != "cases"})
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "validation_kl.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
