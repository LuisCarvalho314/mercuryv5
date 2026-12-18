"""Probability-space quantities of CSCG transition tensors (natural log throughout: nats).

Exact full-trajectory posterior KL (no enumeration, no sampling). With q_T(Z) = p_T(Z | D), D the whole sequence,
complete-data log-likelihood log p_T(Z, D) = log pi(z_0) + sum_t log T[a_t, z_t, z_{t+1}] (emissions deterministic and
identical across models, so they cancel on the shared support):

  KL(q_T || q_T') = log p_T'(D) - log p_T(D) + sum_aij Cbar_aij(T) log(T_aij / T'_aij) + sum_i q_0(i) log(pi_i / pi'_i)

Cbar(T) are the expected transition counts of full-sequence forward-backward under T. Infinite (returned as +inf,
never clipped) iff Cbar(T)_aij > 0 where T'_aij = 0, or q_0(i) > 0 where pi'_i = 0 (incompatible support). Entries
with Cbar(T)_aij = 0 contribute 0 regardless of T'.

Marginal and pairwise posterior KLs are per-node / per-transition averages of KL between single-node marginals
q_t and between pair marginals xi_t; neither sums to the trajectory KL (trajectory KL = sum of conditional KLs of the
chain posterior, not of its marginals).

Transition reference geometry: each (a, i) row is a categorical distribution; its Fisher-Rao geodesic distance is
d_ai = 2 arccos(sum_j sqrt(T_aij T'_aij)); infinitesimally d^2 = sum_j v_aij^2 / T_aij. Distances combine over rows
as sqrt(sum_ai w_ai d_ai^2) with
  uniform    w_ai = 1                                  (product-manifold geodesic distance)
  occupancy  w_ai = 160 * o_ai / sum o,  o_ai = expected source-clone occupancy of (a, i) under full-sequence
             inference of the REFERENCE model (rowsum Cbar); weights sum to the number of rows, as the uniform ones.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import em_core as ec  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402


class Post:
    """Full-sequence posterior summary of one model on one Layout: loglik, Cbar, node marginals, pair marginals."""

    def __init__(self, E: ec.EM, T, pi=None):
        L = E.L; ids = L.src[0][L.vsrc[0]]
        if pi is not None:                                         # non-uniform initial distribution (validation)
            pi = np.asarray(pi, float); mass = pi[ids].sum()
            E = with_initial(E, pi)
        else:                                                      # study convention: uniform over C(x_0), log pi(C(x_0)) = 0
            pi = np.zeros(L.n_states); pi[ids] = 1 / len(ids); mass = 1.
        self.pi = pi
        T = jnp.asarray(T); I = E.infer(T)
        self.T = np.asarray(T)
        self.loglik = float(I["logc"].sum()) + (float(np.log(mass)) if mass > 0 else -np.inf)
        self.q_next = np.asarray(I["q_next"]); self.q0 = np.asarray(I["q0"])
        self.xi = np.asarray(E.resp(I, I["q_next"]))               # [n, M, M]
        self.C = np.asarray(E.scatter(jnp.asarray(self.xi)))
        self.occ = self.C.sum(-1)                                  # expected source occupancy [A, K]
        self.L = L


def with_initial(E: ec.EM, pi):
    """EM object whose forward pass starts from pi restricted to C(x_0) (normalised; log pi(C(x_0)) added by Post)."""
    import dataclasses
    L = E.L; v = np.zeros(L.M); ids = L.src[0]; ok = L.vsrc[0]
    v[ok] = np.asarray(pi)[ids[ok]]
    v = v / v.sum() if v.sum() > 0 else np.where(ok, 1 / ok.sum(), 0.)
    return ec.EM(dataclasses.replace(L, init=v), kappa=E.kappa)


def _plogp_ratio(p, q):
    """sum p log(p/q) over p > 0; +inf if q == 0 where p > 0."""
    p = np.asarray(p); q = np.asarray(q); m = p > 0
    if np.any(q[m] <= 0):
        return np.inf
    return float(np.sum(p[m] * (np.log(p[m]) - np.log(q[m]))))


def trajectory_kl(A: Post, B: Post, pi_init_A=None):
    """Exact KL(q_A || q_B) over complete latent trajectories (nats, sequence total)."""
    if not np.isfinite(B.loglik):
        return np.inf
    m = A.C > 0
    if np.any(B.T[m] <= 0):
        return np.inf
    trans = float(np.sum(A.C[m] * (np.log(A.T[m]) - np.log(B.T[m]))))
    L = A.L; ids = L.src[0]; v = L.vsrc[0]
    q0 = np.zeros(L.n_states); q0[ids[v]] = A.q0[v]
    init = _plogp_ratio(q0, B.pi) - _plogp_ratio(q0, A.pi)        # sum q0 log(piA / piB)
    if not np.isfinite(init):
        return np.inf
    return B.loglik - A.loglik + trans + init


def marginal_kl(A: Post, B: Post):
    """Mean over the n + 1 nodes of KL(q_A,t || q_B,t) (nats per node)."""
    vals = [_plogp_ratio(A.q0, B.q0)] + [_plogp_ratio(a, b) for a, b in zip(A.q_next, B.q_next)]
    return float(np.mean(vals))


def marginal_kl_fast(A: Post, B: Post):
    qa = np.concatenate([A.q0[None], A.q_next]); qb = np.concatenate([B.q0[None], B.q_next])
    m = qa > 0
    if np.any(qb[m] <= 0):
        return np.inf
    return float(np.sum(np.where(m, qa * (np.log(np.where(m, qa, 1)) - np.log(np.where(m, qb, 1))), 0)) / len(qa))


def pairwise_kl(A: Post, B: Post):
    """Mean over the n transitions of KL(xi_A,t || xi_B,t) (nats per transition)."""
    m = A.xi > 0
    if np.any(B.xi[m] <= 0):
        return np.inf
    return float(np.sum(np.where(m, A.xi * (np.log(np.where(m, A.xi, 1)) - np.log(np.where(m, B.xi, 1))), 0)) / len(A.xi))


def fr_rows(T1, T2):
    bc = np.clip(np.sum(np.sqrt(np.asarray(T1) * np.asarray(T2)), -1), 0., 1.)
    return 2 * np.arccos(bc)


def occupancy_weights(ref: Post):
    o = ref.occ; return o.size * o / o.sum()


def fisher_rao(T1, T2, w=None):
    d = fr_rows(T1, T2)
    return float(np.sqrt(np.sum(d ** 2 if w is None else w * d ** 2)))


def fisher_norm(v, T, w=None):
    """||v||_F = sqrt(sum_ai w_ai sum_j v^2 / T) on T > 0; +inf if v != 0 where T == 0."""
    T = np.asarray(T); v = np.asarray(v); z = T <= 0
    if np.any(np.abs(v[z]) > 0):
        return np.inf
    r = np.sum(np.where(z, 0., v ** 2 / np.where(z, 1., T)), -1)
    return float(np.sqrt(np.sum(r if w is None else w * r)))


def row_tv(T1, T2, w=None):
    t = 0.5 * np.abs(np.asarray(T1) - np.asarray(T2)).sum(-1)
    return float(np.mean(t) if w is None else np.sum(w * t) / np.sum(w))


def summary(A: Post, B: Post, w_occ=None):
    """All pairwise quantities from model A (reference) to model B."""
    kab, kba = trajectory_kl(A, B), trajectory_kl(B, A); n = len(A.xi)
    if w_occ is None:
        w_occ = occupancy_weights(A)
    return dict(traj_kl_ab=kab, traj_kl_ba=kba, traj_kl_sym=kab + kba, traj_kl_ab_per_transition=kab / n,
                traj_kl_ba_per_transition=kba / n, traj_kl_sym_per_transition=(kab + kba) / n,
                marginal_kl_ab=marginal_kl_fast(A, B), marginal_kl_ba=marginal_kl_fast(B, A),
                pairwise_kl_ab=pairwise_kl(A, B), pairwise_kl_ba=pairwise_kl(B, A),
                nll_diff_per_transition=(A.loglik - B.loglik) / n,
                fr_uniform=fisher_rao(A.T, B.T), fr_occupancy=fisher_rao(A.T, B.T, w_occ),
                row_tv_uniform=row_tv(A.T, B.T), row_tv_occupancy=row_tv(A.T, B.T, w_occ))
