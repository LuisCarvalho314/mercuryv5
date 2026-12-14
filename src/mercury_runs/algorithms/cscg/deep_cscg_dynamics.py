"""Transition-dynamics evaluation for Deep-CSCG experts (no training). See docs/deep_cscg_dynamics_eval.md.

Conventions follow deep_cscg / the existing evaluators: T[a, i, j] = P(z' = j | z = i, a), rows normalised
over destinations; actions are source aligned (a[t] causes x[t] -> x[t+1]); joint index of the
expert pair (i, j) is i * N2 + j (np.kron order).
"""
from __future__ import annotations

import math

import numpy as np


# --------------------------------------------------------------------------- ground-truth geometry
def infer_displacements(T_gt_counts, positions):
    """Per action, the (d_row, d_col) of its most frequent non-self ground-truth move."""
    disp = []
    for a in range(T_gt_counts.shape[0]):
        moves = {}
        for i, j in zip(*np.nonzero(T_gt_counts[a])):
            if i != j:
                d = tuple(int(v) for v in positions[j] - positions[i])
                moves[d] = moves.get(d, 0) + int(T_gt_counts[a, i, j])
        disp.append(max(moves, key=moves.get))
    return np.asarray(disp)


def cell_transitions(positions, displacements):
    """Deterministic cell dynamics: move by the action's displacement unless the target is a wall."""
    index = {tuple(map(int, p)): k for k, p in enumerate(positions)}
    n, A = len(positions), len(displacements)
    T = np.zeros((A, n, n))
    for a, d in enumerate(displacements):
        for k, p in enumerate(positions):
            T[a, k, index.get((int(p[0] + d[0]), int(p[1] + d[1])), k)] = 1.
    return T


def abstraction_labels(positions):
    """Candidate abstractions of the open room.

    row / col: coordinates (exactly Markov in an open room).
    horizontal_boundary_distance: distance to the nearer top/bottom wall row (folded row);
    vertical_boundary_distance: distance to the nearer left/right wall column (folded column).
    horizontal_boundary / vertical_boundary: adjacency (0 = first wall, 1 = second, 2 = neither). With a
    range-1 wall-adjacency sensor these are functions of the observation itself (recorded, not informative).
    """
    r, c = positions[:, 0], positions[:, 1]
    def proximity(v):
        return np.where(v == v.min(), 0, np.where(v == v.max(), 1, 2))
    def distance(v):
        return np.minimum(v - v.min(), v.max() - v)
    def side(v):   # 0 = near the low wall, 1 = near the high wall, 2 = exactly central (odd extent)
        mid = (v.min() + v.max()) / 2
        return np.where(v < mid, 0, np.where(v > mid, 1, 2))
    corner_region = np.unique(side(r) * 3 + side(c), return_inverse=True)[1]
    corner_distance = np.minimum(r - r.min(), r.max() - r) + np.minimum(c - c.min(), c.max() - c)
    return dict(row=np.unique(r, return_inverse=True)[1], col=np.unique(c, return_inverse=True)[1],
                horizontal_boundary_distance=distance(r), vertical_boundary_distance=distance(c),
                corner_region=corner_region, corner_distance=corner_distance,
                horizontal_boundary=proximity(r), vertical_boundary=proximity(c))


def abstract_dynamics(T_cell, labels, occupancy):
    """Occupancy-weighted abstract transition P[a, v, v'] and its irreducible (non-Markov) ambiguity.

    occupancy[a, s]: weight of cell s as the source of action a (e.g. evaluation counts N_ai).
    ambiguity_tv[a, v]: weighted mean over cells s in v of TV(delta_{phi(T(s, a))}, P[a, v, .]); zero for
    every (a, v) iff the abstraction is exactly Markov under the deterministic cell dynamics.
    """
    A, n = T_cell.shape[:2]
    V = labels.max() + 1
    L = np.eye(V)[labels]                                   # [n, V]
    P = np.zeros((A, V, V)); amb = np.zeros((A, V)); weight = np.zeros((A, V))
    for a in range(A):
        dest = T_cell[a] @ L                                # [n, V] one-hot of phi(T(s, a))
        w = occupancy[a][:, None] * L                       # [n, V]
        mass = w.sum(0)
        P[a] = (w.T @ dest) / np.maximum(mass[:, None], 1e-300)
        for v in range(V):
            cells = labels == v
            if mass[v] > 0:
                tv = 0.5 * np.abs(dest[cells] - P[a, v]).sum(1)
                amb[a, v] = float((occupancy[a, cells] * tv).sum() / occupancy[a, cells].sum())
        weight[a] = mass
    return dict(P=P, ambiguity_tv=amb, source_weight=weight,
                mean_ambiguity_tv=float((amb * weight).sum() / weight.sum()),
                markov=bool(np.all(amb < 1e-12)))


def orthogonal_actions(P_true, tol=1e-12):
    """Actions under which the abstraction never changes (identity abstract dynamics)."""
    return [a for a in range(P_true.shape[0]) if np.allclose(P_true[a], np.eye(P_true.shape[1]), atol=tol)]


def factor_expert(T_cell, cell_obs, labels, occupancy):
    """Ideal expert carrying (observation, factor value): the abstract chain of that pair.

    Returns (T [A, K, K], clone_obs [K], clone_of_cell [n]). Clones are sorted by observation, as in
    deep_cscg layers.
    """
    pairs = sorted({(int(o), int(v)) for o, v in zip(cell_obs, labels)})
    key = {p: k for k, p in enumerate(pairs)}
    clone_of_cell = np.array([key[(int(o), int(v))] for o, v in zip(cell_obs, labels)])
    P = abstract_dynamics(T_cell, clone_of_cell, occupancy)["P"]
    for a in range(P.shape[0]):   # rows with no occupancy: uniform over the source's own clone (unused)
        empty = P[a].sum(1) == 0
        P[a, empty, np.flatnonzero(empty)] = 1.
    return P, np.array([o for o, _ in pairs]), clone_of_cell


# --------------------------------------------------------------------------- joint (Kronecker) models
def kron_tensor(T1, T2):
    return np.stack([np.kron(T1[a], T2[a]) for a in range(T1.shape[0])])


def compatible(obs1, obs2):
    """Boolean [N1 * N2]: joint state (i, j) emits a consistent observation."""
    return (obs1[:, None] == obs2[None, :]).ravel()


def conditioned_joint(T1, T2, obs1, obs2):
    """Joint dynamics conditioned on observation compatibility of the destination, over compatible
    pairs only (index = position in np.flatnonzero(compatible)); equals DeepCSCG.pair_tensor ordering
    only up to a permutation, so callers use the returned pair list."""
    ok = compatible(obs1, obs2)
    J = kron_tensor(T1, T2)[:, ok][:, :, ok]
    return J / J.sum(-1, keepdims=True), np.flatnonzero(ok)


def target_mass_categories(T_rows, categories):
    """Mean mass of transition rows [M, S] falling in each boolean destination category {name: [S]}."""
    return {name: float(T_rows[:, mask].sum(1).mean()) for name, mask in categories.items()}


# --------------------------------------------------------------------------- projections and TV
def soft_projection(T_hat, latent_to_cell, source_weight):
    """Project latent dynamics into cell space through a soft map P(cell | latent) [K, n] (rows may be
    zero for latents never seen in calibration: their mass becomes unmatched, column n).

    source_weight[a, k, s]: weight of latent k as the representative of source cell s under action a.
    Returns P_hat [A, n, n + 1] (last column = unmatched), rows with no source weight are all-unmatched.
    """
    A, K, _ = T_hat.shape
    n = latent_to_cell.shape[1]
    seen = latent_to_cell.sum(1)                            # 1 if mapped, 0 if unseen
    to_cell = np.concatenate([latent_to_cell, (1 - seen)[:, None]], axis=1)   # [K, n + 1]
    out = np.zeros((A, n, n + 1))
    for a in range(A):
        dest = T_hat[a] @ to_cell                           # [K, n + 1]
        dest[:, n] += np.clip(1 - T_hat[a].sum(1), 0, None)  # empty (never observed) rows: unmatched
        w = source_weight[a]                                # [K, n]
        mass = w.sum(0)
        out[a] = (w.T @ dest) / np.maximum(mass[:, None], 1e-300)
        out[a, mass == 0, n] = 1.
    return out


def action_tv(P_hat, P_true, valid, weights):
    """Occupancy-weighted action-conditioned TV over valid (a, s) rows; P_hat may carry an unmatched
    column beyond P_true's width (counted entirely as error)."""
    n = P_true.shape[-1]
    ext = np.zeros(P_hat.shape[:-1] + (max(P_hat.shape[-1], n),))
    ext[..., :P_hat.shape[-1]] = P_hat
    truth = np.zeros_like(ext); truth[..., :n] = P_true
    tv = 0.5 * np.abs(ext - truth).sum(-1)
    w = np.where(valid, weights, 0.)
    return float((tv * w).sum() / w.sum()), tv


def non_self_tv(P_hat, P_true, valid, weights):
    """TV after removing the true self-target and renormalising (rows whose truth is a pure self-loop
    are excluded), the convention of condition_non_selfloop_action_distributions."""
    n = P_true.shape[-1]
    A = P_true.shape[0]
    rows = []
    total, wsum = 0., 0.
    for a in range(A):
        for s in range(n):
            if not valid[a, s] or P_true[a, s, s] >= 1 - 1e-12:
                continue
            t = P_true[a, s].copy(); t[s] = 0; t /= t.sum()
            h = P_hat[a, s].copy(); h[s] = 0
            h = h / h.sum() if h.sum() > 0 else np.r_[np.zeros(len(h) - 1), 1.]
            tt = np.zeros(len(h)); tt[:n] = t
            total += weights[a, s] * 0.5 * np.abs(h - tt).sum(); wsum += weights[a, s]
    return total / wsum if wsum else float("nan")


# --------------------------------------------------------------------------- open loop
def propagate(belief, T, actions):
    """Open-loop belief after applying actions (no observation correction)."""
    b = belief
    for a in actions:
        b = b @ T[a]
    return b


# --------------------------------------------------------------------------- horizon analysis (ground truth)
def policy_histories(T_cell, cell_obs, horizon, rand_prob):
    """Exact distribution over (action, observation) histories of length `horizon` from every start cell
    under the exploration policy: a uniform random action with probability rand_prob or after a
    collision, else the previous action; the initial previous action is uniform and not a collision.

    Returns (keys [m], cells [m], probs [m]): P(history = key | start cell).
    """
    A, n = T_cell.shape[:2]
    dest = T_cell.argmax(-1)                                 # [A, n]
    n_obs = int(cell_obs.max()) + 1
    # state arrays per (start cell, prev action)
    start = np.repeat(np.arange(n), A); cell = start.copy(); prev = np.tile(np.arange(A), n)
    collided = np.zeros(len(start), bool); prob = np.full(len(start), 1. / A); key = np.zeros(len(start), np.int64)
    for _ in range(horizon):
        a = np.tile(np.arange(A), len(start))
        rep = lambda v: np.repeat(v, A)
        s, c, p, col, k, pv = rep(start), rep(cell), rep(prob), rep(collided), rep(key), rep(prev)
        pa = np.where(col, 1. / A, rand_prob / A + (1 - rand_prob) * (a == pv))
        nc = dest[a, c]
        start, cell, prev, collided = s, nc, a, nc == c
        prob = p * pa
        key = k * (A * n_obs) + a * n_obs + cell_obs[nc]
        keep = prob > 0
        start, cell, prev, collided, prob, key = (v[keep] for v in (start, cell, prev, collided, prob, key))
        # merge identical (start, cell, prev, collided, key) states to bound growth
        packed = np.stack([start, cell, prev, collided.astype(np.int64), key], 1)
        uniq, inv = np.unique(packed, axis=0, return_inverse=True)
        prob = np.bincount(inv.ravel(), weights=prob)
        start, cell, prev, collided, key = uniq[:, 0], uniq[:, 1], uniq[:, 2], uniq[:, 3].astype(bool), uniq[:, 4]
    packed = np.stack([start, key], 1)
    uniq, inv = np.unique(packed, axis=0, return_inverse=True)
    return uniq[:, 1], uniq[:, 0], np.bincount(inv.ravel(), weights=prob)


def history_distinguishability(keys, cells, probs, members):
    """Pairwise TV between history distributions of the given cells: {(s, s'): tv}."""
    dist = {}
    for s in members:
        sel = cells == s
        dist[s] = dict(zip(keys[sel].tolist(), probs[sel].tolist()))
    out = {}
    for i, s in enumerate(members):
        for t in members[i + 1:]:
            ks = set(dist[s]) | set(dist[t])
            out[(s, t)] = 0.5 * sum(abs(dist[s].get(k, 0.) - dist[t].get(k, 0.)) for k in ks)
    return out


def factor_information(keys, cells, probs, members, factor, prior=None):
    """I(factor; history | observation class) in bits, for start cells `members` (one class) with a
    prior over them (uniform by default): H(factor) - H(factor | history)."""
    members = np.asarray(members)
    prior = np.full(len(members), 1 / len(members)) if prior is None else np.asarray(prior) / np.sum(prior)
    weight = dict(zip(members.tolist(), prior.tolist()))
    sel = np.isin(cells, members)
    k, c, p = keys[sel], cells[sel], probs[sel] * np.array([weight[int(x)] for x in cells[sel]])
    f = factor[c]
    def entropy(v):
        v = v[v > 0]; v = v / v.sum(); return float(-(v * np.log2(v)).sum())
    h_prior = entropy(np.bincount(factor[members], weights=prior))
    ku, kinv = np.unique(k, return_inverse=True)
    V = int(factor.max()) + 1
    joint = np.zeros((len(ku), V)); np.add.at(joint, (kinv, f), p)
    pk = joint.sum(1)
    h_cond = float(sum(pk[i] * entropy(joint[i]) for i in range(len(ku)) if pk[i] > 0))
    return h_prior, h_prior - h_cond
