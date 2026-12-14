"""Synthetic validation of the Deep-CSCG dynamics evaluation (known expected behaviour)."""
from __future__ import annotations

import numpy as np
import pytest

from src.mercury_runs.algorithms.cscg import deep_cscg_dynamics as dd
from src.mercury_runs.infrastructure.paper_precision import (
    compute_transition_statistics, evaluate_transition_structure_canonical,
)

DISP = np.array([(-1, 0), (0, 1), (1, 0), (0, -1)])   # N, E, S, W


def room(rows=5, cols=8):
    positions = np.array([(r, c) for r in range(1, rows + 1) for c in range(1, cols + 1)])
    code = [(r == 1) * 1 + (r == rows) * 2 + (c == 1) * 4 + (c == cols) * 8 for r, c in positions]
    cell_obs = np.unique(code, return_inverse=True)[1]
    return positions, cell_obs, dd.cell_transitions(positions, DISP)


def walk(T_cell, cell_obs, steps, rand_prob=0.8, seed=0):
    rng = np.random.default_rng(seed)
    A, n = T_cell.shape[:2]
    s, prev, collided = int(rng.integers(n)), int(rng.integers(A)), False
    cells, acts = [s], []
    for _ in range(steps - 1):
        a = int(rng.integers(A)) if (collided or rng.random() < rand_prob) else prev
        nxt = int(T_cell[a, s].argmax()); collided = nxt == s
        acts.append(a); cells.append(nxt); s, prev = nxt, a
    return np.array(cells), np.array(acts)


def test_cell_dynamics_and_abstraction_markov_properties():
    positions, cell_obs, T = room()
    assert np.allclose(T.sum(-1), 1) and len(np.unique(cell_obs)) == 9
    labels = dd.abstraction_labels(positions)
    occ = np.ones((4, len(positions)))
    for name in ("row", "col"):
        assert dd.abstract_dynamics(T, labels[name], occ)["markov"], name
    for name in ("horizontal_boundary_distance", "vertical_boundary_distance",
                 "horizontal_boundary", "vertical_boundary"):
        result = dd.abstract_dynamics(T, labels[name], occ)
        assert not result["markov"] and result["mean_ambiguity_tv"] > 0, name
    # Adjacency abstractions are functions of the wall-adjacency observation itself.
    for name in ("horizontal_boundary", "vertical_boundary"):
        assert all(len(np.unique(labels[name][cell_obs == x])) == 1 for x in np.unique(cell_obs)), name
    P_row = dd.abstract_dynamics(T, labels["row"], occ)["P"]
    P_col = dd.abstract_dynamics(T, labels["col"], occ)["P"]
    assert dd.orthogonal_actions(P_row) == [1, 3]          # east/west preserve the row
    assert dd.orthogonal_actions(P_col) == [0, 2]          # north/south preserve the column


def test_ideal_row_and_column_experts_compose_to_the_true_cell_dynamics():
    positions, cell_obs, T = room()
    labels = dd.abstraction_labels(positions)
    occ = np.ones((4, len(positions)))
    T1, obs1, c1 = dd.factor_expert(T, cell_obs, labels["row"], occ)
    T2, obs2, c2 = dd.factor_expert(T, cell_obs, labels["col"], occ)
    # A row expert alone cannot know the next observation class (non-deterministic rows) ...
    assert T1.max(-1).min() < 1
    joint = dd.kron_tensor(T1, T2)
    ok = dd.compatible(obs1, obs2)
    cell_state = c1 * len(obs2) + c2                        # joint index of every true cell
    rows = joint[:, cell_state]                             # [A, n, N1*N2]
    incompatible = rows[:, :, ~ok].sum(-1)
    # ... so the raw Kronecker product leaks mass to incompatible joint states,
    assert incompatible.max() > 0.1
    # while every compatible destination it reaches is a true cell's state with the true probability
    # once conditioned on compatibility: the composition is exact.
    cond = rows * ok / (rows * ok).sum(-1, keepdims=True)
    np.testing.assert_allclose(cond[:, :, cell_state], T, atol=1e-12)
    # Soft projection with the exact map: TV 0 conditioned, TV = incompatible mass unmodified.
    to_cell = np.zeros((len(ok), len(positions))); to_cell[cell_state, np.arange(len(positions))] = 1
    weight = np.stack([to_cell] * 4)
    valid = np.ones((4, len(positions)), bool)
    tv_raw, _ = dd.action_tv(dd.soft_projection(joint, to_cell, weight), T, valid, occ)
    # Incompatible sources may have no compatible destination at all; they carry no source weight.
    with np.errstate(invalid="ignore", divide="ignore"):
        cond_full = np.nan_to_num(joint * ok / (joint * ok).sum(-1, keepdims=True))
    tv_cond, _ = dd.action_tv(dd.soft_projection(cond_full, to_cell, weight), T, valid, occ)
    assert tv_cond == pytest.approx(0, abs=1e-12)
    assert tv_raw == pytest.approx(incompatible.mean(), rel=1e-12)


def test_canonical_evaluator_on_conditioned_ideal_composition_and_duplicated_states():
    positions, cell_obs, T = room()
    labels = dd.abstraction_labels(positions)
    occ = np.ones((4, len(positions)))
    T1, obs1, c1 = dd.factor_expert(T, cell_obs, labels["row"], occ)
    T2, obs2, c2 = dd.factor_expert(T, cell_obs, labels["col"], occ)
    cond, pairs = dd.conditioned_joint(T1, T2, obs1, obs2)
    pair_of_joint = {int(p): k for k, p in enumerate(pairs)}
    cells, acts = walk(T, cell_obs, 20000)
    decoded = np.array([pair_of_joint[int(c1[s] * len(obs2) + c2[s])] for s in cells])
    incoming = np.r_[0, acts]          # evaluator convention: action[t] led to state[t]
    C, H, N = compute_transition_statistics(decoded_walks=[decoded], true_walks=[cells], action_walks=[incoming],
                                            n_learned=len(pairs), n_true=len(positions), n_actions=4)
    result = evaluate_transition_structure_canonical(T_hat=cond, T_true=T, cooccurrence=C,
                                                     action_source_cooccurrence=H, source_action_counts=N)
    assert result.tv_occupancy == pytest.approx(0, abs=1e-12)
    # Duplicated latent states for the same cell (distributed code): still exact.
    dup = np.zeros((4, 2 * len(pairs), 2 * len(pairs)))
    dup[:, :len(pairs), :len(pairs)] = cond / 2; dup[:, :len(pairs), len(pairs):] = cond / 2
    dup[:, len(pairs):, :len(pairs)] = cond / 2; dup[:, len(pairs):, len(pairs):] = cond / 2
    rng = np.random.default_rng(1)
    decoded_dup = decoded + len(pairs) * rng.integers(0, 2, len(decoded))
    C, H, N = compute_transition_statistics(decoded_walks=[decoded_dup], true_walks=[cells], action_walks=[incoming],
                                            n_learned=2 * len(pairs), n_true=len(positions), n_actions=4)
    result = evaluate_transition_structure_canonical(T_hat=dup, T_true=T, cooccurrence=C,
                                                     action_source_cooccurrence=H, source_action_counts=N)
    assert result.tv_occupancy == pytest.approx(0, abs=1e-12)


def test_row_expert_is_exact_against_row_abstraction_but_not_cells():
    """A factor expert is perfect on its own abstraction; judged against cells it looks poor."""
    positions, cell_obs, T = room()
    labels = dd.abstraction_labels(positions)
    occ = np.ones((4, len(positions)))
    T1, obs1, c1 = dd.factor_expert(T, cell_obs, labels["row"], occ)
    row_of_clone = np.array([labels["row"][np.flatnonzero(c1 == k)[0]] for k in range(len(obs1))])
    to_row = np.eye(labels["row"].max() + 1)[row_of_clone]
    P_row = dd.abstract_dynamics(T, labels["row"], occ)["P"]
    weight_row = np.zeros((4, len(obs1), to_row.shape[1]))
    for a in range(4):
        np.add.at(weight_row[a], (c1, labels["row"]), occ[a])
    valid = np.ones(P_row.shape[:2], bool)
    tv_row, _ = dd.action_tv(dd.soft_projection(T1, to_row, weight_row), P_row, valid, np.ones(P_row.shape[:2]))
    assert tv_row == pytest.approx(0, abs=1e-12)
    to_cell = np.zeros((len(obs1), len(positions)))
    np.add.at(to_cell, (c1, np.arange(len(positions))), 1); to_cell /= to_cell.sum(1, keepdims=True)
    weight_cell = np.zeros((4, len(obs1), len(positions)))
    for a in range(4):
        weight_cell[a, c1, np.arange(len(positions))] = 1
    tv_cell, _ = dd.action_tv(dd.soft_projection(T1, to_cell, weight_cell), T, np.ones((4, len(positions)), bool), occ)
    assert tv_cell > 0.3


def test_policy_history_horizons_rows_versus_columns():
    positions, cell_obs, T = room()
    centre = np.flatnonzero(cell_obs == np.bincount(cell_obs).argmax())
    assert len(centre) == 18
    rows, cols = positions[:, 0], positions[:, 1]
    minimum = {}
    for h in range(1, 5):
        keys, cells, probs = dd.policy_histories(T, cell_obs, h, rand_prob=0.8)
        totals = np.bincount(cells, weights=probs)
        np.testing.assert_allclose(totals, 1, atol=1e-12)
        tv = dd.history_distinguishability(keys, cells, probs, centre.tolist())
        for (s, t), value in tv.items():
            if value > 1e-12:
                minimum.setdefault((s, t), h)
    def pair_horizon(r1, c1, r2, c2):
        idx = {tuple(p): k for k, p in enumerate(positions)}
        s, t = sorted((idx[(r1, c1)], idx[(r2, c2)]))
        return minimum.get((s, t))
    # Every pair of centre rows is separated at one step; interior columns need more.
    assert pair_horizon(2, 4, 3, 4) == 1 and pair_horizon(3, 4, 4, 4) == 1 and pair_horizon(2, 4, 4, 4) == 1
    assert pair_horizon(3, 2, 3, 3) == 1        # column 2 vs 3: the west wall is one step from column 2
    assert pair_horizon(3, 3, 3, 4) == 2
    assert pair_horizon(3, 4, 3, 5) == 3
    # Information view: one step reveals all row information but not all column information.
    keys, cells, probs = dd.policy_histories(T, cell_obs, 1, rand_prob=0.8)
    h_row, i_row = dd.factor_information(keys, cells, probs, centre, rows)
    h_col, i_col = dd.factor_information(keys, cells, probs, centre, cols)
    assert i_row / h_row > i_col / h_col


def test_canonical_abstraction_protocol_on_ideal_row_expert():
    """Established canonical evaluator with row as the true state: ideal row expert is exact."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts" / "analysis"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
    import deep_cscg_dynamics_eval as ev
    positions, cell_obs, T = room()
    labels = dd.abstraction_labels(positions)
    T1, obs1, c1 = dd.factor_expert(T, cell_obs, labels["row"], np.ones((4, len(positions))))
    cells, acts = walk(T, cell_obs, 20000)
    walks = [dict(pos=cells, a=acts, inc=np.r_[0, acts])]
    lab = labels["row"]; V = lab.max() + 1
    P_row = dd.abstract_dynamics(T, lab, np.ones((4, len(positions))))["P"]
    out, _ = ev.canonical_abstraction(T1, [c1[cells]], walks, lab, V, dd.orthogonal_actions(P_row))
    # Expert T is exact per (obs, row) clone; the empirical row truth averages over columns -> TV only from
    # sampling noise in the empirical truth.
    assert out["tv"] < 0.02 and out["orthogonal_preservation"] == pytest.approx(1)
    rng = np.random.default_rng(0)
    T_rand = rng.random(T1.shape); T_rand /= T_rand.sum(-1, keepdims=True)
    bad, _ = ev.canonical_abstraction(T_rand, [c1[cells]], walks, lab, V, dd.orthogonal_actions(P_row))
    assert bad["tv"] > 0.4 and bad["orthogonal_preservation"] < 0.5
