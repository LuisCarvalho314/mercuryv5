"""Synthetic validation of abstraction identification: known experts and deliberately degenerate ones."""
from __future__ import annotations

import numpy as np
import pytest

from src.mercury_runs.algorithms.cscg import deep_cscg_abstractions as da
from src.mercury_runs.algorithms.cscg import deep_cscg_dynamics as dd
from src.mercury_runs.algorithms.cscg.deep_cscg_dynamics import factor_expert

from test_deep_cscg_dynamics import room, walk  # noqa: E402  (same directory)


def conditional_info(decoded, truth, obs):
    """I(Z; F | X) / H(F | X) for hard codes."""
    def H(*cols):
        _, counts = np.unique(np.stack(cols, 1), axis=0, return_counts=True)
        p = counts / counts.sum()
        return -(p * np.log(p)).sum()
    h_f_x = H(truth, obs) - H(obs)
    if h_f_x < 1e-12:
        return None
    return (H(truth, obs) + H(decoded, obs) - H(truth, decoded, obs) - H(obs)) / h_f_x


@pytest.fixture(scope="module")
def setting():
    positions, cell_obs, T = room()
    lib = da.abstraction_library(positions, cell_obs)
    by = {a.name: a for a in lib}
    cal = walk(T, cell_obs, 20000, seed=1)
    test = walk(T, cell_obs, 20000, seed=2)
    occ = np.zeros((4, len(positions)))
    np.add.at(occ, (test[1], test[0][:-1]), 1)
    refs = {a.name: da.reference(T, a, occ) for a in lib}
    return positions, cell_obs, T, lib, by, cal, test, occ, refs


def score(T_hat, clone_of_cell, setting, weighting="uniform"):
    positions, cell_obs, T, lib, by, cal, test, occ, refs = setting
    scores = {}
    for a in lib:
        s, _ = da.evaluate_against(T_hat, a.labels, refs[a.name][weighting]["P"],
                                   [clone_of_cell[cal[0]]], [cal[0]], [np.r_[0, cal[1]]],
                                   [clone_of_cell[test[0]]], [test[0]], [np.r_[0, test[1]]])
        scores[a.name] = s
    info = {a.name: conditional_info(clone_of_cell[test[0]], a.labels[test[0]], cell_obs[test[0]]) for a in lib}
    return scores, info


@pytest.fixture(scope="module")
def null(setting):
    positions, cell_obs, T, lib, by, cal, test, occ, refs = setting
    T_obs = dd.abstract_dynamics(T, cell_obs, np.ones_like(occ))["P"]
    scores, _ = score(T_obs, cell_obs, setting)
    return {k: v["tv"] for k, v in scores.items()}


def test_library_partitions_are_distinct_concepts(setting):
    positions, cell_obs, T, lib, by, *_ = setting
    assert by["corner_identity"].observable                    # corners are seen directly by the sensor
    assert not by["corner_region"].observable and not by["corner_distance"].observable
    assert by["corner_region"].n_states == 6 and by["corner_identity"].n_states == 5
    assert by["horizontal_boundary_proximity_direction"].duplicate_of == "row"   # 5 rows: bijective with row
    assert by["vertical_boundary_proximity_direction"].duplicate_of is None
    assert by["physical"].duplicate_of == "row_x_col"
    # Given the wall-adjacency observation, coarse region + observation pins down row x W/E proximity.
    assert by["row_x_vertical_boundary_proximity"].obs_equivalent_to == "corner_region"
    print({a.name: a.obs_equivalent_to for a in lib if a.obs_equivalent_to})


def test_lumpability_and_action_roles(setting):
    positions, cell_obs, T, lib, by, cal, test, occ, refs = setting
    assert refs["row"]["uniform"]["markov"] and refs["col"]["uniform"]["markov"]
    for name in ("corner_region", "corner_distance", "horizontal_boundary_distance", "nearest_boundary_distance",
                 "boundary_identity"):
        assert not refs[name]["uniform"]["markov"] and refs[name]["uniform"]["ambiguity"] > 0
    roles = {r["action"]: r["role"] for r in refs["row"]["uniform"]["roles"]}
    assert roles == {"N": "mixed", "E": "preserve", "S": "mixed", "W": "preserve"}
    roles = {r["action"]: r["role"] for r in refs["col"]["uniform"]["roles"]}
    assert roles["N"] == roles["S"] == "preserve"


def test_kronecker_factorisation_validity(setting):
    positions, cell_obs, T, lib, by, cal, test, occ, refs = setting
    ok = da.kronecker_validity(T, by["row_x_col"], (by["row"], by["col"]), np.ones_like(occ))
    assert ok["kron_tv"] == pytest.approx(0, abs=1e-12)          # rows and columns factorise exactly
    bad = da.kronecker_validity(T, by["row_x_corner_region"], (by["row"], by["corner_region"]), np.ones_like(occ))
    assert bad["kron_tv"] > 0.05 and bad["kron_unrealised_mass"] > 0   # row and region are not independent


@pytest.mark.parametrize("target", ["row", "col", "corner_region", "corner_distance", "horizontal_boundary_distance",
                                    "vertical_boundary_distance", "nearest_boundary_distance", "boundary_identity",
                                    "vertical_boundary_proximity_direction", "row_x_corner_region",
                                    "horizontal_x_vertical_boundary_distance", "row_x_col"])
def test_ideal_experts_are_identified(setting, null, target):
    positions, cell_obs, T, lib, by, cal, test, occ, refs = setting
    T_hat, _, clone_of_cell = factor_expert(T, cell_obs, by[target].labels, np.ones_like(occ))
    scores, info = score(T_hat, clone_of_cell, setting)
    best, gains = da.identify(scores, null, info, lib)
    target = by[target].obs_equivalent_to or by[target].duplicate_of or target
    if target == "physical":
        target = "row_x_col"
    assert best == target, (best, {k: round(v, 2) for k, v in gains.items()})
    if refs[target]["uniform"]["markov"]:
        assert scores[target]["tv"] < 0.02


def test_degenerate_experts_are_not_identified(setting, null):
    positions, cell_obs, T, lib, by, cal, test, occ, refs = setting
    rng = np.random.default_rng(0)
    # 1. observation-only expert (no latent information)
    T_obs = dd.abstract_dynamics(T, cell_obs, np.ones_like(occ))["P"]
    scores, info = score(T_obs, cell_obs, setting)
    assert da.identify(scores, null, info, lib)[0] == "none"
    # 2. spatially selective row clones with random dynamics
    T_row, _, cr = factor_expert(T, cell_obs, by["row"].labels, np.ones_like(occ))
    T_rand = rng.random(T_row.shape) ** 4; T_rand /= T_rand.sum(-1, keepdims=True)
    scores, info = score(T_rand, cr, setting)
    assert info["row"] > 0.9                                    # perfectly row-selective ...
    assert da.identify(scores, null, info, lib)[0] == "none"    # ... but no row dynamics
    # 3. row clones with action-scrambled dynamics (N<->E, S<->W)
    scores, info = score(T_row[[1, 0, 3, 2]], cr, setting)
    assert da.identify(scores, null, info, lib)[0] == "none"
    # 4. row clones that never move (identity dynamics)
    T_id = np.stack([np.eye(T_row.shape[1])] * 4)
    scores, info = score(T_id, cr, setting)
    assert da.identify(scores, null, info, lib)[0] == "none"
