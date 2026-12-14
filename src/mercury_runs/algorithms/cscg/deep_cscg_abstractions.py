"""Explicit ground-truth abstractions of a gridworld and their abstract transition models.

Every abstraction is a fixed mapping f: physical cell -> abstract state, defined from the geometry only
(never from learned representations). Abstract dynamics aggregate the physical tensor:

    T_f^a(i, j) = sum_{s: f(s) = i} w(s | i, a) sum_{s': f(s') = j} T^a(s, s')

with uniform or empirical-occupancy weights w. Lumpability (Markov property of f) is checked exactly:
f is strongly lumpable under action a iff every s in i has the same aggregated row. Learned tensors are
compared with the established canonical evaluator (paper_precision.evaluate_transition_structure_canonical);
its hard alignment is fitted on calibration trajectories and frozen (cooccurrence C and projection counts H
from calibration; occupancy N_ai and the reference tensor from the evaluation side).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mercury_runs.algorithms.cscg.deep_cscg_dynamics import abstract_dynamics
from mercury_runs.infrastructure.paper_precision import (
    compute_fixed_map_precision_details, compute_transition_statistics, evaluate_transition_structure_canonical,
)

ACTION_NAMES = ("N", "E", "S", "W")


@dataclass
class Abstraction:
    name: str
    labels: np.ndarray                 # [n_cells] abstract state of every physical cell
    value_names: list
    description: str
    family: str                        # row / column / corner / boundary / composite / physical
    constituents: tuple = ()
    observable: bool = False           # a function of the (wall-adjacency) observation itself
    duplicate_of: str | None = None    # identical partition to an earlier abstraction
    obs_equivalent_to: str | None = None  # identical partition once paired with the observation (every expert
                                          # clone carries its observation, so such abstractions are inseparable)
    extras: dict = field(default_factory=dict)

    @property
    def n_states(self):
        return int(self.labels.max()) + 1


def _encode(*parts):
    stacked = np.stack(parts, 1)
    uniq, inv = np.unique(stacked, axis=0, return_inverse=True)
    return inv.ravel(), [tuple(int(x) for x in u) for u in uniq]


def same_partition(a, b):
    pairs = set(zip(a.tolist(), b.tolist()))
    return len(pairs) == len(set(a.tolist())) == len(set(b.tolist()))


def abstraction_library(positions, cell_obs):
    """Candidate abstractions of the open room (rows r, columns c of the interior)."""
    r, c = positions[:, 0], positions[:, 1]
    r0, r1, c0, c1 = r.min(), r.max(), c.min(), c.max()
    dn, ds, dw, de = r - r0, r1 - r, c - c0, c1 - c       # distance to N, S, W, E wall rows/cols
    hdist, vdist = np.minimum(dn, ds), np.minimum(dw, de)
    lib = []

    def add(name, labels, names, description, family, constituents=(), **extras):
        labels = np.asarray(labels)
        _, inv = np.unique(labels, return_inverse=True)
        lib.append(Abstraction(name, inv.ravel(), names, description, family, constituents, extras=extras))

    add("row", r, [f"r{v}" for v in np.unique(r)], "row index", "row")
    add("col", c, [f"c{v}" for v in np.unique(c)], "column index", "column")
    # Corner concepts (three distinct notions)
    corner_id = np.full(len(r), 4)
    for k, (rr, cc) in enumerate(((r0, c0), (r0, c1), (r1, c0), (r1, c1))):
        corner_id[(r == rr) & (c == cc)] = k
    add("corner_identity", corner_id, [("NW", "NE", "SW", "SE", "not corner")[v] for v in np.unique(corner_id)],
        "which corner cell (or none)", "corner")
    vert_side = np.where(dn < ds, 0, np.where(ds < dn, 2, 1))          # N half / central row / S half
    horz_side = np.where(dw < de, 0, np.where(de < dw, 2, 1))          # W half / central col / E half
    region, region_names = _encode(vert_side, horz_side)
    add("corner_region", region, ["".join(("N", "mid", "S")[v] + "/" + ("W", "mid", "E")[h]) for v, h in region_names],
        "coarse quadrant: nearer N/S wall x nearer W/E wall (ties = central)", "corner")
    add("corner_distance", hdist + vdist, [f"d{v}" for v in np.unique(hdist + vdist)],
        "Manhattan distance to the nearest corner", "corner")
    # Boundary concepts
    add("horizontal_boundary_distance", hdist, [f"d{v}" for v in np.unique(hdist)],
        "distance to the nearer N/S wall (folded row)", "boundary")
    add("vertical_boundary_distance", vdist, [f"d{v}" for v in np.unique(vdist)],
        "distance to the nearer W/E wall (folded column)", "boundary")
    hpd = np.where(dn == 0, 0, np.where(ds == 0, 4, vert_side + 1))
    add("horizontal_boundary_proximity_direction", hpd, [("at N", "N half", "central", "S half", "at S")[v] for v in np.unique(hpd)],
        "adjacent-to / nearer-half-of N vs S wall (5 levels)", "boundary")
    vpd = np.where(dw == 0, 0, np.where(de == 0, 4, horz_side + 1))
    add("vertical_boundary_proximity_direction", vpd, [("at W", "W half", "central", "E half", "at E")[v] for v in np.unique(vpd)],
        "adjacent-to / nearer-half-of W vs E wall", "boundary")
    nb = np.minimum(hdist, vdist)
    add("nearest_boundary_distance", nb, [f"d{v}" for v in np.unique(nb)], "distance to the nearest wall", "boundary")
    dists = np.stack([dn, de, ds, dw], 1)
    mask = (dists == dists.min(1, keepdims=True)) @ (1 << np.arange(4))
    names = ["+".join(n for k, n in enumerate("NESW") if m >> k & 1) for m in np.unique(mask)]
    add("boundary_identity", mask, names, "which wall(s) are nearest (ties kept as sets)", "boundary")
    # Composites, built directly from the physical cells
    by = {a.name: a for a in lib}
    for name, parts in (("row_x_col", ("row", "col")),
                        ("row_x_vertical_boundary_proximity", ("row", "vertical_boundary_proximity_direction")),
                        ("col_x_horizontal_boundary_proximity", ("col", "horizontal_boundary_proximity_direction")),
                        ("row_x_corner_region", ("row", "corner_region")),
                        ("horizontal_x_vertical_boundary_distance", ("horizontal_boundary_distance", "vertical_boundary_distance"))):
        lab, combos = _encode(*(by[p].labels for p in parts))
        add(name, lab, ["(" + ",".join(by[p].value_names[v] for p, v in zip(parts, combo)) + ")" for combo in combos],
            " x ".join(parts), "composite", parts)
    add("physical", np.arange(len(r)), [f"({a},{b})" for a, b in zip(r, c)], "physical cell", "physical")
    for i, a in enumerate(lib):
        a.observable = all(len(np.unique(a.labels[cell_obs == x])) == 1 for x in np.unique(cell_obs))
        for b in lib[:i]:
            if same_partition(a.labels, b.labels):
                a.duplicate_of = b.name
                break
        for b in lib[:i]:
            if b.obs_equivalent_to is None and same_partition(_encode(cell_obs, a.labels)[0], _encode(cell_obs, b.labels)[0]):
                a.obs_equivalent_to = b.name
                break
    return lib


def action_roles(P, weight, tol=1e-9):
    """Per action: 'preserve' (never changes the abstract state), 'change' (always changes) or 'mixed'."""
    roles = []
    for a in range(P.shape[0]):
        valid = weight[a] > 0
        stay = np.diagonal(P[a])[valid]
        p = float((stay * weight[a][valid]).sum() / weight[a][valid].sum())
        roles.append(dict(action=ACTION_NAMES[a], preserve_probability=p,
                          role="preserve" if np.all(stay > 1 - tol) else "change" if np.all(stay < tol) else "mixed"))
    return roles


def reference(T_cell, abstraction, occupancy):
    """Uniform- and occupancy-weighted abstract tensors with lumpability and ambiguity."""
    out = {}
    for weighting, occ in (("uniform", np.ones_like(occupancy)), ("occupancy", occupancy)):
        res = abstract_dynamics(T_cell, abstraction.labels, occ)
        out[weighting] = dict(P=res["P"], weight=res["source_weight"], markov=res["markov"],
                              ambiguity=res["mean_ambiguity_tv"], ambiguity_by_action=[
                                  float((res["ambiguity_tv"][a] * res["source_weight"][a]).sum() / res["source_weight"][a].sum())
                                  for a in range(T_cell.shape[0])], roles=action_roles(res["P"], res["source_weight"]))
    return out


def kronecker_validity(T_cell, composite, parts, occupancy):
    """Compare the directly built composite tensor with the Kronecker product of its constituents.

    Returns TV (occupancy-weighted over composite source states) and the Kronecker mass that lands on
    constituent pairs that no physical cell realises."""
    direct = abstract_dynamics(T_cell, composite.labels, occupancy)
    Pa = abstract_dynamics(T_cell, parts[0].labels, occupancy)["P"]
    Pb = abstract_dynamics(T_cell, parts[1].labels, occupancy)["P"]
    Vb = parts[1].n_states
    pair_of = np.zeros(composite.n_states, int)
    for s, v in enumerate(composite.labels):
        pair_of[v] = parts[0].labels[s] * Vb + parts[1].labels[s]
    realised = np.zeros(parts[0].n_states * Vb, bool); realised[pair_of] = True
    tvs, invalid, w = [], [], []
    for a in range(T_cell.shape[0]):
        K = np.kron(Pa[a], Pb[a])[pair_of]                     # [V_comp, Va*Vb]
        tv = 0.5 * (np.abs(K[:, pair_of] - direct["P"][a]).sum(1) + K[:, ~realised].sum(1))
        tvs.append(tv); invalid.append(K[:, ~realised].sum(1)); w.append(direct["source_weight"][a])
    tvs, invalid, w = map(np.array, (tvs, invalid, w))
    return dict(kron_tv=float((tvs * w).sum() / w.sum()), kron_unrealised_mass=float((invalid * w).sum() / w.sum()),
                kron_tv_by_action=[float((tvs[a] * w[a]).sum() / w[a].sum()) for a in range(len(w))],
                direct_markov=direct["markov"])


# --------------------------------------------------------------------------- evaluation of learned models
def _stats(decoded, truths, incoming, K, V):
    return compute_transition_statistics(decoded_walks=decoded, true_walks=truths, action_walks=incoming,
                                         n_learned=K, n_true=V, n_actions=4)


def evaluate_against(T_hat, labels, P_ref, cal_decoded, cal_pos, cal_inc, test_decoded, test_pos, test_inc):
    """Canonical action-conditioned TV of a learned tensor against one abstract reference.

    Alignment (argmax over C) and projection weights (H) are fitted on calibration walks and frozen;
    evaluation occupancy N_ai comes from the evaluation walks; the reference P_ref is the constructed
    ground-truth abstract tensor (not an empirical estimate)."""
    K, V = T_hat.shape[1], P_ref.shape[1]
    C_cal, H_cal, _ = _stats(cal_decoded, [labels[p] for p in cal_pos], cal_inc, K, V)
    C_test, _, N_test = _stats(test_decoded, [labels[p] for p in test_pos], test_inc, K, V)
    r = evaluate_transition_structure_canonical(T_hat=T_hat, T_true=P_ref, cooccurrence=C_cal,
                                                action_source_cooccurrence=H_cal, source_action_counts=N_test)
    alignment = r.alignment
    dec = np.concatenate(test_decoded); truth = labels[np.concatenate(test_pos)]
    frozen_purity = float(np.mean(alignment[dec] == truth))
    details = compute_fixed_map_precision_details(inferred_states=dec, ground_truth_states=truth,
                                                  metric_name="latent_precision", inferred_state_count=K,
                                                  ground_truth_state_count=V)
    occupied = np.bincount(truth, minlength=V) > 0
    used_aligned = np.unique(alignment[np.unique(dec)])
    coverage = float(np.isin(np.flatnonzero(occupied), used_aligned).mean())
    rows = r.valid_action_rows; w = r.source_action_counts * rows
    by_action = [float((r.tv_by_pair_full[a] * w[a]).sum() / max(w[a].sum(), 1)) for a in range(4)]
    stay = [float((np.diagonal(r.P_hat_full[a, :, :V]) * w[a]).sum() / max(w[a].sum(), 1)) for a in range(4)]
    return dict(tv=r.tv_occupancy, nonself_tv=r.tv_non_self_loop_occupancy, tv_by_action=by_action,
                unmatched=r.total_unmatched_target_mass, purity=frozen_purity, concentration=details["latent_recall"],
                coverage=coverage, preserve_probability=stay), r


def identify(scores, null_tv, info, library, min_coverage=0.8, min_info=0.25, min_gain=0.5, tie=0.05):
    """Best-supported abstraction among candidates with sufficient evidence.

    A candidate qualifies only if (i) the expert covers >= min_coverage of the abstract states, (ii) it
    carries >= min_info of the abstraction's observation-conditional uncertainty (abstractions that are a
    function of the observation, duplicates of another partition, or equivalent to an earlier candidate once
    paired with the observation, are not eligible -- report the equivalence class instead), and (iii) its TV is
    at least min_gain of the way from the observation-only null model's TV to zero. Among qualifiers, the
    finest partition within `tie` of the best gain is returned ('none' if no candidate qualifies)."""
    gains, qualified = {}, []
    for a in library:
        if a.family in ("physical",) or a.observable or a.duplicate_of or a.obs_equivalent_to or a.name not in scores:
            continue
        s = scores[a.name]
        g = (null_tv[a.name] - s["tv"]) / null_tv[a.name] if null_tv[a.name] > 0 else 0.
        gains[a.name] = g
        if s["coverage"] >= min_coverage and (info.get(a.name) or 0) >= min_info and g >= min_gain:
            qualified.append(a)
    if not qualified:
        return "none", gains
    best = max(gains[a.name] for a in qualified)
    finalists = [a for a in qualified if gains[a.name] >= best - tie]
    return max(finalists, key=lambda a: (a.n_states, gains[a.name])).name, gains
