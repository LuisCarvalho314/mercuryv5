"""Synthetic validation of Phase 13: four single-sensor experts, their product and the output CSCG."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.mercury_runs.algorithms.cscg import deep_cscg as dc
from src.mercury_runs.algorithms.cscg import deep_cscg_composer as cp
from src.mercury_runs.algorithms.cscg import deep_cscg_dynamics as dd
from src.mercury_runs.algorithms.cscg import deep_cscg_factor as fc
from src.mercury_runs.algorithms.cscg import deep_cscg_jepa as dj
from src.mercury_runs.algorithms.cscg import deep_cscg_sensory as ss

DISPLACEMENTS = np.array([(-1, 0), (0, 1), (1, 0), (0, -1)])        # N, E, S, W


def rectangle(nr, nc):
    positions = np.array([(r, c) for r in range(1, nr + 1) for c in range(1, nc + 1)])
    raw = np.array([[int(r > 1), int(c < nc), int(r < nr), int(c > 1)] for r, c in positions])
    vocabulary, cell_obs = np.unique(raw, axis=0, return_inverse=True)
    return positions, vocabulary, cell_obs.ravel(), dd.cell_transitions(positions, DISPLACEMENTS)


def walk(T_cell, cell_obs, steps, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.integers(T_cell.shape[1]); pos = [s]; acts = []
    for _ in range(steps):
        a = rng.integers(4); s = int(T_cell[a, s].argmax()); acts.append(a); pos.append(s)
    pos = np.asarray(pos)
    return cell_obs[pos], np.asarray(acts), pos


def setup(nr=5, nc=8):
    positions, vocabulary, cell_obs, T_cell = rectangle(nr, nc)
    maps = ss.sensor_maps(vocabulary)
    counts = ss.sensor_clone_counts(positions, cell_obs, maps)
    return positions, vocabulary, cell_obs, T_cell, maps, counts


def oracle_model(nr=5, nc=8, composer=None, **kw):
    positions, vocabulary, cell_obs, T_cell, maps, counts = setup(nr, nc)
    tensors, coords = ss.sensor_oracle_tensors(T_cell, positions, cell_obs, maps)
    m = ss.SensoryModel(vocabulary, 4, 0, counts, composer, expert_logits=[ss.oracle_logits(T) for T in tensors], **kw)
    return m, positions, vocabulary, cell_obs, T_cell, tensors, coords


def composer_kwargs(cell_obs, n_obs, full=True):
    gt = np.bincount(cell_obs, minlength=n_obs)
    return dict(clone_counts=gt.tolist(), proto_counts=(gt if full else np.ceil(gt / 2).astype(int)).tolist(), sigma2=0.5)


# --------------------------------------------------------------------------- channels and parameter counts
def test_sensor_maps_counts_and_parameters():
    positions, vocabulary, cell_obs, _, maps, counts = setup()
    assert counts == [[1, 4], [1, 4], [1, 7], [1, 7]]                          # north, south, east, west
    north = maps[0][cell_obs]; east = maps[2][cell_obs]
    np.testing.assert_array_equal(north, (positions[:, 0] > 1).astype(int))
    np.testing.assert_array_equal(east, (positions[:, 1] < 8).astype(int))
    m = ss.SensoryModel(vocabulary, 4, 0, counts)
    pc = m.parameter_counts()
    assert pc["total"] == 4 * (25 + 25 + 64 + 64) == 712 and pc["trainable"] == 712 and pc["frozen"] == 0
    assert int(np.prod([sum(c) for c in counts])) == 1600 and sum(sum(c) for c in counts) == 26


def test_parameter_counts_with_composer_frozen_and_observation_only():
    positions, vocabulary, cell_obs, _, maps, counts = setup()
    kw = composer_kwargs(cell_obs, len(vocabulary))
    m = ss.SensoryModel(vocabulary, 4, 0, counts, kw)
    comp = m.composer
    # each prototype of raw class x is one free probability vector per expert over the expert's compatible clones
    emission = sum(sum(int(m.experts[e].obs_mask[int(o)].eq(0).sum()) for e in range(4)) for o in comp.proto_obs)
    pc = m.parameter_counts()
    assert pc["composer_transition"] == 4 * 40 ** 2 and pc["composer_emission"] == emission
    assert pc["total"] == 712 + 4 * 1600 + emission and pc["trainable"] == pc["total"]
    m.set_frozen(True)
    pc = m.parameter_counts()
    assert pc["frozen"] == 712 and pc["trainable"] == 4 * 1600 + emission and pc["total"] == 712 + 4 * 1600 + emission
    obs_only = ss.SensoryModel(vocabulary, 4, 0, counts, kw, fixed_experts=True).parameter_counts()
    assert obs_only["total"] == obs_only["trainable"] == 4 * 1600 + emission


# --------------------------------------------------------------------------- four-expert filtering
def test_four_expert_filtering_equals_independent_single_sensor_cscgs():
    positions, vocabulary, cell_obs, T_cell, maps, counts = setup()
    m = ss.SensoryModel(vocabulary, 4, 3, counts)
    x, a, _ = walk(T_cell, cell_obs, 60)
    f = m.expert_filter(x, a)
    for e in range(4):
        mono = dc.DeepCSCG("monolithic", 2, 4, 0, mono_clones=counts[e])
        with torch.no_grad():
            mono.output.W.copy_(m.experts[e].W)
        r = dc.filter_walk(mono, maps[e][x], a)
        np.testing.assert_allclose(f["expert_beliefs"][e], r["top_beliefs"], atol=1e-12)
        np.testing.assert_allclose(f["sensor_log_p"][e], r["log_p"], atol=1e-12)


def test_expert_initialisation_matches_pretraining_logits():
    _, vocabulary, _, _, _, counts = setup()
    m = ss.SensoryModel(vocabulary, 4, 7, counts)
    for e in range(4):
        np.testing.assert_array_equal(m.experts[e].W.detach().numpy(), dc.initial_logits([7, e + 1], 4, sum(counts[e])))


# --------------------------------------------------------------------------- product readout
def test_factorised_prediction_unrestricted_and_compatible():
    positions, vocabulary, cell_obs, T_cell, maps, counts = setup()
    m = ss.SensoryModel(vocabulary, 4, 1, counts)                              # random experts: mass on impossible vectors
    x, a, _ = walk(T_cell, cell_obs, 50)
    f = m.expert_filter(x, a)
    np.testing.assert_allclose(f["unrestricted_log_p"], np.sum(f["sensor_log_p"], 0), atol=1e-12)
    P = torch.as_tensor(f["sensor_probs"])
    C = torch.log(torch.stack([1 - P, P], -1))                                 # [T-1, 4, 2]
    full = ss.unrestricted_distribution(C).exp()
    np.testing.assert_allclose(full.sum(-1).numpy(), 1., atol=1e-12)
    # valid raw observations as binary vectors in sensor order (N, S, E, W)
    idx = [int("".join(str(int(maps[e][o])) for e in range(4)), 2) for o in range(len(vocabulary))]
    Z = full[:, idx].sum(-1).numpy()
    np.testing.assert_allclose(f["removed_mass"], 1 - Z, atol=1e-12)
    np.testing.assert_allclose(f["compatible_log_p"], f["unrestricted_log_p"] - np.log(Z), atol=1e-12)
    np.testing.assert_allclose(full[np.arange(len(x) - 1), [idx[o] for o in x[1:]]].log().numpy(), f["unrestricted_log_p"], atol=1e-12)
    assert np.all(f["compatible_log_p"] >= f["unrestricted_log_p"] - 1e-12) and f["removed_mass"].max() > 1e-3
    # compatible predictive normalised over the valid vocabulary
    comp = full[:, idx] / full[:, idx].sum(-1, keepdim=True)
    np.testing.assert_allclose(comp.sum(-1).numpy(), 1., atol=1e-12)


def test_cartesian_product_equivalence():
    positions, vocabulary, cell_obs, T_cell, maps, counts = setup(3, 4)
    m = ss.SensoryModel(vocabulary, 4, 2, counts)
    T = [e.log_T().exp().detach().numpy() for e in m.experts]
    rng = np.random.default_rng(0)
    b = [rng.dirichlet(np.ones(t.shape[1]), size=6) for t in T]
    acts = rng.integers(4, size=(6, 3))
    TK = ss.kron_tensor_all(T)
    joint = ss.product_beliefs(b)
    assert joint.shape == (6, int(np.prod([t.shape[1] for t in T])))
    for k in range(3):
        joint = np.einsum("nk,nkl->nl", joint, TK[acts[:, k]])
    np.testing.assert_allclose(ss.product_beliefs(ss.factorised_open_loop(b, T, acts)), joint, atol=1e-12)
    # observation readout of the product = product of per-expert readouts
    obs = [np.asarray(e.clone_obs) for e in m.experts]
    pj = ss.product_beliefs(b)
    for o in range(len(vocabulary)):
        sel = ss.product_beliefs([np.eye(len(ob))[ob == maps[e][o]].sum(0)[None] for e, ob in enumerate(obs)])[0]
        expected = np.prod([b[e][:, obs[e] == maps[e][o]].sum(1) for e in range(4)], 0)
        np.testing.assert_allclose(pj @ sel, expected, atol=1e-12)


# --------------------------------------------------------------------------- oracle inference
def test_oracle_tensors_and_causal_inference():
    m, positions, vocabulary, cell_obs, T_cell, tensors, coords = oracle_model()
    # Kronecker of oracle row / column dynamics in sensor clone order reproduces the axis dynamics
    Tr, Tc = fc.oracle_tensors(T_cell, positions)
    for e, s in enumerate(ss.SENSORS):
        base = Tr if ss.AXIS[s] == 0 else Tc
        o = coords[e]
        np.testing.assert_allclose(tensors[e], base[:, o][:, :, o])
        cls = np.asarray(m.experts[e].clone_obs)
        assert cls[0] == 0 and np.all(cls[1:] == 1)                              # one wall clone, first
    x, a, pos = walk(T_cell, cell_obs, 400, seed=3)
    f = m.expert_filter(x, a)                                                    # observations and actions only
    rows = np.searchsorted(np.unique(positions[:, 0]), positions[pos, 0])
    cols = np.searchsorted(np.unique(positions[:, 1]), positions[pos, 1])
    for e, s in enumerate(ss.SENSORS):
        truth = rows if ss.AXIS[s] == 0 else cols
        q = ss.coordinate_beliefs(f["expert_beliefs"][e], coords[e], truth.max() + 1)
        assert q[np.arange(len(truth)), truth].min() > 0                         # never excludes the true coordinate
        assert (q.argmax(1)[-100:] == truth[-100:]).mean() > 0.95                # localised after enough boundary hits
    # causal: the prediction for x_{t+1} does not change when x_{t+1} (or later) changes
    t = 120
    x2 = x.copy(); x2[t + 1:] = x[t + 1:][::-1]
    f2 = m.expert_filter(x2, a)
    for e in range(4):
        np.testing.assert_allclose(f["expert_predicted"][e][:t + 1], f2["expert_predicted"][e][:t + 1], atol=0)
    # the initial belief is uniform over the clones compatible with x_0 (no privileged position)
    b0 = m.init_expert_beliefs(torch.as_tensor([x[0]]))
    for e, l in enumerate(b0):
        p = l.exp()[0].numpy(); ok = np.asarray(m.experts[e].clone_obs) == maps_of(vocabulary)[e][x[0]]
        np.testing.assert_allclose(p[ok], 1 / ok.sum()); assert p[~ok].max() < 1e-300


def maps_of(vocabulary):
    return ss.sensor_maps(vocabulary)


def test_oracle_product_assigns_no_mass_to_incompatible_observations_when_consistent():
    m, positions, vocabulary, cell_obs, T_cell, tensors, coords = oracle_model()
    x, a, _ = walk(T_cell, cell_obs, 300, seed=5)
    f = m.expert_filter(x, a)
    assert f["removed_mass"].min() >= -1e-12
    inc = ss.inconsistency(f["expert_beliefs"], coords, (5, 8))
    consistent = inc["any"] < 1e-12
    assert consistent.any()
    np.testing.assert_allclose(f["removed_mass"][consistent[:-1]], 0., atol=1e-12)


# --------------------------------------------------------------------------- latent consistency
def test_latent_consistency_diagnostic():
    coords = [np.array([0, 1, 2]), np.array([2, 0, 1]), np.array([0, 1]), np.array([1, 0])]
    eye = np.eye(3)
    same = [eye[[0]], eye[[1]], np.eye(2)[[0]], np.eye(2)[[1]]]                   # N clone 0 = row 0 = S clone 1
    r = ss.inconsistency(same, coords, (3, 2))
    assert r["vertical"][0] == pytest.approx(0) and r["horizontal"][0] == pytest.approx(0) and r["any"][0] == pytest.approx(0)
    differ = [eye[[0]], eye[[0]], np.eye(2)[[0]], np.eye(2)[[1]]]                 # S clone 0 = row 2: disagree
    r = ss.inconsistency(differ, coords, (3, 2))
    assert r["vertical"][0] == pytest.approx(1) and r["any"][0] == pytest.approx(1)
    uniform = [np.full((1, 3), 1 / 3), np.full((1, 3), 1 / 3), np.full((1, 2), .5), np.full((1, 2), .5)]
    r = ss.inconsistency(uniform, coords, (3, 2))
    assert r["vertical"][0] == pytest.approx(2 / 3) and r["horizontal"][0] == pytest.approx(.5)
    assert r["any"][0] == pytest.approx(1 - (1 / 3) * .5)
    # unmapped clones (coordinate -1) never agree
    r = ss.inconsistency(same, [np.array([-1, 1, 2])] + coords[1:], (3, 2))
    assert r["vertical"][0] == pytest.approx(1) and r["vertical_unmapped"][0] == pytest.approx(1)


def test_calibration_coordinate_map_recovers_oracle_coordinates():
    m, positions, vocabulary, cell_obs, T_cell, tensors, coords = oracle_model()
    x, a, pos = walk(T_cell, cell_obs, 600, seed=1)
    f = m.expert_filter(x, a)
    rows = np.searchsorted(np.unique(positions[:, 0]), positions[pos, 0])
    cols = np.searchsorted(np.unique(positions[:, 1]), positions[pos, 1])
    for e, s in enumerate(ss.SENSORS):
        truth, n = (rows, 5) if ss.AXIS[s] == 0 else (cols, 8)
        np.testing.assert_array_equal(ss.coordinate_map(f["expert_beliefs"][e], truth, n), coords[e])


def test_consistent_product_differs_from_exact_posterior_in_general_but_matches_when_localised():
    m, positions, vocabulary, cell_obs, T_cell, tensors, coords = oracle_model()
    x, a, _ = walk(T_cell, cell_obs, 300, seed=2)
    f = m.expert_filter(x, a)
    q = ss.consistent_cell_posterior(f["expert_beliefs"], coords, positions)
    exact = ss.exact_cell_filter(T_cell, cell_obs, x, a)
    tv = 0.5 * np.abs(q - exact).sum(1)
    assert tv[-50:].max() < 1e-9                                                 # both localised at the end
    assert np.all(np.isfinite(tv)) and (q.sum(1) > 0).all()


# --------------------------------------------------------------------------- output CSCG
def test_multicomposer_with_two_experts_is_the_existing_composer():
    positions, vocabulary, cell_obs, T_cell = rectangle(4, 5)
    chan = fc.channel_maps(vocabulary)
    counts = fc.channel_clone_counts(positions, cell_obs, chan)
    gt = np.bincount(cell_obs, minlength=len(vocabulary))
    kw = dict(clone_counts=gt.tolist(), proto_counts=np.ceil(gt / 2).astype(int).tolist(), sigma2=0.5)
    fm = fc.FactorComposerModel(vocabulary, 4, 3, counts, "gaussian_obs", **kw)
    compat = [(e.obs_mask == 0).numpy() for e in fm.experts]
    mc = ss.MultiComposer(compat, len(vocabulary), 4, 3, **kw)
    old = fm.composer
    np.testing.assert_array_equal(mc.W.detach().numpy(), old.W.detach().numpy())
    np.testing.assert_array_equal(mc.theta.detach().numpy(), old.theta.detach().numpy())
    np.testing.assert_allclose(mc.mu().detach().numpy(), old.mu().detach().numpy(), atol=1e-14)
    assert mc.parameter_counts() == old.parameter_counts()
    x, a, _ = walk(T_cell, cell_obs, 40)
    fm.composer = mc
    r_new = cp.composer_walk(fm, x, a)
    fm.composer = old
    r_old = cp.composer_walk(fm, x, a)
    np.testing.assert_allclose(r_new["filtered"], r_old["filtered"], atol=1e-12)
    np.testing.assert_allclose(r_new["log_p"], r_old["log_p"], atol=1e-12)


def test_output_cscg_walk_lesions_and_observation_only():
    m, positions, vocabulary, cell_obs, T_cell, tensors, coords = oracle_model(
        composer=composer_kwargs(rectangle(5, 8)[2], 9))
    x, a, _ = walk(T_cell, cell_obs, 60)
    r = cp.composer_walk(m, x, a)
    assert r["filtered"].shape == (61, 40) and r["log_p"].shape == (60,)
    np.testing.assert_allclose(r["filtered"].sum(1), 1., atol=1e-12)
    assert len(r["expert_filtered"]) == 4 and np.hstack(r["expert_filtered"]).shape == (61, 26)
    for lesion in ((0,), (0, 1), (2, 3), (0, 1, 2, 3)):
        rl = cp.composer_walk(m, x, a, lesion=lesion)
        for e in lesion:
            b = rl["expert_filtered"][e]; obs = np.asarray(m.experts[e].clone_obs)
            for o in (0, 1):
                blk = b[:, obs == o]
                assert np.allclose(blk, blk[:, :1])                              # uniform within the sensor class
    obs_only = ss.SensoryModel(vocabulary, 4, 0, ss.sensor_clone_counts(positions, cell_obs, ss.sensor_maps(vocabulary)),
                               composer_kwargs(cell_obs, 9), fixed_experts=True)
    obs_only.composer.load_state_dict(m.composer.state_dict())
    np.testing.assert_allclose(cp.composer_walk(obs_only, x, a)["log_p"],
                               cp.composer_walk(m, x, a, lesion=(0, 1, 2, 3))["log_p"], atol=1e-12)
    ev = cp.evidence_diagnostics(m, [dict(x=x, a=a)])
    assert set(ev) >= {"evidence_shift_tv", "prior_shift_tv"}


def train_config(epochs=2):
    return dj.JepaConfig(window=10, segment_length=50, epochs=epochs, learning_rate=0.01)


def test_first_layer_freezing_and_gradient_isolation():
    positions, vocabulary, cell_obs, T_cell, maps, counts = setup(4, 5)
    m = ss.SensoryModel(vocabulary, 4, 0, counts, composer_kwargs(cell_obs, len(vocabulary)))
    m.set_frozen(True)
    W0 = [e.W.detach().clone() for e in m.experts]; C0 = m.composer.W.detach().clone(); P0 = m.composer.theta.detach().clone()
    x, a, _ = walk(T_cell, cell_obs, 199, seed=4)
    hist, _ = cp.train_composer(m, x, a, train_config(), objective="nll")
    for e, w in zip(m.experts, W0):
        assert e.W.grad is None and torch.equal(e.W.detach(), w)                 # no second-layer gradient reaches layer 1
    assert not torch.equal(m.composer.W.detach(), C0) and not torch.equal(m.composer.theta.detach(), P0)
    assert set(hist[-1]) >= {"train_nll_bits", "composer_utilisation"} and not hist[-1]["experts_trainable"]
    assert "grad_expert1" not in hist[-1] and hist[-1]["grad_composer_transition"] > 0


def test_end_to_end_experts_receive_composer_gradient():
    positions, vocabulary, cell_obs, T_cell, maps, counts = setup(4, 5)
    m = ss.SensoryModel(vocabulary, 4, 0, counts, composer_kwargs(cell_obs, len(vocabulary)))
    W0 = [e.W.detach().clone() for e in m.experts]
    x, a, _ = walk(T_cell, cell_obs, 199, seed=4)
    hist, _ = cp.train_composer(m, x, a, train_config(1), objective="nll", alignment=True)
    assert all(not torch.equal(e.W.detach(), w) for e, w in zip(m.experts, W0))
    assert all(f"alignment_expert{k}" in hist[-1] for k in range(1, 5))


def test_pretraining_objective_is_separable_per_expert():
    positions, vocabulary, cell_obs, T_cell, maps, counts = setup(4, 5)
    m = ss.SensoryModel(vocabulary, 4, 0, counts)
    x, a, _ = walk(T_cell, cell_obs, 40, seed=6)
    X = torch.as_tensor(x)[None]; A = torch.as_tensor(a)[None]
    for e in range(4):
        m.zero_grad()
        m.expert_nll(X, A, experts=[e]).backward()
        for k, layer in enumerate(m.experts):
            g = layer.W.grad
            assert (g is not None and float(g.abs().sum()) > 0) if k == e else (g is None or float(g.abs().sum()) == 0)
    # L_layer1 = sum_e L_e, and equals the unrestricted product NLL (nats per transition)
    total = float(m.expert_nll(X, A))
    parts = sum(float(m.expert_nll(X, A, experts=[e])) for e in range(4))
    assert total == pytest.approx(parts, rel=1e-12)
    f = m.expert_filter(x, a)
    assert total == pytest.approx(-f["unrestricted_log_p"].mean(), rel=1e-10)
