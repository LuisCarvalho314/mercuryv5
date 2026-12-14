"""Phase 12: underallocated continuous composer over factorised row / column experts (synthetic validation)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src.mercury_runs.algorithms.cscg import deep_cscg_composer as cp
from src.mercury_runs.algorithms.cscg import deep_cscg_dynamics as dd
from src.mercury_runs.algorithms.cscg import deep_cscg_factor as fc
from src.mercury_runs.algorithms.cscg import deep_cscg_jepa as dj

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import run_deep_cscg_factor_experiment as fx  # noqa: E402

DISPLACEMENTS = np.array([(-1, 0), (0, 1), (1, 0), (0, -1)])        # N, E, S, W
PROTOTYPES = {9: [1] * 9, 16: [1, 1, 2, 1, 2, 1, 2, 2, 2], 23: [1, 1, 2, 1, 2, 1, 2, 2, 5],
              30: [1, 1, 2, 1, 2, 1, 2, 2, 7], 40: [1, 1, 3, 1, 2, 1, 3, 2, 9]}


def level23_like():
    """5 x 8 open room: the level-23 observation structure (9 wall-pattern classes)."""
    positions = np.array([(r, c) for r in range(1, 6) for c in range(1, 9)])
    raw = np.array([[int(r > 1), int(c < 8), int(r < 5), int(c > 1)] for r, c in positions])
    vocabulary, cell_obs = np.unique(raw, axis=0, return_inverse=True)
    return positions, vocabulary, cell_obs.ravel(), dd.cell_transitions(positions, DISPLACEMENTS)


def model(K, seed=0, **kw):
    positions, vocabulary, cell_obs, T_cell = level23_like()
    counts = fc.channel_clone_counts(positions, cell_obs, fc.channel_maps(vocabulary))
    capacity = dict(gt_clones=np.bincount(cell_obs, minlength=len(vocabulary)).tolist(), composer_clones=fx.ALLOCATIONS[K])
    m = fc.FactorComposerModel(vocabulary, 4, seed, counts, "gaussian_obs", **fx.composer_kwargs(capacity, "gaussian_obs"), **kw)
    return m, positions, vocabulary, cell_obs, T_cell, counts, capacity


def walk(T_cell, cell_obs, steps, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.integers(T_cell.shape[1]); pos = [s]; acts = []
    for _ in range(steps):
        a = rng.integers(4); s = int(T_cell[a, s].argmax()); acts.append(a); pos.append(s)
    pos = np.asarray(pos)
    return cell_obs[pos], np.asarray(acts), pos


def test_allocations_follow_vocabulary_order_and_symmetry():
    positions, vocabulary, cell_obs, _ = level23_like()
    assert np.bincount(cell_obs).tolist() == fx.ALLOCATIONS[40]                   # K = 40 is the ground truth
    for K, alloc in fx.ALLOCATIONS.items():
        assert sum(alloc) == K and min(alloc) >= 1
        assert fx.prototype_allocation(alloc) == PROTOTYPES[K]
    # opposing boundaries (N edge <-> S edge, E edge <-> W edge) receive equal clones in every allocation
    row, col = fc.channel_maps(vocabulary)
    edge = lambda r, c: int(np.flatnonzero((row == r) & (col == c))[0])           # noqa: E731
    for alloc in fx.ALLOCATIONS.values():
        assert alloc[edge(0, 1)] == alloc[edge(2, 1)] and alloc[edge(1, 0)] == alloc[edge(1, 2)]
    # the 40-clone composer reproduces the Phase 10 allocation exactly (P_o = ceil(K_o / 2) there)
    gt = np.asarray(fx.ALLOCATIONS[40])
    assert fx.prototype_allocation(gt) == np.ceil(gt / 2).astype(int).tolist()
    assert fx.composer_kwargs(dict(gt_clones=gt.tolist()), "gaussian_obs") == fx.composer_kwargs(
        dict(gt_clones=gt.tolist(), composer_clones=fx.ALLOCATIONS[40]), "gaussian_obs")


@pytest.mark.parametrize("K", sorted(fx.ALLOCATIONS))
def test_composer_construction_and_prototype_assignment(K):
    m = model(K)[0]; comp = m.composer
    alloc, protos = fx.ALLOCATIONS[K], PROTOTYPES[K]
    assert comp.K == K and comp.P == sum(protos)
    co, po, cpm = comp.clone_obs.numpy(), comp.proto_obs.numpy(), comp.clone_proto.numpy()
    assert np.bincount(co).tolist() == alloc and np.bincount(po).tolist() == protos
    assert (po[cpm] == co).all()                                                  # clones use their own class's prototypes
    for o, k in enumerate(alloc):
        used = np.unique(cpm[co == o])
        assert len(used) == min(k, protos[o])                                    # round robin covers every prototype
        assert k == 1 or len(used) >= 2                                          # multi-clone classes keep >= 2 prototypes
    # raw-observation anchoring: the mask admits exactly the class's clones
    mask = comp.obs_mask.numpy() == 0
    np.testing.assert_array_equal(mask, co[None] == np.arange(9)[:, None])


def test_composer_initialisation_shared_across_paired_expert_configurations():
    for K in (16, 30):
        Ws = [model(K, fixed_experts=f, expert_logits=None)[0].composer.W.detach().numpy() for f in (False, True)]
        np.testing.assert_array_equal(*Ws)
        thetas = [model(K, fixed_experts=f)[0].composer.theta.detach().numpy() for f in (False, True)]
        np.testing.assert_array_equal(*thetas)


def nll_with_expert_grads(m, x, a):
    X = torch.as_tensor(x[None]); A = torch.as_tensor(a[None])
    lf = m.init_expert_beliefs(X[:, 0])
    lc = m.composer.init(lf[0], lf[1], X[:, 0], m.composer.params())
    m.zero_grad()
    loss = cp.nll_window_loss(m, lf, lc, X, A, 0, A.shape[1])[0]
    loss.backward()
    return float(loss), [e.W.grad.clone() for e in m.experts], m.composer.theta.grad.clone()


def test_nine_clone_composer_cancels_evidence_and_gives_experts_no_gradient():
    m, _, _, cell_obs, T_cell, _, _ = model(9, seed=3)
    x, a, _ = walk(T_cell, cell_obs, 60, seed=1)
    comp, params = m.composer, m.composer.params()
    rng = np.random.default_rng(0)
    for _ in range(5):                                                           # any expert beliefs, any prior
        lb = [torch.log_softmax(torch.as_tensor(rng.normal(size=(4, e.n_states)) * 3), -1) for e in m.experts]
        lp = torch.log_softmax(torch.as_tensor(rng.normal(size=(4, 9))), -1)
        xs = torch.as_tensor(rng.integers(9, size=4))
        post = comp.update(lp, lb[0], lb[1], xs, params).exp().detach().numpy()
        np.testing.assert_allclose(post, np.eye(9)[xs.numpy()], atol=1e-12)    # one-hot on the observation's clone
    _, g, g_theta = nll_with_expert_grads(m, x, a)
    assert all(float(gk.abs().max()) == 0. for gk in g) and float(g_theta.abs().max()) == 0.
    assert cp.evidence_diagnostics(m, [dict(x=x, a=a)]) == {}                   # no multi-clone class to diagnose


@pytest.mark.parametrize("K", (16, 23, 30))
def test_intermediate_capacities_propagate_gradients_to_experts(K):
    m, _, _, cell_obs, T_cell, _, _ = model(K, seed=2)
    x, a, _ = walk(T_cell, cell_obs, 60, seed=4)
    loss, g, g_theta = nll_with_expert_grads(m, x, a)
    assert np.isfinite(loss)
    assert all(float(gk.norm()) > 1e-8 for gk in g) and float(g_theta.norm()) > 1e-8
    dep, norm = cp.trained_dependence(m, [dict(x=x, a=a)], steps=40, objective="nll")
    assert norm > 0 and dep > 1e-6                                               # within-class redistribution matters


@pytest.mark.parametrize("K", sorted(fx.ALLOCATIONS))
def test_parameter_counting(K):
    m, *_, counts, capacity = model(K)
    c = m.parameter_counts()
    n1, n2 = sum(counts[0]), sum(counts[1])
    assert (n1, n2) == (5, 8)
    assert c["expert1"] == 4 * n1 ** 2 and c["expert2"] == 4 * n2 ** 2 and c["composer_transition"] == 4 * K ** 2
    # each prototype is a pair of probability vectors over its class's compatible row / column clones
    protos = m.composer.proto_obs.numpy()
    compat = [(e.obs_mask == 0).numpy() for e in m.experts]
    assert c["composer_emission"] == int(sum(compat[0][o].sum() + compat[1][o].sum() for o in protos))
    assert c["total"] == c["expert1"] + c["expert2"] + c["composer_transition"] + c["composer_emission"]
    assert c["trainable"] == c["total"] and c["frozen"] == 0
    m.set_frozen(True)
    c = m.parameter_counts()
    assert c["frozen"] == c["expert1"] + c["expert2"] and c["trainable"] == c["total"] - c["frozen"]
    # dense transition entries per action: 5^2 + 8^2 + K^2
    assert (c["expert1"] + c["expert2"] + c["composer_transition"]) // 4 == 25 + 64 + K ** 2


@pytest.mark.parametrize("K", sorted(fx.ALLOCATIONS))
def test_matched_monolith_is_within_budget(K):
    _, _, vocabulary, _, _, counts, capacity = model(K)
    clones, target = fx.matched_mono_clones(vocabulary, counts, capacity)
    assert all(c >= k for c, k in zip(clones, fx.ALLOCATIONS[K]))               # grown from the composer allocation
    assert 4 * sum(clones) ** 2 <= target < 4 * (sum(clones) + 1) ** 2


def test_causal_filtering_and_open_loop_use_no_future_observations():
    m, _, _, cell_obs, T_cell, _, _ = model(16, seed=1)
    x, a, _ = walk(T_cell, cell_obs, 40, seed=2)
    full = cp.composer_walk(m, x, a)
    for t in (5, 20):                                                             # filtered belief at t ignores x_{>t}
        cut = cp.composer_walk(m, x[:t + 1], a[:t])
        np.testing.assert_allclose(cut["filtered"][-1], full["filtered"][t], atol=1e-12)
        np.testing.assert_allclose(cut["log_p"], full["log_p"][:t], atol=1e-12)
    t, h = 10, 4
    bc = full["filtered"][t][None]; b1 = full["expert_filtered"][0][t][None]; b2 = full["expert_filtered"][1][t][None]
    acts = a[t:t + h][None]
    out = cp.full_stack_open_loop(m, bc, b1, b2, acts)
    np.testing.assert_allclose(out.sum(-1), 1., atol=1e-12)
    # depends only on beliefs at t and actions: re-running on a walk that diverges after t gives the same result
    x2 = x.copy(); x2[t + 1:] = (x2[t + 1:] + 1) % 9
    alt = cp.composer_walk(m, x2, a)
    np.testing.assert_allclose(alt["filtered"][t], bc[0], atol=1e-12)


def test_distributed_beliefs_and_calibration_decoder():
    rng = np.random.default_rng(0)
    b = [rng.dirichlet(np.ones(n), size=7) for n in (5, 8, 16)]
    d = fc.distributed_beliefs(*b)
    assert d.shape == (7, 5 * 8 * 16)
    np.testing.assert_allclose(d.sum(1), 1., atol=1e-12)
    np.testing.assert_allclose(d.reshape(7, 5, 8, 16).sum((2, 3)), b[0], atol=1e-12)
    np.testing.assert_allclose(d.reshape(7, 5, 8, 16).sum((1, 2)), b[2], atol=1e-12)
    # decoder: hard calibration states map to their cells; unseen states decode to nothing
    cal = np.eye(4)[[0, 1, 1, 2]]; pos = np.array([3, 0, 0, 2])
    D = fc.fit_decoder(cal, pos, 5)
    np.testing.assert_allclose(D[:3].argmax(1), [3, 0, 2])
    assert D[3].sum() == 0 and np.allclose(D[:3].sum(1), 1.)


@pytest.mark.parametrize("K", (9, 16))
def test_short_training_is_finite_and_monitored(K):
    m, _, _, cell_obs, T_cell, _, _ = model(K, seed=5)
    x, a, _ = walk(T_cell, cell_obs, 199, seed=6)
    walks = [walk(T_cell, cell_obs, 100, seed=s)[:2] for s in (7, 8)]
    config = dj.JepaConfig(window=20, segment_length=100, epochs=2, learning_rate=0.01)
    hist, _ = cp.train_composer(m, x, a, config, objective="nll", snapshot_every=1, callback=fx.monitor(m, walks, 1))
    assert all(np.isfinite(h["train_nll_bits"]) for h in hist)
    assert "monitor_contextual_dependence" in hist[-1]
    if K == 9:
        assert hist[-1]["monitor_contextual_dependence"] == 0. and hist[-1]["grad_expert1"] == 0.
    else:
        assert hist[-1]["monitor_contextual_dependence"] > 0 and "monitor_evidence_shift_tv" in hist[-1]
    assert isinstance(fx.initial_emission(m, walks), dict)


def test_prototype_rule_full_and_full_observation_arms():
    for K, alloc in fx.ALLOCATIONS.items():
        assert fx.prototype_allocation(alloc, "full") == alloc
    with pytest.raises(ValueError):
        fx.prototype_allocation([1, 2], "other")
    m = model(23)[0]
    positions, vocabulary, cell_obs, _ = level23_like()
    counts = fc.channel_clone_counts(positions, cell_obs, fc.channel_maps(vocabulary))
    cap = dict(gt_clones=fx.ALLOCATIONS[40], composer_clones=fx.ALLOCATIONS[23], prototype_rule="full")
    full = fc.FactorComposerModel(vocabulary, 4, 0, counts, "gaussian_obs", **fx.composer_kwargs(cap, "gaussian_obs"))
    assert full.composer.P == 23 and m.composer.P == 17
    np.testing.assert_array_equal(full.composer.W.detach().numpy(), m.composer.W.detach().numpy())   # same transitions
    import run_deep_cscg_composer_experiment as ce
    for K in (16, 23, 30):
        kind, kw = ce.composer_kwargs(f"nll_ccomp_k{K}_fixed", dict(gt_clones=fx.ALLOCATIONS[40]))
        assert kind == "gaussian_obs" and kw["clone_counts"] == fx.ALLOCATIONS[K]
        assert kw["proto_counts"] == PROTOTYPES[K]
