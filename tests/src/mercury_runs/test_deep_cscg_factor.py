"""Synthetic validation of factorised row / column experts and their composer."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.mercury_runs.algorithms.cscg import deep_cscg_composer as cp
from src.mercury_runs.algorithms.cscg import deep_cscg_dynamics as dd
from src.mercury_runs.algorithms.cscg import deep_cscg_factor as fc
from src.mercury_runs.algorithms.cscg import deep_cscg_jepa as dj
from src.mercury_runs.algorithms.cscg.deep_cscg import Layer
from src.mercury_runs.algorithms.cscg.torch_gradient import NEG_INF

DISPLACEMENTS = np.array([(-1, 0), (0, 1), (1, 0), (0, -1)])        # N, E, S, W


def rectangle(nr, nc):
    positions = np.array([(r, c) for r in range(1, nr + 1) for c in range(1, nc + 1)])
    raw = np.array([[int(r > 1), int(c < nc), int(r < nr), int(c > 1)] for r, c in positions])
    vocabulary, cell_obs = np.unique(raw, axis=0, return_inverse=True)
    T_cell = dd.cell_transitions(positions, DISPLACEMENTS)
    return positions, vocabulary, cell_obs.ravel(), T_cell


def model(kind="gaussian_obs", nr=4, nc=5, seed=0, **kw):
    positions, vocabulary, cell_obs, T_cell = rectangle(nr, nc)
    chan = fc.channel_maps(vocabulary)
    counts = fc.channel_clone_counts(positions, cell_obs, chan)
    gt = np.bincount(cell_obs, minlength=len(vocabulary))
    m = fc.FactorComposerModel(vocabulary, 4, seed, counts, kind, clone_counts=gt.tolist(),
                               proto_counts=np.ceil(gt / 2).astype(int).tolist(), sigma2=0.5, **kw)
    return m, positions, vocabulary, cell_obs, T_cell


def walk(T_cell, cell_obs, steps, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.integers(T_cell.shape[1]); pos = [s]; acts = []
    for _ in range(steps):
        a = rng.integers(4); s = int(T_cell[a, s].argmax()); acts.append(a); pos.append(s)
    pos = np.asarray(pos)
    return cell_obs[pos], np.asarray(acts), pos


def test_channel_maps_and_counts():
    positions, vocabulary, cell_obs, _ = rectangle(5, 8)
    row, col = fc.channel_maps(vocabulary)
    r_cell, c_cell = row[cell_obs], col[cell_obs]
    expected_r = np.where(positions[:, 0] == 1, 0, np.where(positions[:, 0] == 5, 2, 1))
    expected_c = np.where(positions[:, 1] == 1, 0, np.where(positions[:, 1] == 8, 2, 1))
    np.testing.assert_array_equal(r_cell, expected_r); np.testing.assert_array_equal(c_cell, expected_c)
    assert len(vocabulary) == 9 and len(set(zip(row, col))) == 9      # x <-> (r(x), c(x))
    assert fc.channel_clone_counts(positions, cell_obs, (row, col)) == [[1, 3, 1], [1, 6, 1]]


def test_oracle_kronecker_is_exact_cell_dynamics():
    positions, vocabulary, cell_obs, T_cell = rectangle(5, 8)
    Tr, Tc = fc.oracle_tensors(T_cell, positions)
    assert Tr.shape == (4, 5, 5) and Tc.shape == (4, 8, 8)
    # cells are row-major, so cell (r, c) = kron index r * 8 + c
    np.testing.assert_allclose(dd.kron_tensor(Tr, Tc), T_cell, atol=1e-12)
    for a, (dr, dc_) in enumerate(DISPLACEMENTS):                   # orthogonal actions are self-transitions
        if dr == 0:
            np.testing.assert_allclose(Tr[a], np.eye(5))
        if dc_ == 0:
            np.testing.assert_allclose(Tc[a], np.eye(8))


def test_joint_readout_is_normalised_and_equals_kronecker_marginal():
    m, positions, vocabulary, cell_obs, T_cell = model(nr=5, nc=8)
    rng = np.random.default_rng(1)
    lb = [torch.log_softmax(torch.as_tensor(rng.normal(size=(6, e.n_states))), -1) for e in m.experts]
    lp = fc.joint_obs_log_prob(list(m.experts), lb)
    np.testing.assert_allclose(lp.exp().sum(-1).numpy(), 1., atol=1e-12)
    joint = (lb[0].exp()[:, :, None] * lb[1].exp()[:, None, :]).reshape(6, -1)      # over (row clone, col clone)
    co = [e.clone_obs.numpy() for e in m.experts]
    row, col = fc.channel_maps(vocabulary)
    for x in range(len(vocabulary)):
        keep = (co[0][:, None] == row[x]) & (co[1][None] == col[x])
        np.testing.assert_allclose(lp[:, x].exp().numpy(), joint[:, keep.ravel()].sum(-1).numpy(), atol=1e-12)


def test_oracle_factor_filtering_equals_exact_cell_filtering():
    m, positions, vocabulary, cell_obs, T_cell = model(nr=5, nc=8)
    Tr, Tc = fc.oracle_tensors(T_cell, positions)
    with torch.no_grad():
        for e, T in zip(m.experts, (Tr, Tc)):
            e.W.copy_(torch.log(torch.as_tensor(T)).clamp_min(NEG_INF))
    x, a, pos = walk(T_cell, cell_obs, 60, seed=2)
    f = m.expert_filter(x, a)
    b = np.full(len(positions), 1. / len(positions)) * (cell_obs == x[0]); b /= b.sum()
    for t in range(len(a) + 1):                                   # exact cell-level Bayes filter
        if t > 0:
            b = (b @ T_cell[a[t - 1]]) * (cell_obs == x[t]); b /= b.sum()
        np.testing.assert_allclose(np.kron(f["expert_beliefs"][0][t], f["expert_beliefs"][1][t]), b, atol=1e-10)
    # observations only: the belief at t does not depend on x_{t+1}
    x2 = x.copy(); x2[31:] = x[30]
    f2 = m.expert_filter(x2, a)
    for k in range(2):
        np.testing.assert_allclose(f["expert_beliefs"][k][:31], f2["expert_beliefs"][k][:31])


@pytest.mark.parametrize("kind", ["gaussian_obs", "gaussian_obs_prod"])
def test_factor_composer_gradients_and_freezing(kind):
    m, positions, vocabulary, cell_obs, T_cell = model(kind, nr=4, nc=5)
    x, a, _ = walk(T_cell, cell_obs, 30, seed=3)
    X = torch.as_tensor(np.stack([x, np.roll(x, 0)])); A = torch.as_tensor(np.stack([a, a]))
    def loss():
        lf = m.init_expert_beliefs(X[:, 0]); lc = m.composer.init(lf[0], lf[1], X[:, 0], m.composer.params())
        return cp.nll_window_loss(m, lf, lc, X, A, 0, 20)[0]
    loss().backward()
    for g, ps in m.parameter_groups().items():
        assert float(sum((p.grad ** 2).sum() for p in ps)) > 1e-14, g
    m.zero_grad(); m.set_frozen(True)
    assert "expert1" not in m.parameter_groups()
    loss().backward()
    assert all(e.W.grad is None for e in m.experts) and m.composer.W.grad is not None
    c = m.parameter_counts()
    assert c["frozen"] == c["expert1"] + c["expert2"] and c["trainable"] == c["total"] - c["frozen"]


def test_product_input_covers_every_cell_pair():
    m, positions, vocabulary, cell_obs, T_cell = model("gaussian_obs_prod", nr=5, nc=8)
    comp = m.composer
    assert len(comp.pairs) == 40                                  # 5 x 8: every (row, col) clone pair is a cell
    rng = np.random.default_rng(4)
    x = torch.as_tensor(rng.integers(len(vocabulary), size=5))
    lb = [Layer.normalise(torch.as_tensor(rng.normal(size=(5, e.n_states))) + e.obs_mask[x]) for e in m.experts]
    h = comp.features(*lb)
    full = lb[0].exp()[:, :, None] * lb[1].exp()[:, None, :]
    np.testing.assert_allclose(h.sum(-1).detach().numpy(), 1., atol=1e-12)
    np.testing.assert_allclose(h.detach().numpy(), full[:, comp.pairs[:, 0], comp.pairs[:, 1]].detach().numpy())
    # prototypes live on the pairs of their own raw class
    pair_obs = np.array([[x for x in range(len(vocabulary)) if (m.experts[0].obs_mask[x, i] == 0) and (m.experts[1].obs_mask[x, j] == 0)][0]
                         for i, j in comp.pairs.numpy()])
    mu = comp.mu().detach().numpy()
    assert np.all(mu[comp.proto_obs.numpy()[:, None] != pair_obs[None]] < 1e-12)


def test_concat_prototypes_on_channel_compatible_clones():
    m, *_ = model("gaussian_obs", nr=5, nc=8)
    comp = m.composer; mu = comp.mu().detach().numpy(); n1 = comp.n1
    for p, o in enumerate(comp.proto_obs.numpy()):
        for k, (sl, e) in enumerate(((slice(0, n1), m.experts[0]), (slice(n1, None), m.experts[1]))):
            allowed = (e.obs_mask[o] == 0).numpy()
            assert np.all(mu[p, sl][~allowed] < 1e-12) and abs(mu[p, sl].sum() - 1) < 1e-12


def test_training_with_unfreezing_and_alignment():
    m, positions, vocabulary, cell_obs, T_cell = model("gaussian_obs", nr=4, nc=5)
    x, a, _ = walk(T_cell, cell_obs, 199, seed=5)
    m.set_frozen(True)
    W0 = [e.W.detach().clone() for e in m.experts]
    hist, teacher = cp.train_composer(m, x, a, dj.JepaConfig(window=10, segment_length=100, epochs=4, learning_rate=0.05),
                                      objective="nll", unfreeze_epoch=2, snapshot_every=1, alignment=True)
    assert teacher is None
    np.testing.assert_allclose(np.asarray(hist[1]["expert_T"][0]), torch.softmax(W0[0], -1).numpy())   # frozen
    assert not hist[1]["experts_trainable"] and hist[2]["experts_trainable"] and "unfrozen_at_step" in hist[2]
    assert np.abs(np.asarray(hist[-1]["expert_T"][0]) - torch.softmax(W0[0], -1).numpy()).max() > 1e-4
    assert -1 <= hist[-1]["alignment_expert1"] <= 1 and "alignment_expert1" not in hist[0]


def test_observation_only_factor_composer():
    m, positions, vocabulary, cell_obs, T_cell = model("gaussian_obs_prod", nr=4, nc=5, fixed_experts=True)
    x, a, _ = walk(T_cell, cell_obs, 30, seed=6)
    r = cp.composer_walk(m, x, a)
    for k, e in enumerate(m.experts):
        ref = cp.observation_only(e, torch.as_tensor(x)).exp().numpy()
        np.testing.assert_allclose(r["expert_filtered"][k], ref, atol=1e-12)
