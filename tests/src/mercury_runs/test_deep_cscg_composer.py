"""Synthetic validation of the CSCG composer (continuous-evidence and pair-product second layers)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.mercury_runs.algorithms.cscg import deep_cscg as dc
from src.mercury_runs.algorithms.cscg import deep_cscg_composer as cp
from src.mercury_runs.algorithms.cscg import deep_cscg_jepa as dj
from src.mercury_runs.algorithms.cscg.torch_gradient import NEG_INF

N_OBS, A = 3, 2
CLONES = (2, 3, 2)
GT = (3, 4, 2)


def model(kind="gaussian_obs", protos=(2, 2, 1), seed=0, sigma2=0.5):
    kw = dict(sigma2=sigma2)
    if kind == "gaussian_obs":
        kw.update(clone_counts=list(GT), proto_counts=list(protos))
    elif kind == "gaussian_free":
        kw.update(n_protos=5, n_clones=9)
    return cp.ComposerModel(N_OBS, A, seed, list(CLONES), kind, **kw)


def expert_beliefs(m, x, seed=0, sharp=2.):
    rng = np.random.default_rng(seed)
    return [torch.log_softmax(torch.as_tensor(rng.normal(size=(len(x), e.n_states)) * sharp) + e.obs_mask[x], -1)
            for e in m.experts]


def test_gaussian_evidence_and_prototype_sharing():
    m = model(); comp = m.composer; params = comp.params()
    x = torch.tensor([0, 1, 2, 1])
    lb = expert_beliefs(m, x)
    h = torch.cat([b.exp() for b in lb], -1).numpy(); mu = params["mu"].detach().numpy()
    expected = -((h[:, None] - mu[None]) ** 2).sum(-1) / (2 * comp.sigma2)
    got = comp.log_proto_evidence(*lb, params["mu"]).detach().numpy()
    np.testing.assert_allclose(got, expected, atol=1e-12)
    ev = comp.log_evidence(*lb, params).detach().numpy()
    cp_ = comp.clone_proto.numpy()
    for k in range(comp.K):                                    # clones sharing a prototype share its evidence
        np.testing.assert_allclose(ev[:, k], got[:, cp_[k]])
    assert len(np.unique(cp_)) == comp.P and comp.P < comp.K
    # each prototype block is a probability vector on the admissible clones of its class
    np.testing.assert_allclose(mu[:, :comp.n1].sum(1), 1.); np.testing.assert_allclose(mu[:, comp.n1:].sum(1), 1.)
    po = comp.proto_obs.numpy(); o1 = comp.obs1.numpy()
    assert np.all(mu[:, :comp.n1][po[:, None] != o1[None]] < 1e-12)


def test_evidence_is_constrained_affine_in_h():
    m = model(); comp = m.composer; params = comp.params()
    x = torch.tensor([1, 1]); lb = expert_beliefs(m, x, seed=1)
    h = torch.cat([b.exp() for b in lb], -1); mu = params["mu"]
    lhs = comp.log_proto_evidence(*lb, mu)
    rhs = (h @ mu.T) / comp.sigma2 - (mu ** 2).sum(-1) / (2 * comp.sigma2) - (h ** 2).sum(-1, keepdim=True) / (2 * comp.sigma2)
    torch.testing.assert_close(lhs, rhs)


@pytest.mark.parametrize("kind", cp.KINDS)
def test_composer_beliefs_normalised_and_masked(kind):
    m = model(kind); comp = m.composer; params = comp.params()
    x = torch.tensor([0, 1, 2]); lb = expert_beliefs(m, x, seed=2)
    lc = comp.init(*lb, x, params)
    for t in range(3):
        b = lc.exp()
        torch.testing.assert_close(b.sum(-1), torch.ones(3, dtype=torch.float64))
        if kind != "gaussian_free":
            assert float(b[comp.clone_obs[None] != x[:, None]].abs().max()) == 0.
        lc = comp.update(comp.predict(lc, torch.tensor([0, 1, 0]), params["log_T"]), *lb, x, params)


def test_reduction_to_conventional_cscg_when_evidence_is_uninformative():
    """Identical prototypes within each class: the composer filter is exactly a CSCG with deterministic
    emissions on the raw observations (a monolithic Layer with the same transition tensor)."""
    m = model(protos=(2, 2, 1)); comp = m.composer
    with torch.no_grad():
        comp.theta.zero_()                                     # all prototypes of a class equal (uniform blocks)
    mono = dc.DeepCSCG("monolithic", N_OBS, A, 0, mono_clones=list(GT))
    with torch.no_grad():
        mono.output.W.copy_(comp.W)
    rng = np.random.default_rng(3)
    x = rng.integers(N_OBS, size=25); a = rng.integers(A, size=24)
    r = cp.composer_walk(m, x, a)
    ref = dc.filter_walk(mono, x, a)
    np.testing.assert_allclose(r["filtered"], ref["top_beliefs"], atol=1e-12)
    np.testing.assert_allclose(r["log_p"], ref["log_p"], atol=1e-12)


def window(m, seed=4, B=3, T=12):
    rng = np.random.default_rng(seed)
    X = torch.as_tensor(rng.integers(N_OBS, size=(B, T))); Aa = torch.as_tensor(rng.integers(A, size=(B, T - 1)))
    return X, Aa


@pytest.mark.parametrize("kind", cp.KINDS)
def test_end_to_end_gradients_reach_every_component(kind):
    m = model(kind); X, Aa = window(m)
    teacher = dict(experts=[e.log_T().exp().detach().clone() for e in m.experts], composer=m.composer.ema_state())
    lf = dj.init_beliefs(m.experts_model, X[:, 0])
    tp = cp.Composer.as_params(teacher["composer"])
    t_state = dict(experts=[l.detach() for l in lf], composer=m.composer.init(*[l.detach() for l in lf], X[:, 0], tp))
    lc = m.composer.init(*lf, X[:, 0], m.composer.params())
    with torch.no_grad():                                      # move the student away from the teacher
        for p in m.parameters():
            p.add_(0.3 * torch.randn_like(p))
    loss, *_ = cp.window_loss(m, lf, lc, teacher, t_state, X, Aa, 0, 6, 5)
    loss.backward()
    for g, ps in m.parameter_groups().items():
        assert all(p.grad is not None and float(p.grad.abs().max()) > 0 for p in ps), g


def coupling(m, seed=5):
    comp = m.composer; params = comp.params()
    X, Aa = window(m, seed, B=4, T=8)
    H = [torch.stack([lb for lb in expert_beliefs(m, X[:, u], seed=10 + u)], 0) for u in range(X.shape[1])]
    H1 = torch.stack([h[0] for h in H], 1); H2 = torch.stack([h[1] for h in H], 1)
    rng = np.random.default_rng(seed)
    log_q = torch.stack([torch.log_softmax(torch.as_tensor(rng.normal(size=(4, comp.K))) + comp.obs_mask[X[:, t + 1]], -1)
                         for t in range(Aa.shape[1])])
    lc0 = comp.init(H1[:, 0], H2[:, 0], X[:, 0], params)
    return cp.contextual_dependence(comp, params, H1, H2, X, Aa, log_q, lc0, m.experts[1].clone_obs)


def test_contextual_coupling_beyond_observation_identity():
    value, norm = coupling(model(protos=(2, 2, 1)))
    assert norm > 0 and value > 1e-3                          # multiple prototypes: genuine contextual coupling
    value, norm = coupling(model("pair_product"))
    assert norm > 0 and value > 1e-3
    value, norm = coupling(model("gaussian_free"))
    assert norm > 0 and value > 1e-3
    value, norm = coupling(model(protos=(1, 1, 1)))           # one prototype per class: experts get no gradient
    assert norm < 1e-12


def test_decomposition_raw_anchored():
    m = model(); comp = m.composer
    rng = np.random.default_rng(6)
    x = torch.as_tensor(rng.integers(N_OBS, size=5))
    lp = torch.log_softmax(torch.as_tensor(rng.normal(size=(5, comp.K))), -1)
    lq = torch.log_softmax(torch.as_tensor(rng.normal(size=(5, comp.K))) + comp.obs_mask[x], -1)
    t = cp.composer_terms(comp, lp, lq, x)
    torch.testing.assert_close(t["loss"], t["latent_kl"] + t["nll_composer"])
    assert torch.all(t["latent_kl"] >= -1e-12)
    assert "nll_composer" not in cp.composer_terms(model("gaussian_free").composer, lp[:, :9], lp[:, :9].exp().log(), x)


def test_no_target_leakage():
    """The student prediction of the composer state at t+1 is unchanged when x_{t+1} (and therefore every
    lower-layer belief inferred from it) changes."""
    m = model(); comp = m.composer; params = comp.params()
    X, Aa = window(m, seed=7, B=2, T=8)

    def preds(XX):
        lf = dj.init_beliefs(m.experts_model, XX[:, 0]); lc = comp.init(*lf, XX[:, 0], params); out = []
        for t in range(7):
            nf = [dj.filter_step(e, l, Aa[:, t], XX[:, t + 1], e.log_T())[1] for e, l in zip(m.experts, lf)]
            lp = comp.predict(lc, Aa[:, t], params["log_T"]); out.append(lp)
            lc = comp.update(lp, *nf, XX[:, t + 1], params); lf = nf
        return out
    base = preds(X); X2 = X.clone(); X2[:, 5] = (X2[:, 5] + 1) % N_OBS
    changed = preds(X2)
    for t in range(5):                                         # predictions for x_1..x_5 never see x_5
        torch.testing.assert_close(base[t], changed[t])
    assert not torch.allclose(base[5], changed[5])             # the prediction after incorporating x_5 does


@pytest.mark.parametrize("kind", cp.KINDS)
def test_training_runs_and_teacher_ema(kind):
    rng = np.random.default_rng(8)
    x = rng.integers(N_OBS, size=200); a = rng.integers(A, size=199)
    m = model(kind)
    before = m.composer.ema_state()
    history, teacher = cp.train_composer(m, x, a, dj.JepaConfig(window=10, segment_length=100, epochs=6, learning_rate=0.05,
                                                                teacher_half_life=5., teacher_lookahead=5))
    assert all(np.isfinite(h["train_loss"]) for h in history)
    for key, v in before.items():                              # the teacher tracks every composer parameter
        assert np.abs(teacher["composer"][key] - v.numpy()).max() > 1e-4
        if key == "mu":
            np.testing.assert_allclose(teacher["composer"]["mu"][:, :m.composer.n1].sum(1), 1., atol=1e-12)
    np.testing.assert_allclose(teacher["composer"]["log_T"].sum(-1), 1., atol=1e-12)


def test_ema_is_exact_average():
    m = model()
    s0 = m.composer.ema_state()
    with torch.no_grad():
        m.composer.theta.add_(1.)
        m.composer.W.add_(torch.randn_like(m.composer.W))
    s1 = m.composer.ema_state(); tau = 0.9
    mixed = {k: tau * s0[k] + (1 - tau) * s1[k] for k in s0}
    torch.testing.assert_close(mixed["log_T"].sum(-1), torch.ones_like(mixed["log_T"].sum(-1)))
    p = cp.Composer.as_params(mixed)
    torch.testing.assert_close(p["log_T"].exp(), mixed["log_T"])


def test_full_stack_open_loop_normalised():
    m = model(); rng = np.random.default_rng(9)
    x = rng.integers(N_OBS, size=30); a = rng.integers(A, size=29)
    r = cp.composer_walk(m, x, a)
    b = cp.full_stack_open_loop(m, r["filtered"][:5], r["expert_filtered"][0][:5], r["expert_filtered"][1][:5],
                                rng.integers(A, size=(5, 4)))
    np.testing.assert_allclose(b.sum(1), 1., atol=1e-12)


@pytest.mark.parametrize("kind", cp.KINDS)
def test_gradient_step_reduces_window_loss(kind):
    m = model(kind); X, Aa = window(m, seed=11)
    teacher = dict(experts=[e.log_T().exp().detach().clone() for e in m.experts], composer=m.composer.ema_state())
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.5 * torch.randn_like(p, generator=torch.Generator().manual_seed(1)))

    def loss():
        lf = dj.init_beliefs(m.experts_model, X[:, 0])
        tp = cp.Composer.as_params(teacher["composer"])
        ts = dict(experts=[l.detach() for l in lf], composer=m.composer.init(*[l.detach() for l in lf], X[:, 0], tp))
        lc = m.composer.init(*lf, X[:, 0], m.composer.params())
        return cp.window_loss(m, lf, lc, teacher, ts, X, Aa, 0, 8, 3)[0]
    l0 = loss(); l0.backward()
    with torch.no_grad():
        for p in m.parameters():
            p.sub_(1e-2 * p.grad)
    assert float(loss()) < float(l0)
