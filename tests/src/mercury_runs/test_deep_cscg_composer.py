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
    if kind in ("gaussian_obs", "gaussian_obs_prod"):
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
            mu_t = teacher["composer"]["mu"]; n1 = m.composer.n1
            np.testing.assert_allclose(mu_t.sum(1) if kind == "gaussian_obs_prod" else mu_t[:, :n1].sum(1), 1., atol=1e-12)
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


# --------------------------------------------------------------------------- observation-NLL objective
def nll_loss(m, X, Aa, w1=None):
    log_f = dj.init_beliefs(m.experts_model, X[:, 0])
    log_c = m.composer.init(log_f[0], log_f[1], X[:, 0], m.composer.params())
    return cp.nll_window_loss(m, log_f, log_c, X, Aa, 0, w1 or Aa.shape[1])[0]


def predictive(m, x, a):
    """Composer raw-observation predictive at every step of one sequence: [T-1, n_obs]."""
    X = torch.as_tensor(x)[None]; Aa = torch.as_tensor(a)[None]; comp = m.composer; params = comp.params()
    log_f = dj.init_beliefs(m.experts_model, X[:, 0]); log_c = comp.init(log_f[0], log_f[1], X[:, 0], params)
    logs_T = [e.log_T() for e in m.experts]; out = []
    for t in range(Aa.shape[1]):
        lp = comp.predict(log_c, Aa[:, t], params["log_T"])
        out.append(comp.obs_log_prob(lp)[0])
        nf = cp.expert_beliefs(m, log_f, Aa[:, t], X[:, t + 1], logs_T)
        log_c = comp.update(lp, nf[0], nf[1], X[:, t + 1], params); log_f = nf
    return torch.stack(out)


@pytest.mark.parametrize("kind", ["gaussian_obs", "pair_product", "gaussian_obs_prod"])
def test_nll_is_marginal_of_predicted_composer_belief(kind):
    m = model(kind); rng = np.random.default_rng(3)
    x = rng.integers(N_OBS, size=15); a = rng.integers(A, size=14)
    with torch.no_grad():
        P = predictive(m, x, a)
        r = cp.composer_walk(m, x, a)
    np.testing.assert_allclose(P.exp().sum(-1).numpy(), 1., atol=1e-12)             # a distribution over x_{t+1}
    np.testing.assert_allclose(P[np.arange(14), x[1:]].numpy(), r["log_p"], atol=1e-12)
    pred = torch.as_tensor(r["predicted"]); co = m.composer.clone_obs
    manual = torch.stack([pred[:, co == o].sum(-1) for o in range(N_OBS)], -1)      # sum_{k: o_c(k) = o} hat b(k)
    np.testing.assert_allclose(P.exp().numpy(), manual.numpy(), atol=1e-12)
    with torch.no_grad():
        loss = nll_loss(m, torch.as_tensor(x)[None], torch.as_tensor(a)[None])
    np.testing.assert_allclose(float(loss), -r["log_p"].mean(), atol=1e-12)


@pytest.mark.parametrize("kind", ["gaussian_obs", "gaussian_obs_prod"])
def test_nll_prediction_does_not_see_target(kind):
    m = model(kind); rng = np.random.default_rng(6)
    x = rng.integers(N_OBS, size=12); a = rng.integers(A, size=11)
    x2 = x.copy(); x2[6:] = (x2[6:] + 1) % N_OBS                 # change x_6 onwards
    with torch.no_grad():
        P, P2 = predictive(m, x, a), predictive(m, x2, a)
    torch.testing.assert_close(P[:6], P2[:6])                  # predictions of x_1..x_6 unchanged (incl. of x_6)
    assert not torch.allclose(P[6], P2[6])


def test_one_prototype_composer_equals_monolith_under_nll():
    m = model("gaussian_obs", protos=(1, 1, 1)); X, Aa = window(m, B=3, T=15)
    mono = dc.DeepCSCG("monolithic", N_OBS, A, 0, mono_clones=list(GT))
    with torch.no_grad():
        mono.output.W.copy_(m.composer.W)
    loss_c = nll_loss(m, X, Aa)
    state = mono.init_state(X[:, 0]); total = 0.
    for t in range(Aa.shape[1]):
        state, out = mono.step(state, Aa[:, t], X[:, t + 1], X[:, t]); total = total - out.log_p.sum()
    loss_m = total / X.shape[0] / Aa.shape[1]
    torch.testing.assert_close(loss_c, loss_m, rtol=0, atol=1e-12)
    loss_c.backward(); loss_m.backward()
    torch.testing.assert_close(m.composer.W.grad, mono.output.W.grad, rtol=0, atol=1e-12)
    assert all(float(e.W.grad.abs().max()) < 1e-12 for e in m.experts)          # experts receive no gradient
    assert float(m.composer.theta.grad.abs().max()) < 1e-12


def test_one_prototype_composer_equals_monolith_under_jepa():
    m = model("gaussian_obs", protos=(1, 1, 1)); X, Aa = window(m, B=3, T=15)
    mono = dc.DeepCSCG("monolithic", N_OBS, A, 0, mono_clones=list(GT))
    with torch.no_grad():
        mono.output.W.copy_(m.composer.W)
    comp = m.composer
    teacher = dict(experts=[e.log_T().exp().detach().clone() for e in m.experts], composer=comp.ema_state())
    log_f = dj.init_beliefs(m.experts_model, X[:, 0]); tp = cp.Composer.as_params(teacher["composer"])
    t_state = dict(experts=[lf.clone() for lf in log_f], composer=comp.init(log_f[0], log_f[1], X[:, 0], tp).detach())
    log_c = comp.init(log_f[0], log_f[1], X[:, 0], comp.params())
    loss_c = cp.window_loss(m, log_f, log_c, teacher, t_state, X, Aa, 0, 10, 4)[0]
    lf_m = dj.init_beliefs(mono, X[:, 0])
    loss_m = dj.window_loss(mono, "mono", lf_m, [tp["log_T"]], [lf.detach() for lf in lf_m], X, Aa, 0, 10, 4)[0]
    torch.testing.assert_close(loss_c, loss_m, rtol=0, atol=1e-10)
    loss_c.backward(); loss_m.backward()
    torch.testing.assert_close(comp.W.grad, mono.output.W.grad, rtol=0, atol=1e-10)


def test_pair_product_composer_equals_deep_cscg_product_under_nll():
    m = model("pair_product"); X, Aa = window(m, B=2, T=12)
    ref = dc.DeepCSCG("product", N_OBS, A, 0, expert_clones=[list(CLONES)] * 2)
    for e, f in zip(m.experts, ref.experts):
        torch.testing.assert_close(e.W, f.W)                    # identical initialisations
    torch.testing.assert_close(m.composer.W, ref.output.W)
    loss_c = nll_loss(m, X, Aa)
    state = ref.init_state(X[:, 0]); total = 0.
    for t in range(Aa.shape[1]):
        state, out = ref.step(state, Aa[:, t], X[:, t + 1], X[:, t]); total = total - out.log_p.sum()
    torch.testing.assert_close(loss_c, total / X.shape[0] / Aa.shape[1], rtol=0, atol=1e-10)


@pytest.mark.parametrize("kind", ["gaussian_obs", "pair_product", "gaussian_obs_prod"])
def test_nll_gradients_reach_every_component(kind):
    m = model(kind); X, Aa = window(m)
    nll_loss(m, X, Aa).backward()
    for g, ps in m.parameter_groups().items():
        assert float(sum((p.grad ** 2).sum() for p in ps)) > 1e-12, g


def test_nll_contextual_coupling():
    for protos, positive in (((2, 2, 1), True), ((1, 1, 1), False)):
        m = model("gaussian_obs", protos=protos); X, Aa = window(m, B=4, T=14)
        lb = [expert_beliefs(m, X[b], seed=10 + b) for b in range(4)]
        H1 = torch.stack([l[0] for l in lb]); H2 = torch.stack([l[1] for l in lb])
        comp = m.composer; params = comp.params()
        c0 = comp.init(H1[:, 0], H2[:, 0], X[:, 0], params)
        dep, norm = cp.contextual_dependence(comp, params, H1, H2, X, Aa, None, c0, m.experts[1].clone_obs, objective="nll")
        assert (dep > 1e-3) if positive else (dep == 0. and norm < 1e-12)


def test_train_nll_no_teacher_and_loss_decreases():
    rng = np.random.default_rng(8)
    x = rng.integers(N_OBS, size=200); a = rng.integers(A, size=199)
    m = model("gaussian_obs")
    history, teacher = cp.train_composer(m, x, a, dj.JepaConfig(window=10, segment_length=100, epochs=8, learning_rate=0.05),
                                         objective="nll")
    assert teacher is None
    assert history[-1]["train_nll_bits"] < history[0]["train_nll_bits"]
    assert all(np.isfinite(h["train_loss"]) for h in history)
    np.testing.assert_allclose(history[-1]["train_loss"] / np.log(2), history[-1]["train_nll_bits"])


def test_fixed_experts_control():
    rng = np.random.default_rng(9)
    x = rng.integers(N_OBS, size=200); a = rng.integers(A, size=199)
    m = cp.ComposerModel(N_OBS, A, 0, list(CLONES), "gaussian_obs", fixed_experts=True, clone_counts=list(GT),
                         proto_counts=[2, 2, 1], sigma2=0.5)
    W0 = [e.W.detach().clone() for e in m.experts]
    assert "expert1" not in m.parameter_groups() and "expert1" not in m.parameter_counts()
    cp.train_composer(m, x, a, dj.JepaConfig(window=10, segment_length=100, epochs=3, learning_rate=0.05), objective="nll")
    for e, w in zip(m.experts, W0):
        torch.testing.assert_close(e.W, w)                      # experts untouched
    r = cp.composer_walk(m, x[:30], a[:29])
    for k, e in enumerate(m.experts):                           # composer only sees observation-only beliefs
        ref = torch.as_tensor(r["expert_filtered"][k])
        np.testing.assert_allclose(ref.numpy(), cp.observation_only(e, torch.as_tensor(x[:30])).exp().numpy(), atol=1e-12)


def test_evidence_diagnostics():
    rng = np.random.default_rng(2)
    walks = [dict(x=rng.integers(N_OBS, size=40), a=rng.integers(A, size=39)) for _ in range(2)]
    d1 = cp.evidence_diagnostics(model("gaussian_obs", protos=(1, 1, 1)), walks)
    assert d1["evidence_shift_tv"] < 1e-12 and d1["evidence_only_tv"] < 1e-12 and "llr_range_nats" not in d1
    dk = cp.evidence_diagnostics(model("gaussian_obs", protos=(2, 2, 1)), walks)
    assert dk["evidence_shift_tv"] > 1e-4 and dk["llr_range_nats"] > 0 and 0 <= dk["prior_shift_tv"] <= 1


# --------------------------------------------------------------------------- Cartesian-product continuous input
def test_product_input_is_full_cartesian_product_on_compatible_pairs():
    m = model("gaussian_obs_prod"); comp = m.composer
    x = torch.tensor([0, 1, 2, 2, 1])
    lb = expert_beliefs(m, x, seed=3)
    h = comp.features(*lb).detach()
    b1, b2 = lb[0].exp(), lb[1].exp()
    full = (b1[:, :, None] * b2[:, None, :])                            # [B, N1, N2]
    pairs = comp.pairs.numpy()
    np.testing.assert_allclose(h.numpy(), full[:, pairs[:, 0], pairs[:, 1]].numpy(), atol=1e-14)
    np.testing.assert_allclose(h.sum(-1).numpy(), 1., atol=1e-12)     # no mass lost on incompatible pairs
    keep = np.zeros(full.shape[1:], bool); keep[pairs[:, 0], pairs[:, 1]] = True
    assert float(full[:, ~keep].abs().max()) == 0.                     # incompatible pairs carry exactly zero mass
    o1, o2 = comp.obs1.numpy(), comp.obs2.numpy()
    assert np.all(o1[pairs[:, 0]] == o2[pairs[:, 1]])
    assert len(pairs) == sum(int((o1 == o).sum()) * int((o2 == o).sum()) for o in range(N_OBS))


def test_product_evidence_is_bilinear_in_expert_beliefs():
    m = model("gaussian_obs_prod"); comp = m.composer; params = comp.params(); mu = params["mu"]
    x = torch.tensor([1, 2, 0]); lb = expert_beliefs(m, x, seed=4)
    b1, b2 = lb[0].exp(), lb[1].exp()
    pairs = comp.pairs
    W = torch.zeros(comp.P, comp.n1, comp.n2, dtype=mu.dtype)
    W[:, pairs[:, 0], pairs[:, 1]] = mu                                 # reshaped prototype
    bil = torch.einsum("bi,mij,bj->bm", b1, W, b2)
    torch.testing.assert_close(comp.features(*lb) @ mu.T, bil)
    h = comp.features(*lb)
    lhs = comp.log_proto_evidence(*lb, mu)
    rhs = bil / comp.sigma2 - (mu ** 2).sum(-1) / (2 * comp.sigma2) - (h ** 2).sum(-1, keepdim=True) / (2 * comp.sigma2)
    torch.testing.assert_close(lhs, rhs)
    # prototypes: probability vectors on the compatible pairs of their own class
    np.testing.assert_allclose(mu.sum(-1).detach().numpy(), 1., atol=1e-12)
    pair_obs = comp.obs1[pairs[:, 0]]
    assert float(mu[comp.proto_obs[:, None] != pair_obs[None]].max()) < 1e-12


def test_product_contextual_coupling_and_one_prototype_reduction():
    for protos, positive in (((2, 2, 1), True), ((1, 1, 1), False)):
        m = model("gaussian_obs_prod", protos=protos); X, Aa = window(m, B=4, T=14)
        lb = [expert_beliefs(m, X[b], seed=20 + b) for b in range(4)]
        H1 = torch.stack([l[0] for l in lb]); H2 = torch.stack([l[1] for l in lb])
        comp = m.composer; params = comp.params()
        c0 = comp.init(H1[:, 0], H2[:, 0], X[:, 0], params)
        dep, norm = cp.contextual_dependence(comp, params, H1, H2, X, Aa, None, c0, m.experts[1].clone_obs, objective="nll")
        assert (dep > 1e-3) if positive else (dep == 0. and norm < 1e-12)
    # one prototype per class: identical predictions to the concatenation composer (both equal the monolith)
    a, b = model("gaussian_obs_prod", protos=(1, 1, 1)), model("gaussian_obs", protos=(1, 1, 1))
    X, Aa = window(a, B=2, T=10)
    torch.testing.assert_close(nll_loss(a, X, Aa), nll_loss(b, X, Aa), rtol=0, atol=1e-12)
