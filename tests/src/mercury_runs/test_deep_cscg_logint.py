"""Synthetic validation of multiplicative log-space composition (fixed lambda) for two grad-CSCG experts."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.mercury_runs.algorithms.cscg import deep_cscg as dc
from src.mercury_runs.algorithms.cscg import deep_cscg_composition as cc
from src.mercury_runs.algorithms.cscg import deep_cscg_jepa as dj
from src.mercury_runs.algorithms.cscg import deep_cscg_logint as li
from src.mercury_runs.algorithms.cscg.deep_cscg import Layer
from src.mercury_runs.algorithms.cscg.torch_gradient import NEG_INF

N_OBS, A = 3, 2
CLONES = (2, 3, 2)


def expert_model(seed=0):
    return dc.DeepCSCG("readout_product", N_OBS, A, seed, expert_clones=[list(CLONES), list(CLONES)])


def batch(seed=0, B=5, model=None):
    rng = np.random.default_rng(seed)
    model = model or expert_model(seed)
    ls = dj.layers(model)
    x = torch.as_tensor(rng.integers(N_OBS, size=B))
    lp = [torch.log_softmax(torch.as_tensor(rng.normal(size=(B, l.n_states)) * 1.5), -1) for l in ls]
    lq = [torch.log_softmax(torch.as_tensor(rng.normal(size=(B, l.n_states))) + l.obs_mask[x], -1) for l in ls]
    M = [li.obs_matrix(l.clone_obs, N_OBS) for l in ls]
    return ls, lp, lq, x, M


def stream(n=80, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(N_OBS, size=n), rng.integers(A, size=n - 1)


# ------------------------------------------------------------------ independent-product recovery (lambda = 0)
def test_lambda_zero_is_the_cartesian_product():
    _, lp, lq, _, _ = batch(1)
    lj = li.log_compose(lp[0], lp[1], 0.)
    torch.testing.assert_close(lj, lp[0][:, :, None] + lp[1][:, None, :], atol=1e-14, rtol=0)
    # teacher posteriors with structural zeros: support is C(x) x C(x), no mass leaks
    lt = li.log_compose(lq[0], lq[1], 0.)
    ok = (lq[0] > li.STRUCTURAL)[:, :, None] & (lq[1] > li.STRUCTURAL)[:, None, :]
    assert torch.all(torch.isinf(lt[~ok])) and torch.all(torch.isfinite(lt[ok]))
    torch.testing.assert_close(lt[ok].exp(), (lq[0].exp()[:, :, None] * lq[1].exp()[:, None, :])[ok], atol=1e-14, rtol=0)


def test_lambda_zero_loss_and_parameter_gradients_equal_unrestricted():
    x, a = stream()
    grads, losses = {}, {}
    for name, cfg in (("unrestricted", dj.JepaConfig(objective="unrestricted")),
                      ("logint0", dj.JepaConfig(objective="logint", interaction=0.))):
        model = expert_model(3)
        teacher = [l.log_T().detach().clone() * 0.9 + 0.1 * torch.log_softmax(torch.zeros_like(l.W), -1) for l in dj.layers(model)]
        X = torch.as_tensor(x)[None]; Aa = torch.as_tensor(a)[None]
        lf = dj.init_beliefs(model, X[:, 0]); lh = [f.detach() for f in lf]
        loss, *_ = dj.window_loss(model, cfg.objective, lf, teacher, lh, X, Aa, 0, 30, 20, cfg.interaction, cfg.temperature)
        loss.backward()
        grads[name] = [l.W.grad.clone() for l in dj.layers(model)]; losses[name] = float(loss)
    assert abs(losses["unrestricted"] - losses["logint0"]) < 1e-12
    for g1, g2 in zip(grads["unrestricted"], grads["logint0"]):
        torch.testing.assert_close(g1, g2, atol=1e-12, rtol=1e-10)


def test_lambda_zero_training_identical_to_unrestricted():
    x, a = stream(100, 4)
    out = {}
    for name, cfg in (("u", dict(objective="unrestricted")), ("l", dict(objective="logint", interaction=0.))):
        model = expert_model(5)
        dj.train_jepa(model, x, a, dj.JepaConfig(window=10, segment_length=100, epochs=2, learning_rate=0.05, **cfg))
        out[name] = [l.W.detach().clone() for l in dj.layers(model)]
    for w1, w2 in zip(out["u"], out["l"]):
        torch.testing.assert_close(w1, w2, atol=1e-10, rtol=1e-10)


# ------------------------------------------------------------------ non-separable interaction
def test_score_derivatives():
    u = torch.tensor([-0.3, -2.0], dtype=torch.float64, requires_grad=True)
    v = torch.tensor([-1.1, -0.05, -4.0], dtype=torch.float64, requires_grad=True)
    lam = 0.7
    s = u[:, None] + v[None] - lam * u[:, None] * v[None]
    for i in range(2):
        for j in range(3):
            gu, gv = torch.autograd.grad(s[i, j], (u, v), create_graph=True)
            assert abs(float(gu[i]) - (1 - lam * float(v[j]))) < 1e-14
            assert abs(float(gv[j]) - (1 - lam * float(u[i]))) < 1e-14
            h = torch.autograd.grad(gu[i], v, retain_graph=True)[0]
            assert abs(float(h[j]) + lam) < 1e-14 and float(h.abs().sum() - h[j].abs()) == 0.


@pytest.mark.parametrize("lam", [0., 0.5, 1.0])
def test_kl_gradient_closed_form(lam):
    """dL/du_i = sum_j (qS_ij - qT_ij)(1 - lam v_j), u, v as free log-scores (shared normalisation included)."""
    _, lp, lq, _, _ = batch(2)
    u = lp[0].clone().requires_grad_(True); v = lp[1].clone().requires_grad_(True)
    lT = li.log_compose(lq[0], lq[1], lam)
    loss = li.kl_on_support(lT, li.log_compose(u, v, lam)).sum()
    gu, gv = torch.autograd.grad(loss, (u, v))
    qS = li.log_compose(lp[0], lp[1], lam).exp(); qT = lT.exp()
    d = qS - qT
    torch.testing.assert_close(gu, (d * (1 - lam * lp[1][:, None, :])).sum(-1), atol=1e-12, rtol=1e-10)
    torch.testing.assert_close(gv, (d * (1 - lam * lp[0][:, :, None])).sum(-2), atol=1e-12, rtol=1e-10)
    if lam == 0.:      # separable: expert-1 gradient = p1 - q1^T, independent of expert 2
        torch.testing.assert_close(gu, lp[0].exp() - lq[0].exp(), atol=1e-12, rtol=1e-10)


def test_mixed_second_derivative_of_objective_nonzero_only_with_interaction():
    _, lp, lq, _, _ = batch(6)
    for lam, expect_zero in ((0., True), (0.5, False)):
        u = lp[0].clone().requires_grad_(True); v = lp[1].clone().requires_grad_(True)
        loss = li.kl_on_support(li.log_compose(lq[0], lq[1], lam), li.log_compose(u, v, lam)).sum()
        gu = torch.autograd.grad(loss, u, create_graph=True)[0]
        H = torch.stack([torch.autograd.grad(gu.flatten()[k], v, retain_graph=True)[0].flatten() for k in range(gu.numel())])
        # at lambda = 0 the only mixed term is the shared normaliser's -p1_i p2_j, which vanishes on the
        # tangent space of normalised distributions; test the projected (tangent) Hessian
        P1 = torch.block_diag(*[torch.eye(lp[0].shape[1]) - lp[0][b].exp()[None].repeat(lp[0].shape[1], 1) for b in range(lp[0].shape[0])])
        P2 = torch.block_diag(*[torch.eye(lp[1].shape[1]) - lp[1][b].exp()[None].repeat(lp[1].shape[1], 1) for b in range(lp[1].shape[0])])
        Ht = P1.double() @ H @ P2.double().T
        assert (float(Ht.abs().max()) < 1e-12) == expect_zero


# ------------------------------------------------------------------ joint dependence
def test_mutual_information_zero_at_lambda_zero_positive_otherwise():
    _, lp, _, _, _ = batch(7)
    mi = {lam: li.joint_statistics(li.log_compose(lp[0], lp[1], lam))["mutual_information"] for lam in (0., 0.1, 0.5, 1.)}
    assert float(mi[0.].abs().max()) < 1e-12
    assert torch.all(mi[0.1] > 1e-6) and torch.all(mi[1.] > mi[0.1])


def test_temperature_control_is_factorisable():
    _, lp, _, _, _ = batch(8)
    lj = li.log_compose(lp[0], lp[1], 0., 0.4)
    assert float(li.joint_statistics(lj)["mutual_information"].abs().max()) < 1e-12
    H = li.joint_statistics(lj)["joint_entropy"]; H1 = li.joint_statistics(li.log_compose(lp[0], lp[1]))["joint_entropy"]
    assert torch.all(H < H1)
    tau = li.temperature_for_entropy(lp[0], lp[1], float(H.mean()))
    assert abs(tau - 0.4) < 1e-6


def test_closed_form_conditional_and_confidence_gating():
    _, lp, _, _, _ = batch(9)
    assert li.conditional_exponent_check(lp[0], lp[1], 0.8) < 1e-12
    # a certain partner state leaves the other expert's conditional unchanged
    l1 = torch.log(torch.tensor([[1. - 1e-15, 1e-15 / 6] + [1e-15 / 6] * 5], dtype=torch.float64))
    l1 = l1 - torch.logsumexp(l1, -1, keepdim=True)
    lq = li.log_compose(l1, lp[1][:1], 1.0)
    cond = (lq[0, 0] - torch.logsumexp(lq[0, 0], -1)).exp()
    torch.testing.assert_close(cond, lp[1][0].exp(), atol=1e-12, rtol=1e-9)
    # coupled marginals are sharper than the expert distributions (mass leaves improbable states)
    st = li.joint_statistics(li.log_compose(lp[0], lp[1], 1.0), lp[0], lp[1])
    assert torch.all(st["coupled_marginal_entropy_1"] < st["expert_entropy_1"])
    assert torch.all(st["marginal_distortion_1"] > 1e-4)


# ------------------------------------------------------------------ numerical robustness
def test_structural_zeros_and_certainty_produce_no_nan():
    l1 = torch.tensor([[0., NEG_INF, NEG_INF]], dtype=torch.float64)          # p = (1, 0, 0)
    l2 = torch.tensor([[NEG_INF, -0.1, -2.35]], dtype=torch.float64)
    l2 = torch.where(l2 > li.STRUCTURAL, l2 - torch.logsumexp(l2[l2 > li.STRUCTURAL], -1), l2)
    for lam in (0., 1.0, 5.0):
        lq = li.log_compose(l1, l2, lam)
        assert not torch.isnan(lq).any()
        q = lq.exp()
        assert abs(float(q.sum()) - 1) < 1e-14 and float(q[0, 1:].sum() + q[0, 0, 0]) == 0.
        torch.testing.assert_close(q[0, 0], l2.exp()[0].where(l2[0] > li.STRUCTURAL, torch.zeros(3, dtype=torch.float64)))
    u = l1.clone().requires_grad_(True); v = l2.clone().requires_grad_(True)
    loss = li.kl_on_support(li.log_compose(l1, l2, 1.0), li.log_compose(u, v, 1.0)).sum()
    gu, gv = torch.autograd.grad(loss, (u, v))
    assert torch.isfinite(gu).all() and torch.isfinite(gv).all()


# ------------------------------------------------------------------ contextual (within-observation) coupling
@pytest.mark.parametrize("side", ["student", "teacher"])
def test_contextual_coupling(side):
    ls, lp, lq, x, M = batch(10, B=8)
    obs2 = ls[1].clone_obs
    deps = {lam: cc.contextual_dependence(li.loss_function(lam, 1., *M), lp[0], lp[1], lq[0], lq[1], obs2, x, 0, side)
            for lam in (0., 0.5)}
    assert deps[0.] < 1e-12            # observation-level at most (here: none) without interaction
    assert deps[0.5] > 1e-3            # within-observation redistribution of expert 2 changes expert 1's gradient


def test_gradient_vanishes_at_teacher_student_equality():
    _, lp, _, _, _ = batch(11)
    u = lp[0].clone().requires_grad_(True); v = lp[1].clone().requires_grad_(True)
    loss = li.kl_on_support(li.log_compose(lp[0], lp[1], 0.5), li.log_compose(u, v, 0.5)).sum()
    gu, gv = torch.autograd.grad(loss, (u, v))
    assert float(gu.abs().max()) < 1e-12 and float(gv.abs().max()) < 1e-12


def test_cross_gradient_dependence_on_model():
    x, a = stream(120, 12)
    deps = {}
    for lam in (0., 0.5):
        model = expert_model(13)
        cfg = dj.JepaConfig(objective="logint", interaction=lam)
        deps[lam] = dj.cross_gradient_dependence(model, x, a, cfg, window=30, segment_length=120)
    assert deps[0.] < 1e-12 and deps[0.5] > 1e-3


def test_logint_training_finite_with_probe():
    x, a = stream(100, 14)
    model = expert_model(15)
    calls = []
    def probe(m, teacher, X, Aa):
        calls.append(1)
        return dict(n=len(calls))
    hist, _ = dj.train_jepa(model, x, a, dj.JepaConfig(objective="logint", interaction=1.0, window=10, segment_length=100,
                                                      epochs=3, learning_rate=0.05), probe=probe, probe_every=1)
    assert len(calls) == 4 and hist[0]["probe_initial"]["n"] == 1 and hist[-1]["probe"]["n"] == 4
    for key in ("train_loss", "train_student_mutual_information", "train_student_marginal_distortion_1",
                "train_nll_coupled", "train_student_within_observation_mutual_information"):
        assert np.isfinite(hist[-1][key]), key
    assert hist[-1]["train_student_mutual_information"] > 0


def test_coupled_readout_reduces_to_product_of_experts():
    ls, lp, _, x, M = batch(16)
    _, cond = li.coupled_obs_prob(li.log_compose(lp[0], lp[1], 0.), *M)
    o1, o2 = ls[0].obs_log_prob(lp[0]).exp(), ls[1].obs_log_prob(lp[1]).exp()
    torch.testing.assert_close(cond, o1 * o2 / (o1 * o2).sum(-1, keepdim=True), atol=1e-13, rtol=1e-10)
