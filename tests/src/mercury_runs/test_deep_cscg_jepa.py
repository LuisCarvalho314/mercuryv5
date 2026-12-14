"""Synthetic validation of the Deep-CSCG-JEPA objectives, their coupling and gradient propagation."""
from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch

from src.mercury_runs.algorithms.cscg import deep_cscg as dc
from src.mercury_runs.algorithms.cscg import deep_cscg_jepa as dj

N_OBS, A = 3, 2


def expert_model(seed=0, clones=(2, 3, 2)):
    return dc.DeepCSCG("readout_product", N_OBS, A, seed, expert_clones=[list(clones), list(clones)])


def mono_model(seed=0, clones=(2, 3, 2)):
    return dc.DeepCSCG("monolithic", N_OBS, A, seed, mono_clones=list(clones))


def random_stream(n=60, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(N_OBS, size=n), rng.integers(A, size=n - 1)


def random_terms(objective, seed=0, B=4):
    rng = np.random.default_rng(seed)
    model = mono_model(seed) if objective == "mono" else expert_model(seed)
    ls = dj.layers(model)
    x_next = torch.as_tensor(rng.integers(N_OBS, size=B))
    preds = [torch.log_softmax(torch.as_tensor(rng.normal(size=(B, l.n_states))), -1) for l in ls]
    log_q = []
    for l in ls:
        logits = torch.as_tensor(rng.normal(size=(B, l.n_states))) + l.obs_mask[x_next]
        log_q.append(torch.log_softmax(logits, -1))
    return ls, preds, log_q, x_next, dj.transition_terms(ls, preds, log_q, x_next, objective)


def test_decompositions():
    _, _, _, _, t = random_terms("mono")
    torch.testing.assert_close(t["loss"], t["latent_kl_1"] + t["nll_1"])
    _, _, _, _, t = random_terms("unrestricted")
    torch.testing.assert_close(t["loss"], t["latent_kl_1"] + t["latent_kl_2"] + t["nll_1"] + t["nll_2"])
    _, _, _, _, t = random_terms("compatible")
    # Compatible joint KL = separable latent terms + product-of-experts NLL (the only coupling).
    torch.testing.assert_close(t["loss"], t["latent_kl_1"] + t["latent_kl_2"] + t["nll_poe"])
    assert torch.all(t["latent_kl_1"] >= -1e-12) and torch.all(t["nll_poe"] >= 0)


def test_compatible_loss_equals_brute_force_joint_kl():
    ls, preds, log_q, x_next, t = random_terms("compatible", seed=3)
    o1, o2 = ls[0].clone_obs.numpy(), ls[1].clone_obs.numpy()
    for b in range(len(x_next)):
        p1, p2 = preds[0][b].exp().numpy(), preds[1][b].exp().numpy()
        q1, q2 = log_q[0][b].exp().numpy(), log_q[1][b].exp().numpy()
        M = (o1[:, None] == o2[None, :]).astype(float)
        pj = M * np.outer(p1, p2); pj /= pj.sum()
        qj = np.outer(q1, q2)
        kl = float(np.sum(qj[qj > 0] * (np.log(qj[qj > 0]) - np.log(pj[qj > 0]))))
        assert t["loss"][b].item() == pytest.approx(kl, rel=1e-10)
        # Unrestricted: KL against the full product.
        pu = np.outer(p1, p2)
        ku = float(np.sum(qj[qj > 0] * (np.log(qj[qj > 0]) - np.log(pu[qj > 0]))))
        tu = dj.transition_terms(ls, preds, log_q, x_next, "unrestricted")["loss"][b].item()
        assert tu == pytest.approx(ku, rel=1e-10)


def test_teacher_smoothing_matches_path_enumeration():
    model = mono_model(4)
    layer = dj.layers(model)[0]
    x, a = random_stream(6, seed=2)
    X, Aa = torch.as_tensor(x[None]), torch.as_tensor(a[None])
    log_T = layer.log_T().detach()
    log_h = dc.Layer.normalise(layer.prior(1) + layer.obs_mask[X[:, 0]])
    post, _ = dj.teacher_smooth(layer, log_T, log_h, X, Aa)
    T = log_T.exp().numpy(); obs = layer.clone_obs.numpy(); h = log_h.exp()[0].numpy()
    N = T.shape[1]
    marg = np.zeros((len(x), N)); total = 0.
    for path in itertools.product(range(N), repeat=len(x)):
        if any(obs[z] != o for z, o in zip(path, x)):
            continue
        p = h[path[0]] * np.prod([T[a[u], path[u], path[u + 1]] for u in range(len(a))])
        total += p
        for u, z in enumerate(path):
            marg[u, z] += p
    np.testing.assert_allclose(post[:, 0].exp().numpy(), marg / total, atol=1e-12)


def test_unrestricted_is_separable_and_compatible_is_coupled():
    x, a = random_stream(200, seed=5)
    for objective, coupled in (("unrestricted", False), ("compatible", True)):
        model = expert_model(7)
        config = dj.JepaConfig(objective=objective, segment_length=100, teacher_lookahead=10)
        dep = dj.cross_gradient_dependence(model, x, a, config, window=20, segment_length=100)
        if coupled:
            assert dep > 1e-3, dep
        else:
            assert dep < 1e-12, dep


def test_student_prediction_never_sees_the_target_observation():
    model = expert_model(1)
    ls = dj.layers(model)
    log_f = dj.init_beliefs(model, torch.tensor([0, 1]))
    lT = [l.log_T() for l in ls]
    p_a, _ = dj.filter_step(ls[0], log_f[0], torch.tensor([0, 1]), torch.tensor([1, 2]), lT[0])
    p_b, _ = dj.filter_step(ls[0], log_f[0], torch.tensor([0, 1]), torch.tensor([2, 0]), lT[0])
    torch.testing.assert_close(p_a, p_b)


@pytest.mark.parametrize("objective", dj.OBJECTIVES)
def test_finite_difference_gradients(objective):
    x, a = random_stream(30, seed=8)
    model = mono_model(2) if objective == "mono" else expert_model(2)
    X, Aa = torch.as_tensor(x[None]), torch.as_tensor(a[None])
    ls = dj.layers(model)
    teacher = [l.log_T().detach().clone() + 0.0 for l in ls]
    rng = np.random.default_rng(0)
    teacher = [torch.log_softmax(t + torch.as_tensor(rng.normal(scale=.5, size=t.shape)), -1) for t in teacher]

    def loss():
        log_f = dj.init_beliefs(model, X[:, 0])
        log_h = [lf.detach() for lf in log_f]
        value, *_ = dj.window_loss(model, objective, log_f, teacher, log_h, X, Aa, 0, 15, 10)
        return value

    model.zero_grad(); loss().backward()
    for layer in ls:
        g = layer.W.grad.clone()
        for idx in [(0, 0, 0), (1, 2, 1), (0, 3, 4)]:
            with torch.no_grad():
                old = layer.W[idx].item()
                layer.W[idx] = old + 1e-6; up = loss().item()
                layer.W[idx] = old - 1e-6; down = loss().item()
                layer.W[idx] = old
            assert g[idx].item() == pytest.approx((up - down) / 2e-6, rel=1e-5, abs=1e-9)


@pytest.mark.parametrize("objective", dj.OBJECTIVES)
def test_training_runs_and_teacher_tracks_student(objective):
    x, a = random_stream(1000, seed=9)
    model = mono_model(3) if objective == "mono" else expert_model(3)
    history, teacher = dj.train_jepa(model, x, a, dj.JepaConfig(objective=objective, epochs=8, learning_rate=0.05,
                                                                 teacher_half_life=5))
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert all(np.isfinite(h["train_loss"]) for h in history)
    for t in teacher:
        np.testing.assert_allclose(t.sum(-1), 1, atol=1e-12)
