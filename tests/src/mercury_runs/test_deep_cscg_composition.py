"""Synthetic validation of learnable Deep-CSCG-JEPA compositions (normalisation, emission semantics,
objective decomposition, collapse fixed points, contextual gradient coupling, operators, training)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.mercury_runs.algorithms.cscg import deep_cscg as dc
from src.mercury_runs.algorithms.cscg import deep_cscg_composition as cc
from src.mercury_runs.algorithms.cscg import deep_cscg_jepa as dj
from src.mercury_runs.algorithms.cscg.torch_gradient import NEG_INF

N_OBS, A = 3, 2
CLONES = (2, 3, 2)
PAIRS = tuple(c * c for c in CLONES)
GT = (2, 2, 1)


def model(kind, out=GT, seed=0):
    return cc.ComposedModel(N_OBS, A, seed, list(CLONES), kind, list(out))


def beliefs(m, seed=0, B=5):
    """Student predictions over all clones; teacher posteriors on C(x)."""
    rng = np.random.default_rng(seed)
    x = torch.as_tensor(rng.integers(N_OBS, size=B))
    lp = [torch.log_softmax(torch.as_tensor(rng.normal(size=(B, e.n_states)) * 2), -1) for e in m.experts]
    lq = [torch.log_softmax(torch.as_tensor(rng.normal(size=(B, e.n_states))) + e.obs_mask[x], -1) for e in m.experts]
    return lp, lq, x


@pytest.mark.parametrize("kind", cc.KINDS)
@pytest.mark.parametrize("out", [GT, PAIRS])
def test_normalisation_and_emission(kind, out):
    m = model(kind, out); comp = m.composition
    lp, lq, x = beliefs(m)
    pJ = comp.compose(comp.params(), *lp).exp()
    torch.testing.assert_close(pJ.sum(-1), torch.ones(len(x), dtype=torch.float64))
    assert torch.all(pJ >= 0)
    qJ = comp.compose(comp.params(), *lq, x=x).exp()
    torch.testing.assert_close(qJ.sum(-1), torch.ones(len(x), dtype=torch.float64))
    off = comp.out_obs[None, :] != x[:, None]
    assert float(qJ[off].abs().max()) == 0.            # deterministic emission: posterior lives on V_x
    for (o, _), M in comp.point_maps().items():         # every point map is a distribution on V_o
        np.testing.assert_allclose(M.sum(1), 1., atol=1e-12)


@pytest.mark.parametrize("kind", cc.KINDS)
def test_decomposition_and_implicit_observation_term(kind):
    m = model(kind); comp = m.composition
    lp, lq, x = beliefs(m, seed=1)
    lpJ = comp.compose(comp.params(), *lp); lqJ = comp.compose(comp.params(), *lq, x=x)
    obs = [e.obs_log_prob(p) for e, p in zip(m.experts, lp)]
    t = cc.composed_terms(comp, lpJ, lqJ, x, obs)
    torch.testing.assert_close(t["loss"], t["latent_kl"] + t["nll_composed"])
    assert torch.all(t["latent_kl"] >= -1e-12)
    if kind == "mixture":
        torch.testing.assert_close(t["nll_composed"], t["nll_mixture"])
    if kind == "bilinear":
        torch.testing.assert_close(t["nll_composed"], t["nll_poe"])
    # brute force KL
    for b in range(len(x)):
        p, q = lpJ[b].exp().detach().numpy(), lqJ[b].exp().detach().numpy()
        nz = q > 0
        assert abs(float((q[nz] * np.log(q[nz] / p[nz])).sum()) - float(t["loss"][b])) < 1e-10


def test_mixture_matches_definition():
    m = model("mixture"); comp = m.composition
    lp, _, _ = beliefs(m, seed=2)
    P1, P2 = (l.exp() for l in comp.params()["log_P"])
    expected = 0.5 * lp[0].exp() @ P1 + 0.5 * lp[1].exp() @ P2
    torch.testing.assert_close(comp.compose(comp.params(), *lp).exp(), expected)


def identity_bilinear():
    m = model("bilinear", PAIRS)
    with torch.no_grad():
        m.composition.theta.copy_(torch.log(torch.eye(m.composition.V, dtype=torch.float64)).clamp_min(NEG_INF))
    return m


def test_identity_bilinear_is_the_compatible_product():
    m = identity_bilinear(); comp = m.composition
    lp, lq, x = beliefs(m, seed=3)
    t = cc.composed_terms(comp, comp.compose(comp.params(), *lp), comp.compose(comp.params(), *lq, x=x), x)
    ref = dj.transition_terms(list(m.experts), lp, lq, x, "compatible")
    torch.testing.assert_close(t["loss"], ref["loss"])


def collapse(m):
    comp = m.composition
    with torch.no_grad():
        for p in comp.parameters():
            p.zero_()                                     # constant within every observation block
        if comp.kind == "concat":                         # rows equal within a block, different across blocks:
            u = torch.as_tensor(np.random.default_rng(11).normal(size=(comp.n_obs, comp.W.shape[1])))
            comp.W.copy_(u[comp.out_obs])                 # latent part constant, observation readout still contextual
    return m


@pytest.mark.parametrize("kind", cc.KINDS)
def test_collapsed_composition_has_zero_latent_kl(kind):
    m = collapse(model(kind)); comp = m.composition
    lp, lq, x = beliefs(m, seed=4)
    obs = [e.obs_log_prob(p) for e, p in zip(m.experts, lp)]
    t = cc.composed_terms(comp, comp.compose(comp.params(), *lp), comp.compose(comp.params(), *lq, x=x), x, obs)
    assert float(t["latent_kl"].abs().max()) < 1e-12
    if kind == "bilinear":                                # collapsed C == readout_product NLL objective
        torch.testing.assert_close(t["loss"], t["nll_poe"])
    if kind == "mixture":
        torch.testing.assert_close(t["loss"], t["nll_mixture"])


def fixed_product_loss(m, objective):
    ls = list(m.experts)

    def fn(lp1, lp2, lq1, lq2, x):
        return dj.transition_terms(ls, [lp1, lp2], [lq1, lq2], x, objective)["loss"]
    return fn


@pytest.mark.parametrize("side", ["student", "teacher"])
def test_contextual_coupling(side):
    """Redistribute expert 2's belief within observation classes (marginal fixed); measure the change of
    the gradient received by expert 1's belief."""
    values = {}
    for name in ("unrestricted", "compatible", "mixture", "bilinear", "concat", "mixture_collapsed",
                 "bilinear_collapsed", "concat_collapsed"):
        kind = name.split("_")[0]
        m = model(kind if kind in cc.KINDS else "mixture", PAIRS, seed=5)
        if name.endswith("collapsed"):
            collapse(m)
        fn = fixed_product_loss(m, name) if name in ("unrestricted", "compatible") else cc.loss_function(m.composition)
        lp, lq, x = beliefs(m, seed=6, B=8)
        values[name] = cc.contextual_dependence(fn, lp[0], lp[1], lq[0], lq[1], m.experts[1].clone_obs, x, side=side)
    assert values["unrestricted"] < 1e-12 and values["compatible"] < 1e-12       # observation-level only
    assert values["mixture_collapsed"] < 1e-12 and values["bilinear_collapsed"] < 1e-12
    for name in ("mixture", "bilinear", "concat"):
        assert values[name] > 1e-3, (name, values)
    # collapsed concat keeps a contextual *observation readout*: still coupled on the student side
    if side == "student":
        assert values["concat_collapsed"] > 1e-3
    else:
        assert values["concat_collapsed"] < 1e-12


@pytest.mark.parametrize("kind", cc.KINDS)
def test_gradcheck_through_composition(kind):
    m = model(kind); comp = m.composition
    lp, lq, x = beliefs(m, seed=7, B=3)

    def f(*ps):
        if kind == "mixture":
            params = dict(log_P=[torch.log_softmax(ps[0] + comp.mask1, -1), torch.log_softmax(ps[1] + comp.mask2, -1)])
        elif kind == "bilinear":
            params = dict(log_P=[torch.log_softmax(ps[0] + comp.mask, -1)])
        else:
            params = dict(W=ps[0], c=ps[1])
        lqJ = comp.compose(comp.params(), lq[0], lq[1], x=x).detach()
        return cc.composed_terms(comp, comp.compose(params, lp[0], lp[1]), lqJ, x)["loss"].sum()

    inputs = tuple(p.detach().clone().requires_grad_(True) for p in comp.parameters())
    assert torch.autograd.gradcheck(f, inputs, eps=1e-6, atol=1e-6)


def test_student_prediction_has_no_target_leakage():
    m = model("concat"); comp = m.composition
    rng = np.random.default_rng(8)
    x = torch.as_tensor(rng.integers(N_OBS, size=(4, 6))); a = torch.as_tensor(rng.integers(A, size=(4, 5)))
    def student(xx):
        lf = dj.init_beliefs(m.experts_model, xx[:, 0]); out = []
        for t in range(5):
            preds = []
            for k, e in enumerate(m.experts):
                lp, nf = dj.filter_step(e, lf[k], a[:, t], xx[:, t + 1], e.log_T())
                preds.append(lp); lf[k] = nf
            out.append(comp.compose(comp.params(), *preds))
        return out
    base = student(x)
    x2 = x.clone(); x2[:, 3] = (x2[:, 3] + 1) % N_OBS
    changed = student(x2)
    for t in range(3):                                    # predictions of x_1..x_3 never see x_3
        torch.testing.assert_close(base[t], changed[t])


@pytest.mark.parametrize("kind", cc.KINDS)
def test_training_reduces_loss_and_teacher_tracks_composition(kind):
    rng = np.random.default_rng(9)
    x = rng.integers(N_OBS, size=200); a = rng.integers(A, size=199)
    m = model(kind)
    before = m.composition.ema_state()
    history, teacher = cc.train_composed(m, x, a, dj.JepaConfig(window=10, segment_length=100, epochs=6,
                                                                learning_rate=0.05, teacher_half_life=5., teacher_lookahead=5))
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    key = "P" if "P" in before else "W"
    first = before[key][0] if key == "P" else before[key]
    final = teacher["composition"][key][0] if key == "P" else teacher["composition"][key]
    assert np.abs(np.asarray(final) - first.numpy()).max() > 1e-4   # composition is in the EMA teacher
    assert all(np.isfinite(history[-1][f"grad_{g}"]) and history[-1][f"grad_{g}"] > 0
               for g in ("expert1", "expert2", "composition"))


def test_induced_operators():
    m = identity_bilinear(); comp = m.composition
    T1, T2 = (e.log_T().exp().detach().numpy() for e in m.experts)
    op = cc.induced_operator(comp, T1, T2)
    assert max(op["relative_residual"]) < 1e-10                       # identity W: A = conditioned pair tensor
    np.testing.assert_allclose(op["A_projected"], op["D"], atol=1e-10)
    big = model("mixture", PAIRS)                                     # |V| = 17 >= 14 inputs, generic Pi
    op = cc.induced_operator(big.composition, T1, T2)
    assert max(op["relative_residual"]) < 1e-8                        # injective linear map: exact (signed) operator
    small = model("mixture", (1, 1, 1))                               # 3 outputs < 14 inputs: lumping needed
    op = cc.induced_operator(small.composition, T1, T2)
    assert max(op["relative_residual"]) > 1e-3
    assert cc.induced_operator(model("concat").composition, T1, T2) is None
