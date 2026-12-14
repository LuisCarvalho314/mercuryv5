"""Deep-CSCG: filtering semantics, causality, gradient flow and capacity. See docs/deep_cscg_formulation.md."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from src.mercury_runs.algorithms.cscg import torch_gradient as tg  # noqa: E402

N_OBS, N_ACT = 3, 2
EXPERT_CLONES = [np.array([2, 2, 1]), np.array([2, 2, 1])]


def model(arm, seed=0, perturb=True):
    m = dc.DeepCSCG(arm, N_OBS, N_ACT, seed, mono_clones=np.array([3, 2, 2]),
                    expert_clones=EXPERT_CLONES, concat_multiplicity=1)
    if perturb:   # move zero-initialised readout/gate parameters off their symmetric point
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for name, p in m.named_parameters():
                if name.startswith(("readout", "gate")):
                    p.add_(0.5 * torch.randn(p.shape, generator=g, dtype=p.dtype))
    return m


def stream(seed=1, n=9):
    rng = np.random.default_rng(seed)
    return rng.integers(0, N_OBS, n), rng.integers(0, N_ACT, n - 1)


def window_loss(m, x, a, expert_weight=0.):
    state = m.init_state(torch.as_tensor(x[:1]))
    total = 0.
    for t in range(len(a)):
        state, out = m.step(state, torch.as_tensor(a[t:t + 1]), torch.as_tensor(x[t + 1:t + 2]),
                            torch.as_tensor(x[t:t + 1]))
        total = total - out.log_p.sum() - expert_weight * sum(lp.sum() for lp in out.expert_log_p)
    return total / len(a)


# ------------------------------------------------------------------ reductions and semantics
def test_monolithic_matches_reference_forward_recursion():
    m = model("monolithic"); x, a = stream()
    log_T = m.output.log_T()
    state_obs = m.output.clone_obs
    prior = m.output.prior(1)
    ref = tg.batch_neg_log_likelihood(log_T, prior, torch.as_tensor(x)[None], torch.as_tensor(np.r_[a, 0])[None],
                                      torch.tensor([len(x)]), state_obs)[0]
    p_x0 = (state_obs == int(x[0])).double().mean()
    # Reference NLL includes -log p(x_0) under the prior; ours scores transitions only.
    np.testing.assert_allclose(float(window_loss(m, x, a) * len(a)), float(ref + torch.log(p_x0)), rtol=1e-12)


def numpy_filter(T, obs, x, a):
    f = (obs == x[0]).astype(float); f /= f.sum(); out = [f]
    for t in range(len(a)):
        f = (f @ T[a[t]]) * (obs == x[t + 1]); f /= f.sum(); out.append(f)
    return out


@pytest.mark.parametrize("arm", ["product", "concat_uniform", "concat_gated"])
def test_output_filter_matches_path_enumeration_with_soft_evidence(arm):
    m = model(arm); x, a = stream(n=5)
    T = m.tensors(); U = T["output"]
    obs = [e.clone_obs.numpy() for e in m.experts]
    f = [numpy_filter(Tk, o, x, a) for Tk, o in zip(T["experts"], obs)]
    sym = m.output.clone_symbol.numpy(); out_obs = m.output.clone_obs.numpy()

    def evidence(t):
        if arm == "product":
            pairs = m.pairs.numpy(); c = f[0][t][pairs[:, 0]] * f[1][t][pairs[:, 1]]
        else:
            w = np.full(2, .5)
            if arm == "concat_gated":
                z = m.gate_V.detach().numpy() @ np.r_[f[0][t], f[1][t]] + m.gate_b.detach().numpy()
                w = np.exp(z - z.max()); w /= w.sum()
            c = np.r_[w[0] * f[0][t], w[1] * f[1][t]]
        return c[sym]

    M = len(sym)
    for t in range(1, len(x)):   # predictive of x_t from x_{<t} by enumeration of output paths
        joint = {}
        for path in itertools.product(range(M), repeat=t + 1):
            p = 1 / M * np.prod([evidence(s)[path[s]] for s in range(t)])
            for s in range(t):
                p *= U[a[s], path[s], path[s + 1]]
            joint[out_obs[path[t]]] = joint.get(out_obs[path[t]], 0.) + p
        enumerated = joint.get(x[t], 0.) / sum(joint.values())
        result = dc.filter_walk(m, x[:t + 1], a[:t])
        np.testing.assert_allclose(math.exp(result["log_p"][-1]), enumerated, rtol=1e-10)


def test_product_readout_is_product_of_expert_predictives_over_compatible_pairs():
    m = model("readout_product"); x, a = stream()
    T = m.tensors(); obs = [e.clone_obs.numpy() for e in m.experts]
    f = [numpy_filter(Tk, o, x, a) for Tk, o in zip(T["experts"], obs)]
    result = dc.filter_walk(m, x, a)
    for t in range(len(a)):
        pi = [f[k][t] @ T["experts"][k][a[t]] for k in range(2)]
        scores = np.zeros(N_OBS)
        for i, j in m.pairs.numpy():
            scores[obs[0][i]] += pi[0][i] * pi[1][j]
        np.testing.assert_allclose(math.exp(result["log_p"][t]), scores[x[t + 1]] / scores.sum(), rtol=1e-12)


def test_lesioning_both_experts_reduces_product_output_to_a_monolithic_cscg():
    m = model("product"); x, a = stream()
    mono = dc.DeepCSCG("monolithic", N_OBS, N_ACT, 0, mono_clones=np.bincount(m.output.clone_obs.numpy()))
    with torch.no_grad():
        mono.output.W.copy_(m.output.W)
    np.testing.assert_allclose(dc.filter_walk(m, x, a, lesion=(0, 1))["log_p"], dc.filter_walk(mono, x, a)["log_p"],
                               rtol=1e-12)


def test_gate_scale_invariance_and_gated_arm_starts_at_uniform():
    x, a = stream()
    uniform, gated = model("concat_uniform", perturb=False), model("concat_gated", perturb=False)
    np.testing.assert_allclose(dc.filter_walk(gated, x, a)["log_p"], dc.filter_walk(uniform, x, a)["log_p"], rtol=1e-12)
    with torch.no_grad():
        gated.gate_b.fill_(3.)   # equal weights at any scale
    np.testing.assert_allclose(dc.filter_walk(gated, x, a)["log_p"], dc.filter_walk(uniform, x, a)["log_p"], rtol=1e-12)


def test_experts_have_distinct_initial_tensors():
    m = model("product")
    assert not torch.allclose(m.experts[0].W, m.experts[1].W)


# ------------------------------------------------------------------ causality
@pytest.mark.parametrize("arm", dc.ARMS)
def test_prediction_precedes_target_and_ignores_the_future(arm):
    m = model(arm); x, a = stream(n=8)
    base = dc.filter_walk(m, x, a)["log_p"]
    for t in range(len(a)):
        # A proper predictive over x_{t+1}: summing over every value of the target gives one.
        total = sum(math.exp(dc.filter_walk(m, np.r_[x[:t + 1], v], a[:t + 1])["log_p"][-1]) for v in range(N_OBS))
        assert total == pytest.approx(1., abs=1e-12)
        # Changing x_{t+2:} and a_{t+1:} leaves every score up to x_{t+1} unchanged.
        future = np.r_[x[:t + 2], (x[t + 2:] + 1) % N_OBS]
        changed = dc.filter_walk(m, future, np.r_[a[:t + 1], (a[t + 1:] + 1) % N_ACT])["log_p"]
        np.testing.assert_allclose(changed[:t + 1], base[:t + 1], rtol=0, atol=0)


# ------------------------------------------------------------------ gradients
@pytest.mark.parametrize("arm", dc.ARMS)
def test_gradient_reaches_every_layer_and_matches_finite_differences(arm):
    m = model(arm); x, a = stream(n=10)
    loss = window_loss(m, x, a)
    loss.backward()
    groups = m.parameter_groups()
    if arm in dc.EXPERT_ARMS:
        assert {"expert1", "expert2"} <= set(groups)
    rng = np.random.default_rng(0)
    for name, params in groups.items():
        norm = math.sqrt(sum(float((p.grad ** 2).sum()) for p in params))
        assert norm > 1e-6, f"{arm}: no gradient reaches {name}"
        directions = [torch.as_tensor(rng.standard_normal(p.shape)) for p in params]
        analytic = sum(float((p.grad * d).sum()) for p, d in zip(params, directions))
        eps = 1e-6
        with torch.no_grad():
            for p, d in zip(params, directions): p.add_(eps * d)
            plus = float(window_loss(m, x, a))
            for p, d in zip(params, directions): p.sub_(2 * eps * d)
            minus = float(window_loss(m, x, a))
            for p, d in zip(params, directions): p.add_(eps * d)
        np.testing.assert_allclose(analytic, (plus - minus) / (2 * eps), rtol=1e-5, atol=1e-8)


def test_expert_nll_weight_adds_only_expert_gradients():
    m = model("product"); x, a = stream()
    window_loss(m, x, a).backward()
    base = {n: p.grad.clone() for n, p in m.named_parameters()}
    m.zero_grad(); window_loss(m, x, a, expert_weight=1.).backward()
    assert torch.allclose(m.output.W.grad, base["output.W"], rtol=1e-12)
    assert not torch.allclose(m.experts[0].W.grad, base["experts.0.W"])


def test_training_runs_and_reduces_loss():
    rng = np.random.default_rng(0)
    # Deterministic 1-D corridor of 4 cells with aliased interior, two actions (left/right).
    pos, xs, acts = 0, [], []
    obs_of = [0, 1, 1, 2]
    for _ in range(1000):
        xs.append(obs_of[pos]); act = int(rng.integers(2)); acts.append(act)
        pos = min(3, pos + 1) if act else max(0, pos - 1)
    xs, acts = np.array(xs), np.array(acts[:-1])
    m = dc.DeepCSCG("product", 3, 2, 0, expert_clones=[np.array([1, 2, 1])] * 2)
    history = dc.train(m, xs, acts, dc.TrainConfig(epochs=6, learning_rate=0.1, segment_length=500))
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert all(history[-1][f"grad_{g}"] > 0 for g in ("expert1", "expert2", "output"))


# ------------------------------------------------------------------ capacity
def test_capacity_table_on_open_room_geometry():
    # 8 x 5 open interior with wall-adjacency observations (level 23 geometry).
    cells = [(r, c) for r in range(1, 6) for c in range(1, 9)]
    def obs(r, c):
        return (r == 1) * 1 + (r == 5) * 2 + (c == 1) * 4 + (c == 8) * 8
    codes = sorted({obs(*rc) for rc in cells})
    cell_obs = [codes.index(obs(*rc)) for rc in cells]
    table = dc.capacity_table(cell_obs, cells, len(codes), 4)
    assert table["ok"] and len(codes) == 9
    assert table["gt_clones"].sum() == 40 and table["expert_clones"].sum() == 28
    assert table["concat_multiplicity"] == 2
    assert sum(r["product_symbols"] for r in table["rows"]) == 130
    mono = int(table["mono_matched_clones"].sum())
    product_params = 2 * 4 * 28 ** 2 + 4 * 130 ** 2
    assert 4 * mono ** 2 <= product_params < 4 * (mono + 1) ** 2
