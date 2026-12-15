"""Phase 14: training resumed from an epoch-boundary checkpoint is bit-identical to uninterrupted training, for every
trainer (NLL deep_cscg.train, JEPA train_jepa, composer train_composer with frozen, trainable and fixed experts)."""
from __future__ import annotations

import copy
import io

import numpy as np
import pytest
import torch

from src.mercury_runs.algorithms.cscg import deep_cscg as dc
from src.mercury_runs.algorithms.cscg import deep_cscg_composer as cp
from src.mercury_runs.algorithms.cscg import deep_cscg_jepa as dj
from src.mercury_runs.algorithms.cscg import deep_cscg_sensory as ss

from test_deep_cscg_sensory import composer_kwargs, oracle_model, setup, walk

N_OBS, A = 3, 4


def data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(N_OBS, size=n), rng.integers(A, size=n - 1)


def roundtrip(state):
    """Serialise through torch.save / torch.load, exactly as the Phase 14 runner stores checkpoints."""
    buf = io.BytesIO(); torch.save(state, buf); buf.seek(0)
    return torch.load(buf, weights_only=False)


def split_run(make, train, epochs=4, cut=2):
    """Uninterrupted run vs. a run to `cut`, checkpointed, a fresh model restored from it, resumed to `epochs`."""
    m_full = make(); h_full = train(m_full, epochs, None, None)
    m_a = make(); saved = {}
    h_a = train(m_a, cut, None, lambda s: saved.update({s["epoch"]: roundtrip(dict(s, model=copy.deepcopy(m_a.state_dict())))}))
    ck = saved[cut]
    m_b = make(); m_b.load_state_dict(ck["model"])
    h_b = train(m_b, epochs, {k: v for k, v in ck.items() if k != "model"}, None)
    return m_full, h_full, m_b, h_a + h_b


def assert_identical(m1, m2, h1, h2, key):
    for (k1, v1), (k2, v2) in zip(m1.state_dict().items(), m2.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2), k1
    assert [h["epoch"] for h in h2] == [h["epoch"] for h in h1]
    assert [h["adam_steps"] for h in h2] == [h["adam_steps"] for h in h1]
    assert [h[key] for h in h2] == [h[key] for h in h1]


@pytest.mark.parametrize("arm", ["monolithic", "readout_product"])
def test_nll_trainer_resume_is_exact(arm):
    x, a = data()
    make = lambda: dc.DeepCSCG(arm, N_OBS, A, 0, mono_clones=[2, 2, 2], expert_clones=[[2, 2, 2]] * 2)  # noqa: E731

    def train(m, epochs, resume, checkpoint):
        return dc.train(m, x, a, dc.TrainConfig(window=10, segment_length=100, epochs=epochs, learning_rate=0.01),
                        resume=resume, checkpoint=checkpoint)
    m1, h1, m2, h2 = split_run(make, train)
    assert_identical(m1, m2, h1, h2, "train_nll_bits")


@pytest.mark.parametrize("arm,objective", [("monolithic", "mono"), ("readout_product", "unrestricted")])
def test_jepa_trainer_resume_is_exact(arm, objective):
    x, a = data()
    make = lambda: dc.DeepCSCG(arm, N_OBS, A, 0, mono_clones=[2, 2, 2], expert_clones=[[2, 2, 2]] * 2)  # noqa: E731
    teachers = {}

    def train(m, epochs, resume, checkpoint):
        h, t = dj.train_jepa(m, x, a, dj.JepaConfig(objective=objective, window=10, segment_length=100, epochs=epochs),
                             resume=resume, checkpoint=checkpoint)
        teachers[(id(m), epochs)] = t
        return h
    m1, h1, m2, h2 = split_run(make, train)
    assert_identical(m1, m2, h1, h2, "train_loss")
    t1, t2 = teachers[(id(m1), 4)], teachers[(id(m2), 4)]
    assert all(np.array_equal(u, v) for u, v in zip(t1, t2))


@pytest.mark.parametrize("variant", ["frozen", "trainable", "fixed"])
def test_composer_trainer_resume_is_exact(variant):
    positions, vocabulary, cell_obs, T_cell, maps, counts = setup(4, 5)
    x, a, _ = walk(T_cell, cell_obs, 199, seed=3)
    kw = composer_kwargs(cell_obs, len(vocabulary))

    def make():
        if variant == "frozen":
            m = oracle_model(4, 5, kw)[0]; m.set_frozen(True)
        else:
            m = ss.SensoryModel(vocabulary, 4, 0, counts, kw, fixed_experts=variant == "fixed")
        return m

    def train(m, epochs, resume, checkpoint):
        h, _ = cp.train_composer(m, x, a, dj.JepaConfig(window=10, segment_length=100, epochs=epochs), objective="nll",
                                 snapshot_every=1, alignment=variant == "trainable", resume=resume, checkpoint=checkpoint)
        return h
    m1, h1, m2, h2 = split_run(make, train)
    assert_identical(m1, m2, h1, h2, "train_nll_bits")
    assert [h["expert_T"] for h in h2] == [h["expert_T"] for h in h1]


def test_checkpoint_does_not_change_training():
    x, a = data()
    runs = []
    for checkpoint in (None, lambda s: roundtrip(s)):
        m = dc.DeepCSCG("monolithic", N_OBS, A, 0, mono_clones=[2, 2, 2])
        h = dc.train(m, x, a, dc.TrainConfig(window=10, segment_length=100, epochs=3, learning_rate=0.01), checkpoint=checkpoint)
        runs.append((m, h))
    assert_identical(runs[0][0], runs[1][0], runs[0][1], runs[1][1], "train_nll_bits")
