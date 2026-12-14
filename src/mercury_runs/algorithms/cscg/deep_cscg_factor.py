"""Factorised row / column experts for the CSCG composer (diagnostic: pretrained, oracle and random experts).

Sensory channels (levels 22/23 open rectangles; raw observation = [N, E, S, W] wall bits, 1 = open):
  row channel     (N, S):  0 north boundary (N = 0), 1 interior, 2 south boundary (S = 0)
  column channel  (W, E):  0 west boundary (W = 0),  1 interior, 2 east boundary (E = 0)
The raw vocabulary is exactly the 3 x 3 product of the channels, x <-> (r(x), c(x)).

Each expert is a grad-CSCG layer over its channel vocabulary (clone j emits channel class o_k(j)); its observation
mask is indexed by the raw observation, mask_k[x, j] = 0 iff o_k(j) = channel_k(x), so the existing filtering,
lesions and composer code apply unchanged. Joint observation readout of the two experts:
  p(x_{t+1} = x) = p_row(r(x)) p_col(c(x)),   p_k(o) = sum_{j: o_k(j) = o} (T_k^{a_t T} b_k,t)(j),
a normalised distribution over the raw vocabulary (the channel map is a bijection) -- no same-observation mask and
no product-of-experts renormalisation (that belonged to experts over the same raw vocabulary).
"""
from __future__ import annotations

import numpy as np
import torch

from .deep_cscg import Layer, initial_logits
from .deep_cscg_composer import Composer
from .deep_cscg_jepa import filter_step
from .torch_gradient import NEG_INF

CHANNELS = ("row", "col")


def channel_maps(vocabulary):
    """Raw observation index -> (row class, column class). vocabulary: [n_obs, 4] bits [N, E, S, W], 1 = open."""
    v = np.asarray(vocabulary)
    N, E, S, W = v[:, 0], v[:, 1], v[:, 2], v[:, 3]
    if np.any((N == 0) & (S == 0)) or np.any((E == 0) & (W == 0)):
        raise ValueError("a cell with walls on both sides of one axis has no channel class")
    row = np.where(N == 0, 0, np.where(S == 0, 2, 1))
    col = np.where(W == 0, 0, np.where(E == 0, 2, 1))
    if len({(int(r), int(c)) for r, c in zip(row, col)}) != len(v):
        raise ValueError("raw observations are not a product of the two channels")
    return row, col


def channel_clone_counts(positions, cell_obs, chan):
    """Clones per channel class = number of distinct coordinates (rows or columns) carrying that class."""
    positions = np.asarray(positions)
    out = []
    for k, cmap in enumerate(chan):
        coord = positions[:, k]
        cls = cmap[np.asarray(cell_obs)]
        out.append([len(np.unique(coord[cls == o])) for o in range(3)])
    return out


def oracle_tensors(T_cell, positions):
    """Exact row and column transition tensors, clones ordered by coordinate (north -> south, west -> east).
    T_k[a, u, v] = P(coordinate v | coordinate u, a), averaged over the cells with coordinate u (exact in an
    open rectangle, where cell dynamics factorise)."""
    positions = np.asarray(positions)
    out = []
    for k in range(2):
        values = np.unique(positions[:, k]); idx = np.searchsorted(values, positions[:, k])
        n = len(values); A = T_cell.shape[0]
        T = np.zeros((A, n, n))
        for a in range(A):
            for u in range(n):
                cells = np.flatnonzero(idx == u)
                for c in cells:
                    np.add.at(T[a, u], idx, T_cell[a, c])
                T[a, u] /= len(cells)
        out.append(T)
    return out


def factor_layer(logits, counts, chan_of):
    """Grad-CSCG layer over a channel with len(counts) classes (3 for row / column channels, 2 for a single binary
    sensor); observation mask indexed by the raw observation."""
    clone_obs = np.repeat(np.arange(len(counts)), counts)
    layer = Layer(logits, clone_obs, clone_obs, len(counts))
    chan_mask = layer.obs_mask.clone()                                          # [3, N]
    layer.register_buffer("chan_mask", chan_mask)
    layer.register_buffer("chan_of", torch.as_tensor(np.asarray(chan_of, dtype=np.int64)))
    layer.obs_mask = chan_mask[layer.chan_of]                                   # [n_obs, N]
    return layer


class FactorComposerModel(torch.nn.Module):
    """Row expert, column expert (factor_layer) and a composer over the raw vocabulary."""

    def __init__(self, vocabulary, n_actions, seed, counts, kind, fixed_experts=False, expert_logits=None,
                 **composer_kwargs):
        super().__init__()
        self.fixed_experts = bool(fixed_experts); self.frozen_experts = False
        chan = channel_maps(vocabulary)
        self.n_obs = len(chan[0])
        layers = []
        for k in range(2):
            W = expert_logits[k] if expert_logits is not None else initial_logits([seed, k + 1], n_actions, int(sum(counts[k])))
            layers.append(factor_layer(W, counts[k], chan[k]))
        self._experts = torch.nn.ModuleList(layers)
        compat = tuple((layer.obs_mask == 0).numpy() for layer in layers)
        self.composer = Composer(kind, layers[0].clone_obs.numpy(), layers[1].clone_obs.numpy(), self.n_obs, n_actions,
                                 seed, compat=compat, **composer_kwargs)

    @property
    def experts(self):
        return self._experts

    @property
    def experts_trainable(self):
        return not self.fixed_experts and not self.frozen_experts

    def set_frozen(self, frozen):
        self.frozen_experts = bool(frozen)
        for e in self.experts:
            e.W.requires_grad_(not frozen)

    def parameter_groups(self):
        g = {f"expert{k + 1}": [e.W] for k, e in enumerate(self.experts)} if self.experts_trainable else {}
        g["composer_transition"] = [self.composer.W]
        if self.composer.continuous:
            g["prototypes"] = [self.composer.theta]
        return g

    def parameter_counts(self):
        experts = sum(int(e.W.numel()) for e in self.experts)
        comp = self.composer.parameter_counts()
        trainable = comp["composer_transition"] + comp["composer_emission"] + (experts if self.experts_trainable else 0)
        return dict(expert1=int(self.experts[0].W.numel()), expert2=int(self.experts[1].W.numel()), **comp,
                    total=experts + comp["composer_transition"] + comp["composer_emission"], trainable=trainable,
                    frozen=0 if (self.experts_trainable or self.fixed_experts) else experts)

    # ---------------------------------------------------------------- expert inference
    def init_expert_beliefs(self, x0):
        x0 = torch.as_tensor(x0)
        return [Layer.normalise(e.prior(x0.shape[0]) + e.obs_mask[x0]) for e in self.experts]

    @torch.no_grad()
    def expert_filter(self, x, a):
        """Causal filtering of both experts on one walk. expert_beliefs: [T, N_k]; channel_log_p: log p_k of the
        next channel class [T-1]; joint_log_p: joint readout log p(x_{t+1}) [T-1]."""
        X = torch.as_tensor(np.asarray(x, dtype=np.int64))[:, None]; Aa = torch.as_tensor(np.asarray(a, dtype=np.int64))
        lf = self.init_expert_beliefs(X[0])
        logs_T = [e.log_T() for e in self.experts]
        beliefs = [[l[0]] for l in lf]; chan_lp = [[], []]
        for t in range(len(Aa)):
            new = []
            for k, (e, l, lT) in enumerate(zip(self.experts, lf, logs_T)):
                pred, nf = filter_step(e, l, Aa[t:t + 1], X[t + 1], lT)
                chan_lp[k].append(float(channel_log_prob(e, pred)[0, e.chan_of[X[t + 1, 0]]]))
                new.append(nf); beliefs[k].append(nf[0])
            lf = new
        cl = [np.asarray(c) for c in chan_lp]
        return dict(expert_beliefs=[torch.stack(b).exp().numpy() for b in beliefs], channel_log_p=cl,
                    joint_log_p=cl[0] + cl[1])

    def expert_channel_nll(self, X, A):
        """Mean of the experts' own next-channel-class NLLs (the pretraining objective), summed over experts."""
        lf = self.init_expert_beliefs(X[:, 0]); logs_T = [e.log_T() for e in self.experts]
        rows = torch.arange(X.shape[0]); total = 0.
        for t in range(A.shape[1]):
            new = []
            for e, l, lT in zip(self.experts, lf, logs_T):
                pred, nf = filter_step(e, l, A[:, t], X[:, t + 1], lT)
                total = total - channel_log_prob(e, pred)[rows, e.chan_of[X[:, t + 1]]].sum()
                new.append(nf)
            lf = new
        return total / (X.shape[0] * A.shape[1])


def channel_log_prob(layer, log_pred):
    """log P(channel class of x_{t+1} = o) for o = 0, 1, 2: [B, 3]."""
    return torch.logsumexp(log_pred[:, None, :] + layer.chan_mask[None], dim=-1)


def joint_obs_log_prob(layers, log_preds):
    """Joint readout over the raw vocabulary: log p(x) = log p_row(r(x)) + log p_col(c(x)): [B, n_obs]."""
    return sum(channel_log_prob(l, p)[:, l.chan_of] for l, p in zip(layers, log_preds))


# --------------------------------------------------------------------------- distributed representation (diagnostic)
def distributed_beliefs(*beliefs):
    """Diagnostic distributed state of the whole stack: the outer product of the per-layer filtered beliefs
    (row expert, column expert, composer, ...) per step, [T, prod N_l]. A soft assignment over layer-state
    tuples; it is not a model belief (the layers are not independent) and has no transition tensor."""
    out = np.asarray(beliefs[0], dtype=float)
    for b in beliefs[1:]:
        b = np.asarray(b, dtype=float)
        out = (out[:, :, None] * b[:, None, :]).reshape(len(out), -1)
    return out


def fit_decoder(cal_beliefs, cal_positions, n_cells):
    """Calibration-fitted soft decoder P(cell | state) [D, n_cells] from soft occupancy counts; states never
    occupied on calibration decode to nothing (zero row). Never fitted on the evaluation walks."""
    B = np.asarray(cal_beliefs, dtype=float)
    C = np.zeros((B.shape[1], n_cells))
    np.add.at(C.T, np.asarray(cal_positions), B)
    mass = C.sum(1, keepdims=True)
    return np.divide(C, mass, out=np.zeros_like(C), where=mass > 0)
