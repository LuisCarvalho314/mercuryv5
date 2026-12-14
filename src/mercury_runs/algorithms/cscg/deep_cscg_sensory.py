"""Deep-CSCG Phase 13: four single-sensor experts (north, south, east, west) and an output CSCG.

Sensory channels (levels 22/23 open rectangles; raw observation = [N, E, S, W] wall bits, 1 = open). Each expert reads
ONE binary sensor, class 0 = wall, class 1 = open; it is never told which spatial axis it belongs to. Clones are
grouped by class (wall clones first). Expert order everywhere: north, south, east, west.

First layer. Expert e is a grad-CSCG over its 2-symbol channel (deep_cscg_factor.factor_layer with 2 classes): its
observation mask is indexed by the raw observation, M_e[x, j] = 0 iff o_e(j) = s_e(x), so filtering is
  b_{e,t+1} propto (T_e^{a_t T} b_{e,t}) * exp M_e[x_{t+1}],
causal, with its own persistent belief. Experts do not communicate.

Independent product (no second layer). b_prod = b_N (x) b_S (x) b_E (x) b_W, T_prod^a = (x)_e T_e^a (never
materialised in training or filtering; kron_tensor_all exists for evaluation diagnostics only). Predictive over all
16 binary sensor vectors:  p_prod(v) = prod_e p_e(v_e),  p_e(o) = sum_{j: o_e(j) = o} (T_e^{a_t T} b_{e,t})_j.
  unrestricted  -log p_prod(x_{t+1})  (= sum of the experts' own next-sensor NLLs; impossible vectors keep their mass)
  compatible    p_prod restricted to the valid raw vocabulary X_valid and renormalised by
                Z = sum_{x in X_valid} p_prod(x);  removed mass = 1 - Z.

Output CSCG (MultiComposer). The existing continuous composer (gaussian_obs) generalised from two to any number of
expert blocks: input h_t = [b_N; b_S; b_E; b_W], prototypes mu_m = per-expert softmax blocks over the clones of the
expert compatible with the prototype's raw class, Gaussian evidence -||h - mu_m||^2 / 2 s2, fixed clone -> prototype
map (round robin), raw-observation anchoring, action-conditioned transitions, causal filtering. With two experts it
is exactly deep_cscg_composer.Composer('gaussian_obs', compat=...) (tested).
"""
from __future__ import annotations

import math
from functools import reduce

import numpy as np
import torch

from .deep_cscg import Layer, initial_logits
from .deep_cscg_composer import Composer, round_robin
from .deep_cscg_factor import channel_log_prob, factor_layer, oracle_tensors
from .deep_cscg_jepa import filter_step
from .torch_gradient import NEG_INF

SENSORS = ("north", "south", "east", "west")
BIT = dict(north=0, east=1, south=2, west=3)            # index in the raw [N, E, S, W] vector
AXIS = dict(north=0, south=0, east=1, west=1)            # 0: row (vertical), 1: column (horizontal) -- evaluation only
OPPOSING = ((0, 1), (2, 3))                              # (north, south), (east, west)


# --------------------------------------------------------------------------- channels
def sensor_maps(vocabulary):
    """Raw observation index -> sensor class (0 wall, 1 open) for north, south, east, west."""
    v = np.asarray(vocabulary)
    return [(v[:, BIT[s]] != 0).astype(np.int64) for s in SENSORS]


def sensor_coordinates(positions, cell_obs, maps):
    """Per sensor: the coordinate values along its axis ordered as its clones (class, then coordinate), and the class
    of each. Raises if a coordinate carries both classes (the sensor would not be a function of the coordinate)."""
    positions = np.asarray(positions); cell_obs = np.asarray(cell_obs)
    out = []
    for e, s in enumerate(SENSORS):
        coord = positions[:, AXIS[s]]; cls = maps[e][cell_obs]
        values = np.unique(coord)
        vcls = []
        for v in values:
            c = np.unique(cls[coord == v])
            if len(c) != 1:
                raise ValueError(f"{s} sensor is not a function of its coordinate")
            vcls.append(int(c[0]))
        vcls = np.asarray(vcls)
        order = np.lexsort((values, vcls))
        out.append(dict(values=values[order], classes=vcls[order], order=order))
    return out


def sensor_clone_counts(positions, cell_obs, maps):
    """Clones per sensor class = number of distinct coordinates carrying it (level 23: N, S [1, 4]; E, W [1, 7]).
    A structural prior: it uses the environment's dimensions."""
    return [np.bincount(c["classes"], minlength=2).tolist() for c in sensor_coordinates(positions, cell_obs, maps)]


def sensor_oracle_tensors(T_cell, positions, cell_obs, maps):
    """Exact per-sensor transition tensors: the row (north, south) or column (east, west) dynamics with clones
    reordered to the expert's clone order (wall coordinate first). Returns (tensors, clone coordinates)."""
    base = oracle_tensors(T_cell, positions)
    coords = sensor_coordinates(positions, cell_obs, maps)
    tensors, clone_coord = [], []
    for e, s in enumerate(SENSORS):
        o = coords[e]["order"]
        tensors.append(base[AXIS[s]][:, o][:, :, o])
        clone_coord.append(o.copy())          # clone k sits at coordinate index o[k] (rows / columns sorted)
    return tensors, clone_coord


def oracle_logits(T):
    return np.log(np.clip(T, 0, None)).clip(min=NEG_INF)


# --------------------------------------------------------------------------- output CSCG
class MultiComposer(Composer):
    """Continuous Gaussian composer (gaussian_obs) over any number of expert blocks. compat[e][x, j]: clone j of
    expert e can be active under raw observation x. Methods take the expert log beliefs as separate positional
    arguments (lb_1, ..., lb_E), matching Composer's two-expert signatures."""

    def __init__(self, compat, n_obs, n_actions, seed, *, clone_counts, proto_counts, sigma2=0.5, pseudocount=0.002):
        torch.nn.Module.__init__(self)
        self.kind, self.n_obs, self.sigma2 = "gaussian_obs", int(n_obs), float(sigma2)
        compat = [np.asarray(c, dtype=bool) for c in compat]
        self.sizes = [int(c.shape[1]) for c in compat]
        self.n1, self.n2 = self.sizes[0], int(sum(self.sizes[1:]))
        clone_counts, proto_counts = np.asarray(clone_counts), np.asarray(proto_counts)
        clone_obs = np.repeat(np.arange(n_obs), clone_counts)
        proto_obs = np.repeat(np.arange(n_obs), proto_counts)
        clone_proto = round_robin(clone_counts, proto_counts)
        self.K, self.P = len(clone_obs), len(proto_obs)
        self.register_buffer("clone_obs", torch.as_tensor(clone_obs))
        self.register_buffer("proto_obs", torch.as_tensor(proto_obs))
        self.register_buffer("clone_proto", torch.as_tensor(clone_proto))
        self.register_buffer("obs_mask", torch.as_tensor(np.where(clone_obs[None] == np.arange(n_obs)[:, None], 0., NEG_INF)))
        self.W = torch.nn.Parameter(torch.as_tensor(initial_logits([seed, 0], n_actions, self.K, pseudocount)))
        self.register_buffer("mask_mu", torch.as_tensor(np.concatenate([np.where(c[proto_obs], 0., NEG_INF) for c in compat], 1)))
        self.theta = torch.nn.Parameter(torch.as_tensor(
            np.log(np.random.RandomState([seed, 4]).rand(self.P, sum(self.sizes)) + pseudocount)))

    def mu(self):
        z = self.theta + self.mask_mu
        return torch.cat([torch.softmax(b, -1) for b in torch.split(z, self.sizes, dim=1)], dim=1)

    def features(self, *lbs):
        return torch.cat([lb.exp() for lb in lbs], dim=-1)

    def log_proto_evidence(self, *args):
        lbs, mu = args[:-1], args[-1]
        h = self.features(*lbs)
        return -((h[:, None, :] - mu[None]) ** 2).sum(-1) / (2 * self.sigma2)

    def log_evidence(self, *args):
        lbs, params = args[:-1], args[-1]
        return self.log_proto_evidence(*lbs, params["mu"])[:, self.clone_proto]

    def update(self, log_pred, *args):
        lbs, x, params = args[:-2], args[-2], args[-1]
        e = self.log_evidence(*lbs, params) + self.obs_mask[x]
        return Layer.normalise(torch.maximum(log_pred + e, torch.tensor(2 * NEG_INF, dtype=log_pred.dtype)))

    def init(self, *args):
        lbs, x, params = args[:-2], args[-2], args[-1]
        prior = torch.full((lbs[0].shape[0], self.K), -math.log(self.K), dtype=lbs[0].dtype)
        return self.update(prior, *lbs, x, params)


# --------------------------------------------------------------------------- model
class SensoryModel(torch.nn.Module):
    """Four single-sensor experts and an optional output CSCG (composer_kwargs=None: product only)."""

    def __init__(self, vocabulary, n_actions, seed, counts, composer_kwargs=None, fixed_experts=False, expert_logits=None):
        super().__init__()
        self.fixed_experts = bool(fixed_experts); self.frozen_experts = False
        maps = sensor_maps(vocabulary)
        self.n_obs = len(vocabulary)
        layers = []
        for e in range(len(SENSORS)):
            W = expert_logits[e] if expert_logits is not None else initial_logits([seed, e + 1], n_actions, int(sum(counts[e])))
            layers.append(factor_layer(W, counts[e], maps[e]))
        self._experts = torch.nn.ModuleList(layers)
        # sensor class of every valid raw observation, [n_obs, 4]
        self.register_buffer("valid_classes", torch.as_tensor(np.stack(maps, 1)))
        self.composer = None
        if composer_kwargs is not None:
            compat = [(l.obs_mask == 0).numpy() for l in layers]
            self.composer = MultiComposer(compat, self.n_obs, n_actions, seed, **composer_kwargs)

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
        if self.composer is not None:
            g["composer_transition"] = [self.composer.W]; g["prototypes"] = [self.composer.theta]
        return g

    def parameter_counts(self):
        """Transition entries of every expert (frozen included: they are stored and used at inference) plus the
        composer's transitions and free prototype entries. Observation-only arms do not use the experts."""
        experts = {s: int(e.W.numel()) for s, e in zip(SENSORS, self.experts)}
        ne = 0 if self.fixed_experts else sum(experts.values())
        comp = self.composer.parameter_counts() if self.composer is not None else dict(composer_transition=0, composer_emission=0)
        total = ne + comp["composer_transition"] + comp["composer_emission"]
        trainable = comp["composer_transition"] + comp["composer_emission"] + (ne if self.experts_trainable else 0)
        return dict(**{f"expert_{s}": v for s, v in experts.items()}, expert_transition=ne, **comp,
                    transition=ne + comp["composer_transition"], total=total, trainable=trainable, frozen=total - trainable)

    # ---------------------------------------------------------------- expert inference
    def init_expert_beliefs(self, x0):
        x0 = torch.as_tensor(x0)
        return [Layer.normalise(e.prior(x0.shape[0]) + e.obs_mask[x0]) for e in self.experts]

    def expert_nll(self, X, A, experts=None):
        """Mean over transitions of sum_e -log p_e(s_e(x_{t+1}) | h_t^e, a_t) (the first-layer pretraining objective,
        L_layer1 = sum_e L_e); `experts` restricts the sum."""
        idx = range(len(self.experts)) if experts is None else experts
        lf = self.init_expert_beliefs(X[:, 0]); logs_T = [e.log_T() for e in self.experts]
        rows = torch.arange(X.shape[0]); total = 0.
        for t in range(A.shape[1]):
            new = []
            for k, (e, l, lT) in enumerate(zip(self.experts, lf, logs_T)):
                pred, nf = filter_step(e, l, A[:, t], X[:, t + 1], lT)
                if k in idx:
                    total = total - channel_log_prob(e, pred)[rows, e.chan_of[X[:, t + 1]]].sum()
                new.append(nf)
            lf = new
        return total / (X.shape[0] * A.shape[1])

    def expert_channel_nll(self, X, A):
        """Name used by deep_cscg_composer.gradient_alignment (separable: each expert's gradient is its own L_e's)."""
        return self.expert_nll(X, A)

    @torch.no_grad()
    def expert_filter(self, x, a):
        """Causal filtering of the four experts on one walk.
        expert_beliefs [T, N_e] filtered; expert_predicted [T-1, N_e] one-step predictions (before x_{t+1});
        sensor_log_p [4][T-1] log p_e(s_e(x_{t+1})); sensor_probs [T-1, 4] p_e(open);
        unrestricted_log_p / compatible_log_p [T-1]; removed_mass [T-1] (= 1 - Z)."""
        X = torch.as_tensor(np.asarray(x, dtype=np.int64))[:, None]; Aa = torch.as_tensor(np.asarray(a, dtype=np.int64))
        lf = self.init_expert_beliefs(X[0]); logs_T = [e.log_T() for e in self.experts]
        beliefs = [[l[0]] for l in lf]; preds = [[] for _ in lf]; chan = []
        for t in range(len(Aa)):
            new, lps = [], []
            for k, (e, l, lT) in enumerate(zip(self.experts, lf, logs_T)):
                pred, nf = filter_step(e, l, Aa[t:t + 1], X[t + 1], lT)
                lps.append(channel_log_prob(e, pred)[0]); preds[k].append(pred[0])
                new.append(nf); beliefs[k].append(nf[0])
            chan.append(torch.stack(lps)); lf = new
        C = torch.stack(chan)                                                     # [T-1, 4, 2] log p_e(class)
        r = product_readout(C, self.valid_classes, X[1:, 0])
        return dict(expert_beliefs=[torch.stack(b).exp().numpy() for b in beliefs],
                    expert_predicted=[torch.stack(p).exp().numpy() for p in preds],
                    sensor_log_p=[v.numpy() for v in r["sensor_log_p"].T], sensor_probs=C[..., 1].exp().numpy(),
                    unrestricted_log_p=r["unrestricted"].numpy(), compatible_log_p=r["compatible"].numpy(),
                    removed_mass=r["removed_mass"].numpy(), joint_log_p=r["unrestricted"].numpy())


# --------------------------------------------------------------------------- product readouts
def product_readout(chan_log_p, valid_classes, x_next):
    """chan_log_p [B, E, 2] experts' predictive log p_e(class); valid_classes [n_obs, E]; x_next [B] raw index.
    Returns sensor_log_p [B, E], unrestricted / compatible log p(x_next) [B], removed_mass [B] and the full
    unrestricted log-distribution over all 2^E sensor vectors [B, 2^E] (vector v <-> index sum_e v_e 2^(E-1-e))."""
    B, E, _ = chan_log_p.shape
    vc = torch.as_tensor(valid_classes)
    sens = torch.gather(chan_log_p, 2, vc[x_next][:, :, None])[..., 0]                         # [B, E]
    unrestricted = sens.sum(-1)
    valid = torch.stack([chan_log_p[:, e, vc[:, e]] for e in range(E)], 0).sum(0)             # [B, n_obs]
    log_z = torch.logsumexp(valid, -1)
    return dict(sensor_log_p=sens, unrestricted=unrestricted, compatible=unrestricted - log_z,
                removed_mass=-torch.expm1(log_z).clamp(max=1.), log_z=log_z)


def unrestricted_distribution(chan_log_p):
    """log p_prod(v) for all 2^E binary vectors [B, 2^E] (index = binary number, expert 0 most significant)."""
    E = chan_log_p.shape[1]
    bits = torch.as_tensor(np.array([[(i >> (E - 1 - e)) & 1 for e in range(E)] for i in range(2 ** E)]))
    return torch.stack([chan_log_p[:, e, bits[:, e]] for e in range(E)], 0).sum(0)


def product_beliefs(beliefs):
    """Cartesian-product joint [n, prod N_e] of per-expert beliefs [n, N_e] (np.kron order, expert 0 slowest)."""
    return reduce(lambda u, v: (u[:, :, None] * v[:, None, :]).reshape(len(u), -1), [np.asarray(b, float) for b in beliefs])


def kron_tensor_all(tensors):
    """Dense Cartesian-product transition tensor (x)_e T_e^a [A, prod N_e, prod N_e]. Evaluation diagnostics only."""
    return np.stack([reduce(np.kron, [T[a] for T in tensors]) for a in range(tensors[0].shape[0])])


def factorised_open_loop(beliefs, tensors, actions):
    """Propagate every expert by its own T for the action sequences [n, h] (no observations); returns per-expert
    predicted beliefs. The product of these equals propagation of the product by (x)_e T_e (tested)."""
    out = []
    for b, T in zip(beliefs, tensors):
        b = np.asarray(b, float).copy()
        for k in range(actions.shape[1]):
            b = np.einsum("nk,nkl->nl", b, T[actions[:, k]])
        out.append(b)
    return out


# --------------------------------------------------------------------------- latent consistency
def coordinate_map(cal_beliefs, cal_coords, n_coords):
    """Calibration hard map clone -> coordinate (majority of soft occupancy); -1 for clones never occupied."""
    B = np.asarray(cal_beliefs, float)
    C = np.zeros((B.shape[1], n_coords)); np.add.at(C.T, np.asarray(cal_coords), B)
    return np.where(C.sum(1) > 0, C.argmax(1), -1)


def coordinate_beliefs(beliefs, clone_coord, n_coords):
    M = np.zeros((len(clone_coord), n_coords))
    ok = np.asarray(clone_coord) >= 0
    M[np.flatnonzero(ok), np.asarray(clone_coord)[ok]] = 1.
    return np.asarray(beliefs, float) @ M


def inconsistency(beliefs, clone_coords, n_coords):
    """Probability mass of the independent product on inconsistent latent configurations: per opposing pair,
    1 - sum_c q_i(c) q_j(c) with q_e the expert's belief mapped to coordinates (clones without a coordinate never
    agree); 'any' = 1 - prod over pairs of the agreement. beliefs: list of 4 [T, N_e]; n_coords: (rows, cols)."""
    out, agree_all = {}, 1.
    for (i, j), name, n in zip(OPPOSING, ("vertical", "horizontal"), n_coords):
        qi = coordinate_beliefs(beliefs[i], clone_coords[i], n); qj = coordinate_beliefs(beliefs[j], clone_coords[j], n)
        agree = (qi * qj).sum(1)
        out[name] = 1. - agree; agree_all = agree_all * agree
        out[f"{name}_unmapped"] = 2. - qi.sum(1) - qj.sum(1)
    out["any"] = 1. - agree_all
    return out


def exact_cell_filter(T_cell, cell_obs, x, a):
    """Exact physical posterior over cells given the full raw observations (uniform initial distribution): [T, cells]."""
    lik = (np.asarray(cell_obs)[None] == np.asarray(x)[:, None]).astype(float)
    b = lik[0] / lik[0].sum(); out = [b]
    for t, act in enumerate(a):
        b = (b @ T_cell[act]) * lik[t + 1]; b = b / b.sum(); out.append(b)
    return np.stack(out)


def consistent_cell_posterior(beliefs, clone_coords, positions):
    """Product posterior conditioned on consistency, mapped to cells: q(cell) propto q_N(r) q_S(r) q_E(c) q_W(c)."""
    positions = np.asarray(positions)
    rows, cols = np.unique(positions[:, 0]), np.unique(positions[:, 1])
    ri = np.searchsorted(rows, positions[:, 0]); ci = np.searchsorted(cols, positions[:, 1])
    q = [coordinate_beliefs(b, c, len(rows) if AXIS[s] == 0 else len(cols)) for b, c, s in zip(beliefs, clone_coords, SENSORS)]
    p = q[0][:, ri] * q[1][:, ri] * q[2][:, ci] * q[3][:, ci]
    z = p.sum(1, keepdims=True)
    return np.divide(p, z, out=np.zeros_like(p), where=z > 0)
