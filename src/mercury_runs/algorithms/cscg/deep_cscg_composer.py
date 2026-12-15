"""Deep-CSCG-JEPA with a CSCG composer: two discrete grad-CSCG experts (layer 1) whose filtered beliefs
are the observations of a second-layer CSCG (the composer), trained end to end with pure JEPA on the
composer's latent space.

Composer kinds
  gaussian_obs   continuous CSCG, observation-constrained: clone k -> prototype e_c(k) -> N(h; mu_m, s2 I),
                 each prototype belongs to one raw observation class and the composer filter also applies
                 the raw mask M_t(k) = 1[o_c(k) = x_t]. mu_m = [mu_m1; mu_m2], each block a softmax over the
                 expert clones of the prototype's class (the support of every filtered expert belief there).
  gaussian_free  continuous CSCG, unconstrained: prototypes are full-simplex blocks, no raw-observation
                 association, no mask (no raw-observation semantics; no raw observation NLL).
  gaussian_obs_prod  as gaussian_obs, but the continuous observation is the Cartesian product h = b1 (x) b2, stored on
                 the emission-compatible clone pairs (incompatible pairs have exactly zero filtered mass, so this is
                 the full product). Each prototype is a probability vector over the compatible pairs of its class.
                 mu_m . h = b1^T W_m b2 with W_m[i, j] = mu_m(i, j): bilinear evidence.
  pair_product   discrete composer over fixed-product experts (the Deep-CSCG 'product' output layer):
                 one clone per compatible pair, evidence b1(i) b2(j), raw mask.

Filtering (log space): bar b_t = T_c[a_{t-1}]^T b_{t-1};  b_t = Norm[bar b_t * l_t * M_t].
JEPA: KL(sg[q_{t+1}] || p_{t+1}), p_{t+1} = T_c[a_t]^T b_t (student causal composer belief, built from expert
beliefs that saw x_{<=t} only); q_{t+1} = teacher composer posterior from forward-backward over the window plus
lookahead, with continuous evidence from the teacher experts' filtered beliefs. One EMA teacher of every
parameter (experts' and composer's T as probabilities, prototype means as probabilities).

Gaussian evidence is log-linear in h up to a term shared by all prototypes:
  -||h - mu_m||^2 / 2s2 = (mu_m . h)/s2 - ||mu_m||^2/2s2 - ||h||^2/2s2,
i.e. a constrained affine map (rows mu_m/s2 on the belief simplices, bias tied to the norm) shared by the
clones of a prototype -- the same per-step family as softmax(W h + c), so any difference from stateless
projections comes from the recurrent prior, prototype tying and the mask, not from 'Gaussianity'.

Objectives (train_composer(objective=...)):
  jepa  as above.
  nll   causal next-observation NLL of the composer: p(x_{t+1}) = sum_{k: o_c(k) = x_{t+1}} (T_c[a_t]^T b_t)(k),
        b_t built from expert beliefs that saw x_{<=t} only; no teacher, no EMA. Raw-anchored kinds only.
fixed_experts=True replaces both experts' beliefs by observation-only (uniform over C_k(x_t)) vectors during
training and inference (control: the composer can only use observation identity).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from .deep_cscg import DeepCSCG, Layer, NumericalInstabilityError, compatible_pairs, initial_logits, segments
from .deep_cscg_jepa import JepaConfig, effective_clones, filter_step, init_beliefs, teacher_smooth
from .torch_gradient import NEG_INF

KINDS = ("gaussian_obs", "gaussian_free", "pair_product", "gaussian_obs_prod")


def round_robin(counts_clones, counts_protos):
    """Clone -> prototype map inside each class: clone j of class o -> j mod m(o)-th prototype of o."""
    out, offset = [], 0
    for c, m in zip(counts_clones, counts_protos):
        if c and not m:
            raise ValueError("a class with clones needs at least one prototype")
        out.extend(offset + (np.arange(c) % m) if c else [])
        offset += m
    return np.asarray(out, dtype=np.int64)


class Composer(torch.nn.Module):
    def __init__(self, kind, obs1, obs2, n_obs, n_actions, seed, *, clone_counts=None, proto_counts=None,
                 n_protos=None, n_clones=None, sigma2=0.5, pseudocount=0.002, compat=None):
        """compat: optional pair of boolean [n_obs, N_k] matrices, compat_k[x, j] = expert k's clone j can be
        active under raw observation x. Default: o_k(j) = x (experts over the raw vocabulary); factorised
        experts over their own sensory channels pass their channel compatibility."""
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        self.kind, self.n_obs, self.sigma2 = kind, int(n_obs), float(sigma2)
        obs1, obs2 = np.asarray(obs1), np.asarray(obs2)
        self.n1, self.n2 = len(obs1), len(obs2)
        self.register_buffer("obs1", torch.as_tensor(obs1)); self.register_buffer("obs2", torch.as_tensor(obs2))
        default = compat is None
        if default:
            compat = tuple(np.arange(n_obs)[:, None] == o[None] for o in (obs1, obs2))
        compat = tuple(np.asarray(c, dtype=bool) for c in compat)
        if kind == "pair_product":
            pairs = compatible_pairs(obs1, obs2)
            self.register_buffer("pairs", torch.as_tensor(pairs))
            clone_obs = obs1[pairs[:, 0]]
            clone_proto = np.arange(len(pairs))
            proto_obs = clone_obs.copy()
        elif kind in ("gaussian_obs", "gaussian_obs_prod"):
            clone_counts, proto_counts = np.asarray(clone_counts), np.asarray(proto_counts)
            clone_obs = np.repeat(np.arange(n_obs), clone_counts)
            proto_obs = np.repeat(np.arange(n_obs), proto_counts)
            clone_proto = round_robin(clone_counts, proto_counts)
        else:
            clone_obs = np.full(int(n_clones), -1)
            proto_obs = np.full(int(n_protos), -1)
            clone_proto = np.arange(int(n_clones)) % int(n_protos)
        self.K, self.P = len(clone_obs), len(proto_obs)
        self.register_buffer("clone_obs", torch.as_tensor(clone_obs))
        self.register_buffer("proto_obs", torch.as_tensor(proto_obs))
        self.register_buffer("clone_proto", torch.as_tensor(clone_proto))
        mask = np.where((clone_obs[None] == np.arange(n_obs)[:, None]) | (clone_obs[None] < 0), 0., NEG_INF)
        self.register_buffer("obs_mask", torch.as_tensor(mask))                 # [n_obs, K]
        self.W = torch.nn.Parameter(torch.as_tensor(initial_logits([seed, 0], n_actions, self.K, pseudocount)))
        if kind == "gaussian_obs_prod":
            if default:
                pairs = compatible_pairs(obs1, obs2); pair_obs = obs1[pairs[:, 0]]
            else:     # every (i, j) jointly compatible with some raw observation, ordered by observation, i, j
                pairs, pair_obs = [], []
                for x in range(n_obs):
                    for i in np.flatnonzero(compat[0][x]):
                        for j in np.flatnonzero(compat[1][x]):
                            pairs.append((i, j)); pair_obs.append(x)
                pairs, pair_obs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2), np.asarray(pair_obs)
                if len({tuple(q) for q in pairs.tolist()}) != len(pairs):
                    raise ValueError("a clone pair is compatible with several raw observations")
            self.register_buffer("pairs", torch.as_tensor(pairs))
            self.register_buffer("mask_mu", torch.as_tensor(np.where(proto_obs[:, None] == pair_obs[None], 0., NEG_INF)))
            self.theta = torch.nn.Parameter(torch.as_tensor(
                np.log(np.random.RandomState([seed, 4]).rand(self.P, len(pairs)) + pseudocount)))
        elif kind != "pair_product":
            def block_mask(k):
                if kind == "gaussian_free":
                    return np.zeros((self.P, compat[k].shape[1]))
                return np.where(compat[k][proto_obs], 0., NEG_INF)
            self.register_buffer("mask_mu", torch.as_tensor(np.concatenate([block_mask(0), block_mask(1)], 1)))
            self.theta = torch.nn.Parameter(torch.as_tensor(
                np.log(np.random.RandomState([seed, 4]).rand(self.P, self.n1 + self.n2) + pseudocount)))

    # ------------------------------------------------------------------ parameters
    @property
    def continuous(self):
        return self.kind != "pair_product"

    def log_T(self):
        return torch.log_softmax(self.W, dim=-1)

    def mu(self):
        """Prototype means [P, n1 + n2]: each expert block a probability vector on its admissible clones."""
        z = self.theta + self.mask_mu
        if self.kind == "gaussian_obs_prod":
            return torch.softmax(z, -1)
        return torch.cat([torch.softmax(z[:, :self.n1], -1), torch.softmax(z[:, self.n1:], -1)], dim=1)

    def params(self):
        out = dict(log_T=self.log_T())
        if self.continuous:
            out["mu"] = self.mu()
        return out

    @torch.no_grad()
    def ema_state(self):
        return {k: (v.exp() if k == "log_T" else v).detach().clone() for k, v in self.params().items()}

    @staticmethod
    def as_params(state):
        return {("log_T" if k == "log_T" else k): (torch.log(v).clamp_min(NEG_INF) if k == "log_T" else v)
                for k, v in state.items()}

    def parameter_counts(self):
        transition = int(self.W.numel())
        emission = int((self.mask_mu == 0).sum()) if self.continuous else 0
        return dict(composer_transition=transition, composer_emission=emission)

    # ------------------------------------------------------------------ inference
    def features(self, lb1, lb2):
        """The continuous composer observation h: concatenation, or the product on compatible pairs."""
        if self.kind == "gaussian_obs_prod":
            return (lb1[:, self.pairs[:, 0]] + lb2[:, self.pairs[:, 1]]).exp()
        return torch.cat([lb1.exp(), lb2.exp()], dim=-1)

    def log_proto_evidence(self, lb1, lb2, mu):
        """Per prototype log N(h; mu_m, s2 I) up to the shared constant: [B, P]."""
        h = self.features(lb1, lb2)
        d2 = ((h[:, None, :] - mu[None]) ** 2).sum(-1)
        return -d2 / (2 * self.sigma2)

    def log_evidence(self, lb1, lb2, params):
        """Composer clone log-evidence [B, K] from expert log beliefs (no raw mask)."""
        if self.kind == "pair_product":
            return lb1[:, self.pairs[:, 0]] + lb2[:, self.pairs[:, 1]]
        return self.log_proto_evidence(lb1, lb2, params["mu"])[:, self.clone_proto]

    def update(self, log_pred, lb1, lb2, x, params):
        e = self.log_evidence(lb1, lb2, params) + self.obs_mask[x]
        return Layer.normalise(torch.maximum(log_pred + e, torch.tensor(2 * NEG_INF, dtype=log_pred.dtype)))

    def predict(self, log_b, action, log_T):
        return torch.logsumexp(log_b[:, :, None] + log_T[action], dim=1)

    def init(self, lb1, lb2, x, params):
        prior = torch.full((lb1.shape[0], self.K), -math.log(self.K), dtype=lb1.dtype)
        return self.update(prior, lb1, lb2, x, params)

    def obs_log_prob(self, log_pred):
        """Raw-observation predictive of the composer (defined for raw-anchored kinds only): [B, n_obs]."""
        if self.kind == "gaussian_free":
            return None
        return torch.logsumexp(log_pred[:, None, :] + self.obs_mask[None], dim=-1)


class ComposerModel(torch.nn.Module):
    def __init__(self, n_obs, n_actions, seed, expert_clones, kind, fixed_experts=False, **composer_kwargs):
        super().__init__()
        self.fixed_experts = bool(fixed_experts)
        self.experts_model = DeepCSCG("readout_product", n_obs, n_actions, seed, expert_clones=[expert_clones] * 2)
        e = self.experts_model.experts
        self.composer = Composer(kind, e[0].clone_obs.numpy(), e[1].clone_obs.numpy(), n_obs, n_actions, seed,
                                 **composer_kwargs)

    @property
    def experts(self):
        return self.experts_model.experts

    def init_expert_beliefs(self, x0):
        return init_beliefs(self.experts_model, x0)

    def expert_filter(self, x, a):
        from .deep_cscg import filter_walk
        return filter_walk(self.experts_model, x, a)

    @property
    def experts_trainable(self):
        return not self.fixed_experts and not getattr(self, "frozen_experts", False)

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
        out = {} if self.fixed_experts else {f"expert{k + 1}": int(e.W.numel()) for k, e in enumerate(self.experts)}
        out.update(self.composer.parameter_counts())
        out["total"] = sum(out.values())
        return out


# --------------------------------------------------------------------------- teacher smoothing
@torch.no_grad()
def smooth_with_evidence(composer, log_T, log_h0, log_E, A):
    """Forward-backward for the composer. log_h0: posterior at step 0 [B, K]; log_E[u] (u = 1..n) evidence
    incl. raw mask [n, B, K] (log_E[0] unused); A [B, n]. Returns log posteriors [n+1, B, K], filters."""
    n = A.shape[1]
    alpha = [log_h0]
    for u in range(n):
        alpha.append(Layer.normalise(composer.predict(alpha[-1], A[:, u], log_T) + log_E[u + 1]))
    beta = [torch.zeros_like(log_h0)]
    for u in reversed(range(n)):
        b = torch.logsumexp(log_T[A[:, u]] + (log_E[u + 1] + beta[0])[:, None, :], dim=-1)
        beta.insert(0, b - torch.logsumexp(b, dim=-1, keepdim=True))
    return torch.stack([Layer.normalise(a + b) for a, b in zip(alpha, beta)]), torch.stack(alpha)


# --------------------------------------------------------------------------- objective
def composer_terms(composer, log_p, log_q, x_next):
    rows = torch.arange(x_next.shape[0])
    q = log_q.exp()
    loss = torch.where(q > 0, q * (log_q - log_p), torch.zeros_like(q)).sum(-1)
    out = dict(loss=loss)
    obs = composer.obs_log_prob(log_p)
    if obs is not None:
        log_px = obs[rows, x_next]
        out.update(latent_kl=loss + log_px, nll_composer=-log_px)
    return out


def window_loss(model, log_f, log_c, teacher, t_state, X, A, w0, w1, lookahead):
    """t_state: dict(experts=[log filter], composer=log filter) carried teacher filters at w0."""
    comp, ls = model.composer, list(model.experts)
    B, L = X.shape
    e = min(w1 + lookahead, L - 1)
    t_params = Composer.as_params(teacher["composer"])
    with torch.no_grad():
        t_alpha = []
        for k, layer in enumerate(ls):
            _, alpha = teacher_smooth(layer, torch.log(teacher["experts"][k]).clamp_min(NEG_INF), t_state["experts"][k],
                                      X[:, w0:e + 1], A[:, w0:e])
            t_alpha.append(alpha)                                           # teacher expert filters, [n+1, B, N_k]
        log_E = torch.stack([comp.log_evidence(t_alpha[0][u], t_alpha[1][u], t_params) + comp.obs_mask[X[:, w0 + u]]
                             for u in range(e - w0 + 1)])
        log_q, c_alpha = smooth_with_evidence(comp, t_params["log_T"], t_state["composer"], log_E, A[:, w0:e])
    new_t_state = dict(experts=[a[w1 - w0] for a in t_alpha], composer=c_alpha[w1 - w0])
    params = comp.params()
    logs_T = [layer.log_T() for layer in ls]
    total, sums = 0., {}
    occ_c = torch.zeros(comp.K, dtype=torch.float64)
    occ_e = [torch.zeros(layer.n_states, dtype=torch.float64) for layer in ls]
    for t in range(w0, w1):
        new_f = expert_beliefs(model, log_f, A[:, t], X[:, t + 1], logs_T)
        log_p = comp.predict(log_c, A[:, t], params["log_T"])             # student: x_{<=t}, h_{<=t} only
        terms = composer_terms(comp, log_p, log_q[t + 1 - w0], X[:, t + 1])
        total = total + terms["loss"].sum()
        log_c = comp.update(log_p, new_f[0], new_f[1], X[:, t + 1], params)
        log_f = new_f
        with torch.no_grad():
            for name, v in terms.items():
                sums[name] = sums.get(name, 0.) + float(v.sum())
            qq = log_q[t + 1 - w0].exp()
            sums["teacher_entropy"] = sums.get("teacher_entropy", 0.) + float(-(qq * torch.where(qq > 0, log_q[t + 1 - w0], torch.zeros_like(qq))).sum())
            pc = log_c.exp(); occ_c += pc.sum(0)
            sums["student_entropy"] = sums.get("student_entropy", 0.) + float(-(pc * torch.where(pc > 0, log_c, torch.zeros_like(pc))).sum())
            for k, nf in enumerate(new_f):
                occ_e[k] += nf.exp().sum(0)
    count = (w1 - w0) * B
    return total / count, sums, log_f, log_c, new_t_state, dict(count=count, occ_c=occ_c, occ_e=occ_e)


def observation_only(layer, x):
    """Uniform belief over C_k(x): observation identity only."""
    return Layer.normalise(layer.obs_mask[x].clone())


def expert_beliefs(model, log_f, action, x_next, logs_T):
    if model.fixed_experts:
        return [observation_only(layer, x_next) for layer in model.experts]
    return [filter_step(layer, lf, action, x_next, lT)[1] for layer, lf, lT in zip(model.experts, log_f, logs_T)]


def nll_window_loss(model, log_f, log_c, X, A, w0, w1):
    """Causal next-observation NLL of the composer over one TBPTT window. At step t the composer prediction
    is formed from b^c_t (which saw x_{<=t} through the experts' beliefs) before any layer sees x_{t+1}."""
    comp, ls = model.composer, list(model.experts)
    if comp.kind == "gaussian_free":
        raise ValueError("the unconstrained composer has no raw-observation predictive")
    B = X.shape[0]; rows = torch.arange(B)
    params = comp.params()
    logs_T = [layer.log_T() for layer in ls]
    total, sums = 0., {}
    occ_c = torch.zeros(comp.K, dtype=torch.float64)
    occ_e = [torch.zeros(layer.n_states, dtype=torch.float64) for layer in ls]
    for t in range(w0, w1):
        log_p = comp.predict(log_c, A[:, t], params["log_T"])
        nll = -comp.obs_log_prob(log_p)[rows, X[:, t + 1]]
        total = total + nll.sum()
        new_f = expert_beliefs(model, log_f, A[:, t], X[:, t + 1], logs_T)
        log_c = comp.update(log_p, *new_f, X[:, t + 1], params)
        log_f = new_f
        with torch.no_grad():
            sums["nll"] = sums.get("nll", 0.) + float(nll.sum())
            pc = log_c.exp(); occ_c += pc.sum(0)
            sums["student_entropy"] = sums.get("student_entropy", 0.) + float(-(pc * torch.where(pc > 0, log_c, torch.zeros_like(pc))).sum())
            for k, nf in enumerate(new_f):
                occ_e[k] += nf.exp().sum(0)
    count = (w1 - w0) * B
    return total / count, sums, log_f, log_c, dict(count=count, occ_c=occ_c, occ_e=occ_e)


def within_class_utilisation(clone_obs, occupancy):
    occ = occupancy.numpy() if torch.is_tensor(occupancy) else np.asarray(occupancy)
    obs = clone_obs.numpy() if torch.is_tensor(clone_obs) else np.asarray(clone_obs)
    fr, w = [], []
    for o in np.unique(obs):
        m = occ[obs == o]
        if m.sum() <= 0:
            continue
        p = m / m.sum(); pp = p[p > 0]
        fr.append(np.exp(-(pp * np.log(pp)).sum()) / len(m)); w.append(m.sum())
    return float(np.average(fr, weights=w))


@torch.no_grad()
def prototype_statistics(comp, mu=None):
    if not comp.continuous:
        return {}
    mu = (mu if mu is not None else comp.mu()).numpy()
    D = np.sqrt(((mu[:, None] - mu[None]) ** 2).sum(-1))
    pobs = comp.proto_obs.numpy()
    same = (pobs[:, None] == pobs[None]) & ~np.eye(len(mu), dtype=bool)
    out = dict(prototype_mean_distance=float(D[~np.eye(len(mu), dtype=bool)].mean()))
    if same.any():
        out["prototype_within_class_mean_distance"] = float(D[same].mean())
        out["prototype_within_class_min_distance"] = float(D[same].min())
        out["prototype_indistinguishable_pairs"] = int((D[same] < 0.05).sum() // 2)
    return out


def train_composer(model, x, a, config: JepaConfig, callback=None, objective="jepa", unfreeze_epoch=None,
                   snapshot_every=None, alignment=False, resume=None, checkpoint=None):
    """objective 'jepa' (EMA teacher, latent KL) or 'nll' (causal next-observation NLL; no teacher). The
    optimiser, windows, segments, epochs and detaching are identical. Returns (history, teacher or None).
    Frozen experts (model.set_frozen(True)) receive no gradient; unfreeze_epoch unfreezes them at that epoch
    (predefined). snapshot_every records expert transition tensors; alignment records the cosine between the
    composer-mediated gradient on each expert and that expert's own channel-NLL gradient (diagnostic only).

    resume / checkpoint (optional, Phase 14): resume = dict(epoch, steps, optimiser, [teacher], elapsed) restores the
    epoch-boundary training state (the caller restores the parameters); checkpoint(state) is called after every
    epoch with that state. Beliefs reset at every epoch start, so this state is complete and a resumed run is
    bit-identical to an uninterrupted one."""
    if objective not in ("jepa", "nll"):
        raise ValueError("objective must be 'jepa' or 'nll'")
    jepa = objective == "jepa"
    torch.set_num_threads(1)
    x = np.asarray(x, dtype=np.int64); a = np.asarray(a, dtype=np.int64)
    if len(a) != len(x) - 1:
        raise ValueError("Actions must be source aligned with length n - 1")
    spans = segments(len(x), config.segment_length)
    X = torch.as_tensor(np.stack([x[s:e] for s, e in spans])); A = torch.as_tensor(np.stack([a[s:e - 1] for s, e in spans]))
    L = X.shape[1]
    if unfreeze_epoch is not None and not getattr(model, "frozen_experts", False):
        raise ValueError("unfreeze_epoch requires frozen experts at the start")
    ls, comp = list(model.experts), model.composer
    optimiser = torch.optim.Adam(model.parameters(), lr=config.learning_rate, betas=config.betas, eps=config.epsilon)
    tau = 2 ** (-1 / config.teacher_half_life)
    with torch.no_grad():
        teacher = dict(experts=[layer.log_T().exp().clone() for layer in ls], composer=comp.ema_state())
    groups = model.parameter_groups()
    history, started, steps, first = [], time.perf_counter(), 0, 0
    if resume is not None:
        if unfreeze_epoch is not None:
            raise ValueError("resume is not supported together with unfreeze_epoch")
        optimiser.load_state_dict(resume["optimiser"])
        teacher = dict(experts=[torch.as_tensor(t).clone() for t in resume["teacher"]["experts"]],
                       composer={k: torch.as_tensor(v).clone() for k, v in resume["teacher"]["composer"].items()})
        steps, first, started = resume["steps"], resume["epoch"], started - resume.get("elapsed", 0.)
    for epoch in range(first, config.epochs):
        unfrozen_at_step = None
        if unfreeze_epoch is not None and epoch == unfreeze_epoch:
            model.set_frozen(False)
            groups = model.parameter_groups()
            unfrozen_at_step = steps
        log_f = model.init_expert_beliefs(X[:, 0])
        if model.fixed_experts:
            log_f = [observation_only(layer, X[:, 0]) for layer in ls]
        with torch.no_grad():
            t_params = Composer.as_params(teacher["composer"])
            t_state = dict(experts=[lf.detach().clone() for lf in log_f],
                           composer=comp.init(*log_f, X[:, 0], t_params))
        log_c = comp.init(*log_f, X[:, 0], comp.params())
        totals, transitions, windows = {}, 0, 0
        grads = {f"grad_{g}": 0. for g in groups}
        occ_c = torch.zeros(comp.K, dtype=torch.float64)
        occ_e = [torch.zeros(layer.n_states, dtype=torch.float64) for layer in ls]
        for w0 in range(0, L - 1, config.window):
            w1 = min(w0 + config.window, L - 1)
            optimiser.zero_grad()
            if jepa:
                loss, sums, log_f, log_c, t_state, stats = window_loss(model, log_f, log_c, teacher, t_state, X, A, w0, w1,
                                                                       config.teacher_lookahead)
            else:
                loss, sums, log_f, log_c, stats = nll_window_loss(model, log_f, log_c, X, A, w0, w1)
            if not torch.isfinite(loss):
                raise NumericalInstabilityError(f"Nonfinite {objective} loss at epoch {epoch}, window {w0}")
            loss.backward()
            for g, params in groups.items():
                if any(p.grad is None or not torch.all(torch.isfinite(p.grad)) for p in params):
                    raise NumericalInstabilityError(f"Missing or nonfinite gradient in {g}")
                grads[f"grad_{g}"] += float(torch.sqrt(sum((p.grad ** 2).sum() for p in params)))
            optimiser.step()
            with torch.no_grad():
                for k, layer in enumerate(ls if jepa else []):
                    teacher["experts"][k] = tau * teacher["experts"][k] + (1 - tau) * layer.log_T().exp()
                if jepa:
                    new = comp.ema_state()
                    teacher["composer"] = {k: tau * v + (1 - tau) * new[k] for k, v in teacher["composer"].items()}
            steps += 1; windows += 1
            log_f = [lf.detach() for lf in log_f]; log_c = log_c.detach()
            if not jepa:
                totals["loss"] = totals.get("loss", 0.) + float(loss) * stats["count"]
            for k_, v in sums.items():
                totals[k_] = totals.get(k_, 0.) + v
            occ_c += stats["occ_c"]
            for k in range(len(ls)):
                occ_e[k] += stats["occ_e"][k]
            transitions += stats["count"]
        with torch.no_grad():
            row_entropy = [float(-(layer.log_T().exp() * layer.log_T()).sum(-1).mean()) for layer in ls]
            row_entropy.append(float(-(comp.log_T().exp() * comp.log_T()).sum(-1).mean()))
            gap = [float((t - layer.log_T().exp()).abs().sum(-1).mean() / 2) for t, layer in zip(teacher["experts"], ls)]
            gap.append(float((teacher["composer"]["log_T"] - comp.log_T().exp()).abs().sum(-1).mean() / 2))
            pstats = prototype_statistics(comp)
        eff = [effective_clones(layer, occ) for layer, occ in zip(ls, occ_e)]
        if not jepa:
            totals["nll_bits"] = totals["nll"] / math.log(2)
            gap = None
        record = dict(epoch=epoch + 1, adam_steps=steps, train_seconds=time.perf_counter() - started,
                      **{f"train_{k}": v / transitions for k, v in totals.items()},
                      transition_row_entropy=row_entropy, teacher_student_tv=gap,
                      effective_clone_fraction=[float(np.mean([e["effective"] / e["clones"] for e in ee])) for ee in eff],
                      composer_utilisation=(within_class_utilisation(comp.clone_obs, occ_c) if comp.kind != "gaussian_free"
                                            else within_class_utilisation(np.zeros(comp.K, int), occ_c)),
                      **pstats, **{k: v / windows for k, v in grads.items()},
                      experts_trainable=model.experts_trainable)
        if unfrozen_at_step is not None:
            record["unfrozen_at_step"] = unfrozen_at_step
        if snapshot_every and ((epoch + 1) % snapshot_every == 0 or epoch == 0):
            record["expert_T"] = [layer.log_T().exp().detach().numpy().tolist() for layer in ls]
        if alignment and model.experts_trainable and hasattr(model, "expert_channel_nll"):
            record.update(gradient_alignment(model, X, A, config.window))
        history.append(record)
        if callback:
            callback(record)
        if checkpoint:
            checkpoint(dict(epoch=epoch + 1, steps=steps, optimiser=optimiser.state_dict(),
                            teacher=dict(experts=[t.clone() for t in teacher["experts"]],
                                         composer={k: v.clone() for k, v in teacher["composer"].items()}),
                            elapsed=time.perf_counter() - started))
    if not jepa:
        return history, None
    return history, dict(experts=[t.numpy() for t in teacher["experts"]],
                         composer={k: v.numpy() for k, v in teacher["composer"].items()})


# --------------------------------------------------------------------------- walk-level inference
def _within_class_uniform(b, obs):
    out = torch.zeros_like(b)
    for o in torch.unique(obs):
        idx = obs == o
        out[:, idx] = b[:, idx].sum(-1, keepdim=True) / int(idx.sum())
    return out


@torch.no_grad()
def composer_walk(model: ComposerModel, x, a, lesion=(), params=None):
    """Full Deep-CSCG causal inference on one walk. Returns composer filtered beliefs [T, K], composer
    one-step predictions [T-1, K], log p^c(x_{t+1}) (raw-anchored kinds) and expert filtered beliefs.
    lesion: experts whose filtered beliefs are replaced by observation-compatible uniform beliefs."""
    comp = model.composer; params = params or comp.params()
    f = model.expert_filter(x, a)
    H = []
    for k, e in enumerate(model.experts):
        b = torch.as_tensor(f["expert_beliefs"][k])
        if k in lesion or model.fixed_experts:
            b = _within_class_uniform(b, e.clone_obs)
        H.append(torch.log(b).clamp_min(NEG_INF))
    X = torch.as_tensor(np.asarray(x, dtype=np.int64)); Aa = torch.as_tensor(np.asarray(a, dtype=np.int64))
    log_c = comp.init(*[h[:1] for h in H], X[:1], params)
    filt, pred, log_px = [log_c[0]], [], []
    for t in range(len(X) - 1):
        lp = comp.predict(log_c, Aa[t:t + 1], params["log_T"])
        pred.append(lp[0])
        obs = comp.obs_log_prob(lp)
        if obs is not None:
            log_px.append(float(obs[0, X[t + 1]]))
        log_c = comp.update(lp, *[h[t + 1:t + 2] for h in H], X[t + 1:t + 2], params)
        filt.append(log_c[0])
    return dict(filtered=torch.stack(filt).exp().numpy(), predicted=torch.stack(pred).exp().numpy(),
                log_p=np.asarray(log_px) if log_px else None,
                expert_filtered=[h.exp().numpy() for h in H], expert_walk=f)


@torch.no_grad()
def full_stack_open_loop(model, b_c, b1, b2, actions, params=None):
    """Open loop through the whole stack: experts propagate without observations; their predicted beliefs
    supply continuous evidence to the composer at every step (no raw mask, since no observation arrives).
    Not exact inference: predicted lower-layer beliefs are not independent evidence (double counting)."""
    comp = model.composer; params = params or comp.params()
    Ts = [e.log_T().exp() for e in model.experts]
    lc = torch.log(torch.as_tensor(b_c)).clamp_min(NEG_INF)
    p = [torch.as_tensor(b1), torch.as_tensor(b2)]
    A_ = torch.as_tensor(actions)
    for j in range(A_.shape[1]):
        p = [torch.einsum("bk,bkl->bl", pk, T[A_[:, j]]) for pk, T in zip(p, Ts)]
        lp = comp.predict(lc, A_[:, j], params["log_T"])
        lc = Layer.normalise(lp + comp.log_evidence(*(torch.log(v).clamp_min(NEG_INF) for v in p), params))
    return lc.exp().numpy()


# --------------------------------------------------------------------------- contextual coupling
def sequence_loss(comp, params, H1, H2, X, A, log_q, log_c0, objective="jepa"):
    """Composer JEPA loss over a sequence given expert log-belief sequences H_k [B, n+1, N_k] (H_k[:, u]
    incorporates x_u), targets log_q [n, B, K] for steps 1..n, initial composer log belief at step 0."""
    log_c, total = log_c0, 0.
    for t in range(A.shape[1]):
        lp = comp.predict(log_c, A[:, t], params["log_T"])
        if objective == "nll":
            total = total - comp.obs_log_prob(lp)[torch.arange(X.shape[0]), X[:, t + 1]].sum()
        else:
            total = total + composer_terms(comp, lp, log_q[t], X[:, t + 1])["loss"].sum()
        log_c = comp.update(lp, H1[:, t + 1], H2[:, t + 1], X[:, t + 1], params)
    return total


def within_class_redistribute(lb, obs, rng):
    b = lb.exp().clone()
    flat = b.reshape(-1, b.shape[-1])
    for o in torch.unique(obs):
        idx = torch.nonzero(obs == o).flatten()
        mass = flat[:, idx].sum(-1, keepdim=True)
        flat[:, idx] = mass * torch.as_tensor(rng.dirichlet(np.ones(len(idx)), size=flat.shape[0]))
    return torch.log(flat.reshape(b.shape)).clamp_min(NEG_INF)


def contextual_dependence(comp, params, H1, H2, X, A, log_q, log_c0, obs2, seed=0, objective="jepa"):
    """Relative change of dL/dH1 (whole sequence) when expert 2's beliefs are redistributed within
    observation classes (class marginals fixed). Returns (value, grad norm)."""
    rng = np.random.default_rng(seed)
    params = {k: v.detach() for k, v in params.items()}

    def grad(h2):
        h1 = H1.detach().clone().requires_grad_(True)
        sequence_loss(comp, params, h1, h2, X, A, log_q, log_c0.detach(), objective).backward()
        return h1.grad.clone()
    g = grad(H2.detach()); g2 = grad(within_class_redistribute(H2.detach(), obs2, rng))
    n = float(g.norm())
    return (float((g - g2).norm()) / n if n > 1e-12 else 0.), n      # no gradient reaches expert 1: no coupling


def trained_dependence(model: ComposerModel, walks, teacher_composer=None, steps=80, seed=0, objective="jepa"):
    """Contextual coupling of a trained model on held-out walks: targets are the (teacher) composer
    smoothing posteriors over the first `steps` transitions of each walk; expert beliefs are the trained
    experts' filtered beliefs. Returns (relative gradient change, gradient norm)."""
    comp = model.composer
    params = comp.params() if teacher_composer is None else Composer.as_params(teacher_composer)
    rs = [composer_walk(model, w["x"][:steps + 1], w["a"][:steps], params=params) for w in walks]
    H1 = torch.log(torch.as_tensor(np.stack([r["expert_filtered"][0] for r in rs]))).clamp_min(NEG_INF)
    H2 = torch.log(torch.as_tensor(np.stack([r["expert_filtered"][1] for r in rs]))).clamp_min(NEG_INF)
    X = torch.as_tensor(np.stack([w["x"][:steps + 1] for w in walks])); A = torch.as_tensor(np.stack([w["a"][:steps] for w in walks]))
    with torch.no_grad():
        log_E = torch.stack([comp.log_evidence(H1[:, u], H2[:, u], params) + comp.obs_mask[X[:, u]] for u in range(steps + 1)])
        lc0 = comp.init(H1[:, 0], H2[:, 0], X[:, 0], params)
        log_q, _ = smooth_with_evidence(comp, params["log_T"], lc0, log_E, A)
    student = comp.params()
    return contextual_dependence(comp, student, H1, H2, X, A, log_q[1:], comp.init(H1[:, 0], H2[:, 0], X[:, 0], student),
                                 model.experts[1].clone_obs, seed, objective)


def gradient_alignment(model, X, A, window):
    """Cosine between the composer-NLL gradient and each expert's own channel-NLL gradient on the expert's
    transition logits, over the first window of every segment from the initial beliefs (diagnostic only)."""
    comp = model.composer
    out = {}
    def grads(loss_fn):
        model.zero_grad()
        loss_fn().backward()
        g = [e.W.grad.detach().clone() for e in model.experts]
        model.zero_grad()
        return g
    w1 = min(window, A.shape[1])
    def composer_loss():
        lf = model.init_expert_beliefs(X[:, 0])
        lc = comp.init(*lf, X[:, 0], comp.params())
        return nll_window_loss(model, lf, lc, X, A, 0, w1)[0]
    gc = grads(composer_loss)
    ge = grads(lambda: model.expert_channel_nll(X[:, :w1 + 1], A[:, :w1]))
    for k, (u, v) in enumerate(zip(gc, ge)):
        nu, nv = float(u.norm()), float(v.norm())
        out[f"alignment_expert{k + 1}"] = float((u * v).sum()) / (nu * nv) if nu > 0 and nv > 0 else None
        out[f"composer_grad_norm_expert{k + 1}"] = nu; out[f"own_grad_norm_expert{k + 1}"] = nv
    return out


# --------------------------------------------------------------------------- evidence versus transition prior
@torch.no_grad()
def evidence_diagnostics(model: ComposerModel, walks, lesion=()):
    """Strength of the continuous evidence relative to the composer's recurrent prior, at steps whose
    observation class has more than one composer clone (elsewhere both are trivially 0). Per step t+1:
      prior     = Norm[(T^T b_t) * M]          evidence = Norm[l * M]          uniform = Norm[M]
      posterior = Norm[(T^T b_t) * l * M]
    evidence_shift_tv   TV(prior, posterior): how far the evidence moves the belief given the prior
    prior_shift_tv      TV(uniform, prior): how much the recurrent prior says beyond observation identity
    evidence_only_tv    TV(uniform, evidence): how much the evidence alone says beyond observation identity
    llr_range_nats      max - min prototype log-evidence among the class's prototypes (classes with >1 prototype)
    """
    comp = model.composer
    if not comp.continuous:
        return {}
    params = comp.params()
    counts = np.bincount(comp.clone_obs.numpy(), minlength=comp.n_obs)
    pcounts = np.bincount(comp.proto_obs.numpy(), minlength=comp.n_obs)
    acc = {k: [] for k in ("evidence_shift_tv", "prior_shift_tv", "evidence_only_tv", "llr_range_nats")}
    for w in walks:
        r = composer_walk(model, w["x"], w["a"], lesion=lesion, params=params)
        x = np.asarray(w["x"])
        H = [torch.log(torch.as_tensor(h)).clamp_min(NEG_INF) for h in r["expert_filtered"]]
        prior_all = torch.as_tensor(r["predicted"])                                       # [T-1, K] for steps 1..T-1
        keep = counts[x[1:]] > 1
        if not keep.any():
            continue
        idx = np.nonzero(keep)[0]
        xs = torch.as_tensor(x[1:][idx])
        M = (comp.obs_mask[xs] == 0).double()
        le = comp.log_evidence(*[h[1:][idx] for h in H], params)
        lev = torch.exp(le - le.max(-1, keepdim=True).values) * M
        prior = prior_all[idx] * M
        def nrm(v):
            return v / v.sum(-1, keepdim=True)
        pr, ev, un, po = nrm(prior), nrm(lev), nrm(M), nrm(prior * lev)
        acc["evidence_shift_tv"].append((0.5 * (po - pr).abs().sum(-1)).numpy())
        acc["prior_shift_tv"].append((0.5 * (pr - un).abs().sum(-1)).numpy())
        acc["evidence_only_tv"].append((0.5 * (ev - un).abs().sum(-1)).numpy())
        multi = pcounts[x[1:][idx]] > 1
        if multi.any():
            lp = comp.log_proto_evidence(*[h[1:][idx][multi] for h in H], params["mu"])
            pm = comp.proto_obs[None] == xs[multi][:, None]
            hi = torch.where(pm, lp, torch.full_like(lp, -math.inf)).max(-1).values
            lo = torch.where(pm, lp, torch.full_like(lp, math.inf)).min(-1).values
            acc["llr_range_nats"].append((hi - lo).numpy())
    return {k: float(np.concatenate(v).mean()) for k, v in acc.items() if v}
