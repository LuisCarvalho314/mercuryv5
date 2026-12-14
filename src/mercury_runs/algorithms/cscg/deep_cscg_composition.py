"""Deep-CSCG-JEPA with a learnable, stateless latent composition of two grad-CSCG experts.

Experts: the two Layer objects of a DeepCSCG('readout_product') model (fixed deterministic emissions,
independent action-conditioned transitions, causal filtering). A Composition maps the two expert beliefs
to a distribution over an output vocabulary V with deterministic emission e_J: V -> O (|V| per class
from an allocation, e.g. the GT-sized monolith or the compatible-pair count). Row convention: beliefs are
row vectors, maps are row-stochastic [inputs, V].

  mixture   b^J = 1/2 b1 P1 + 1/2 b2 P2,  P_k[i, .] a distribution on V_{e_k(i)}            (arm B)
  bilinear  b^J = c W,  c = M (b1 (x) b2) / Z over compatible pairs, W[(i,j), .] on V_{e(i)}  (arm C)
  concat    b^J = softmax(W [b1; b2] + c)                         student: over all of V       (arm D)
            q^J = softmax(W_t [q1; q2] + c_t) restricted to V_x   teacher: conditioned on x_{t+1}

Objective (pure JEPA): KL(sg[q^J] || p^J), q^J = teacher composition (EMA parameters, including the
composition's) of the teacher's long-context smoothed expert posteriors on C(x_{t+1}); p^J = student
composition of the causal one-step expert predictions p_k = f_k T_k[a] (no x_{t+1} enters p^J).
Because q^J is supported on V_x:
      KL(q^J || p^J) = KL(q^J || p^J(. | x)) - log p^J(x)          (implicit observation term)
  mixture   p^J(x) = (p1(x) + p2(x)) / 2            equal-weight mixture-of-experts likelihood
  bilinear  p^J(x) = p1(x) p2(x) / sum_o p1(o)p2(o) product-of-experts likelihood (= readout_product)
  concat    p^J(x) = sum_{v in V_x} softmax(...)_v  learned log-linear readout of predicted beliefs
For mixture and bilinear the observation term does not depend on the composition parameters, and a
composition that is constant within each observation class makes the latent term exactly 0: collapse is
a global minimiser over the composition for every expert configuration, at which point the loss is the
pure mixture / PoE observation NLL (bilinear collapsed == readout_product NLL objective).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from .deep_cscg import DeepCSCG, Layer, NumericalInstabilityError, compatible_pairs, segments
from .deep_cscg_jepa import JepaConfig, effective_clones, filter_step, init_beliefs, teacher_smooth, transition_terms
from .torch_gradient import NEG_INF

KINDS = ("mixture", "bilinear", "concat")


def allocation(capacity, vocabulary):
    """Output states per observation class: 'gt' (GT-sized monolith) or 'pairs' (compatible pairs)."""
    if vocabulary == "gt":
        return np.asarray(capacity["gt_clones"], dtype=np.int64)
    if vocabulary == "pairs":
        nk = np.asarray(capacity["expert_clones"], dtype=np.int64)
        return nk * nk
    raise ValueError("vocabulary must be 'gt' or 'pairs'")


def _random_logits(seed, shape, pseudocount=0.002):
    """Same distribution as the experts' initial transition logits (log of uniform + kappa)."""
    return np.log(np.random.RandomState(seed).rand(*shape) + pseudocount)


class Composition(torch.nn.Module):
    def __init__(self, kind, obs1, obs2, out_counts, n_obs, seed):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        self.kind, self.n_obs = kind, int(n_obs)
        obs1, obs2 = np.asarray(obs1), np.asarray(obs2)
        out_obs = np.repeat(np.arange(n_obs), np.asarray(out_counts))
        self.n1, self.n2, self.V = len(obs1), len(obs2), len(out_obs)
        self.register_buffer("out_obs", torch.as_tensor(out_obs))
        self.register_buffer("out_mask", torch.as_tensor(np.where(np.arange(n_obs)[:, None] == out_obs[None], 0., NEG_INF)))
        pairs = compatible_pairs(obs1, obs2)
        self.register_buffer("pairs", torch.as_tensor(pairs))
        self.register_buffer("obs1", torch.as_tensor(obs1)); self.register_buffer("obs2", torch.as_tensor(obs2))
        if kind == "mixture":
            for k, obs in ((1, obs1), (2, obs2)):
                self.register_buffer(f"mask{k}", torch.as_tensor(np.where(obs[:, None] == out_obs[None], 0., NEG_INF)))
                setattr(self, f"theta{k}", torch.nn.Parameter(torch.as_tensor(_random_logits([seed, 2 + k], (len(obs), self.V)))))
        elif kind == "bilinear":
            pobs = obs1[pairs[:, 0]]
            self.register_buffer("mask", torch.as_tensor(np.where(pobs[:, None] == out_obs[None], 0., NEG_INF)))
            self.theta = torch.nn.Parameter(torch.as_tensor(_random_logits([seed, 3], (len(pairs), self.V))))
        else:
            self.W = torch.nn.Parameter(torch.as_tensor(_random_logits([seed, 3], (self.V, self.n1 + self.n2))))
            self.c = torch.nn.Parameter(torch.zeros(self.V, dtype=torch.float64))

    # ------------------------------------------------------------------ parameters
    def parameter_count(self):
        """Free parameters (block-masked logits count only inside their observation block)."""
        if self.kind == "mixture":
            return int(sum((getattr(self, f"mask{k}") == 0).sum() for k in (1, 2)))
        if self.kind == "bilinear":
            return int((self.mask == 0).sum())
        return int(self.W.numel() + self.c.numel())

    def params(self):
        """Differentiable student parameters in the form compose() consumes."""
        if self.kind == "mixture":
            return dict(log_P=[torch.log_softmax(self.theta1 + self.mask1, -1), torch.log_softmax(self.theta2 + self.mask2, -1)])
        if self.kind == "bilinear":
            return dict(log_P=[torch.log_softmax(self.theta + self.mask, -1)])
        return dict(W=self.W, c=self.c)

    @torch.no_grad()
    def ema_state(self):
        """EMA state: probabilities for the stochastic maps (as the experts' T), raw weights for concat."""
        p = self.params()
        if "log_P" in p:
            return dict(P=[lp.exp().clone() for lp in p["log_P"]])
        return dict(W=self.W.detach().clone(), c=self.c.detach().clone())

    @torch.no_grad()
    def ema_update(self, state, tau):
        new = self.ema_state()
        for key, value in state.items():
            if isinstance(value, list):
                state[key] = [tau * s + (1 - tau) * n for s, n in zip(value, new[key])]
            else:
                state[key] = tau * value + (1 - tau) * new[key]
        return state

    @staticmethod
    def as_params(state):
        if "P" in state:
            return dict(log_P=[torch.log(P).clamp_min(NEG_INF) for P in state["P"]])
        return state

    # ------------------------------------------------------------------ composition
    def compose(self, params, lb1, lb2, x=None):
        """log b^J [B, V] from expert log beliefs [B, N_k]. x (conditioning observation) is used only by
        concat, whose output is not otherwise confined to V_x; pass it for posterior/teacher composition
        and never for the student prediction."""
        if self.kind == "mixture":
            parts = [torch.logsumexp(lb[:, :, None] + lP[None], dim=1) for lb, lP in zip((lb1, lb2), params["log_P"])]
            return torch.logaddexp(parts[0], parts[1]) - math.log(2.)
        if self.kind == "bilinear":
            lc = lb1[:, self.pairs[:, 0]] + lb2[:, self.pairs[:, 1]]
            lc = lc - torch.logsumexp(lc, dim=-1, keepdim=True)
            return torch.logsumexp(lc[:, :, None] + params["log_P"][0][None], dim=1)
        h = torch.cat([lb1.exp(), lb2.exp()], dim=-1)
        logits = h @ params["W"].T + params["c"]
        if x is not None:
            logits = logits + self.out_mask[x]
        return torch.log_softmax(logits, dim=-1)

    def obs_log_prob(self, log_b):
        return torch.logsumexp(log_b[:, None, :] + self.out_mask[None], dim=-1)

    # ------------------------------------------------------------------ point maps (collapse diagnostics)
    @torch.no_grad()
    def point_maps(self, params=None):
        """Per observation class o: matrix [inputs in o, V_o] of output distributions for point inputs
        (mixture: one per expert clone, keyed by expert; bilinear / concat: one per compatible pair)."""
        params = params or self.params()
        out_obs = self.out_obs.numpy(); maps = {}
        for o in range(self.n_obs):
            cols = np.flatnonzero(out_obs == o)
            if len(cols) == 0:
                continue
            if self.kind == "mixture":
                for k, (lP, obs) in enumerate(zip(params["log_P"], (self.obs1, self.obs2))):
                    rows = np.flatnonzero(obs.numpy() == o)
                    maps[(o, f"expert{k + 1}")] = lP.exp().numpy()[np.ix_(rows, cols)]
            else:
                rows = np.flatnonzero(self.obs1.numpy()[self.pairs[:, 0].numpy()] == o)
                if self.kind == "bilinear":
                    maps[(o, "pairs")] = params["log_P"][0].exp().numpy()[np.ix_(rows, cols)]
                else:
                    W, c = params["W"].numpy(), params["c"].numpy()
                    i, j = self.pairs[rows, 0].numpy(), self.n1 + self.pairs[rows, 1].numpy()
                    logits = (W[:, i] + W[:, j]).T + c                                 # [pairs, V]
                    sub = logits[:, cols]
                    sub = np.exp(sub - sub.max(1, keepdims=True))
                    maps[(o, "pairs")] = sub / sub.sum(1, keepdims=True)
        return maps


def map_statistics(maps):
    """Effective rank (exp entropy of normalised singular values) / max rank, mean pairwise cosine
    similarity of rows, and the fraction of output states with non-negligible use under uniform inputs."""
    out = {}
    for (o, who), M in maps.items():
        if M.shape[0] < 2 or M.shape[1] < 2:
            continue
        s = np.linalg.svd(M, compute_uv=False); p = s / s.sum(); p = p[p > 0]
        erank = float(np.exp(-(p * np.log(p)).sum()))
        U = M / np.linalg.norm(M, axis=1, keepdims=True)
        C = U @ U.T; iu = np.triu_indices(len(M), 1)
        out[(o, who)] = dict(rows=M.shape[0], cols=M.shape[1], effective_rank=erank,
                             effective_rank_frac=(erank - 1) / (min(M.shape) - 1) if min(M.shape) > 1 else None,
                             mean_cosine=float(C[iu].mean()))
    return out


# --------------------------------------------------------------------------- objective
def composed_terms(comp, log_pJ, log_qJ, x_next, expert_obs=None):
    """KL(q^J || p^J) per batch row and its decomposition (latent + implicit observation NLL)."""
    rows = torch.arange(x_next.shape[0])
    q = log_qJ.exp()
    loss = torch.where(q > 0, q * (log_qJ - log_pJ), torch.zeros_like(q)).sum(-1)
    log_px = comp.obs_log_prob(log_pJ)[rows, x_next]
    out = dict(loss=loss, latent_kl=loss + log_px, nll_composed=-log_px)
    if expert_obs is not None:
        o1, o2 = expert_obs
        joint = o1 + o2
        out["nll_poe"] = -(joint[rows, x_next] - torch.logsumexp(joint, -1))
        out["nll_mixture"] = -(torch.logaddexp(o1, o2)[rows, x_next] - math.log(2.))
    return out


def window_loss(model, comp, log_f, teacher_T, teacher_comp, log_h, X, A, w0, w1, lookahead):
    ls = list(model.experts)
    B, L = X.shape
    e = min(w1 + lookahead, L - 1)
    log_q, teacher_filter = [], []
    for k, layer in enumerate(ls):
        post, alpha = teacher_smooth(layer, teacher_T[k], log_h[k], X[:, w0:e + 1], A[:, w0:e])
        log_q.append(post); teacher_filter.append(alpha[w1 - w0])
    logs_T = [layer.log_T() for layer in ls]
    params, tparams = comp.params(), Composition.as_params(teacher_comp)
    total, sums = 0., {}
    occ_expert = [torch.zeros(layer.n_states, dtype=torch.float64) for layer in ls]
    occ_out = torch.zeros(comp.V, dtype=torch.float64)
    for t in range(w0, w1):
        preds, new_f = [], []
        for layer, lf, lT in zip(ls, log_f, logs_T):
            lp, nf = filter_step(layer, lf, A[:, t], X[:, t + 1], lT)
            preds.append(lp); new_f.append(nf)
        x_next = X[:, t + 1]
        log_pJ = comp.compose(params, preds[0], preds[1])                 # student: no x_{t+1}
        with torch.no_grad():
            lq = [q[t + 1 - w0] for q in log_q]
            log_qJ = comp.compose(tparams, lq[0], lq[1], x=x_next)        # teacher: conditioned on x_{t+1}
        expert_obs = [layer.obs_log_prob(p) for layer, p in zip(ls, preds)]
        terms = composed_terms(comp, log_pJ, log_qJ, x_next, [o.detach() for o in expert_obs])
        total = total + terms["loss"].sum()
        with torch.no_grad():
            for name, v in terms.items():
                sums[name] = sums.get(name, 0.) + float(v.sum())
            qJ = log_qJ.exp(); occ_out += qJ.sum(0)
            sums["teacher_entropy"] = sums.get("teacher_entropy", 0.) + float(-(qJ * torch.where(qJ > 0, log_qJ, torch.zeros_like(qJ))).sum())
            # student composed posterior (filtered experts composed and conditioned on x_{t+1})
            sJ = comp.compose(params, new_f[0], new_f[1], x=x_next)
            pS = sJ.exp()
            sums["student_entropy"] = sums.get("student_entropy", 0.) + float(-(pS * torch.where(pS > 0, sJ, torch.zeros_like(pS))).sum())
            for k, nf in enumerate(new_f):
                occ_expert[k] += nf.exp().sum(0)
        log_f = new_f
    count = (w1 - w0) * B
    return total / count, sums, log_f, teacher_filter, dict(count=count, occ_expert=occ_expert, occ_out=occ_out)


def output_utilisation(out_obs, occupancy):
    """Occupancy-weighted mean over classes of exp(H(output occupancy | class)) / |V_class|."""
    occ = occupancy.numpy() if torch.is_tensor(occupancy) else occupancy
    fr, w = [], []
    for o in np.unique(out_obs):
        m = occ[out_obs == o]
        if m.sum() <= 0:
            continue
        p = m / m.sum(); pp = p[p > 0]
        fr.append(np.exp(-(pp * np.log(pp)).sum()) / len(m)); w.append(m.sum())
    return float(np.average(fr, weights=w))


class ComposedModel(torch.nn.Module):
    """Two grad-CSCG experts (a readout_product DeepCSCG, whose PoE readout is kept for reference
    scoring only) plus a stateless learnable composition."""

    def __init__(self, n_obs, n_actions, seed, expert_clones, kind, out_counts):
        super().__init__()
        self.experts_model = DeepCSCG("readout_product", n_obs, n_actions, seed, expert_clones=[expert_clones] * 2)
        e = self.experts_model.experts
        self.composition = Composition(kind, e[0].clone_obs.numpy(), e[1].clone_obs.numpy(), out_counts, n_obs, seed)

    @property
    def experts(self):
        return self.experts_model.experts

    def parameter_groups(self):
        groups = {f"expert{k + 1}": [e.W] for k, e in enumerate(self.experts)}
        groups["composition"] = list(self.composition.parameters())
        return groups


def train_composed(model: ComposedModel, x, a, config: JepaConfig, callback=None):
    """Pure JEPA with learnable composition; data handling, optimiser and teacher schedule as train_jepa."""
    torch.set_num_threads(1)
    x = np.asarray(x, dtype=np.int64); a = np.asarray(a, dtype=np.int64)
    if len(a) != len(x) - 1:
        raise ValueError("Actions must be source aligned with length n - 1")
    spans = segments(len(x), config.segment_length)
    X = torch.as_tensor(np.stack([x[s:e] for s, e in spans]))
    A = torch.as_tensor(np.stack([a[s:e - 1] for s, e in spans]))
    L = X.shape[1]
    ls, comp = list(model.experts), model.composition
    optimiser = torch.optim.Adam(model.parameters(), lr=config.learning_rate, betas=config.betas, eps=config.epsilon)
    tau = 2 ** (-1 / config.teacher_half_life)
    with torch.no_grad():
        teacher = [layer.log_T().exp().clone() for layer in ls]
    teacher_comp = comp.ema_state()
    groups = model.parameter_groups()
    history, started, steps = [], time.perf_counter(), 0
    for epoch in range(config.epochs):
        log_f = init_beliefs(model.experts_model, X[:, 0])
        log_h = [lf.detach().clone() for lf in log_f]
        totals, transitions, windows = {}, 0, 0
        grads = {f"grad_{g}": 0. for g in groups}
        occ_expert = [torch.zeros(layer.n_states, dtype=torch.float64) for layer in ls]
        occ_out = torch.zeros(comp.V, dtype=torch.float64)
        for w0 in range(0, L - 1, config.window):
            w1 = min(w0 + config.window, L - 1)
            optimiser.zero_grad()
            loss, sums, log_f, log_h, stats = window_loss(model, comp, log_f, [t.log() for t in teacher], teacher_comp,
                                                          log_h, X, A, w0, w1, config.teacher_lookahead)
            if not torch.isfinite(loss):
                raise NumericalInstabilityError(f"Nonfinite JEPA loss at epoch {epoch}, window {w0}")
            loss.backward()
            for g, params in groups.items():
                if any(p.grad is None or not torch.all(torch.isfinite(p.grad)) for p in params):
                    raise NumericalInstabilityError(f"Missing or nonfinite gradient in {g}")
                grads[f"grad_{g}"] += float(torch.sqrt(sum((p.grad ** 2).sum() for p in params)))
            optimiser.step()
            with torch.no_grad():
                for k, layer in enumerate(ls):
                    teacher[k] = tau * teacher[k] + (1 - tau) * layer.log_T().exp()
                teacher_comp = comp.ema_update(teacher_comp, tau)
            steps += 1; windows += 1
            log_f = [lf.detach() for lf in log_f]
            for k_, v in sums.items():
                totals[k_] = totals.get(k_, 0.) + v
            for k in range(2):
                occ_expert[k] += stats["occ_expert"][k]
            occ_out += stats["occ_out"]
            transitions += stats["count"]
        with torch.no_grad():
            row_entropy = [float(-(layer.log_T().exp() * layer.log_T()).sum(-1).mean()) for layer in ls]
            teacher_gap = [float((t - layer.log_T().exp()).abs().sum(-1).mean() / 2) for t, layer in zip(teacher, ls)]
            stats_maps = map_statistics(comp.point_maps())
        eff = [effective_clones(layer, occ) for layer, occ in zip(ls, occ_expert)]
        record = dict(epoch=epoch + 1, adam_steps=steps, train_seconds=time.perf_counter() - started,
                      **{f"train_{k}": v / transitions for k, v in totals.items()},
                      transition_row_entropy=row_entropy, teacher_student_tv=teacher_gap,
                      composition_teacher_student_gap=composition_gap(comp, teacher_comp),
                      effective_clone_fraction=[float(np.mean([e["effective"] / e["clones"] for e in ee])) for ee in eff],
                      output_utilisation=output_utilisation(comp.out_obs.numpy(), occ_out),
                      map_effective_rank_frac=_mean([s["effective_rank_frac"] for s in stats_maps.values()]),
                      map_mean_cosine=_mean([s["mean_cosine"] for s in stats_maps.values()]),
                      **{k: v / windows for k, v in grads.items()})
        history.append(record)
        if callback:
            callback(record)
    return history, dict(experts=[t.numpy() for t in teacher],
                         composition={k: ([t.numpy() for t in v] if isinstance(v, list) else v.numpy())
                                      for k, v in teacher_comp.items()})


def _mean(values):
    v = [x for x in values if x is not None]
    return float(np.mean(v)) if v else None


@torch.no_grad()
def composition_gap(comp, teacher_state):
    """Mean TV between student and teacher point maps (stochastic maps) or mean |dW| (concat)."""
    s = comp.ema_state()
    if "P" in s:
        return float(np.mean([float((a - b).abs().sum(-1).mean() / 2) for a, b in zip(s["P"], teacher_state["P"])]))
    return float((s["W"] - teacher_state["W"]).abs().mean())


# --------------------------------------------------------------------------- coupling diagnostics
def within_obs_perturbation(lb, obs, rng):
    """Redistribute each class's mass among its clones at random, keeping every class total fixed."""
    b = lb.exp().clone()
    for o in torch.unique(obs):
        idx = torch.nonzero(obs == o).flatten()
        mass = b[:, idx].sum(-1, keepdim=True)
        r = torch.as_tensor(rng.dirichlet(np.ones(len(idx)), size=b.shape[0]))
        b[:, idx] = mass * r
    return torch.log(b).clamp_min(NEG_INF)


def contextual_dependence(loss_fn, lp1, lp2, lq1, lq2, obs2, x, seed=0, side="student"):
    """||dL/dlog p1 (perturbed) - dL/dlog p1|| / ||dL/dlog p1|| after redistributing expert 2's belief
    within observation classes (its observation marginal is unchanged): 0 when the interaction is
    observation-level only. side='student' perturbs p2, side='teacher' perturbs q2 (on C(x))."""
    rng = np.random.default_rng(seed)

    def grad(p2, q2):
        lp = lp1.detach().clone().requires_grad_(True)
        loss_fn(lp, p2, lq1, q2, x).sum().backward()
        return lp.grad.clone()

    g = grad(lp2, lq2)
    if side == "student":
        g2 = grad(within_obs_perturbation(lp2, obs2, rng), lq2)
    else:
        g2 = grad(lp2, within_obs_perturbation(lq2, obs2, rng))
    return float((g - g2).norm() / g.norm())


def loss_function(comp, params=None, teacher_params=None):
    """(lp1, lp2, lq1, lq2, x) -> per-row JEPA loss for this composition."""
    def fixed(p):
        return {k: ([t.detach() for t in v] if isinstance(v, list) else v.detach()) for k, v in p.items()}

    def fn(lp1, lp2, lq1, lq2, x):
        sp = fixed(params or comp.params())                  # gradients w.r.t. beliefs only
        tp = fixed(teacher_params) if teacher_params else sp
        lpJ = comp.compose(sp, lp1, lp2)
        with torch.no_grad():
            lqJ = comp.compose(tp, lq1, lq2, x=x)
        return composed_terms(comp, lpJ, lqJ, x)["loss"]
    return fn


# --------------------------------------------------------------------------- induced transition operators
def induced_operator(comp, T1, T2, params=None):
    """Least-squares composed operator A[a] with Pi A = D[a] Pi (row convention), where Pi maps the
    underlying linear state to b^J: mixture: [b1, b2] (sums to 2, Pi = 1/2 [P1; P2]); bilinear: the
    compatibility-conditioned pair joint (D = conditioned pair tensor, exact for point pairs).
    Returns A (unprojected), its row-stochastic projection, relative residual per action and the mean
    negative mass per row. None for concat (nonlinear: no linear operator exists in general)."""
    if comp.kind == "concat":
        return None
    params = params or comp.params()
    with torch.no_grad():
        if comp.kind == "mixture":
            P1, P2 = (lp.exp().numpy() for lp in params["log_P"])
            Pi = 0.5 * np.vstack([P1, P2])
            D = [np.block([[T1[a], np.zeros((len(T1[a]), len(T2[a])))], [np.zeros((len(T2[a]), len(T1[a]))), T2[a]]])
                 for a in range(len(T1))]
        else:
            Pi = params["log_P"][0].exp().numpy()
            pairs = comp.pairs.numpy()
            D = []
            for a in range(len(T1)):
                K = T1[a][np.ix_(pairs[:, 0], pairs[:, 0])] * T2[a][np.ix_(pairs[:, 1], pairs[:, 1])]
                D.append(K / K.sum(1, keepdims=True))
    pinv = np.linalg.pinv(Pi)
    A, residual = [], []
    for Da in D:
        target = Da @ Pi
        Aa = pinv @ target
        A.append(Aa); residual.append(float(np.linalg.norm(Pi @ Aa - target) / np.linalg.norm(target)))
    A = np.stack(A)
    negative = float(np.clip(-A, 0, None).sum(-1).mean())
    proj = np.clip(A, 0, None)
    s = proj.sum(-1, keepdims=True)
    proj = np.where(s > 1e-12, proj / np.where(s > 1e-12, s, 1), 1. / A.shape[-1])
    return dict(A=A, A_projected=proj, relative_residual=residual, negative_mass=negative, D=np.stack(D), Pi=Pi)


# --------------------------------------------------------------------------- evaluation helpers
def _within_class_uniform(b, obs):
    """Same class marginal, uniform among the clones of each class (observation-compatible, uninformative)."""
    out = torch.zeros_like(b)
    for o in torch.unique(obs):
        idx = obs == o
        out[:, idx] = b[:, idx].sum(-1, keepdim=True) / int(idx.sum())
    return out


@torch.no_grad()
def composed_walk(model: ComposedModel, x, a, lesion=(), params=None):
    """Causal composed beliefs on one walk. filtered[t] = composition of the experts' filtered beliefs at t
    (conditioned on x_t); predicted[t] = composition of the one-step predictions of x_{t+1} (no x_{t+1});
    log_p[t] = log p^J(x_{t+1}) under the architecture's own observation distribution. lesion: experts whose
    beliefs are replaced by observation-compatible uninformative beliefs before composition."""
    from .deep_cscg import filter_walk
    f = filter_walk(model.experts_model, x, a)
    comp = model.composition; params = params or comp.params()
    X = torch.as_tensor(np.asarray(x, dtype=np.int64)); Aa = torch.as_tensor(np.asarray(a, dtype=np.int64))
    filt, pred = [], []
    for k, e in enumerate(model.experts):
        b = torch.as_tensor(f["expert_beliefs"][k])
        p = torch.einsum("tk,tkl->tl", b[:-1], e.log_T().exp()[Aa])
        if k in lesion:
            b = _within_class_uniform(b, e.clone_obs); p = _within_class_uniform(p, e.clone_obs)
        filt.append(torch.log(b).clamp_min(NEG_INF)); pred.append(torch.log(p).clamp_min(NEG_INF))
    fJ = comp.compose(params, filt[0], filt[1], x=X)
    pJ = comp.compose(params, pred[0], pred[1])
    log_p = comp.obs_log_prob(pJ)[torch.arange(len(X) - 1), X[1:]]
    return dict(filtered=fJ.exp().numpy(), predicted=pJ.exp().numpy(), log_p=log_p.numpy(),
                expert_filtered=[t.exp().numpy() for t in filt], expert_predicted=[t.exp().numpy() for t in pred],
                expert_walk=f)


def trained_contextual_dependence(model: ComposedModel, walks, teacher_params=None, seed=0):
    """Within-observation coupling of the trained composition on real test transitions (student
    predictions p_k; targets = filtered posteriors at t+1), student- and teacher-side, plus the
    compatible-product reference on the same experts (0 by construction)."""
    lp1, lp2, lq1, lq2, xs = [], [], [], [], []
    for w in walks:
        r = composed_walk(model, w["x"], w["a"])
        lp1.append(r["expert_predicted"][0]); lp2.append(r["expert_predicted"][1])
        lq1.append(r["expert_filtered"][0][1:]); lq2.append(r["expert_filtered"][1][1:]); xs.append(w["x"][1:])
    to = lambda v: torch.log(torch.as_tensor(np.concatenate(v))).clamp_min(NEG_INF)
    lp1, lp2, lq1, lq2 = map(to, (lp1, lp2, lq1, lq2)); x = torch.as_tensor(np.concatenate(xs))
    obs2 = model.experts[1].clone_obs
    fn = loss_function(model.composition, teacher_params=teacher_params)
    ls = list(model.experts)
    ref = lambda a_, b_, c_, d_, x_: transition_terms(ls, [a_, b_], [c_, d_], x_, "compatible")["loss"]
    return dict(student=contextual_dependence(fn, lp1, lp2, lq1, lq2, obs2, x, seed, "student"),
                teacher=contextual_dependence(fn, lp1, lp2, lq1, lq2, obs2, x, seed, "teacher"),
                compatible_product_reference=contextual_dependence(ref, lp1, lp2, lq1, lq2, obs2, x, seed, "student"))
