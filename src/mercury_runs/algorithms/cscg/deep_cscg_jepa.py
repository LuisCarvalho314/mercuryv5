"""Deep-CSCG-JEPA: pure latent prediction for (composed) grad-CSCGs with deterministic emissions.

Student: the existing Deep-CSCG layers (monolithic, or two parallel experts as in arm readout_product),
causal filtering with truncated BPTT exactly as deep_cscg.train -- the student source belief is the
*filtered* belief f_t (no x_{t+1}), differentiable inside each window, so no target observation enters
the student prediction. Teacher: a single EMA of every student transition tensor (there are no shared
parameters, so this equals per-layer EMAs with one rate), half-life in optimiser steps; it carries its
own causal filter and provides long-context targets by smoothing each window plus a lookahead.

Objectives (per transition t -> t+1, x = x_{t+1}; q_k = teacher smoothed posterior of expert k over
C(x); p_k = f_k T_k[a_t] over all clones; ptilde_k = p_k restricted to C(x) and renormalised):

  mono          KL(q || p)                            = KL(q || ptilde) - log p(x)
  unrestricted  KL(q1 (x) q2 || p1 (x) p2)            = sum_k [KL(q_k || ptilde_k) - log p_k(x)]
  compatible    KL(q1 (x) q2 || M (p1 (x) p2) / Z)    = sum_k KL(q_k || ptilde_k) - log p_PoE(x)
                with M_ij = 1[e1(i) = e2(j)], Z = sum_o p1(o) p2(o), p_PoE(x) = p1(x) p2(x) / Z.
  logint        KL(F(q1, q2) || F(p1, p2)),  F = multiplicative log-space composition with fixed interaction
                lambda and temperature tau (deep_cscg_logint); lambda = 0, tau = 1 is 'unrestricted'.

The teacher joint is a product q1 (x) q2 on C(x) x C(x) (experts filter independently given the
observations), so the teacher contributes no cross-expert coupling. The unrestricted objective is
exactly separable; the only coupling of the compatible objective is log Z, i.e. its observation term is
the product-of-experts NLL. Every full-space latent KL contains the observation likelihood of its
student predictive (the 'replayed evidence' of docs/online_jepa_cscg_formulation.md, Proposition 1);
removing it requires conditioning the student on x_{t+1}, which is target leakage.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from .deep_cscg import DeepCSCG, Layer, NumericalInstabilityError, segments

OBJECTIVES = ("mono", "unrestricted", "compatible", "logint")


@dataclass(frozen=True)
class JepaConfig:
    objective: str = "compatible"
    window: int = 40                  # student TBPTT window (transitions); one Adam step per window
    segment_length: int = 500
    epochs: int = 120
    learning_rate: float = 0.01
    betas: tuple = (0.9, 0.999)
    epsilon: float = 1e-7
    teacher_half_life: float = 40.0   # in optimiser steps (established half-life 40, one update per step)
    teacher_lookahead: int = 39       # extra observations the teacher smooths beyond each window
    interaction: float = 0.           # lambda of the 'logint' composition (fixed)
    temperature: float = 1.           # tau of the 'logint' composition (fixed; < 1 sharpens)

    def __post_init__(self):
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}")
        if self.interaction < 0 or self.temperature <= 0:
            raise ValueError("Require interaction >= 0 and temperature > 0")
        if self.objective != "logint" and (self.interaction or self.temperature != 1.):
            raise ValueError("interaction / temperature apply to the 'logint' objective only")
        if self.teacher_half_life <= 0 or self.teacher_lookahead < 0:
            raise ValueError("Require a positive half-life and nonnegative lookahead")


def layers(model: DeepCSCG):
    return [model.output] if model.arm == "monolithic" else list(model.experts)


def check_model(model, objective):
    if objective == "mono" and model.arm != "monolithic":
        raise ValueError("objective 'mono' needs a monolithic model")
    if objective != "mono" and (model.arm != "readout_product" or len(model.experts) != 2):
        raise ValueError("expert objectives use the two-expert readout_product model (no learned readout)")


# --------------------------------------------------------------------------- inference
def filter_step(layer, log_f, action, x_next, log_T):
    """Predict (before incorporating x_next), then incorporate. Returns (log_pred, new log_f)."""
    log_pred = layer.predict(log_f, action, log_T)
    return log_pred, Layer.normalise(log_pred + layer.obs_mask[x_next])


@torch.no_grad()
def teacher_smooth(layer, log_T, log_h, X, A):
    """Exact smoothing of observations X[:, 0..n] (actions A[:, 0..n-1]) from boundary posterior log_h
    at X[:, 0]. Returns log posteriors [n+1, B, N] and the filtered log beliefs [n+1, B, N]."""
    n = A.shape[1]
    alpha = [log_h]
    for u in range(n):
        alpha.append(Layer.normalise(layer.predict(alpha[-1], A[:, u], log_T) + layer.obs_mask[X[:, u + 1]]))
    beta = [torch.zeros_like(log_h)]
    for u in reversed(range(n)):
        nxt = layer.obs_mask[X[:, u + 1]] + beta[0]                         # [B, N]
        b = torch.logsumexp(log_T[A[:, u]] + nxt[:, None, :], dim=-1)        # [B, N]
        beta.insert(0, b - torch.logsumexp(b, dim=-1, keepdim=True))
    post = torch.stack([Layer.normalise(a + b) for a, b in zip(alpha, beta)])
    return post, torch.stack(alpha)


# --------------------------------------------------------------------------- objective
def transition_terms(student_layers, log_preds, log_q, x_next, objective, interaction=0., temperature=1.):
    """Loss and its decomposition for one transition of a batch.

    log_preds[k]: student log p_k over all clones [B, N_k]; log_q[k]: teacher log posterior [B, N_k]
    (-inf off C(x_next)). Returns dict of [B] tensors."""
    rows = torch.arange(x_next.shape[0])
    if objective == "logint":
        from .deep_cscg_logint import logint_terms, obs_matrix
        M1, M2 = (obs_matrix(layer.clone_obs, layer.obs_mask.shape[0]) for layer in student_layers)
        out = logint_terms(log_preds[0], log_preds[1], log_q[0], log_q[1], x_next, interaction, temperature, M1, M2)
        from . import deep_cscg_logint
        if not deep_cscg_logint.DIAGNOSTICS:
            return out
        with torch.no_grad():
            for k, (layer, lp) in enumerate(zip(student_layers, log_preds)):
                out[f"nll_{k + 1}"] = -layer.obs_log_prob(lp)[rows, x_next]
            joint = student_layers[0].obs_log_prob(log_preds[0]) + student_layers[1].obs_log_prob(log_preds[1])
            out["nll_poe"] = -(joint[rows, x_next] - torch.logsumexp(joint, dim=-1))
        return out
    out = {}
    full, latent, nll = [], [], []
    for k, (layer, lp, lq) in enumerate(zip(student_layers, log_preds, log_q)):
        q = lq.exp()
        cross = torch.where(q > 0, q * (lq - lp), torch.zeros_like(q)).sum(-1)     # KL(q || p) over all clones
        obs = layer.obs_log_prob(lp)                                              # [B, n_obs]
        log_px = obs[rows, x_next]
        full.append(cross); nll.append(-log_px); latent.append(cross + log_px)    # KL(q || ptilde)
        out[f"latent_kl_{k + 1}"] = latent[-1]; out[f"nll_{k + 1}"] = nll[-1]
        out[f"_obs_{k}"] = obs
    if objective == "mono":
        out["loss"] = full[0]
    elif objective == "unrestricted":
        out["loss"] = full[0] + full[1]
    else:
        log_Z = torch.logsumexp(out["_obs_0"] + out["_obs_1"], dim=-1)
        out["loss"] = full[0] + full[1] + log_Z
    if objective != "mono":
        joint = out["_obs_0"] + out["_obs_1"]
        out["nll_poe"] = -(joint[rows, x_next] - torch.logsumexp(joint, dim=-1))
        out["log_Z"] = torch.logsumexp(joint, dim=-1)
    for k in range(len(student_layers)):
        out.pop(f"_obs_{k}")
    return out


def window_loss(model, objective, log_f, teacher_T, log_h, X, A, w0, w1, lookahead, interaction=0., temperature=1.):
    """Student and teacher over one window. Returns (mean loss, terms, new log_f, new log_h, stats)."""
    ls = layers(model)
    B, L = X.shape
    e = min(w1 + lookahead, L - 1)
    log_q, teacher_filter = [], []
    for k, layer in enumerate(ls):
        post, alpha = teacher_smooth(layer, teacher_T[k], log_h[k], X[:, w0:e + 1], A[:, w0:e])
        log_q.append(post); teacher_filter.append(alpha[w1 - w0])
    logs_T = [layer.log_T() for layer in ls]
    sums, total = {}, 0.
    occupancy = [torch.zeros(layer.n_states, dtype=torch.float64) for layer in ls]
    within_entropy = 0.
    for t in range(w0, w1):
        preds, new_f = [], []
        for layer, lf, lT in zip(ls, log_f, logs_T):
            lp, nf = filter_step(layer, lf, A[:, t], X[:, t + 1], lT)
            preds.append(lp); new_f.append(nf)
        terms = transition_terms(ls, preds, [q[t + 1 - w0] for q in log_q], X[:, t + 1], objective, interaction, temperature)
        total = total + terms["loss"].sum()
        for name, v in terms.items():
            sums[name] = sums.get(name, 0.) + float(v.detach().sum())
        log_f = new_f
        with torch.no_grad():
            for k, nf in enumerate(new_f):
                p = nf.exp()
                occupancy[k] += p.sum(0)
                within_entropy += float(-(p * torch.where(p > 0, nf, torch.zeros_like(nf))).sum()) / len(ls)
            # teacher target entropy (within-class)
            for k, q in enumerate(log_q):
                qq = q[t + 1 - w0].exp()
                sums["teacher_entropy"] = sums.get("teacher_entropy", 0.) + float(
                    -(qq * torch.where(qq > 0, q[t + 1 - w0], torch.zeros_like(qq))).sum()) / len(ls)
    count = (w1 - w0) * B
    sums["student_entropy"] = within_entropy
    return total / count, sums, log_f, teacher_filter, dict(count=count, occupancy=occupancy)


def init_beliefs(model, x0):
    return [Layer.normalise(layer.prior(x0.shape[0]) + layer.obs_mask[x0]) for layer in layers(model)]


def effective_clones(layer, occupancy):
    """Mean over observation classes of exp(H(class-conditional clone occupancy)) / class size."""
    obs = layer.clone_obs.numpy(); occ = occupancy.numpy()
    values = []
    for o in np.unique(obs):
        m = occ[obs == o]
        if m.sum() <= 0:
            continue
        p = m / m.sum(); p = p[p > 0]
        values.append(dict(obs=int(o), clones=int((obs == o).sum()), effective=float(np.exp(-(p * np.log(p)).sum()))))
    return values


def train_jepa(model: DeepCSCG, x, a, config: JepaConfig, callback=None, probe=None, probe_every=None, resume=None,
               checkpoint=None):
    """Pure JEPA training. Identical data handling and optimiser to deep_cscg.train; only the loss differs.
    probe(model, teacher_log_T, X, A) -> dict is called (diagnostic only, no effect on training) before the first
    epoch and after every probe_every epochs; its output is stored in the history record.

    resume / checkpoint (optional, Phase 14): resume = dict(epoch, steps, optimiser, [teacher], elapsed) restores the
    epoch-boundary training state (the caller restores the parameters); checkpoint(state) is called after every
    epoch with that state. Beliefs reset at every epoch start, so this state is complete and a resumed run is
    bit-identical to an uninterrupted one."""
    check_model(model, config.objective)
    torch.set_num_threads(1)
    x = np.asarray(x, dtype=np.int64); a = np.asarray(a, dtype=np.int64)
    if len(a) != len(x) - 1:
        raise ValueError("Actions must be source aligned with length n - 1")
    spans = segments(len(x), config.segment_length)
    X = torch.as_tensor(np.stack([x[s:e] for s, e in spans]))
    A = torch.as_tensor(np.stack([a[s:e - 1] for s, e in spans]))
    L = X.shape[1]
    ls = layers(model)
    optimiser = torch.optim.Adam(model.parameters(), lr=config.learning_rate, betas=config.betas, eps=config.epsilon)
    tau = 2 ** (-1 / config.teacher_half_life)
    with torch.no_grad():
        teacher = [layer.log_T().exp().clone() for layer in ls]
    groups = model.parameter_groups()
    history, started, steps, first = [], time.perf_counter(), 0, 0
    probes = {}
    if resume is not None:
        optimiser.load_state_dict(resume["optimiser"])
        teacher = [torch.as_tensor(t).clone() for t in resume["teacher"]]
        steps, first, started = resume["steps"], resume["epoch"], started - resume.get("elapsed", 0.)
    elif probe is not None and probe_every:
        probes[0] = probe(model, [t.log() for t in teacher], X, A)
        started = time.perf_counter()
    for epoch in range(first, config.epochs):
        log_f = init_beliefs(model, X[:, 0])
        log_h = [lf.detach().clone() for lf in log_f]
        totals, transitions, windows = {}, 0, 0
        grads = {f"grad_{g}": 0. for g in groups}
        occupancy = [torch.zeros(layer.n_states, dtype=torch.float64) for layer in ls]
        for w0 in range(0, L - 1, config.window):
            w1 = min(w0 + config.window, L - 1)
            optimiser.zero_grad()
            loss, sums, log_f, log_h, stats = window_loss(model, config.objective, log_f, [t.log() for t in teacher],
                                                          log_h, X, A, w0, w1, config.teacher_lookahead,
                                                          config.interaction, config.temperature)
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
            steps += 1; windows += 1
            log_f = [lf.detach() for lf in log_f]
            for k_, v in sums.items():
                totals[k_] = totals.get(k_, 0.) + v
            for k, occ in enumerate(stats["occupancy"]):
                occupancy[k] += occ
            transitions += stats["count"]
        with torch.no_grad():
            row_entropy = [float(-(layer.log_T().exp() * layer.log_T()).sum(-1).mean()) for layer in ls]
            teacher_gap = [float((t - layer.log_T().exp()).abs().sum(-1).mean() / 2) for t, layer in zip(teacher, ls)]
        eff = [effective_clones(layer, occ) for layer, occ in zip(ls, occupancy)]
        record = dict(epoch=epoch + 1, adam_steps=steps, train_seconds=time.perf_counter() - started,
                      **{f"train_{k}": v / transitions for k, v in totals.items()},
                      transition_row_entropy=row_entropy, teacher_student_tv=teacher_gap,
                      effective_clone_fraction=[float(np.mean([e["effective"] / e["clones"] for e in ee])) for ee in eff],
                      **{k: v / windows for k, v in grads.items()})
        if probe is not None and probe_every and (epoch + 1) % probe_every == 0:
            probe_started = time.perf_counter()
            record["probe"] = probe(model, [t.log() for t in teacher], X, A)
            started += time.perf_counter() - probe_started        # probe time excluded from train_seconds
        if epoch == 0 and 0 in probes:
            record["probe_initial"] = probes[0]
        history.append(record)
        if callback:
            callback(record)
        if checkpoint:
            checkpoint(dict(epoch=epoch + 1, steps=steps, optimiser=optimiser.state_dict(),
                            teacher=[t.clone() for t in teacher], elapsed=time.perf_counter() - started))
    return history, [t.numpy() for t in teacher]


# --------------------------------------------------------------------------- coupling diagnostic
def cross_gradient_dependence(model, x, a, config: JepaConfig, perturbation_seed=0, window=40, segment_length=500):
    """Relative change of expert-1's gradient when expert-2's logits are replaced by a fresh random draw,
    on one window from a fixed carried state (teacher = current student). 0 for separable objectives."""
    check_model(model, config.objective)
    if config.objective == "mono":
        return None
    x = np.asarray(x, dtype=np.int64); a = np.asarray(a, dtype=np.int64)
    spans = segments(len(x), segment_length)
    X = torch.as_tensor(np.stack([x[s:e] for s, e in spans])); A = torch.as_tensor(np.stack([a[s:e - 1] for s, e in spans]))
    ls = layers(model)
    with torch.no_grad():
        teacher = [layer.log_T().clone() for layer in ls]

    def grad1():
        model.zero_grad()
        log_f = init_beliefs(model, X[:, 0])
        log_h = [lf.detach() for lf in log_f]
        loss, *_ = window_loss(model, config.objective, log_f, teacher, log_h, X, A, 0, min(window, X.shape[1] - 1),
                               config.teacher_lookahead, config.interaction, config.temperature)
        loss.backward()
        return ls[0].W.grad.clone()

    g = grad1()
    saved = ls[1].W.detach().clone()
    with torch.no_grad():
        ls[1].W.copy_(torch.as_tensor(np.random.default_rng(perturbation_seed).normal(size=saved.shape)))
    g2 = grad1()
    with torch.no_grad():
        ls[1].W.copy_(saved)
    model.zero_grad()
    return float((g - g2).norm() / g.norm())
