"""Multiplicative log-space composition of two grad-CSCG experts (parameter-free, fixed lambda).

Expert predictive (or posterior) distributions p^(1) over N1 clones and p^(2) over N2 clones, u = log p^(1),
v = log p^(2). Joint clone-pair scores and coupled joint:

    s_ij = (u_i + v_j - lambda u_i v_j) / tau,      q_ij = exp(s_ij) / sum_kl exp(s_kl)

lambda = 0, tau = 1: q = p^(1) (x) p^(2) exactly (sum p1 p2 = 1). tau != 1, lambda = 0: the factorisable
temperature control. Equivalent forms (tau = 1):

    q_ij  ∝ p1_i p2_j exp(-lambda log p1_i log p2_j)
    q(j | i) ∝ p2_j ** (1 - lambda u_i),   q(i | j) ∝ p1_i ** (1 - lambda v_j)

Since u, v <= 0 the exponent 1 - lambda u_i >= 1: the interaction tempers (sharpens) each expert's distribution
conditionally on the *improbability* of the partner's state. A certain partner state (u_i = 0) leaves the other
expert's conditional untouched; pairs of two improbable states are suppressed super-multiplicatively. The dependence
it creates is a function of the two probabilities only (confidence-gated), never of clone identity.

Structural zeros: an entry with log-probability <= STRUCTURAL (the finite NEG_INF mask of the codebase) is an exact
zero. Every pair containing one gets score -inf (never u * v of two masked values, never clamped mass).

Objective (pure JEPA): L = KL(sg[F(b^T_1, b^T_2)] || F(p^S_1, p^S_2)), evaluated on the teacher's support only.
Gradient (tau = 1), with qS, qT the student / teacher couplings:

    dL/ds_ij = qS_ij - qT_ij
    dL/du_i  = sum_j (qS_ij - qT_ij) (1 - lambda v_j)
    d2L/du_i dv_j = -lambda (qS_ij - qT_ij)  +  [shared-normalisation terms through qS]

so the gradient reaching expert 1 depends on expert 2's whole log-distribution v (not only its observation marginal)
for lambda > 0, and is p1 - q1^T (independent of expert 2) for lambda = 0.
"""
from __future__ import annotations

import numpy as np
import torch

from .torch_gradient import NEG_INF

STRUCTURAL = NEG_INF / 2
DIAGNOSTICS = True        # per-transition training statistics (no effect on the loss); off for cost benchmarks


def log_compose(lu, lv, lam=0., tau=1.):
    """Coupled joint log-probabilities [..., N1, N2] from expert log-probabilities [..., N1], [..., N2]."""
    ok_u, ok_v = lu > STRUCTURAL, lv > STRUCTURAL
    u = torch.where(ok_u, lu, torch.zeros_like(lu))[..., :, None]
    v = torch.where(ok_v, lv, torch.zeros_like(lv))[..., None, :]
    s = u + v
    if lam:
        s = s - lam * u * v
    if tau != 1.:
        s = s / tau
    s = s.masked_fill(~(ok_u[..., :, None] & ok_v[..., None, :]), float("-inf"))
    flat = s.flatten(-2)
    return (flat - torch.logsumexp(flat, dim=-1, keepdim=True)).view_as(s)


def kl_on_support(lq_target, lq_student):
    """KL(target || student) over the target's support, per leading index. Inputs [..., N1, N2]."""
    t = lq_target.flatten(-2); s = lq_student.flatten(-2)
    q = t.exp()
    return torch.where(q > 0, q * (t - s), torch.zeros_like(q)).sum(-1)


def obs_matrix(clone_obs, n_obs):
    return torch.nn.functional.one_hot(torch.as_tensor(clone_obs), n_obs).to(torch.float64)


def coupled_obs_prob(lq, M1, M2):
    """Mass of the coupled joint on each observation's compatible block C(x) x C(x): [..., n_obs] (raw; sums to the
    compatible mass) and its normalisation over observations (the compatibility-conditioned readout; = the
    product-of-experts readout at lambda = 0)."""
    raw = torch.einsum("...ij,io,jo->...o", lq.exp(), M1, M2)
    return raw, raw / raw.sum(-1, keepdim=True)


def entropy(lp, dims):
    p = lp.exp()
    return -torch.where(p > 0, p * lp, torch.zeros_like(p)).sum(dims)


def joint_statistics(lq, lp1=None, lp2=None, x=None, M1=None, M2=None):
    """Diagnostics of a coupled joint [B, N1, N2] (and the expert distributions it was built from)."""
    q = lq.exp()
    q1, q2 = q.sum(-1), q.sum(-2)
    l1 = torch.log(q1).clamp_min(NEG_INF); l2 = torch.log(q2).clamp_min(NEG_INF)
    H = entropy(lq, (-2, -1)); H1 = entropy(l1, -1); H2 = entropy(l2, -1)
    out = dict(joint_entropy=H, coupled_marginal_entropy_1=H1, coupled_marginal_entropy_2=H2,
               mutual_information=(H1 + H2 - H).clamp_min(0.), max_joint_probability=q.flatten(-2).max(-1).values)
    if lp1 is not None:
        out["expert_entropy_1"] = entropy(lp1, -1); out["expert_entropy_2"] = entropy(lp2, -1)
        out["marginal_distortion_1"] = 0.5 * (q1 - lp1.exp()).abs().sum(-1)
        out["marginal_distortion_2"] = 0.5 * (q2 - lp2.exp()).abs().sum(-1)
    if M1 is not None:
        # within-observation dependence: MI of the coupled joint restricted to C(o) x C(o), mass-weighted over o
        mi_w, mass_w = torch.zeros(q.shape[0], dtype=q.dtype), torch.zeros(q.shape[0], dtype=q.dtype)
        for o in range(M1.shape[1]):
            i1 = M1[:, o] > 0; i2 = M2[:, o] > 0
            block = q[:, i1][:, :, i2]
            m = block.sum((-2, -1))
            keep = m > 1e-300
            if not keep.any():
                continue
            bn = block[keep] / m[keep, None, None]
            lb = torch.log(bn).clamp_min(NEG_INF)
            hb = entropy(lb, (-2, -1)); h1 = entropy(torch.log(bn.sum(-1)).clamp_min(NEG_INF), -1)
            h2 = entropy(torch.log(bn.sum(-2)).clamp_min(NEG_INF), -1)
            mi_w[keep] += m[keep] * (h1 + h2 - hb).clamp_min(0.); mass_w[keep] += m[keep]
        out["within_observation_mutual_information"] = mi_w / mass_w.clamp_min(1e-300)
        if x is not None:
            i1 = M1[:, x]; i2 = M2[:, x]                                    # [N1, B], [N2, B]
            block = q * i1.T[:, :, None] * i2.T[:, None, :]
            m = block.sum((-2, -1))
            lb = torch.log(block / m[:, None, None]).clamp_min(NEG_INF)
            out["within_observation_conditional_entropy"] = entropy(lb, (-2, -1)).masked_fill(m <= 0, 0.)
    return out


def logint_terms(lp1, lp2, lq1, lq2, x, lam, tau, M1, M2):
    """Per-row JEPA loss and diagnostics for one transition. lp_k: student log predictions over all clones;
    lq_k: teacher log posteriors (structural zeros off C(x))."""
    lS = log_compose(lp1, lp2, lam, tau)
    with torch.no_grad():
        lT = log_compose(lq1, lq2, lam, tau)
    loss = kl_on_support(lT, lS)
    out = {"loss": loss}
    if not DIAGNOSTICS:
        return out
    with torch.no_grad():
        raw, cond = coupled_obs_prob(lS, M1, M2)
        rows = torch.arange(x.shape[0])
        out["nll_coupled"] = -torch.log(cond[rows, x])
        out["coupled_compatible_mass"] = raw.sum(-1)
        st = joint_statistics(lS, lp1, lp2, x, M1, M2)
        tt = joint_statistics(lT)
        out.update({f"student_{k}": v for k, v in st.items()})
        out["teacher_joint_entropy"] = tt["joint_entropy"]
        out["teacher_mutual_information"] = tt["mutual_information"]
        out["teacher_student_entropy_difference"] = tt["joint_entropy"] - st["joint_entropy"]
    return out


def loss_function(lam, tau, M1, M2):
    """(lp1, lp2, lq1, lq2, x) -> per-row loss (for the contextual-dependence diagnostic)."""
    return lambda lp1, lp2, lq1, lq2, x: kl_on_support(log_compose(lq1, lq2, lam, tau).detach(), log_compose(lp1, lp2, lam, tau))


def temperature_for_entropy(lp1, lp2, target, lo=0.05, hi=1.0, iters=60):
    """tau in [lo, hi] such that the mean entropy of the factorisable tempered product of (lp1, lp2) equals target
    (bisection; entropy is increasing in tau). Training-only statistics are passed in by the caller."""
    def H(t):
        with torch.no_grad():
            return float(entropy(log_compose(lp1, lp2, 0., t), (-2, -1)).mean())
    if H(hi) <= target:
        return hi
    if H(lo) >= target:
        return lo
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if H(mid) < target else (lo, mid)
    return 0.5 * (lo + hi)


def conditional_exponent_check(lp1, lp2, lam):
    """Max |q(j|i) - normalise(p2 ** (1 - lam u_i))| (closed-form conditional; tau = 1)."""
    lq = log_compose(lp1, lp2, lam)
    cond = lq - torch.logsumexp(lq, -1, keepdim=True)
    expo = (1 - lam * lp1)[..., :, None] * lp2[..., None, :]
    ref = expo - torch.logsumexp(expo, -1, keepdim=True)
    return float((cond.exp() - ref.exp()).abs().max())


def numpy_compose(p1, p2, lam=0., tau=1.):
    """Numpy convenience for evaluation: probabilities in, coupled joint [B, N1, N2] out."""
    with torch.no_grad():
        l1 = torch.log(torch.as_tensor(np.asarray(p1, dtype=np.float64))).clamp_min(NEG_INF)
        l2 = torch.log(torch.as_tensor(np.asarray(p2, dtype=np.float64))).clamp_min(NEG_INF)
        return log_compose(l1, l2, lam, tau).exp().numpy()
