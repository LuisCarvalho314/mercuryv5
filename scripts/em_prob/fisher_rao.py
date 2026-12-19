"""Fisher-Rao geometry of a CSCG transition tensor (a product of categorical simplices, one per action-conditioned row).

Row distance       d_FR(p, q) = 2 arccos(sum_j sqrt(p_j q_j)) = 2 theta, theta = angle between u = sqrt p, v = sqrt q.
Tensor distance    D_FR(P, Q) = sqrt( (1 / (A S)) sum_{a,i} d_FR^2(P^a_i, Q^a_i) )   (uniform fixed row weights).
Geodesic           Geo(p, q; lam) = [ sin((1 - lam) theta) / sin theta * u + sin(lam theta) / sin theta * v ]^2,
                   applied row by row with one lam for the whole tensor; d_FR(Geo, q) = (1 - lam) d_FR(p, q) and
                   d_FR(p, Geo) = lam d_FR(p, q).

Teacher rules (lam = interpolation fraction from teacher towards the new student, d = D_FR(teacher, new student)):
  geo_hlXXX    lam = 1 - beta, beta = 2^(-1/h)             (the arithmetic EMA's timescale, geodesic interpolation)
  fr_lag       lam = max(0, 1 - delta / d)                  (separation kept <= delta, minimum movement)
  fr_step      lam = min(1, rho / d)                        (movement <= rho per update)
  fr_relative  lam = min(1, kappa_rel s / d)                (movement <= kappa_rel x the student's step s)

Numerics: theta is computed as 2 arcsin(|u - v| / 2), algebraically equal to arccos(u . v) but accurate for nearly
coincident rows (arccos of a number within 1e-16 of 1 is only good to ~1e-8). For theta < THETA_SMALL the slerp weights
take their limits (1 - lam, lam) (error O(theta^2) relative, below float64 resolution there). u, v >= 0 and theta <= pi/2,
so both weights are >= 0 and the result is non-negative; it is renormalised to sum 1 to remove float rounding only
(|sum - 1| ~ 1e-16; no floor, no smoothing). Works on numpy or jax arrays (xp = jax.numpy inside jit).
"""
from __future__ import annotations

import numpy as np

THETA_SMALL = 1e-9


def _xp(x):
    return np if isinstance(x, (np.ndarray, np.generic, float, int)) else __import__("jax.numpy", fromlist=["numpy"])


def row_angle(P, Q):
    """theta per row [..., rows] (half the Fisher-Rao distance)."""
    xp = _xp(P); u, v = xp.sqrt(P), xp.sqrt(Q)
    h = xp.sqrt(xp.sum((u - v) ** 2, -1)) / 2
    return 2 * xp.arcsin(xp.clip(h, 0., 1.))


def row_distance(P, Q):
    """d_FR per row = 2 theta."""
    return 2 * row_angle(P, Q)


def distance(P, Q):
    """D_FR: root-mean-square row distance over all A x S action-conditioned rows (uniform weights)."""
    xp = _xp(P); d = row_distance(P, Q)
    return xp.sqrt(xp.mean(d ** 2))


def geodesic(P, Q, lam):
    """Geo(P, Q; lam) row by row; lam a scalar in [0, 1] shared by all rows; lam = 0 -> P, lam = 1 -> Q."""
    xp = _xp(P); u, v = xp.sqrt(P), xp.sqrt(Q); th = row_angle(P, Q)[..., None]
    small = th < THETA_SMALL; ths = xp.where(small, 1., th); s = xp.sin(ths)
    w1 = xp.where(small, 1. - lam, xp.sin((1. - lam) * ths) / s)
    w2 = xp.where(small, lam, xp.sin(lam * ths) / s)
    G = (w1 * u + w2 * v) ** 2
    return G / xp.sum(G, -1, keepdims=True)


def lag_fraction(d, delta):
    """fr_lag: minimum geodesic movement keeping D_FR(teacher, student) <= delta."""
    xp = _xp(d)
    return xp.where(d > delta, 1. - delta / xp.where(d > 0, d, 1.), 0.)


def step_fraction(d, rho):
    """fr_step: movement capped at rho per update; coincident teacher and student -> no movement."""
    xp = _xp(d)
    return xp.where(d > 0, xp.minimum(1., rho / xp.where(d > 0, d, 1.)), 0.)


def relative_fraction(d, s, kappa_rel):
    """fr_relative: movement capped at kappa_rel * s (s = the student's Fisher-Rao step this iteration);
    no student movement or coincident teacher and student -> no movement."""
    xp = _xp(d)
    return xp.where((d > 0) & (s > 0), xp.minimum(1., kappa_rel * s / xp.where(d > 0, d, 1.)), 0.)


BISECT_ITERS = 64


def arithmetic_step_fraction(P, Q, rho, iters=BISECT_ITERS):
    """Largest lam in [0, 1] with distance(P, (1 - lam) P + lam Q) <= rho (arithmetic FR-step), by bisection.

    lam = 1 when distance(P, Q) <= rho. Otherwise the returned lam is the feasible end of the bracket, so the constraint
    always holds, and binds to within the bisection resolution 2^-iters in lam. Valid because the distance is
    nondecreasing in lam along the segment: each row's Bhattacharyya coefficient sum_i sqrt(p_i ((1 - lam) p_i + lam q_i))
    is concave in lam with derivative sum_i (q_i - p_i) / 2 <= 0 at lam = 0, hence nonincreasing on [0, 1].
    """
    xp = _xp(P)
    d = distance(P, Q)
    lo, hi = xp.zeros_like(d), xp.ones_like(d)
    for _ in range(iters):
        mid = (lo + hi) / 2
        ok = distance(P, (1 - mid) * P + mid * Q) <= rho
        lo, hi = xp.where(ok, mid, lo), xp.where(ok, hi, mid)
    return xp.where(d <= rho, xp.ones_like(d), lo)
