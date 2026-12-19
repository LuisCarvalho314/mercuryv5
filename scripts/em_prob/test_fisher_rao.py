"""Numerical tests for fisher_rao.py (geodesic endpoints, normalisation, distances, fr_lag / fr_step constraints).

<jax python> -m pytest scripts/em_prob/test_fisher_rao.py -q      (or run as a script)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fisher_rao as fr  # noqa: E402


def tensors(seed=0, A=4, K=40, conc=0.3, boundary=False):
    r = np.random.default_rng(seed)
    P = r.dirichlet(np.full(K, conc), size=(A, K)); Q = r.dirichlet(np.full(K, conc), size=(A, K))
    if boundary:                                       # exact zeros, in one or both endpoints
        P[..., :5] = 0; Q[..., 3:8] = 0; P /= P.sum(-1, keepdims=True); Q /= Q.sum(-1, keepdims=True)
    return P, Q


def test_distance_matches_definition():
    P, Q = tensors()
    ref = 2 * np.arccos(np.clip(np.sum(np.sqrt(P * Q), -1), 0, 1))
    assert np.allclose(fr.row_distance(P, Q), ref, atol=1e-12, rtol=0)
    assert np.isclose(fr.distance(P, Q), np.sqrt(np.mean(ref ** 2)), atol=1e-12)
    assert fr.distance(P, P) == 0.0 and np.isclose(fr.distance(P, Q), fr.distance(Q, P), atol=1e-15)
    # disjoint supports: maximal distance pi per row
    a = np.zeros((1, 1, 4)); b = np.zeros((1, 1, 4)); a[..., :2] = .5; b[..., 2:] = .5
    assert np.isclose(fr.row_distance(a, b)[0, 0], np.pi, atol=1e-12)


def test_small_distances_accurate():
    P, _ = tensors(conc=1.0); r = np.random.default_rng(1)
    for eps in (1e-4, 1e-7, 1e-10):
        D = r.normal(size=P.shape) * P * eps; D -= P * D.sum(-1, keepdims=True); Q = P + D
        # first-order Fisher-Rao length: sqrt(sum (dp)^2 / p)
        lin = np.sqrt(np.sum(D ** 2 / P, -1))
        assert np.allclose(fr.row_distance(P, Q), lin, rtol=1e-3 if eps > 1e-6 else 1e-5, atol=1e-20), eps


def test_geodesic_endpoints_normalisation_nonnegativity():
    for boundary in (False, True):
        P, Q = tensors(boundary=boundary)
        assert np.max(np.abs(fr.geodesic(P, Q, 0.0) - P)) < 1e-15
        assert np.max(np.abs(fr.geodesic(P, Q, 1.0) - Q)) < 1e-15
        for lam in np.linspace(0, 1, 11):
            G = fr.geodesic(P, Q, lam)
            assert np.all(np.isfinite(G)) and np.all(G >= 0) and np.max(np.abs(G.sum(-1) - 1)) < 1e-14
            # zeros shared by both endpoints stay zero
            assert np.all(G[(P == 0) & (Q == 0)] == 0)
            # constant-speed geodesic: distance splits as lam : (1 - lam), row by row
            d = fr.row_distance(P, Q)
            assert np.allclose(fr.row_distance(P, G), lam * d, atol=1e-12)
            assert np.allclose(fr.row_distance(G, Q), (1 - lam) * d, atol=1e-12)
        # sum of squares before renormalisation is 1 up to rounding (renormalisation only removes rounding)
        u, v = np.sqrt(P), np.sqrt(Q); th = fr.row_angle(P, Q)[..., None]; lam = 0.37
        raw = (np.sin((1 - lam) * th) / np.sin(th) * u + np.sin(lam * th) / np.sin(th) * v) ** 2
        assert np.max(np.abs(raw.sum(-1) - 1)) < 1e-13


def test_geodesic_coincident_and_nearly_coincident():
    P, _ = tensors()
    assert np.max(np.abs(fr.geodesic(P, P, 0.3) - P)) < 1e-15
    Q = P.copy(); Q[0, 0, 0] += 1e-13; Q[0, 0, 1] -= 1e-13
    G = fr.geodesic(P, Q, 0.5)
    assert np.all(np.isfinite(G)) and np.max(np.abs(G - (P + Q) / 2)) < 1e-15


def test_arithmetic_vs_geodesic_differ_but_agree_to_first_order():
    P, Q = tensors(conc=1.0); lam = 1 - 2 ** (-1 / 80)
    gap = lambda e: np.max(np.abs(fr.geodesic(P, P + e * (Q - P), lam) - (P + lam * e * (Q - P))))
    assert gap(1.0) > 1e-6                                      # genuinely different updates
    r = gap(1e-3) / gap(1e-6)                                   # difference is second order in the step
    assert 1e5 < r < 1e7, r


def test_fr_lag_constraint():
    P, Q = tensors(); d = fr.distance(P, Q)
    for delta in (0.1 * d, 0.5 * d, d, 2 * d):
        lam = fr.lag_fraction(d, delta); G = fr.geodesic(P, Q, lam)
        assert fr.distance(G, Q) <= delta + 1e-12
        if delta >= d:
            assert lam == 0 and np.array_equal(G, fr.geodesic(P, Q, 0.0))
        else:
            assert np.isclose(fr.distance(G, Q), delta, atol=1e-12)           # minimum movement: lands exactly on delta
            assert np.isclose(fr.distance(P, G), d - delta, atol=1e-12)
    assert fr.lag_fraction(0.0, 0.1) == 0


def test_fr_step_constraint_and_finite_convergence():
    P, Q = tensors(); d = fr.distance(P, Q)
    for rho in (0.01 * d, 0.5 * d, d, 3 * d):
        lam = fr.step_fraction(d, rho); G = fr.geodesic(P, Q, lam)
        assert fr.distance(P, G) <= rho + 1e-12
        assert np.isclose(fr.distance(P, G), min(rho, d), atol=1e-12)
    assert fr.step_fraction(0.0, 0.1) == 0
    R, rho, k = P.copy(), 0.13 * d, 0                     # stationary student: reached in ceil(d / rho) updates
    while fr.distance(R, Q) > 1e-12 and k < 100:              # reaches Q to float resolution (~1e-16), then stays
        R = fr.geodesic(R, Q, fr.step_fraction(fr.distance(R, Q), rho)); k += 1
    assert k == int(np.ceil(d / rho)) and np.max(np.abs(R - Q)) < 1e-15
    R2 = fr.geodesic(R, Q, fr.step_fraction(fr.distance(R, Q), rho)); assert np.max(np.abs(R2 - Q)) < 1e-15


def test_fr_relative_constraint_and_degenerate_cases():
    P, Q = tensors(); d = fr.distance(P, Q)
    for c in (0.1, 0.5, 1.0, 2.0):
        for s in (0.0, 0.01 * d, 0.3 * d, d):
            lam = fr.relative_fraction(d, s, c); G = fr.geodesic(P, Q, lam)
            assert 0 <= lam <= 1 and np.all(np.isfinite(G))
            assert fr.distance(P, G) <= c * s + 1e-12                   # teacher movement <= c * student step
            assert np.isclose(fr.distance(P, G), min(c * s, d), atol=1e-12)
    assert fr.relative_fraction(d, 0.0, 0.5) == 0                       # stationary student -> stationary teacher
    assert fr.relative_fraction(0.0, 0.1, 0.5) == 0                     # coincident -> no movement
    assert fr.relative_fraction(0.0, 0.0, 0.5) == 0


def test_jax_matches_numpy():
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    P, Q = tensors(boundary=True)
    f = jax.jit(lambda a, b, l: (fr.distance(a, b), fr.geodesic(a, b, l), fr.lag_fraction(fr.distance(a, b), 0.2),
                                 fr.step_fraction(fr.distance(a, b), 0.05)))
    g = jax.jit(lambda d, s: fr.relative_fraction(d, s, 0.4))
    for dd, ss in ((0.3, 0.1), (0.0, 0.1), (0.3, 0.0), (0.0, 0.0)):
        assert abs(float(g(dd, ss)) - fr.relative_fraction(dd, ss, 0.4)) < 1e-15
    dj, Gj, lj, sj = f(jnp.asarray(P), jnp.asarray(Q), 0.3)
    d = fr.distance(P, Q)
    assert abs(float(dj) - d) < 1e-14 and np.max(np.abs(np.asarray(Gj) - fr.geodesic(P, Q, 0.3))) < 1e-15
    assert abs(float(lj) - fr.lag_fraction(d, 0.2)) < 1e-15 and abs(float(sj) - fr.step_fraction(d, 0.05)) < 1e-15



def test_arithmetic_step_fraction():
    """Arithmetic FR-step: constraint holds, binds to tolerance when d > rho, lam = 1 when d <= rho, rows stay
    normalised, structural zeros (shared by both endpoints) stay zero, distance monotone along the segment."""
    rng = np.random.default_rng(3)
    for trial in range(20):
        P = rng.dirichlet(np.full(12, 0.3), size=(4, 12)); Q = rng.dirichlet(np.full(12, 0.3), size=(4, 12))
        P[..., :2] = 0; Q[..., :2] = 0; P /= P.sum(-1, keepdims=True); Q /= Q.sum(-1, keepdims=True)
        d = fr.distance(P, Q)
        for rho in (d * 0.01, d * 0.3, d * 0.9, d * 1.5):
            lam = fr.arithmetic_step_fraction(P, Q, rho); R = (1 - lam) * P + lam * Q; u = fr.distance(P, R)
            assert 0 <= lam <= 1 and u <= rho * (1 + 1e-12) + 1e-15, (lam, u, rho)
            if d > rho:
                assert abs(u - rho) <= 1e-9 * rho, (u, rho)
            else:
                assert lam == 1
            assert np.allclose(R.sum(-1), 1, atol=1e-14) and np.all(R[..., :2] == 0) and np.all(R >= 0)
        ls = np.linspace(0, 1, 101); ds = [fr.distance(P, (1 - l) * P + l * Q) for l in ls]
        assert np.all(np.diff(ds) >= -1e-14)
    import jax.numpy as jnp
    lj = float(fr.arithmetic_step_fraction(jnp.asarray(P), jnp.asarray(Q), float(d * 0.3)))
    assert abs(lj - fr.arithmetic_step_fraction(P, Q, d * 0.3)) < 1e-12

if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok", name)
