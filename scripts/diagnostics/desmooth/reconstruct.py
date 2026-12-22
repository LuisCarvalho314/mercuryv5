"""Direct algebraic reconstruction of the unsmoothed CSCG student / EM tensor from a smoothed checkpoint.

Trainer (em_core m_step, every rule): T[a,i,j] = (C[a,i,j] + kappa) / (N[a,i] + K kappa), K = all destination clones.
Entries whose observation triple (clone_obs[i], a, clone_obs[j]) never occurs in the training stream have C = 0 exactly
(they are never on a path consistent with the data), so they all equal the row baseline b[a,i] = kappa / (N + K kappa).
  T_raw = (T - b) / sum_j (T - b)  = C / N           (float64; known zero-count entries set to exactly 0)
No floors, thresholds or pseudocounts are applied to the result. Diagnostics, per tensor:
  baseline_spread_ulp   max over rows of (max - min) / b of the known-zero entries, in float32 ulps (b's precision)
  rounding_negatives    other entries with T - b < 0 within float32 rounding (|T - b| <= TOL * max(T, b)) -> set to 0
  genuine_negatives     other entries with T - b below that tolerance (reconstruction error; tensor marked failed)
  near_baseline         other entries with 0 <= T - b <= TOL * max(T, b): C ~ 0 not structurally known; kept as computed
  unidentifiable_rows   rows without any known-zero entry (b not exposed)                         -> unresolved
  zero_count_rows       rows whose mass sum_j (T - b) is within rounding of 0 (N ~ 0; trainer stored a uniform row;
                        the unsmoothed fallback, keep-previous-row, is not recoverable from one checkpoint) -> unresolved
  ill_conditioned_rows  rows whose rounding bound on the mass exceeds 1e-3 of the mass (reported; reconstructed as is)
  max_row_tv_error_bound  max over rows of that bound (a conservative bound on each row's TV error)
  row_norm_error        max |sum_j T_raw - 1| over resolved rows
Unresolved rows are reported and left NaN; such tensors are not evaluated.
"""
from __future__ import annotations
import numpy as np

EPS32 = float(np.finfo(np.float32).eps)          # 2^-23; float32 rounding is <= EPS32 / 2 relative
TOL = 2 * EPS32                                  # per-entry rounding allowance (4 half-ulps), relative to max(T, b)
ILL = 1e-3


def zero_count_mask(P) -> np.ndarray:
    """[A, K, K] True where (clone_obs[i], a, clone_obs[j]) never occurs in the training stream (x, a)."""
    x, a, co = np.asarray(P["x"]), np.asarray(P["a"]), np.asarray(P["clone_obs"])
    A = int(np.asarray(P["T0"]).shape[0]); ns = int(max(co.max(), x.max())) + 1
    seen = np.zeros((A, ns, ns), bool); seen[a, x[:-1], x[1:]] = True
    return ~seen[:, co[:, None], co[None, :]]


def reconstruct(T_smooth, mask):
    T = np.asarray(T_smooth, np.float64); A, K, _ = T.shape; m = mask
    nmask = m.sum(-1); unident = nmask == 0
    Tm = np.where(m, T, np.nan)
    with np.errstate(invalid="ignore", all="ignore"):
        b = np.nanmean(Tm, -1); spread = (np.nanmax(Tm, -1) - np.nanmin(Tm, -1)) / b
    D = T - b[..., None]; scale = np.maximum(T, b[..., None]); tol = TOL * scale
    other = ~m & ~unident[..., None]
    rneg = other & (D < 0) & (D >= -tol); gneg = other & (D < -tol); near = other & (D >= 0) & (D <= tol)
    D = np.where(m | rneg, 0., D)
    mass = D.sum(-1); mass_err = (tol * ~m).sum(-1) + K * EPS32 * np.nan_to_num(b)
    zero_rows = ~unident & (mass <= mass_err); ill = ~unident & ~zero_rows & (mass_err > ILL * mass)
    unresolved = unident | zero_rows
    with np.errstate(invalid="ignore", divide="ignore"):
        R = D / mass[..., None]
    R[unresolved] = np.nan
    ok = ~unresolved
    rep = dict(rows=int(A * K), known_zero_entries=int(m.sum()), baseline_spread_ulp=float(np.nanmax(spread[ok]) / EPS32) if ok.any() else None,
               rounding_negatives=int(rneg.sum()), genuine_negatives=int(gneg.sum()), near_baseline=int(near.sum()),
               unidentifiable_rows=int(unident.sum()), zero_count_rows=int(zero_rows.sum()), ill_conditioned_rows=int(ill.sum()),
               min_row_mass=float(mass[ok].min()) if ok.any() else None,
               max_row_tv_error_bound=float((mass_err[ok] / mass[ok]).max()) if ok.any() else None,   # rounding bound on the row TV error
               row_norm_error=float(np.abs(R[ok].sum(-1) - 1).max()) if ok.any() else None,
               exact_zeros=int((R[ok] == 0).sum()))
    rep["failed"] = bool(gneg.any() or unresolved.any() or (rep["baseline_spread_ulp"] or 0) > 8)
    return R, rep
