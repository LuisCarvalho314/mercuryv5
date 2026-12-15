"""Alternative belief readouts for monolithic CSCGs: 'filter' (causal; the established readout), 'smoothed' (exact
forward-backward over the whole walk) and 'viterbi' (one-hot MAP clone path). Evaluation-only.

The established evaluators obtain beliefs from dc.filter_walk(model, x, a)["top_beliefs"]. readout(mode) patches
that function (in the calling process) so that top_beliefs holds smoothed posteriors or the Viterbi path, while
log_p (the causal predictive log-likelihood) is ALWAYS the filtering one. Metrics that predict forward from a belief
(open-loop rollouts) or score prediction (NLL) are causal by definition and must be taken from the filtering readout:
a smoothed / Viterbi belief at t has already seen x_{t+1:}. Callers drop those keys from non-filter outputs.
"""
from __future__ import annotations

import contextlib

import numpy as np
from scipy.special import logsumexp

from mercury_runs.algorithms.cscg import deep_cscg as dc

_ORIGINAL = dc.filter_walk
MODES = ("filter", "smoothed", "viterbi")
CAUSAL_ONLY_PREFIXES = ("open",)           # keys computed by forward prediction from a belief
CAUSAL_ONLY_KEYS = ("nll_bits", "model_nll_bits")


def _layer_arrays(model):
    layer = model.output
    return layer.log_T().detach().cpu().numpy(), layer.obs_mask.detach().cpu().numpy()


def smoothed(model, x, a):
    log_T, mask = _layer_arrays(model)
    n, N = len(x), log_T.shape[1]
    la = np.zeros((n, N)); la[0] = mask[x[0]] - logsumexp(mask[x[0]])
    for t in range(n - 1):
        v = logsumexp(la[t][:, None] + log_T[a[t]], axis=0) + mask[x[t + 1]]
        la[t + 1] = v - logsumexp(v)
    lb = np.zeros((n, N))
    for t in range(n - 2, -1, -1):
        v = logsumexp(log_T[a[t]] + (mask[x[t + 1]] + lb[t + 1])[None, :], axis=1)
        lb[t] = v - logsumexp(v)
    lg = la + lb
    return np.exp(lg - logsumexp(lg, axis=1, keepdims=True))


def viterbi(model, x, a):
    log_T, mask = _layer_arrays(model)
    n, N = len(x), log_T.shape[1]
    delta = mask[x[0]].copy(); back = np.zeros((n, N), dtype=np.int64)
    for t in range(n - 1):
        s = delta[:, None] + log_T[a[t]]
        back[t + 1] = s.argmax(0)
        delta = s.max(0) + mask[x[t + 1]]
    path = np.zeros(n, dtype=np.int64); path[-1] = int(delta.argmax())
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    out = np.zeros((n, N)); out[np.arange(n), path] = 1.
    return out


def _patched(mode):
    fn = smoothed if mode == "smoothed" else viterbi

    def filter_walk(model, x, a, lesion=()):
        r = _ORIGINAL(model, x, a, lesion)
        if model.arm != "monolithic" or lesion:
            raise NotImplementedError(f"{mode} readout is implemented for monolithic CSCGs only")
        r["top_beliefs"] = fn(model, np.asarray(x, dtype=np.int64), np.asarray(a, dtype=np.int64))
        return r
    return filter_walk


@contextlib.contextmanager
def readout(mode):
    if mode == "filter":
        yield; return
    dc.filter_walk = _patched(mode)
    try:
        yield
    finally:
        dc.filter_walk = _ORIGINAL


def strip_causal(d):
    """Remove metrics that are only meaningful under the causal (filtering) readout."""
    return {k: v for k, v in d.items() if not (k.startswith(CAUSAL_ONLY_PREFIXES) or k in CAUSAL_ONLY_KEYS)}
