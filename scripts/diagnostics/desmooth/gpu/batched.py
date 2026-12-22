"""Batched (models x sequences) evaluation kernels on Apple GPU (torch MPS) or CPU (torch), float32, no floors.

Numerical reference: jax_landscape_projection.WalkDecoder (full decoder: em_core batch_forward / batch_backward with padded
clone blocks; uniform clone prior on x_0; argmax over the symbol's clones, smallest id on ties; nll -log2 [k0/K, c_1..]),
filter_bench.BlockFilter (carried causal filter, in-scan calibration counts, beliefs at stride-16 starts) and
openloop_backfill.backfill.openloop (dense propagation, method-C scoring with per-fold calibration matrices).

Layout per (room, allocation): every model shares the walks, their segmentation and the clone blocks, so the block table
G [M, 4 m m, Bmax, Bmax] is gathered once per batch and indexed per step by each sequence's block id: no dense
time x transition tensor is formed. The backward pass recomputes the forward filter from checkpoints every R steps.
"""
from __future__ import annotations
import numpy as np
import torch


class Layout:
    def __init__(self, clone_obs, device):
        co = np.asarray(clone_obs, np.int64); self.nc = np.bincount(co); self.m = len(self.nc); self.K = len(co); self.B = int(self.nc.max())
        st = np.r_[0, np.cumsum(self.nc)[:-1]]; r = np.arange(self.B)
        self.ids = st[:, None] + np.minimum(r[None, :], self.nc[:, None] - 1); self.valid = r[None, :] < self.nc[:, None]
        self.first = st; self.dev = device
        a, x, y = (v.ravel() for v in np.meshgrid(np.arange(4), np.arange(self.m), np.arange(self.m), indexing="ij"))
        self.ga = torch.as_tensor(a[:, None, None], device=device); self.gs = torch.as_tensor(self.ids[x][:, :, None], device=device)
        self.gd = torch.as_tensor(self.ids[y][:, None, :], device=device)
        self.gval = torch.as_tensor((self.valid[x][:, :, None] & self.valid[y][:, None, :]).astype(np.float32), device=device)
        self.mask = torch.as_tensor(self.valid, device=device); self.clones = torch.as_tensor(self.nc.astype(np.float32), device=device)

    def blocks(self, T):                                   # T [M, 4, K, K] float32 (device) -> [M, 4 m m, B, B]
        return T[:, self.ga, self.gs, self.gd] * self.gval

    def start(self, x0):                                   # x0 [W] long (device) -> [W, B]
        return self.mask[x0].float() / self.clones[x0][:, None]


def _pick(L, w, sym):                                      # argmax over the symbol's valid clones (first on ties)
    return torch.where(L.mask[sym], w, torch.full_like(w, -1.)).argmax(-1)


@torch.no_grad()
def decode_full(L, G, x, inc, R=100, filt=None):
    """Smoothed-marginal argmax decode of W equal-length sequences under M models.
    x, inc: [W, n] numpy (inc[t] = action into x_t). Returns states [M, W, n] (global clone ids, numpy int64) and c [M, W, n-1]
    (float32 numpy, the forward normalisers). filt: optional callback(t, f_t) during the first forward pass (t = 1..n-1)."""
    dev = L.dev; M = G.shape[0]; W, n = x.shape; m = L.m
    seg = torch.as_tensor(((inc[:, 1:] * m + x[:, :-1]) * m + x[:, 1:]).T.copy(), device=dev)       # [n-1, W]
    xs = torch.as_tensor(x.T.copy(), device=dev)                                                       # [n, W]
    f0 = L.start(xs[0]).expand(M, W, L.B).contiguous(); f = f0
    c_hist = torch.empty((M, W, n - 1), dtype=torch.float32, device=dev); ck = {0: f0}

    def step(f, t):
        p = torch.matmul(f.unsqueeze(-2), G[:, seg[t]]).squeeze(-2); c = p.sum(-1)
        return p / c.unsqueeze(-1), c
    for t in range(n - 1):
        f, c = step(f, t); c_hist[:, :, t] = c
        if filt is not None:
            filt(t + 1, f)
        if (t + 1) % R == 0 and t + 1 < n - 1:
            ck[t + 1] = f
    states = torch.empty((M, W, n), dtype=torch.int16, device=dev)
    b = L.start(xs[n - 1]).expand(M, W, L.B).contiguous()
    for t0 in sorted(ck, reverse=True):
        t1 = min(t0 + R, n - 1); buf = []; g = ck[t0]
        for t in range(t0, t1):
            g, _ = step(g, t); buf.append(g)                                                           # f_{t+1}
        for t in range(t1 - 1, t0 - 1, -1):
            states[:, :, t + 1] = _pick(L, buf[t - t0] * b, xs[t + 1])
            nb = torch.matmul(G[:, seg[t]], b.unsqueeze(-1)).squeeze(-1); b = nb / nb.sum(-1, keepdim=True)
    states[:, :, 0] = _pick(L, f0 * b, xs[0])
    st = states.cpu().numpy().astype(np.int64) + L.first[x][None]
    return st, c_hist.cpu().numpy()


def nll_bits(L, x, c):
    """Per-sequence -log2 p(x_t | x_<t), exactly as WalkDecoder._batch (float64 on the host; NaN row on zero probability)."""
    k0 = L.valid[x[:, 0]].sum(-1); out = []
    for j in range(x.shape[0]):
        cj = c[j].astype(np.float64)
        out.append(-np.log2(np.r_[k0[j] / L.K, cj]) if (np.isfinite(cj).all() and (cj > 0).all()) else np.full(x.shape[1], np.nan))
    return out


class FilterCalib:
    """BlockFilter on the fly: calibration counts C [M, W, n_cells, B] (float32) and beliefs at the stride starts."""

    def __init__(self, L, M, x, cells, starts, n_cells):
        dev = L.dev; W, n = x.shape; self.L, self.W, self.n_cells = L, W, n_cells
        self.C = torch.zeros((M, W * n_cells, L.B), dtype=torch.float32, device=dev)
        self.cells = torch.as_tensor(cells.T.copy(), device=dev); self.base = torch.arange(W, device=dev) * n_cells
        S = max(len(s) for s in starts); self.keep = torch.zeros((M, W, S, L.B), dtype=torch.float32, device=dev)
        at = {}
        for w, s in enumerate(starts):
            for j, t in enumerate(s):
                at.setdefault(int(t), ([], []))[0].append(w); at[int(t)][1].append(j)
        self.at = {t: (torch.as_tensor(a, device=dev), torch.as_tensor(b, device=dev)) for t, (a, b) in at.items()}

    def __call__(self, t, f):
        self.C.index_add_(1, self.base + self.cells[t], f)
        if t in self.at:
            w, j = self.at[t]; self.keep[:, w, j] = f[:, w]

    def init(self, f0):
        self.__call__(0, f0)


@torch.no_grad()
def filter_only(L, G, x, inc, fc):
    """Carried causal filter over full walks (when the decoder's sequences are segmented)."""
    dev = L.dev; M = G.shape[0]; m = L.m
    seg = torch.as_tensor(((inc[:, 1:] * m + x[:, :-1]) * m + x[:, 1:]).T.copy(), device=dev)
    f = L.start(torch.as_tensor(x[:, 0], device=dev)).expand(M, x.shape[0], L.B).contiguous(); fc.init(f)
    for t in range(x.shape[1] - 1):
        p = torch.matmul(f.unsqueeze(-2), G[:, seg[t]]).squeeze(-2); f = p / p.sum(-1, keepdim=True); fc(t + 1, f)


def calib_dense(L, fc, sym_of_cell):
    """fc.C -> Cw [M, W, n_cells, K] float64 (filter_bench.BlockFilter.to_dense) on the host."""
    C = fc.C.view(fc.C.shape[0], fc.W, fc.n_cells, L.B).cpu().numpy(); M = C.shape[0]
    Cw = np.zeros((M, fc.W, fc.n_cells, L.K))
    for s in range(fc.n_cells):
        v = L.valid[sym_of_cell[s]]; Cw[:, :, s, L.ids[sym_of_cell[s]][v]] = C[:, :, s, v]
    return Cw


@torch.no_grad()
def openloop(L, Tdense, Dt, fc, x, inc, cells, starts, H, HMAX, PER, chunk=20000):
    """backfill.openloop for M models at once. Tdense [M, 4, K, K] float32 (device); Dt [M, n_cells, K, W] float32 (device).
    Returns Gacc [M, len(H), W, PER, W] float64 and N [W, PER] (host); non-finite count of start beliefs."""
    dev = L.dev; M = Tdense.shape[0]; W = x.shape[0]; K = L.K
    wi_all = np.concatenate([np.full(len(s), w) for w, s in enumerate(starts)]); t_all = np.concatenate(starts)
    j_all = np.concatenate([np.arange(len(s)) for s in starts]); N = np.zeros((W, PER)); np.add.at(N, (wi_all, t_all % PER), 1)
    sym = x[wi_all, t_all]; dense_idx = torch.as_tensor(L.ids[sym], device=dev); dvalid = torch.as_tensor(L.valid[sym], device=dev)
    Gacc = torch.zeros((M, len(H), W * PER, W), dtype=torch.float32, device=dev); bad = 0
    for c0 in range(0, len(t_all), chunk):
        sl = slice(c0, c0 + chunk); wi, t = wi_all[sl], t_all[sl]; n = len(t)
        kb = fc.keep[:, torch.as_tensor(wi, device=dev), torch.as_tensor(j_all[sl], device=dev)]           # [M, n, B]
        b = torch.zeros((M, n, K), dtype=torch.float32, device=dev)
        b.scatter_add_(2, dense_idx[sl].expand(M, n, L.B), kb * dvalid[sl])                               # block -> dense (padded slots add 0)
        bad += int((~torch.isfinite(b)).any(-1).sum().item())
        bins = torch.as_tensor(wi * PER + t % PER, device=dev)
        for k in range(HMAX + 1):
            if k in H:
                truth = cells[wi, t + k]; hi = H.index(k)
                for s in np.unique(truth):
                    sel = torch.as_tensor(np.flatnonzero(truth == s), device=dev)
                    Gacc[:, hi].index_add_(1, bins[sel], torch.matmul(b[:, sel], Dt[:, s]))
            if k < HMAX:
                act = inc[wi, t + k + 1]; nb = torch.empty_like(b)
                for a in range(4):
                    sel = torch.as_tensor(np.flatnonzero(act == a), device=dev)
                    if len(sel):
                        nb[:, sel] = torch.matmul(b[:, sel], Tdense[:, a])
                b = nb
    return Gacc.view(M, len(H), W, PER, W).cpu().numpy().astype(np.float64), N, bad
