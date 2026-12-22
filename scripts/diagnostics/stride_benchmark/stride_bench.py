"""Exploratory benchmark: prediction-window stride for the soft-aligned open-loop metric (evaluation only, standalone).

Metric (unchanged from calibration_methods_smoke, method C, extended to exact leave-one-walk-out folds):
  fold c: D_c[i,s] = C_c[s,i] / sum_r C_c[r,i], C_c[s,i] = sum_{t: cell_c(t)=s} f_c,t(i)  (carried causal filter on walk c)
  start (w,t), w != c, horizon h: b = f_w,t T[a_{t+1}] ... T[a_{t+h}];  score = b . D_c[:, cell_w(t+h)]
  fold value = mean over that fold's starts; reported value = mean over the 100 folds.
  eligible starts t in [0, L-64) for every horizon.
Sampling: stride s uses t = o_w^(d) mod s + k s, with o_w^(d) ~ U{0..63} per walk and offset draw d (nested across strides).
Per-start fold scores are summed into G[w, h, t mod 64, c], so every stride/offset subset is an exact sum of stride-1 work.

  python stride_bench.py one  <ckpt> <stride> <out.npz>    # one timed run (separate process: clean timing and peak RSS)
  python stride_bench.py drive                             # all checkpoints x strides, sequentially
"""
from __future__ import annotations

import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = next(_p for _p in Path(__file__).resolve().parents if (_p / "pyproject.toml").exists())
OUT = Path(__file__).resolve().parent
H = (0, 1, 2, 4, 8, 16, 32, 64); HMAX = 64; PER = 64; STRIDES = (1, 8, 16, 32, 64); DRAWS = 8; OFFSET_SEED = 20261221
CKPTS = {  # label: (room dir, arm, iteration)
    "GT nll": ("L23_n10000", "nll", 20000), "GT hl080": ("L23_n10000", "hl080", 20000),
    "GT2 nll": ("L23_GT2_n10000", "nll", 20000), "GT2 hl080": ("L23_GT2_n10000", "hl080", 20000),
    "GT2 nll it500": ("L23_GT2_n10000", "nll", 500), "GT2 hl080 it500": ("L23_GT2_n10000", "hl080", 500),
    "7x7 GT2 nll": ("N7_GT2_n10000", "nll", 20000), "7x7 GT2 hl080": ("N7_GT2_n10000", "hl080", 20000)}


def offsets(n_walks):
    return np.stack([np.random.default_rng(OFFSET_SEED + d).integers(0, PER, n_walks) for d in range(DRAWS)])


def one(label, stride, out):
    t_start = time.perf_counter(); tm = {}
    sys.path[:0] = [str(ROOT / "results/diagnostics/calibration_methods_smoke")]
    import calib_study as cs  # sets paths
    room, arm, it = CKPTS[label]; base = cs.CAP / room / "seed=0"
    P = np.load(base / "problem.npz"); co = np.asarray(P["clone_obs"]); K = len(co); level = int(P["level"])
    walks, gt, source = cs.re_.walk_context(level, str(cs.CAP)); seqs = cs.re_.indexed_walks(P, walks)
    x = np.stack([s[0] for s in seqs]); inc = np.stack([s[1] for s in seqs])
    cells = np.stack([np.asarray(c, np.int64) for c in walks["gt_exact_per_walk"]]); n = int(cells.max()) + 1
    assert np.array_equal(np.asarray(P["sym_of_pos"])[cells], x)
    T = np.load(base / f"runs/{arm}/iteration={it}.npz")["T"].astype(np.float64)
    W, L = x.shape; S = L - HMAX; o = offsets(W)[0] % stride
    starts = [np.arange(o[w], S, stride) for w in range(W)]
    tm["load"] = time.perf_counter() - t_start
    # carried causal filter on every walk: calibration co-occurrence + starting beliefs (float32 storage)
    t0 = time.perf_counter(); Cw = np.zeros((W, n, K)); B0 = []
    for c0 in range(0, W, 10):
        ids = list(range(c0, min(W, c0 + 10))); F = cs.filters(T, co, x[ids], inc[ids])
        for j, w in enumerate(ids):
            np.add.at(Cw[w], cells[w], F[j]); B0.append(F[j, starts[w]].astype(np.float32))
        del F
    tm["filter"] = time.perf_counter() - t0
    t0 = time.perf_counter(); col = Cw.sum(1)                                    # (W, K)
    D = np.where(col[:, :, None] > 0, np.transpose(Cw, (0, 2, 1)) / np.where(col > 0, col, 1)[:, :, None], 0.)   # (c, K, n)
    Dt = np.ascontiguousarray(np.transpose(D, (2, 1, 0)))                         # (n, K, c)
    tm["calibration"] = time.perf_counter() - t0
    # open-loop propagation and scoring, chunked over starts
    G = np.zeros((len(H), W, PER, W)); N = np.zeros((W, PER)); tp = ts = 0.   # G: (h, test walk, residue, fold); N = np.zeros((W, PER)); tp = ts = 0.
    wi_all = np.concatenate([np.full(len(s), w) for w, s in enumerate(starts)]); t_all = np.concatenate(starts)
    b_all = np.concatenate(B0); del B0
    np.add.at(N, (wi_all, t_all % PER), 1)
    CH = 40000
    for c0 in range(0, len(t_all), CH):
        wi, t, b = wi_all[c0:c0 + CH], t_all[c0:c0 + CH], b_all[c0:c0 + CH].astype(np.float64)
        bin_ = wi * PER + t % PER; order = np.argsort(bin_, kind="stable"); ub, first = np.unique(bin_[order], return_index=True)
        for k in range(HMAX + 1):
            if k in H:
                a = time.perf_counter(); truth = cells[wi, t + k]; sc = np.empty((len(t), W))
                for s in np.unique(truth):
                    sel = truth == s; sc[sel] = b[sel] @ Dt[s]
                Gk = np.add.reduceat(sc[order], first, axis=0)
                Gh = G[H.index(k)].reshape(W * PER, W); assert np.shares_memory(Gh, G); Gh[ub] += Gk; ts += time.perf_counter() - a
            if k < HMAX:
                a = time.perf_counter(); act = inc[wi, t + k + 1]; nb = np.empty_like(b)
                for a_ in range(T.shape[0]):
                    sel = act == a_; nb[sel] = b[sel] @ T[a_]
                b = nb; tp += time.perf_counter() - a
    tm["propagation"] = tp; tm["scoring"] = ts
    tm["total"] = time.perf_counter() - t_start
    np.savez_compressed(out, G=G, N=N, timings=json.dumps(tm), starts=len(t_all), K=K, n=n,
                        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, walk_cache=str(source))
    print(label, stride, "starts", len(t_all), {k: round(v, 1) for k, v in tm.items()},
          "peakMB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20), flush=True)


def value(G, N, mask):
    """Exact LOO fold average for a start subset given by mask[w, r] (bool), per horizon. G: (H, W, PER, C)."""
    W = G.shape[1]; Gm = np.transpose((G * mask[None, :, :, None]).sum(2), (1, 0, 2))   # (W, H, C)
    Nm = (N * mask).sum(1)                                                       # (W,)
    num = Gm.sum(0) - Gm[np.arange(W), :, np.arange(W)].T                       # (H, C): exclude w == c
    den = Nm.sum() - Nm                                                          # (C,)
    return (num / den[None]).mean(1), num / den[None]                            # fold average, per-fold


def mask_for(stride, o):
    r = np.arange(PER); return ((r[None, :] - (o[:, None] % stride)) % stride) == 0


def drive(labels):
    py = sys.executable
    for lab in labels:
        for s in STRIDES:
            f = OUT / "runs" / f"{lab.replace(' ', '_')}_s{s}.npz"
            if f.exists():
                continue
            f.parent.mkdir(exist_ok=True)
            subprocess.run([py, __file__, "one", lab, str(s), str(f)], check=True)


if __name__ == "__main__":
    if sys.argv[1] == "one":
        one(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    else:
        drive(sys.argv[2].split(",") if len(sys.argv) > 2 else list(CKPTS))
