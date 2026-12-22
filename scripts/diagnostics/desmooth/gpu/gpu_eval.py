"""Batched evaluation of many tensors of one (room, allocation, segmentation) group: GPU (or torch CPU) for decoding, filtering,
calibration and open-loop propagation; the existing CPU metric code for everything that consumes them (unchanged)."""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
import evalcore as ev  # noqa: E402
import batched as bt  # noqa: E402
from scripts.analysis import evaluate_v5 as v5  # noqa: E402


class GPUGroup:
    def __init__(self, prob_dir, device="mps", ol_batch=32):
        self.pr = ev.Problem(prob_dir); self.dev = torch.device(device); self.L = bt.Layout(self.pr.P["clone_obs"], self.dev)
        P, D0 = self.pr.P, self.pr.D0; self.n_train = len(P["a"]); self.ol_batch = ol_batch
        seqs = ev.re_.indexed_walks(P, self.pr.walks)
        self.segs = [(b.observations, b.actions) for x, a in seqs for b in v5.iter_training_matched_batches(x, a, batch_size=self.n_train)]
        self.full_walks = len(self.segs) == D0["W"] and all(len(s[0]) == D0["L"] for s in self.segs)
        self.sym_of_cell = D0["sym"]

    def evaluate(self, Ts, arms, steps, need_heldout=True, timing=None):
        """Ts: list of float64/32 [4, K, K] tensors. Returns one result dict per tensor (evalcore's keys)."""
        tm = timing if timing is not None else {}; L, D0, dev = self.L, self.pr.D0, self.dev
        add = lambda k, v: tm.__setitem__(k, tm.get(k, 0.) + v)  # noqa: E731
        sync = (lambda: torch.mps.synchronize()) if dev.type == "mps" else (lambda: None)
        t0 = time.perf_counter(); Tt = torch.as_tensor(np.stack([np.asarray(T, np.float32) for T in Ts]), device=dev); G = L.blocks(Tt); sync()
        add("transfer_blocks", time.perf_counter() - t0); M = len(Ts)
        fc = bt.FilterCalib(L, M, D0["x"], D0["cells"], D0["starts"], D0["n"])
        pre = [[None] * len(self.segs) for _ in range(M)]
        t0 = time.perf_counter()
        for n in sorted({len(x) for x, _ in self.segs}):                  # one shape per sequence length
            idx = [i for i, (x, _) in enumerate(self.segs) if len(x) == n]
            x = np.stack([self.segs[i][0] for i in idx]); inc = np.stack([self.segs[i][1] for i in idx])
            hook = None
            if self.full_walks:
                fc.init(L.start(torch.as_tensor(x[:, 0], device=dev)).expand(M, len(idx), L.B).contiguous()); hook = fc
            st, c = bt.decode_full(L, G, x, inc, filt=hook)
            for j, i in enumerate(idx):
                for mm in range(M):
                    cj = c[mm, j].astype(np.float64); k0 = L.valid[x[j, 0]].sum()
                    nll = -np.log2(np.r_[k0 / L.K, cj]) if (np.isfinite(cj).all() and (cj > 0).all()) else np.full(n, np.nan)
                    pre[mm][i] = (st[mm, j], nll)
        sync(); add("decode_fb", time.perf_counter() - t0)
        if not self.full_walks:
            t0 = time.perf_counter(); bt.filter_only(L, G, D0["x"], D0["inc"], fc); sync(); add("filter", time.perf_counter() - t0)
        t0 = time.perf_counter(); Cw = bt.calib_dense(L, fc, self.sym_of_cell); Dts = [ev.fb.calibrate(Cw[mm]) for mm in range(M)]
        add("calibration", time.perf_counter() - t0)
        out = [dict(failures=[]) for _ in range(M)]
        t0 = time.perf_counter()
        for m0 in range(0, M, self.ol_batch):                             # open-loop in model sub-batches (memory)
            sl = slice(m0, min(M, m0 + self.ol_batch)); Dt = torch.as_tensor(np.stack(Dts[sl]).astype(np.float32), device=dev)
            sub = bt.FilterCalib.__new__(bt.FilterCalib); sub.keep = fc.keep[sl]
            Gacc, N, bad = bt.openloop(L, Tt[sl], Dt, sub, D0["x"], D0["inc"], D0["cells"], D0["starts"], list(ev.sb.H), ev.sb.HMAX, ev.sb.PER)
            for j in range(Gacc.shape[0]):
                mean, per = ev.sb.value(Gacc[j], N, np.ones((D0["W"], ev.sb.PER), bool)); r = out[m0 + j]
                r.update(openloop=dict(zip(ev.HORIZONS, mean.tolist())), openloop_fold_sd=dict(zip(ev.HORIZONS, per.std(1, ddof=1).tolist())),
                         openloop_starts=int(sum(len(s) for s in D0["starts"])))
                if bad or not np.all(np.isfinite(mean)):
                    r["failures"].append(f"open-loop: zero-probability evidence: non-finite start beliefs or scores ({bad} in batch)")
        sync(); add("openloop", time.perf_counter() - t0)
        del G, fc
        t0 = time.perf_counter()
        for mm in range(M):                                               # existing metric code on the pre-decoded walks
            T64 = np.asarray(Ts[mm], np.float64); r = out[mm]
            try:
                row, rec, dec = ev.re_.canonical(T64, arms[mm], self.pr.P, self.pr.walks, self.pr.gt, self.pr.source, steps[mm], self.n_train, "full", pre=pre[mm])
                r.update({q: row[q] for q in ("S_TV_A", "nonself_similarity", "heldout_nll_bits", "purity", "recall", "clone_utilisation",
                                               "unmatched_mass", "interior_purity", "interior_recall", "interior_clones_used")})
                if need_heldout:
                    h = ev.re_.leave_one_walk_in(T64, self.pr.P, self.pr.walks, self.pr.gt, dec)["stats"]
                    r.update(heldout_similarity=h["heldout_similarity"]["mean"], heldout_nonself_similarity=h["heldout_nonself_similarity"]["mean"],
                             heldout_unmatched_mass=h["heldout_unmatched_mass"]["mean"])
                c = ev.re_.consolidation(T64, self.pr.P, self.pr.walks, self.pr.gt, dec)
                r.update({q: c[q] for q in ("S_corrected", "clones_decoded", "cells_covered", "clones_per_cell", "duplicated_cells")})
                r["failures"] += [f"full: non-finite {q}" for q, v in r.items() if isinstance(v, float) and not np.isfinite(v)]
            except Exception as e:
                r["failures"].append(f"full: {type(e).__name__}: {str(e)[:300]}")
        add("cpu_metrics", time.perf_counter() - t0)
        return out
