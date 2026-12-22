"""Evaluation of one transition tensor of a sweep problem with the validated protocols (no floors):
  full      room_eval.canonical (shared full decoder) + leave_one_walk_in (held-out similarity) + consolidation
  openloop  openloop_backfill protocol: carried causal filter (E8 JAX block filter, walk batch 8), method-C soft calibration,
            exact 100-fold leave-one-walk-out, stride 16 matched starts (offset seed 20261221, draw 0), horizons 0..64
Non-finite beliefs / scores and exceptions are recorded in `failures`."""
from __future__ import annotations
import os, sys, time
from pathlib import Path
import numpy as np
ROOT = next(_p for _p in Path(__file__).resolve().parents if (_p / "pyproject.toml").exists())
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts/em_prob"), str(ROOT / "scripts"), str(ROOT / "results/diagnostics/openloop_backfill")]
os.chdir(ROOT)
import backfill as bk  # noqa: E402
import calib_study as cs  # noqa: E402
import filter_bench as fb  # noqa: E402
import stride_bench as sb  # noqa: E402
re_ = cs.re_; CAP = ROOT / "results/diagnostics/capacity_fp32"
HORIZONS = [str(h) for h in sb.H]
_walks, _filters = {}, {}


class Problem:
    def __init__(self, prob_dir: Path):
        self.dir = Path(prob_dir); P = dict(np.load(self.dir / "problem.npz")); self.P = P; level = int(P["level"])
        if level not in _walks:
            _walks[level] = re_.walk_context(level, str(CAP))
        self.walks, self.gt, self.source = _walks[level]
        seqs = re_.indexed_walks(P, self.walks); x = np.stack([q[0] for q in seqs]); inc = np.stack([q[1] for q in seqs])
        cells = np.stack([np.asarray(c, np.int64) for c in self.walks["gt_exact_per_walk"]]); sym = np.asarray(P["sym_of_pos"])
        assert np.array_equal(sym[cells], x); co = np.asarray(P["clone_obs"])
        W, L = x.shape; o = sb.offsets(W)[0] % bk.STRIDE; S = L - sb.HMAX
        self.D0 = dict(sb=sb, co=co, x=x, inc=inc, cells=cells, n=int(cells.max()) + 1, sym=sym, W=W, L=L, o=o, S=S,
                       starts=[np.arange(o[w], S, bk.STRIDE) for w in range(W)])
        key = (level, co.tobytes(), L)
        if key not in _filters:
            _filters[key] = fb.BlockFilter(dict(self.D0, T32=np.asarray(P["T0"], np.float32)), bk.BATCH)
        self.bf = _filters[key]; self.n_train = len(P["a"])

    def full(self, T, arm, step, need_heldout=True):
        t0 = time.perf_counter(); out, fails = {}, []
        try:
            row, rec, dec = re_.canonical(T, arm, self.P, self.walks, self.gt, self.source, step, self.n_train, "full")
            out.update({q: row[q] for q in ("S_TV_A", "nonself_similarity", "heldout_nll_bits", "purity", "recall", "clone_utilisation",
                                             "unmatched_mass", "interior_purity", "interior_recall", "interior_clones_used")})
            t1 = time.perf_counter()
            if need_heldout:
                h = re_.leave_one_walk_in(T, self.P, self.walks, self.gt, dec)["stats"]
                out.update(heldout_similarity=h["heldout_similarity"]["mean"], heldout_nonself_similarity=h["heldout_nonself_similarity"]["mean"],
                           heldout_unmatched_mass=h["heldout_unmatched_mass"]["mean"])
            t2 = time.perf_counter()
            c = re_.consolidation(T, self.P, self.walks, self.gt, dec)
            out.update({q: c[q] for q in ("S_corrected", "clones_decoded", "cells_covered", "clones_per_cell", "duplicated_cells")})
            out["_seconds"] = dict(canonical=t1 - t0, heldout=t2 - t1, consolidation=time.perf_counter() - t2)
            fails += [f"full: non-finite {q}" for q, v in out.items() if isinstance(v, float) and not np.isfinite(v)]
        except Exception as e:
            fails.append(f"full: {type(e).__name__}: {str(e)[:300]}")
        return out, fails

    def openloop(self, T):
        t0 = time.perf_counter(); fails = []
        try:
            d = dict(self.D0, T32=np.asarray(T, np.float32)); Cw, B0 = self.bf.to_dense(d, *self.bf(d))
            bad = int(sum((~np.isfinite(b)).any(1).sum() for b in B0)); badw = int(sum((~np.isfinite(b)).any() for b in B0))
            mean, per, nst = bk.openloop(d, fb.calibrate(Cw), B0)
            res = dict(openloop=dict(zip(HORIZONS, mean.tolist())), openloop_fold_sd=dict(zip(HORIZONS, per.std(1, ddof=1).tolist())),
                       openloop_starts=int(nst), openloop_nonfinite_start_beliefs=bad, openloop_walks_nonfinite=badw)
            if bad or not np.all(np.isfinite(mean)):
                fails.append(f"open-loop: zero-probability evidence: {bad} start beliefs non-finite in {badw} walks")
        except Exception as e:
            res = {}; fails.append(f"open-loop: {type(e).__name__}: {str(e)[:300]}")
        res["_openloop_seconds"] = time.perf_counter() - t0
        return res, fails
