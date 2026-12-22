"""Exploratory, evaluation-only: causal-filter-initialised open-loop prediction from frozen CSCG student tensors.

Standalone smoke test (not part of room_eval / the sweep).
  walks      the held-out evaluator's 100 evaluation walks (rand 0.8, evaluation seed 10000), unchanged
  mapping    heldout_loo / room_eval.leave_one_walk_in, calibration split c = CAL_WALK: decoded clones of the
             calibration walk (the evaluator's cached training-matched decodes, eval/<arm>/decoded_final.npz),
             C_cal = soft_cooccurrence(one-hot decodes, cells); clone -> argmax cell; clones unseen in calibration
             -> unmatched (an extra 'unknown' category). Also reported: the same rule with full-decoder decodes for every
             model (eval/<arm>/cross_decoder=full for EMA), as a sensitivity check.
  filter     carried causal filter, identical for every model (cscg_distillation_matched_eval.fixed_lag_decode's
             forward pass): f_0 uniform over the clones of x_0; f_t ∝ (f_{t-1} @ T[a_in_t]) * 1[clone emits x_t]
  rollout    b_0 = f_t; b_{k+1} = b_k @ T[action taken at t + k]; p_k = b_k @ Map; truth = cell at t + k
  starts     every t with t + 64 inside the walk, on the 99 test walks (same set for every horizon and model)
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = next(_p for _p in Path(__file__).resolve().parents if (_p / "pyproject.toml").exists())
OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts" / "em_prob"), str(ROOT / "scripts")]
os.chdir(ROOT)
import room_eval as re_  # noqa: E402
from scripts.analysis import cscg_distillation_matched_eval as dm  # noqa: E402
from scripts.analysis.deep_cscg_dynamics_eval import soft_cooccurrence  # noqa: E402

H = (0, 1, 2, 4, 8, 16, 32, 64); HMAX = H[-1]
CAL_WALK, CHUNK, FLOOR = 0, 11, 1e-12
CAP = ROOT / "results/diagnostics/capacity_fp32"
MODELS = [("GT", "nll", "L23_n10000"), ("GT", "hl080", "L23_n10000"),
          ("GT2", "nll", "L23_GT2_n10000"), ("GT2", "hl080", "L23_GT2_n10000")]


def load_walks():
    walks, gt, source = re_.walk_context(23, str(CAP))
    P = np.load(CAP / "L23_n10000/seed=0/problem.npz")
    seqs = re_.indexed_walks(P, walks)                    # (x_t, action into x_t), as the evaluator's decoders use
    x = np.stack([s[0] for s in seqs]); inc = np.stack([s[1] for s in seqs])
    cells = np.stack([np.asarray(c, np.int64) for c in walks["gt_exact_per_walk"]])
    for raw, ga in zip(walks["filtered_actions_per_walk"], walks["gt_action_per_walk"]):
        assert np.array_equal(np.argmax(np.asarray(raw), 1), np.asarray(ga))
    assert np.array_equal(np.asarray(P["sym_of_pos"])[cells], x)
    return x, inc, cells, int(gt["n_true"]), source


def cell_map(decoded, cells, K, n):
    """room_eval.leave_one_walk_in's hard map for one calibration walk, plus the unmatched column."""
    C_cal = soft_cooccurrence(np.eye(K)[decoded], cells, n); seen = C_cal.sum(1) > 0
    M = np.zeros((K, n + 1)); M[np.flatnonzero(seen), C_cal[seen].argmax(1)] = 1; M[~seen, n] = 1
    return M, dict(clones_mapped=int(seen.sum()), cells_covered=int(len(np.unique(C_cal[seen].argmax(1)))),
                   uncovered_cells=sorted(set(range(n)) - set(C_cal[seen].argmax(1).tolist())))


def filters(T, clone_obs, x, inc):
    """Carried causal filter f_t [W, L, K] and per-step causal NLL (bits), batched over walks."""
    K = T.shape[1]; n_sym = int(clone_obs.max()) + 1; E = np.zeros((n_sym, K)); E[clone_obs, np.arange(K)] = 1
    W, L = x.shape; F = np.empty((W, L, K)); nll = np.empty((W, L)); w = np.arange(W)
    f = E[x[:, 0]]; F[:, 0] = f / f.sum(1, keepdims=True); nll[:, 0] = -np.log2(E[x[:, 0]].sum(1) / K)
    for t in range(1, L):
        g = np.einsum("wi,aij->awj", F[:, t - 1], T)[inc[:, t], w] * E[x[:, t]]; s = g.sum(1)
        if not np.all(s > 0):
            raise ValueError("zero predictive probability")
        F[:, t] = g / s[:, None]; nll[:, t] = -np.log2(s)
    return F, nll


def rollouts(T, F, inc, cells, maps, acc):
    """All starts of the walks in F; accumulates per-horizon sums for every mapping in `maps`."""
    W, L, K = F.shape; S = L - HMAX
    b = F[:, :S].reshape(-1, K).copy()
    t0 = np.tile(np.arange(S), W); wi = np.repeat(np.arange(W), S)
    for k in range(HMAX + 1):
        if k in H:
            truth = cells[wi, t0 + k]
            for name, M in maps.items():
                p = b @ M; pc = p[np.arange(len(truth)), truth]; a = acc[name][k]
                a["n"] += len(pc); a["p_correct"] += pc.sum(); a["correct"] += int((p.argmax(1) == truth).sum())
                a["nll"] += float(-np.log2(np.maximum(pc, FLOOR)).sum()); a["zero"] += int((pc <= 0).sum())
                a["unaligned"] += p[:, -1].sum(); a["mass"] += b.sum()
        if k < HMAX:
            act = inc[wi, t0 + k + 1]                              # action taken at t + k (into t + k + 1)
            nb = np.empty_like(b)
            for a_ in range(T.shape[0]):
                m = act == a_; nb[m] = b[m] @ T[a_]
            b = nb


def run(walk_ids):
    t_start = time.perf_counter(); x, inc, cells, n, source = load_walks()
    test = [w for w in walk_ids if w != CAL_WALK]; out = dict(setup=dict(
        calibration_walk=CAL_WALK, test_walks=len(test), starts_per_walk=x.shape[1] - HMAX, walk_cache=source,
        checkpoints="seed 0, iteration 20000, student T", nll_floor=FLOOR), models={})
    for alloc, arm, d in MODELS:
        tm = time.perf_counter(); base = CAP / d / "seed=0"
        P = np.load(base / "problem.npz"); T = np.load(base / f"runs/{arm}/iteration=20000.npz")["T"].astype(np.float64)
        K = T.shape[1]; co = np.asarray(P["clone_obs"])
        own = np.load(base / f"eval/{arm}/decoded_final.npz")
        full = own if arm == "nll" else np.load(base / f"eval/{arm}/cross_decoder=full/decoded_final.npz")
        Mown, dg_own = cell_map(own[f"w{CAL_WALK}"], cells[CAL_WALK], K, n)
        Mfull, dg_full = cell_map(full[f"w{CAL_WALK}"], cells[CAL_WALK], K, n)
        maps = {"matched": Mown, "full_decoder_mapping": Mfull}
        acc = {m: {k: dict(n=0, p_correct=0., correct=0, nll=0., zero=0, unaligned=0., mass=0.) for k in H} for m in maps}
        # validation: our filter == the existing fixed-lag decoder's causal pass (NLL), on one test walk
        starts = np.r_[0, np.cumsum(np.bincount(co))[:-1]].astype(np.int64); sizes = np.bincount(co).astype(np.int64)
        _, ref = dm.fixed_lag_decode(np.ascontiguousarray(T), starts, sizes, x[test[0]], inc[test[0]], 1)
        _, mine = filters(T, co, x[test[0]][None], inc[test[0]][None])
        check = float(np.abs(ref - mine[0]).max())
        for c0 in range(0, len(test), CHUNK):
            ids = test[c0:c0 + CHUNK]; F, _ = filters(T, co, x[ids], inc[ids])
            rollouts(T, F, inc[ids], cells[ids], maps, acc)
        res = {}
        for m in maps:
            res[m] = {}
            for k in H:
                a = acc[m][k]
                res[m][k] = dict(p_correct=a["p_correct"] / a["n"], accuracy=a["correct"] / a["n"], nll_bits=a["nll"] / a["n"],
                                 zero_prob_events=a["zero"], unaligned_mass=a["unaligned"] / a["n"], belief_mass=a["mass"] / a["n"], n=a["n"])
            for k in H:
                res[m][k]["drop_from_h0"] = res[m][0]["p_correct"] - res[m][k]["p_correct"]
        rs = T.sum(-1)
        out["models"][f"{alloc} {arm}"] = dict(results=res, mapping_matched=dg_own, mapping_full_decoder=dg_full,
                                               filter_check_max_abs_nll_diff=check, row_sum_max_dev=float(np.abs(rs - 1).max()),
                                               K=K, seconds=time.perf_counter() - tm)
        print(alloc, arm, f"{time.perf_counter() - tm:.1f}s", "filter check", check, "map", dg_own, flush=True)
        for k in H:
            r = res["matched"][k]
            print(f"  h={k:2d} p={r['p_correct']:.4f} acc={r['accuracy']:.4f} nll={r['nll_bits']:.4f} zero={r['zero_prob_events']} "
                  f"unal={r['unaligned_mass']:.4f} drop={r['drop_from_h0']:.4f} | fullmap p={res['full_decoder_mapping'][k]['p_correct']:.4f}", flush=True)
    out["runtime_seconds"] = time.perf_counter() - t_start
    out["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--walks", type=int, default=100); ap.add_argument("--out", default="results.json")
    r = run(list(range(ap.parse_args().walks))); a = ap.parse_args()
    (OUT / a.out).write_text(json.dumps(r, indent=1, default=float))
    print("runtime", round(r["runtime_seconds"], 1), "s; peak RSS", round(r["peak_rss_mb"]), "MB", flush=True)
