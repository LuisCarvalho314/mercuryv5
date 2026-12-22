"""Exploratory, evaluation-only: oracle-initialised open-loop prediction from frozen CSCG student tensors.

Isolated smoke test (not part of room_eval / the sweep). For each model:
  1. full-smoothed posteriors q_t on the independent calibration walks (evaluation seed 10000, known cells)
  2. C[s, i] = sum_t 1(s_t = s) q_t(i);  B = row-normalised C (encoder);  D[i, s] = C[s, i] / sum_r C[r, i] (decoder);
     clones with zero calibration mass decode to an explicit 'unknown' category (no pseudocounts, no 1-1 matching)
  3. shared test set: 40 uniform-random action sequences x 64 transitions per starting cell (independent RNG),
     true cells from the deterministic ground-truth dynamics
  4. b_0 = B[s_0]; b_{t+1} = b_t @ T[a_t] (pure open loop, latent belief propagated); p_t = b_t @ D (41 categories)
  5. horizons 0,1,2,4,8,16,32,64: P(correct), argmax accuracy (unknown counts as wrong), NLL (bits), TV similarity,
     unaligned mass
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = next(_p for _p in Path(__file__).resolve().parents if (_p / "pyproject.toml").exists())
OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts" / "em_prob"), str(ROOT / "scripts")]
os.chdir(ROOT)
import room_eval as re_  # noqa: E402

HORIZONS = (0, 1, 2, 4, 8, 16, 32, 64)
N_SEQ, LEN, TEST_SEED, CHUNK = 40, 64, 20261221, 25
CAP = ROOT / "results/diagnostics/capacity_fp32"
MODELS = [("GT", "nll", "L23_n10000"), ("GT", "hl080", "L23_n10000"),
          ("GT2", "nll", "L23_GT2_n10000"), ("GT2", "hl080", "L23_GT2_n10000")]
SEED = 0


def calibration_data():
    walks, gt, source = re_.walk_context(23, str(CAP))
    P = np.load(CAP / "L23_n10000/seed=0/problem.npz")
    seqs = re_.indexed_walks(P, walks)                                # (x, incoming action) per walk
    x = np.stack([s[0] for s in seqs]); a = np.stack([s[1] for s in seqs])
    cells = np.stack([np.asarray(c, np.int64) for c in walks["gt_exact_per_walk"]])
    sym = np.asarray(P["sym_of_pos"])
    assert np.array_equal(sym[cells], x), "walk cells do not match the observation layout"
    Tgt = np.asarray(gt["T_GT"], float)
    assert np.all((Tgt > 0).sum(-1) == 1), "ground truth is not deterministic"
    nxt = Tgt.argmax(-1)                                              # nxt[a, s] = successor cell
    ok = (nxt[a[:, 1:], cells[:, :-1]] == cells[:, 1:]).mean()
    return dict(x=x, a=a, cells=cells, sym=sym, nxt=nxt, conv_check=float(ok), source=source)


def smoothed_cooccurrence(T, clone_obs, x, a, cells, n_cells):
    """C[s, i] from full forward-backward posteriors (float64, scaled), walks processed in chunks."""
    T = np.asarray(T, float); K = T.shape[1]; n_sym = int(clone_obs.max()) + 1
    M = np.zeros((n_sym, K)); M[clone_obs, np.arange(K)] = 1.0
    C = np.zeros((n_cells, K)); A = T.shape[0]
    for w0 in range(0, x.shape[0], CHUNK):
        xs, acts, cs = x[w0:w0 + CHUNK], a[w0:w0 + CHUNK], cells[w0:w0 + CHUNK]; W, L = xs.shape
        alpha = np.empty((L, W, K)); f = M[xs[:, 0]]; alpha[0] = f / f.sum(1, keepdims=True)
        for t in range(1, L):
            prop = np.einsum("wi,aij->awj", alpha[t - 1], T)[acts[:, t], np.arange(W)]
            f = prop * M[xs[:, t]]; s = f.sum(1, keepdims=True)
            if not np.all(s > 0):
                raise ValueError("zero likelihood in calibration walk")
            alpha[t] = f / s
        beta = np.ones((W, K))
        for t in range(L - 1, -1, -1):
            q = alpha[t] * beta; q /= q.sum(1, keepdims=True)
            np.add.at(C, cs[:, t], q)
            if t:
                v = beta * M[xs[:, t]]
                beta = np.einsum("aij,wj->awi", T, v)[acts[:, t], np.arange(W)]
                beta /= beta.sum(1, keepdims=True)
    return C


def mapping(C):
    col = C.sum(0); row = C.sum(1)
    B = C / row[:, None]
    unaligned = col == 0
    D = np.zeros((C.shape[1], C.shape[0] + 1))                        # last column: unknown
    D[~unaligned, :-1] = (C[:, ~unaligned] / col[~unaligned]).T
    D[unaligned, -1] = 1.0
    return B, D, col


def test_set(nxt, n_cells):
    rng = np.random.default_rng(TEST_SEED)
    s0 = np.repeat(np.arange(n_cells), N_SEQ)
    acts = rng.integers(0, nxt.shape[0], size=(len(s0), LEN))
    states = np.empty((len(s0), LEN + 1), np.int64); states[:, 0] = s0
    for t in range(LEN):
        states[:, t + 1] = nxt[acts[:, t], states[:, t]]
    return s0, acts, states


def rollout(T, B, D, s0, acts, states, low):
    T = np.asarray(T, float); n = len(s0); b = B[s0].copy(); out = {}; mass = {}
    for t in range(LEN + 1):
        if t in HORIZONS:
            p = b @ D; truth = states[:, t]; pc = p[np.arange(n), truth]
            zero = int((pc <= 0).sum())
            out[t] = dict(p_correct=float(pc.mean()), accuracy=float((p.argmax(1) == truth).mean()),
                          nll_bits=float(-np.log2(pc).mean()) if zero == 0 else float("inf"), zero_prob_events=zero,
                          tv_similarity=float((1 - 0.5 * (np.abs(p).sum(1) - pc + (1 - pc))).mean()),
                          unaligned_mass=float(p[:, -1].mean()), low_support_mass=float(b[:, low].sum(1).mean()), belief_mass=float(b.sum(1).mean()))
        if t < LEN:
            b = np.einsum("ni,aij->anj", b, T)[acts[:, t], np.arange(n)]
    return out


def evaluate(name, T, clone_obs, cal, test):
    t0 = time.perf_counter()
    C = smoothed_cooccurrence(T, np.asarray(clone_obs), cal["x"], cal["a"], cal["cells"], len(cal["sym"]))
    B, D, col = mapping(C)
    res = rollout(T, B, D, *test, col < 1)
    rs = np.asarray(T, float).sum(-1)
    diag = dict(clones=int(len(col)), unaligned_clones=int((col == 0).sum()),
                clones_under_1_step_of_mass=int((col < 1).sum()), min_clone_mass=float(col.min()),
                encoder_max_mean=float(B.max(1).mean()), decoder_max_mean=float(D[:, :-1].max(1).mean()),
                row_sum_max_dev=float(np.abs(rs - 1).max()), seconds=time.perf_counter() - t0)
    print(name, json.dumps(diag), flush=True)
    for h in HORIZONS:
        print(f"  h={h:2d} " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in res[h].items()), flush=True)
    return dict(diagnostics=diag, horizons=res)


def main():
    t0 = time.perf_counter(); cal = calibration_data(); n_cells = len(cal["sym"])
    print("calibration", cal["source"], cal["x"].shape, "action convention check", cal["conv_check"], flush=True)
    test = test_set(cal["nxt"], n_cells); results = {}
    Ttrue = np.zeros((cal["nxt"].shape[0], n_cells, n_cells)); a_, s_ = np.indices(cal["nxt"].shape)
    Ttrue[a_, s_, cal["nxt"]] = 1.0
    results["sanity: true model"] = evaluate("true model", Ttrue, cal["sym"], cal, test)
    dup = np.repeat(np.arange(n_cells), 2)                            # clone k -> cell dup[k]; inflow split equally
    Tdup = Ttrue[:, dup][:, :, dup] / 2.0
    results["sanity: duplicated true model"] = evaluate("duplicated true model", Tdup, cal["sym"][dup], cal, test)
    for alloc, arm, d in MODELS:
        P = np.load(CAP / d / f"seed={SEED}/problem.npz")
        ck = np.load(CAP / d / f"seed={SEED}/runs/{arm}/iteration=20000.npz")
        assert int(ck["iteration"]) == 20000
        assert np.array_equal(P["sym_of_pos"], cal["sym"]) and np.array_equal(P["obs_uniques"], np.load(CAP / "L23_n10000/seed=0/problem.npz")["obs_uniques"])
        results[f"{alloc} {arm}"] = evaluate(f"{alloc} {arm}", ck["T"], P["clone_obs"], cal, test)
    results["runtime_seconds"] = time.perf_counter() - t0
    results["setup"] = dict(seed=SEED, transitions=10000, iteration=20000, tensor="student T", calibration=cal["source"],
                            calibration_walks=list(cal["x"].shape), test_seed=TEST_SEED, sequences_per_cell=N_SEQ, length=LEN)
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    print("runtime", round(results["runtime_seconds"], 1), "s", flush=True)


if __name__ == "__main__":
    main()
