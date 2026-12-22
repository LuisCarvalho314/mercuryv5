"""Exploratory, evaluation-only: clone-to-cell calibration methods (argmax vs posterior occupancy, hard vs soft).

Standalone (not part of room_eval / the sweep). Calibration walk 0 of the held-out evaluator's 100 walks; test = the
other 99. One carried causal filter per checkpoint (cscg_distillation_matched_eval.fixed_lag_decode's forward pass),
used for all three mappings and for the open-loop rollouts:
  A  argmax occupancy -> hard   C[s,i] = sum_{t: s_t=s} 1(argmax f_t = i);  D[i,:] = onehot(argmax_s C[s,i])
  B  posterior occupancy -> hard  C[s,i] = sum_{t: s_t=s} f_t(i);          D[i,:] = onehot(argmax_s C[s,i])
  C  posterior occupancy -> soft  same C as B;                             D[i,s] = C[s,i] / sum_r C[r,i]
Clones with zero calibration occupancy (A: never the argmax; B/C: zero posterior mass) map to 'unknown'.
Reference row 'decoded' = the existing evaluator's map (training-matched decodes of the calibration walk), used to
check that this pipeline reproduces the stored held-out similarity of calibration walk 0.

Held-out similarity: room_eval.leave_one_walk_in / heldout_loo, unchanged except for the map:
  P_hat[a, s, :] = sum_k w[a,k,s] sum_j T[a,k,j] D~[j,:] / sum_k w[a,k,s],   D~ = [D | 1 - rowsum(D)]
(dd.soft_projection; w = existing hard source weights from the test walks' cached training-matched decodes;
occupancy-weighted action TV against the geometric cell dynamics, rows weighted by test N_ai).
"""
from __future__ import annotations

import argparse
import csv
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
from mercury_runs.algorithms.cscg import deep_cscg_dynamics as dd  # noqa: E402
from mercury_runs.infrastructure import paper_precision as pp  # noqa: E402
from scripts.analysis import cscg_distillation_matched_eval as dm  # noqa: E402
from scripts.analysis.deep_cscg_dynamics_eval import hard_source_weights, row_normalise, soft_cooccurrence  # noqa: E402

H = (0, 1, 2, 4, 8, 16, 32, 64); HMAX = H[-1]
CAL, CHUNK, FLOOR = 0, 11, 1e-12
CAP = ROOT / "results/diagnostics/capacity_fp32"
ARMS = ("nll", "hl005", "hl010", "hl020", "hl040", "hl080")
METHODS = ("A", "B", "C")
OCC_BINS = ((0, 1), (1, 10), (10, 100), (100, np.inf))          # reporting only (posterior steps on the 10,000-step walk)


def load_walks():
    walks, gt, source = re_.walk_context(23, str(CAP))
    P = np.load(CAP / "L23_n10000/seed=0/problem.npz")
    seqs = re_.indexed_walks(P, walks)
    x = np.stack([s[0] for s in seqs]); inc = np.stack([s[1] for s in seqs])
    cells = np.stack([np.asarray(c, np.int64) for c in walks["gt_exact_per_walk"]])
    assert np.array_equal(np.asarray(P["sym_of_pos"])[cells], x)
    positions = np.asarray(pp.exact_cartesian_reference_positions(23))
    T_cell = dd.cell_transitions(positions, dd.infer_displacements(np.asarray(gt["T_GT"]), positions))
    rows = np.asarray(gt["T_GT"]).sum(-1) > 0
    assert np.allclose(row_normalise(np.asarray(gt["T_GT"], float))[rows], T_cell[rows])
    return x, inc, cells, T_cell, len(positions), source


def filters(T, clone_obs, x, inc):
    K = T.shape[1]; E = np.zeros((int(clone_obs.max()) + 1, K)); E[clone_obs, np.arange(K)] = 1
    W, L = x.shape; F = np.empty((W, L, K)); w = np.arange(W)
    f = E[x[:, 0]]; F[:, 0] = f / f.sum(1, keepdims=True)
    for t in range(1, L):
        g = np.einsum("wi,aij->awj", F[:, t - 1], T)[inc[:, t], w] * E[x[:, t]]; s = g.sum(1)
        if not np.all(s > 0):
            raise ValueError("zero predictive probability")
        F[:, t] = g / s[:, None]
    return F


def maps_from(f_cal, decoded_cal, cells_cal, K, n):
    """K x (n + 1) maps (last column unknown) and the calibration matrices."""
    C_arg = soft_cooccurrence(np.eye(K)[f_cal.argmax(1)], cells_cal, n)      # [K, n]
    C_post = soft_cooccurrence(f_cal, cells_cal, n)
    C_dec = soft_cooccurrence(np.eye(K)[decoded_cal], cells_cal, n)

    def hard(C):
        M = np.zeros((K, n + 1)); seen = C.sum(1) > 0
        M[np.flatnonzero(seen), C[seen].argmax(1)] = 1; M[~seen, n] = 1; return M
    soft = np.zeros((K, n + 1)); col = C_post.sum(1); seen = col > 0
    soft[seen, :n] = C_post[seen] / col[seen, None]; soft[~seen, n] = 1
    return dict(A=hard(C_arg), B=hard(C_post), C=soft, decoded=hard(C_dec)), C_arg, C_post


def heldout_similarity(T, M, Wh, N_ai, T_cell):
    """dd.soft_projection with the map M[:, :n] (unknown = 1 - rowsum), existing TV weighting."""
    n = T_cell.shape[1]; valid = N_ai > 0
    Pj = dd.soft_projection(row_normalise(T), M[:, :n], Wh)
    return dict(similarity=1 - dd.action_tv(Pj, T_cell, valid, N_ai)[0],
                nonself_similarity=1 - dd.non_self_tv(Pj, T_cell, valid, N_ai),
                unmatched_mass=float((Pj[..., -1] * N_ai).sum() / N_ai.sum())), Pj


def explicit_projection(T, M, Wh):
    """The documented formula written out, to check dd.soft_projection (no empty rows here)."""
    Tn = row_normalise(T); out = np.zeros((T.shape[0], Wh.shape[2], M.shape[1]))
    for a in range(T.shape[0]):
        dest = Tn[a] @ M; w = Wh[a]; m = w.sum(0)
        out[a] = np.where(m[:, None] > 0, (w.T @ dest) / np.maximum(m, 1e-300)[:, None], np.eye(M.shape[1])[-1])
    return out


def run(walk_ids, models):
    t_all = time.perf_counter(); x, inc, cells, T_cell, n, source = load_walks()
    test = [w for w in walk_ids if w != CAL]; S = x.shape[1] - HMAX
    Wt = [dict(a=inc[i, 1:], pos=cells[i]) for i in test]
    N_ai = np.zeros((4, n))
    for w in Wt:
        np.add.at(N_ai, (w["a"], w["pos"][:-1]), 1)
    out = dict(setup=dict(calibration_walk=CAL, test_walks=len(test), starts=len(test) * S, walk_cache=source,
                          checkpoints="8x5, 10k transitions, seed 0, iteration 20000, student T", nll_floor=FLOOR,
                          occupancy_bins=[list(b) for b in OCC_BINS]), models={})
    clone_rows = []
    for alloc, d, arm in models:
        tm = time.perf_counter(); base = CAP / d / "seed=0"
        P = np.load(base / "problem.npz"); co = np.asarray(P["clone_obs"]); K = len(co)
        T = np.load(base / f"runs/{arm}/iteration=20000.npz")["T"].astype(np.float64)
        dec = np.load(base / f"eval/{arm}/decoded_final.npz")
        stored = json.loads((base / f"eval/{arm}/heldout_loo.json").read_text())["per_calibration_walk"][CAL]
        # filter check against the existing decoder's causal pass
        sizes = np.bincount(co).astype(np.int64); starts = np.r_[0, np.cumsum(sizes)[:-1]].astype(np.int64)
        _, ref_nll = dm.fixed_lag_decode(np.ascontiguousarray(T), starts, sizes, x[CAL], inc[CAL], 1)
        f_cal = filters(T, co, x[CAL][None], inc[CAL][None])[0]
        E = np.zeros((int(co.max()) + 1, K)); E[co, np.arange(K)] = 1
        pred = np.einsum("ti,tij->tj", f_cal[:-1], T[inc[CAL, 1:]])          # P(z_t | x_<t), t >= 1
        mine = np.r_[-np.log2(E[x[CAL, 0]].sum() / K), -np.log2((pred * E[x[CAL, 1:]]).sum(1))]
        filter_check = float(np.abs(mine - ref_nll).max())
        maps, C_arg, C_post = maps_from(f_cal, dec[f"w{CAL}"], cells[CAL], K, n)
        # held-out similarity (existing source weights from the test walks' cached decodes)
        Wh = hard_source_weights([dec[f"w{i}"] for i in test], Wt, K, n)
        hs = {}
        for m, M in maps.items():
            hs[m], Pj = heldout_similarity(T, M, Wh, N_ai, T_cell)
            if m in ("A", "C"):
                hs[m]["projection_check"] = float(np.abs(explicit_projection(T, M, Wh) - Pj).max())
        hs["decoded"]["stored_walk0"] = stored["heldout_similarity"]
        # open loop: one filter + one rollout per start, all maps applied to the same beliefs
        acc = {m: {k: dict(n=0, p=0., correct=0, nll=0., zero=0, unk=0.) for k in H} for m in METHODS}
        never_arg = C_arg.sum(1) == 0; occ = C_post.sum(1)
        bins = [(occ >= lo) & (occ < hi) for lo, hi in OCC_BINS]
        test_mass = np.zeros(K); n_h0 = 0
        for c0 in range(0, len(test), CHUNK):
            ids = test[c0:c0 + CHUNK]; F = filters(T, co, x[ids], inc[ids]); Wn = len(ids)
            b = F[:, :S].reshape(-1, K).copy(); del F
            t0 = np.tile(np.arange(S), Wn); wi = np.repeat(np.arange(Wn), S); ii = np.asarray(ids)[wi]
            test_mass += b.sum(0); n_h0 += len(b)
            for k in range(HMAX + 1):
                if k in H:
                    truth = cells[ii, t0 + k]; r = np.arange(len(truth))
                    for m in METHODS:
                        p = b @ maps[m]; pc = p[r, truth]; a = acc[m][k]
                        a["n"] += len(pc); a["p"] += pc.sum(); a["correct"] += int((p.argmax(1) == truth).sum())
                        a["nll"] += float(-np.log2(np.maximum(pc, FLOOR)).sum()); a["zero"] += int((pc <= 0).sum()); a["unk"] += p[:, -1].sum()
                if k < HMAX:
                    act = inc[ii, t0 + k + 1]; nb = np.empty_like(b)
                    for a_ in range(4):
                        sel = act == a_; nb[sel] = b[sel] @ T[a_]
                    b = nb
        test_mass /= n_h0
        ol = {}
        for m in METHODS:
            ol[m] = {}
            for k in H:
                a = acc[m][k]
                ol[m][k] = dict(p_correct=a["p"] / a["n"], accuracy=a["correct"] / a["n"], zero_fraction=a["zero"] / a["n"],
                                nll_bits=(a["nll"] / a["n"]) if a["zero"] == 0 else float("inf"),
                                nll_bits_floored_legacy=a["nll"] / a["n"], unaligned_mass=a["unk"] / a["n"])
            for k in H:
                ol[m][k]["drop_from_h0"] = ol[m][0]["p_correct"] - ol[m][k]["p_correct"]
        conf = maps["C"][:, :n].max(1)
        diag = {}
        for m in ("A", "B", "C", "decoded"):
            M = maps[m]; mapped = M[:, n] < 1
            covered = int(len(np.unique(M[mapped, :n].argmax(1)))) if m != "C" else int((M[:, :n].sum(0) > 0).sum())
            diag[m] = dict(mapped=int(mapped.sum()), unmapped=int((~mapped).sum()), cells_covered=covered,
                           test_mass_unmapped=float(test_mass[~mapped].sum()))
        diag["C"]["cells_with_membership_mass_over_half"] = int((maps["C"][:, :n].sum(0) > 0.5).sum())
        diag["clones"] = dict(never_argmax=int(never_arg.sum()), test_mass_never_argmax=float(test_mass[never_arg].sum()),
                              never_argmax_confidence=dict(min=float(conf[never_arg].min()) if never_arg.any() else None,
                                                           median=float(np.median(conf[never_arg])) if never_arg.any() else None),
                              occupancy_bins=[dict(range=list(lo_hi), clones=int(bm.sum()), test_mass=float(test_mass[bm].sum()),
                                                   confidence_min=float(conf[bm].min()) if bm.any() else None,
                                                   confidence_median=float(np.median(conf[bm])) if bm.any() else None)
                                              for lo_hi, bm in zip(OCC_BINS, bins)],
                              confidence_overall=dict(min=float(conf.min()), median=float(np.median(conf))))
        for i in range(K):
            clone_rows.append(dict(allocation=alloc, rule=arm, clone=i, symbol=int(co[i]), argmax_wins=int(C_arg[i].sum()),
                                   posterior_occupancy=float(occ[i]), max_conditional_probability=float(conf[i]),
                                   cell_A=int(C_arg[i].argmax()) if C_arg[i].sum() else -1, cell_B=int(C_post[i].argmax()) if occ[i] > 0 else -1,
                                   test_mass=float(test_mass[i])))
        out["models"][f"{alloc} {arm}"] = dict(K=K, heldout=hs, openloop=ol, calibration=diag, filter_check=filter_check,
                                              seconds=time.perf_counter() - tm)
        print(alloc, arm, f"{time.perf_counter() - tm:.1f}s filter_check={filter_check:.2e}", flush=True)
        print("   heldout", {m: round(v["similarity"], 4) for m, v in hs.items()}, "stored", round(stored["heldout_similarity"], 4),
              "proj_check", hs["A"]["projection_check"], hs["C"]["projection_check"], flush=True)
        print("   h0 p", {m: round(ol[m][0]["p_correct"], 4) for m in METHODS}, "h64 p", {m: round(ol[m][64]["p_correct"], 4) for m in METHODS},
              "unk h0", {m: round(ol[m][0]["unaligned_mass"], 4) for m in METHODS}, "zero", {m: ol[m][0]["zero_fraction"] for m in METHODS}, flush=True)
        print("   diag", json.dumps({m: diag[m] for m in METHODS}), "never_argmax", diag["clones"]["never_argmax"],
              round(diag["clones"]["test_mass_never_argmax"], 4), flush=True)
    out["runtime_seconds"] = time.perf_counter() - t_all
    out["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    return out, clone_rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--walks", type=int, default=100); ap.add_argument("--out", default="results")
    ap.add_argument("--models", default="all"); a = ap.parse_args()
    models = [(al, d, arm) for al, d in (("GT", "L23_n10000"), ("GT2", "L23_GT2_n10000")) for arm in ARMS
              if (CAP / d / f"seed=0/runs/{arm}/iteration=20000.npz").exists() and (CAP / d / f"seed=0/eval/{arm}/heldout_loo.json").exists()]
    if a.models != "all":
        models = [m for m in models if f"{m[0]} {m[2]}" in a.models.split(",")]
    r, rows = run(list(range(a.walks)), models)
    (OUT / f"{a.out}.json").write_text(json.dumps(r, indent=1, default=float))
    with open(OUT / f"{a.out}_clones.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("models", [f"{m[0]} {m[2]}" for m in models], "runtime", round(r["runtime_seconds"], 1), "s; peak RSS", round(r["peak_rss_mb"]), "MB", flush=True)
