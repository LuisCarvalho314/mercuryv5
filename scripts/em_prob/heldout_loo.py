"""Leave-one-walk-in held-out TV on the training-matched rand_prob 0.8 evaluation (level 23, iteration 20000).

For each final checkpoint and each of the 100 evaluation walks c:
  calibration = walk c only (hard clone -> cell correspondence), test = the other 99 walks.
Metric = the existing held-out hard TV, unchanged (scripts/analysis/deep_cscg_dynamics_eval.cell_metrics,
"heldout_hard"): clone k -> argmax_cell C_cal[k, cell] (soft_cooccurrence of one-hot decodes), clones unseen in
calibration -> unmatched; source weights from ALL decoded clones on the test walks (hard_source_weights);
P = dd.soft_projection(row_normalise(T), hard_map, Wh); occupancy-weighted dd.action_tv / dd.non_self_tv against the
geometric cell dynamics T_cell (dd.cell_transitions, checked against the empirical T_GT), N_ai from the test walks.

Walks, decoder and checkpoints are those of matched_eval.py --rand-prob 0.8 (100 x 10,000, rand 0.8, seed 0):
  nll arms         evaluate_v5.evaluate_frozen_cscg_snapshot, batch 19,999 (full-walk posterior marginal argmax)
  asymmetric arms  cscg_distillation_matched_eval.fixed_lag_decode, lag 1 (predictive)
Each checkpoint is decoded once; the decoded trajectories are cached (decoded/<src>_<arm>.npz) and reused for all
100 mappings. The cache is validated by recomputing the stored training-matched canonical S_TV^A from it.
Additive count identities: test counts = all-walk counts - calibration-walk counts (exact integers).

.venv/bin/python scripts/em_prob/heldout_loo.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(HERE))
import matched_eval as me  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_dynamics as dd  # noqa: E402
from mercury_runs.algorithms.cscg.prepare import map_to_indices  # noqa: E402
from mercury_runs.infrastructure import paper_precision as pp  # noqa: E402
from scripts.analysis import cscg_distillation_matched_eval as dm  # noqa: E402
from scripts.analysis import evaluate_v5 as v5  # noqa: E402
from scripts.analysis.deep_cscg_dynamics_eval import hard_source_weights, row_normalise, soft_cooccurrence  # noqa: E402

RAND = 0.8
BUDGET = (*dm.CANONICAL_BUDGET[:2], RAND)
SUB = dm.output_name(*BUDGET)
OUT = me.EVAL / f"heldout_loo_p{RAND:g}"


def decode(src, arm, T, n_clones, obs_u, act_u, walks):
    """Training-matched decoded trajectories (global clone ids), cached."""
    f = OUT / "decoded" / f"{src}_{arm}.npz"
    if f.exists():
        z = np.load(f); return [z[f"w{i}"] for i in range(int(z["n"]))]
    if arm == "nll":
        snap = dict(T=T, n_clones=n_clones, obs_uniques=obs_u, action_uniques=act_u, meta=dict(observed_samples=me.N_TRAIN))
        dec, _, _ = v5.evaluate_frozen_cscg_snapshot(snapshot=snap, walk_data=walks, batch_size=me.N_TRAIN,
                                                     pseudocount=2e-3, seed=0, chmm_mod=me.CHMM)
        assert not dec["failures"]; out = dec["decoded_walks"]
    else:
        starts = np.r_[0, np.cumsum(n_clones)[:-1]].astype(np.int64); sizes = n_clones.astype(np.int64)
        out = [dm.fixed_lag_decode(np.ascontiguousarray(T), starts, sizes,
                                   map_to_indices(obs_u, np.asarray(x)).astype(np.int64),
                                   map_to_indices(act_u, np.asarray(a)).astype(np.int64), 1)[0]
               for x, a in zip(walks["filtered_obs_per_walk"], walks["filtered_actions_per_walk"])]
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, n=len(out), **{f"w{i}": np.asarray(d, np.int64) for i, d in enumerate(out)})
    return [np.asarray(d, np.int64) for d in out]


def stored_record(src, arm):
    d = me.EVAL / src / arm / SUB
    return json.loads(next((d / "training_matched").glob("step=*.json")).read_text())


def main():
    P = dict(np.load(me.OUT / "problem_seed=0.npz"))
    n_clones = np.bincount(P["clone_obs"]).astype(np.int64); K = int(n_clones.sum()); act_u = np.eye(4)
    walks, gt, source = dm.level_context(me.LEVEL, me.EVAL, None, BUDGET)
    assert gt["checksum"] == "22e57b6a20b99c56", "not the matched rand 0.8 evaluation walks"
    obs_u = me.vocabulary(walks, P)
    # walk dicts as deep_cscg_dynamics_eval.load_walks: a = action between t and t + 1, pos = true cell
    W = []
    for inc_raw, truth, ga in zip(walks["filtered_actions_per_walk"], walks["gt_exact_per_walk"], walks["gt_action_per_walk"]):
        inc = np.argmax(np.asarray(inc_raw), axis=1); assert np.array_equal(inc, np.asarray(ga))
        W.append(dict(a=inc[1:], pos=np.asarray(truth, np.int64), inc=inc))
    n_walks = len(W)
    positions = np.asarray(pp.exact_cartesian_reference_positions(me.LEVEL)); n = len(positions)
    T_cell = dd.cell_transitions(positions, dd.infer_displacements(np.asarray(gt["T_GT"]), positions))
    obs_rows = np.asarray(gt["T_GT"]).sum(-1) > 0
    assert np.allclose(row_normalise(np.asarray(gt["T_GT"], float))[obs_rows], T_cell[obs_rows])
    N_w = np.zeros((n_walks, 4, n))
    for i, w in enumerate(W):
        np.add.at(N_w[i], (w["a"], w["pos"][:-1]), 1)
    summary = dict(walk_cache=source, budget=BUDGET, ground_truth_checksum=gt["checksum"], calibration_walks=n_walks,
                   test_walks_per_mapping=n_walks - 1, arms={})
    for src, arms in me.ARMS.items():
        for arm in arms:
            T = np.load(me.RUNS[src] / arm / f"iteration={me.FINAL}.npz")["T"].astype(np.float64)
            dec = decode(src, arm, T, n_clones, obs_u, act_u, walks)
            # cache validation: stored training-matched canonical S_TV^A from the cached decodes
            C, H, N = pp.compute_transition_statistics(decoded_walks=dec, true_walks=[w["pos"] for w in W],
                                                       action_walks=[w["inc"] for w in W], n_learned=K,
                                                       n_true=n, n_actions=4)
            r = pp.evaluate_transition_structure_canonical(T_hat=T, T_true=np.asarray(gt["T_GT"], float), cooccurrence=C,
                                                           action_source_cooccurrence=H, source_action_counts=N,
                                                           edge_thresholds=(1e-6,))
            stored = stored_record(src, arm)
            check = abs((1 - r.tv_occupancy) - dm.canonical_metrics(stored)["action_tv_similarity"])
            assert check < 1e-9, (src, arm, check)
            # per-walk counts; test = total - calibration walk
            Cw = np.stack([soft_cooccurrence(np.eye(K)[d], w["pos"], n) for d, w in zip(dec, W)])
            Hw = np.stack([hard_source_weights([d], [w], K, n) for d, w in zip(dec, W)])
            Ht, Nt = Hw.sum(0), N_w.sum(0)
            rows = []
            for c in range(n_walks):
                C_cal = Cw[c]; seen = C_cal.sum(1) > 0
                hard_map = np.zeros((K, n)); hard_map[np.flatnonzero(seen), C_cal[seen].argmax(1)] = 1
                Wh, N_ai = Ht - Hw[c], Nt - N_w[c]; valid = N_ai > 0
                Pj = dd.soft_projection(row_normalise(T), hard_map, Wh)
                src_mass = Wh.sum((0, 2))
                rows.append(dict(
                    heldout_tv=dd.action_tv(Pj, T_cell, valid, N_ai)[0],
                    heldout_nonself_tv=dd.non_self_tv(Pj, T_cell, valid, N_ai),
                    heldout_unmatched_mass=float((Pj[..., -1] * N_ai).sum() / N_ai.sum()),
                    clones_mapped=int(seen.sum()),
                    clones_decoded_test=int((src_mass > 0).sum()),
                    test_source_mass_mapped=float(src_mass[seen].sum() / src_mass.sum()),
                    cells_covered=int(len(np.unique(C_cal[seen].argmax(1)))),
                    calibration_cells_visited=int((C_cal.sum(0) > 0).sum())))
            v = {k: np.array([x[k] for x in rows], float) for k in rows[0]}
            stats = {k: dict(mean=float(a.mean()), sd=float(a.std(ddof=1)), min=float(a.min()),
                             p05=float(np.percentile(a, 5)), median=float(np.median(a)),
                             p95=float(np.percentile(a, 95)), max=float(a.max())) for k, a in v.items()}
            decoder = "full-walk posterior marginal" if arm == "nll" else "lag 1"
            summary["arms"][f"{src}/{arm}"] = dict(decoder=decoder, K=K, n_cells=n, canonical_similarity=1 - r.tv_occupancy,
                                                   stats=stats, per_calibration_walk=rows)
            s = stats
            print(f"{src:4s} {arm:6s} heldout_tv {s['heldout_tv']['mean']:.4f} ± {s['heldout_tv']['sd']:.4f} "
                  f"[{s['heldout_tv']['min']:.4f}, {s['heldout_tv']['max']:.4f}]  clones_mapped "
                  f"{s['clones_mapped']['mean']:.1f}/{K}  mass_mapped {s['test_source_mass_mapped']['mean']:.4f}  "
                  f"cells {s['cells_covered']['mean']:.1f}/{n}  unmatched {s['heldout_unmatched_mass']['mean']:.4f}",
                  flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
