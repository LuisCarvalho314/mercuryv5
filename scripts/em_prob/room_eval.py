"""Training-matched canonical evaluation-v5 of one (room, seed, arm) run -> <problem dir>/eval/<arm>/

Unchanged existing evaluators (as matched_eval.py / heldout_loo.py on level 23, parameterised by the room level):
  walks + truth   cscg_distillation_matched_eval.level_context, 100 walks x 10,000 steps, rand_prob 0.8, seed 0
                  (cache shared by every run of a room: <out>/evaluation)
  decoder         the arm's training-matched decoder:
                    nll                     evaluate_v5.evaluate_frozen_cscg_snapshot, batch = training transitions
                                            (the training sequence length; walks longer than it are split)
                    hlXXX, oracle           cscg_distillation_matched_eval.fixed_lag_decode, lag 1 (predictive student)
  metrics         evaluate_v5._evaluate_metrics + cscg_distillation_canonical_report.canonical_metrics:
                  canonical S_TV^A, non-self and macro similarity (1 - tv_macro), held-out NLL (bits/symbol),
                  clone purity (latent_precision), clone utilisation; interior purity = the same
                  compute_fixed_map_precision_details restricted to timesteps in interior cells
  held-out        (final checkpoint) leave-one-walk-in: deep_cscg_dynamics_eval.cell_metrics' heldout_hard on the
                  other 99 walks for each calibration walk (heldout_loo.py, unchanged definition), decodes reused
Every retained checkpoint of the run is evaluated (canonical); the decoded walks of the final checkpoint are cached.
Cross-inference (frozen parameters, same walks and metrics): every run is also decoded with the other family's
existing decoder -- 'full' = the conventional full-walk posterior marginal (evaluate_frozen_cscg_snapshot), 'lag1' =
the asymmetric carried-filter fixed-lag-1 marginal -- written to eval/<arm>/cross_decoder=<d>/ (same files). The
matched result stays in eval/<arm>/.

PYTHONPATH=.:src .venv/bin/python scripts/em_prob/room_eval.py --problem <dir> --arm nll
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]
from mercury_runs.algorithms.cscg import deep_cscg_dynamics as dd  # noqa: E402
from mercury_runs.algorithms.cscg.prepare import import_cscg_module, map_to_indices  # noqa: E402
from mercury_runs.infrastructure import paper_precision as pp  # noqa: E402
from scripts.analysis import cscg_distillation_matched_eval as dm  # noqa: E402
from scripts.analysis import evaluate_v5 as v5  # noqa: E402
from scripts.analysis.cscg_distillation_canonical_report import canonical_metrics  # noqa: E402
from scripts.analysis.deep_cscg_dynamics_eval import hard_source_weights, row_normalise, soft_cooccurrence  # noqa: E402

BUDGET = (100, 10_000, 0.8)
CHMM = import_cscg_module(ROOT.parents[2])


def walk_context(level, out):
    walks, gt, source = dm.level_context(level, Path(out) / "evaluation", None, BUDGET)
    return walks, gt, source


MATCHED = {"nll": "full"}                                  # every other arm (hlXXX, oracle): lag1


def matched_decoder(arm):
    return MATCHED.get(arm, "lag1")


def decode(T, decoder, P, walks, n_train):
    n_clones = np.bincount(P["clone_obs"]).astype(np.int64); obs_u, act_u = P["obs_uniques"], np.eye(4)
    assert decoder in ("full", "lag1"), decoder
    if decoder == "full":
        snap = dict(T=T, n_clones=n_clones, obs_uniques=obs_u, action_uniques=act_u, meta=dict(observed_samples=n_train))
        dec, fit, inference = v5.evaluate_frozen_cscg_snapshot(snapshot=snap, walk_data=walks, batch_size=n_train,
                                                               pseudocount=2e-3, seed=0, chmm_mod=CHMM)
        assert not dec["failures"], dec["failures"][:3]
        inference.update(decoder_role="training_matched", effective_batch_size=n_train)
        return dec["decoded_walks"], fit, inference, v5.EvaluationV5Protocol(**{
            k: getattr(dm.protocol_for(int(P["level"]), 1, *BUDGET), k) for k in v5.EvaluationV5Protocol.__dataclass_fields__
            if k not in ("schema_version", "protocol_name", "decoder", "decoder_configuration_source", "online_inference_mode",
                         "inference_state_initialisation", "inference_state_reset_policy", "batch_size_source",
                         "batch_overlap_samples", "batch_construction", "posterior_inference", "overlap_metric_policy")})
    starts = np.r_[0, np.cumsum(n_clones)[:-1]].astype(np.int64); sizes = n_clones.astype(np.int64)
    decoded, nlls = [], []
    for x, a in zip(walks["filtered_obs_per_walk"], walks["filtered_actions_per_walk"]):
        s, nll = dm.fixed_lag_decode(np.ascontiguousarray(T), starts, sizes, map_to_indices(obs_u, np.asarray(x)).astype(np.int64),
                                     map_to_indices(act_u, np.asarray(a)).astype(np.int64), 1)
        decoded.append(s); nlls.append(nll)
    total = float(np.concatenate(nlls).sum()); count = int(sum(len(v) for v in nlls))
    fit = dict(bits_per_symbol=total / count, scored_symbols=count, initial_observation_included=True,
               negative_log2_likelihood_sum=total, parameter_updates=False)
    inference = dict(decoder="carried_filter_fixed_lag_marginal_argmax", lag=1, decoder_role="training_matched",
                     carried_belief=True, parameter_updates=False)
    return decoded, fit, inference, dm.protocol_for(int(P["level"]), 1, *BUDGET)


def canonical(T, arm, P, walks, gt, source, step, n_train, decoder=None):
    t0 = time.perf_counter(); decoder = decoder or matched_decoder(arm)
    decoded, fit, inference, protocol = decode(T, decoder, P, walks, n_train)
    inference = dict(inference, decoder_role="training_matched" if decoder == matched_decoder(arm) else "cross_inference")
    truth = [np.asarray(w, np.int64) for w in walks["gt_exact_per_walk"]]
    record = v5._evaluate_metrics(protocol=protocol, level=int(P["level"]), method=arm, step=step, observed_samples=n_train,
                                  walk_cache_id=protocol.walk_cache_key(), gt=gt,
                                  decoded=dict(decoded_walks=decoded, gt_exact_walks=truth,
                                               gt_action_walks=[np.asarray(w, np.int64) for w in walks["gt_action_per_walk"]]),
                                  transition=T, n_learned=len(P["clone_obs"]), inference=dict(inference, walk_cache=source),
                                  model_fit=fit)
    record["protocol_id"] = protocol.protocol_id(); record["evaluation_seconds"] = time.perf_counter() - t0
    s = canonical_metrics(record)
    interior = np.flatnonzero(np.asarray(P["sym_of_pos"]) == int(np.argmax(np.bincount(P["sym_of_pos"]))))
    zt = np.concatenate(truth); zh = np.concatenate(decoded); m = np.isin(zt, interior)
    ip = pp.compute_fixed_map_precision_details(inferred_states=zh[m], ground_truth_states=zt[m], metric_name="latent_precision",
                                                inferred_state_count=len(P["clone_obs"]), ground_truth_state_count=len(P["positions"]))
    a = record["action_conditioned"]
    row = dict(step=step, S_TV_A=1 - a["tv_occupancy"], nonself_similarity=1 - a["tv_non_self_loop_occupancy"],
               macro_similarity=1 - a["tv_macro"], heldout_nll_bits=record["model_fit"]["bits_per_symbol"],
               purity=s["latent_precision"], recall=s["latent_recall"], clone_utilisation=s["clone_utilisation"],
               state_coverage=s["state_coverage"], unmatched_mass=s["unmatched_mass"],
               interior_purity=float(ip["latent_precision"]), interior_recall=float(ip["latent_recall"]),
               interior_clones_used=int(len(np.unique(zh[m]))), evaluation_seconds=record["evaluation_seconds"])
    return row, record, decoded


def leave_one_walk_in(T, P, walks, gt, decoded):
    """heldout_loo.py on the room: calibration = one walk, test = the other 99 (existing heldout_hard metric)."""
    K = len(P["clone_obs"]); positions = np.asarray(pp.exact_cartesian_reference_positions(int(P["level"]))); n = len(positions)
    T_cell = dd.cell_transitions(positions, dd.infer_displacements(np.asarray(gt["T_GT"]), positions))
    obs_rows = np.asarray(gt["T_GT"]).sum(-1) > 0
    assert np.allclose(row_normalise(np.asarray(gt["T_GT"], float))[obs_rows], T_cell[obs_rows])
    W = []
    for inc_raw, truth, ga in zip(walks["filtered_actions_per_walk"], walks["gt_exact_per_walk"], walks["gt_action_per_walk"]):
        inc = np.argmax(np.asarray(inc_raw), axis=1); assert np.array_equal(inc, np.asarray(ga))
        W.append(dict(a=inc[1:], pos=np.asarray(truth, np.int64), inc=inc))
    N_w = np.zeros((len(W), 4, n))
    for i, w in enumerate(W):
        np.add.at(N_w[i], (w["a"], w["pos"][:-1]), 1)
    Cw = np.stack([soft_cooccurrence(np.eye(K)[d], w["pos"], n) for d, w in zip(decoded, W)])
    Hw = np.stack([hard_source_weights([d], [w], K, n) for d, w in zip(decoded, W)]); Ht, Nt = Hw.sum(0), N_w.sum(0)
    rows = []
    for c in range(len(W)):
        C_cal = Cw[c]; seen = C_cal.sum(1) > 0
        hard_map = np.zeros((K, n)); hard_map[np.flatnonzero(seen), C_cal[seen].argmax(1)] = 1
        Wh, N_ai = Ht - Hw[c], Nt - N_w[c]; valid = N_ai > 0
        Pj = dd.soft_projection(row_normalise(T), hard_map, Wh); src = Wh.sum((0, 2))
        rows.append(dict(heldout_similarity=1 - dd.action_tv(Pj, T_cell, valid, N_ai)[0],
                         heldout_nonself_similarity=1 - dd.non_self_tv(Pj, T_cell, valid, N_ai),
                         heldout_unmatched_mass=float((Pj[..., -1] * N_ai).sum() / N_ai.sum()),
                         clones_mapped=int(seen.sum()), clones_decoded_test=int((src > 0).sum()),
                         test_source_mass_mapped=float(src[seen].sum() / src.sum()),
                         cells_covered=int(len(np.unique(C_cal[seen].argmax(1))))))
    v = {k: np.array([r[k] for r in rows], float) for k in rows[0]}
    return dict(stats={k: dict(mean=float(a.mean()), sd=float(a.std(ddof=1)), min=float(a.min()), max=float(a.max()))
                       for k, a in v.items()}, per_calibration_walk=rows)


def evaluate(pd, P, arm, decoder, out, walks, gt, source):
    run = pd / "runs" / arm; out.mkdir(parents=True, exist_ok=True)
    n_train = len(P["a"]); done = json.loads((run / "done.json").read_text())
    steps = sorted(int(f.stem.split("=")[1]) for f in run.glob("iteration=*.npz"))
    final = int(done["iterations"]); assert final in steps
    rows = json.loads((out / "canonical.json").read_text())["rows"] if (out / "canonical.json").exists() else []
    have = {r["step"] for r in rows}
    for k in steps:
        if k in have:
            continue
        T = np.load(run / f"iteration={k}.npz")["T"].astype(np.float64)
        row, record, decoded = canonical(T, arm, P, walks, gt, source, k, n_train, decoder); rows.append(dict(row, decoder=decoder))
        if k == final:
            (out / "record_final.json").write_text(json.dumps(record))
            np.savez_compressed(out / "decoded_final.npz", n=len(decoded), **{f"w{i}": d for i, d in enumerate(decoded)})
        (out / "canonical.json").write_text(json.dumps(dict(walk_cache=source, budget=BUDGET, decoder=decoder,
                                                            decoder_role="training_matched" if decoder == matched_decoder(arm) else "cross_inference",
                                                            ground_truth_checksum=gt["checksum"], rows=sorted(rows, key=lambda r: r["step"])), indent=1))
    if not (out / "heldout_loo.json").exists():
        z = np.load(out / "decoded_final.npz"); decoded = [z[f"w{i}"] for i in range(int(z["n"]))]
        T = np.load(run / f"iteration={final}.npz")["T"].astype(np.float64)
        (out / "heldout_loo.json").write_text(json.dumps(dict(step=final, decoder=decoder, **leave_one_walk_in(T, P, walks, gt, decoded))))
    f = [r for r in rows if r["step"] == final][0]; h = json.loads((out / "heldout_loo.json").read_text())["stats"]
    return dict(decoder=decoder, S_TV_A=round(f["S_TV_A"], 4), heldout=round(h["heldout_similarity"]["mean"], 4),
                purity=round(f["purity"], 4), interior_purity=round(f["interior_purity"], 4)), final


def main():
    p = argparse.ArgumentParser(); p.add_argument("--problem", required=True); p.add_argument("--arm", required=True)
    p.add_argument("--which", choices=("both", "matched", "cross"), default="both")
    args = p.parse_args()
    pd = Path(args.problem).resolve(); P = dict(np.load(pd / "problem.npz"))
    walks, gt, source = walk_context(int(P["level"]), pd.parents[1])
    lock = pd / "eval" / args.arm / ".eval_lock"; lock.parent.mkdir(parents=True, exist_ok=True)
    while True:                                              # one evaluator per run; a later one finds the work done
        try:
            lock.mkdir(); break
        except FileExistsError:
            time.sleep(10)
    try:
        run_main(args, pd, P, walks, gt, source)
    finally:
        lock.rmdir()


def run_main(args, pd, P, walks, gt, source):
    m = matched_decoder(args.arm); c = "lag1" if m == "full" else "full"; res = {}
    if args.which in ("both", "cross"):
        res["cross"], final = evaluate(pd, P, args.arm, c, pd / "eval" / args.arm / f"cross_decoder={c}", walks, gt, source)
    if args.which in ("both", "matched"):
        res["matched"], final = evaluate(pd, P, args.arm, m, pd / "eval" / args.arm, walks, gt, source)
    out = dict(arm=args.arm, step=final)
    for k in ("matched", "cross"):
        if k in res:
            out[k] = res[k]
    if "matched" in res:                                     # flat matched fields kept for existing log readers
        out.update({k: v for k, v in res["matched"].items() if k != "decoder"})
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
