"""Training-matched evaluation-v5 of the final em_prob checkpoints (level 23, seed 0, iteration 20000).

No new decoder or metric: every number comes from the existing evaluation-v5 infrastructure,
  walks + truth   cscg_distillation_matched_eval.level_context at CANONICAL_BUDGET (100 x 10,000, rand 0.1, seed 0,
                  cardinal distance range 1 for level 23) + evaluation_service.build_empirical_ground_truth
  metrics         evaluate_v5._evaluate_metrics (evaluate_transition_structure_canonical, latent precision)
and each student is decoded with the inference its own training objective uses (verified in train_em.py / train_grad.py
/ em_core.py, not inferred from the optimiser):

  nll (EM and grad)     Baum-Welch / GradCSCG window_term over the WHOLE 19,999-transition sequence: the student's pair
                        statistics are its own smoothed posteriors xi (EM) and the NLL gradient is the same expectation
                        (Fisher identity). Training-matched = one frozen forward-backward batch covering the walk:
                        evaluate_v5.evaluate_frozen_cscg_snapshot with batch_size = 19,999 (>= walk length, so one batch
                        per walk, no overlap), decoder posterior_marginal_argmax.  Precedent: windowed-NLL arms (EM, PGD,
                        gradcscg) are 'long', lag W - 1; here W is the whole sequence.
  asymmetric (EM hlXXX, oracle, imm; grad hlXXX, oracle)
                        D_t = f_t(i) T_ij q^R_{t+1}(j) / p_{t+1}(j): the student's own inference is its DETACHED causal
                        filter f_t carried one step to x_{t+1}; the smoothed q^R is the teacher's. Training-matched =
                        the JEPA-student rule, 'predictive', carried filter + lag-one smoothing:
                        cscg_distillation_matched_eval.evaluate_run (which also writes its 'filter' and 'common_lag1'
                        sensitivity decoders).  Precedent: gradcscg_jepa / jepa_mix students, lag 1.
  imm is asymmetric EM with R = T, which makes D = xi; its declared objective is the asymmetric one (lag 1), and its
  tensor equals nll's, so the smoother reading of imm is the nll row.

Checkpoints are read only. Records: <OUT>/evaluation_v5_training_matched/<source>/<arm>/...;
summary: <OUT>/evaluation_v5_training_matched/summary.json.
--rand-prob p (default 0.1) changes only the walk policy; records and summary then go to
<arm>/<output_name>/ and summary_<output_name>.json (cscg_distillation_matched_eval.output_name).

.venv/bin/python scripts/em_prob/matched_eval.py [--rand-prob 0.8]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
from mercury_runs.infrastructure import paper_precision as pp  # noqa: E402
from scripts.analysis import cscg_distillation_matched_eval as dm  # noqa: E402
from scripts.analysis import evaluate_v5 as v5  # noqa: E402
from scripts.analysis.cscg_distillation_canonical_report import canonical_metrics  # noqa: E402
from mercury_runs.algorithms.cscg.prepare import import_cscg_module  # noqa: E402

CHMM = import_cscg_module(ROOT.parents[2])   # external/naturecomm_cscg lives in the main checkout only

LEVEL, SEED, FINAL, N_TRAIN = 23, 0, 20000, 19_999
OUT = ROOT / "results/diagnostics/em_prob_space_l23"
EVAL = OUT / "evaluation_v5_training_matched"
POS = ROOT / "results/diagnostics/jepa_landscape_l23/evolution/train_positions.npz"
ARMS = dict(em=("nll", "imm", "hl040", "hl080", "hl160", "oracle"), grad=("nll", "hl040", "hl080", "hl160", "oracle"))
RUNS = dict(em=OUT / "runs", grad=OUT / "runs_grad")


def vocabulary(walks, P):
    """Raw cardinal-distance observation -> checkpoint symbol, from the cell each observation was emitted in."""
    C = np.load(POS)["positions"]; cidx = {tuple(int(v) for v in c): i for i, c in enumerate(C)}
    ref = pp.exact_cartesian_reference_positions(LEVEL)
    exact_to_c = np.array([cidx[tuple(int(v) for v in r)] for r in ref])
    raw2sym = {}
    for obs, gt in zip(walks["filtered_obs_per_walk"], walks["gt_exact_per_walk"]):
        for o, g in zip(np.asarray(obs), np.asarray(gt)):
            s = int(P["sym_of_pos"][exact_to_c[g]]); k = tuple(np.atleast_1d(o).tolist())
            assert raw2sym.setdefault(k, s) == s, "raw observation maps to two symbols"
    assert sorted(raw2sym.values()) == list(range(int(P["n_sym"]))), "vocabulary is not one-to-one onto the symbols"
    inv = {s: k for k, s in raw2sym.items()}
    return np.array([inv[s] for s in range(int(P["n_sym"]))])


def smoother_record(T, n_clones, obs_u, act_u, walks, gt, source, budget):
    protocol = v5.EvaluationV5Protocol(**{k: getattr(dm.protocol_for(LEVEL, 1, *budget), k)
                                          for k in v5.EvaluationV5Protocol.__dataclass_fields__
                                          if k not in ("schema_version", "protocol_name", "decoder",
                                                       "decoder_configuration_source", "online_inference_mode",
                                                       "inference_state_initialisation", "inference_state_reset_policy",
                                                       "batch_size_source", "batch_overlap_samples",
                                                       "batch_construction", "posterior_inference",
                                                       "overlap_metric_policy")})
    assert protocol.walk_cache_key() == dm.protocol_for(LEVEL, 1, *budget).walk_cache_key()
    snap = dict(T=T, n_clones=n_clones, obs_uniques=obs_u, action_uniques=act_u, meta=dict(observed_samples=N_TRAIN))
    started = time.perf_counter()
    decoded, fit, inference = v5.evaluate_frozen_cscg_snapshot(snapshot=snap, walk_data=walks, batch_size=N_TRAIN,
                                                               pseudocount=2e-3, seed=0, chmm_mod=CHMM)
    assert not decoded["failures"], decoded["failures"][:3]
    inference.update(decoder_role="training_matched", effective_batch_size=N_TRAIN, walk_cache=source,
                     training_inference="full-sequence forward-backward (single batch)")
    record = v5._evaluate_metrics(protocol=protocol, level=LEVEL, method="long", step=FINAL, observed_samples=N_TRAIN,
                                  walk_cache_id=protocol.walk_cache_key(), gt=gt, decoded=decoded, transition=T,
                                  n_learned=int(n_clones.sum()), inference=inference, model_fit=fit)
    record["protocol_id"] = protocol.protocol_id(); record["evaluation_seconds"] = time.perf_counter() - started
    return record


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--rand-prob", type=float, default=dm.CANONICAL_BUDGET[2])
    budget = (*dm.CANONICAL_BUDGET[:2], float(ap.parse_args().rand_prob))
    # canonical budget keeps its original paths; any other policy gets its own sub-directory and summary
    sub = "" if budget == dm.CANONICAL_BUDGET else dm.output_name(*budget)
    P = dict(np.load(OUT / "problem_seed=0.npz"))
    n_clones = np.bincount(P["clone_obs"]).astype(np.int64); act_u = np.eye(4)
    walks, gt, source = dm.level_context(LEVEL, EVAL, None, budget)
    obs_u = vocabulary(walks, P)
    summary = dict(walk_cache=source, budget=budget, ground_truth_checksum=gt.get("checksum"), rows=[])
    for src, arms in ARMS.items():
        for arm in arms:
            T = np.load(RUNS[src] / arm / f"iteration={FINAL}.npz")["T"].astype(np.float64)
            folder = EVAL / src / arm
            if arm == "nll":
                target = folder / sub / "training_matched" / f"step={FINAL:05d}.json"
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(json.dumps(smoother_record(T, n_clones, obs_u, act_u, walks, gt, source, budget)))
                rec = json.loads(target.read_text()); s = canonical_metrics(rec)
                rows = [dict(decoder="training_matched", lag="full_walk", evaluation_seconds=rec["evaluation_seconds"],
                             **{m: s[m] for m in dm.METRICS})]
            else:
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "rows.json").write_text(json.dumps([dict(level=LEVEL, seed=SEED, method="predictive")]))
                np.savez(folder / "snapshots.npz", steps=np.array([FINAL]), n_clones=n_clones, T=T[None],
                         obs_uniques=obs_u, action_uniques=act_u)
                rows = dm.evaluate_run(folder, N_TRAIN, "final", EVAL, {LEVEL: source}, budget)
            for r in rows:
                summary["rows"].append(dict(source=src, arm=arm, **{k: r[k] for k in ("decoder", "lag")},
                                            **{m: r[m] for m in dm.METRICS}))
                print(src, arm, r["decoder"], r["lag"], " ".join(f"{m}={r[m]:.4f}" for m in dm.METRICS
                                                                 if isinstance(r[m], float)), flush=True)
    (EVAL / (f"summary_{sub}.json" if sub else "summary.json")).write_text(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
