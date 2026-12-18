# Training-matched evaluation of the offline EM / grad-CSCG checkpoints (level 23, seed 0)

Scope: the final checkpoints (iteration 20,000) of the full-batch offline arms in `results/diagnostics/em_prob_space_l23/`
(`runs/` EM, `runs_grad/` grad-CSCG). No training was rerun; no metric was changed; no decoder was introduced.

## 1. Provenance audit: why a Viterbi decoder appeared

| Question | Finding |
|---|---|
| Is the Viterbi decoding a regression? | No. `src/mercury_runs/algorithms/cscg/snapshot_adapter.py`, `application/evaluation_service.py`, `application/evaluation_protocol.py` and `scripts/analysis/evaluate_v5.py` are byte-identical in this worktree and in the main working copy. They entered git only with `852cf3b` (2026-11-23, working-copy snapshot). No ref ever routed `CSCGSnapshotAdapter.decode_walks` through anything other than `CHMM.decode` (Viterbi). |
| Is the branch stale? | No. The same code is present on every branch. |
| What does the generic path do? | `evaluate_run_snapshots` → `CSCGSnapshotAdapter.decode_walks` → Viterbi, recorded honestly as `inference.decoder = max_product_map_frozen`. The protocol's `decoder` (`method_standard_online`) and `decoder_configuration_source` are never read. |
| Where is the training configuration lost? | `run_config.json` records `cscg_training_mode`, `cscg_batch_size`, `cscg_train_algorithm` and `cscg_eval_viterbi`. `write_cscg_paper_precision_snapshot` keeps only `training_mode` / `train_algorithm`. `evaluation_service.py:752` falls back to the walk length for `batch_size`. `decode_walks` ignores `batch_size`. Its unused `decode_walk_frozen_online_batch` is called only by tests. `run_cscg_batch_size()` reads `run_payload.cscg_batch_size`, but the value is stored at `run_payload.baselines.cscg.batch_size`. |
| Where is the fix? | As separate evaluation-v5 entry points that decode each frozen model with its training inference:<br>• `scripts/analysis/evaluate_v5.py`: online-EM CSCG and hybrids; posterior-marginal argmax inside the training batches, batch size from `run_config`.<br>• `scripts/analysis/cscg_distillation_matched_eval.py`: online JEPA / distillation; carried filter plus a fixed lag set per training arm.<br>• The deep-CSCG runners: `causal_filter_argmax_top_layer`.<br>"Canonical" fixes the walks, the empirical ground truth and `evaluate_transition_structure_canonical`, not the decoder. |
| Completed evaluations (main checkout `results/current`) | • 168,796 canonical-v4 records were decoded with `max_product_map_frozen`. This covers `main_study`, `cscg_batch_sweep`, `mercury_cscg_hybrid_vs_cscg_batch_size_30_seed_common_eval_walks2` (online EM, batch 1–100), the `default_matrix*` studies, and `hybrid_cscg_full` (full EM, `eval_viterbi=True`). These are not training-matched for any online-EM run. In `hybrid_cscg_full`, only the final Viterbi-refined snapshot matches its training.<br>• 23,355 evaluation-v5 records (`posterior_marginal_argmax`) are training-matched. They cover `main_study`, `cscg_batch_sweep` and the `action_alignment*` reruns only. `common_eval_walks2`, `hybrid_cscg_full` and `default_matrix*` have no training-matched evaluation. |
| Why this worktree showed Viterbi | Only an exploratory script of mine (`scripts/em_prob/canonical_v5.py`, now removed) called the generic service adapter. It was an incorrect entry point that relies on the obsolete adapter. |

## 2. Training inference of each student, verified from the training code

The decoder follows what the student's own update conditions on, not the optimiser or the presence of forward–backward
(`scripts/em_prob/train_em.py`, `train_grad.py`, `em_core.py`):

| Arm | Student update | Student's own inference | Matched decoder (existing) | Precedent |
|---|---|---|---|---|
| EM `nll` | Baum–Welch: T' ∝ Σ_t ξ_t(T) + κ over the whole 19,999-transition sequence | its own smoothed posterior over the entire training sequence | `evaluate_v5.evaluate_frozen_cscg_snapshot`, `batch_size` = 19,999 (≥ walk length, so one forward–backward batch per walk) | windowed-NLL arms (`long`, lag W−1) in the distillation / em-vs-gradient evaluations; here W is the whole sequence |
| grad `nll` | one Adam step on `GradCSCG.window_term`, full sequence; the gradient is the same ξ expectation (Fisher identity) | same as EM `nll` | same | `gradcscg_gini*` NLL arms: `long`, lag W−1 |
| EM `hlXXX`, `oracle` | D_t = f_t(i) T_ij q^R_{t+1}(j) / p_{t+1}(j); f is the student's detached causal filter, q^R is the teacher's smoother | causal filter, one step to x_{t+1} | `cscg_distillation_matched_eval.evaluate_run`, `predictive`: carried filter + lag-one smoothing | `jepa_mix*` and `gradcscg_jepa*` students: `predictive`, lag 1 |
| grad `hlXXX`, `oracle` | one Adam step on `GradCSCG.jepa_term` with the same frozen student filter and teacher smoother | same as EM asymmetric arms | same | same |
| EM `imm` | asymmetric EM with R = T; D = ξ exactly, so the tensor equals `nll`'s | declared objective is asymmetric (lag 1); the smoother reading is the `nll` row | `predictive` | — |

The teachers (R, the full-trajectory smoother) are not evaluated here.

## 3. Results: canonical conditions, training-matched decoder

Conditions:
- **Walks:** evaluation-v5 `CANONICAL_BUDGET`, 100 walks × 10,000 steps, rand 0.1, seed 0, cardinal distance range 1. Cache `evaluation-v5-online-matched-v1-6c8ee656828e5baf`.
- **Ground truth:** empirical held-out counts, checksum `b9bd09927ec4bcba`.
- **Metric:** `evaluate_transition_structure_canonical` through `evaluate_v5._evaluate_metrics`.

S_TV^A is `action_tv_similarity` = 1 − occupancy-weighted action TV. Files: `results/diagnostics/em_prob_space_l23/evaluation_v5_training_matched/{em,grad}/<arm>/…` and `summary.json`.

| Arm | Source | Decoder | S_TV^A | S_TV^A non-self | edge-F1 AUC | precision | recall | NLL bits | unmatched |
|---|---|---|---|---|---|---|---|---|---|
| nll | EM | full-walk posterior marginal | 0.9606 | 0.9495 | 0.830 | 0.974 | 0.988 | 0.0240 | 0.075 |
| imm | EM | lag 1 | 0.9602 | 0.9491 | 0.829 | 0.955 | 0.965 | 0.0240 | 0.077 |
| hl040 | EM | lag 1 | 0.9994 | 0.9994 | 1.000 | 0.9995 | 0.9995 | 0.0013 | 0.000 |
| hl080 | EM | lag 1 | 0.9994 | 0.9994 | 1.000 | 0.9995 | 0.9995 | 0.0013 | 0.000 |
| hl160 | EM | lag 1 | 0.9994 | 0.9994 | 1.000 | 0.9995 | 0.9995 | 0.0013 | 0.000 |
| oracle | EM | lag 1 | 0.9994 | 0.9994 | 1.000 | 0.9995 | 0.9995 | 0.0013 | 0.000 |
| nll | grad | full-walk posterior marginal | 0.7034 | 0.6349 | 0.642 | 0.798 | 0.971 | 0.1745 | 0.225 |
| hl040 | grad | lag 1 | 0.9617 | 0.9494 | 0.827 | 0.953 | 0.966 | 0.0231 | 0.075 |
| hl080 | grad | lag 1 | 0.9861 | 0.9822 | 0.938 | 0.978 | 0.982 | 0.0107 | 0.025 |
| hl160 | grad | lag 1 | 0.9859 | 0.9819 | 0.938 | 0.978 | 0.982 | 0.0107 | 0.026 |
| oracle | grad | lag 1 | 0.9994 | 0.9994 | 1.000 | 0.9995 | 0.9995 | 0.0013 | 0.000 |

How sensitive are these to the decoder? `evaluate_run` also writes its `filter` (lag 0) and `common_lag1` records.
- **Asymmetric arms:** S_TV^A is identical to four decimals across lag 0 and lag 1; only latent precision moves, by ≤ 0.009.
- **EM `imm` / `nll`:** these share one tensor. Lag 1 gives 0.9602 and the full-walk smoother gives 0.9606.

At these final checkpoints the decoder choice is second order. The walk set and the learned tensor dominate.

### 3b. Same evaluation with walk policy rand_prob 0.8

`matched_eval.py --rand-prob 0.8` changes only the walk policy. Everything else is as in section 3: 100 × 10,000 steps, seed 0, the same training-matched decoders and the same metric.
- Walk cache: `evaluation-v5-online-matched-v1-6d0247b7a8261baa`.
- Ground-truth checksum: `22e57b6a20b99c56`.
- Records: `<arm>/evaluation_v5_training_matched_p0.8/`, plus `summary_evaluation_v5_training_matched_p0.8.json`.
- The rand 0.1 records above are unchanged.

| Arm | EM S_TV^A | EM precision | grad S_TV^A | grad precision |
|---|---|---|---|---|
| nll (full-walk posterior) | 0.8498 | 0.848 | 0.6529 | 0.696 |
| imm (lag 1) | 0.8493 | 0.770 | — | — |
| hl040 (lag 1) | 0.9994 | 0.9993 | 0.8479 | 0.755 |
| hl080 (lag 1) | 0.9994 | 0.9993 | 0.9459 | 0.879 |
| hl160 (lag 1) | 0.9994 | 0.9993 | 0.9448 | 0.879 |
| oracle (lag 1) | 0.9994 | 0.9993 | 0.9994 | 0.9993 |

What changes at rand 0.8:
- The EM EMA and oracle arms are unaffected, because they recover the true graph.
- Every imperfect tensor scores lower than at rand 0.1:
  - EM nll: 0.961 → 0.850;
  - grad nll: 0.703 → 0.653;
  - grad hl040: 0.962 → 0.848;
  - grad hl080 / hl160: 0.986 → 0.946 / 0.945.
- The values are close to the common causal-filter (Proj) canonical similarities in section 4 (1 − TV: 0.856, 0.658, 0.866, 0.952, 0.951), which use the same rand 0.8 policy on 10 × 500 walks. So the gap between section 3 and section 4 is mostly the walk policy, not the decoder.
- Decoder sensitivity is still small. Lag 0 vs lag 1 leaves S_TV^A within 0.0002, and only latent precision moves, by ≤ 0.018.

### 3c. Held-out TV at rand_prob 0.8, leave-one-walk-in calibration

`scripts/em_prob/heldout_loo.py` uses the same 100 walks (rand 0.8), decoders and checkpoints as 3b.

**Metric.** The existing held-out hard TV is used unchanged: `deep_cscg_dynamics_eval.cell_metrics`, branch `heldout_hard`.
- Each clone maps to the cell it co-occurs with most in calibration.
- Clones unseen in calibration go to the unmatched column.
- Source weights come from all decoded clones on the test walks.
- The projection is `dd.soft_projection`.
- The TV is occupancy-weighted against the geometric cell dynamics (checked equal to the empirical T_GT on observed rows), with N_ai from the test walks.

**Mappings.** For each walk c, the correspondence is built from walk c alone and evaluated on the other 99 walks, giving 100 mappings per checkpoint.

**Decoding.** Each checkpoint is decoded once and cached in `heldout_loo_p0.8/decoded/`. Every cache reproduces the stored 3b canonical S_TV^A to 1e-9. Results: `heldout_loo_p0.8/summary.json`, which also holds per-mapping rows.

| Arm | Decoder | held-out similarity 1 − TV, mean ± SD over 100 mappings [min, max] | non-self similarity | clones mapped / decoded in test (of 40) | cells covered by the map (of 40) | test source mass on mapped clones |
|---|---|---|---|---|---|---|
| EM nll | full-walk | 0.8204 ± 0.0015 [0.8138, 0.8215] | 0.820 | 38–39 / 39 | 37 | 0.99997 (min 0.99994) |
| EM imm | lag 1 | 0.7410 ± 0.0011 [0.7365, 0.7416] | 0.752 | 38 / 38 | 36–37 | 1 |
| EM hl040 / hl080 / hl160 / oracle | lag 1 | 0.9987 ± 0.0000 [0.9987, 0.9987] | 0.999 | 40 / 40 | 40 | 1 |
| grad nll | full-walk | 0.6608 ± 0.0034 [0.6504, 0.6641] | 0.653 | 31 / 31 | 30–31 | 1 |
| grad hl040 | lag 1 | 0.7330 ± 0.0017 [0.7243, 0.7356] | 0.734 | 38 / 38 | 36–37 | 1 |
| grad hl080 | lag 1 | 0.8668 ± 0.0005 [0.8658, 0.8674] | 0.878 | 39 / 39 | 39 | 1 |
| grad hl160 | lag 1 | 0.8668 ± 0.0004 [0.8661, 0.8673] | 0.878 | 39 / 39 | 39 | 1 |
| grad oracle | lag 1 | 0.9987 ± 0.0000 [0.9987, 0.9987] | 0.999 | 40 / 40 | 40 | 1 |

What the table shows:
- **A single calibration walk is enough.** Each 10,000-step walk visits all 40 cells. Every clone the decoder uses on the test walks is mapped. The only exception is EM nll, where in about half the mappings one rarely decoded clone is missing from the calibration walk (≤ 0.006 % of test source mass). Variability across calibration walks is therefore small: SD ≤ 0.0034, and the worst mapping is ≤ 0.011 below the mean similarity.
- **Cells left uncovered are not a calibration effect.** They are cells whose clones were merged into another cell's clones by training. They are identical across mappings.
- **Held-out TV is decoder-sensitive, unlike canonical S_TV^A.** EM imm (lag 1, 0.741) and EM nll (full walk, 0.820) have the same tensor but differ by 0.08 in similarity here. The lag-1 decoder uses only 38 of the clones, against 39 for the smoother.
- **The ranking is unchanged:**

  > EM asymmetric = oracle (0.9987) > grad hl080 ≈ hl160 (0.867) > EM nll (0.820) > EM imm (0.741) ≈ grad hl040 (0.733) > grad nll (0.661)

  The TVs are 1 − these values; they are also in `summary.json`.

## 4. Separate analysis: common causal filter (Proj), unchanged

These numbers come from the existing comparison (`final_grad_vs_em.json`, `docs/grad_vs_em_l23.md`).
- Every arm is decoded with the same online filtering argmax.
- Walks: the Proj test cache (10 × 500, rand 0.8, seed 10000).
- Held-out alignment: the Proj calibration cache.

These are a common-decoder comparison on a different walk set, not training-matched canonical values.

| Arm | grad canonical / held-out TV | EM canonical / held-out TV |
|---|---|---|
| nll | 0.342 / 0.428 | 0.144 / 0.270 |
| hl040 | 0.134 / 0.287 | 0.001 / 0.020 |
| hl080 | 0.048 / 0.143 | 0.001 / 0.020 |
| hl160 | 0.049 / 0.140 | 0.001 / 0.020 |
| oracle | 0.001 / 0.019 | 0.001 / 0.019 |

The arms rank the same way under both analyses:

> EM hl040 = hl080 = hl160 = oracle > grad hl080 ≈ hl160 > grad hl040 ≈ EM nll > grad nll

The absolute values differ mainly because of the walk set (policy rand 0.8 vs 0.1, and 10 × 500 vs 100 × 10,000 steps).

## 5. Original S_TV^A (v1) recomputation, unchanged

`scripts/em_prob/original_stv.py` → `original_stv.json`. It calls `compute_action_conditioned_structure_metrics` (v1, `56baa7a`) unchanged on the original paper-precision walks:
- 20 × 5000 steps, rand 0.3, seed 0, CHMM Viterbi;
- a ladder that adds the canonical changes one at a time and is checked against both real functions at its endpoints.

Final checkpoints, v1 S_TV^A:

| | nll | hl040 | hl080 | hl160 | oracle |
|---|---|---|---|---|---|
| EM | 0.8314 | 0.9994 | 0.9994 | 0.9994 | 0.9994 |
| grad | 0.6647 | 0.8388 | 0.9409 | 0.9402 | 0.9994 |

The largest single change from v1 to canonical is occupancy weighting by N_ai, e.g. EM nll 0.831 → 0.912. The unmatched-clone sink, action-conditioned ω and the decoder change each move it by ≤ 0.0011 here.

## Reproduce

```
.venv/bin/python scripts/em_prob/matched_eval.py      # training-matched evaluation-v5 (this note, section 3)
.venv/bin/python scripts/em_prob/matched_eval.py --rand-prob 0.8   # section 3b
.venv/bin/python scripts/em_prob/heldout_loo.py                     # section 3c (after 3b)
.venv/bin/python scripts/em_prob/original_stv.py      # v1 recomputation (section 5)
```

`matched_eval.py` only wires the checkpoints into the two existing evaluators:
- `obs_uniques`: the raw observations ordered by checkpoint symbol, checked one-to-one against the cells.
- `action_uniques`: I₄.
- It loads `external/naturecomm_cscg` from the main checkout.
