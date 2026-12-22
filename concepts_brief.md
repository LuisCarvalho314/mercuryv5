# CSCG spectral development across clone capacities

* **Author:** L.Carvalho
* **Date:** 2026-11-17
* **Status:** Implemented and initially run. The user removed the journal-draft dependency and selected the matched-budget λ=0.99 dataset. No Goldfish review was performed.

## Overview

Measure how CSCG's projected transition structure approaches ground truth during training, first in the 1×4 corridor (level 21), then in the 3×4 environment (level 22). Keep the experiment in post-training analysis, consuming saved evaluation records without changing learning algorithms or existing metric definitions.

## Inspection findings

- `scripts/analysis/cscg_transition_phase_space.py` fits one centred PCA per environment to learned action-conditioned projected tensors, excludes ground truth from fitting, retains the unmatched-target column, and projects ground truth into the fitted basis. It studies passes 0, 1, 2 and 1000 and saves bases, coordinates, alignment diagnostics and figures. Its reader imposes six conditions and 30 seeds; importing that entire workflow would unnecessarily constrain a capacity experiment.
- `src/mercury_runs/analysis/evaluation_records.py` provides the canonical record readers and matrix accessors. `docs/ARCHITECTURE.md` requires analysis to consume evaluation records rather than load models or compute alignments. The PCA script additionally loads snapshots for alignment counterfactuals; that portion should not be copied into the analysis layer.
- `src/mercury_runs/infrastructure/paper_precision.py` implements hard alignment, action-specific source weights, projection into GT targets plus an unmatched target, and row completion. Relevant functions are `compute_action_projection_weights`, `project_transition_tensor_canonical` and `complete_and_normalize_projected_rows`. Empty valid projected rows go entirely to the unmatched target. This is an implementation candidate for the requested journal projection, pending direct verification against Equations 26 and 29–30.
- The selected data are indexed by `results/current/action_alignment_rerun_matched_budget_lambda099_20261004/notebook_plots/main_study_eval_v5/evaluation_v5_manifest.json`, using protocol `evaluation-v5-nonself-matched-budget-v1-c36ca900a1135190` and a shadow study containing frozen records.
- Both environments have 30 pure-CSCG runs per condition. Oracle capacity uses 4 learned states in 1×4 and 12 in 3×4; standard CSCG uses 30 and 90 respectively, with ten clones per observation. The selected protocol has four saved checkpoints per run: steps 0, 2000, 4000 and 2000000. The implementation discovers steps from that exact protocol namespace.
- Oracle capacity with first-order or full structural initialisation uses the same capacity as oracle capacity without a structural prior. Treat these as initialisation controls, not additional capacity levels. Hybrid conditions additionally vary training history and initialisation and should not support a claim about capacity alone.
- The user explicitly removed the journal-draft dependency. The implementation uses the existing canonical saved projection without claiming verification against the journal equations.

## Working hypothesis and analysis choices

Capacity may change the rate at which large-scale transition modes approach ground truth, even when predictive NLL improves. Spectral agreement may add information to action-conditioned TV similarity, but a policy collapse can hide action-specific errors; retain the original TV metric alongside every spectral comparison.

Proposed primary operator: form a square transition operator on GT states by collapsing actions with a fixed GT evaluation policy within each environment and retaining the matched-target block without renormalising it. Use exactly the same policy, GT state order and source support across all checkpoints and capacities. Verify policy weights, GT tensors, walk identity and protocol compatibility before combining records. Report incomplete GT source coverage explicitly rather than silently filling it.

The matched block is substochastic when mass goes to unmatched targets. Record its row deficits and occupancy-weighted unmatched mass. Report spectral radius, `1 - |lambda_2|`, and `|lambda_1| - |lambda_2|` with explicit definitions; do not interpret a substochastic gap as a conventional Markov mixing rate. An absorbing-sink completion can be a diagnostic, but its forced unit eigenvalue must not become the main convergence result.

Retain the operator's directionality. Compare complex eigenvalue multisets with minimum-cost assignment, preserving real and imaginary parts. Compare invariant subspaces through principal angles or orthogonal projectors, using Schur decompositions where individual eigenvectors are unstable. Keep conjugate pairs and repeated eigenvalue groups together. Mark comparisons undefined when a selected subspace has no separating spectral gap. Individual signed eigenvector differences cannot handle arbitrary rotations of degenerate eigenspaces.

GT projection places all capacities in a common state coordinate system, but each checkpoint's inferred alignment can still change. Export alignment changes and unmatched-state counts alongside spectral changes. Join the existing PCA alignment diagnostics where identities and checkpoints match. A strict attribution of motion to transitions versus alignment requires evaluator-produced counterfactual projections; it cannot be inferred from two projected matrices alone. Avoid presenting alignment-sensitive motion as pure learning dynamics.

## Goals and boundaries

- Reuse existing pure-CSCG oracle-capacity and standard-capacity records before considering any new training.
- Discover actual saved checkpoints and retain seed, run, capacity, initialisation, training budget, protocol and source-record paths.
- Produce eigenvalue trajectories, gap and subspace-error trajectories, and paired checkpoint changes versus TV similarity and evaluation NLL in bits per symbol.
- Show per-seed spread. Report associations within capacity and checkpoint and across paired training intervals; pooled correlations confound training progress, capacity and repeated measurements.
- Reuse environment-wise PCA conventions: one common basis fitted to learned projected tensors, GT excluded from fitting, sink retained in tensor features, explained variance reported, basis saved. Prefer joining existing PCA coordinates when the selected record identities match. PCA coordinates visualise tensor variation and are not eigenvectors of the transition operator.
- Keep new numeric analysis in a small `src/mercury_runs/analysis/` module and expose it through an offline script. Do not alter training, snapshot schemas, canonical TV, or learning algorithms.
- Write metrics CSVs, operator metadata and PNG/PDF figures with reproducible commands, starting with level 21 before level 22.

## Alternatives and limitations

- Renormalising away unmatched-target mass would change the measured representation and hide missing probability. Do not use it for the primary operator.
- Symmetrising the operator provides real orthogonal eigenvectors but discards directed dynamics. Keep the directed operator as the working choice; revisit only if the journal definition requires another operator.
- An action-collapsed spectrum cannot identify every action-conditioned error. TV and tensor PCA remain necessary complementary diagnostics.
- Existing data support two capacity allocations, not a controlled dense capacity sweep. The allocations differ in distribution across observations as well as total size. Any claim should describe the observed allocation comparison precisely.
- Spectra alone do not determine the transition matrix. Eigenspaces and TV must accompany eigenvalue agreement.

## Focused verification plan

Test exact GT agreement; simultaneous state permutations; complex conjugate and repeated modes; subspace sign/rotation invariance; unmatched-target leakage without renormalisation; missing GT support; incompatible GT/policy/protocol rejection; and a tiny record-to-output smoke case. Use a known corridor operator as a reference. Check that spectral calculations do not mutate stored tensors and that joined TV/NLL values retain their stored definitions.

## Next steps

Implementation is in `src/mercury_runs/analysis/spectral_transitions.py` and `scripts/analysis/cscg_spectral_development.py`, with focused tests in `tests/src/mercury_runs/test_spectral_transitions.py`. It leaves learning algorithms unchanged and reads only frozen evaluation records. Initial outputs cover 240 records per environment, with one PCA fit per environment across the two capacity allocations.

Run `.venv/bin/python scripts/analysis/cscg_spectral_development.py --dataset-root results/current/action_alignment_rerun_matched_budget_lambda099_20261004 --levels 21 22`.

Reports, figures, tables and saved operators/bases are under the selected dataset's `notebook_plots/main_study_eval_v5/cscg_spectral_development/{1x4,3x4}/`. The per-environment `findings.md` files include descriptive associations and limitations. No fresh-context concept review was performed; the user directed implementation after the initial inspection.

## Extension to MERCURY and TMGWR

The user requested MERCURY, TMGWR and the hybrids, clarifying that each source model and its hybrid continuation are one model at different stages. `--all-methods` implements four model trajectories: oracle-capacity CSCG, standard CSCG, MERCURY→CSCG and TMGWR→CSCG. The latter two each contain the source endpoint and CSCG handoff at 2,000 samples, then hybrid learning at 4,000 and 2,000,000 cumulative samples. The source/handoff boundary remains visible at the same sample count. Alignment IDs are not assumed to persist across the representation transfer.

The saved source models have only the 2,000-sample endpoint and no NLL; both limitations remain explicit. Common GT/protocol checks, spectral diagnostics and one PCA per environment cover all four trajectories. Stage-specific correlations avoid combining source and handoff populations. Outputs are under `notebook_plots/main_study_eval_v5/model_spectral_development/{1x4,3x4}/`, covering 480 records per environment.
