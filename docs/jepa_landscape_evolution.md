# Loss-landscape evolution, teacher guidance and model-quality landscapes (seed 0, level 23, all 28 checkpoints)

Offline mechanism-study runs (JAX CPU float64, full-sequence Adam lr 0.01, N = 5000, 40 clones; JEPA teacher = EMA of
the student's T, half-life 40; the NLL run carries the same EMA teacher as a never-trained-on diagnostic). Checkpoints
0, 10, 25, 50, 75, 100, 150, 200, 250, 500, 750, ..., 5000 (28 per run). All analyses use the fixed Helmert gauge
reduction (6,240 dims). No new training and no new dense Hessians.

Code: `scripts/jax_landscape_evolution.py` (PCA, Lanczos, continuity, PCA-plane surfaces, movies),
`scripts/jax_landscape_guidance.py` (oracle, guidance planes, moving minima, per-checkpoint gradients / curvature,
mapping sensitivity, metric-grid points), `scripts/landscape_metric_grid.py` (established evaluators on parameter
points), reports `scripts/analysis/landscape_{pca,lanczos,guidance,metric}_report.py`.
Figures: `results/diagnostics/jepa_landscape_l23/figures/{pca,lanczos,guidance,metrics,movie}/`.

## 1. PCA (where optimisation travels) - Hessian-free

| PCA | PC1 | PC1-2 | PC1-3 | note |
|---|---|---|---|---|
| joint, checkpoint-equal | 61.9% | 90.2% | 95.4% | main plane |
| joint, iteration-weighted | 62.7% | 88.3% | 93.6% | top-2 overlap with equal: 0.94 |
| joint, path-length-weighted | 62.1% | 83.7% | 92.7% | |
| NLL run only / JEPA run only | 85.5% / 86.6% | 94.6% / 95.8% | | per-run planes overlap only 0.47 |
| phase 0-250 / 250-1000 / 1000-5000 | 96.8% / 68.1% / 85.9% | 99.3% / 91.0% / 94.2% | | |
| successive steps (raw / unit) | 49.2% / 27.1% | 64.7% / 45.3% | | movement is higher-dimensional than position |
| JEPA - NLL at matched iterations | 93.5% | 97.8% | | divergence is nearly one-dimensional |

Reconstruction (joint PC1-2): median 9% (NLL) / 4% (JEPA) of the squared distance to the mean is lost, but up to 73% /
96% at single checkpoints; actual checkpoints sit 8-55 logit units off the plane, furthest at iterations 500-1000
(`pca/p2*`). Losses at the projected points differ from the actual losses by +0.1 to +0.3 nats (JEPA objective)
during 100-5000 (`pca/p5*`). Projected positions are therefore shadows of the trajectories, not descents on the
plotted surfaces.

Shape (`pca/p3_trajectories`): both runs travel together along PC1 until ~250, split sharply in 250-1000 (NLL up on
PC2, JEPA down), then creep along separate near-straight lines.

Exact surfaces on the joint plane (`pca/p4*`, `pca/equal_joint_pc1-2.gif`): the teacher-free NLL has a steep wall at
the start, two basins (NLL-run end, JEPA-run end; the in-plane NLL minimum is next to the JEPA end) and a ridge
between them starting at the fork (PC1 ~ -60). Latent surfaces move with the teacher: iteration-250 teachers put the
latent basin on the early path behind both students; iteration-5000 teachers put it on each run's own endpoint.

## 2. Hessians along the whole trajectory (Lanczos on exact HVPs)

Lanczos (300 steps, full reorthogonalisation, 20 top + 20 most-negative Ritz pairs of H_NLL, H_latent, H_JEPA at
every checkpoint, teacher frozen at each checkpoint's own teacher). Validation against the six exact
eigendecompositions (`lanczos/validation_table.md`, `h4`): eigenvalues to 1e-15-1e-11 relative error, edge
subspaces recovered exactly (k = 5, 10, 20 overlaps 1.000) in 35 of 36 cases. The exception is informative:
JEPA-run iteration 5000, H_JEPA negative edge - only ~43 negative eigenvalues exist there and the 20th lies in a
near-null cluster of >3,000 directions; Lanczos does not resolve it (k = 20 overlap 0.80, worst Ritz vector 15% inside
the exact 40-edge space).

- Spectral edges (`h1`): the most negative eigenvalue shrinks from ~-2e-3 to ~-1e-4 after ~1000 in both runs.
- Cancellation (`h2`): latent curvature along the 20 most negative H_NLL directions is 0.4 x |lambda_NLL| at
  initialisation, crosses exact cancellation at ~100 and is 5-30 x |lambda_NLL| after 500; under H_JEPA 95-100% of
  these directions are positive from 250 on. With the NLL run's (untrained-on) teacher the same holds until ~3000,
  then partly breaks down (25-65% lifted).
- Continuity (`h3`; Hungarian matching on |overlap|, sign alignment, near-degenerate groups compared as subspaces):
  edge eigenspaces are stable before 250, rotate strongly during 250-1000 (consecutive top-20 / negative-20
  overlaps 0.15-0.4), and restabilise after ~2000; overlap with the final eigenspaces only builds after 1000. The
  geometry met during the divergence is transient.
- Divergence vs negative curvature (`h6`): the JEPA-NLL divergence PCs lie 59-93% inside the persistent
  iteration-250 exact negative subspace (1,165 dims; chance 0.19), but only 1-17% inside the current 20 most
  negative directions (chance 0.003). The divergence follows the broad early negative-curvature region, not the
  sharpest current negative directions.
- Curvature along the PCs (`pca/p7`, exact HVPs at all 56 checkpoints): observation-NLL curvature along every joint
  and divergence PC is negative (~-1e-4) until 250-500 and positive afterwards; latent curvature is always positive
  (~1e-4), so the JEPA objective is convex along these directions from ~100-200, the NLL objective only from ~500.
- PCs in exact Hessian classes (`pca/p8`): at 250, joint PC1/PC2 hold 0.65/0.84 and divergence PC1 0.92-0.93 of their
  norm in the negative subspace (chance 0.18-0.19); at 500, 0.28-0.69 (chance 0.06); at 5000 the PCs sit below chance
  in the near-null subspace (0.15-0.36 vs 0.43-0.50) and mostly in weak-positive directions. PCs barely touch the
  10 stiffest directions at any checkpoint.

## 3. Teacher guidance on the joint plane

Moving minima: in-plane minima of the latent KL and of NLL + latent for every checkpoint's target, found on the grid
and refined continuously on the plane (L-BFGS-B, exact gradients; refined-minus-grid 1-4 PC units, none at the
boundary except where marked). Two kinds of evolving target: the EMA teacher, and the student's own smoothed posterior
("self-smoothing", no EMA).

- The EMA-teacher and self-smoothing minima trace nearly identical paths in both runs (`g4`); the gradients of the two
  latent objectives have cosine ~1 except during 250-500, where they decorrelate (cosine ~0; `g6`). The moving basin
  therefore comes mainly from smoothing (the target uses future observations, the student's latent is a causal
  filter); the EMA lag matters only during the divergence window. The NLL run's diagnostic teacher shows the same
  structure.
- Early (up to ~75 for the latent alone, ~250 for NLL + latent) the in-plane minimum lies ahead of the projected
  student along the shared path (cos(minimum - student, next step) ~ +1; `g5`), sits in better-model territory
  (purity 0.48 vs 0.33, open-loop h = 4 accuracy 0.30 vs 0.03, held-out NLL 0.7 vs 1.8 bits; `metrics/m4`), and the
  frozen teacher's loss falls as the student moves (`g7`).
- From ~250 to ~3000 the minimum is behind the student (cosine ~ -1), and every frozen teacher's latent loss rises
  as the student moves on (`g7`): the student leaves the old target. Consecutive teachers' gradients have cosine
  -0.25 to -0.5 at 250-500: the target moves fastest there.
- Late, the JEPA-run minimum converges on that run's endpoint; on the plane its quality metrics equal the student's
  from ~1000 (`m4`). The teacher then reinforces where the student already is.
- Full space (`g6`): cos(gradient of the evolving latent, gradient of the oracle latent) ~ +0.2, becoming negative
  (-0.15 to -0.3) in the JEPA run after 1000; cos with the final JEPA teacher's latent gradient ~0.1-0.2 until near
  the end.

## 4. Ground truth

Physical states: the level-23 cardinal-distance training stream has a paired cartesian-sensor stream (same seed,
actions and collisions; verified bitwise), whose observations are the agent's cell. Each symbol has exactly as many
clones as cells (1,1,6,1,3,1,6,3,18 = 40): a bijection exists up to within-symbol permutation; no redundancy or
cardinality mismatch. The true model (empirical transitions of the deterministic environment, all 160 cell-action
rows observed) has NLL 2e-4 nats and identifies the cell from the first transition, so full-state oracle supervision
and the best achievable causal posterior coincide here (all three oracle floors are 0).

Mapping sensitivity (`metrics/m5`, Hungarian matching of a reference student's smoothed posterior):

| mapping from | matched mass | clone purity | pairs within 1% regret | refined minimum, NLL + oracle (PC1, PC2) |
|---|---|---|---|---|
| NLL @250 | 0.28 | 0.27 | 86% | (-19, -19) |
| JEPA @250 | 0.28 | 0.28 | 81% | (-24, -19) |
| NLL @5000 | 0.65 | 0.69 | 36% | (-15, -9) |
| JEPA @5000 | 0.75 | 0.75 | 11% | (2, -31) |

At 250 the mapping is essentially unidentified; the two 250 mappings agree on 85% of clones, the two final ones on
60%. Every mapping puts the oracle basin in the central region between the paths, never at either endpoint (JEPA end
~(88, -63)), so the oracle-vs-JEPA displacement is robust in direction, not in exact position (up to ~25 units).
Oracle loss at the actual checkpoints is lowest at 250-500 under three of four mappings and rises to 2.9-4.8 nats
by 5000; only the JEPA@5000 mapping shows the JEPA run improving to the end (partly circular). A fixed-mapping oracle
mostly measures agreement with one labelling and penalises confident assignments that differ from it; its central
basin plausibly reflects hedged models. It is not used as the quality criterion below.

## 5. Model-quality landscapes (established evaluators)

Every grid point is exported and evaluated exactly as the mechanism study evaluates a checkpoint (`rc.snapshot_dc`
row + `deep_cscg_dynamics_eval.evaluate_case`, same held-out and calibration walks); edge precision / recall are read
from the same canonical evaluation object as edge F1. Re-evaluating the 56 actual checkpoints reproduces the stored
evaluations exactly (max difference 0 for every metric). 15 x 15 coarse grid + 13 x 13 extension (lower right) + 9 x 9
(upper-right corner) + all projections.

- Most quality metrics peak in one region just beyond the JEPA run's late path (`m1`, `m6`): state recovery 0.78
  at (100, -40), open-loop position accuracy 0.72 (h = 1) / 0.68 (h = 4) at (90-100, -40...-60), canonical action TV
  0.21 at (116, -26); purity 0.735 and held-out NLL 0.091 bits peak at (50, -40), on the JEPA path at 1000-2500. The
  JEPA endpoint lies inside this plateau; the NLL endpoint does not. Position information, soft TV and non-self TV
  keep improving to the far lower-right window edge.
- Edge precision / F1 disagree with everything else: they rise into the far upper-right corner (F1 0.46 at (185, 140)
  vs 0.05-0.11 on the paths), where other metrics are mediocre - consistent with an over-sharpened, sparse T.
- Timeline at actual checkpoints (`m2`): open-loop h = 1 and row accuracy and the TV metrics start improving at
  ~100-150; purity, position information and node recall at ~250. The divergence window 150-500 is when model
  quality takes off; the runs separate in quality afterwards (by 1000: purity 0.73 vs 0.62, position information 0.59
  vs 0.46, action TV 0.22 vs 0.33, open-loop accuracy ~0.68 vs ~0.57). JEPA keeps improving to ~2000 and is flat
  thereafter, with no reversal after passing the fixed-mapping oracle basin. Projections overstate quality during
  150-1000.

## 6. Interpretation and limits

The evidence supports a two-stage picture rather than a single mechanism. Early (< ~250), smoothing-based targets -
whether from the EMA teacher, the student's own smoothed posterior, or the NLL run's untrained-on teacher - define a
basin ahead of the student in better-model territory: a continuation-like effect that is a property of smoothing vs
filtering, not of the EMA. During the divergence (250-1000) the teacher lags: the student moves away from each frozen
target while the latent curvature lifts the NLL negative directions the trajectory is crossing; the EMA lag matters
only here. Late, the teacher reinforces the student's existing representation. Relative to ground truth, the JEPA run
ends in the region the permutation-invariant metrics favour, but on this plane the teacher basin is not ahead of the
student in quality after ~300, and the fixed-mapping oracle cannot adjudicate.

Not resolved: (i) all minima and surfaces are in-plane and the students are 10-55 units off-plane; (ii) temporal
precedence of the basin does not establish causation, and no intervention (e.g. switching the target to
self-smoothing or freezing it) was run here; (iii) Lanczos cannot resolve the near-null cluster (>3,000 directions at
5000) or the deep negative edge next to it, so whether JEPA's late flatness is a degenerate manifold or many tiny
curvatures needs the exact Hessians; (iv) one seed; (v) the coarse metric grid (~18-20 PC units per cell) cannot
resolve narrow features, and the edge metrics' corner optimum lies outside the sampled region.

Exact Hessians would add most at the divergence window (250-1000, where edge eigenspaces rotate fastest and only
250/500 are exact) and at late checkpoints of the JEPA run (near-null structure).
