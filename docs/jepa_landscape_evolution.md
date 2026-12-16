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

## 7. Ground-truth dynamics by transition projection (replaces the fixed-mapping oracle as the primary reference)

Code `scripts/jax_landscape_projection.py`, figures `figures/projection/` (q1-q7, `validation.md`). Each evaluated model
is projected into the 40 physical cells with the existing protocols, alignment recomputed for every parameter vector:
canonical (hard test-walk alignment, action-specific weights, unmatched mass and empty rows penalised - the primary
objective), held-out hard, and soft (calibration P(cell | latent), posterior source weights). Occupancy-weighted
action-conditioned TV against the cell dynamics; purity, concentration, coverage and open-loop accuracy retained.

**Validation.** The JAX re-expression reproduces the established evaluator on all 595 evaluated points (56 checkpoints,
56 projections, 475 grid points, 8 validation points): canonical and soft TV, non-self TV and unmatched mass to
<= 9e-16; held-out hard TV identical except at the exactly-tied true-model points. The true model (complete 160/160
state-action coverage) gives canonical TV 3.9e-9 (proportional to the logit smoothing, exactly 0 in the established
evaluator) under every relabelling. It does **not** give zero soft TV: 0.0302 at the truth, independent of labelling -
the soft projection weights rows by filtering posteriors, so it also scores state-identification ambiguity at the
start of each walk (and held-out hard TV is 0.014-0.024). Within-observation clone permutations leave soft TV
unchanged to 1e-16; canonical / held-out TV and purity change by up to 1.2e-3 / 0.5% because argmax ties at
ambiguous steps are broken by clone index - the only labelling dependence left, and three orders of magnitude below
the effects studied.

**Landscapes (q1, 61 x 61 over a box twice the earlier grid).** All projected TVs share one broad basin on the
lower-right side of the plane; the JEPA path ends inside it and the NLL path above it. Best sampled in-plane canonical
TV 0.213 at (120, -21) vs JEPA endpoint actual 0.212 / projected 0.234, NLL endpoint 0.330 / 0.392. Soft TV has a flat
trough running off the sampled box: continuous minimisation (full derivative) stops at 0.3891 anywhere along
(308-346, -77) (three starts, gradient 1e-5), against 0.418 at the JEPA endpoint and 0.030 at the truth. The in-plane
optima are far from the actual optimum (0 canonical TV at the true model, off-plane; its in-plane location is
undefined because it depends on the clone labelling). Soft - canonical is 0.1-0.3 almost everywhere past the fork.

**Checkpoints (q2, actual, independent of the PCA).** Canonical TV starts falling at ~150; the runs separate at
250-500 (0.844 vs 0.863 at 250, 0.705 vs 0.741 at 500) and JEPA reaches 0.38 at 1000 vs 0.55, plateauing at 0.21-0.23
from 2000; NLL keeps creeping (0.33 at 5000). Projections overstate the improvement during 150-1000 (by up to 0.3).

**Teacher minima vs the ground-truth optimum (q3).** Exact canonical TV at the in-plane minimum of the evolving
teacher's JEPA objective vs at the projected student (same plane): 0.71 vs 0.95 at 100, 0.66 vs 0.74 at 250 - ahead -;
0.48 vs 0.41 at 500, 0.38 vs 0.33 at 750, 0.29 vs 0.24 at 1000 - behind -; equal from 2000 (0.22). The same pattern
holds for soft TV and in the NLL run's diagnostic teacher. Distances to the in-plane canonical optimum shrink from 176
to ~60 PC units for the JEPA-run minima, but always trail the projected student after ~250. The teacher landscape
anticipates better dynamics only before ~250.

**Gradients (q4, full space).** cos(-grad soft TV, -grad NLL) is 0.88 at initialisation and stays 0.8 until 500: early,
the observation likelihood is the objective most aligned with the true dynamics. The latent term with the evolving
teacher is orthogonal before 250 (|cos| < 0.03) and peaks at +0.38 at 500 in the JEPA run (vs -0.06 in the NLL run),
then decays (0.15 at 1000, -0.05 to +0.2 later); the student's own smoothed posterior aligns better (0.74 at 500, 0.63
at 1000, 0.2-0.44 later). Under the canonical (frozen alignment, exact a.e.) objective the latent alignment never
exceeds +0.1 in the JEPA run. The actual Adam updates descend all ground-truth objectives until ~2000; late updates
are of mixed sign. Full vs frozen-alignment soft gradients coincide before 250 (cos 0.99) and diverge afterwards
(cos 0.4-0.8, frozen norm 30-60% of full): once the posterior sharpens, the dependence of the alignment on the
parameters is a large part of the ground-truth gradient.

**Curvature (q5, q7).** Across 17 fixed directions (PCs, Lanczos edges, gradients, updates), the rank correlation of
soft-TV curvature with NLL curvature is 0.95 before 10 and decays; with the evolving latent it is -0.75 early, becomes
positive after ~500 in the JEPA run (0.3-0.7, NLL ~0 late) but stays negative in the NLL run. H_soft (Lanczos, 120
steps, residual < 1e-17) has curvature magnitudes ~1e-3 at both ends; its top-10 subspace overlaps the H_NLL top-20
(0.4-0.95) and, late, the H_latent / H_JEPA top-20 (0.7-0.8 at 5000), its negative edge overlaps the H_NLL negative
and H_latent top edges (0.3-0.6; random 0.003).

**Aggregation (q6).** Because the true dynamics are deterministic, one-step TV is linear in the projected row, so
per-latent and aggregated TV coincide exactly (gap < 3e-16): aggregation over the latents of a cell hides nothing at one
step. Two steps: projecting the model's two-step transitions gives 2-8% lower TV than composing its one-step
projections (JEPA 0.437 vs 0.519 at 5000): latent states carry dynamical information that the cell-level projection
discards, i.e. the projection penalises latent ambiguity rather than concealing latent errors.

**Answer.** On this evidence JEPA does not progressively construct a latent loss landscape aligned with the true
dynamics. The teacher-induced landscape anticipates better dynamics only before ~250; its gradient alignment with the
ground truth peaks during the divergence (0.38) and then decays, and its curvature becomes positively rank-correlated
with the ground-truth curvature in the JEPA run only after ~500, when the student already sits near the in-plane
optimum. The JEPA run nevertheless ends at the best canonical TV sampled on the plane (0.21) and the NLL run does not,
so the benefit is in where the run ends up, not in a teacher landscape that leads it there.

## 8. Ground-truth transition NLL landscape (what the NLL would be if physical transitions were observable)

`jax_landscape_projection.py --stage gtnll`; figures `figures/projection/r1-r4`, minima/geometry `r_minima_geometry.json`.
GT NLL = occupancy-weighted -log P_hat(true next cell | cell, action) under the canonical or soft projection of the
learned model (alignment recomputed at every one of the 61 x 61 points; unmatched mass is never a valid target, so it
counts as loss; rows with no aligned clone are all-unmatched). The comparison surfaces (observation NLL on the training
sequence, latent KL and JEPA loss for teachers JEPA@100/250/500/1000/5000 and NLL@250/5000) are on the same grid.

**Validation.** True model: canonical GT NLL = 39 eps nats (3.9e-11 at eps = 1e-12), identical under relabelling -> 0;
soft GT NLL 0.0312 nats (the same filtering-ambiguity floor as soft TV).

**Zero probabilities.** Every grid point and every learned checkpoint assigns probability exactly 0 to some true
transitions under the canonical projection (occupancy mass 0.12-0.61 on the grid; 0.145 at the JEPA endpoint, 0.257 at
the NLL endpoint): hard alignment leaves cells with no aligned clone (coverage < 1), and their incoming transitions go
to unmatched. The floor-free canonical GT NLL is therefore infinite everywhere; with a floor it is dominated by
zero-mass x (-log floor) - min 4.16 / 3.18 / 2.20 / 1.22 nats for floors 1e-12 / 1e-9 / 1e-6 / 1e-3, always at
(33, -32) - so the location is floor-robust but the values mostly measure missing-state mass. The soft projection
never assigns zero probability (soft maps are dense), so soft GT NLL is finite and floor-free.

**Minima on the plane (grid; local quadratic curvature in brackets).**

| surface | minimum | location | note |
|---|---|---|---|
| observation NLL | 0.049 nats/step | (67, -48) | on the JEPA path at ~2500; very flat (4e-6, 2e-5) |
| canonical GT NLL (any floor) | 4.16 @1e-12 | (33, -32) | on the JEPA path at ~1250; sharpest (1e-4, 5e-4) |
| soft GT NLL | 0.612 | (260, -75), box edge; continuous 0.611 at (288-303, -75) | flat trough beyond the JEPA end |
| canonical TV | 0.213 | (120, -21) | beyond the JEPA end |
| latent / JEPA, JEPA teacher @250 | 0.038 / 0.607 | (-80, -16) / (-53, -5) | behind both students |
| latent / JEPA, JEPA teacher @1000 | 0.281 / 0.383 | (-7, -16) / (7, -16) | behind the JEPA student |
| latent / JEPA, JEPA teacher @5000 | 0.162 / 0.211 | (60, -59) / (60, -53) | next to the observation-NLL minimum |
| latent / JEPA, NLL teacher @5000 | 0.424 / 0.507 | (7, 53) / (7, 53) | on the NLL path |

All ground-truth surfaces share one basin, south-east of the fork, which the JEPA path enters and the NLL path never
does. Inside it the different ground-truth objectives disagree along the JEPA direction (canonical NLL at ~1250 on the
path, observation NLL at ~2500, canonical TV and soft NLL beyond the endpoint). The observation-NLL surface is almost
flat along the JEPA valley (curvature 4e-6 along its major axis) and has no barrier towards the NLL endpoint, while the
ground-truth surfaces rise steeply north of the fork (canonical GT NLL from ~4-5 to ~9-12 nats; soft from 0.6 to ~1.0)
- the NLL endpoint sits on a ground-truth plateau that the observation likelihood does not distinguish (observation NLL
0.065 vs 0.049 at the JEPA end). The final JEPA teacher's JEPA minimum lies within ~10 PC units of the observation-NLL
minimum and ~35 of the canonical GT-NLL minimum; early and mid teachers' minima lie behind the students.

**Actual vs projected checkpoints (r3).** Canonical GT NLL at 1e-12 (zero mass): JEPA 12.6 (0.42) at 250, 7.5 (0.27) at
1000, 4.4 (0.15) at 5000; NLL 11.4 (0.39) at 1000, 7.5 (0.26) at 5000. Soft GT NLL JEPA 2.30 -> 1.10 -> 0.67, NLL
-> 1.32 -> 0.95. Observation NLL barely separates the runs (0.05 vs 0.065 nats/step at 5000) while the ground-truth NLL
separates them by 0.3 (soft) to 3 (canonical) nats; projections understate canonical GT NLL in 150-1000 and the
actual JEPA student keeps improving after its projection plateaus.

## 9. Jacobians of the CSCG predictions and the competition between NLL and latent learning signals

Code: `scripts/jax_jacobian.py` (`--stage direct --run {nll,jepa}`: all 28 checkpoints per run, one linearisation
each, about 4 s per checkpoint; `--stage fisher --tag ...`: dense eigenspaces for one checkpoint). Figures:
`scripts/analysis/landscape_jacobian_phase.py` (primary, P1-P4, with GIFs) and
`scripts/analysis/landscape_jacobian_report.py` (supplementary S1-S7, time series), written to
`results/.../figures/jacobian/`.

**Primary figure: `functional_space.png` / `.gif`** (`scripts/analysis/landscape_jacobian_functional.py`).
- Both runs are plotted in one plane: training observation NLL (x, log scale) against soft-projected physical TV (y).
- At selected checkpoints, arrows show the first-order (dNLL, dTV) of one learning-rate-0.01 step along each signal:
  the NLL gradient, the latent gradient, the combined gradient and the actual Adam update.
- The gradient arrows share one scale per checkpoint, so the combined arrow is exactly the NLL arrow plus the latent
  arrow. The Adam arrow is 8-3000x longer and is drawn on its own scale.
- What it shows:
  - Early on, every signal points down-left: lower NLL and lower TV together.
  - In the JEPA run after about 2000, the NLL arrow points up-left (lower NLL, worse physics) and the latent arrow points
    down-right (better physics, higher NLL). The combined arrow vanishes, and the Adam steps wander around the
    equilibrium.
  - In the NLL run at 5000, the combined arrow (diagnostic only, never applied) points straight down: the latent signal
    would improve physics at no first-order NLL cost.

The phase-space diagrams (P1-P4) and the time series (S1-S7) below are supplementary.

**Quantities.** All are per unit direction v in gauge-reduced logits.
- Observation visibility: v'F_obs v (F_obs is the Fisher of the predictive observation distributions along the
  sequence).
- Latent visibility: v'F_alpha v (filtered posterior, which is the student side of the JEPA loss); predictive latent:
  F_pi.
- Transition change: v'F_T v (occupancy-weighted Fisher of the transition rows).
- Physical improvement: the first-order decrease of soft-projected TV.
- Curvature: H = F + R, where H is the stored Hessian Rayleigh quotient and R = H - F is the nonlinear residual.

Visibility ratios are **sensitivities**: they say how much a direction changes predictions. Whether a direction
improves the model is a separate question, measured by soft-TV improvement (P3).

**Validation.**
- JVPs match finite differences to 5e-9 (sequence) and 4e-9 (frozen-state instantaneous).
- Gradients obtained by transposing the linearisation match the objectives' autodiff to 3e-16.
- Cosines and magnitude ratios match the independent training-time diagnostics to 4e-16.
- Dense F_obs and F_pi match second-order KL expansions with ratios 0.99997-1.00000.
- F_obs <= F_pi along every direction, as the data-processing inequality requires for p = E'pi.

**Findings.**
1. **Sensitivity (P1).** Early on (before ~150) the NLL gradient and the actual updates are fully
   observation-visible and barely move the filtered latent (latent/transition ratio about 1e-3).
   - The latent gradient's effect on the predictive latent is only about 8% visible in observations, and its effect is
     mostly delayed: frozen-state visibility is about 0.2 of the sequence value.
   - Between 150 and 500 both runs' updates move up-left: the steps change latents about as much as transition rows,
     and become largely observation-invisible.
   - This is a property of the linearisation at each checkpoint, not a claim that the latent objective causes it: the
     NLL run makes the same move.
2. **Competition (P2).** In the JEPA run cos(g_NLL, g_lat) falls gradually, from about -0.2 at 1050 to -0.97 at
   2000 and -1.000 at 5000, with |g_lat|/|g_NLL| -> 1.00. The 10-iteration training log shows a smooth drift, not an
   abrupt transition.
   - **The cancellation is genuine.** |g_NLL| stays at 1.6-1.9e-3 to the end, about 40x the NLL run's final NLL
     gradient (4e-5), while |g_JEPA| / (|g_NLL| + |g_lat|) falls to 0.012.
   - So the JEPA run converges to a stationary point of the sum at which both objectives are still individually far
     from stationary.
   - The anti-alignment survives Adam preconditioning (same-state update cosine -0.98 at 4990).
   - In the NLL run the two gradients stay roughly orthogonal (|cos| < 0.45) and the ratio grows to about 270: the NLL
     run converges on its own objective.
3. **Does the latent objective counteract physically detrimental NLL updates? (P3)** Only in part, and only late.
   - From 2250 to 5000 the raw NLL gradient would *increase* soft TV (-1.9e-6 to -6.5e-6 improvement at gradient
     scale). The latent gradient offsets it almost exactly (sum 1e-9 to 3e-7).
   - Between 1250 and 2000 the roles are reversed: the NLL gradient improves TV (+1.3e-6 to +6.6e-6) and the latent
     gradient partly opposes it (-0.8e-6 to -3.1e-6).
   - In the cancellation phase the net first-order effect is zero. Soft TV does not keep improving: 0.4206 at 2250,
     0.4185 at 5000. Held-out NLL rises slightly, from 0.088 to 0.095 bits/step. Canonical TV improves only from
     0.239 to 0.212.
   - The JEPA run's physical advantage over the NLL run (soft TV 0.43 vs 0.56 at 2000) was gained mainly between 500
     and 1500, before cancellation set in.
   - The supported reading: late JEPA training sits at an equilibrium. At that equilibrium the latent term prevents a
     local NLL-driven drift away from the true dynamics, but it does not drive further physical improvement.
   - Caveats: these are first-order statements about raw gradients; Adam's applied update is not the sum of separately
     preconditioned parts; soft TV is one physical metric.
   - In the NLL run the latent gradient, used only as a diagnostic, would improve TV by about 2e-5 per unit learning
     rate late in training, about 1000x the NLL gradient's effect there.
4. **Curvature (P4).**
   - Along the most negative H_NLL eigendirections the residual R_obs outweighs F_obs throughout. The negative curvature
     is nonlinear-residual curvature, as it must be, since F >= 0.
   - The actual steps lie close to the zero-total-curvature line on both the observation and the latent side, which
     means the optimiser moves along directions of nearly cancelling Fisher and residual curvature.
   - The latent-side residual changes sign along the latent gradient around 500-2000, so total curvature there exceeds
     the Fisher term.
5. **Dense eigenspaces, JEPA at 500** (`jacobian/jepa_seed=0_it=500/summary.json`; 30 min; the residual R matches an
   independent HVP to 1e-15).
   - **The insensitivity is not trivial degeneracy:** no transition row is unvisited, no visited entry is saturated,
     and the transition Fisher has full rank.
   - **Ranks:**
     - observation Fisher: 2325 of 6240 eigenvalues above 1e-8 of the maximum (effective rank 121);
     - same Fisher with the filter state frozen (instantaneous): 1280;
     - filtered-latent Fisher: 1990;
     - predictive-latent Fisher: full rank.
   - Propagating the filter therefore adds about 1000 observation-visible directions beyond the instantaneous ones.
   - **Observation-invisible but latent-visible directions exist in quantity.** 4658 whitened directions have
     observation visibility below 1e-3 per unit transition change. Of these:
     - 1247 have latent visibility above 1e-3;
     - 319 above 0.1;
     - 29 above 1.
   - These directions are what latent prediction can access and observation prediction cannot, at this checkpoint.
   - The most hidden direction barely moves the physical dynamics: soft-TV derivative 4e-6, against 5e-3 along the NLL
     gradient. Hidden does not mean physically relevant.
   - **Negative curvature:**
     - H_NLL has 370 negative eigenvalues.
     - Across its 20 most negative eigendirections the residual dominates: R_obs = -3.1e-4 against F_obs = 3.4e-5.
     - These directions are observation-weak but latent-visible (F_alpha = 1.2e-3), so the NLL saddle directions lie
       where latent prediction has leverage.
     - The null space of F_obs overlaps the weak-|lambda| subspace of H_NLL at 0.91, against 0.63 by chance: enriched,
       but not identical.
   - **The remaining five dense checkpoints have not been run.** The directional analysis already covers every
     checkpoint qualitatively. Additional value would come only from tracking how the number of hidden but
     latent-visible directions evolves; JEPA 5000 and NLL 500 would be the informative pair, at about 30 min each.

**Not claimed.**
- None of the regime changes seen in the phase diagrams has been shown to be a bifurcation. They are trajectories of
  local linearisations at checkpoints spaced 10-500 iterations apart.
- The star in P2, the line x + y = 0 in P3 and the line H = 0 in P4 are theoretical loci, not attractors inferred from
  the data.
- Larger latent visibility is not evidence of better representations: the NLL run reaches similar visibility with
  worse physical TV.
