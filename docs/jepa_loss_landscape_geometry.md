# Geometry of the JEPA / NLL loss landscapes in Hessian space (seed 0; iterations 250, 500, 5,000)

This report covers only the offline level-23 mechanism-study checkpoints: N = 5,000, full-sequence Adam lr 0.01, 40
clones, 6,400 transition logits. It uses the exact NLL and latent Hessians that had already been computed, at iterations
250, 500 and 5,000 of both runs. No Hessian was recomputed.

**Directions and coordinates**

- Every direction is either a Hessian eigenvector or the projection of a vector onto a Hessian eigenspace. No PCA or
  random directions are used.
- Coordinates are gauge-reduced, with 6,240 free directions. The basis is identical at every checkpoint, so subspaces
  can be compared across checkpoints.

**How the latent term is evaluated**

- The latent term is always evaluated against frozen teacher posteriors: the anchor checkpoint's own teacher for
  surfaces, and each checkpoint's own teacher for the gradient arrows.
- At NLL checkpoints, the "latent" term uses the EMA teacher that was saved as a diagnostic. The NLL run never trained
  on it.

The aim is intuition about the shape of the landscape. Where the evidence does not support a claim about JEPA, the
report says so.

Code:

- `scripts/jax_landscape_geometry.py`: subspaces, overlaps, weak planes, trajectory planes and the multi-scale atlas
  grids.
- `scripts/analysis/landscape_geometry_report.py`: figures `g1`–`g8`.
- `scripts/analysis/landscape_atlas.py`: contour, local-geometry, 3-D and cross-section atlas.

Outputs are under `results/diagnostics/jepa_landscape_l23/`:

- `figures/geometry/`, with the data tables in `geometry_data.md`;
- `figures/atlas/`, with the composition tables in `atlas_data.md`;
- `figures/it=250/` and `figures/it=500/`: spectra, slices and the radius-1/10 planes.

## How to read the atlas

**Planes.** Each atlas plane passes through a checkpoint (★) and is spanned by two Hessian-derived unit directions:

| plane | v1 | v2 |
|---|---|---|
| `atlas_saddle` | stiffest H_NLL eigenvector | most negative H_NLL eigenvector |
| `atlas_jepa_saddle` | stiffest H_JEPA eigenvector | most negative H_JEPA eigenvector |
| `atlas_stiff_weak5` | stiffest H_NLL eigenvector | the bottom-5 % \|λ_NLL\| eigenvector with the largest latent-gradient component |
| `atlas_latent_weak5` | latent gradient projected onto the bottom-5 % \|λ_NLL\| subspace | stiffest H_NLL eigenvector |

**Grids.** Every plane is evaluated exactly on a 31×31 grid at three radii: 0.5 (the quadratic regime), 3 (the
transition) and 15 (where softmax rows saturate). NLL, latent and JEPA are evaluated at the same parameter points.

**Contour maps** (`contours_*`)

- They share one symmetric-log colour scale.
- Blue means lower than ★ and red means higher.
- The orange dashed lines are the second-order Taylor model at ★, drawn at the same levels.
- × marks the minimum within the plane, and the dotted line traces the minimum across the stiffer axis.

**Local-geometry maps** (`geometry_*`)

- Each grid point is classified as bowl, valley, saddle, ridge, dome, plateau or slope. The classification uses the
  surface's own finite-difference 2×2 Hessian and gradient; definitions are in the script header.
- Black contours mark curvature anisotropy |κ1/κ2| = 10, 100 and 1,000.

**Other figures**

- `surface3d_*` shows the same data as 3-D surfaces, with the Taylor model as an orange wireframe.
- `profiles_*` shows cross-sections through ★ along each axis at all three radii.

## 1. Iteration 250: a sloping, high-dimensional saddle region (both runs look the same)

**Spectra** (`g1`)

- About 1,150 of 6,240 directions have negative curvature: 1,165 at the NLL checkpoint and 1,127 at the JEPA checkpoint.
- Negative curvature carries 31 % of the spectral mass.
- The spectrum is broad (effective rank about 2,500) and has no flat directions: no eigenvalue lies within 1e-6 of the
  largest.
- The two runs are still almost the same point:
  - top-50 eigenspace overlap 0.94;
  - top-10 overlap 1.00;
  - negative-subspace overlap 0.97.

**What the surface looks like** (`contours_atlas_saddle_r3`, `profiles_atlas_saddle`, `contours_atlas_latent_weak5_r15`)

- **★ is not at a critical point. It sits on the lip of a steep, curved wall.**
  - Along the stiff axis the NLL cross-section is a step: within ±0.1 logit units it falls by about 1e-3 on one side and
    rises by about 1e-3 on the other.
  - The two runs face opposite ways along the stiff axis, because the eigenvector's sign is arbitrary.
- **The negative curvature appears as the wall bending, not as a clean saddle point.** Seen along the most negative
  direction, the edge of the wall is S-shaped, and the iso-loss lines are banana-shaped.
- **At radius 15 the NLL surface is a terrace.** One half-plane is a broad, almost flat lowland; the other rises in
  saturated steps.
- **The quadratic model is accurate at radius 0.5 (median error 0.3 %) and qualitatively wrong at radius 15** (error
  70–160 %). The step and the terrace are not quadratic features.

**The latent surface is a straight trough along the most negative NLL axis**

- It is a pure valley, with the same value along the trough and rising on both sides of it.
- Its floor passes through ★ (`contours_atlas_saddle_*`, second column).
- It is exactly flat along the stiffest NLL direction: the latent slope there is 1e-21 and its curvature is 0. So the
  latent objective is blind to the direction NLL is most sensitive to, and sensitive to the direction along which NLL
  curves downward.

**JEPA is the NLL wall with the trough laid across it**

- Within ±3 logit units, 84–87 % of the JEPA surface is bowl-shaped, against 13–16 % for NLL alone.
- At radius 15, on the latent-in-weak plane, JEPA becomes a flat-bottomed, rectangular basin. Its sides come from the
  NLL terrace on one axis and the latent trough on the other.

## 2. The central geometric fact: latent curvature nearly cancels NLL's negative curvature

The latent Hessian was expressed in the NLL eigenbasis (`g3`). Along almost every negative-curvature NLL eigenvector,
the latent curvature sits on the line λ_lat ≈ −λ_NLL.

**How many negative directions are lifted** (diagonal λ_NLL + λ_lat > 0)

| checkpoint | negative directions lifted |
|---|---|
| NLL 250 | 1,017 / 1,165 |
| JEPA 250 | 964 / 1,127 |
| NLL 500 | 329 / 357 |
| JEPA 500 | 367 / 370 |
| NLL 5000 | 22 / 62 |
| JEPA 5000 | 39 / 43 |

**Where latent curvature concentrates** (`g2`, left)

- Per direction, latent curvature is 4–10 times its uniform share inside the NLL negative subspace. The exception is
  the NLL checkpoint at iteration 5,000, at 0.01 times.
- It is 0.007–0.15 times its share in the weakest 1–5 % of NLL directions at iterations 250 and 500.
- At iteration 5,000 the weak-subspace share falls to 1e-8–1e-5.
- So the latent term puts curvature where NLL curves downward, and essentially none in the directions NLL leaves flat.

This holds at the NLL checkpoints as well as the JEPA checkpoints. It is therefore a property of how the two objectives
relate, not of where the JEPA run went.

**A plausible mechanism (not proven).** With a frozen posterior target, NLL + KL(target ‖ model posterior) behaves like
EM's expected complete-data objective. NLL's own negative curvature comes largely from the posterior-uncertainty
("missing information") term, which a frozen-posterior KL adds back.

**The cancellation is close to exact, so it removes less negative curvature than the lift counts suggest.** Counting the
negative eigenvalues of H_JEPA restricted to the NLL-negative subspace (`g2`, middle):

| checkpoint | NLL-negative directions still negative in H_JEPA |
|---|---|
| NLL 250 | 823 of 1,165 (29 % removed) |
| JEPA 250 | 852 of 1,127 (24 % removed) |
| NLL 500 | 174 of 357 (51 % removed) |
| JEPA 500 | 200 of 370 (46 % removed) |
| NLL 5000 | 40 of 62 (35 % removed) |
| JEPA 5000 | 6 of 43 (86 % removed) |

Many directions are pushed to just above or just below zero. JEPA does not turn the saddle into a convex bowl in all
directions. It flattens most of the downward curvature, and seals some of it.

**The latent term is not uniformly convexifying.** Inside the weak NLL subspaces at NLL checkpoints, adding the latent
Hessian increases the number of negative directions (0 to +22; `g2`, right). At JEPA checkpoints it reduces them (0 to
−17). The latent Hessian has many small negative eigenvalues of its own, and they show up where NLL is weak.

## 3. Iteration 500: textbook saddles in NLL, sealed into bowls by the latent term

`contours_atlas_saddle_r3`, `surface3d_atlas_saddle_jepa_seed=0_it=500`.

**NLL is now a clean saddle around ★** (the NLL surfaces classify as 100 % saddle at radius 0.5)

- **JEPA run:** a classic X-shaped saddle. Two basins descend along ±neg1, and walls rise along ±top1.
- **NLL run:** a trough that descends towards −neg1, with ★ on its rim.

**The latent surface is a closed bowl.** At the NLL checkpoint its centre is offset from ★, by about 0.6 logit units
along top1.

**JEPA is a closed, elongated bowl** (100 % bowl at radius 0.5).

- At the JEPA checkpoint, ★ is the exact minimum of JEPA within the plane at every radius checked (0.5, 3, 15): Δ = 0
  at distance 0.
- At the NLL checkpoint, the JEPA bowl's minimum lies 0.6 units away, down the NLL trough.

**At larger scale the bowl is not quadratic.**

- At radius 3 the Taylor error is 18–32 %.
- At radius 15 the 3-D surfaces show flat-bottomed basins with saturated plateau rims, and NLL becomes a wide trough
  with flat floors. The quadratic wireframe overshoots by an order of magnitude.

**Spectra.** Negative directions drop to 357–370 and effective rank to about 900–1,300. The flat subspace is still
empty.

**The runs have separated.**

- Top-50 eigenspace overlap is 0.69, and top-10 overlap 0.47.
- The two checkpoints' negative subspaces still overlap by 0.72, so they still share most of the same downward-curving
  directions.

## 4. How the trajectories diverge: the two runs leave the same saddle in different directions

`g6_trajectory_planes_*`, `g7_displacement_capture`.

**Both runs leave by the same downward-curving directions.**

- From iteration 250 to 500, 72–77 % of each run's displacement lies in the negative-curvature subspace of the
  iteration-250 NLL Hessian.
- That subspace is 19 % of all directions, so a random vector would put about 19 % there.

**But they leave in different combinations of those directions.**

- The JEPA − NLL difference grows from 26–29 % negative-subspace content at iteration 250 to 82 % at 500, 88–89 % at
  1,000 and 93–94 % at 5,000. All shares are measured in the iteration-250 eigenbasis.
- The divergence is almost entirely a difference in how the iteration-250 saddle was escaped.

**The divergence does not run along NLL-flat directions.**

- Its share in the bottom-5 % |λ_NLL| subspace stays at 1–15 %. That is above the 5 % uniform share only at iterations
  100–500, while the divergence is still small.
- R_flat (the share in strictly flat NLL directions) is 0, because the flat subspace is empty at iterations 250 and 500.

**Saddle-escape plane** (bottom row of `g6_trajectory_planes_nll_seed=0_it=250`)

- Both axes lie in the iteration-250 negative subspace. One is the escape both runs share; the other is the split
  between them.
- This plane captures 28–46 % of each trajectory's displacement. The fixed eigenvector-pair planes capture 10⁻⁵–10⁻².
- Both runs travel about 80 logit units along the shared escape, then separate along the split axis: NLL to about −27,
  JEPA to about +22.
- On this plane, latent and JEPA are elongated bowls centred near ★. The JEPA trajectory moves toward the side the
  latent bowl favours.
- **Caveat.** The surface is evaluated on the plane through the anchor, and each trajectory is mostly off-plane (54–72 %
  of its displacement is outside it). The surface under a projected point is not the loss the run experienced there;
  the actual loss along each run is stored in the trajectory `.npz` files.

**Stiff–negative plane at the iteration-250 anchor.** Both runs first move down the stiff axis, then leave on opposite
sides of the most negative axis: NLL to +neg1 (about +8) and JEPA to −neg1 (about −8). This is the same picture in one
eigenpair.

**Gradients and updates** (`g4`)

- At iteration 250 the latent gradient has 60–66 % of its energy in NLL-negative directions, and the NLL gradient has
  92–93 % in stiff directions.
- About a third of the Adam update lies in NLL-negative directions (32 % in the NLL run, 36 % in the JEPA run), much
  more than the NLL gradient's 7–8 %. Adam's per-coordinate scaling already pushes NLL training along escape directions.
  The latent gradient changes which escape is taken.

## 5. Iteration 5,000: narrow valleys, hourglasses and very flat channels

**Spectra** (`g1`)

- Effective rank collapses to about 17–22.
- There are 24–25 dominant directions, a flat subspace of 2,651 (NLL run) or 3,126 (JEPA run) directions, and very few
  negative directions (62 and 43).

**NLL run** (`contours_atlas_saddle_r3`, row 5)

- NLL is a long, narrow trough along the neg1 axis, with anisotropy about 10^2.2.
- Its floor is nearly flat (the minimum within ±3 units is only 2.6e-5 below ★) and only gently tilted.
- The latent and JEPA surfaces have the same orientation, but their minimum lies about 1.4 logit units along the trough.
  ★ is not the JEPA minimum, so the latent term would pull this solution along its own NLL valley.

**JEPA run** (row 6)

- NLL is an hourglass. It is a valley along the stiff axis, pinched at ★, and falls slightly (−2.6e-5 to −2.4e-4) in
  both directions along neg1. This is a shallow saddle inside a valley.
- Latent and JEPA are round bowls with ★ at the bottom at every radius.
- JEPA is a minimum of its own objective, sitting on an NLL saddle-in-a-valley.

**Weak (bottom-1/5 %) directions** (`contours_atlas_stiff_weak5_*`, `contours_atlas_latent_weak5_*`)

- These are long, nearly flat channels: 94–100 % slope-and-valley classes, with curvature anisotropy 10^2–10^4.
- At radius 15 the JEPA surface's lowest point is within 1e-6 of ★ over 30 logit units: −1.5e-8 at the JEPA checkpoint
  and −4.5e-7 to −6.7e-7 at the NLL checkpoint, 6–7 units along the channel.
- The only appreciable descent at the NLL checkpoint is across the channel, along the stiff axis, about 0.5 units away
  (−8.3e-4). This is the latent pull visible on the saddle plane. The 1-unit spacing of the radius-15 grid misses it.
- **The latent term does not lift these channels.**
  - At iteration 5,000 its curvature there is 1e-8–1e-5 of its average share.
  - At iteration 500 it does something different: at the NLL checkpoint it tilts the channel floor. Its bowl centre is
    about 10 units along the weak-subspace latent-gradient direction, so the JEPA minimum on that plane sits about 10
    units from ★ along the channel. That is a long, nearly flat road the latent term could push along. Gradient descent
    would need many steps to travel it, given the curvature.

**Cross-checkpoint overlaps** (`g5`)

- Iteration 5,000's stiff eigenspace is almost unrelated to iteration 250's (top-10 overlap 0.00) and to the other
  run's (0.04).
- But the 43–62 negative directions remaining at iteration 5,000 lie 90–97 % inside the iteration-250 negative subspace,
  against a chance level of 0.19.
  The leftover saddles are remnants of the early ones.

## 6. Non-quadratic behaviour

| radius | median relative Taylor error (exact vs second-order model at ★) |
|---|---|
| 0.5 | 0.1–7 % |
| 3 | 2–46 % |
| 15 | 50–1,150 % |

The departures have recognisable forms:

- **Steps and terraces** at iteration 250, from rows switching which transition they favour.
- **Saturation plateaus** at large radius. A softmax row cannot become more than one-hot, so loss far from ★ levels off
  instead of growing quadratically.
- **Bent walls and banana-shaped iso-lines** where negative curvature meets steep slopes.
- **Cubic asymmetry along the negative axes.** The geometry maps show "bowl" on one side of ★ and "saddle" on the other,
  e.g. iteration 250, JEPA surface.

The quadratic picture is useful within about 0.5 logit units, about one or two Adam steps at the start of training. It
misleads about the shape of basins, which are flat-bottomed and walled, not paraboloids.

## 7. What the evidence supports

**Complementary directions: yes, but not flat ones.**

- The latent gradient and curvature live in NLL's downward-curving directions. They are depleted in NLL-weak directions
  and absent from NLL-flat ones.
- The latent loss is blind to the stiffest NLL direction at iteration 250.

**Changed curvature: yes, specifically.**

- Latent curvature nearly cancels NLL negative curvature, eigenvector by eigenvector.
- The net effect is partial: 24–51 % of negative directions are removed early and 86 % at the JEPA solution.
- It also adds some negative curvature in NLL-weak directions at NLL checkpoints.

**Saddle escape: both runs escape; JEPA chooses a different exit.**

- The divergence is about 90 % within the iteration-250 escape subspace.
- The evidence does not show that JEPA escapes faster or that NLL fails to escape. Both runs move most of their
  displacement through those directions.

**Geometrically different regions: yes.**

- At iteration 5,000 the stiff eigenspaces barely overlap (0.04 for the top-10).
- The NLL solution sits in a gently tilted narrow valley. The JEPA solution sits on an NLL hourglass that is
  simultaneously a minimum of its own objective.

**Does JEPA improve the landscape?** That is not established. It changes the landscape's shape: seals saddles, narrows
the set of exits, and tilts some flat channels. But the NLL objective landscape is not better at the JEPA solution; it
is an NLL saddle. The structural advantage of the JEPA solution comes from where it ends up, not from NLL being better
conditioned there.

## Caveats

- One seed and three checkpoints. The divergence window (iterations 100–500) is bracketed, not resolved.
- Planes are two-dimensional slices of a 6,240-dimensional space.
  - Only the saddle-escape plane captures a substantial share of the trajectories (28–46 %).
  - Eigenpair planes capture 10⁻⁵–10⁻² of the motion and must not be read as the paths the optimiser took.
- The local-geometry classification is relative to each panel's own curvature scale (τ = 2 % of the 95th percentile).
  It describes shape, not absolute magnitude. Compare magnitudes with the shared colour scale on the contour maps.
- The near-cancellation identity is an observation from these Hessians. The EM / missing-information explanation is a
  hypothesis that has not been derived here.
