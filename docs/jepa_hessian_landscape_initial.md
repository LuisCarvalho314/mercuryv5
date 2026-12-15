# JEPA vs NLL: exact Hessians and Hessian-informed landscapes at the final checkpoints (initial analysis)

Scope: level 23, 40-clone monolith, offline full-sequence objectives (N = 5,000), JAX CPU float64, **seed 0, iteration
5,000 only** (the NLL-trained and JEPA-trained checkpoints of the mechanism study). Other checkpoints and seeds are
deliberately not yet analysed.

Results: `results/diagnostics/jepa_landscape_l23/` (Hessians `hessians/<tag>/`, eigendecompositions, projections,
slices and planes `hessian_landscapes/<tag>/`, figures `figures/`, full numeric tables `hessian_report_data.md`).
Code: `scripts/jax_hessian.py` (exact Hessians, validation), `scripts/jax_landscape.py` (eigen-analysis, slices,
planes), `scripts/run_hessian_landscape.py` (structural metrics on coarse grids),
`scripts/analysis/hessian_landscape_report.py` (figures, tables).

## Setup

- **Parameters.** The model has 4 × 40 × 40 = 6,400 transition logits, one softmax per (action, source clone) row.
  - There are no structural zeros: softmax keeps every entry positive.
  - There is no learnable initial distribution: the first belief is uniform over the clones of x₀.
  - Emissions are deterministic and fixed.
  - Each of the 160 rows has an exact additive gauge (adding a constant to the row changes nothing), so there are
    **6,240 independent parameters**.
- **Objectives.** These are the objectives actually used to update the student:
  - L_NLL = mean −log P(x_{t+1} | x_{≤t}).
  - L_lat = mean within-class KL(q ‖ p̃), where the targets q are the smoothed posteriors of a **frozen** teacher,
    never differentiated through.
  - L_JEPA = L_NLL + L_lat.
  - Teachers: the NLL checkpoint's diagnostic EMA teacher, and the JEPA checkpoint's training EMA teacher.
- **Hessians.**
  - H_NLL and H_lat are computed independently as dense 6,400 × 6,400 matrices. They are assembled column by column
    from exact forward-over-reverse Hessian-vector products; no approximation is used.
  - H_JEPA = H_NLL + H_lat.
  - All spectra are taken in **gauge-reduced logit coordinates**: H_red = QᵀHQ, where Q is an orthonormal (Helmert)
    basis of the complement of the 160 gauge directions. All eigendecompositions are complete.
  - The NLL Hessian at the NLL checkpoint was also computed in probability-simplex tangent coordinates.
- **Cost** (single thread):
  - About 350–420 s per dense Hessian at idle load. It reached about 25 min under heavy contention.
  - Peak memory 0.8–2.5 GB per Hessian computation, 330 MB on disk.
  - About 51 s per 6,240-dimensional eigendecomposition.
  - About 0.05–0.15 s per landscape point for the JAX metrics. About 2.5 s per point for the PyTorch structural
    evaluators with 3 workers.

## Validated mathematical properties

Full training sequence, NLL checkpoint, seed 0 (`validation_nll_seed=0_it=5000.json`):

| check | result |
|---|---|
| Hessian symmetry (relative Frobenius) | 4.2e-16 (NLL), 4.3e-16 (latent) |
| Independent H_JEPA vs H_NLL + H_lat | **0.0** (bitwise); 6e-17 on a truncated-sequence test |
| Dense H·v vs autodiff Hessian-vector product, 5 random directions | ≤ 2.3e-15 |
| Central finite differences of gradients, ε = 1e-3 … 1e-6 | 2e-10 … 1.4e-7 (truncation / rounding as expected) |
| Gauge: ‖H·1_row‖ / ‖H‖, gradient · 1_row | 2e-16; 6e-14 |
| Simplex ↔ logit identity H_w = MᵀH_TM + B(g) | 2.7e-15 |
| Same identity **without** the gradient-dependent term B(g) | 4.8e-3 (the term is needed even at this late checkpoint) |
| Gradient chain rule g_w = Mᵀg_T | 5e-13 |
| Column-chunk size 32 vs 16 | max abs difference 4e-19 |
| Eigen-residuals of all decompositions | ≤ 8e-16 |

In logit space H_NLL has exactly 160 eigenvalues below 1e-13 of its largest (|λ| about 1e-19). There is then a gap up to 4e-12 (NLL checkpoint) or 1.6e-13 (JEPA checkpoint), so these zeros are exactly the gauge. H_lat has 812 (NLL checkpoint) and 860 (JEPA checkpoint) eigenvalues below that threshold, at about 1e-27. Beyond the gauge, the latent objective is therefore exactly flat along further directions. These are presumably transitions it never sees within an emission class, such as rows of source clones that carry no target mass.

## Empirical findings

### 1. Spectra (gauge-reduced, 6,240 eigenvalues; fig1)

| | NLL checkpoint | JEPA checkpoint |
|---|---|---|
| H_NLL λmax / λmin | 6.7e-3 / −1.2e-5 | 3.3e-3 / −9.8e-5 |
| H_NLL +/0/− at 1e-6·λmax | 3,527 / 2,651 / 62 | 3,071 / 3,126 / 43 |
| H_NLL eigenvalues > 1e-6 (absolute) | 118 | 61 |
| H_lat λmax / λmin | 3.2e-2 / −8.5e-4 | 2.6e-2 / −2.1e-4 |
| **H_JEPA λmin** | **−7.1e-4** | **−1.7e-6** |
| H_JEPA negative eigenvalues at 1e-6 / 1e-4 of λmax | 46 / 6 | 11 / **0** |
| effective spectral rank (NLL, latent, JEPA) | 17.2, 18.1, 18.3 | 18.6, 19.5, 22.3 |

- Both solutions sit in extremely degenerate regions. About 20 directions carry nearly all of the curvature, and the
  median |λ| is roughly 1e-6 of λmax.
- The near-zero counts depend strongly on the threshold. Tables for five relative and five absolute thresholds are
  in `hessian_report_data.md`.
- No conclusion below depends on a single threshold.

### 2. Gradients and the Adam update in the H_NLL eigenbasis (fig2)

| | NLL checkpoint | JEPA checkpoint |
|---|---|---|
| ‖g_NLL‖, ‖g_lat‖ | 4.2e-5, 1.15e-2 (ratio 272) | 1.58e-3, 1.58e-3 (ratio 1.00) |
| cos(g_NLL, g_lat) | −0.008 | **−0.9997** |
| g_lat energy: dominant / weak / near-null / negative (1e-6) | **0.961** / 0.039 / **0.000** / 0.000 | 0.939 / 0.049 / 0.000 / 0.012 |
| g_NLL energy | 0.005 / 0.946 / 0.000 / 0.049 | 0.938 / 0.049 / 0.000 / 0.013 |
| Adam update energy in negative directions; Rayleigh quotient | **0.41; −3.8e-7** | 0.16; +1.0e-5 |
| R_flat = ‖V_flatᵀ g_lat‖² / ‖g_lat‖², thresholds 1e-8 … 1e-4 | 0.000 … 0.000 | 0.000 … 0.000 |
| Aligned NLL→JEPA displacement, near-null share at 1e-6 / 1e-4 | 0.38 / 0.87 | 0.41 / 0.92 |

### 3. Latent curvature expressed in the NLL eigenbasis (fig3)

- **Near-null subspaces are shared.** At the 1e-6 threshold the near-null subspace of H_NLL lies almost entirely
  inside those of H_lat and H_JEPA: overlap 0.987–0.991 at both checkpoints, and ≥ 0.99 at 1e-8 and 1e-4.
- **The latent Hessian adds essentially nothing inside the NLL near-null subspace.** Its restriction there has
  Frobenius norm of about 1e-6 of its total, and its coupling to the rest of the space is similarly small. This holds
  at both checkpoints and at every threshold up to 1e-4. At the loosest (1e-3) threshold it is about 0.5% at the NLL
  checkpoint.
- **In the NLL eigenbasis the latent Hessian is nearly diagonal.** The diagonal carries 92% of its squared Frobenius
  norm at the NLL checkpoint and 82% at the JEPA checkpoint.
- **The latent curvature is concentrated on the stiff NLL directions.** This is visible in the band-wise diagonal
  (fig3).
- **Leading eigenspaces overlap much less at the JEPA checkpoint.** NLL–latent top-10 overlap is 0.83 at the NLL
  checkpoint and 0.45 at JEPA; the random baseline is 0.0016. At the JEPA solution the two objectives disagree about
  which directions are stiff.

### 4. Clones (fig4)

- **Inactive clones** (occupancy below 0.1/N): 3, 26 and 30 at the NLL checkpoint, and 30 only at the JEPA
  checkpoint.
- At the NLL checkpoint, incoming and outgoing gradient norms for these clones are about 1e-6 for both objectives,
  and their diagonal and block curvatures are about 1e-5 or smaller. Both objectives are insensitive to them, and the
  latent objective is no more sensitive than NLL.
- Inactive clones are over-represented in the negative directions (16% of their squared-norm mass) and the near-null
  directions (12%), against a uniform baseline of 7.5%. They are absent from the dominant directions (0%).

### 5. Landscapes along Hessian eigen-directions (fig5 slices, fig6 planes)

- **Directions used.** Only Hessian eigenvectors of H_NLL, H_lat and H_JEPA (top, most negative, near-null with the
  largest latent projection, representative near-null, weak positive), plus the latent gradient projected into the
  NLL near-null subspace.
- **Slices.** α runs from 1e-3 to 60 logit units in both directions. The planes use 21 × 21 grids for the losses and
  11 × 11 for the structural metrics, at radii 1 and 10.
- **Fixed targets.** The latent loss is always evaluated against the frozen own-teacher targets. Alternative targets
  (own student, the other run's teacher native and aligned) are stored in the grids.

**At the NLL checkpoint**

- **Near-null directions are flat for both objectives and for structure.**
  - Moving 30 logit units along the NLL near-null eigenvectors changes training NLL by 1e-6 to 1e-11.
  - Whole transition rows flip there (max row TV up to 1), but they are rows of almost-never-visited states.
  - The best latent decrease is about 8e-5, against a latent value of 0.141.
  - Effective clones stay at 32.0 and active clones at 37.
  - Physical TV changes by at most 3e-3 (0.3298 → 0.3324), and purity and localisation are unchanged.
- **Real latent improvement is found only in stiff directions, and costs observation likelihood.** Along the most
  negative eigenvector of H_lat (or H_JEPA), latent decreases by up to 3e-3 while training NLL rises by 7e-3 and
  held-out NLL from 0.114 to 0.129 bits. Purity changes by at most 0.002 and clone counts not at all.
- **No local direction improves structure for free.**
  - Within 1% of the centre's held-out NLL, the best physical TV on any plane is 0.329, against 0.330 at the centre.
  - The lowest TV on any plane is 0.308, and it costs +0.064 bits of held-out NLL and +0.18 latent. So it is not even
  latent-favoured.

**At the JEPA checkpoint**

- **The point is a near-local minimum of the combined objective.**
  - Along every eigen-direction the best decrease in L_JEPA is ≤ 2.3e-5. That occurs along the single weak negative
    JEPA direction (λ = −1.7e-6) at α ≈ 3. Elsewhere it is ≤ 4e-7.
  - Along the most negative eigenvector of H_NLL, NLL itself decreases (−6e-5 at |α| = 1). But the latent curvature
    there is +7.2e-4, so L_JEPA increases.
  - Along the stiff directions the NLL and latent slopes are equal and opposite.
- **Structure is again locally flat.** Physical TV stays at 0.212 within 1% of the centre's held-out NLL.
- **Near-null steps change held-out NLL, not structure.** Large near-null steps lower held-out NLL from 0.0954 to
  0.092 bits while training NLL rises by about 1e-4. These directions rewrite rows the training sequence barely visits
  but the held-out walks use.

**Validity of the quadratic model**

- Along dominant directions, the second-order Taylor prediction of the loss change is within 10% up to |α| ≈ 0.4–0.8
  logit units, which corresponds to a max row TV of about 0.25–0.35.
- For NLL along the negative directions of H_lat and H_JEPA at the NLL checkpoint, it holds only to |α| ≈ 0.04.
- Along near-null directions the quadratic model holds over a wider range, until saturated rows flip.

## Answers to the questions (supported / not supported, at this checkpoint pair only)

1. **Is the NLL solution a local minimum?**
   - No; it is a non-stationary, nearly flat region with small negative curvature.
   - The gradient is 4.2e-5 and λmin = −1.2e-5, and 41% of the Adam update lies along negative curvature with a
     negative Rayleigh quotient.
   - The objective-switching runs corroborate this: training NLL keeps decreasing, by 0.0916 → 0.0752 bits with
     Adam reset, seed 0.
   - It is not softmax-saturated in the stiff directions. The saturated rows make up the shared near-null space.
2. **Does the latent gradient act where NLL is weakly constrained?** **Not at the final NLL checkpoint.** 96% of its
   energy lies in the dominant NLL directions, and R_flat ≈ 0 at every threshold. The ratio ‖g_lat‖/‖g_NLL‖ = 272
   reflects both a vanishing NLL gradient and a real latent gradient of 0.0115.
3. **Does JEPA add curvature in the NLL near-null subspace?** **No.** The near-null subspaces are shared, so the
   degeneracy is structural to both objectives. What JEPA does add is **positive latent curvature along NLL's negative
   directions**, which turns the JEPA solution into a near-minimum of L_JEPA.
4. **Do latent-descent directions reactivate clones or improve dynamics locally?** No, within the perturbation scales
   tested (up to 10–60 logit units along single eigen-directions or planes).
5. **Do improvements require an initial increase in NLL?** Locally, the only latent-improving moves of meaningful size
   increase NLL. They do not improve physical TV, purity or clone use.
6. **Is the JEPA solution better for both likelihood and structure?** Yes:
   - training NLL 0.047 vs 0.064 nats, held-out NLL 0.095 vs 0.114 bits;
   - physical TV 0.212 vs 0.330, purity 0.73 vs 0.62;
   - effective clones 37 vs 32.
   Yet its NLL curvature is *lower* (λmax 3.3e-3 vs 6.7e-3, fewer stiff directions). It is not a sharper NLL basin.
7. **Where does the NLL→JEPA displacement lie?** Mostly in directions NLL weakly constrains: 38% near-null at 1e-6
   and 87% at 1e-4 after clone alignment. The local latent gradient at the NLL checkpoint does **not** point that way,
   so the separation must have been created earlier in training.

## Supported mechanistic explanation, and alternatives

- **Supported, at this pair.**
  - The two objectives share a large degenerate valley: gauge-like saturated rows and rarely used clones.
  - The latent term does not curve that valley. It changes which point in the stiff subspace is stationary, through
    equal and opposite gradients, and it supplies curvature that cancels NLL's negative directions.
  - JEPA therefore ends at a near-convex point of its own objective, while NLL ends on a slowly descending plateau
    with a vanishing gradient.
  - The difference in solution quality is not explained by local geometry at iteration 5,000. Neither checkpoint
    offers a local structural improvement.
- **Alternative explanations still open.**
  - (a) The latent signal acts in weakly constrained directions **during the collapse window**, iterations 250–500,
    and its imprint at 5,000 is only the displacement found in finding 7.
  - (b) The difference arises from the **coupled student–teacher dynamics**, which a frozen-teacher Hessian does not
    describe.
  - (c) Part of the NLL plateau is an **optimiser artefact**: the switching study shows Adam reset alone improves NLL
    and clone use.
- **Remaining uncertainties.**
  - Seed 0 only.
  - One checkpoint per objective.
  - Single-direction and planar probes cannot rule out curved low-loss paths.
  - The NLL–JEPA linear interpolation and the teacher-swap landscapes have not been evaluated yet.
  - The PyTorch structural metrics were evaluated on 4 planes per checkpoint at radius 10.

## Recommended next Hessians (greatest expected value)

1. **The NLL and JEPA checkpoints at iterations 250 and 500 (seed 0).** This is the collapse window; it tests
   explanation (a) directly through R_flat, the latent gradient's share in low-occupancy directions, and inactive-clone
   participation.
2. **Iteration 100,** where the two trajectories are still similar, as a baseline.
3. Seeds 1–2 at iteration 5,000, only if the seed-0 pattern holds through items 1–2.
4. Teacher-swap Hessians at a fixed student: the NLL student with the JEPA teacher and vice versa. Running eigen-analysis
   with alternative frozen targets is cheap and separates student geometry from target effects.
