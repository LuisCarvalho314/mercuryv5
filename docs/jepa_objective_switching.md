# JEPA ↔ NLL objective switching (offline, level 23, 40-clone monolith)

## Setup

- **Starting point and budget.** Every condition starts from the iteration-5,000 NLL or JEPA checkpoint of the
  mechanism study and runs 5,000 further full-sequence Adam iterations (lr 0.01). Optimisation is offline, in JAX
  float64, over seeds 0–2. The total budget is 10,000 iterations everywhere.
- **Conditions.** There are ten, each run on all three seeds:
  - NLL→NLL and JEPA→JEPA (continuations);
  - NLL→JEPA with the teacher initialised from the saved diagnostic EMA teacher, or copied from the NLL student;
  - JEPA→NLL, keeping the diagnostic EMA teacher.
  Each comes in two versions: Adam state retained (the moments and step count from the checkpoint) or reset.
- **Evaluation.** Held-out metrics use the standard evaluation walks (seed 10000) and calibration walks
  (seed 20000), with the filtering readout, at 25 checkpoints from 0 to 5,000 iterations after the switch.
- **Results.** Results live in `results/diagnostics/jepa_objective_switching_l23/`: `report.md` (all tables) and
  `fig1`–`fig8`. Code: `scripts/run_objective_switching.py`, `scripts/jax_jepa_mechanism.py` (resume, Adam reset,
  teacher initialisation) and `scripts/analysis/objective_switching_report.py`.
- **Readouts.** The smoothed and Viterbi readouts were evaluated at the sparse checkpoints (0, 100, 500, 1,000, 2,500, 5,000) for students and EMA teachers; all 1,440 jobs completed without failures. They do not change the ordering of the conditions:
  - Smoothing lowers physical TV by about 0.01–0.03 and raises localisation by about 0.06–0.09 for every condition.
  - Physical TV at +5,000, filtering / smoothed / Viterbi: NLL→NLL 0.355 / 0.356 / 0.352; NLL→JEPA (EMA, Adam reset) 0.319 / 0.310 / 0.304; JEPA→JEPA 0.232 / 0.219 / 0.223; JEPA→NLL (Adam reset) 0.224 / 0.207 / 0.214.
  - Teachers match their students to within 0.006 everywhere.

## Validation (measured)

- **Continuation reproduces the original run exactly.** Continuing from the iteration-4,750 checkpoint for 250
  iterations, with saved W, teacher and Adam state, reproduces the original iteration-5,000 checkpoint **bitwise**. W,
  the teacher, Adam μ, Adam ν and the Adam step count all match exactly, for NLL→NLL and JEPA→JEPA.
- **Continuation without switching is therefore uninterrupted optimisation.** This includes the optimiser and teacher
  states.
- **Evaluation coverage.** All 1,020 snapshots were exported, and all 2,040 filtering evaluation jobs completed
  without failures.

## Results: means over 3 seeds, 5,000 iterations after the switch (measured)

| condition | held-out NLL (bits) | physical TV | no-self TV | localisation | purity | open-loop h=8 | effective clones |
|---|---|---|---|---|---|---|---|
| *NLL checkpoint at the switch* | *0.134* | *0.407* | *0.443* | *0.594* | *0.576* | *0.485* | *29.1* |
| NLL→NLL | 0.120 | 0.355 | 0.385 | 0.613 | 0.596 | 0.511 | 29.2 |
| NLL→NLL, Adam reset | 0.132 | 0.342 | 0.368 | 0.613 | 0.603 | 0.510 | 32.5 |
| NLL→JEPA, EMA teacher | 0.128 | 0.334 | 0.368 | 0.632 | 0.635 | 0.548 | 32.0 |
| NLL→JEPA, EMA teacher, Adam reset | 0.141 | 0.319 | 0.352 | 0.641 | 0.642 | 0.557 | 33.8 |
| NLL→JEPA, student teacher | 0.127 | 0.326 | 0.364 | 0.633 | 0.635 | 0.550 | 32.2 |
| NLL→JEPA, student teacher, Adam reset | 0.145 | 0.314 | 0.350 | 0.642 | 0.643 | 0.557 | 33.8 |
| *JEPA checkpoint at the switch* | *0.105* | *0.251* | *0.274* | *0.692* | *0.690* | *0.609* | *36.1* |
| JEPA→JEPA | 0.112 | 0.232 | 0.251 | 0.698 | 0.697 | 0.616 | 36.2 |
| JEPA→JEPA, Adam reset | 0.122 | 0.239 | 0.257 | 0.699 | 0.693 | 0.613 | 36.3 |
| JEPA→NLL | 0.100 | 0.248 | 0.270 | 0.685 | 0.685 | 0.612 | 36.2 |
| JEPA→NLL, Adam reset | **0.099** | **0.224** | **0.244** | 0.693 | 0.691 | **0.620** | 36.5 |

Per-seed values are in `report.md`. Two seed-level facts matter:

- **The physical-TV advantage of NLL→JEPA over NLL→NLL comes mostly from seed 1.**
  - Seed 1: 0.277 vs 0.357.
  - Seed 0: identical, 0.288 vs 0.288.
  - Seed 2: NLL→JEPA with Adam retained is *worse*, 0.437 vs 0.420.
- **The purity and localisation gains of NLL→JEPA are consistent across all three seeds.**
  - Purity: +0.056, +0.038 and +0.022.
  - Localisation: +0.035, +0.010 and +0.013.

**Clone occupancy, NLL start.** Inactive clones are those with training-sequence occupancy below 0.1/N.

- At the switch there are 3, 8 and 9 inactive clones on seeds 0, 1 and 2. Their total mass is below 1e-3.
- After 5,000 iterations, 0–2 of them pass the 0.5/N reactivation threshold in every NLL-start condition.
- Their combined mass rises to 0.001–0.03 under NLL→JEPA with Adam retained, and to 0.015–0.08 with Adam reset. It
  also rises to **0.006–0.09 under NLL→NLL with Adam reset**, against ≤ 0.007 for plain NLL→NLL.
- Effective clones rise by about 3 under NLL→JEPA, and by about 3.3 under NLL→NLL with Adam reset.
- Redistribution among already-active clones (TV between occupancy profiles) is 0.08–0.12 under NLL→JEPA, against
  0.02–0.13 under NLL continuation.

**Gradients.**

- After switching to JEPA, the NLL and latent gradients become exactly opposed. Their cosine goes from −0.23 at the
  switch to −1.000 by iteration 5,000, with a norm ratio of 1.00: the same stationary trade-off as the original JEPA
  solution.
- After JEPA→NLL, the NLL gradient vanishes again (3.8e-6, or 1.4e-6 with Adam reset). The latent KL against the kept
  EMA teacher rises from 0.131 to 0.157–0.159.

**Displacement.**

- NLL→JEPA moves the parameters 94 logit units from the switch point (168 with Adam reset), against 56 for NLL→NLL.
- At 5,000 iterations it is 76 units from the matched NLL continuation, with mean row TV 0.15 between their transition
  matrices.
- JEPA→NLL stays close to JEPA→JEPA: row TV 0.05, or 0.07 with Adam reset.

**Teacher initialisation.**

- Starting the NLL→JEPA teacher from the diagnostic EMA teacher or from the NLL student makes almost no difference to
  any metric. TV differs by ≤ 0.008, and the other metrics by ≤ 0.004.
- At iteration 5,000 the diagnostic teacher and the student are nearly identical (TV 0.401 vs 0.407 at the switch), so
  this manipulation was weak.

## Answers to the research questions

**1. Is NLL clone collapse recoverable by switching to JEPA? Only partially. The collapse is mostly path-dependent
over this budget.**
- NLL→JEPA closes 0.07–0.09 of the 0.156 physical-TV gap to the JEPA solution, and 0.06–0.07 of the 0.114 purity gap.
- But NLL→NLL closes 0.05–0.07 of the TV gap on its own. The part attributable to the objective is about 0.02 TV, and
  it rests on one seed. For purity it is about 0.04, consistent across seeds.
- No NLL-start condition gets near the JEPA solution's structure. The best final TV is 0.314, against 0.232 for
  JEPA→JEPA.
- Held-out NLL never improves beyond NLL→NLL; it is worse with Adam reset (0.141–0.145).

**2. Does the latent objective discover new structure from a collapsed start? Modestly, and in a specific way.**
- Continued latent supervision consistently improves within-class purity, localisation and open-loop prediction
  beyond NLL continuation (+0.04, +0.02 and +0.04).
- It improves physical TV reliably only once Adam is reset.
- **This is representation refinement, not clone reactivation.**
  - Hardly any inactive clones are reactivated: 0–2 per run.
  - The occupancy gains are matched by NLL→NLL with Adam reset.
- Increased clone use here does **not** imply better latent structure. NLL→NLL with Adam reset has the most effective
  clones among the NLL-start runs without latent supervision (32.5), with no purity gain (0.603).

**3. Does the JEPA representation need continued latent supervision to be maintained? No.**
- Under JEPA→NLL, structure is maintained: effective clones about 36.2–36.5, purity 0.685–0.691.
- With Adam reset, TV even improves, to 0.224, and so do held-out NLL (0.099, the best of all conditions) and
  open-loop accuracy.
- The JEPA solution is a good starting point for likelihood training. Continuing JEPA, by contrast, slowly *worsens*
  held-out NLL (0.105 → 0.112), while training NLL and latent KL keep falling. That pattern suggests mild overfitting
  of the joint objective.

**4. How much is an optimisation artefact? A substantial part of the late-stage changes.**
- Resetting Adam alone, with no change of objective:
  - lowers NLL training loss (0.115 → 0.093 bits, against 0.101 with Adam retained);
  - adds about 3.3 effective clones and about as much occupancy on inactive clones as switching to JEPA;
  - lowers TV (0.355 → 0.342).
- This agrees with the Hessian analysis. The final NLL solution is a non-stationary plateau with negative curvature,
  and the retained Adam second moments damp exploration of it.
- **Clone-count gains must therefore be compared against the Adam-reset control, not plain continuation.**

**5. Does the vanishing NLL gradient indicate a local minimum? No.**
- Both NLL continuations keep improving NLL, and the exact Hessian at the NLL solution (seed 0) has negative curvature
  with 41% of the Adam update along it. See `docs/jepa_hessian_landscape_initial.md`.

## Interpretation categories (interpretation, not measurement)

| category | verdict |
|---|---|
| recoverable collapse | weakly / partially: about 0.02 TV (one seed) and about 0.04 purity beyond NLL continuation in 5,000 iterations |
| path-dependent collapse | **supported**: the JEPA structure is not reached from the collapsed NLL solution by switching objectives |
| representation discovery | limited: purity, localisation and open-loop gains without reactivation |
| representation maintenance | **supported, and the latent loss is not needed**: NLL training preserves (and with Adam reset improves) the JEPA structure |
| optimisation artefact | **supported for the clone-count and part of the TV changes**: matched by the Adam-reset control |

## Implications

- **For the loss-landscape study.** The decisive divergence occurs early, before about 500 iterations, not at the
  final checkpoints. The next exact Hessians should be at iterations 250 and 500, and possibly 100. Final-checkpoint
  Hessians cannot explain the difference: both solutions are locally structure-flat.
- **For the EMA ablation.** EMA vs copied-student teacher initialisation is indistinguishable at the switch, because
  the EMA teacher has converged onto the student by iteration 5,000. A meaningful EMA ablation has to act early, for
  example with a frozen or delayed teacher during the first 500 iterations.
- **For the variational free-energy reading.** JEPA→NLL with Adam reset gives the best held-out likelihood. JEPA
  continuation lowers its training objective while held-out likelihood worsens. Together these suggest the latent term
  acts mainly as a trajectory-shaping regulariser early in training, not as a better final objective.

Uncertainties: three seeds; one switch point (5,000); one learning rate; the TV effect of NLL→JEPA is seed-dependent.
