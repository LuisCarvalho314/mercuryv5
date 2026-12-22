# Long-context self-distillation for online CSCG

* **Author:** L.Carvalho; mathematical investigation prepared with Codex
* **Date:** 2026-11-21
* **Status:** EGM brainstorm with an implemented research prototype and training evidence. Both objectives and the likelihood-weight control have been tested. The local-iteration extension below distinguishes five coupled E/M iterations from the earlier four-EM-plus-one-auxiliary schedule. No Goldfish review or production integration has been performed. Later implementation/results sections supersede the initial proposal where they differ.
* **Current primary reporting:** [canonical transition similarity, action-conditioned edge F1, purity, and recall](results/diagnostics/cscg_distillation_coupled5_v1/canonical_metrics/results.md). The earlier raw-TV tables are retained as historical error summaries; the canonical reporting section below is the current presentation.
* **Latest experiment:** [ground-truth clone allocation versus fixed allocation](results/diagnostics/cscg_distillation_coupled5_ground_truth_v1/canonical_metrics/results.md), using the same five coupled iterations and canonical metrics.
* **Latest replication:** [ten-seed ground-truth allocation experiment](results/diagnostics/cscg_distillation_coupled5_ground_truth_10seed_v1/canonical_metrics/results.md), with seeds 0–9 and 100 completed model runs.

## Overview

Test whether retrospective clone supervision improves transition recovery within the first 2,000 observations, compared with using the same context directly in online EM. The proposed teacher receives no separate optimisation: its transition tensor is an exponential moving average (EMA) of the student's tensor.

The main uncertainty is not whether future evidence can disambiguate clones. It is whether distilling that evidence improves on long-window EM, which already uses it. A second uncertainty is what the student predicts: an observation-conditioned filtered clone distribution and a prediction made before seeing that observation have different objectives and different update equations.

**Initial recommendation:** begin with next-clone predictive KL, before conditioning on the destination observation, with historical student beliefs held fixed. This preserves the clone-marginal objective and admits an EM-like mixture update. The user subsequently requested both predictive and filtered-posterior objectives plus a likelihood-weight control; all three are now implemented. Teacher clone-pair count transfer remains a possible separate ablation rather than the implemented marginal objective.

This is a probabilistic analogue of latent predictive self-distillation. It is not an implementation of I-JEPA's image architecture or evidence that its empirical benefits transfer to CSCGs. The connection is prediction of latent targets using a delayed target model; see [Assran et al. (2023)](https://arxiv.org/abs/2301.08243).

## Source and repository findings

[George et al. (2021), Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC8062558/#Sec16) give forward–backward inference and expected-count transition updates. Their adaptive online variant discounts previous expected counts and incorporates each new batch. Their action-augmented model represents a joint next-state/action distribution. The derivations below extend that mechanism to detached teacher targets; they are proposed mathematics, not results reported in the paper.

The checked-out implementation makes several experimental details consequential:

- `external/naturecomm_cscg/chmm_actions.py::CHMM.update_T` normalises `T[action, source, destination]` over destinations only. It therefore implements an **action-conditioned** transition model. Use that convention for all three experimental arms; changing to the paper's joint model would add another intervention.
- `src/mercury_runs/algorithms/cscg/train.py::run_cscg_online_em` calls forward inference with `model.Pi_x` for every batch. Prepending one previous observation does not carry its filtered clone belief. The proposed experiment needs a common carried-belief inference path in every arm.
- `iter_cscg_training_batches` counts fresh rows in `batch_size`; with `include_prev=True`, a batch of 40 fresh observations can contain 41 observations. Define the teacher window as **40 actual observations and 39 transitions**, independently of this existing option.
- Persisted `action[t]` produces persisted `observation[t]`. The transition from row `t` to row `t+1` uses persisted `action[t+1]`. Reuse `align_post_step_actions_to_cscg` and never shift actions twice.
- The current runner has a cumulative-count special case for `online_lambda=1`; otherwise it uses discounted counts. Count scale interacts with the additive pseudocount.
- The canonical evaluator already computes action TV, conditional no-self-loop TV, purity, and edge metrics. Its no-self-loop metric removes the physical self-target after projection, renormalises remaining probability, retains unmatched-target mass, and excludes ground-truth rows with no possible move. Preserve those definitions.
- Existing work and an unrelated `concepts_brief.md` are present in the workspace. This investigation uses its own file and does not modify them.

## Mathematical formulation

### 1. Model and time conventions

Let `x_t` be the observation at time `t`; action `a_t` causes `x_t -> x_{t+1}`. A clone `z_t` belongs to the fixed set `C(x_t)`. Write

$$ e_t(i)=\mathbf 1\{i\in C(x_t)\},\qquad T^a_{ij}=P(z_{t+1}=j\mid z_t=i,a_t=a),\qquad \sum_jT^a_{ij}=1. $$

The conditional sequence probability is

$$ P_T(x_{1:n}\mid a_{1:n-1}) =\sum_{z_{1:n}}\pi(z_1)e_1(z_1) \prod_{t=1}^{n-1}T^{a_t}_{z_tz_{t+1}}e_{t+1}(z_{t+1}). $$

All experiments retain the same clone IDs, allocation, initial tensor, prior, and transition support. Clone identities are not independently matched between student and teacher: the teacher inherits the student's coordinate system through EMA. No clone creation, deletion, permutation, temperature sharpening, or auxiliary predictor is needed initially.

For the paper's joint convention, replace `T^a_ij` by `U_i,a,j` and normalise each source over both actions and destinations. The resulting filtering equations also use the observed action as evidence about the source. This is a distinct model, not an interchangeable normalisation.

### 2. Student filtering and short-window expected counts

At arrival `t`, use the student tensor before that arrival's update, denoted `T^-`. Carry the previous filtered belief `f_{t-1}` forward:

$$ p^-_t(j)=\sum_i f_{t-1}(i)T^{-\,a_{t-1}}_{ij},\qquad c_t=\sum_j e_t(j)p^-_t(j),\qquad f_t(j)=\frac{e_t(j)p^-_t(j)}{c_t}. $$

Initialise `f_1(i) proportional to pi_i e_1(i)` and reset only at actual episode boundaries. The observation loss is `-log c_t`, or `-log_2 c_t` when reporting bits per symbol.

The minimum learning window contains one transition, not a memoryless state estimate:

$$ \xi^{\mathrm{fast}}_{t-1}(i,j) =\frac{f_{t-1}(i)T^{-\,a_{t-1}}_{ij}e_t(j)}{c_t}. $$

This revises the source assignment using the destination observation. It does not use observations beyond `t`. Sum this pair distribution into the slice for `a_{t-1}`.

Because parameters change online, carried beliefs contain historical parameter estimates. They are exact filtering recursions for the sequence of tensors actually used, not a recomputation of the entire prefix under today's tensor. Use this convention consistently across arms and detach stored beliefs in the first implementation.

### 3. Original discounted-count update

For batch `b`, let `X_b` be its sum of smoothed pair posteriors. The count recursion and its action-conditioned extension are

$$ S_b=\lambda_b S_{b-1}+(1-\lambda_b)X_b,\qquad T^a_{ij}=\frac{S^a_{ij}+\kappa^a_{ij}} {\sum_k(S^a_{ik}+\kappa^a_{ik})}. $$

Here `kappa` is an additive pseudocount. At `lambda=1`, implement cumulative sums explicitly rather than substituting into the discounted formula. Constant rescaling of counts cancels only when the pseudocount is also rescaled or zero.

For matched observation-time forgetting, define `lambda_b=lambda_obs^m` for `m` fresh transitions. Define the scale of `X_b` as well: a sum of `m` posteriors and their average are not equivalent in the presence of pseudocounts. The proposed sliding-window implementation uses one arrival per update and **unit-mass** count contributions in every arm, avoiding a batch-size-dependent count scale.

### 4. Teacher smoothing over 40 observations

At arrival `t`, let `s=max(1,t-39)` and freeze the pre-update teacher tensor `bar T^-` while computing all targets in `x_{s:t}`. Start the forward pass from a cached teacher filtered belief `h_s` at the window's first observation; that belief already includes `x_s`. Recompute the remaining forward messages under the frozen teacher tensor:

$$ \bar\alpha_s=h_s,\qquad \bar\alpha_{u+1}(j)\propto e_{u+1}(j) \sum_i\bar\alpha_u(i)\bar T^{-\,a_u}_{ij}. $$

Maintain `h` with a separate teacher filter as observations arrive, using the teacher available before the update. This gives a historical boundary condition; recomputing a window does not magically recompute its earlier prefix. A fixed prior at every window boundary is another possible convention, but discards prefix information and must also be applied to the comparator.

The backward pass and targets are

$$ \bar\beta_t(i)=1,\qquad \bar\beta_u(i)\propto\sum_j\bar T^{-\,a_u}_{ij} e_{u+1}(j)\bar\beta_{u+1}(j), $$

$$ q_{u\mid t}(i)=\frac{\bar\alpha_u(i)\bar\beta_u(i)} {\sum_k\bar\alpha_u(k)\bar\beta_u(k)}, $$

$$ \bar\xi_{u\mid t}(i,j) \propto\bar\alpha_u(i)\bar T^{-\,a_u}_{ij} e_{u+1}(j)\bar\beta_{u+1}(j),\quad \sum_{i,j}\bar\xi_{u\mid t}(i,j)=1. $$

Only positions before the right endpoint gain future evidence. In particular, `q_{t|t}` is filtered, not retrospectively improved. The window's earliest destination `s+1` has at most 38 later observations. Normalise messages at each step and stop the gradient through every teacher quantity.

### 5. EMA update and ordering

Initialise `bar T_0=T_0`. After obtaining frozen targets and completing all student updates at arrival `t`, update only through

$$ \bar T_t=\tau\bar T_{t-1}+(1-\tau)T_t,\qquad 0\le\tau<1. $$

A convex combination of row-stochastic tensors remains row-stochastic. Do not average independent clone relabellings, apply teacher EM, or fit teacher counts. If using logits for the student, still EMA the probabilities to retain the same teacher definition.

The observation-time half-life is `log(1/2)/log(tau)` for `0<tau<1`. Parameterise it in observations, not optimiser calls. For example, a provisional half-life of 40 arrivals gives `tau=2^(-1/40) approximately 0.98282`; it is a pilot setting, not a literature-derived optimum. `tau=0` provides a teacher with no EMA delay after each update.

### 6. Predictive marginal distillation

For an earlier transition `u -> u+1`, retain its historical student source belief

$$ b_u=\operatorname{sg}(f_u^{\mathrm{historical}}),\qquad p_{u+1}^{T}(j)=\sum_i b_u(i)T^{a_u}_{ij},\qquad \mathcal L_{\mathrm{pred}}(T)=\sum_{u=s}^{t-1}w_{u,t} D_{\mathrm{KL}}\!\left(\operatorname{sg}(q_{u+1\mid t})\;\|\; p^T_{u+1}\right). $$

Use `w=1/(t-s)` in a nonempty window initially. The student predictor uses current parameters and the information available to its original prediction: `b_u` and `a_u`, without the destination observation or later observations. The teacher uses all observations through `t`.

The original numerical prediction is useful for diagnostics but cannot be optimised after its computation graph has been discarded. Recompute `p^T` from the cached, detached belief. This is delayed supervision of the same prediction problem, not backpropagation into historical parameter versions.

Teacher targets have support only on the destination observation's clones, but student predictions cover all clones. Therefore

$$ D_{\mathrm{KL}}(q\|p) =D_{\mathrm{KL}}(q\|p(\cdot\mid x_{u+1})) -\log P_T(x_{u+1}\mid b_u,a_u). $$

Predictive KL includes observation prediction as well as allocation among compatible clones. This is a substantive choice, not a cosmetic way to implement filtered-posterior supervision.

### 7. EM-like optimisation of the marginal objective

Hold `b`, `q`, and the teacher fixed. At the current student tensor `T^-`, introduce an auxiliary source responsibility

$$ r^-_u(i\mid j)=\frac{b_u(i)T^{-\,a_u}_{ij}} {\sum_k b_u(k)T^{-\,a_u}_{kj}},\qquad D^{a}_{ij}=\sum_{u:a_u=a}w_{u,t}\,q_{u+1\mid t}(j)r^-_u(i\mid j). $$

`D` has unit total mass when the replay weights sum to one. Jensen's inequality bounds the target-weighted log mixture by a complete-data objective whose `T`-dependent part is `sum D log T`. The bound touches the exact objective at `T^-`. Thus an auxiliary E-step followed by row normalisation is a valid EM-like ascent step for the **fixed-target, detached-belief predictive objective**.

More generally, for fixed transition coefficients `B>=0`, optimise

$$ J(T)=\sum_{aij}(B^a_{ij}+\kappa^a_{ij})\log T^a_{ij} -\eta\mathcal L_{\mathrm{pred}}(T). $$

Its auxiliary M-step is

$$ T^{+\,a}_{ij}=\frac{B^a_{ij}+\eta D^a_{ij}+\kappa^a_{ij}} {\sum_k(B^a_{ik}+\eta D^a_{ik}+\kappa^a_{ik})}. $$

This does **not** substitute teacher marginal probabilities directly into transition counts. Student responsibilities supply the missing source assignments. Multiple auxiliary iterations can further optimise the same frozen objective, but count each against the optimisation budget.

A practical online extension keeps a fixed unit mass per arrival:

$$ S_t=\lambda_{\rm obs}S_{t-1}+(1-\lambda_{\rm obs}) [(1-\rho)\Xi_t^{\rm fast}+\rho D_t],\qquad T_t=\operatorname{rowNorm}(S_t+\kappa),\quad 0\le\rho\le1. $$

Before a replay window exists, use only `Xi_fast` at full weight. Subsequently `D` averages all available transitions, including the newest; there is no future teacher evidence for that newest destination. A useful pilot is `rho=1/2`, with `rho=0` required to recover the shared short-window baseline exactly.

The recurrence optimises an evolving count surrogate. Its normalisation can be interpreted as a single auxiliary update with old statistics fixed. It does not imply monotonic improvement of a single full-history likelihood, a moving-teacher KL, or structural TV. Historical distillation assignments are retained as counts, just as historical EM assignments are; revisiting a target does not replace its earlier contribution.

### 8. What changes for filtered-posterior KL

If the intended student output is the filtered belief after seeing the destination observation, define

$$ g^T_{u+1}(j)=\frac{e_{u+1}(j)p^T_{u+1}(j)}{Z_u(T)},\qquad Z_u(T)=\sum_j e_{u+1}(j)p^T_{u+1}(j). $$

Then, for targets supported on that observation,

$$ D_{\mathrm{KL}}(q\|g^T) =\text{constant}-\sum_jq(j)\log p^T(j)+\log Z_u(T). $$

The extra normaliser depends on the transition parameters. A normalised `B+eta D` update generally does not optimise this objective. Neither `q(i)q(j)` nor the teacher pair posterior silently fixes this discrepancy.

There is a useful special identity: adding `-log Z_u` to filtered KL **with equal coefficients, on the same replayed transition and belief** cancels `log Z_u`, recovering predictive KL. A likelihood loss on the current observation cannot cancel conditional KL normalisers on different historical transitions.

For the literal conditional objective, use student row logits `T^a_i=softmax(W^a_i)` and automatic differentiation. Begin with detached replay beliefs and short-window likelihood plus replay KL. Full differentiation through the filter is a later experiment: it changes the credit-assignment horizon and computation, so it must not be conflated with the first test.

For checking an implementation, the unconditioned marginal loss has the logit gradient

$$ \frac{\partial\mathcal L_{\mathrm{pred}}}{\partial W^a_{ij}} =N^a_iT^a_{ij}-D^a_{ij},\qquad N^a_i=\sum_jD^a_{ij}. $$

Conditional KL adds the gradient of `sum_u w_u log Z_u`. These formulas give a finite-difference reference independent of an autodiff framework.

### 9. Pair-target alternative and the long-window null

An even simpler auxiliary objective uses teacher pair distributions directly:

$$ \mathcal L_{\mathrm{pair}}(T) =\sum_uw_{u,t}D_{\mathrm{KL}} \left(\operatorname{sg}(\bar\xi_{u\mid t}(i,j))\;\|\; b_u(i)T^{a_u}_{ij}\right). $$

Because `sum_ij b_u(i)T^a_ij=1`, this is a KL between pair distributions before destination-observation conditioning. With `b` detached and positive wherever the teacher source marginal is positive, its parameter-dependent part is simply `-sum bar xi log T`. Replace `D` above by the weighted teacher pair counts. This is **teacher-assisted expected-count learning**, not identical to the marginal objective. A KL to an observation-conditioned student pair posterior would introduce another parameter-dependent normaliser.

Pair supervision constrains source assignments as well as destinations. In contrast, marginal distillation uses teacher destination marginals but student source-given-destination responsibilities. If both use the same source forward belief and the same tensor, then

$$ q_{u+1\mid t}(j)\,r_u(i\mid j)=\xi_{u\mid t}(i,j). $$

Under matched windows, boundary beliefs, weights, and update schedule, marginal auxiliary counts then equal conventional long-window EM counts. Pair-target learning with the same model is also ordinary long-window EM. A separate predictor, delayed EMA, frozen historical beliefs, or mixing fast and slow counts can alter the dynamics; the label “self-distillation” alone does not add information or establish an advantage.

The identity is a required numerical control. `tau=0` alone is insufficient to guarantee equality when replay beliefs are historical and the conventional E-step recomputes source messages under the current tensor.

## Simplest experimental implementation

Implement an isolated Python-first pilot, using a small algorithm module under `src/mercury_runs/algorithms/cscg/` and a script under `scripts/`. Do not modify the vendored CSCG dependency, production study configuration, or metric definitions. First build only filtering, window smoothing, the marginal auxiliary count calculation, and the three update rules.

Use a sliding window of **40 observations, stride one**. This is a genuinely sliding experiment; a nonoverlapping batch experiment can be a separate cheaper comparison. All three arms see the same new observation at each arrival and take one transition normalisation per arrival:

| Arm | Count contribution before the common discount and pseudocount |
| --- | --- |
| Short-window online CSCG | One newest-transition posterior, `Xi_fast` |
| Long-window online CSCG | Mean of the 39 pair posteriors from a current-student forward–backward pass |
| Short-window + EMA distillation | `(1-rho) Xi_fast + rho D`, where `D` uses teacher marginals and student source responsibilities |

At startup average over the available transitions; after the first 40 observations each arrival uses the full window. Each window contributes unit total count mass in the long and distilled arms. This deliberately revisits past edges as a sliding-window method; log their replay multiplicity. The existing disjoint-batch online runner is an additional reference, not this controlled long-window arm.

Per-arrival order for the distilled arm:

1. Receive `x_t` with the correctly indexed action. Compute student and teacher causal filters using their respective pre-update tensors, save historical beliefs, and form `Xi_fast`.
2. Freeze the teacher, smooth the available 40-observation window from its historical boundary belief, and obtain target marginals and diagnostic pair posteriors.
3. Recompute current student predictions from saved historical student source beliefs. Compute `r` and `D` once. Do not optimise cached prediction values or backpropagate through the teacher.
4. Update discounted sufficient statistics with the unit-mass blend, then normalise the student tensor once.
5. EMA the teacher probabilities once. Keep the current carried belief as calculated before the parameter update; do not re-filter the new observation twice.
6. Save the student snapshot at a requested observation count. Log the teacher for diagnostics; the main outcome evaluates the student's transitions.

Keep the first implementation in NumPy. Gradient CSCG adds value when the conditional KL is the intended loss, when differentiating through source beliefs, or when introducing a predictor or other constraints. It is not required merely because the objective contains KL. If a gradient arm is introduced, match the objective and frozen-target setup to the EM-like arm before comparing optimisers.

### Budgets and hyperparameters

One normalisation per arrival matches optimiser call counts, not compute. Long smoothing costs roughly `O(39 M^2)` per arrival for `M` active clones per observation, versus `O(M^2)` for a single transition. Marginal distillation needs teacher smoothing plus additional source responsibilities. Dense probability EMA and tensor normalisation can cost `O(A H^2)` for `H` total clones; include those costs rather than counting only message passing.

Report two comparisons rather than calling these unequal operations equivalent:

- **Observation-matched:** all arms process the same 2,000 observations with one update per arrival. Report actual message-passing work, tensor work, updates, replay mass, and training wall time. This addresses learning per observation.
- **Compute-matched:** preregister a common work budget, calibrate costs after JIT warmup, and adjust smoothing cadence or optimisation work within that budget. Every arm still receives observations causally; changing smoothing cadence changes the algorithm and must be reported. Plot TV against cumulative work as well as observations. Do not claim identical context cadence, optimiser calls, and compute simultaneously when their costs differ.

Use the same clone allocation and initial tensor per paired seed, the same pseudocount, one common observation-time forgetting rule, and equal total effective count mass. Copy a declared existing forgetting setting for the first pilot, but record its observation-time meaning. Do not compare `lambda=0.99` per fresh transition with `lambda=0.99` per 39-transition batch and call their memory horizons matched.

Only `rho` and teacher half-life are new pilot parameters. Start with declared provisional values (`rho=0.5`, half-life 40 arrivals), then compare a small preregistered sensitivity set on separate pilot seeds. Equalise tuning effort across methods; do not select the teacher setting from the final test trajectories. Avoid sharpening or entropy penalties until collapse has actually been measured.

## Evaluation

Use existing aliased environments, first the small level-21 corridor for an implementation check and level 22 for the first less trivial comparison. Keep the exact trajectory identity and action/observation stream paired across models. Use the same fixed allocation in all three arms; capacity is not an experimental variable in this first test.

Audit what `rand_prob` means in the existing environment before interpreting it as corruption. Stochastic exploration, unobserved action execution noise, and corrupted observations are different interventions. Begin with the existing trajectory-noise condition; any added corruption must be matched and explicitly specified. Keep collision observations if that is the selected dataset protocol, rather than deleting rows and silently changing temporal adjacency.

Save student checkpoints at observations 1, 40, 100, then every 100 through 2,000, with the initial tensor saved separately at 0. A sequence of 2,000 observations has 1,999 within-episode transitions; report both quantities. Reset buffers across episodes and never create transitions across resets.

Use shared independent evaluation walks and one frozen evaluation protocol for every snapshot. Keep ground-truth states out of training and teacher construction. Evaluate unrefined student tensors: no Viterbi refinement, extra training, or delayed targets generated after the checkpoint. At observation 2,000 do not flush the buffer using any observation after 2,000.

Primary outcomes are canonical action-conditioned TV and canonical conditional no-self-loop TV. Report both macro and occupancy-weighted versions, retaining valid-row masks and unmatched-target mass. Summarise the checkpoint curve with paired area under TV-versus-observation over the declared grid; also report TV at 2,000. Lower TV and area are better. Inspect alignment changes and unmatched mass so an apparent transition improvement is not attributed solely to a changed clone-to-ground-truth assignment.

Supplementary outcomes are clone purity, edge F1 at predeclared thresholds, and held-out forward NLL in bits per symbol. Report source coverage and clone utilisation alongside purity: a pure but fragmented representation need not recover the right edges. Use a shared fixed evaluation policy and support within each environment.

Begin with three paired seeds only to test execution and failure cases. A later confirmation should use the existing 30-seed convention if available. Seed is the paired statistical unit; checkpoints and walk positions are not independent replicates. Report paired differences and uncertainty separately by environment and noise condition. The central comparison is distilled versus conventional long-window learning, not merely versus the short-window baseline.

### Diagnostics and falsification

- Measure teacher-target entropy, student clone utilisation, teacher–student transition distance, and prediction-to-target KL. Low KL alone can mean agreement on the same wrong structure.
- Compare each historical filtered belief with its teacher retrospective target and log lookahead age. Future information is measured at the target's time index, not by the buffer length alone.
- Use `rho=0` to recover the shared short-window baseline. Use a 2-observation teacher window to remove future evidence for the destination clone. This retains possible effects of EMA and historical replay.
- Use `tau=0` to test the importance of parameter delay. For the exact EM equivalence check additionally match the student source forward messages, target tensor, window, boundary, and weights.
- Compare marginal auxiliary counts with teacher pair counts. If only pair transfer helps, the result supports source-and-destination expected-count supervision rather than the stated marginal objective alone.
- If distillation beats short-window learning but not matched long-window learning, the proposed central claim is unsupported. If gains disappear under compute matching, describe an observation-efficiency result. If gains come only from the fast/slow blend, test a conventional blend of fast and long-window student counts before attributing them to EMA targets.

## Analysis, goals, and alternatives

**In scope:** mathematical specification; a minimal three-arm online pilot; fixed clones and matched trajectories; transitions learned within the first 2,000 observations; explicit work accounting; canonical structural metrics. The first implementation should establish the auxiliary-count identities before running a study.

**Out of scope:** production integration, new representation capacity, new environments, actor/policy learning, a learned projection head, learned emissions, full-history backpropagation, or claims of a convergence theorem.

The strongest counterargument is that this is a different way to feed long-window posterior information back into the same transition estimator. Conventional long-window EM already exploits exactly that future evidence. EMA may stabilise assignments, but also delays learning; clone symmetry, stale beliefs, and repeated target replay can reinforce the wrong split. There is no guaranteed symmetry breaking from EMA or KL alone. Random initial asymmetry and finite data can select clone roles, while a perfectly symmetric configuration can remain symmetric.

The proposed marginal auxiliary update preserves the literal predictive clone-distribution objective without requiring a gradient CSCG. Its limitation is that it does not directly inherit the teacher's source assignment. The pair-count alternative is easier and provides stronger transition supervision, but is closer to conventional long-window EM and must be named accordingly. The filtered-posterior alternative most literally compares retrospective and causal state beliefs, but requires keeping its conditional normaliser in the optimisation.

No alternative has been rejected by the author. These are provisional choices to resolve before implementation or formal design review.

## Key decisions and next steps

1. Resolve whether the supervised student output is before or after receiving the destination observation. Both are formalised above; the simplest predictive implementation assumes before.
2. Fix the long-window comparator's stride, belief boundary, replay weights, and meaning of equivalent budget. The proposed controlled experiment uses stride-one windows and distinguishes observation and compute matching.
3. Extend the numerical checks below to count-mass matching, action indexing, episode boundaries, and baseline recovery in the experimental implementation. These are targeted mathematical checks, not a broad test suite.
4. Implement only after those choices are settled, then run an execution pilot before committing to a 30-seed study.

The EGM brainstorm workflow has advanced to an explicitly requested research implementation. Its fresh-context review still requires a subsequent readiness confirmation; this document must not be represented as reviewed or finalised.

### Initial numerical verification

An in-memory NumPy check with four clones, two actions, and five observations passed on 2026-11-21. It compared smoothing marginals against enumeration of all latent paths, verified `q(destination) r(source|destination) = xi(source,destination)` under matched model/beliefs, checked ascent of the frozen predictive auxiliary objective, checked the predictive/conditional loss identity, and compared the analytic row-logit gradient with central finite differences. Maximum gradient error was `8.67e-11`; the auxiliary objective increased by `0.33573` in the checked random example. These initial checks validated the identities on that example. Subsequent implementation tests and training comparisons are reported below.

## Implemented research experiment and results

### Scope and code

The user resolved the objective choice by requesting both predictive KL and filtered-posterior KL, with an observation-likelihood weight-matched control. They explicitly retained this work within EGM brainstorming. The resulting code is a research prototype; existing production runners, studies, the external CSCG dependency, and metric definitions were left unchanged.

- Algorithm: [distillation.py](src/mercury_runs/algorithms/cscg/distillation.py).
- Experiment entry point: [run_cscg_distillation_experiment.py](scripts/run_cscg_distillation_experiment.py).
- Correctness tests: [test_cscg_distillation.py](tests/src/mercury_runs/test_cscg_distillation.py).

All five arms use the same `CarriedFilter`. Chunk boundaries carry the full clone belief and consume the crossing action; they neither restart inference nor repeat an observation. The fixed-parameter chunk-invariance test compares predictions, beliefs, and likelihoods across chunk sizes 1, 2, 3, 7, and 40, and checks filtering against enumerated latent paths with unequal clone allocations.

### Implemented objective and online update

The implementation uses the original discounted count recursion for the incoming learning batch. Distillation is a **current-window penalty**, not an additional accumulated archive of teacher counts. This differs from the initially proposed blend of fast and distilled running statistics. It gives both KL objectives the same explicit fixed-window target and keeps the original online sufficient statistics intact.

Let `P=lambda S_old`, `a=1-lambda`, using `P=S_old`, `a=1` in the cumulative-count special case. Every method has two local transition-parameter updates per arrival:

1. Compute current-batch expected counts `X_0` and obtain `T_0=rowNorm(P+a X_0+kappa)`.
2. Recompute current-batch expected counts `X_1` under `T_0`. Commit `S_new=P+a X_1` **once** and set `B=S_new+kappa`. The short arm uses the newest transition; the long arm uses mean pair counts from its current-student forward–backward window. Both contributions have unit total mass.

For the baselines the second update is `rowNorm(B)`. For the distillation/control arms it instead optimises the following frozen local objective from `T_0`:

$$ F(T)=-\sum_{aij}B^a_{ij}\log T^a_{ij}+w_t\mathcal L(T), \qquad w_t=\eta\sum_{aij}S^{a}_{\mathrm{new},ij}. $$

The scaling makes the declared penalty weight relative to the mass of the original online statistics. Teacher targets are computed from the pre-arrival teacher; source beliefs are historical student beliefs. Window weights are uniform. The teacher is updated by probability EMA only after the final student update.

The three penalties are:

- **Predictive:** `L=mean KL(q || b T)`. One validated auxiliary E-step supplies `D`, and the second update is `rowNorm(B+w_t D)`.
- **Posterior:** `L=mean KL(q || masked(b T)/Z)`. One analytic row-logit gradient step uses `B_row T-B+w_t posterior_gradient`. A positive per-row preconditioner and at most eight loss-only backtracking trials ensure a decrease of the frozen surrogate. It is not treated as a positive-count M-step.
- **NLL control:** `L=mean -log Z`, over the identical historical replay inputs and weights. Its auxiliary counts are the student's own observation-conditioned pair responsibilities, giving `rowNorm(B+w_t O)`. It has no clone target in its update. A teacher is computed for identical diagnostics, but those targets do not determine `O`.

The implemented gradient identity is exact:

$$ \nabla_W L_{\mathrm{predictive}} =\nabla_W L_{\mathrm{posterior}}+\nabla_W L_{\mathrm{NLL}}. $$

Thus predictive versus NLL control tests the added explicit clone-disambiguation term at equal observation-likelihood coefficient. Comparing predictive and posterior performance also changes the local optimiser, so it cannot by itself isolate which loss is preferable under an identical optimiser.

### Data and budgets

Two sets of 30 runs were completed: five methods × levels 21 and 22 × paired seeds 0, 1, and 2, first with cumulative counts (`lambda=1`) and then with discounted counts (`lambda=0.99`). Every run uses the same 2,000 observations and 1,999 transitions as its paired controls. The datasets retain collisions, use cardinal-distance sensing with range 1, and have `rand_prob=0.3`. In the environment code this parameter changes action persistence/random selection; it does not inject sensor corruption.

Each observed symbol has ten clones, yielding 30 clones in level 21 and 90 in level 22. Within a seed/environment all arms share the exact initial tensor, action order, vocabulary, allocation, pseudocount `0.002`, and forgetting factor. The teacher window is 40 actual observations, with stride one. The half-life is 40 arrivals, and the relative penalty coefficient is `eta=1`. No hyperparameter search was performed.

Every arm has 1,999 first updates and 1,999 refinements. Optimiser update budgets and observation exposure are matched. Actual compute is not identical: the posterior arm also evaluates its objective during line search. Counts of block/tensor entries and training wall time are saved. The work counts are a proxy, not measured FLOPs. The work-axis plots and `equal_consumed_work.csv` additionally compare equal consumed work, where methods have generally reached different observation counts; that comparison must not be described as simultaneously exposure matched.

Evaluation uses ten independent walks of 500 observations per environment, evaluation seed 10000, shared by every model and checkpoint. Causal carried-filter argmax decoding is recorded in the protocol identity. Structural metrics use the unchanged canonical v5 projection, valid support, and explicit unmatched sink. Each configuration saves 660 student checkpoints/evaluation records, including initial state, observation 40, and every 100 observations through 2,000. No teacher targets after observation 2,000 are used.

### Cumulative-count results

Values are means over three paired seeds at observation 2,000. Lower TV is better. The integrated column is checkpoint-interpolated action-TV area divided by 2,000, including the initial checkpoint.

| Environment | Method | Action TV | No-self-loop TV | Integrated mean action TV |
| --- | --- | ---: | ---: | ---: |
| Level 21 | Short EM | 0.8987 | 0.9327 | 0.8994 |
| Level 21 | Long EM | 0.7725 | 0.6958 | 0.8098 |
| Level 21 | Predictive KL | 0.6225 | 0.6389 | 0.6484 |
| Level 21 | Posterior KL | 0.6931 | 0.7840 | 0.6991 |
| Level 21 | NLL control | 0.8984 | 0.9321 | 0.8987 |
| Level 22 | Short EM | 0.9276 | 0.9469 | 0.9329 |
| Level 22 | Long EM | 0.9049 | 0.9093 | 0.9190 |
| Level 22 | Predictive KL | 0.7411 | 0.7688 | 0.7619 |
| Level 22 | Posterior KL | 0.7539 | 0.7869 | 0.7703 |
| Level 22 | NLL control | 0.9273 | 0.9468 | 0.9309 |

Predictive KL beats long-window EM on final action TV in every paired seed of both environments. Its mean advantage is 0.1499 in level 21 and 0.1638 in level 22. On no-self-loop TV, it improves in all three level-22 seeds, but only one level-21 seed: the mean level-21 improvement of 0.0568 masks worse results in two seeds. Posterior KL improves level-22 no-self-loop TV in every seed, but is worse than long EM on that metric on average in level 21.

The NLL control remains close to short EM on structural TV, whereas both explicit clone objectives improve. This is initial evidence that their structural metric benefit is not explained by the extra observation-likelihood coefficient alone. It does not establish whether EMA delay, historical beliefs, or another aspect of the target mechanism is responsible.

Held-out NLL in level 21 favours long EM (0.1863 bits) over predictive KL (0.2181), despite the latter's lower mean action TV. In level 22 their NLL is nearly equal (0.2675 versus 0.2674). NLL therefore does not rank the learned structures in the same way as the requested primary metrics.

### Discounted-count sensitivity

| Environment | Method | Action TV | No-self-loop TV |
| --- | --- | ---: | ---: |
| Level 21 | Short EM | 0.9594 | 0.9672 |
| Level 21 | Long EM | 0.9504 | 0.9489 |
| Level 21 | Predictive KL | 0.8913 | 0.8935 |
| Level 21 | Posterior KL | 0.8695 | 0.8792 |
| Level 21 | NLL control | 0.9542 | 0.9640 |
| Level 22 | Short EM | 0.9901 | 0.9923 |
| Level 22 | Long EM | 0.9894 | 0.9907 |
| Level 22 | Predictive KL | 0.9719 | 0.9725 |
| Level 22 | Posterior KL | 0.9623 | 0.9629 |
| Level 22 | NLL control | 0.9892 | 0.9918 |

All methods recover poorly with this discounted setting. The unchanged pseudocount is a major scale concern: unit-mass discounted contributions give total learned count mass approaching 1, while the additive pseudocount has total tensor mass 7.2 in level 21 and 64.8 in level 22. In the cumulative setting learned mass reaches 1,999. This cross-setting comparison therefore changes the relative effect of regularisation, even though pseudocount and forgetting are exactly matched **between methods within each setting**. It does not show that forgetting itself prevents convergence. Posterior KL ranks better than predictive KL here; the pilot does not identify one objective as universally preferable.

### Structural interpretation and limitations

The pilot does **not** demonstrate recovery of accurate transition structure: final TV remains high even in the better cumulative runs. Improvements also coincide with increased clone utilisation and lower unmatched-target mass. In level 22, mean macro unmatched mass drops from 0.8729 for long EM to 0.6373 for predictive KL; clone utilisation rises from 0.1333 to 0.3444. These are changes in the represented/aligned graph as well as in transition estimates. The primary TV metric properly penalises unmatched mass, but it does not separate these mechanisms.

Purity rises to 0.9629/0.9458 under predictive KL in levels 21/22, but high purity with high TV is insufficient evidence of correct edges. Edge F1 at the declared `1e-6` threshold remains low (0.3333/0.1429 for predictive KL); with a positive pseudocount this near-support threshold provides limited discrimination of edge strengths. All supplementary metrics and alignment quantities are in the saved tables/records.

Mean training times in the cumulative run are about 1.94 versus 2.56 seconds for long EM versus predictive KL in level 21, and 2.13 versus 2.79 seconds in level 22. Posterior KL takes about 5.57 and 6.54 seconds respectively. Evaluation time is excluded. These single-process pilot timings are descriptive, and the nominal work-entry proxy does not capture all differences in Python overhead or dense gradient operations.

Three seeds and two small environments support mechanism checking, not a confirmatory convergence claim. Stronger evidence would require additional paired seeds, sensitivity to the count/pseudocount scale, an EMA-delay ablation, and a projection/coverage analysis before attributing the improvements specifically to faster transition-structure recovery. These are proposed next brainstorm investigations, not completed work.

### Verification and artifacts

The focused correctness/regression command passed **56 tests**:

```sh
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider \
  tests/src/mercury_runs/test_cscg_distillation.py \
  tests/src/mercury_runs/test_cscg_action_semantics.py \
  tests/src/mercury_runs/test_canonical_evaluator.py \
  tests/src/mercury_runs/test_cscg_baseline.py -q
```

Checks cover chunk-invariant filtering, enumerated smoothing and pairs, predictive/conditional/NLL values and gradients, auxiliary ascent, posterior descent, the actual marginal local objective, original count recurrence, zero-penalty baseline recovery, teacher-only EMA, causal checkpoints, and episode resets. Existing action-semantics, canonical metric, and CSCG baseline tests pass alongside the new tests.

Artifact checks independently verified 60 completed runs, 1,320 positive row-stochastic snapshots, identical paired input/provenance and initial tensors, and 3,998 transition-parameter updates per run. Source hashes and NumPy version are recorded in each experiment's `implementation.json`. Re-running with matching configuration resumes saved comparisons; a changed implementation requires a fresh output directory.

Commands:

```sh
MPLCONFIGDIR=/private/tmp/cscg-distillation-mpl XDG_CACHE_HOME=/private/tmp/cscg-distillation-cache \
  PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  scripts/run_cscg_distillation_experiment.py

MPLCONFIGDIR=/private/tmp/cscg-distillation-mpl XDG_CACHE_HOME=/private/tmp/cscg-distillation-cache \
  PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  scripts/run_cscg_distillation_experiment.py --forgetting .99 \
  --output results/diagnostics/cscg_distillation_lambda099_v1
```

- [Cumulative-count report](results/diagnostics/cscg_distillation_v1/results.md), [learning curves](results/diagnostics/cscg_distillation_v1/learning_curves.png), [PDF](results/diagnostics/cscg_distillation_v1/learning_curves.pdf), [work curves](results/diagnostics/cscg_distillation_v1/work_curves.png).
- [Discounted-count report](results/diagnostics/cscg_distillation_lambda099_v1/results.md), [learning curves](results/diagnostics/cscg_distillation_lambda099_v1/learning_curves.png).
- Each directory also contains `learning_curves.csv`, `per_seed_summary.csv`, `paired_differences.json`, `equal_consumed_work.csv`, the exact experiment configuration, input checksums, snapshots, diagnostics, shared held-out walks, and canonical evaluation records.

## Local-iteration extension: coupled E/M updates

The user first requested five local updates with four standard EM passes followed by one auxiliary update, then specified a different experiment: **five coupled E/M iterations, with the auxiliary objective in every M-step**. These schedules are distinct. The earlier four-plus-one results are retained under `results/diagnostics/cscg_distillation_updates5_v1`; they are not described as coupled EM. The coupled experiment uses its own directory, `results/diagnostics/cscg_distillation_coupled5_v1`, and the original two-update experiment remains unchanged.

### Coupled formulation

At arrival `t`, filter the new observation once and cache its causal belief. Freeze the pre-arrival sufficient statistics `S_old`, the teacher transition tensor, all teacher smoothing targets, and historical replay beliefs. For each `k=0,...,4`, compute data expected counts using the latest student tensor:

$$ X_t^{(k)}=\mathbb E_{T^{(k)}}[\text{incoming-batch transition counts}],\qquad C_t^{(k)}=\lambda S_{\mathrm{old}}+(1-\lambda)X_t^{(k)},\qquad B_t^{(k)}=C_t^{(k)}+\kappa. $$

For `lambda=1`, retain the original cumulative special case `C_t^(k)=S_old+X_t^(k)`. Short and auxiliary arms use the newest transition for `X`; long EM uses the mean pair posterior from the current 40-observation stride-one window. Every contribution has unit total mass. The same carried boundary is used throughout an arrival's local iterations.

The M-step objective is

$$ F_k(T)=-\sum_{aij}B_{t,aij}^{(k)}\log T^a_{ij} +\beta_t\mathcal L_{\mathrm{aux}}(T),\qquad \beta_t=\eta\sum_{aij}C_{t,aij}^{(k)}. $$

The existing relative auxiliary weight `eta=1` is preserved. Because the data contribution has unit mass, its scale is fixed within an arrival, up to floating-point rounding; it is not multiplied by five. Only optimisation iterations are repeated. Teacher targets do not change between those iterations.

- **Short/long EM:** minimise the standard complete-data objective by row normalisation.
- **Predictive KL:** recompute `r_k(source|destination)` under `T^(k)`, form `D_k=q(destination) r_k(source|destination)`, and set `T^(k+1)=rowNorm(B_k+beta_t D_k)`.
- **Posterior KL:** recompute the analytical combined-objective gradient under `T^(k)`, including the observation-conditioning normaliser, and take one preconditioned row-logit step with bounded backtracking on `F_k`.
- **NLL control:** recompute observation-conditioned student pair counts `O_k` under `T^(k)` and set `T^(k+1)=rowNorm(B_k+beta_t O_k)`.

The predictive/NLL steps minimise an EM-like tangent surrogate. The posterior step provides descent on the combined fixed-count objective. These are **generalized M-steps**, not exact solutions of the marginal auxiliary-objective argmin. This distinction is explicit: no unreported inner optimiser convergence or global optimum is assumed.

After the fifth M-step, commit `S_new=C_t^(4)` once. It contains data expected counts only; it does not accumulate five copies of the incoming transition or auxiliary counts. EMA the teacher once using the final student tensor. The carried belief is not re-filtered inside the local loop.

### Configuration and preservation of the baseline

`ExperimentConfig.local_updates` and `--local-updates` select the iteration budget. `coupled_auxiliary=True` / `--coupled-auxiliary` includes the auxiliary objective in each M-step; the default preserves the historical final-update-only schedule.

The coupled runs retain levels 21/22, seeds 0–2, 2,000 observations, cumulative counts, ten clones per observed symbol, pseudocount `0.002`, 40-observation windows, teacher half-life 40 arrivals, and the existing auxiliary/gradient weights. Student initial tensors, training trajectories, clone allocations, evaluation protocol IDs, empirical ground truth, and actual held-out walk arrays are checked against the completed two-update experiment.

The CLI is:

```sh
MPLCONFIGDIR=/private/tmp/cscg-distillation-mpl XDG_CACHE_HOME=/private/tmp/cscg-distillation-cache \
  PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  scripts/run_cscg_distillation_experiment.py --local-updates 5 --coupled-auxiliary \
  --compare-to results/diagnostics/cscg_distillation_v1
```

The default output for this command is `results/diagnostics/cscg_distillation_coupled5_v1`. Historical output directories are read-only references for comparison. Their older implementation hashes intentionally prevent resuming them with a changed implementation; use a fresh output directory for a rerun. Current matching configurations can resume their own saved runs. `--report-only --output <directory> --compare-to <reference>` rebuilds tables and figures from saved evaluation rows without retraining.

### Correctness verification

The focused suite passes **83 tests**, covering the existing filter, inference, gradients, action semantics, canonical evaluator, and baseline checks plus the new schedules. In particular:

- An explicit small-chain reference verifies five coupled iterations with latest-parameter E-steps, fixed nonzero historical statistics, and an auxiliary M-step at every iteration.
- Both the fixed-count M-step objective and the actual local observed-likelihood-plus-auxiliary objective decrease in the checked examples.
- Instrumented tests verify that teacher smoothing is called once before local optimisation and that the next arrival sees exactly one EMA of the final student tensor.
- Zero auxiliary weight recovers five standard EM iterations; additional passes do not multiply committed count mass, including with forgetting and episode boundaries.
- Summary tests check integration over the actual observation grid, per-seed identities, and rejection of duplicate/incomplete checkpoint grids.

After the coupled-loop refactor, all **30 original two-update runs and 660 saved transition tensors reproduce bit-for-bit**. The record is `two_update_reproduction.json` in the coupled output directory. This reproduces numerical states, not historical timing measurements.

```sh
MPLCONFIGDIR=/private/tmp/cscg-distillation-mpl XDG_CACHE_HOME=/private/tmp/cscg-distillation-cache \
  PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider \
  tests/src/mercury_runs/test_cscg_distillation.py \
  tests/scripts/test_cscg_distillation_update_comparison.py \
  tests/src/mercury_runs/test_cscg_action_semantics.py \
  tests/src/mercury_runs/test_canonical_evaluator.py \
  tests/src/mercury_runs/test_cscg_baseline.py -q
```

### Five coupled iterations: completed results

All 30 coupled runs completed. Artifact checks verified 660 positive row-stochastic student snapshots, 9,995 E/M iterations per run, and exactly 1,999 sufficient-statistics commits. Each auxiliary arm performs 9,995 auxiliary updates and 1,999 teacher EMA updates. The conventional short/long controls match all 264 saved tensors from the preceding five-standard-EM experiment exactly. This isolates the new schedule change to the auxiliary models.

Across 1,890 saved local objective traces, the largest apparent increase was `1.82e-12`, within floating-point tolerance. Each trace compares the before/after values for the same fixed `B_k`; objectives with different `B_k` are not treated as directly comparable. The full verification record is [verification.json](results/diagnostics/cscg_distillation_coupled5_v1/verification.json).

Means over paired seeds 0–2 follow. Integrated TV is the area on the saved observation grid, including observation zero, divided by 2,000. Lower is better.

| Environment | Model | Final action TV | Integrated action TV | Final no-self-loop TV | Integrated no-self-loop TV |
| --- | --- | ---: | ---: | ---: | ---: |
| Level 21 | Short EM | 0.9104 | 0.9108 | 0.9381 | 0.9380 |
| Level 21 | Long EM | 0.8189 | 0.8346 | 0.7661 | 0.7960 |
| Level 21 | Predictive KL | 0.5556 | 0.5897 | 0.4832 | 0.5639 |
| Level 21 | Posterior KL | 0.4535 | 0.5223 | 0.4024 | 0.5287 |
| Level 21 | NLL control | 0.8984 | 0.8987 | 0.9320 | 0.9322 |
| Level 22 | Short EM | 0.9276 | 0.9329 | 0.9468 | 0.9510 |
| Level 22 | Long EM | 0.9176 | 0.9236 | 0.9257 | 0.9315 |
| Level 22 | Predictive KL | 0.6703 | 0.7135 | 0.6624 | 0.7160 |
| Level 22 | Posterior KL | 0.6483 | 0.7057 | 0.6429 | 0.7137 |
| Level 22 | NLL control | 0.9273 | 0.9309 | 0.9468 | 0.9493 |

**Predictive distillation retains its measured structural advantage over five-pass conventional long-window EM.** Final action-TV differences are `-0.2633` in level 21 and `-0.2473` in level 22; final no-self-loop differences are `-0.2829` and `-0.2633`. Integrated differences favour predictive KL as well. Every one of the six paired runs favours predictive KL on all four primary summaries, including no-self-loop TV; this contrasts with the mixed corridor result under the original two-update schedule.

Per-seed predictive-minus-long differences for the five-coupled comparison are:

| Environment | Seed | Final action TV | Integrated action TV | Final no-self-loop TV | Integrated no-self-loop TV |
| --- | ---: | ---: | ---: | ---: | ---: |
| Level 21 | 0 | -0.2325 | -0.2137 | -0.2110 | -0.1473 |
| Level 21 | 1 | -0.3123 | -0.2843 | -0.4233 | -0.3552 |
| Level 21 | 2 | -0.2450 | -0.2367 | -0.2144 | -0.1938 |
| Level 22 | 0 | -0.2119 | -0.1891 | -0.2502 | -0.2154 |
| Level 22 | 1 | -0.2603 | -0.2056 | -0.2791 | -0.2148 |
| Level 22 | 2 | -0.2698 | -0.2358 | -0.2606 | -0.2162 |

Compared with the original two-update experiment, predictive KL improves mean final action TV by `0.0669`/`0.0709` and no-self-loop TV by `0.1558`/`0.1064` in levels 21/22. Its integrated means also improve. Increasing standard long EM from two to five passes does not improve its mean structural TV: final action TV increases by `0.0464`/`0.0126`, and no-self-loop TV increases by `0.0703`/`0.0164`. Additional local optimisation is therefore not a successful remedy for conventional long EM's structural error in these runs. EM's likelihood objective does not guarantee monotonic improvement of projected structural TV.

Posterior KL benefits more from repeated coupled updates than it did from four standard EM warm-up passes and one posterior step. It now has the lowest mean final and integrated structural TV in both environments. This comparison does not isolate a loss preference independently of optimiser choice: predictive KL uses count-based majorization, whereas posterior KL uses analytical-gradient generalized M-steps.

### Purity, coverage, unmatched mass, NLL, and time

| Environment | Model | Purity | GT state coverage | Macro unmatched mass | Held-out NLL (bits) | Training seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Level 21 | Short EM | 0.8670 | 0.9167 | 0.8681 | 0.2920 | 0.21 |
| Level 21 | Long EM | 0.9263 | 0.9167 | 0.7839 | 0.1873 | 4.85 |
| Level 21 | Predictive KL | 0.9750 | 1.0000 | 0.4812 | 0.1056 | 8.61 |
| Level 21 | Posterior KL | 0.9756 | 1.0000 | 0.3566 | 0.1505 | 23.68 |
| Level 21 | NLL control | 0.8670 | 0.9167 | 0.8606 | 0.2896 | 8.56 |
| Level 22 | Short EM | 0.8382 | 0.7778 | 0.9127 | 0.2863 | 0.57 |
| Level 22 | Long EM | 0.8708 | 0.8333 | 0.8815 | 0.2723 | 5.20 |
| Level 22 | Predictive KL | 0.9502 | 1.0000 | 0.5911 | 0.1695 | 9.12 |
| Level 22 | Posterior KL | 0.9434 | 1.0000 | 0.5607 | 0.2159 | 27.46 |
| Level 22 | NLL control | 0.8382 | 0.7778 | 0.9127 | 0.2781 | 9.24 |

The NLL control's structural metrics remain close to its original two-update values, whereas both explicit clone objectives improve under coupling. Predictive KL has the lowest held-out NLL in both environments, while posterior KL has lower structural TV. The distinction between likelihood and transition-structure accuracy remains visible even after increasing the optimisation budget.

The gains coexist with lower unmatched mass and full decoded ground-truth state coverage. That is a valid improvement under the unchanged canonical metric, but does not separate transition-weight recovery from improved clone assignment/utilisation. Absolute TV and unmatched mass remain substantial; this is not evidence of a fully recovered map. Coverage means the fraction of GT states represented by at least one decoded clone, and remains separate from canonical node recall. The unmatched-mass column is macro averaged over valid state/action rows; primary TV is occupancy weighted.

Five outer iterations match the requested optimisation budget, not wall-clock compute. Coupled predictive KL takes about 1.8 times long EM's training time; posterior KL takes about 4.9–5.3 times. The two-update reference timings are historical, and the numerical reproduction check records fresh timings separately. These are descriptive measurements, not a calibrated hardware benchmark. Evaluation time is excluded from training time.

Three paired seeds per environment provide pilot evidence. The observed advantage survives increased conventional-EM iterations under these exact settings, but neither generalisation across environments/noise conditions nor an equal-compute advantage has been established. Further work should retain the alignment/coverage checks and test additional paired seeds and teacher-delay/count-scale sensitivity.

### Saved comparison artifacts

- [Coupled-five versus original-two report](results/diagnostics/cscg_distillation_coupled5_v1/comparison_2_vs_5/results.md).
- [Focused predictive-versus-long learning curves](results/diagnostics/cscg_distillation_coupled5_v1/comparison_2_vs_5/predictive_vs_long.png) and [PDF](results/diagnostics/cscg_distillation_coupled5_v1/comparison_2_vs_5/predictive_vs_long.pdf).
- [All-model learning curves](results/diagnostics/cscg_distillation_coupled5_v1/comparison_2_vs_5/learning_curves.png) and [coverage/unmatched-mass/time curves](results/diagnostics/cscg_distillation_coupled5_v1/comparison_2_vs_5/coverage_and_time.png).
- [Per-seed paired differences](results/diagnostics/cscg_distillation_coupled5_v1/comparison_2_vs_5/per_seed_paired_differences.csv), [per-seed final/integrated summaries](results/diagnostics/cscg_distillation_coupled5_v1/comparison_2_vs_5/per_seed_summary.csv), and [paired aggregate differences](results/diagnostics/cscg_distillation_coupled5_v1/comparison_2_vs_5/paired_summary.csv).
- [Coupled-five report](results/diagnostics/cscg_distillation_coupled5_v1/results.md), [verification](results/diagnostics/cscg_distillation_coupled5_v1/verification.json), and [exact two-update reproduction](results/diagnostics/cscg_distillation_coupled5_v1/two_update_reproduction.json).

The paired CSV includes every requested final/integrated metric for five-minus-two changes within each model, method-minus-long comparisons within each budget, predictive-minus-NLL comparisons, and the additional cross-budget comparison of original predictive-two against long-five. Source snapshots for the executed implementation and original two-update algorithm are preserved alongside the new results. No fresh-context Goldfish review or production integration has been performed.

## Canonical reporting, purity/recall, final-step F1, and residuals

The user supplied `results/current/action_alignment_rerun_matched_budget_lambda099_20261004` as the canonical reporting reference. Its `postprocess_evaluation_v5.py` uses the extractor in `scripts/analysis/plot_config_metric_trajectories.py`. The new offline entry point, [cscg_distillation_canonical_report.py](scripts/analysis/cscg_distillation_canonical_report.py), calls that exact extractor on the saved distillation evaluation records. It does not train models, decode new trajectories, compute new alignments, or modify the frozen records.

The primary reported quantities are:

- **Action-conditioned transition similarity:** `1 - tv_occupancy`, with canonical occupancy weights and unmatched-target mass retained.
- **No-self-loop transition similarity:** `1 - tv_non_self_loop_occupancy`, using canonical conditional movement distributions and movement-support masks.
- **Action-conditioned edge F1:** score edges as `(action, source, destination)` triples, retaining all four action labels. The reference's scalar summary is the normalized F1 area over its fixed probability-threshold grid from 0 to 0.5. Unmatched-sink edges count as false positives. Its no-self-loop version removes physical diagonal edges before counting, without reconditioning probabilities.
- **Clone purity and canonical clone recall:** the record's canonical `latent_precision` and `node_recall`/`latent_recall`. Recall is column-max cooccurrence recall. It is not the separately labelled fraction of physical GT states represented by a decoded clone.
- **NLL:** the record's held-out bits per symbol. Unmatched mass comes from the canonical projection; training time and physical-state coverage remain explicitly labelled diagnostics.

The previous F1 at `1e-6` is a single-threshold diagnostic; it is not substituted for the reference's threshold-AUC summary. The new report provides both the scalar summary and **actual action-conditioned F1-versus-threshold curves at observation 2,000**, with and without self-loops. These final-step plots are not learning-curve AUC plots. Per-seed F1 values at all 17 thresholds are saved in `final_step_f1_by_seed.csv`.

The metric definitions match the reference, but the evaluation protocols remain different: the reference uses frozen batch forward–backward decoding, 100 walks of 10,000 observations, and evaluation seed 0. This experiment retains its requested carried causal decoder, ten walks of 500 observations, and seed 10000. The selected reference protocol also uses a different policy-randomness setting. The report records both protocols and does not pool their numerical scores.

### Canonical five-coupled endpoints

Means over three paired seeds at observation 2,000; all six scores below are higher-is-better.

| Environment | Model | Purity | Canonical recall | Transition similarity | No-self similarity | Edge F1 threshold AUC | No-self edge F1 threshold AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Level 21 | Short EM | 0.8670 | 0.9109 | 0.0896 | 0.0619 | 0.0872 | 0.0396 |
| Level 21 | Long EM | 0.9263 | 0.9590 | 0.1811 | 0.2339 | 0.2596 | 0.1913 |
| Level 21 | Predictive KL | 0.9750 | 0.5531 | 0.4444 | 0.5168 | 0.5472 | 0.3809 |
| Level 21 | Posterior KL | 0.9756 | 0.5014 | 0.5465 | 0.5976 | 0.6269 | 0.4686 |
| Level 21 | NLL control | 0.8670 | 0.9109 | 0.1016 | 0.0680 | 0.1022 | 0.0409 |
| Level 22 | Short EM | 0.8382 | 0.9796 | 0.0724 | 0.0532 | 0.0669 | 0.0461 |
| Level 22 | Long EM | 0.8708 | 0.9756 | 0.0824 | 0.0743 | 0.0933 | 0.0785 |
| Level 22 | Predictive KL | 0.9502 | 0.5537 | 0.3297 | 0.3376 | 0.3946 | 0.3395 |
| Level 22 | Posterior KL | 0.9434 | 0.5363 | 0.3517 | 0.3571 | 0.4108 | 0.3453 |
| Level 22 | NLL control | 0.8382 | 0.9796 | 0.0727 | 0.0532 | 0.0659 | 0.0450 |

Under this reporting convention, predictive KL beats five-pass long EM in every paired seed on final and observation-integrated transition similarity **and** edge F1 threshold AUC, including both no-self-loop versions. Mean final predictive-minus-long action edge F1 AUC is `+0.2876` in level 21 and `+0.3013` in level 22. The corresponding no-self-loop F1 differences are `+0.1895` and `+0.2610`.

The representation tradeoff is now explicit: KL models have greater purity, similarity, and F1, but lower canonical recall than long EM. Their full physical-state coverage does not remove clone fragmentation. This limits a claim of accurate map recovery even when structural scores improve. The per-seed summaries include all final and temporal-mean canonical metrics; positive structural-score differences favour the first model. Earlier raw-TV differences use the opposite sign because TV is an error.

### Visible plots and residual diagnostics

- [Purity and canonical recall learning curves](results/diagnostics/cscg_distillation_coupled5_v1/canonical_metrics/purity_and_recall.png).
- [Final-step action-conditioned edge F1 versus threshold](results/diagnostics/cscg_distillation_coupled5_v1/canonical_metrics/final_step_action_conditioned_edge_f1.png), with self-loops included/excluded and both update budgets.
- [All-model canonical learning curves](results/diagnostics/cscg_distillation_coupled5_v1/canonical_metrics/learning_curves.png) and [focused predictive-versus-long curves](results/diagnostics/cscg_distillation_coupled5_v1/canonical_metrics/predictive_vs_long.png).
- [Five-coupled canonical residual maps, seed 0, with self-loops](results/diagnostics/cscg_distillation_coupled5_v1/canonical_metrics/residuals/canonical_residuals_budget5_seed0_with_self_loops.png) and [without self-loops](results/diagnostics/cscg_distillation_coupled5_v1/canonical_metrics/residuals/canonical_residuals_budget5_seed0_without_self_loops.png).
- [Separate N/E/S/W residual matrices, level 21](results/diagnostics/cscg_distillation_coupled5_v1/canonical_metrics/residuals/action_residuals_level21_budget5_seed0_with_self_loops.png) and [level 22](results/diagnostics/cscg_distillation_coupled5_v1/canonical_metrics/residuals/action_residuals_level22_budget5_seed0_with_self_loops.png).

Residuals use `P_model - P_GT` from the canonical projected matrices. The reference-style graph maps call the existing canonical `diagnostics_from_record` and `save_selected_figure` functions, and display evaluation-weighted action residuals. The additional heatmaps retain each of the four actions separately, include the unmatched-target column, and use one signed probability scale across models. Blue denotes missing probability and red denotes excess probability. Invalid action/source rows are masked. No-self heatmaps use the same canonical movement conditioning as the no-self similarity metric. The graph-map display threshold of `0.02` changes only visual clutter, not metrics or stored probabilities.

Reference-style maps are generated for every seed and both budgets, with and without self-loops. Per-action heatmaps are provided for seed 0 in both environments and both budgets. PDFs, JSON panel payloads, and `residuals/manifest.json` accompany the figures.

Rebuild the canonical report and figures with:

```sh
MPLCONFIGDIR=/private/tmp/cscg-distillation-mpl XDG_CACHE_HOME=/private/tmp/cscg-distillation-cache \
  PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  scripts/analysis/cscg_distillation_canonical_report.py
```

The focused suite now passes **88 tests**, adding checks for canonical similarity direction, sink penalties, threshold-AUC normalization, canonical recall versus physical-state coverage, temporal integration, and actual final-step F1 values. The reporting provenance records reference/execution protocol differences, source hashes, all 1,320 frozen evaluation-record hashes, and the exact threshold grid. Training snapshots and the numerical coupled-iteration verification remain unchanged.

## Ground-truth clone allocation experiment

The user requested another experiment using ground-truth clone allocation. The new condition assigns one clone for each physical state that emits a symbol: `[1,1,2]` in level 21 (**4 total clones**) and `[1,1,2,1,1,1,2,1,2]` in level 22 (**12 total clones**). The fixed-allocation comparison has 30 and 90 clones respectively.

Capacity is computed by enumerating the complete environment's observations, rather than counting only states visited by a particular training trajectory. All three seeds therefore receive the same oracle capacity. Only the counts are supplied to the model: no ground-truth clone identities, transition edges, or state-labelled trajectory targets are transferred. Initial transition tensors are random and shared between methods within each seed/allocation. Their dimensions necessarily differ across allocations; the same seed and initialisation distribution are retained, rather than claiming identical matrices across capacities.

The experiment completes another **30 runs**: five models × two environments × seeds 0–2. It retains 2,000 observations, five coupled E/M iterations per arrival, one statistics commit and one EMA update, cumulative counts, the existing windows, teacher half-life, auxiliary weights, pseudocount, and canonical evaluation protocol. The comparison checks identical input checksums, learning-algorithm source hash, hyperparameters, empirical GT checksums, and actual held-out walk arrays. Training implementation hashes are stored alongside both sets of results.

### Ground-truth allocation results

Canonical endpoint means over three seeds at observation 2,000 follow; all listed scores are higher-is-better. Edge F1 is the reference's normalized threshold-AUC summary; the linked final-step figures also show F1 separately at every threshold.

| Environment | Model | Transition similarity | No-self similarity | Action edge F1 | No-self action edge F1 | Purity | Canonical recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Level 21 | Short EM | 0.5936 | 0.2093 | 0.5237 | 0.1975 | 0.8188 | 1.0000 |
| Level 21 | Long EM | 0.8257 | 0.6963 | 0.7852 | 0.6301 | 0.9313 | 0.9917 |
| Level 21 | Predictive KL | 0.9491 | 0.9687 | 0.8957 | 0.7889 | 0.9726 | 0.9726 |
| Level 21 | Posterior KL | 0.9295 | 0.9424 | 0.8806 | 0.7665 | 0.9662 | 0.9662 |
| Level 21 | NLL control | 0.5928 | 0.2072 | 0.5245 | 0.1978 | 0.8188 | 1.0000 |
| Level 22 | Short EM | 0.6270 | 0.4533 | 0.4847 | 0.3628 | 0.8382 | 0.9910 |
| Level 22 | Long EM | 0.6706 | 0.5277 | 0.5553 | 0.4550 | 0.8682 | 0.9811 |
| Level 22 | Predictive KL | 0.8559 | 0.8296 | 0.8012 | 0.7673 | 0.9243 | 0.9257 |
| Level 22 | Posterior KL | 0.8525 | 0.8356 | 0.8101 | 0.7803 | 0.9423 | 0.9429 |
| Level 22 | NLL control | 0.6246 | 0.4507 | 0.4828 | 0.3607 | 0.8382 | 0.9910 |

Oracle capacity substantially improves structural scores and reduces clone fragmentation. Predictive KL's similarity rises from `0.4444` to `0.9491` in level 21 and from `0.3297` to `0.8559` in level 22. Its edge F1 rises from `0.5472`/`0.3946` to `0.8957`/`0.8012`; canonical recall rises from `0.5531`/`0.5537` to `0.9726`/`0.9257`. Purity alone does not show that improvement: level-22 predictive purity decreases from `0.9502` to `0.9243` while structure and recall improve.

The advantage over long EM is now seed-dependent in the corridor. Predictive KL has higher final similarity in two of three level-21 seeds, but lower final edge F1 in two of three. Its mean advantage is driven largely by seed 1, where long EM remains stuck; in seed 0 long EM slightly outperforms predictive KL on both final similarity and F1. In level 22, predictive KL improves final similarity, no-self similarity, and both edge F1 summaries in all three seeds.

Per-seed final predictive-minus-long differences with oracle capacity are:

| Environment | Seed | Transition similarity | No-self similarity | Action edge F1 | No-self action edge F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Level 21 | 0 | -0.0107 | -0.0043 | -0.0374 | -0.0894 |
| Level 21 | 1 | +0.3617 | +0.7716 | +0.3794 | +0.6130 |
| Level 21 | 2 | +0.0191 | +0.0499 | -0.0105 | -0.0471 |
| Level 22 | 0 | +0.2529 | +0.4147 | +0.2853 | +0.3440 |
| Level 22 | 1 | +0.2129 | +0.3529 | +0.2665 | +0.3468 |
| Level 22 | 2 | +0.0901 | +0.1382 | +0.1859 | +0.2461 |

Observation-integrated similarity also favours predictive KL in every seed of both environments. Mean temporal similarity is `0.9187` versus long EM's `0.7942` in level 21 and `0.8033` versus `0.6536` in level 22. Integrated edge F1 is `0.8739` versus `0.7503` and `0.7412` versus `0.5399`. All final and integrated per-seed differences, including the allocation intervention within each model, are in the paired CSV.

### Representation, likelihood, and runtime diagnostics

| Environment | Model | Physical-state coverage | Macro unmatched mass | Held-out NLL (bits) | Training seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| Level 21 | Short EM | 0.7500 | 0.3998 | 0.2710 | 0.14 |
| Level 21 | Long EM | 0.9167 | 0.1354 | 0.1490 | 4.28 |
| Level 21 | Predictive KL | 1.0000 | 0.0000 | 0.0674 | 7.58 |
| Level 21 | Posterior KL | 1.0000 | 0.0000 | 0.0906 | 20.64 |
| Level 21 | NLL control | 0.7500 | 0.4000 | 0.2696 | 7.61 |
| Level 22 | Short EM | 0.7778 | 0.3641 | 0.2463 | 0.15 |
| Level 22 | Long EM | 0.8333 | 0.2845 | 0.2317 | 4.44 |
| Level 22 | Predictive KL | 0.9722 | 0.0278 | 0.1262 | 7.60 |
| Level 22 | Posterior KL | 1.0000 | 0.0000 | 0.1603 | 20.81 |
| Level 22 | NLL control | 0.7778 | 0.3647 | 0.2523 | 7.92 |

The per-entry pseudocount is held at `0.002`, as requested. Reducing capacity also changes its total mass: from 7.2 to 0.128 in level 21 and from 64.8 to 1.152 in level 22. Thus this is the oracle-capacity intervention at fixed per-entry hyperparameters, not a comparison at fixed total prior mass. Oracle capacity is additional ground-truth information, and does not establish performance when capacity must be discovered online. Three paired seeds remain pilot evidence.

### Implementation, verification, and artifacts

The runner now accepts `--clone-allocation ground_truth`; `ground_truth_clone_allocation()` uses the existing `ground_truth_capacity` implementation on the full environment's state/observation map. Tests verify the expected capacity and correct behaviour under observation-vocabulary permutation. The focused suite passes **90 tests**. Artifact checks verify 30 runs, 660 positive row-stochastic snapshots with exactly 4/12 hidden states, shared initial tensors within each condition, 9,995 iterations per run, 1,999 statistics/teacher commits where applicable, and 1,890 saved auxiliary objective checks.

Run and generate the canonical allocation comparison with:

```sh
MPLCONFIGDIR=/private/tmp/cscg-distillation-mpl XDG_CACHE_HOME=/private/tmp/cscg-distillation-cache \
  PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  scripts/run_cscg_distillation_experiment.py --local-updates 5 --coupled-auxiliary \
  --clone-allocation ground_truth

MPLCONFIGDIR=/private/tmp/cscg-distillation-mpl XDG_CACHE_HOME=/private/tmp/cscg-distillation-cache \
  PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  scripts/analysis/cscg_distillation_allocation_report.py
```

- [Canonical allocation comparison report](results/diagnostics/cscg_distillation_coupled5_ground_truth_v1/canonical_metrics/results.md).
- [Learning curves](results/diagnostics/cscg_distillation_coupled5_ground_truth_v1/canonical_metrics/learning_curves.png) and [purity/recall curves](results/diagnostics/cscg_distillation_coupled5_ground_truth_v1/canonical_metrics/purity_and_recall.png).
- [Final-step action-conditioned edge F1 versus threshold](results/diagnostics/cscg_distillation_coupled5_ground_truth_v1/canonical_metrics/final_step_action_conditioned_edge_f1.png).
- [Oracle-allocation residual maps, seed 0](results/diagnostics/cscg_distillation_coupled5_ground_truth_v1/canonical_metrics/residuals/canonical_residuals_ground_truth_seed0_without_self_loops.png) and [per-action residual matrices, level 22](results/diagnostics/cscg_distillation_coupled5_ground_truth_v1/canonical_metrics/residuals/action_residuals_level22_ground_truth_seed0_with_self_loops.png).
- [Paired per-seed differences](results/diagnostics/cscg_distillation_coupled5_ground_truth_v1/canonical_metrics/per_seed_paired_differences.csv) and [verification](results/diagnostics/cscg_distillation_coupled5_ground_truth_v1/verification.json).

Both allocations' canonical metric definitions, actual held-out walks, and evaluation protocol are matched. The original fixed-allocation results remain unchanged. The new report includes 1,320 frozen comparison records, source/data hashes, final and integrated metrics, actual final-step F1 curves, and 40 residual PNG/PDF artifacts. This remains an EGM research prototype without production integration or a Goldfish review.

## Ten-seed ground-truth replication

The user requested ten seeds. The ground-truth-capacity experiment now includes seeds **0–9 in each environment**, five models, and **100 completed runs**. Seeds 0–2 were reused as independent copies after verifying matching implementation hashes and settings; their training records and all 660 checkpoint tensors remain byte-identical. The other 70 runs are new. The earlier three-seed reports are preserved.

All runs retain five coupled E/M iterations, 2,000 observations, cumulative counts, teacher half-life 40, unchanged auxiliary/pseudocount weights, stride-one observation windows, carried filtering, and the canonical evaluation protocol. Capacity remains four clones in level 21 and twelve in level 22. No new fixed-capacity seeds were run: the ten-seed report compares the five ground-truth-capacity models with one another and does not pool them with the historical three-seed fixed-capacity cohort.

### Canonical endpoints over ten paired seeds

The scores below are means at observation 2,000. All are higher-is-better. Edge F1 columns are the canonical normalized threshold-AUC summaries; actual final-step F1-versus-threshold plots are linked below.

| Environment | Model | Transition similarity | No-self similarity | Action edge F1 | No-self edge F1 | Purity | Canonical recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Level 21 | Short EM | 0.6001 | 0.2269 | 0.5382 | 0.2198 | 0.8188 | 0.9963 |
| Level 21 | Long EM | 0.7391 | 0.5223 | 0.6931 | 0.4748 | 0.9005 | 0.9911 |
| Level 21 | Predictive KL | 0.8753 | 0.8120 | 0.8352 | 0.6698 | 0.9264 | 0.9274 |
| Level 21 | Posterior KL | 0.8501 | 0.7723 | 0.8148 | 0.6454 | 0.9136 | 0.9189 |
| Level 21 | NLL control | 0.6002 | 0.2275 | 0.5412 | 0.2264 | 0.8188 | 0.9963 |
| Level 22 | Short EM | 0.6164 | 0.4354 | 0.4668 | 0.3404 | 0.8319 | 0.9959 |
| Level 22 | Long EM | 0.6725 | 0.5304 | 0.5431 | 0.4377 | 0.8576 | 0.9765 |
| Level 22 | Predictive KL | 0.8237 | 0.7803 | 0.7666 | 0.7291 | 0.9123 | 0.9183 |
| Level 22 | Posterior KL | 0.8165 | 0.7786 | 0.7658 | 0.7322 | 0.9128 | 0.9233 |
| Level 22 | NLL control | 0.6150 | 0.4339 | 0.4653 | 0.3386 | 0.8319 | 0.9959 |

Predictive KL retains a mean advantage over long EM, but the larger cohort makes its reliability limits clearer. In the corridor it wins final transition similarity in **8/10 seeds** and action edge F1 in **7/10**. In level 22 it wins both metrics, and both no-self-loop variants, in **10/10 seeds**. Its corridor mean similarity falls from the original three-seed estimate of 0.9491 to 0.8753 because the added seeds include poorer local solutions. Its level-22 mean decreases from 0.8559 to 0.8237.

The paired final differences below are KL minus long EM. Standard deviations are across the ten paired differences; wins/losses count seeds, not checkpoints.

| Environment | Model | Metric | Mean difference | Seed SD | Wins | Losses |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Level 21 | Predictive KL | Transition similarity | +0.1362 | 0.1821 | 8 | 2 |
| Level 21 | Predictive KL | No-self similarity | +0.2897 | 0.3958 | 8 | 2 |
| Level 21 | Predictive KL | Action edge F1 | +0.1421 | 0.1937 | 7 | 3 |
| Level 21 | Predictive KL | No-self edge F1 | +0.1950 | 0.3357 | 7 | 3 |
| Level 21 | Posterior KL | Transition similarity | +0.1109 | 0.1617 | 8 | 2 |
| Level 21 | Posterior KL | Action edge F1 | +0.1217 | 0.1791 | 6 | 4 |
| Level 22 | Predictive KL | Transition similarity | +0.1512 | 0.0747 | 10 | 0 |
| Level 22 | Predictive KL | No-self similarity | +0.2499 | 0.1240 | 10 | 0 |
| Level 22 | Predictive KL | Action edge F1 | +0.2235 | 0.0687 | 10 | 0 |
| Level 22 | Predictive KL | No-self edge F1 | +0.2914 | 0.0814 | 10 | 0 |
| Level 22 | Posterior KL | Transition similarity | +0.1440 | 0.0580 | 10 | 0 |
| Level 22 | Posterior KL | Action edge F1 | +0.2227 | 0.0634 | 10 | 0 |

The temporal means also retain an advantage. Predictive versus long EM has integrated mean similarity `0.8462` versus `0.7182` in level 21 and `0.7840` versus `0.6517` in level 22. Integrated edge F1 is `0.8108` versus `0.6716` and `0.7289` versus `0.5267`. Predictive KL wins integrated similarity in 9/10 seeds in each environment, and integrated F1 in 8/10 corridor seeds and 10/10 level-22 seeds. The NLL control remains close to short EM, providing little structural improvement despite its extra observation-likelihood objective.

Canonical recall remains lower for both KL models than for the baselines; increased purity and structural scores do not erase the representation tradeoff. Mean macro unmatched mass is zero for both KL variants in level 21, and 0.0354/0.0188 for predictive/posterior KL in level 22. Predictive held-out NLL is 0.1064/0.1494 bits in levels 21/22, versus long EM's 0.2090/0.2215. Predictive training time averages about 7.79/7.61 seconds per run, long EM 4.40/4.35, and posterior KL 21.15/20.75. Timings mix the preserved original runs and new executions and are descriptive rather than controlled benchmarks.

### Verification and reproduction

The focused suite passes **91 tests**, including a new end-to-end reporting check that a single ground-truth cohort requires no unmatched fixed-capacity runs and that paired win/loss direction is correct for both structural scores and NLL. Artifact verification checks all 100 completed runs, 2,200 positive row-stochastic snapshots, shared inputs/initial tensors between methods within each seed, 9,995 iterations and 1,999 sufficient-statistics commits per run, and 6,300 saved auxiliary-objective checks. The maximum apparent objective increase is `2.27e-13`, within floating-point tolerance.

The original evaluation caches and all reused seed-0–2 training records and snapshots remain identical. Canonical reporting checks 2,200 evaluation records, ten paired seeds per aggregate, and 48 residual PNG/PDF artifacts. The plots show means with one seed standard deviation; the additional paired-seed plot displays individual differences so the corridor failures are visible. No formal significance or universal convergence claim is made.

```sh
MPLCONFIGDIR=/private/tmp/cscg-distillation-mpl XDG_CACHE_HOME=/private/tmp/cscg-distillation-cache \
  PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  scripts/run_cscg_distillation_experiment.py --local-updates 5 --coupled-auxiliary \
  --clone-allocation ground_truth --seeds 0 1 2 3 4 5 6 7 8 9 \
  --output results/diagnostics/cscg_distillation_coupled5_ground_truth_10seed_v1

MPLCONFIGDIR=/private/tmp/cscg-distillation-mpl XDG_CACHE_HOME=/private/tmp/cscg-distillation-cache \
  PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  scripts/analysis/cscg_distillation_allocation_report.py --ground-truth-only \
  --ground-truth results/diagnostics/cscg_distillation_coupled5_ground_truth_10seed_v1
```

- [Ten-seed canonical report](results/diagnostics/cscg_distillation_coupled5_ground_truth_10seed_v1/canonical_metrics/results.md).
- [Learning curves](results/diagnostics/cscg_distillation_coupled5_ground_truth_10seed_v1/canonical_metrics/learning_curves.png), [purity/recall](results/diagnostics/cscg_distillation_coupled5_ground_truth_10seed_v1/canonical_metrics/purity_and_recall.png), and [individual paired-seed differences](results/diagnostics/cscg_distillation_coupled5_ground_truth_10seed_v1/canonical_metrics/paired_seed_differences.png).
- [Final-step action-conditioned edge F1 versus threshold](results/diagnostics/cscg_distillation_coupled5_ground_truth_10seed_v1/canonical_metrics/final_step_action_conditioned_edge_f1.png).
- [Canonical residuals, seed 0](results/diagnostics/cscg_distillation_coupled5_ground_truth_10seed_v1/canonical_metrics/residuals/canonical_residuals_ground_truth_seed0_without_self_loops.png); corresponding maps are available for all ten seeds.
- [Raw paired differences](results/diagnostics/cscg_distillation_coupled5_ground_truth_10seed_v1/canonical_metrics/per_seed_paired_differences.csv), [paired summary with win/loss counts](results/diagnostics/cscg_distillation_coupled5_ground_truth_10seed_v1/canonical_metrics/paired_summary.csv), and [artifact verification](results/diagnostics/cscg_distillation_coupled5_ground_truth_10seed_v1/verification.json).


## Level 23: ten-seed ground-truth allocation at 2,000 observations

The same five coupled-iteration experiment was extended to the 5×8 open grid (level 23), with 40 physical states and nine observation symbols. Ground-truth capacity is `[1, 1, 6, 1, 3, 1, 6, 3, 18]`, totalling 40 clones. Seeds 0–9 share their trajectories and initial transition tensors across the five methods; only clone counts, not true state identities or transitions, enter learning. Training and held-out walks use `rand_prob=0.3`.

| Model | Final similarity | Final no-self similarity | Final action F1 threshold AUC | Purity | Canonical recall | NLL bits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short EM | 0.1795 | 0.0313 | 0.0835 | 0.3821 | 0.9786 | 0.5149 |
| Long EM | 0.1966 | 0.0557 | 0.0994 | 0.3996 | 0.9259 | 0.5133 |
| Predictive KL | 0.2600 | 0.1400 | 0.1584 | 0.4721 | 0.6407 | 0.5124 |
| Posterior KL | 0.2646 | 0.1461 | 0.1596 | 0.4764 | 0.6393 | 0.5096 |
| NLL control | 0.1799 | 0.0316 | 0.0834 | 0.3821 | 0.9786 | 0.5250 |

Predictive KL beats long EM in all ten seeds for final and integrated similarity and action-conditioned F1. Its mean paired final improvements are +0.0633 similarity (seed SD 0.0171), +0.0843 no-self similarity (SD 0.0248), and +0.0591 F1 threshold AUC (SD 0.0154). Temporal mean similarity is 0.2445 versus 0.1845; temporal mean F1 is 0.1464 versus 0.0917. Posterior KL also wins all ten seeds on these structural comparisons.

Absolute recovery remains poor. Predictive KL covers 52.5% of physical states, with canonical macro unmatched mass 0.6372; long EM covers 28.0%, with unmatched mass 0.8594. Predictive purity improves while canonical recall falls, so the structural advantage does not establish complete clone recovery. Mean training times are 0.27 s short EM, 4.80 s long EM, 8.44 s predictive KL, 23.55 s posterior KL and 8.46 s NLL control, measured in the original sequential execution.

All 50 runs, 1,100 snapshots and 3,150 saved auxiliary objective checks passed artifact verification. Maximum apparent objective increase was `9.09e-13`. The focused suite at that execution passed 93 tests. The canonical report includes final F1 versus threshold, purity/recall curves, paired seed differences and residual maps for every seed. Metric definitions match the canonical reference; causal decoding and the shorter held-out walks remain distinct from the reference study's full evaluation protocol.

- [Level-23 2k canonical report](results/diagnostics/cscg_distillation_coupled5_ground_truth_level23_10seed_v1/canonical_metrics/results.md).
- [Learning curves](results/diagnostics/cscg_distillation_coupled5_ground_truth_level23_10seed_v1/canonical_metrics/learning_curves.png), [final F1 curves](results/diagnostics/cscg_distillation_coupled5_ground_truth_level23_10seed_v1/canonical_metrics/final_step_action_conditioned_edge_f1.png), and [verification](results/diagnostics/cscg_distillation_coupled5_ground_truth_level23_10seed_v1/verification.json).

## Level 23: 20,000 observations and rand_prob=0.8

The requested longer-horizon rerun retains all five models, seeds 0–9, the 40-clone allocation above, five coupled E/M iterations per arrival, cumulative counts (`lambda=1`), short/long observation windows, teacher half-life and auxiliary weights. The teacher and its smoothing targets stay fixed inside each arrival's iterations. Historical sufficient statistics stay fixed during local iterations and are committed once, followed by one EMA update. No numerical change was made to the learning algorithm.

New random-start, collision-retaining trajectories were generated using the existing `maze_environment.generate_data.generate_data` implementation, for 20,000 observations per seed and `rand_prob=0.8`. The same probability applies to held-out walks, following the runner's existing protocol: ten 500-observation walks, seed 10000, frozen carried-belief filtering. Consequently, changes relative to the earlier 2k/p=0.3 experiment jointly change horizon and trajectory distribution; they do not isolate either factor. Comparisons between methods inside this rerun remain paired and matched.

The 22 checkpoints are `[0, 400, 1000, 2000, 3000, ..., 20000]`, exactly ten times the original schedule `[0, 40, 100, 200, ..., 2000]`. There are 21 positive training checkpoints plus the initial tensor. This reduces evaluation frequency while preserving the absolute checkpoint count. Every observation is still processed, yielding 99,995 E/M iterations and 19,999 sufficient-statistics commits per run. Auxiliary methods also perform 99,995 auxiliary M-step updates and 19,999 teacher EMA updates.

The runner now supports longer dataset horizons and an optional process count for independent runs. Six worker processes execute this cohort; exact sequential/process numerical parity was verified for all five methods on a small coupled-iteration fixture. Training wall-clock times under concurrent execution are descriptive, not isolated performance benchmarks. The reporting code now derives final-step labels and residual manifests from the actual endpoint. The focused correctness suite passes 96 tests, including 22-checkpoint scaling and final-F1 endpoint labels at 20,000.

```sh
MPLCONFIGDIR=/private/tmp/cscg-distillation-mpl XDG_CACHE_HOME=/private/tmp/cscg-distillation-cache \
  PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python scripts/run_cscg_distillation_experiment.py \
  --levels 23 --seeds 0 1 2 3 4 5 6 7 8 9 --steps 20000 --rand-prob 0.8 \
  --clone-allocation ground_truth --forgetting 1 --local-updates 5 --coupled-auxiliary \
  --workers 6 --output results/diagnostics/cscg_distillation_coupled5_ground_truth_level23_20k_p08_10seed_v1
```

Results and the corresponding artifact audit will be appended after completion.

## Offline JEPA–CSCG: full-sequence EMA teacher, patch-smoothed student

* **Status:** research prototype added 2026-11-21. Single seed (level 22, seed 0): implementation pilot only. The online experiments above and their code (`distillation.py`, `run_cscg_distillation_experiment.py`) are unchanged; their implementation hashes still match.
* **Code:** [offline_jepa.py](src/mercury_runs/algorithms/cscg/offline_jepa.py), [run_cscg_offline_jepa_experiment.py](scripts/run_cscg_offline_jepa_experiment.py), [test_cscg_offline_jepa.py](tests/src/mercury_runs/test_cscg_offline_jepa.py). Smoothing, data loading, held-out walks and canonical evaluation are imported from the existing modules.

### Objective

Student: CSCG smoothed only over its patch `X_p`, starting from the uniform clone prior with no boundary belief. Teacher: EMA copy smoothed over the complete trajectory. For each transition `t -> t+1` owned by patch `p`:

$$ r^T_{t+1}=P_{\bar\theta}(z_t\mid X_{1:T})\bar A^{a_t},\qquad r^S_{t+1}=P_\theta(z_t\mid X_p)A_\theta^{a_t}, $$

$$ \mathcal L=\sum_p-\log P_\theta(X_p)+c\sum_t D_{\mathrm{KL}}(\operatorname{sg}[r^T_{t+1}]\,\|\,r^S_{t+1}),\qquad c=\frac{\lambda}{L-1}. $$

Every transition contributes exactly one KL term, in the patch that owns it. A patch's final observation has no term because its outgoing transition belongs to the next patch. Short boundary patches use the same per-transition weight `c` and are not renormalised by their own length. Reported losses are normalised by the number of transitions. Posterior KL is not used.

### Mathematical check: does the earlier EM-like update still apply?

Section 7's derivation assumed the student source belief `b_u` was a **detached historical** filter. That assumption fails here: `q^S_t=P_\theta(z_t\mid X_p)` depends on the parameters being optimised. Applying the earlier `D` update with `q^S` frozen would optimise a different surrogate and would not guarantee descent of the stated objective.

An exact replacement exists. Introduce an auxiliary branch `z'_t ~ A^{a_t}(z_t,\cdot)`. Then `log r^S_{t+1}(j)=log P_\theta(X_p,z'_t=j)-log P_\theta(X_p)`, so patch `p` with `m_p` transitions contributes, up to a constant,

$$ -(1-c\,m_p)\log P_\theta(X_p)-c\sum_{t\in p}\mathbb E_{j\sim r^T_{t+1}}\log P_\theta(X_p,z'_t=j). $$

This is a nonnegative mixture of latent-variable log-likelihoods **iff `c m_p <= 1`**, which holds for every patch when `0 <= lambda <= 1`. Standard EM therefore decreases the full objective exactly, including the dependence of the student's smoothing on θ. For `lambda > 1` a full patch gains `+(lambda-1) log P(X_p)` and the bound fails, so the configuration rejects it. The E-step for term `t` is the patch posterior reweighted at node `t` by `w_t(i)=sum_j A_ij r^T(j)/r^S(j)`. Because `sum_i q^S_t(i) w_t(i)=1`, the reweighted pair marginals are already normalised. Branch counts are `q^S_t(i)A_ij r^T(j)/r^S(j)`, the earlier `D` with `b=q^S`. The cost is `O(m_p^2 M^2)` per patch.

Limitation: at fixed `lambda` the per-transition KL-to-likelihood weight `lambda/(L-1)` grows as `L` shrinks. The patch-length sweep therefore also changes the effective JEPA strength. An `L`-invariant per-transition weight would be capped at `1/(L_max-1)` for exact EM.

### Training units and controls

* **Tiling (one per data pass):** each trajectory's transitions are cut at `offset + i(L-1)`, with `offset ~ U{0..L-2}` drawn from `rng([seed, pass])`. Every transition lies in exactly one patch, adjacent patches share their boundary observation, and patches never cross trajectories. All patch arms receive identical tilings.
* **Coupled iteration:** refresh the teacher targets from the current EMA teacher, run the student E-step over every patch under the same parameters, perform one global M-step `rowNorm(counts + kappa)`, then apply one EMA update `teacher <- beta teacher + (1-beta) student`. Each pass contains `J = coupled_iterations_per_pass` coupled iterations.
* **Arms:** offline CSCG (`J` full-sequence EM iterations per pass), patch CSCG, EMA control (`lambda=0`, with an EMA teacher), and JEPA–CSCG. Every arm receives `E·J` student updates and `E·J·transitions` transition presentations. The EMA control student is identical to patch CSCG by construction, and the runner asserts this. The EMA teacher is evaluated only as a diagnostic. All arms share the same dataset, ten clones per symbol, pseudocount `0.002`, the online runner's initial tensor, and the canonical evaluation protocol (causal carried-filter decoding, ten 500-step walks, seed 10000, no teacher information).
* **Budget assertion:** the runner raises if any arm's measured tilings, M-steps, EMA updates, teacher refreshes or teacher inference passes, or transition presentations differ from the required values.

### Tests

The 23 tests in `test_cscg_offline_jepa.py` use brute-force path enumeration as an independent reference. They check:

* teacher full-sequence smoothing and targets;
* the KL value with one term per owned transition, and rejection of a double-counted outgoing transition;
* that the EM counts equal `T ⊙ ∇_T(−L)` (Fisher identity, central finite differences, `atol 1e-7`) at `c·m ∈ {0, 0.4, 1}`;
* monotone descent of the Dirichlet-MAP tiling objective with a full patch and a short boundary patch;
* that the student is invariant to observations outside its patch while the teacher is not;
* that `lambda=0` reproduces patch EM;
* that a matched teacher and context give zero KL;
* tiling coverage, boundaries and offset randomisation;
* exact counts on a two-trajectory synthetic set (E=3, J=2, 13 transitions) for all four arms: `E·J` M-steps, EMA updates and teacher refreshes, `E·J·13` presentations, and `E·J·13` KL terms;
* that every E-step in an iteration sees the previous M-step's output, with no update between patches;
* that the arms receive identical tilings, that the EMA recursion holds, that targets come from the current teacher, and that whole-trajectory patches reproduce offline EM.

Together with the existing distillation, action-semantics, canonical-evaluator and baseline suites, 110 tests pass.

### Initial results (level 22, seed 0, L=40, lambda=0.5, beta=0.9, E=100)

Student endpoints after the final pass (similarity = 1 − occupancy-weighted canonical TV; edge F1 = canonical threshold AUC; concentration = canonical latent recall):

| J | Model | Similarity | No-self sim. | Edge F1 AUC | Purity | Concentration | NLL bits |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Offline CSCG | 0.7374 | 0.7836 | 0.8379 | 0.9968 | 0.8030 | 0.0355 |
| 1 | Patch CSCG (= EMA control) | 0.7113 | 0.7585 | 0.8187 | 0.9974 | 0.8042 | 0.0364 |
| 1 | JEPA–CSCG | 0.6768 | 0.7246 | 0.7997 | 0.9974 | 0.8014 | 0.0379 |
| 2 | Offline CSCG | 0.9542 | 0.9582 | 0.9687 | 0.9974 | 0.8444 | 0.0234 |
| 2 | Patch CSCG (= EMA control) | 0.9076 | 0.9225 | 0.9380 | 0.9976 | 0.8662 | 0.0239 |
| 2 | JEPA–CSCG | 0.9138 | 0.9239 | 0.9441 | 0.9976 | 0.8592 | 0.0262 |

Budgets, all measured and asserted: E=100 distinct tilings; `100·J` student EM iterations, M-steps and (EMA arms) EMA updates; `100·J` JEPA teacher inference passes; `100·J·1999` transition presentations; 5,216 (J=1) / 10,432 (J=2) student patch calls in each patch arm. Training time for J=1/J=2: offline 2.4/4.8 s, patch 2.5/5.0 s, and JEPA 34.2/66.9 s student plus 2.8/5.5 s teacher inference. The JEPA student cost is dominated by the `O(m^2)` reweighted E-step, not by the teacher.

Interpretation: none of the models has converged after 100 updates. Doubling the update count raises offline similarity from 0.74 to 0.95, which is far larger than any between-arm difference. JEPA is below patch CSCG at J=1 (−0.035 similarity) and slightly above it at J=2 (+0.006). With one seed neither difference is evidence for or against the teacher. In this environment a 40-observation patch already nearly matches full-sequence EM, so a full-sequence teacher has little extra context to offer at L=40.

### Patch-length sweep (J=1 fixed, lambda=0.5, beta=0.9, E=100)

Every arm at every `L` received 100 tilings, 100 student M-steps, and 199,900 transition presentations. The JEPA and EMA arms each received 100 EMA updates, and JEPA ran 100 teacher inference passes (asserted). Only the number of student patch calls varies with `L`: 50,052 / 22,300 / 10,613 / 5,216 for L = 5 / 10 / 20 / 40. Offline CSCG reaches similarity 0.7374 and edge F1 AUC 0.8379.

| L | Patch similarity | JEPA similarity | Δ | Patch edge F1 | JEPA edge F1 | Δ | Patch concentration | JEPA concentration | JEPA student / teacher s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0.5862 | 0.5227 | −0.064 | 0.7052 | 0.6667 | −0.039 | 0.6672 | 0.6312 | 8.9 / 2.7 |
| 10 | 0.6526 | 0.6069 | −0.046 | 0.7817 | 0.7377 | −0.044 | 0.7660 | 0.6806 | 12.1 / 2.7 |
| 20 | 0.6740 | 0.6113 | −0.063 | 0.7987 | 0.7593 | −0.039 | 0.7872 | 0.7780 | 19.7 / 2.8 |
| 40 | 0.7113 | 0.6768 | −0.035 | 0.8187 | 0.7997 | −0.019 | 0.8042 | 0.8014 | 34.2 / 2.8 |

Patch CSCG trails offline EM more as patches get shorter, so the student loses more context there. Even so, JEPA is lower than patch CSCG at every length, and the deficit does not shrink as patches get shorter. In this single seed, at 100 unconverged updates, the full-sequence teacher does not improve the student's transition structure. Two confounds stay unresolved: the effective per-transition JEPA weight `lambda/(L-1)` varies across this sweep, and the EMA teacher lags the student (`beta=0.9` per update). Before drawing conclusions, the next checks would be more seeds, training to convergence (or larger `E`), a `beta` ablation including `beta=0`, and a fixed per-transition weight. Increasing `J` stays a separate ablation.

## Online JEPA–CSCG: filtered versus locally smoothed student

* **Status:** research ablation added 2026-11-21. Initial comparison, three paired seeds per setting; no parameter sweep.
* **Code:** `ExperimentConfig.student_inference` (`"filter"` default, `"smooth"`) in [distillation.py](src/mercury_runs/algorithms/cscg/distillation.py); `--student-inference` in [run_cscg_distillation_experiment.py](scripts/run_cscg_distillation_experiment.py); paired report [cscg_distillation_student_inference_report.py](scripts/analysis/cscg_distillation_student_inference_report.py); tests [test_cscg_distillation_student_inference.py](tests/src/mercury_runs/test_cscg_distillation_student_inference.py). The change is additive: `distillation.py`'s hash differs, so historical output directories can no longer be *resumed*, but every filtered run below reproduces them bit for bit. (This supersedes the offline section's note that the online hashes still match.)

### What changes, and what does not

Only the source belief `b_u` inside the replay penalty of Sections 6–8 changes. The teacher, its 40-observation window, its targets `q_{u+1|t}` (teacher-smoothed destination marginals), the EMA, the count recursion, the data E-step, the local-update schedules and evaluation are untouched.

* **Filter:** `b_u = f_u = P(z_u | x_{<=u})`, the cached carried filter (existing behaviour).
* **Smooth:** `b_u = P(z_u | x_{<=u}, x_{u+1})`: forward–backward over the student's short window `x_{u:u+1}` starting from boundary `f_u` (reusing `smooth_window`), i.e. `b_u(i) ∝ f_u(i) Σ_{j∈C(x_{u+1})} T^{-a_u}_{ij}`. It is computed once, at arrival `u+1`, under that arrival's pre-update student tensor, and cached. Smoothing the window's last node would equal filtering, so it is the **source** node that is smoothed, by the newest observation. No observation after the arrival is read.

Note on the target: the task specification wrote `r^T_t = q^T_{t-1} A_teacher`. The existing implementation instead uses the teacher's smoothed destination posterior `q_{u+1|t}` against the student prediction `b_u T^{a_u}`, summed over every transition of the 40-observation window. Because the filtered configurations had to remain unchanged, the existing target was kept; only `b_u` differs between arms.

**Optimisation remains correct.** As with `f_u`, the smoothed `b_u` is a detached historical constant, held fixed during an arrival's local iterations. The Section 7 Jensen/MM argument requires only a fixed nonnegative `b_u`, so `rowNorm(B + w D)` remains an exact descent step of the fixed-belief predictive objective and the posterior gradient remains exact. The θ-dependence of `b_u` through smoothing is stopped by design, exactly as the θ-dependence of the historical filter already was. Fully differentiating through student smoothing would need the offline section's reweighted E-step and would be a different experiment.

**The "without JEPA" row is an identity.** The short-EM data term `Xi_fast(i,j) ∝ f_{t-1}(i) T_ij e_t(j)` *is* the forward–backward pair posterior of the two-observation window, and its source marginal is the smoothed belief. Student smoothing therefore cannot change short (or long) EM; this is tested and the runs are bitwise identical. Smoothing can act only where the source belief enters alone: the replay term of the JEPA (predictive) arm and of the replay-NLL control. The replay-NLL control, which has the replay term but no teacher target, is used as the informative no-teacher comparator.

### Tests

The 51 tests in `test_cscg_distillation_student_inference.py` check:

* that `"filter"` is bit-identical to the default for all methods and both schedules;
* that the two-node smoothed pair counts equal `Xi_fast`, and that short/long EM are bit-identical under both settings;
* the smoothed source against brute-force enumeration of `P(z_u | x_u, x_{u+1})`;
* a synthetic aliased environment in which the filtered source is `[0.5, 0.5]` and the smoothed source exceeds 0.99, with predictive TV > 0.45;
* causality: perturbing observations after `k` leaves snapshot `k` unchanged, prefix training reproduces it, and every student smoothing call covers exactly `x_{t-1:t}`;
* that beliefs, student predictions `b T` and teacher targets are normalised, and that targets are supported on the destination clones;
* the predictive KL value, the logit gradient `N T − D` against central differences, and MM descent with smoothed sources;
* an independent explicit reference of five coupled iterations with forgetting 0.99 (final tensor, counts and teacher);
* identical update counts, teacher EMA recursion and count mass between settings, with episode resets.

A mutation that replaces the smoothed belief by the filtered one fails 15 of these tests. With the existing distillation, offline-JEPA, report, action-semantics, canonical-evaluator and baseline suites, 162 tests pass.

### Reproduction

```sh
R=results/diagnostics/cscg_student_inference_v1
ENV="MPLCONFIGDIR=/private/tmp/mpl PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1"
for m in filter smooth; do
  env $ENV .venv/bin/python scripts/run_cscg_distillation_experiment.py --levels 21 22 --seeds 0 1 2 --workers 8 \
      --student-inference $m --output $R/two_update_uniform/$m
  env $ENV .venv/bin/python scripts/run_cscg_distillation_experiment.py --levels 21 22 --seeds 0 1 2 --workers 8 \
      --local-updates 5 --coupled-auxiliary --clone-allocation ground_truth --student-inference $m --output $R/coupled5_ground_truth/$m
  env $ENV .venv/bin/python scripts/run_cscg_distillation_experiment.py --levels 23 --seeds 0 1 2 --workers 8 \
      --local-updates 5 --coupled-auxiliary --clone-allocation ground_truth --student-inference $m --output $R/coupled5_ground_truth_level23/$m
done
env $ENV .venv/bin/python scripts/analysis/cscg_distillation_student_inference_report.py \
    --filter $R/two_update_uniform/filter --smooth $R/two_update_uniform/smooth --reference results/diagnostics/cscg_distillation_v1
# likewise with --reference results/diagnostics/cscg_distillation_coupled5_ground_truth_10seed_v1
# and results/diagnostics/cscg_distillation_coupled5_ground_truth_level23_10seed_v1
env $ENV .venv/bin/python scripts/analysis/cscg_distillation_student_inference_report.py --overview $R/canonical_metrics \
    --setting "Two-update=$R/two_update_uniform/canonical_metrics" \
    --setting "Coupled-5 GT=$R/coupled5_ground_truth/canonical_metrics" \
    --setting "Coupled-5 GT=$R/coupled5_ground_truth_level23/canonical_metrics"
```

All outputs are canonical metrics. They use the evaluation-v5 extractor shared with `cscg_distillation_canonical_report.py`: transition similarity and no-self-loop similarity, action edge F1 threshold AUC with and without self-loops, latent purity, latent concentration (canonical recall), held-out NLL, physical-state coverage, unmatched mass and clone utilisation, each at the final checkpoint and as a time mean. Each setting's `canonical_metrics/` directory contains:

* `results.md`, `verification.json` and `provenance.json` (with SHA-256 of every evaluation record);
* CSV tables: `learning_curves`, `per_seed_summary`, `summary`, `per_seed_paired_differences`, `paired_summary` and `final_step_f1_by_seed`;
* plots, each as PNG and PDF: `learning_curves`, `jepa_filter_vs_smooth`, `purity_and_recall`, `nll_and_coverage`, `final_step_action_conditioned_edge_f1`, `paired_smoothing_effect` and `paired_jepa_effect`, plus canonical residual maps in `residuals/`. In the plots, dashed lines are filtered students and solid lines smoothed ones.

`$R/canonical_metrics/overview_filter_vs_smooth.png` summarises the primary question across all settings. A single-seed validation (level 21, seed 0) is under `results/diagnostics/cscg_student_inference_validation_v1`.

### Verification of the runs

In all three settings the report verifies the following. All filtered runs reproduce the historical outputs bit for bit: 30 + 30 + 15 runs, 1,650 saved tensors. Short and long EM are bitwise identical under smoothing. Learning-update counts (transitions, M-steps, refinements, penalty updates, commits, EMA updates) are equal. Trajectories, initial tensors, allocations, evaluation protocol and held-out walk arrays are identical between paired runs.

### Initial paired results (final checkpoint, 2,000 observations, seeds 0–2)

Similarity = 1 − canonical action TV. Differences are means; `n/3` counts seeds favouring the left-hand model. NLL is in bits/symbol (lower is better).

**Smoothing effect within the JEPA arm (smooth − filter)**

| Setting | Level | Similarity | No-self sim. | Edge F1 AUC | Purity | Concentration | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Two-update, uniform 10 clones | 21 | +0.005 (3/3) | +0.016 (3/3) | +0.004 (1/3) | +0.001 | +0.024 | −0.030 (3/3) |
| Two-update, uniform 10 clones | 22 | +0.012 (3/3) | +0.020 (3/3) | +0.018 (3/3) | −0.001 | +0.012 | −0.024 (3/3) |
| Coupled-5, ground-truth allocation | 21 | +0.003 (3/3) | +0.004 (3/3) | +0.002 (3/3) | −0.000 | −0.000 | −0.004 (3/3) |
| Coupled-5, ground-truth allocation | 22 | +0.045 (3/3) | +0.072 (3/3) | +0.037 (2/3) | +0.017 | +0.016 | −0.029 (3/3) |
| Coupled-5, ground-truth allocation | 23 | +0.042 (3/3) | +0.053 (3/3) | +0.029 (3/3) | +0.007 | −0.040 | −0.033 (3/3) |

**Smoothing effect without a teacher (replay-NLL control, smooth − filter):** similarity −0.006 (L21 GT), +0.001 (L22 GT), +0.002 (L23 GT), +0.001/+0.000 (two-update L21/L22); NLL changes of at most 0.01 bits. Short and long EM: exactly zero.

**JEPA effect under each student (predictive − short EM similarity; all 3/3 seeds in every cell):**

| Setting | Level | Filtered student | Smoothed student | Predictive − long EM (filter → smooth) |
|---|---:|---:|---:|---:|
| Two-update | 21 | +0.276 | +0.281 | +0.150 → +0.155 |
| Two-update | 22 | +0.187 | +0.198 | +0.164 → +0.175 |
| Coupled-5 GT | 21 | +0.356 | +0.359 | +0.123 → +0.127 (2/3 seeds) |
| Coupled-5 GT | 22 | +0.229 | +0.274 | +0.185 → +0.231 |
| Coupled-5 GT | 23 | +0.077 | +0.118 | +0.055 → +0.096 |

Predictive − replay-NLL control gives nearly the same numbers. The difference-in-differences against short EM equals the JEPA-arm smoothing effect above, because smoothing provably leaves short EM unchanged.

Mean TV between filtered and smoothed source beliefs over the replay window is 0.03–0.06 in levels 21/22 and 0.12 for JEPA in level 23. Smoothing changes the source most in the most aliased environment, where it also helps most. Training times grow by about 5–20 %; they were measured with eight concurrent workers and are descriptive only.

### Interpretation

1. **The JEPA benefit is not an artefact of a filtered student.** With a locally smoothed student, JEPA–CSCG still improves transition similarity, edge F1, purity and held-out NLL over short EM and over the replay-NLL control in every seed, level and setting. It beats long EM wherever it did with filtering.
2. **Extra observation conditioning on its own contributes essentially nothing.** It is an exact zero for the EM baselines, and within ±0.006 similarity for the replay control without a teacher. The gain from smoothing appears only *together with* the EMA teacher: smoothing makes the student a better match for the teacher's supervision rather than a better learner by itself. This is a positive interaction, not a substitute for the teacher.
3. **The interaction grows with aliasing, but its size is uncertain.** In level 22 under ground-truth allocation, the per-seed plot shows that one seed contributes +0.10 and the other two about +0.02, so the mean is driven largely by one seed. Level 23 is more consistent: all three seeds are positive. It is negligible in the corridor (L21, +0.003 to +0.005), and +0.04 to +0.045 similarity in levels 22/23 under ground-truth allocation. These are three-seed estimates with large SDs (for example L22 GT ±0.048), so they are suggestive, not established.
4. **Unchanged caveats:** JEPA still lowers latent concentration relative to the baselines (−0.03 to −0.43); level 23 recovery remains poor in absolute terms (similarity ≈ 0.25–0.30); and teacher targets remain destination posteriors, not `q^T_{t-1} A_teacher`.

### Extension: levels 13 and 20

Same two settings, seeds 0–2, outputs in `$R/two_update_uniform_levels13_20/` and `$R/coupled5_ground_truth_levels13_20/`. There is no historical filtered run for these levels, so there is no bitwise-reproduction check. All other checks pass: 30 + 30 paired runs, equal update counts, short/long EM bitwise identical, identical held-out walks. The overview figure now covers levels 13, 20, 21, 22 and 23. Commands: the reproduction block above with `--levels 13 20` and output directories `two_update_uniform_levels13_20/` and `coupled5_ground_truth_levels13_20/`; the report runs without `--reference`.

Final-checkpoint canonical transition similarity; values in brackets are per seed (seeds 0, 1, 2):

| Setting | Level | JEPA − Short EM, filtered | JEPA − Short EM, smoothed | Smoothing effect, JEPA | Smoothing effect, replay-NLL control | JEPA − long EM (filter → smooth) |
|---|---:|---:|---:|---:|---:|---:|
| Two-update | 13 | +0.213 (3/3) | +0.237 (3/3) | +0.024 [+0.022, +0.032, +0.019] | +0.000 | +0.189 → +0.213 (3/3) |
| Two-update | 20 | +0.195 (3/3) | +0.202 (3/3) | +0.008 [+0.009, +0.008, +0.005] | +0.001 | +0.129 → +0.137 (3/3) |
| Coupled-5 GT | 13 | +0.229 (3/3) | +0.265 (3/3) | +0.036 [+0.072, +0.033, +0.005] | +0.006 | +0.182 → +0.218 (3/3) |
| Coupled-5 GT | 20 | +0.150 (3/3) | +0.195 (3/3) | +0.045 [−0.024, +0.080, +0.079] | −0.017 [−0.09, 0, +0.04] | −0.010 → +0.035 (1/3 → 1/3) |

Smoothing also lowers JEPA's held-out NLL in every seed (−0.008 to −0.053 bits). In two-update level 13 the filtered JEPA student had *worse* NLL than short EM (+0.009, 0/3 seeds); the smoothed student has better NLL (−0.018, 3/3).

Reading:

* The conclusions above hold in both new levels. JEPA beats short EM and the replay-NLL control in every seed with either student, and smoothing has no effect without a teacher. It is exactly zero for EM, and within noise for the replay control; that control is noisy in level 20 under ground-truth allocation.
* Smoothing helps JEPA in 11 of 12 new paired runs. The exception is level-20 GT seed 0 (−0.024).
* Level 20 under ground-truth allocation is the one setting where JEPA does not reliably beat long EM. The mean moves from −0.010 with a filtered student to +0.035 with a smoothed one, but seeds 0 and 2 stay below long EM in both modes. This is a JEPA-versus-long-EM limitation that student smoothing does not resolve.

Next steps, before any sweep: 10 seeds in the coupled-5 ground-truth setting (levels 22/23), where the interaction is largest and least certain; and optionally an arm that smooths the teacher target only up to the student's horizon, to separate "student sees `x_{u+1}`" from "student matches the teacher's information".

### 20,000 observations: the JEPA effect

Rerun of both settings (levels 13, 20, 21, 22, 23; seeds 0–2; both student modes) at 20,000 observations. The 22 checkpoints are rescaled with `checkpoint_schedule(20000)`. Everything else is unchanged. Outputs are in `results/diagnostics/cscg_student_inference_20k_v1/{two_update_uniform,coupled5_ground_truth}/{filter,smooth,canonical_metrics}`; the cross-setting figures are `canonical_metrics/overview_jepa_effect.png` (primary) and `overview_filter_vs_smooth.png`. All verification checks pass (75 + 75 paired runs per setting, equal update counts, short/long EM bitwise identical across student modes, identical held-out walks). There is no historical 20k run, so there is no bitwise-reproduction check.

Each `results.md` now opens with the JEPA effect: JEPA − Short EM, JEPA − Long EM, and JEPA − replay-NLL control. The replay-NLL control is identical to JEPA except for the teacher target, so JEPA − control isolates the teacher. Smoothing is a secondary robustness check.

Final-checkpoint transition similarity, filtered student; brackets show paired seeds where JEPA is better (smoothed student in parentheses where it differs materially):

| Setting | Level | JEPA − Short EM | JEPA − replay-NLL control | JEPA − Long EM | JEPA − Long EM, edge F1 | JEPA − Long EM, NLL (bits) | JEPA − Long EM, concentration |
|---|---:|---:|---:|---:|---:|---:|---:|
| Two-update | 13 | +0.235 [3/3] | +0.235 [3/3] | +0.195 [3/3] | +0.213 [3/3] | +0.042 [1/3] | −0.447 [0/3] |
| Two-update | 20 | +0.192 [3/3] | +0.192 [3/3] | +0.097 [3/3] | +0.088 [3/3] | +0.052 [1/3] | −0.321 [0/3] |
| Two-update | 21 | +0.292 [3/3] | +0.292 [3/3] | +0.141 [3/3] | +0.133 [3/3] | +0.078 [1/3] | −0.449 [0/3] |
| Two-update | 22 | +0.207 [3/3] | +0.207 [3/3] | +0.166 [3/3] | +0.197 [3/3] | +0.018 [1/3] | −0.441 [0/3] |
| Two-update | 23 | +0.059 [3/3] | +0.059 [3/3] | +0.053 [3/3] | +0.040 [3/3] | +0.015 [0/3] | −0.435 [0/3] |
| Coupled-5 GT | 13 | +0.278 [3/3] | +0.278 [3/3] | +0.231 [3/3] | +0.233 [3/3] | −0.147 [3/3] | −0.053 [0/3] |
| Coupled-5 GT | 20 | +0.198 [3/3] | +0.193 [3/3] | −0.009 [1/3] (smooth −0.032) | +0.009 [1/3] | −0.009 [1/3] | −0.135 [0/3] |
| Coupled-5 GT | 21 | +0.378 [3/3] | +0.377 [3/3] | +0.116 [1/3] | +0.108 [1/3] | −0.068 [1/3] | −0.010 [0/3] |
| Coupled-5 GT | 22 | +0.258 [3/3] | +0.260 [3/3] | +0.203 [3/3] (smooth +0.245) | +0.262 [3/3] | −0.129 [3/3] | −0.050 [0/3] |
| Coupled-5 GT | 23 | +0.078 [3/3] | +0.078 [3/3] | +0.060 [3/3] (smooth +0.111) | +0.054 [3/3] | −0.010 [2/3] | −0.329 [0/3] |

Reading:

* **The teacher is the whole effect.** JEPA − replay-NLL control equals JEPA − Short EM to within 0.005 everywhere: the replay penalty without a teacher adds nothing at 20k. Against both, JEPA improves similarity, edge F1 and purity in every paired seed (15/15 per setting, baseline and student mode). With the filtered student, it improves held-out NLL over the replay control in 29/30 seeds across both settings. Against short EM the NLL gain is smaller in the two-update setting: 2/3 seeds in level 13 and 1/3 in level 23.
* **Against long EM, the outcome depends on setting and level.** In the two-update setting JEPA wins on structure in 15/15 seeds, but its held-out NLL is worse in 11/15. With ground-truth clones it wins on structure *and* NLL in levels 13, 22 and 23, but only in 1/3 seeds in levels 20 and 21: there, long EM with five coupled iterations already reaches similarity ≈ 0.8–0.9 when it does not collapse, and JEPA ends lower.
* **The price is concentration.** JEPA loses latent concentration against every baseline in every seed (0/30). The cost is −0.3 to −0.45 in the two-update setting and −0.01 to −0.34 with ground-truth clones (largest in level 23). JEPA's clones are purer but more fragmented.
* **Aliasing still limits everyone.** Level 23 gains are small (+0.05 to +0.08) because no method recovers it well.
* **Student mode does not change the conclusions.** Every win/loss pattern is the same under the smoothed student. The JEPA − Long EM margins are mostly equal or slightly larger. The clearest gains are in the aliased ground-truth levels (L22 +0.203 → +0.245, L23 +0.060 → +0.111, 3/3 in both modes); GT level 20 moves the other way (−0.009 → −0.032).

**Level-20 seed-1 symmetric collapse (coupled-5 GT, both 2k and 20k).** Short and long EM end at the same similarity (0.424) and no-self-loop TV = 1.0. This is a genuine model failure, not an evaluation bug. Level 20 is a five-cell corridor. Under `RandomState(1)` initialisation, EM drives the three middle-cell clones to identical transition rows (≈ 1/3 each). The decoder then maps every middle visit to one clone, leaving physical states 1 and 3 unmatched. Every non-self move touches state 1 or 3, so non-self TV = 1. Short and long reach the same symmetric fixed point (estimated transition matrices differ by ≤ 1.8e-4). JEPA and the posterior arms escape it. This seed props up the GT level-20 JEPA − Long EM mean; on seeds 0 and 2, long EM beats JEPA.

### Five seeds, E=300, coupled-iteration ablation (J = 1, 2, 3, 5)

Settings: level 22, seeds 0–4, E=300 tilings, L ∈ {10, 40}, lambda=0.5, beta=0.9, ten clones per symbol. Every arm within a given J receives `300·J` student EM updates (asserted). Offline CSCG is independent of L and is shared between the two patch lengths. Seed is the paired unit. The EMA control student equals patch CSCG exactly in every run.

Final similarity (1 − occupancy-weighted canonical TV), mean over seeds:

| J (updates) | Offline | Patch L=10 | JEPA L=10 | Patch L=40 | JEPA L=40 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 (300) | 0.9236 | 0.9090 | 0.8258 | 0.9166 | 0.9146 |
| 2 (600) | 0.9846 | 0.9743 | 0.9288 | 0.9806 | 0.9866 |
| 3 (900) | 0.9924 | 0.9862 | 0.9721 | 0.9886 | 0.9896 |
| 5 (1,500) | 0.9927 | 0.9895 | 0.9866 | 0.9927 | 0.9928 |

JEPA minus patch CSCG: mean (seed SD) and JEPA wins/losses out of 5. "Mean sim." is similarity averaged over the training curve.

| J | L | Similarity | Edge F1 AUC | Concentration | Mean sim. |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10 | −0.0832 (0.0163) 0/5 | −0.0453 (0.0098) 0/5 | −0.0612 (0.0345) 0/5 | −0.0743 0/5 |
| 2 | 10 | −0.0455 (0.0352) 0/5 | −0.0289 (0.0255) 0/5 | −0.0122 (0.0100) 0/5 | −0.0606 0/5 |
| 3 | 10 | −0.0141 (0.0249) 1/4 | −0.0092 (0.0152) 2/3 | +0.0007 (0.0229) 1/3 | −0.0481 0/5 |
| 5 | 10 | −0.0029 (0.0051) 1/4 | −0.0011 (0.0025) 3/2 | −0.0063 (0.0289) 1/2 | −0.0319 0/5 |
| 1 | 40 | −0.0020 (0.0275) 2/3 | +0.0024 (0.0193) 2/3 | −0.0131 (0.0138) 1/4 | −0.0159 0/5 |
| 2 | 40 | +0.0060 (0.0223) 2/3 | +0.0021 (0.0115) 2/3 | +0.0034 (0.0183) 2/1 | −0.0138 0/5 |
| 3 | 40 | +0.0010 (0.0027) 3/2 | +0.0007 (0.0017) 3/1 | +0.0052 (0.0117) 1/0 | −0.0107 0/5 |
| 5 | 40 | +0.0001 (0.0002) 4/1 | +0.0001 (0.0002) 1/0 | +0.0064 (0.0143) 1/0 | −0.0057 0/5 |

Win/loss counts exclude exact ties. Held-out NLL differences are at most 0.0034 bits throughout.

Interpretation:

* **L=10: the teacher slows the student.** The endpoint deficit shrinks monotonically with the update budget, from −0.083 to −0.046, −0.014 and −0.003. Similarity averaged over training is lower than patch CSCG in all 5 seeds at every J. The KL term delays convergence and gives no endpoint advantage in return.
* **L=40: no effect at the endpoint.** Endpoint differences are within seed noise and shrink to ±0.0002 at J=5, where patch CSCG already equals offline EM (0.9927). JEPA converges slightly more slowly in every seed (mean sim. 0/5 at every J).
* **Overall:** in no configuration does the full-sequence EMA teacher give a reliable improvement over patch CSCG in transition similarity, edge F1, concentration or held-out NLL. On level 22, patch-smoothed EM recovers the structure with enough updates, and the teacher's extra context does not speed that up.

Unresolved confounds, carried over: the per-transition KL weight `lambda/(L-1)` is 4.3× larger at L=10 than at L=40, and `beta=0.9` makes the teacher lag the student. Both could produce the observed slowdown. Untested checks that could still change the conclusion: `beta=0` (no lag), a fixed per-transition weight across L, and an environment where patch CSCG does not converge to offline EM.

```sh
for J in 1 2 3 5; do for s in 0 1 2 3 4; do
  PYTHONPATH=.:src .venv/bin/python scripts/run_cscg_offline_jepa_experiment.py --seed $s --passes 300 \
    --coupled-iterations $J --patch-lengths 10 40 \
    --output results/diagnostics/cscg_offline_jepa_level22_E300_J${J}_5seed_v1/seed=$s
done
PYTHONPATH=.:src .venv/bin/python scripts/analysis/cscg_offline_jepa_seed_summary.py \
  results/diagnostics/cscg_offline_jepa_level22_E300_J${J}_5seed_v1
done
```

Each `results/diagnostics/cscg_offline_jepa_level22_E300_J{1,2,3,5}_5seed_v1/` directory contains `aggregate.md`, `paired_differences.csv` (per-seed values), `mean_learning_curves.png`, and the per-seed run folders.
