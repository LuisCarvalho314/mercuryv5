# Deep-CSCG: composing differentiable CSCGs — assessment and plan

* **Status:** implemented (Section 9 lists implementation notes and level-22 smoke results). Sections 0–8 are the original review, with Sections 3.4–3.5 corrected.
* **Date:** 2026-12-14
* **Branch:** `deep-cscg-plan`, based on `jepa-10seed-p08` because grad-CSCG and CSCG–JEPA are on that line and not on `main`.
* **Companions:** `docs/gradient_cscg_formulation.md` (grad-CSCG) and `docs/online_jepa_cscg_formulation.md` (CSCG–JEPA). Notation follows those documents.

## 0. Summary

1. **The proposed concatenation composition is a switching mixture (logical OR), not a conjunction (logical AND).** Each output clone checks its evidence against exactly one expert clone. No single output hypothesis can be confirmed by both experts at the same time. Under virtual-evidence semantics, the learned gate reduces to one scalar log-odds tilt between the two expert blocks. Concatenation can therefore implement *selection*, and fusion only across time through output transitions. It cannot implement within-time-step complementary inference such as "expert 1 says column 3 and expert 2 says row 2". This holds before any training, so the experiment cannot test whether concatenation achieves composition. It can only measure how the output CSCG uses selection.
2. **The output CSCG contains the monolithic CSCG as a special case.** Its clones are deterministically tied to observations through the expert clones, so with uninformative expert evidence it *is* a monolithic CSCG with $(n_1+n_2)\,m$ clones per observation. Any gain must be shown against a capacity-matched monolithic CSCG and with an **evidence-lesion** test. Comparing against the 40-clone monolith alone will confound capacity with composition.
3. **A minimal conjunctive arm is needed to answer the research question.** In this arm the intermediate symbols are expert-clone *pairs* with evidence $f^1(i)\,f^2(j)$, so the composition is a product of experts. It uses no attention, routing or deep gate. With experts of about $\sqrt{\text{GT}}$ capacity per observation, this output has exactly the capacity needed for level 23, so factorisation is *possible* but not imposed. I recommend adding it as arm 5, together with a product-of-experts readout as arm 2b.
4. **Grad-CSCG's objective cannot be reused unchanged.** `GradCSCG.evaluate` minimises EM's history-count surrogate $-\langle\lambda S+\kappa,\log T\rangle$ plus a window NLL. It recovers E-step counts from the identity $T\odot\nabla=-X$. That identity, and Fisher's identity behind the history term, hold only for a single HMM. A composed model has no expected-count sufficient statistics. The reusable parts are the log-space forward recursion, the deterministic-emission mask, the softmax-logit parameterisation, float64 and Keras-default Adam, carried boundary beliefs and the evaluation stack. Training becomes truncated BPTT over the same causal windows for *every* arm, including a re-trained monolithic baseline.
5. **The trained experts become clone-structured recurrent feature extractors.** Under a top-level prediction loss, nothing requires an expert's $T^k$ to be a good generative model of $x$. Each layer remains an exact causal filter *given its input*, but the stack is a conditional (input–output) model, not one HMM. Interpretability must be measured, for example with each expert's own predictive NLL, rather than assumed.

## 1. What exists (inspection findings)

| Component | Location | Relevance |
| --- | --- | --- |
| grad-CSCG | `src/mercury_runs/algorithms/cscg/torch_gradient.py::GradCSCG` (branches `integrate/cscg-jepa`, `jepa-10seed-p08`, …) | Logits $W\in\mathbb R^{A\times N\times N}$, $T=\mathrm{softmax}_\text{row}(W)$, init $W=\log T_0$, float64, Adam $(0.9,0.999,10^{-7})$. Objective = history counts + window NLL (Section 4 explains why the history term is not reusable). |
| Log-space forward recursion | `torch_gradient.batch_neg_log_likelihood` | Batched, length-masked, deterministic emission via `mask(obs)` with `NEG_INF=-1e10`, starting from a carried boundary log-belief. **This is the core primitive to generalise to soft evidence.** |
| JEPA data term (torch) | `GradCSCG.jepa_term` | $(1-\rho)\,\text{NLL}_{\text{1-step}}+\rho\,\overline{\mathrm{KL}}(q_u\,\|\,b_u^\top T_{a_u})$ with **detached** source beliefs $b_u$ and EMA-teacher targets $q_u$. |
| Online driver | `distillation.py::train_experiment` | Per-arrival loop, `CarriedFilter`, EMA teacher $\tau=2^{-1/h}$, smoothed teacher window, checkpoints and work counters. Interleaves the EM, legacy-penalty and gradcscg paths. **Deep-CSCG should not be added to this function.** |
| Runner and evaluation | `scripts/run_cscg_distillation_experiment.py` (`load_training`, `ground_truth_clone_allocation`, `evaluate_snapshot`), `scripts/analysis/cscg_distillation_matched_eval.py` | `evaluate_snapshot(T, n_clones, …)` decodes with the causal filter argmax and reports canonical action-TV, non-self TV, edge F1, purity, recall, clone utilisation and NLL in bits. It runs unchanged on each **expert**, which is a full CSCG over $x$. |
| Action alignment | throughout | `actions[u]` causes `observations[u+1]` (source-aligned). Keep this convention. |
| Initial tensor | runner l.610: `row_normalize(RandomState(seed).rand(A,N,N)+κ)` | Two experts initialised from the same seed are **identical**, and symmetric gradients would keep them identical. Use distinct sub-seeds. |

**Environment (per your instruction, levels 22 and 23).** Under the default `cardinal distance`, range-1 sensor, both rooms emit **9 observation symbols** (wall adjacency N/E/S/W) under **4 actions**.

* **Level 23 (primary):** the interior is 8×5 = 40 cells, made up of 4 corners, top and bottom edges of 6 cells each, left and right edges of 3 cells each, and an 18-cell (6×3) centre class. Ten seeds of `p0.3` trajectories exist at 2000 and 5000 steps, and `load_training` already takes 500, 1000, 2000 and 5000 as prefixes.
* **Level 22 (smoke):** the interior is 4×3 = 12 cells, the edge classes hold 1–2 cells and the centre holds 2. It has almost no aliasing and is useful for tests and plumbing only. Thirty seeds of 2000 steps are available.

## 2. Model

Write $x_t$ for the observation, $a_t$ for the action causing $x_t\to x_{t+1}$, and $C_k(x)$ for expert $k$'s clones of $x$. Expert $k\in\{1,2\}$ has $N_k$ clones and tensor $T^k=\mathrm{softmax}(W^k)$.

**Expert filtering** follows the existing recursion:

$$\log\tilde f^k_{t+1}=\mathrm{lse}_i\big(\log f^k_t(i)+\log T^{k,a_t}_{i\cdot}\big)+\log e^k_{x_{t+1}},\qquad f^k_{t+1}=\tilde f^k_{t+1}/\textstyle\sum\tilde f^k_{t+1}.$$

**Composition.** For uniform concatenation, $c_t=[\,f^1_t;\,f^2_t\,]/2$. For gated concatenation, $w_t=\mathrm{softmax}(V[f^1_t;f^2_t]+b)$ and $c_t=[\,w_{t,1}f^1_t;\,w_{t,2}f^2_t\,]$.

**Output CSCG.** Its symbols are the $N_1+N_2$ expert-clone identities, and $m_s$ output clones belong to symbol $s$. Output clone $j$ has symbol $\sigma(j)$ and tensor $U=\mathrm{softmax}(R)$. The output filter treats $c_t$ as **virtual (likelihood) evidence**:

$$\log\tilde g_{t+1}(j)=\mathrm{lse}_i\big(\log g_t(i)+\log U^{a_t}_{ij}\big)+\log c_{t+1}(\sigma(j)).$$

This changes one line of `batch_neg_log_likelihood`: the hard mask is replaced by the gathered soft log-evidence $\log c_{t+1}[\sigma]$. With one-hot $c$ it reduces exactly to the hard mask, which gives a regression test.

**Readout (parameter-free).** Each symbol $\sigma(j)$ is an expert clone with a deterministic observation $o(\sigma(j))$, so the output CSCG predicts the next observation natively:

$$p(x_{t+1}=x\mid\cdot)=\sum_j g_t(j)\sum_k U^{a_t}_{jk}\,\mathbf 1[o(\sigma(k))=x].$$

No readout parameters are needed. This is the same predictive the monolithic grad-CSCG optimises, so the loss $-\log p(x_{t+1})$ is comparable across arms.

## 3. Mathematical assessment

**3.1 Validity.** Virtual evidence is a valid potential: $c_{t+1}(\sigma(j))$ is nonzero only when $o(\sigma(j))=x_{t+1}$, because $f^k_{t+1}$ is supported on $C_k(x_{t+1})$. The output belief is therefore always supported on output clones of the current observation, and filtering is exactly $g\propto(\text{prediction})\odot\ell$. The loss is the prequential log-loss of $x$ under a causal predictive model, $\prod_t p(x_{t+1}\mid x_{\le t},a_{\le t})$, which is a proper scoring rule. It is **not** the marginal likelihood of a single joint HMM. The output's normaliser $\sum_j\tilde g(j)$ is not a likelihood of anything and must not be used as a loss: it is maximised trivially by peaking on high-$c$ symbols. Exact-posterior semantics hold within each layer, conditional on its inputs.

**3.2 Concatenation is OR.** The output likelihood of state $j$ depends on one expert only:

$$\ell_t(j)=\begin{cases}w_{t,1}f^1_t(\sigma(j)) & \sigma(j)\in\text{expert }1\\[2pt] w_{t,2}f^2_t(\sigma(j)) & \sigma(j)\in\text{expert }2.\end{cases}$$

The posterior is a mixture over "explained by expert 1" and "explained by expert 2" hypotheses. A peaked expert dominates the comparison, and the two experts' clones are compared on scales that share no semantics. Complementary information can only be integrated across time, for example when the output is in an expert-2 state at $t-1$ and moves into an expert-1 state at $t$. A model built this way is a switching model.

**3.3 The gate is a one-dimensional tilt.** Global constants cancel in normalisation, so only $w_{t,1}/w_{t,2}$ matters. Uniform weights $(1,1)$ and $(\tfrac12,\tfrac12)$ are identical. The gate adds an *evidence-dependent* prior over which block of output clones is active, and $U$ can already shift mass between the blocks as a function of the previous state and action. The gate's only extra degree of freedom is its dependence on the current beliefs. Expect at most a small difference between arms 3 and 4. Measure how much the gate actually varies over time before interpreting it.

**3.4 Capacity on level 23 (corrected at implementation).** The first draft gave each expert $\lceil\sqrt{\mathrm{GT}(x)}\rceil$ clones. That is wrong. Having $n_1n_2\ge\mathrm{GT}$ product symbols is *necessary but not sufficient*. Independently filtered experts can only carry codes that are Markov quotients of the room dynamics, in practice column and row. With 5 centre clones, an expert cannot track the 6 centre columns, so no exactly factorised solution exists. The implemented allocation (`deep_cscg.capacity_table`) is symmetric and assigns no roles: $n_k(x)=\max(\#\text{rows}(x),\#\text{cols}(x))$ for both experts. This is the smallest symmetric allocation in which either expert alone could carry a column or a row code. The runner refuses to start unless every class satisfies (i) product symbols ≥ cells, (ii) concatenation output clones ≥ cells and (iii) $n_k\ge$ rows and $n_k\ge$ cols.

| class | cells | rows×cols | $n_k$ | concat symbols | concat output ($m=2$) | product symbols |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| corners (×4) | 1 | 1×1 | 1 | 2 | 4 | 1 |
| top/bottom edge (×2) | 6 | 1×6 | 6 | 12 | 24 | 36 |
| left/right edge (×2) | 3 | 3×1 | 3 | 6 | 12 | 9 |
| centre | 18 | 3×6 | 6 | 12 | 24 | 36 |
| **total** | **40** | | **28** | **56** | **112** | **130** |

The product output has 130 symbols for 40 cells: a factorised code is reachable but not forced, and 90 symbols are spare. Concatenation needs $m=2$ (24 centre slots for 18 cells) and must rebuild the joint state itself.

**3.5 Parameter counts on level 23, as implemented** ($A=4$).

| arm | configuration | parameters |
| --- | --- | ---: |
| 1 `mono_gt` | monolith, GT allocation (40 clones) | 6,400 |
| 1′ `mono_matched` | monolith, product allocation plus clones until $AN^2$ ≤ arm 5 (135 clones) | 72,900 |
| 2 `readout_linear` | 2×28 experts + linear-softmax readout $A\times9\times56$ | 8,324 |
| 2b `readout_product` | 2×28 experts, Cartesian-product readout $p(x')\propto\sum_{(i,j)\text{ compatible}}\pi_1(i)\pi_2(j)=p_1(x')p_2(x')$ | 6,272 |
| 3 `concat_uniform` | 2×28 experts + output over 112 clones | 56,448 |
| 4 `concat_gated` | as 3 + gate $V\in\mathbb R^{2\times56}, b$ | 56,562 |
| 5 `product` | 2×28 experts + output over 130 pair symbols | 73,872 |

Arm 1′ is parameter-matched to arm 5 (99%). Arm 1 is approximately parameter-matched to arms 2 and 2b. Level 22 has 12 cells, 12 clones per expert and 18 product symbols, with $m=1$.

**3.6 Collapse and symmetry modes, with detectors.**

* (a) **Output ignores the experts** and becomes a monolith. Detect it with the evidence lesion: replace $f^k_t$ by uniform over $C_k(x_t)$ and measure ΔNLL.
* (b) **Expert collapse:** $f^k$ stays near uniform within $C_k(x)$. Detect it with expert belief entropy within each observation class and with $I(z^k;\text{position}\mid x)$.
* (c) **Redundancy:** experts equal up to a permutation. Detect it with $I(z^1;z^2\mid x)$ against $\min_k H(z^k\mid x)$.
* (d) **Gate saturation** or a constant gate.
* (e) **Symmetry:** identical initialisation keeps the experts identical. Distinct seeds break it, but the uniform arm can still drift towards (c).

## 4. Optimisation

**Why the existing objective does not transfer.** The online grad-CSCG objective $\bar G_t$ represents all history before the window by committed E-step counts $S_t$. That is legitimate for one HMM, because $\nabla\log p=\nabla Q$ at the E-step point. For $W^k$ inside a composed model, the gradient is not an expected count. There is no $S$ to commit, and `evaluate`'s read-off $C=-(\nabla_{\log T}\cdot M+\text{history})/\text{inc}$ has no meaning.

**Proposed regime (same for all arms).** Training uses truncated BPTT over the fixed training prefix $x_{0:N}$, $N\in\{500,1000,2000,5000\}$.

* Use contiguous windows of $W$ observations, with $W=41$ as in existing runs.
* Each layer starts a window from its **detached carried boundary belief**, refreshed causally from the previous window: the same convention as `boundary_log_belief`.
* The loss is the mean next-observation NLL over the window's transitions.
* Run several epochs with an equal number of Adam steps for every arm. Learning rate is swept over $\{10^{-3},10^{-2},10^{-1}\}$ and selected per arm on a held-out walk, never on test.
* Inference is strictly forward (filtering); no smoothing is used in the student.
* The monolithic baseline is re-trained under this regime. Existing online-EM and online-gradcscg results are reported as external references only.

**Gradient flow.** Gradients pass from the loss through $U$, then $c_t$, then $f^k_t$, which depends on $T^k$ across the window, and also into $V,b$. Zero belief entries sit at `NEG_INF` and receive zero gradient, the same as the existing mask. Log-evidence is computed as $\log w_k+\log f^k$ (log-softmax gate), so evidence is never exponentiated. Use float64 throughout, and raise `NumericalInstabilityError` on any non-finite loss or gradient, as `GradCSCG` does.

**Option to discuss, off by default.** One variant adds each expert's own predictive NLL to the loss, $\mathcal L=\mathcal L_\text{out}+\beta\sum_k\mathcal L_k$. This is not a specialisation loss: it is the objective each CSCG already has, and it keeps experts generative and interpretable. It also changes what the experts are, so start at $\beta=0$ and run $\beta=1$ as a single ablation if experts lose interpretability, as diagnosed by each expert's NLL.

## 5. CSCG–JEPA phase (after the NLL phase)

* Use one EMA teacher $\bar\theta=\tau\bar\theta+(1-\tau)\theta$ over **all** parameters $\{W^1,W^2,R,V,b\}$, with the existing $\tau=2^{-1/h}$.
* **Teacher target:** the teacher runs its experts causally (or smoothed, since the teacher may look ahead), then *smooths the output layer* over its window with virtual evidence. Forward–backward with evidence potentials is valid. The targets $q_u$ are output-clone marginals, consistent with "a single teacher, no per-expert targets".
* **Student term:** $\mathrm{KL}(q_u\,\|\,g_u^\top U_{a_u})$ restricted to output clones of $x_{u+1}$, the same form as `GradCSCG.jepa_term`.
* **Required deviation:** the existing code detaches the source beliefs $b_u$. If they stay detached, *no JEPA gradient reaches the experts or the gate*. Deep-CSCG must keep $g_u$, and hence the experts, attached. That reopens the standard JEPA collapse route: teacher and student agreeing on uninformative beliefs. Keep $\rho<1$ so that the observation NLL anchors the objective, and monitor target entropy and the evidence lesion.
* Clone identities between student and teacher are aligned by construction through the EMA, as in the existing design.

## 6. Implementation plan (smallest change set)

1. **`src/mercury_runs/algorithms/cscg/deep_cscg.py`** (new, about 250 lines, torch):
   * `soft_forward(log_T, log_belief0, log_evidence, A)` generalises `batch_neg_log_likelihood` by taking per-step log-evidence for each clone instead of the hard mask. It returns the per-step log-beliefs and the next-step log-predictive.
   * `ExpertCSCG` wraps `W`, `state_obs`, a hard-mask evidence function and a boundary.
   * `Composition` is one of `concat_uniform`, `concat_gated`, `product`, `product_gated`.
   * `DeepCSCG` composes experts, composition and output `R`/`symbol_of_clone`, plus the native readout. `ExpertsReadout` implements arm 2 (linear+softmax) and arm 2b (PoE).
   * `train_tbptt(model, x, a, window, epochs, lr, seed, checkpoints, callback)` returns snapshots: each expert's $T^k$, $U$, $V$ and work counters.
2. **Reuse, not change:** `torch_gradient.NEG_INF`, `boundary_log_belief`, the Adam settings and `NumericalInstabilityError`. Leave `distillation.train_experiment` untouched.
3. **`scripts/run_deep_cscg_experiment.py`** imports `load_training`, `ground_truth_clone_allocation` and `evaluate_snapshot` from the existing runner and writes the same `rows.json` layout per arm. Each expert is evaluated with `evaluate_snapshot` as-is.
4. **`scripts/analysis/deep_cscg_diagnostics.py`** decodes held-out walks and computes:
   * the output layer's canonical metrics (its argmax clone versus GT position, reusing `compute_transition_statistics` / `evaluate_transition_structure_canonical` on $U$);
   * MI and selectivity;
   * lesions, gate statistics and per-layer gradient norms;
   * per-clone spatial heatmaps.
5. **`tests/src/mercury_runs/test_deep_cscg.py`:**
   * `soft_forward` with one-hot evidence equals `batch_neg_log_likelihood` ($10^{-12}$);
   * with $m=1$ and one-hot experts, the output equals a monolithic CSCG;
   * soft-evidence filtering matches brute-force enumeration on a tiny model;
   * autodiff matches finite differences for all parameter groups;
   * filtering is causal (perturbing $x_{t+k}$ leaves $g_t$ unchanged);
   * gate weights of $(c,c)$ are invariant to $c$ (Section 3.3);
   * distinct expert seeds give distinct initial tensors.

## 7. Experimental design

**Arms.** 1 and 1′ (monolith: GT and capacity-matched), 2 (experts + linear readout), 2b (experts + PoE readout), 3 (concat-uniform), 4 (concat-gated), 5 (product output). An optional 5g adds a geometric gate to arm 5.

**Grid.**
* Level 23, `p0.3`, seeds 0–9, $N\in\{500,1000,2000,5000\}$, $W=41$, equal Adam steps per $N$ across arms.
* Level 22 runs at 3 seeds as a smoke pass first.
* Learning rate is chosen per arm on seed 0 with held-out walks, then frozen.

**Primary outcomes.** These are the existing held-out metrics with the evaluation protocol unchanged (`EVAL_WALKS=10`, length 500, `rand_prob=0.1`):
* held-out NLL in bits per symbol;
* for the top layer: canonical action-TV, non-self TV, edge F1, purity and recall.

Statistics are paired per seed (Wilcoxon), using the machinery of the existing seed report.

**Mapping research questions to contrasts.**

| question | contrast |
| --- | --- |
| Sample efficiency of composition | {3, 4, 5} vs 1′ (and 1) along $N$ |
| Complementarity under joint training | $I(z^1;\text{pos}\mid x)$, $I(z^2;\text{pos}\mid x)$, $I(z^1;z^2\mid x)$, and **synergy**: $I(z^1,z^2;\text{pos}\mid x)-\max_k I(z^k;\text{pos}\mid x)$; selectivity maps for row and column |
| Gating | 4 vs 3; gate entropy and variance over time; correlation of the gate with expert belief entropy |
| Second CSCG layer vs readout | 3/4/5 vs 2/2b |
| Selection vs composition | 3/4 vs 5; single-expert lesion ΔNLL (selection: one lesion is harmless; conjunction: both hurt) |
| Ambiguity resolution | top-layer purity minus the best expert's purity, restricted to centre-class time steps |
| Interpretability retained | each expert's own NLL and canonical metrics; top-layer edge F1 |

**Other diagnostics.**
* Gradient norms per parameter group: $\|\nabla W^k\|$, $\|\nabla R\|$, $\|\nabla V\|$.
* Collapse indicators: effective clone count $\exp H$ of occupancy per layer.
* Wall-clock time and parameter counts per arm.

## 8. Decisions taken and points to confirm

* **Environment:** levels 23 (primary) and 22 (smoke), as you instructed.
* **Expert capacity:** $\lceil\sqrt{\mathrm{GT}}\rceil$ per observation for each expert, using GT counts as an oracle only, the same as the existing `ground_truth` allocation. A uniform-allocation variant can follow.
* **Training regime:** offline multi-epoch TBPTT on fixed prefixes for every arm, rather than per-arrival online updates. Online Deep-CSCG would need a replacement for the count-based history term, which is a separate research question.
* **To confirm: arms 2b and 5.** They go beyond the original four arms, but without them the selection-versus-composition question cannot be answered. They add no routing, attention or deep gating.
* **To confirm: the expert-NLL auxiliary** ($\beta$, Section 4): off by default.

## 9. Deep-CSCG–JEPA with a fixed Cartesian product

Implementation: `src/mercury_runs/algorithms/cscg/deep_cscg_jepa.py`. Tests: `tests/src/mercury_runs/test_deep_cscg_jepa.py`.

**Notation for one transition $t\to t+1$, with $x = x_{t+1}$:**
* $p_k = f_k T_k[a_t]$ is the causal student prediction of expert $k$. The source belief is the *filtered* $f_t$; the established one-step-smoothed source would contain $x_{t+1}$.
* $q_k$ is the EMA teacher's smoothed posterior, supported on $C_k(x)$.
* $\tilde p_k = p_k|_{C_k(x)}$ is the student prediction restricted to $C_k(x)$ and renormalised.

| objective | definition | decomposition | coupling |
|---|---|---|---|
| mono | $\mathrm{KL}(q\,\|\,p)$ | $\mathrm{KL}(q\,\|\,\tilde p) - \log p(x)$ | — |
| unrestricted | $\mathrm{KL}(q_1\otimes q_2\,\|\,p_1\otimes p_2)$ | $\sum_k[\mathrm{KL}(q_k\,\|\,\tilde p_k) - \log p_k(x)]$ | none: exactly separable |
| compatible | $\mathrm{KL}(q_1\otimes q_2\,\|\,M(p_1\otimes p_2)/Z)$ | $\sum_k \mathrm{KL}(q_k\,\|\,\tilde p_k) - \log p_{\mathrm{PoE}}(x)$ | only through $Z=\sum_o p_1(o)p_2(o)$ |

* Every full-space latent KL contains the observation log-likelihood of its own predictive. Removing that term would require conditioning the student on $x_{t+1}$, which is target leakage.
* The teacher's joint distribution is a product, so the teacher adds no coupling.
* Under the within-observation perturbation test of Section 10.3, both fixed products have zero contextual coupling.

**Results** are in `results/diagnostics/deep_cscg_jepa_l23_v1/report_N5000/results.md`:
* JEPA improves the GT-sized monolith over its NLL twin.
* Unrestricted JEPA experts become near-exact, redundant row models.
* The compatible product behaves like the product-readout NLL arm.

## 10. Learnable latent composition (Deep-CSCG–JEPA, arms B–D)

Implementation: `src/mercury_runs/algorithms/cscg/deep_cscg_composition.py`. Tests: `tests/src/mercury_runs/test_deep_cscg_composition.py`. Runner: `scripts/run_deep_cscg_composition_experiment.py`.

**Conventions.** Beliefs are row vectors and maps are row-stochastic.
* The output vocabulary $V$ has a deterministic emission $e_J$. Each class $o$ receives $m(o)$ states:
  * **gt** — the GT-sized monolith allocation, $|V|=40$ at level 23;
  * **pairs** — the compatible-pair count $n_1(o)n_2(o)$, $|V|=130$.
* All composition logits are randomly initialised from the experts' initial-logit distribution. A uniform initialisation would already be the collapsed fixed point described in 10.2.
* The teacher is one EMA of every parameter, the composition included. The stochastic maps are averaged as probabilities, as the experts' $T$ are, and concatenation's $W, c$ as raw weights.

### 10.1 The three mechanisms

| arm | student $p^J$ (from $p_1,p_2$) | teacher $q^J$ (from $q_1,q_2$ on $C(x)$) | free parameters at level 23 (gt / pairs) |
|---|---|---|---|
| B mixture | $\tfrac12 p_1P_1+\tfrac12 p_2P_2$, with $P_k[i,\cdot]$ a distribution on $V_{e_k(i)}$ | same formula; automatically on $V_x$ | 404 / 1,412 |
| C bilinear | $c\,W$, where $c = M(p_1\otimes p_2)/Z$ over compatible pairs and $W[(i,j),\cdot]$ is a distribution on $V_{e(i)}$ | same formula; automatically on $V_x$ | 1,138 / 4,054 |
| D concat | $\mathrm{softmax}(W[p_1;p_2]+c)$ over all of $V$ | $\mathrm{softmax}(W_t[q_1;q_2]+c_t)$ restricted to $V_x$, i.e. conditioned on $x$ | 2,280 / 7,410 |

The experts have 6,272 parameters.
* **Probability validity.** All three outputs are valid distributions (tested).
* **Emission semantics.**
  * B and C preserve deterministic emission semantics exactly: each input clone, or compatible pair, maps only into its own class, so the composition never moves mass between observations.
  * D's emission is deterministic on $V$, but its observation distribution is produced by the projection itself, so it is not inherited from the experts.
* **Incompatible pairs in C.** C applies $W$ only to compatible pairs. Incompatible pairs have no consistent observation, so giving them output semantics would break emission compatibility. As a consequence, C with $W=I$ on the pair vocabulary is *exactly* the fixed compatible product (tested).

### 10.2 Implicit observation term and the collapse fixed point

Because $q^J$ is supported on $V_x$,
$$\mathrm{KL}(q^J\,\|\,p^J) = \underbrace{\mathrm{KL}(q^J\,\|\,p^J(\cdot\mid x))}_{\text{latent}} \;-\; \log p^J(x).$$

| arm | $p^J(x)$, the implicit observation likelihood | depends on composition parameters? |
|---|---|---|
| B | $\tfrac12(p_1(x)+p_2(x))$: equal-weight mixture of experts | **no** |
| C | $p_1(x)p_2(x)/\sum_o p_1(o)p_2(o)$: product of experts, the same term as `readout_product` | **no** |
| D | $\sum_{v\in V_x}\mathrm{softmax}(W[p_1;p_2]+c)_v$: a learned log-linear readout of the *predicted* beliefs | yes |

D's readout is a restricted `readout_linear`: $R[a] = W\,\mathrm{blockdiag}(T_1[a],T_2[a])^\top$ with no action-specific bias.

**Proposition (collapse is a global minimiser of the composition in B and C).**
* *Construction.* Fix any experts, and choose a composition constant within each class: $P_k[i,\cdot]=r_{e(i)}$, or $W[(i,j),\cdot]=r_{e(i)}$.
* *Latent term.* Then $p^J(\cdot\mid x) = q^J = r_x$, so the latent term is exactly 0, and the latent KL is non-negative.
* *Observation term.* The observation term does not depend on the composition.
* *Conclusion.* The collapsed map therefore minimises the loss over composition parameters for *every* expert configuration.
* *What remains.* At that point the loss is the pure mixture NLL for B, or the pure PoE NLL for C. **Collapsed C is exactly the `readout_product` NLL objective.**
* *Concatenation.* For D, rows that are equal within each block give the same zero latent term. The remaining loss is the learned-readout NLL, still a contextual observation model.

Nothing in the objective opposes this collapse; only the training dynamics can avoid it (EMA lag, random initialisation, finite optimisation). This is the representational-collapse mechanism that the brief anticipated, and §7 of the brief makes it the primary diagnostic: within-class output utilisation, effective rank and row cosine of the point maps, and expert ablations.

The fixed products are different. Their latent terms live in the expert spaces, so collapse there means the experts themselves losing context, and the observation term penalises that.

### 10.3 Contextual coupling (stronger test)

**Test.** Redistribute expert 2's belief *within* observation classes at random, keeping its class marginals fixed, then measure the relative change of $\partial L/\partial \log p_1$. Two variants: perturb the student prediction $p_2$, or perturb the teacher target $q_2$.

| composition | student-side | teacher-side | why |
|---|---|---|---|
| unrestricted product | 0 | 0 | separable |
| compatible product | 0 | 0 | coupling through $Z$ depends only on $p_2(o)$ |
| B, C (generic) | > 0 | > 0 | $p^J(v)$ and $q^J(v)$ mix the experts' within-class distributions |
| B, C collapsed | 0 | 0 | the output depends only on class marginals |
| D (generic) | > 0 | > 0 | |
| D collapsed within blocks | > 0 | 0 | the learned observation readout still sees within-class structure |

All entries are verified to $10^{-12}$ in the tests. The same measurement is recorded on each trained model, on held-out transitions, together with the compatible-product reference on the same experts.

### 10.4 Redundancy and equivalences

* **B is not equivalent to D.**
  * B is linear (arithmetic) pooling, a mixture.
  * D is log-linear pooling: on point beliefs $(e_i,e_j)$ it gives $\propto \exp(W_{:i}+W_{:j}+c)$, a *product* of two per-clone distributions.
  * They coincide only in degenerate cases: a single expert with point beliefs, $W_{:i}=\log P_k[i,\cdot]$.
  * On point beliefs, D equals C with a rank-structured $W[(i,j),v]\propto u_i(v)w_j(v)$. On soft beliefs C averages over pairs, while D takes a geometric mean within each expert.
  * Hence B, C and D are three distinct poolings (mixture, bilinear expectation, product of experts), and all three are kept.
* **Collapsed C equals the `readout_product` NLL objective,** and identity C equals the compatible-product JEPA. These are the two existing controls, recovered as special cases.

### 10.5 Many-to-one maps and indistinguishability

All three compositions allow:
* constant outputs within a class (10.2);
* ignoring one expert entirely: in B, $P_2[i,\cdot]=r_{e(i)}$; in C, $W[(i,j),\cdot]=f(i)$; in D, $W_{:,2}=0;$
* mapping different expert states to identical outputs.

None of these is penalised. The ablation and point-map diagnostics measure whether they occur.

### 10.6 Induced transition operator

Write the linear state as $s$ and $b^J=s\,\Pi$. Two cases:
* **B:** $s=[b_1,b_2]$, $\Pi=\tfrac12[P_1;P_2]$ and $D_a=\mathrm{blockdiag}(T_1[a],T_2[a])$.
* **C:** $s$ is the compatibility-conditioned pair joint, and $D_a$ is the conditioned pair tensor, exact for point pairs.

**Existence condition.** A fixed composed operator exists iff $D_a\Pi=\Pi A_a$ (lumpability). This is the brief's $W T_{\text{joint}}^{a\top}=A^{a\top}W$ written in row convention.
* *Injective case.* If $\Pi$ has full row rank (B with pairs vocabulary: 56 inputs and 130 outputs), an exact operator always exists, $A_a=\Pi^+D_a\Pi$. It may have negative entries, so it need not be stochastic.
* *Compressive case.* Otherwise (gt vocabulary, or C with $|V|<130$) an exact operator exists only if the map lumps exactly.

**What we report:**
* the least-squares $A_a$;
* the relative residual $\|\Pi A_a-D_a\Pi\|/\|D_a\Pi\|$;
* the negative mass;
* the row-stochastic projection (**induced dynamics**), scored with the canonical evaluator.

**Filtering caveat.** Two further differences from a true HMM filter:
* In B, the composed sequence is still not an HMM filter: conditioning each expert separately keeps the mixture weights at $\tfrac12$, whereas Bayesian conditioning of the mixture would reweight them by $p_k(x)$.
* In C, conditioning commutes with the product, so the composed sequence is $W$ applied to the exact filter of the joint HMM.

D is nonlinear and has no induced operator.

**For every arm we also report:**
* **empirical dynamics** — a soft transition model of the composed beliefs, estimated on the separate calibration walks;
* **propagated dynamics** — open-loop predictions made by propagating the expert beliefs and composing afterwards.

The expert tensors and their raw Cartesian product are evaluated exactly as in Phases 3–4. No learned output CSCG is added.

### 10.7 Results (level 23, N = 5000, seeds 0–2)

Full findings are in `results/diagnostics/deep_cscg_composition_l23_v1/report_N5000/FINDINGS.md`, with tables in `results.md` in the same folder.

* **Physical fidelity.** No learned composition improves physical fidelity. Composed-representation TV is 0.71–0.85, against 0.50–0.53 for the experts' own conditioned joint, 0.38 for the GT JEPA monolith and 0.30 for the matched JEPA monolith.
* **Contextual coupling.** It is genuine (within-observation test: 0.1–1.1, against exactly 0 for the fixed products), but it does not produce complementary experts. No arm learns column dynamics.
* **B (mixture).** The latent KL goes to about 0.01 nats. Pooling blurs context, leaving 0.04 information beyond the observation. The experts stay redundant row models.
* **C (bilinear).** It matches the product-readout NLL and halves expert redundancy (0.17 against 0.35–0.39). The experts stay row models, and the composed state loses most of their information.
* **D (concat).** The projection takes over observation prediction and the row abstraction. The experts lose their dynamics, output utilisation falls to 0.29–0.50, and open-loop prediction is at chance.
* **Answers to the research questions.** Fixed composition is not the main cause of redundancy. Learnable composition introduces new collapse and information-loss routes, and the JEPA monolith beats every composed arm.

## 11. CSCG composer (recursive contextualisation)

Implementation: `src/mercury_runs/algorithms/cscg/deep_cscg_composer.py`. Tests: `tests/src/mercury_runs/test_deep_cscg_composer.py` (20). Runner: `scripts/run_deep_cscg_composer_experiment.py`.

No continuous-CSCG implementation existed in the repository. This section implements the brief's formulation, $z\to y\to h$ with a fixed clone-to-prototype map, on the grad-CSCG layer conventions:

* **Composer input.** It sees $h_t=[b^{(1)}_t;b^{(2)}_t]$, the experts' *filtered* beliefs, which incorporate $x_{\le t}$.
* **Filtering.** $b^c_t=\mathrm{Norm}[T_c[a_{t-1}]^\top b^c_{t-1}\odot \ell_t(e_c(\cdot))\odot M_t]$.
* **Student prediction.** $p_{t+1}=T_c[a_t]^\top b^c_t$, computed before $x_{t+1}$ or $h_{t+1}$ is seen.
* **Teacher.** The teacher composer runs forward-backward over the window plus 39 lookahead steps. Its evidence comes from the teacher experts' filtered beliefs: filtered, not smoothed, to avoid counting the same observations twice.
* **EMA.** One EMA covers all parameters: experts' and composer's $T$ as probabilities, prototype means as probabilities, so the EMA stays on the simplex.

| arm | kind | clones | prototypes (level 23) | evidence | raw mask |
|---|---|---|---|---|---|
| 6 | pair_product | 130 (one per compatible pair) | — | $b_1(i)\,b_2(j)$ | yes |
| 7 | gaussian_obs | 40 (GT allocation) | 9 (one per class) | Gaussian | yes |
| 8 | gaussian_obs | 40 | 23 $=\sum\lceil \mathrm{GT}/2\rceil$, about 2 clones per prototype in every aliased class, round-robin | Gaussian | yes |
| 9 | gaussian_free | 40 | 23, round-robin, no class | Gaussian | no |

* **Prototype parameterisation.** In the raw-anchored arms, each prototype mean is two softmax blocks restricted to the expert clones of the prototype's class. That restriction is the support of every filtered expert belief in the class. In the unconstrained arm, each block is a softmax over the full simplex.
* **Bandwidth.** $\sigma^2=0.5$, fixed. The squared distance between points in $h$-space is at most 4, so the log-evidence spans $[-4,0]$ nats.
* **Initialisation.** Composer transitions use the experts' initial-logit distribution. Prototype logits are random. No ground-truth cell, row or column information is used. Arm 8's prototype allocation uses the GT cell counts per class, the same oracle that sizes the GT monolith.

### 11.1 Mathematical assessment

1. **Gaussian evidence is a tied log-linear map.**
   * It decomposes as $-\|h-\mu_m\|^2/2\sigma^2 = (\mu_{m1}\!\cdot b_1+\mu_{m2}\!\cdot b_2)/\sigma^2-\|\mu_m\|^2/2\sigma^2-\|h\|^2/2\sigma^2$, and the last term cancels in normalisation (tested).
   * Per step, the evidence is therefore $\exp(W h+c)$ with rows $W_m=\mu_m/\sigma^2$ confined to the belief simplices and the bias tied to the norm, shared by all clones of a prototype.
   * It is a product of per-expert factors $\exp(\mu_{m1}\cdot b_1/\sigma^2)\exp(\mu_{m2}\cdot b_2/\sigma^2)$: the same log-linear pooling family as §10's concatenation arm.
   * With a uniform prior and a single step, the composer *is* a constrained concatenation projection. Any difference from §10 must come from the recurrent prior, prototype tying and the mask, not from the Gaussian form.
2. **The objective is not separable across experts.**
   * The composer posterior normalises over the product of both experts' factors and then propagates through $T_c$, so $\partial L/\partial b_1$ depends on $b_2$.
   * The within-class perturbation test of §10.3 gives a coupling greater than 0 for arms 6, 8 and 9 (tested).
3. **With one prototype per class, the composer is exactly a monolith.**
   * All clones of the observed class receive identical evidence, so after the mask the posterior is independent of $h$.
   * The composer reduces *exactly* to a 40-clone CSCG on raw observations (tested against `filter_walk`).
   * The experts and prototypes receive **zero gradient** (tested).
   * Arm 7 is therefore a JEPA monolith with untrained experts attached. It is the deterministic-emission control.
4. **Prototype tying.** Clones sharing a prototype receive identical evidence and are distinguished only by the transition prior, which is the CSCG principle. With $m(o)$ prototypes per class, continuous evidence can split a class into at most $m(o)$ groups at each step; recurrence must do the rest.
5. **Degenerate solutions.**
   * *Arm 8.* Prototypes of a class that coincide make arm 8 collapse to arm 7: a raw-observation CSCG that ignores the experts. This is *not* a zero-loss state, because the latent and raw-observation terms remain. It is the "composer does all the inference" route, and it removes the gradient to the experts.
   * *Arm 9.* Constant evidence gives a teacher posterior equal to the student's predictive, so KL = 0. **Global collapse is a zero-loss minimiser.**
   * *Arm 6.* Evidence is the experts' own beliefs, so it cannot be ignored, but the composer can learn a near-identity $T_c$ that copies the expert product.
6. **The composer can become independent of its inputs.** This happens in arms 7–9 whenever prototypes coincide within a class (7, 8) or globally (9).
7. **Implicit observation terms.**
   * *Arms 6–8.* $q$ is supported on $C_c(x_{t+1})$, so $\mathrm{KL}=\mathrm{KL}(q\|p(\cdot|x))-\log p^c(x_{t+1})$, where $p^c(x)=\sum_{k:o_c(k)=x}p(k)$ is the composer's own raw-observation predictive. A composer NLL is therefore defined.
   * *Arm 9.* No raw-observation term and no raw NLL. The loss is a plain KL between distributions over unanchored clones.
8. **Where the experts' gradient comes from.** It flows only through the composer evidence in arms 6–9. No term asks an expert to predict anything itself. Its transition matrix is shaped only insofar as its *filtered* beliefs, which depend on $T_k$ through filtering, help the composer.

### 11.2 Results (level 23, N = 5000, seeds 0–2)

Full findings are in `results/diagnostics/deep_cscg_composer_l23_v1/report_N5000/FINDINGS.md`.

* **Top transition TV.** No composer arm beats the JEPA monoliths (0.384 GT, 0.296 matched):
  * arm 7: 0.435;
  * arm 9: 0.577;
  * arm 8: 0.712;
  * arm 6: 0.741.
* **Arm 7 is exactly a monolith.** It behaves as derived, with zero gradient to the experts.
* **Arm 8 is worse than arm 7 on every metric.** Its experts receive about 5 times less gradient than under the fixed products and stay near-random (transition-row entropy 3.5 bits; TV 0.94; no abstraction identified).
* **The composer does all the inference.** Lesioning both experts changes its beliefs by only 0.00–0.16 TV and costs 0.00–0.05 information.
* **Arm 9 shows prototype collapse** (3.7 indistinguishable pairs on average).
* **Open-loop variants.** Full-stack open loop is worse than composer-only.
* **No column dynamics in any arm.**
* **Untested factor.** The evidence bandwidth (σ² = 0.5, fixed) is the main untested factor limiting credit to the experts.

## 12. Continuous CSCG composer under observation NLL

The architecture is §11's observation-constrained continuous composer, unchanged: capacities, initialisations, prototype allocation, σ² = 0.5, data, windows and optimiser are all the same. Only the objective differs: the composer's causal next-observation NLL replaces the composer-latent JEPA.

$$\mathcal L_{\rm NLL} = -\frac1N\sum_t \log \sum_{k:\,o_c(k)=x_{t+1}} \big(T_c^{a_t\top} b^c_t\big)(k),\qquad
b^c_t = {\rm Norm}\big[(T_c^{a_{t-1}\top} b^c_{t-1})\odot \ell^c_t\odot M_t\big].$$

* **No leakage.** Here $b^c_t$ is built from expert beliefs that have seen only $x_{\le t}$, and the prediction is formed before any layer sees $x_{t+1}$ (tested).
* **No teacher.** There is no teacher, no EMA and no stop-gradient. Beliefs are detached only at TBPTT window boundaries, as in every NLL arm.

### 12.1 Mathematical points

1. **Relation to JEPA.**
   * By §11.1(6), the raw-anchored JEPA loss is the composer's own raw-observation NLL plus a within-class latent KL against the EMA teacher's smoothed posterior.
   * NLL keeps only the first term.
   * Under NLL the within-class allocation of the predicted composer belief matters only through its effect on future observation predictions. Under JEPA it is additionally pulled towards a moving target that the experts' evidence itself shapes.
2. **The one-prototype control is exactly a monolith under both objectives.**
   * With one prototype per class, the evidence is constant within each class and cancels in Norm. The composer is then the monolith whose logits it carries, and the experts and prototypes receive exactly zero gradient.
   * To remove the §11 initialisation confound, the monolith control is initialised with the composer's logits (`initial_logits([seed, 0])`).
   * Losses and transition gradients agree to 1e-12 (NLL) and 1e-10 (JEPA) in the tests, and held-out NLL after full training agrees to about 1e-17 bits at level 22.
3. **Degenerate solution.**
   * If the prototypes of a class coincide, or the experts' beliefs carry no within-class information, the composer reduces to the 40-clone monolith.
   * Under NLL that is not a zero-loss solution; it is simply the monolith optimum. Unlike the unconstrained JEPA arm, NLL has no collapse incentive, but it also has no incentive to use the experts unless their context improves observation prediction beyond what the composer's own recurrence achieves.
   * When the prototypes coincide, the experts' gradient vanishes too, so that region is a plateau.
4. **Expert gradient path.** The only path is $\partial \mathcal L/\partial b^c_t \cdot \partial b^c_t/\partial h_t$. Its size is bounded by the within-class evidence contrast, $\max-\min$ of $\|h-\mu_m\|^2/2\sigma^2 \le 2$ nats per expert block at σ² = 0.5. That contrast is reported as the within-class prototype LLR range.
5. **Observation-only control (6c).**
   * Replacing both experts by observation-only beliefs makes $h_t$ a function of $x_t$ alone.
   * The evidence becomes a learned, observation-dependent multiplicative weight on each composer clone: a fixed non-uniform within-class emission.
   * Because the recurrent prior varies, such weights are not removed by normalisation. The control therefore has slightly more freedom than the monolith, but no access to contextual expert information.
   * Arm 6 only demonstrates functional use of the experts' context if it beats 6c.
6. **Arm 4 is the existing NLL `product` arm.**
   * The Deep-CSCG `product` arm has the same evidence $b_1(i)b_2(j)$, raw mask, clone order and `[seed, 0]` output initialisation as the pair-product composer.
   * Its NLL is identical (tested), so the existing checkpoints are reused, and the evaluator wraps it as a composer for lesions, full-stack open loop and evidence diagnostics.
7. **Parameter matching.**
   * Arm 6 has 3,136 + 3,136 (experts) + 6,400 (composer T) + 212 (prototype logits) = 12,884 parameters.
   * The composer-matched monolith has 56 clones (12,544 parameters). Clones are added from the GT allocation to the class with most cells per clone, ties going to more cells.
   * The existing 135-clone monolith remains the match for the pair-based arms.

### 12.2 Results (level 23, N = 5000, seeds 0–2)

Full findings are in `results/diagnostics/deep_cscg_composer_nll_l23_v1/report_N5000/FINDINGS.md`.

* **Exact controls.** The one-prototype composer equals its matched-initialisation monolith exactly under both NLL and JEPA.
* **Arm 6 under NLL is worse than both monolith controls on every seed:**
  * held-out NLL 0.257 against 0.175 (monolith-equivalent) and 0.168 (composer-matched monolith);
  * action TV 0.698 against 0.488 and 0.465.
* **Observation-only control.** Arm 6 is no better than its own observation-only expert control (NLL 0.254, TV 0.646).
* **Experts stay near-random under NLL:** expert TV 0.92–0.97, no abstraction identified.
* **NLL strengthens evidence use but not usefulness.** Evidence moves the composer about 5 times more than under JEPA, and lesions cost 0.09 bits, but the dynamics are unchanged under lesions.
* **Conclusion.** The failure persists under externally grounded prediction, which points to how responsibility is allocated across layers in the architecture rather than to the objective.

## 13. Continuous composer with Cartesian-product input

The composer kind `gaussian_obs_prod` replaces the concatenated input with $h_t=b^{(1)}_t\otimes b^{(2)}_t$; everything else is the §11/§12 composer.

### 13.1 Mathematical points

* **Compatible pairs only.** Both experts' filtered beliefs are supported on clones of the current observation class, so the product is supported on $C_1(x_t)\times C_2(x_t)$. Storing the compatible pairs (130 at level 23) is therefore the full product, with no approximation (tested).
* **Bilinear evidence.** Expanding $\|h-\mu_m\|^2$:
  $$\log\ell_t(m) = \frac{b^{(1)\top}W_m b^{(2)}}{\sigma^2} - \frac{\|\mu_m\|^2}{2\sigma^2} - \frac{\|b^{(1)}\|^2\|b^{(2)}\|^2}{2\sigma^2},\qquad W_m[i,j]=\mu_m(i,j).$$
  The last term is shared by all prototypes and cancels. The evidence is bilinear in the two experts' beliefs, which the concatenated composer cannot express (there it is additive, §11.1). The product contains no information beyond $(b^{(1)}, b^{(2)})$.
* **Prototype parameterisation.** Each prototype is a probability vector over the compatible pairs of its class (a softmax over that block). Like $h$, it is a distribution over clone pairs. It is not constrained to be a product of marginals, so $W_m$ can be any non-negative matrix with unit sum on the class block.
* **Weaker evidence at the same σ².**
  * Product beliefs have smaller norms ($\|h\|=\|b^{(1)}\|\,\|b^{(2)}\|$) and smaller within-class distances.
  * At initialisation, at level 23 with σ² = 0.5, the within-class prototype LLR range is 0.069 times that of the concatenated composer, and the experts' gradients are 5–7 times smaller.
  * The matched arm sets σ² = 0.0346 from these statistics alone.
* **One prototype per class still reduces exactly to the monolith** (tested).

### 13.2 Results (level 23, N = 5000, seeds 0–2)

Full findings are in `results/diagnostics/deep_cscg_pcomposer_l23_v1/report_N5000/FINDINGS.md`.

* **Product against concatenation.** At σ² = 0.5, product input beats concatenation on every seed under both objectives: action TV 0.568 against 0.698 (NLL objective), and 0.607 against 0.712 (JEPA objective).
* **The gain isn't expert context.**
  * An observation-only control with the same product geometry and σ² is as good or better (TV 0.527).
  * The composer remains worse than the monolith-equivalent control (0.488) and the 56-clone monolith (0.465) on every seed.
* **The experts stay near-random:** TV 0.91, no abstraction identified.
* **Matched bandwidth (σ² = 0.0346) makes the composer depend strongly on the experts and degrades it:** action TV 0.82, worse than its own observation-only control.
* **Full-stack open loop** nearly matches composer-only at σ² = 0.5, but never exceeds it.
* **Conclusion.** Additive evidence is not the cause of the failure.

## 14. Pretrained factorised row and column experts

Diagnostic study isolating dynamical representation learning from composition
(`deep_cscg_factor.py`, `run_deep_cscg_factor_experiment.py`, `analysis/deep_cscg_factor_eval.py`,
`analysis/deep_cscg_factor_report.py`, `analysis/deep_cscg_factor_pretrain_diag.py`).

**Sensory channels.** In the open rectangles (levels 22, 23) the raw observation is the wall pattern
$x=(N,E,S,W)$ (1 = open). Two channels are projected from it:
$r(x)\in\{0,1,2\}$ = north boundary ($N=0$), interior, south boundary ($S=0$);
$c(x)\in\{0,1,2\}$ = west boundary ($W=0$), interior, east boundary ($E=0$).
No cell has walls on both sides of an axis, and $x\mapsto(r(x),c(x))$ is a bijection onto the 9 raw classes.

**Experts.** Expert $k$ is a grad-CSCG over its channel vocabulary with clone emission $o_k(j)\in\{0,1,2\}$ and
one clone per distinct coordinate carrying that class (level 23: row $[1,3,1]$, column $[1,6,1]$; level 22:
$[1,1,1]$, $[1,2,1]$). Its observation mask is indexed by the raw observation,
$M_k[x,j]=0$ iff $o_k(j)=\mathrm{ch}_k(x)$, so filtering is unchanged:
$b_{k,t+1}\propto \big(T_k^{a_t\top} b_{k,t}\big)\odot \exp M_k[x_{t+1}]$. All four actions act on both experts.

**Pretraining.** Each expert alone minimises the established causal next-observation NLL on its channel projection
$\mathrm{ch}_k(x_{1:N})$ of the same $N$-step trajectory (same windows, segments, optimiser, 120 epochs), from the
logits used by the random-expert arm ($[\text{seed},k]$). No coordinates, states, transitions or labels are used.

**Joint expert model (no composer).** $b_t=b_{\text{row},t}\otimes b_{\text{col},t}$,
$T^a=T^a_{\text{row}}\otimes T^a_{\text{col}}$ (40 joint states from 13 clones at level 23). Observation readout
$$p(x_{t+1}=x)=p_{\text{row}}(r(x))\,p_{\text{col}}(c(x)),\qquad
p_k(o)=\sum_{j:o_k(j)=o}\big(T_k^{a_t\top}b_{k,t}\big)_j .$$
Because the channel map is a bijection this is normalised over the raw vocabulary and equals the marginal of the
Kronecker prediction over joint states compatible with $x$ (tested); the same-observation mask and the
product-of-experts renormalisation of §§4–13 (experts over the *same* vocabulary) do not apply.

**Oracle experts.** $T_{\text{row}}^a[u,v]$ = probability of row $v$ after action $a$ from row $u$ (averaged over the
cells of row $u$; exact here), and likewise for columns; $T_{\text{row}}\otimes T_{\text{col}}=T_{\text{cell}}$
exactly (tested). The oracle experts are filtered causally from observations; ground-truth position is never used.

**Composer.** Unchanged (§§12–13): 40 clones, 23 Gaussian prototypes ($\sigma^2=0.5$), deterministic
clone→prototype map, full-observation anchoring, action-conditioned $T$, causal filtering, NLL objective only.
Expert compatibility is passed explicitly as $C_k[x,j]=\mathbb 1[o_k(j)=\mathrm{ch}_k(x)]$:
concatenation prototypes for raw class $x$ live on $\{j:C_1[x,j]\}\times\{j:C_2[x,j]\}$ blocks;
product input uses every pair $(i,j)$ with $C_1[x,i]C_2[x,j]=1$ for some $x$ — 40 pairs, one per cell — and is
tested equal to the full Cartesian product of beliefs. With the default compatibility ($o_k(j)=x$) the earlier
composers are reproduced exactly.

**Arms.** A random experts end to end; A2 same with 2× epochs (optimisation-budget control); B pretrained frozen;
C pretrained end to end; D pretrained, frozen for epochs 1–60 then unfrozen (fixed in advance); E oracle frozen;
F observation-only experts; each with concatenation and product input; plus a monolith parameter-matched to the
factor composer (41 clones, 6,724 parameters vs. 6,903 total for the concatenation composer). Frozen experts receive
no gradient (tested); unfrozen experts receive the composer-NLL gradient through expert filtering only.

**Transition fidelity (evaluation-only follow-up; `report_N5000/dynamics.md`).**

| model | canonical TV |
|---|---|
| Four-expert pretrained product | 0.223 (0.243 / 0.221 / 0.206) |
| GT-sized JEPA monolith | 0.384 |
| GT-sized NLL monolith | 0.498 |
| Best composer: pretrained, K = 40, 480 epochs | 0.443 |
| Oracle composer, K = 40, 480 epochs | 0.518 |

- The four-expert pretrained product beats every monolith on every seed. Its NLL advantage over the JEPA monolith,
  by contrast, holds on 1/3 seeds.
- The composer's own transition TV improves from 120 to 480 epochs in all arms. It does not depend on input quality:
  the observation-only K = 40 composer scores 0.502. No composer is on any TV frontier.
- Full-stack decoded dynamics and localisation hardly change for pretrained and oracle stacks. The 120 → 480 gain is
  mainly the composer's own operator and prediction, not system-level dynamics.
- East-expert TV is still falling at 960 pretraining epochs (0.473 → 0.221, 3/3 seeds), while sensor NLL changes
  much less. This is the only measured case of continued dynamical learning at the end of the budget.

**Limitations.** Three seeds; one environment in which cell dynamics factorise exactly; the sensory factorisation is
given, not discovered; the composer is trained for the established 120 epochs, which is not converged for any arm
(training NLL still falling at epoch 120; a 4×-epoch diagnostic is reported separately and is not part of the
pre-registered comparison); the column-expert failures on seeds 0 and 2 are retained (no retrospective selection).

## 15. Multiplicative log-space composition (Factorised CSCG–JEPA, no composer)

Study of a parameter-free, non-separable composition of the two jointly trained full-observation experts
(`deep_cscg_logint.py`; objective `logint` in `deep_cscg_jepa.py`; arms `jepa_logint_l<λ>`, `jepa_temp_l<λ>`;
`analysis/deep_cscg_logint_{eval,temperature,benchmark,report}.py`).

**Composition.** With $u=\log p^{(1)}$, $v=\log p^{(2)}$ (expert predictive or posterior distributions over clones),
$$s_{ij}=\frac{u_i+v_j-\lambda u_iv_j}{\tau},\qquad q_{ij}=\frac{e^{s_{ij}}}{\sum_{kl}e^{s_{kl}}},
\qquad F_{\lambda,\tau}(p^{(1)},p^{(2)})=q .$$
$\lambda=0,\tau=1$ gives $q=p^{(1)}\otimes p^{(2)}$ exactly ($\sum p^{(1)}p^{(2)}=1$); $\lambda=0,\tau<1$ is the
factorisable temperature control. A structural zero (log-probability at the finite mask value) removes every pair
containing it (score $-\infty$); products of two masked values are never formed.

**What the interaction favours.** For $\tau=1$,
$$q(j\mid i)\propto \big(p^{(2)}_j\big)^{1-\lambda u_i},\qquad q(i\mid j)\propto \big(p^{(1)}_i\big)^{1-\lambda v_j},$$
and $1-\lambda u_i\ge 1$. Each expert's distribution is tempered (sharpened) by an exponent that grows with the
*improbability* of the partner state; a certain partner state ($u_i=0$) leaves it unchanged. The induced dependence
$I_q(Z_1;Z_2)=\mathrm{KL}(q\,\|\,q_1\otimes q_2)>0$ is a function of the two confidence profiles only — it does not
refer to clone identity or context — and the coupled marginals are sharper than the experts'
($q_1(i)\propto p^{(1)}_i\sum_j (p^{(2)}_j)^{1-\lambda u_i}$, the sum decreasing in $-u_i$). Statistical dependence
therefore need not mean complementary contextual representation.

**Objective.** Pure JEPA, $\mathcal L=\mathrm{KL}\big(\mathrm{sg}[F(b^{(1),T}_{t+1},b^{(2),T}_{t+1})]\,\big\|\,
F(p^{(1),S}_{t+1},p^{(2),S}_{t+1})\big)$ with the existing EMA teacher (long-context smoothing) and causal student
($p^{(k),S}_{t+1}=T_k^{a_t\top}b^{(k),S}_t$, no $x_{t+1}$), evaluated on the teacher's support (unrestricted joint
support for the student). Gradients ($\tau=1$; $q^S,q^T$ student and teacher couplings):
$$\frac{\partial\mathcal L}{\partial s_{ij}}=q^S_{ij}-q^T_{ij},\qquad
\frac{\partial\mathcal L}{\partial u_i}=\sum_j (q^S_{ij}-q^T_{ij})(1-\lambda v_j),$$
$$\frac{\partial^2\mathcal L}{\partial u_i\partial v_j}=-\lambda(q^S_{ij}-q^T_{ij})
+\sum_{l}\frac{\partial q^S_{il}}{\partial v_j}(1-\lambda v_l) .$$
The score $s$ is non-separable whenever $\lambda\ne0$ ($\partial^2 s_{ij}/\partial u_i\partial v_j=-\lambda$); the
objective is non-separable because the gradient reaching expert 1 depends on expert 2's whole log-distribution
through both the $(1-\lambda v_j)$ weights and the shared normaliser in $q^S$. At $\lambda=0$ the gradient is
$p^{(1)}-q^{(1),T}$ (independent of expert 2). The normaliser's mixed term $-p^{(1)}_ip^{(2)}_j$ at $\lambda=0$ is
orthogonal to the tangent space of normalised distributions, so the parameter gradients equal those of the
unrestricted product objective exactly (tested: loss, gradients and trajectories to $10^{-12}$; trained level-23
tensors to $\sim10^{-14}$). At teacher = student the gradient vanishes for every $\lambda$, so coupling is tested
away from that point.

**Observation readout.** The coupled joint puts mass on incompatible pairs; held-out NLL uses its
compatibility-conditioned readout $p(x)\propto\sum_{i,j\in C(x)}q_{ij}$, which is the product-of-experts readout at
$\lambda=0$.

**Dynamics versus readout.** The experts still define the independent operator $T_1^a\otimes T_2^a$ (and its
compatibility-conditioned version), but $F$ is applied to beliefs, not to the operator: the coupled distribution is
not propagated by any fixed joint Markov matrix. Native open-loop prediction propagates each expert through $T_k$
and composes at the horizon; transition metrics of the coupled beliefs use their empirical (calibration) operator and
are reported separately from those of the independent operator.

**Temperature control.** For each trained $\lambda$ arm, $\tau$ is chosen (bisection) so that the tempered
factorisable product of that model's own one-step predictions on its training trajectory has the same mean entropy
as $F_\lambda$ of those predictions; the control is then trained from the same initialisation. Only training data are
used.

**Protocol.** Level 22 validation (p = 0.3, N = 2000); level 23, p = 0.8, N = 5000, seeds 0–2, established optimiser,
TBPTT, EMA teacher and evaluation walks; arms A (`jepa_unrestricted`) and B (`jepa_compatible`) reused from
`deep_cscg_jepa_l23_v1` after verifying that $\lambda=0$ reproduces A.

## 16. Underallocated continuous composer (Phase 12)

**Question.** Every continuous composer before Phase 12 had 40 clones, one per physical cell of level 23, so it
could represent the whole environment without the experts. Phase 12 keeps the Phase 10 architecture (row expert
over the N/S channel with 5 clones, column expert over the E/W channel with 8 clones, continuous Gaussian composer
over concatenated expert beliefs, $\sigma^2=0.5$, raw-observation anchoring, composer next-observation NLL only) and
reduces only the composer's clones $K$.

**Allocation.** Fixed before training, in the vocabulary order of level 23 (wall patterns
`0011, 0110, 0111, 1001, 1011, 1100, 1101, 1110, 1111`; the 40-clone allocation equals the ground-truth cell count
per class):

| $K$ | clones per class | prototypes per class | $P$ |
|---:|---|---|---:|
| 9 | 1,1,1,1,1,1,1,1,1 | 1,1,1,1,1,1,1,1,1 | 9 |
| 16 | 1,1,2,1,2,1,2,2,4 | 1,1,2,1,2,1,2,2,2 | 14 |
| 23 | 1,1,3,1,2,1,3,2,9 | 1,1,2,1,2,1,2,2,5 | 17 |
| 30 | 1,1,4,1,2,1,4,2,14 | 1,1,2,1,2,1,2,2,7 | 19 |
| 40 | 1,1,6,1,3,1,6,3,18 | 1,1,3,1,2,1,3,2,9 | 23 |

Opposing boundaries (N/S edge classes, E/W edge classes) receive equal clones. Prototypes per class:
$P_o = 1$ if $K_o = 1$, otherwise $\max(2,\lceil K_o/2\rceil)$, which equals the Phase 10 rule $\lceil K_o/2\rceil$ at
$K=40$, so the 40-clone composer is exactly the Phase 10 one. Clones are assigned to their class's prototypes
round robin. Composer transition logits are drawn from the seed and $K$ only, so every expert configuration at a
given $K$ starts from the same composer.

**Evidence cancellation at one clone per class.** The anchored update is
$b_{t}(k)\propto \bar b_t(k)\,\ell_t(k)\,\mathbb 1[o_c(k)=x_t]$. With $K_o=1$ for every class, the mask leaves a
single clone, so $b_t=e_{k(x_t)}$ whatever $\ell_t$ and $\bar b_t$ are. The predictive distribution
$p(x_{t+1})=\sum_{k:o_c(k)=x_{t+1}}[T_c^{a_t\top}b_t]_k$ then depends only on $(x_t,a_t)$: the $K=9$ composer is a
first-order observation–action Markov model. The loss has exactly zero gradient with respect to the prototypes
and the experts. All expert configurations give identical composers (tested, and verified on the level-23 runs). The
same cancellation happens within any class that has one clone, or several clones sharing one prototype. That is
why multi-clone classes keep at least two prototypes.

**Full-stack open loop.** Experts are propagated by their own $T$ and their predicted beliefs become continuous
evidence for the composer at every step, without a raw mask, since no observation arrives. This is not exact
inference: predicted lower-layer beliefs are not independent evidence. At $K=9$ this evidence is not cancelled,
because there is no mask, so the full-stack open loop can differ from the composer-only one even though filtering
ignores the experts.

**Distributed representation (diagnostic).** $z_t = b^{row}_t\otimes b^{col}_t\otimes b^{c}_t$, a soft assignment
over layer-state tuples ($40K$ states). It is not a model belief (the layers are not independent) and has no
transition tensor; no head is trained on it. It is scored with a soft decoder $P(\text{cell}\mid z)$ fitted on
calibration walks (seed 20000) and applied to held-out walks (seed 10000). The same decoder is applied to the
expert joint $b^{row}\otimes b^{col}$ and to the composer alone. This separates information *available* in the stack
(distributed), information *accessible* to the prediction mechanism (composer NLL, composer decoding), information
in explicit transition matrices (composer TV, $T_{row}\otimes T_{col}$ TV) and empirically decoded dynamics.

**Parameter counting.** Total = $4(5^2+8^2+K^2)$ transition entries + the emission parameters (each prototype is
a pair of probability vectors over the compatible row and column clones of its class); the composer's initial
state is uniform and has no parameters. Frozen expert parameters count in the total but not in trainable;
observation-only arms do not use the experts. Monolith controls: same-allocation ($K$ clones, $4K^2$ parameters)
and whole-stack matched (largest monolith with $4K_m^2 \le$ total, grown from the composer allocation toward the
ground-truth class proportions).

**Protocol.** Level 23, p = 0.8, N = 5000, seeds 0–2, lr 0.01, 120 epochs, window 40, segments of 500. Phase 10
pretrained checkpoints are linked (not retrained). The 40-clone composers were retrained and match Phase 10
exactly. Training-time monitors use 2 held-out walks × 80 steps every 10 epochs.

**Results (level 23, seeds 0–2).** The benefit of expert context *falls* as composer capacity falls. With pretrained
experts it is 0.122 / 0.118 / 0.108 / 0.088 / 0 bits at $K$ = 40 / 30 / 23 / 16 / 9; with oracle experts it is
0.158 / 0.131 / 0.114 / 0.083 / 0. At fixed prototype count (one prototype per clone, $K=23$, $P=23$) the benefit
returns to the $K=40$ level, so the decline mainly tracks emission (prototype) capacity. The distributed
representation keeps essentially all of the experts' position information at every $K$; the composer accesses less
of it as $K$ falls. No composer approaches the product of the experts it reads (pretrained 0.049 bits, 356
parameters). Pretrained or oracle composers at $K$ = 16–30 beat monoliths of the same size and of matched total size
on every seed, at 120 and at 480 epochs. Random experts (factorised or full-observation) gain little or no context
benefit and never learn row or column dynamics. Full findings:
`results/diagnostics/deep_cscg_underalloc_l23_v1/report_N5000/FINDINGS.md`.

## 17. Four-channel sensory factorisation and layer-wise learning (Phase 13)

Code: `deep_cscg_sensory.py`, `run_deep_cscg_sensory_experiment.py`, `analysis/deep_cscg_sensory_{eval,report,benchmark,
pretrain_diag}.py`, tests `test_deep_cscg_sensory.py`. `deep_cscg_composer.py` now passes expert beliefs variadically
(`comp.update(log_p, *beliefs, x, params)`), so its NLL training loop, walk inference, lesions and evidence diagnostics
serve any number of experts. With two experts this is the earlier code path unchanged (all Phase 10/12 tests pass).

**Question.** Phase 10 supplied the spatial decomposition explicitly: one row expert (N/S channel) and one column expert
(E/W channel). Phase 13 supplies only the four individual binary sensors. Each expert reads one sensor
$s_e(x)\in\{\text{wall},\text{open}\}$, $e\in\{N,S,E,W\}$, receives all four actions, and has its own transition
tensor and persistent causal belief. Nothing tells it which spatial axis it belongs to, and experts do not communicate.
Clone allocation is a structural prior taken from the environment's dimensions. At level 23 the experts have N, S
$[1,4]$ and E, W $[1,7]$ (wall, open) clones: 26 clones, $1{,}600$ product configurations, and
$P=4(5^2+5^2+8^2+8^2)=712$ transition parameters (initial beliefs are uniform over the compatible clones; no
parameters).

**First-layer objective.** $\mathcal L_e=-\log p_e(s_e(x_{t+1})\mid h^{(e)}_t,a_t)$, with
$p_e(o)=\sum_{j:o_e(j)=o}(T_e^{a_t\top}b_{e,t})_j$, and $\mathcal L_{\text{layer1}}=\sum_e\mathcal L_e$. This is the
unrestricted product NLL (tested). Each expert is trained alone, as a 2-symbol grad-CSCG on its sensor projection of
the same trajectory, with the established optimiser, TBPTT and 120 epochs. It starts from the logits $[\text{seed},e+1]$
that the random end-to-end arms use.

**Oracle experts.** $T_N,T_S$ are the exact row dynamics and $T_E,T_W$ the exact column dynamics, with clones
reordered so the wall coordinate comes first. They are filtered causally from their own sensor and the actions,
starting from the uniform belief over the clones compatible with $x_0$. No position is used.

**Product.** $b_{\text{prod}}=\bigotimes_e b_e$, $T^a_{\text{prod}}=\bigotimes_e T^a_e$ (never materialised in
training or filtering; built densely, $4\times1600\times1600$, only inside evaluation for the explicit-operator
metrics). Over all 16 binary sensor vectors, $p_{\text{prod}}(v)=\prod_e p_e(v_e)$.
*Unrestricted* NLL scores the observed vector directly, so mass on impossible vectors stays lost.
*Compatible*: $p_{\text{comp}}(x)=p_{\text{prod}}(x)/Z$, with $Z=\sum_{x'\in\mathcal X_{\text{valid}}}p_{\text{prod}}(x')$
over the 9-pattern vocabulary. Removed mass is $1-Z$.

**Latent consistency.** Per opposing pair $(i,j)$:
$1-\sum_c q_i(c)\,q_j(c)$, where $q_e$ is the expert belief mapped to coordinates. Clone→coordinate maps are exact
for the oracle and calibration hard maps (seed-20000 walks) for learned experts; on the oracle the calibration map
recovers the exact one (tested and verified). The *any* inconsistency is $1-\prod_{\text{pairs}}(\text{agreement})$.
Coordinates are used for evaluation only.

**When the product is exact.** For a single row $r$, the N and S filters are
$b_N(r)\propto \pi(r)\,\ell_N(r)$ and $b_S(r)\propto\pi(r)\,\ell_S(r)$. Here $\ell_e$ is the likelihood of expert
$e$'s whole sensor history given the current row, and $\pi$ the uniform initial distribution. With deterministic
per-axis dynamics (moves into walls stay put), the history determines the path backwards from the current coordinate,
so the exact posterior given both sensors is $\pi(r)\,\ell_N(r)\,\ell_S(r)$. The consistency-conditioned product
$b_N(r)b_S(r)/\sum_{r'}b_N(r')b_S(r')$ therefore equals it whenever $\pi$ is uniform (the doubled prior is a constant).
The same holds for columns, and rows and columns factorise in the open rectangle. Measured: TV between the
consistency-conditioned oracle product and the exact cell posterior is 0 (to 4 d.p.) on the held-out walks. The
*unconditioned* product is not exact: it keeps the inconsistent configurations, and its observation predictive is a
product of per-sensor marginals that ignores the shared row between the N and S predictions. Neither identity holds
with stochastic transitions or a non-uniform prior.

**Why compatibility barely helps.** An impossible observation needs both walls of one axis at once, which requires
inconsistent configurations at the two *extreme* coordinates. Most inconsistencies are between interior coordinates,
and all of those predict valid observations. So the compatible renormalisation removes almost no mass (oracle: 0;
pretrained: about $10^{-4}$), even when the inconsistent latent mass is large.

**Output CSCG.** `MultiComposer` is the existing continuous composer (`gaussian_obs`) generalised to any number of
expert blocks. The input is $h_t=[b_N;b_S;b_E;b_W]\in\mathbb R^{26}$. Each prototype $\mu_m$ is a concatenation of
per-expert softmax blocks over the clones compatible with the prototype's raw class. Evidence is Gaussian,
$-\|h-\mu_m\|^2/2\sigma^2$ with $\sigma^2=0.5$; the clone→prototype map is fixed (round robin), with raw-observation
anchoring, action-conditioned $T_c$ and causal filtering. With two experts it is tested equal to `Composer`
(same initial logits and prototypes, same beliefs and NLL). Capacities:

- $K=23$: the Phase 12 23-clone allocation with one prototype per clone.
- $K=40$: the established allocation with the 23-prototype rule.

Both have 23 prototypes.

**Layer-wise protocol.** Stage 1 pretrains the experts and saves them. Stage 2 loads them, freezes them
(`requires_grad=False`, tested: no second-layer gradient reaches layer 1 and expert tensors are bit-identical after
training) and trains only the output CSCG's transitions and prototypes on its next-observation NLL. Stage 3 (joint
refinement) is pre-registered as conditional on Stage 2 beating the corresponding product; it was not triggered.

**Arms.**

| arms | first layer | output |
|---|---|---|
| A / B | pretrained | product, unrestricted / compatible |
| C / D | oracle | product, unrestricted / compatible |
| E / F | frozen pretrained | 23 / 40-clone CSCG |
| G / H | frozen oracle | 23 / 40-clone CSCG |
| I / J | random, end to end | 23 / 40-clone CSCG |
| K / L | observation-only (uniform over the sensor class's clones) | 23 / 40-clone CSCG |

Added because layer-wise beat random end-to-end: I2 / J2, random end to end with twice the epochs (the Phase 10
budget-matched control). Monolith controls:

- 13 clones, at most the product's 712 parameters.
- 28 and 43 clones, matched to the total parameters (frozen experts included) of the K = 23 and K = 40 frozen stacks.

The 480-epoch extension covers the pretrained, oracle, observation-only and random arms (matched controls).

**Parameter counting.** Total = expert transitions (frozen included: stored and used at inference) + composer
transitions + free prototype entries. Trainable excludes frozen experts. Observation-only arms do not use the
experts.

**Protocol.** Level 22 is used for implementation validation only (p = 0.3, N = 2000, seeds 0–1).

The main study uses level 23: p = 0.8, N = 5000, seeds 0–2, with the existing trajectories, evaluation walks
(seed 10000) and calibration walks (seed 20000). Training uses lr 0.01, window 40, segments of 500, and 120 epochs for
both pretraining and the output CSCG.

Follow-ups:
- the 2×-epoch random control;
- a 480-epoch extension of the output CSCG (pretrained, oracle, observation-only and random arms; Stage-1 checkpoints
  linked, not retrained);
- the Phase 10 first-layer diagnostic: 120 / 240 / 480 / 960 epochs at N = 5000, and N = 10000 / 20000 at 120 epochs.

**Results (level 23, seeds 0–2; NLL in bits).** Full tables:
`results/diagnostics/deep_cscg_sensory_l23_v1/report_N5000/{results.md,FINDINGS.md}`.

| model | NLL |
|---|---|
| 4-expert oracle product | 0.0101 |
| 2-expert oracle product (Phase 10) | 0.0065 |
| 4-expert pretrained product | 0.135 |
| 2-expert pretrained product (Phase 10) | 0.049 |

The compatible product is identical to the unrestricted one to 10⁻⁴. Output CSCG at 120 / 480 epochs:

| first layer | K = 23 | K = 40 |
|---|---|---|
| frozen oracle | 0.136 / 0.088 | 0.118 / 0.070 |
| frozen pretrained | 0.219 / 0.158 | 0.189 / 0.110 |
| random end to end | 0.295 / 0.230 | 0.289 / 0.182 |
| observation-only | 0.300 / 0.253 | 0.269 / 0.175 |

- **First layer.**
  - North/south learn row dynamics on 2/3 seeds at the established budget, and on all seeds with ≥ 480 epochs
    (insufficient optimisation).
  - East/west learn no column dynamics at the established budget and only partly with 960 epochs (TV 0.17–0.43):
    a persistent single-sensor learning difficulty on the 8-column axis.
- **Product.** Oracle opposing experts put 4.8% of their mass on inconsistent configurations. Almost none of it
  becomes an impossible observation, so compatibility renormalisation is inert. Conditioned on consistency, the
  oracle product is the exact posterior.
- **Output CSCG.**
  - Never beats the oracle product: 0/12 comparisons.
  - Beats the pretrained product only at 480 epochs, K = 40, on 2/3 seeds (mean +0.025 bits). Its localisation and
    transition TV are worse than the product's, so the gain is not better dynamics.
  - It uses the experts (context benefit 0.07–0.16 bits) but does not access the position information that its input
    carries (input decoding 0.97 vs composer 0.40–0.67).
- **Layer-wise vs random.** Layer-wise beats random end-to-end training: on 3/3 seeds at 120 and at 480 epochs, and
  on 2/3 seeds against the 2×-epoch control.
- **Stage 3** (joint refinement) was not triggered.

**Limitations.**
- Three seeds and one exactly factorisable, deterministic environment.
- Clone counts use the room's dimensions.
- The output CSCG is not converged even at 480 epochs.
- Learned-expert inconsistency depends on calibration hard maps.
- The 480-epoch and longer-pretraining results are follow-ups to the pre-registered comparison.
