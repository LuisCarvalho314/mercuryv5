# Asymmetric CSCG objectives: exact EM, detached MM and the mechanism-study gradient objective

Audit of whether the existing exact (patch) EM, the detached MM update and the gradient objective of the
mechanism/landscape studies optimise the same objective, and where the signed transition statistics come from.
Branch `em-prob-space` (from `deep-cscg-phase14` @ b926fa3). No training was rerun; the running 20k EM arms were not
touched. Script: `scripts/em_prob/audit_asym.py` (`--stage small`, `--stage ckpt --which adam|em`); results
`results/diagnostics/em_prob_space_l23/audit/`. Natural log, float64 throughout.

## 1. Implementations

| role | file / function | provenance |
|---|---|---|
| Baum–Welch reference | `external/naturecomm_cscg/chmm_actions.py` `CHMM.learn_em_T`, `updateC` (main checkout) | George et al. 2021 |
| Baum–Welch (numpy) | `src/mercury_runs/algorithms/cscg/offline_jepa.py` `sequence_counts` | 852cf3b, 2026-11-23 |
| Patch-based exact EM | `offline_jepa.py` `jepa_patch_statistics`, `teacher_targets`, `train_offline` | 852cf3b |
| Online detached MM | `distillation.py` `replay_terms` (D counts), `expected_counts` (`jepa_mix`) | 852cf3b … a571164 |
| Mechanism gradient objective | `scripts/jax_deep_cscg.py` `mono_jepa`, `teacher_posteriors`, `make_step` (EMA); `scripts/jax_jepa_mechanism.py` | 72c8b56 … 21ab7c2 |
| Current 20k EM training | `scripts/em_prob/em_core.py` `EM.step_asym` → `EM.resp` (**D, detached**) ; `train_em.py` | this branch |
| Exact-statistic diagnostic | `em_core.py` `EM.resp_exact` (S) — **diagnostic only, never used as an M-step** | this branch |

Teachers: mechanism and 20k EM — full-trajectory smoothing of the teacher tensor (`teacher_posteriors`), EMA in
probability space after every update, `R ← βR + (1−β)T_new`. Patch EM — `teacher_targets`: r_t = q^R(z_t | X) R[a_t].

## 2. Objectives (common notation)

T[a,i,j] = P(z' = j | z = i, a), rows normalised over j for every (a, i) (action-conditioned; actions are conditioned on,
never predicted). Deterministic emissions e_j(x) = 1[j ∈ C(x)]. Initial belief uniform on C(x₀). n transitions; teacher
targets fixed (stop-gradient) during the student update. All objectives below are sums over transitions.

Student filter: f₀ = uniform on C(x₀); p_{t+1} = f_t T[a_t] (all clones, **before** conditioning on x_{t+1});
c_{t+1} = Σ_{j∈C(x_{t+1})} p_{t+1}(j) = P_T(x_{t+1} | x_{≤t}); f_{t+1} = p_{t+1} ⊙ e(x_{t+1}) / c_{t+1}.

| | objective | student context / source belief | target | weights |
|---|---|---|---|---|
| **mech** (gradient study) | Σ_t KL(q^R_{t+1} ‖ f_t(T) T[a_t]) ≡ NLL + Σ_t KL(q^R_{t+1} ‖ f_{t+1}) | causal filter f_t over x_{0:t}, **differentiated** | teacher smoothed z_{t+1} | 1 per transition |
| **det** (20k EM; online `replay_terms`) | Σ_t CE(q^R_{t+1}, f_t(T_k) T[a_t]), f frozen at the current iterate T_k | f_t(T_k), **frozen** | same | 1 |
| **patch** (`offline_jepa`) | −log P(X_p) + c Σ_{t∈p} KL(r_t ‖ q^S(z_t | X_p) T[a_t]), c = λ/(L−1) | smoothed posterior of z_t given the whole patch | r_t = q^R(z_t|X) R[a_t] (teacher one-step prediction, auxiliary branch, no emission) | c m_p ≤ λ ≤ 1 |

## 3. Where parameter-dependent normalisation enters

Write r_t(j; T) = A_tj / B_t.

**mech.** p_{t+1}(j) = Σ_i f_t(i) T_{a_t ij}: the explicit normaliser of the transition step is Σ_j f_t T = 1 (rows
normalised, f_t normalised) — B ≡ 1 there. The parameter dependence is inside f_t:
f_t = A/B with A_tj = P_T(x_{0:t}, z_t = j), B_t = P_T(x_{0:t}) = Π_{s≤t} c_s, the product of the per-step normalisers of
`normalise(lp + mask[xn])` (jax_deep_cscg.py `mono_jepa`), i.e. conditioning on each past observation. Hence

  −log p_{t+1}(j) = −log P_T(x_{0:t}, z_{t+1} = j) + log P_T(x_{0:t}).

* Conditioning on the **destination** observation x_{t+1} (the normaliser c_{t+1} of the latent term) **cancels exactly**
  in L = L_NLL + L_lat: KL(q ‖ f_{t+1}) contains +log c_{t+1}, L_NLL contains −log c_{t+1}.
* What remains is B_t = P_T(x_{0:t}): conditioning of the **source belief** on the history. It is genuine probabilistic
  conditioning (it changes the objective), not numerical rescaling; it is not caused by action conditioning (T[a_t] only
  selects already-normalised rows); it is not an implementation artefact (the code differentiates through f_t; the only
  `stop_gradient` is on the teacher posteriors, line 147).

So the one-transition student is r_t = Σ_i w_t(i) T_{a_t ij} with w_t normalised, but **w_t = P_T(z_t | x_{0:t}) depends
on T**. The premise "the student sees only one transition" holds for `det` and for the online replay update, not for
`mech`: the mechanism student's prediction depends on all transitions of the prefix.

**patch.** log r^S_t(j) = log P_T(X_p, z'_t = j) − log P_T(X_p): every term in a patch shares the **same** normaliser
P_T(X_p), which the patch NLL −log P(X_p) absorbs:
L_p = −(1 − c m_p) log P(X_p) − c Σ_t E_{r_t} log P(X_p, z'_t) + const — a non-negative mixture of latent-variable
log-likelihoods iff c m_p ≤ 1.

## 4. Closed-form EM for fixed source weights

With w_t fixed: h_t(i | j) = w_t(i) T_ij / Σ_k w_t(k) T_kj, C_{aij} = Σ_{t: a_t=a} q_{t+1}(j) h_t(i | j) = D (the
`replay_terms` / `em_core.resp` statistic). (1) D ≥ 0. (2) Jensen gives an upper bound on Σ_t CE(q, w_t T′) tight at
T′ = T. (3) Row normalisation (plus κ) minimises it exactly. (4) It optimises the **frozen-w surrogate**, which is convex
in T′; it equals `mech` only if f_t does not depend on T. For `mech` it is not a majoriser: tangency fails because
∇det ≠ ∇mech (table below). Freezing is part of the online replay design (carried historical beliefs) but is a change
of objective relative to the offline mechanism study.

## 5. Origin of the signed statistics

Fisher's identity on both terms of §3 gives, under the code's own polynomial extension of T,

  S = −T ⊙ ∂J_mech/∂T = N⁺ − N⁻,
  N⁺ = Σ_t E_{q_{t+1}} E_T[C_{0:t+1}(Z) | x_{0:t}, z_{t+1}]  (clamped-target prefix counts, mass n(n+1)/2)
  N⁻ = Σ_t E_T[C_{0:t}(Z) | x_{0:t}]                         (free-prefix counts, mass n(n−1)/2)
  S = D + Σ_{u} Σ_{t>u} Cov_{Z|x_{0:t}}(pair_u, w_t(z_t)),   w_t(i) = Σ_j T_ij q_{t+1}(j)/p_{t+1}(j).

N⁺, N⁻ are valid non-negative posterior expectations; S is their difference. The negative entries are **signed
expected-count coefficients** (unconstrained probability coordinates), not simplex-projected or logit gradients: the
logit gradient is rowsum(S)T − S, a different object. On the simplex S is defined only up to S + λ_ai T_ai· (adding
−λ log Σ_j T terms that vanish there); a non-negative representative exists for λ large enough (§8), but that is an
extended-Baum–Welch growth-transform shift, not the counts of an EM augmentation: the N⁻ term still enters with
negative sign. The responsible normalisation is B_t = P_T(x_{0:t}) (source-belief conditioning).

## 6. Patch EM vs mechanism objective

Starting from `mech` and changing one assumption at a time (`audit_asym.py` ablations):

| variant | source context | KL weight | signed S? | ordinary EM valid |
|---|---|---|---|---|
| mech | causal, differentiated | 1 | yes (Adam ≥ it 500; EM ≥ it 250) | no |
| lat (post-observation only) | causal | 1 | yes, always (mass 0) | no |
| det | causal, frozen | 1 | never | yes (for the surrogate) |
| smooth_w1 | whole-sequence smoothed | 1 | yes, after early training | no: coefficient (n−1) on +log P(X) |
| smooth_w1n | whole-sequence smoothed | 1/n | never (guaranteed) | yes |
| causal_c1n | causal | 1/n | yes, small (late checkpoints) | no |
| patch λ = 1 (offline_jepa) | patch-smoothed | 1/(L−1) | never (guaranteed) | yes (exact EM, monotone) |

Minimal distinction: patch EM is exact EM because **(a)** all KL denominators are one shared evidence P(X_p)
(smoothed, whole-patch student context) **and (b)** the KL weight satisfies c·m_p ≤ 1 so the NLL absorbs them. The
mechanism objective violates both: n distinct nested evidences P(x_{0:t}) (causal context), each with weight 1. Neither
change alone suffices (smooth_w1 and causal_c1n both stay signed). The two objectives also differ in target (teacher
one-step prediction r_t over all clones vs teacher smoothed q_{t+1} on C(x_{t+1})) and in reduction (patch weight
λ/(L−1) vs 1). There is no algebraic equivalence: `mech` is the patch objective only with c·m = n ≫ 1, where the patch
EM bound fails.

## 7. Classification

* Baum–Welch: exact EM.
* Patch EM (`offline_jepa`): exact EM for its own objective; the counts equal its exact statistics (1e-16) and are ≥ 0.
* Detached update (current 20k training, `replay_terms` D): each iteration is an exact EM step for a frozen-belief
  mixture surrogate (z_t ~ f_t(T_k), z_{t+1} | z_t ~ T, soft label q). As an algorithm for `mech` it is **neither EM,
  GEM nor MM**: the surrogate is tight but not tangent (gradients differ), and `mech` can increase (Adam it 1500,
  5000). Its fixed points satisfy detached stationarity, not ∇mech = 0.
* `mech` itself is a conditional (discriminative) likelihood of z_{t+1} given x_{0:t} — the MMI-type structure for which
  standard Baum–Welch does not apply (numerator − denominator statistics; extended Baum–Welch uses S + D·T).

## 8. Numerical validation

Small CSCG (7 clones, 8 observations, 4 random tensors; enumeration of all latent trajectories), maxima over trials:

| check | max abs error |
|---|---|
| J_mech: dense audit vs enumeration / em_core / replay_terms | 0 / 1.8e-15 / 2.2e-16 |
| N⁺, N⁻ vs enumeration | 3.6e-15, 2.2e-15 |
| S autodiff vs N⁺ − N⁻ vs em_core.resp_exact | 1.0e-15, 1.1e-15 |
| filter vs `CarriedFilter`; observation NLL vs replay_terms | 0, 2.2e-16 |
| D (detached) vs replay_terms | 1.1e-16 |
| finite differences (random valid tangents) vs S, relative | 9.4e-6 (vs D: up to 3.7 absolute) |
| patch objective vs offline_jepa (after the parameter-free log(K/|C(x₀)|) constant) | 3.6e-15 |
| offline_jepa counts vs exact patch statistics; targets | 2.2e-16; 1.1e-16 |
| min S (mech) / min patch count / patch-EM objective decrease | −0.033 / 0 / ≥ 4.1 |

Level-23 checkpoints (Adam `jepa`, 5k; EM `hl080`, 20k), per transition:

| ckpt | J vs mono_jepa | grad vs mono_jepa | min N⁺, N⁻ | min S | #S<0 | λ needed | cos(∇mech, ∇det) | ‖∇det‖/‖∇mech‖ | ΔJ_mech after det update |
|---|---|---|---|---|---|---|---|---|---|
| Adam 0 | 0 | 0 | 0, 0 | 0 | 0 | 0 | 0.997 | 0.99 | −1.383 |
| Adam 250 | 0 | 0 | 0, 0 | 0 | 0 | 0 | 0.978 | 0.97 | −0.133 |
| Adam 500 | 0 | 0 | 0, 0 | −1.47 | 858 | 64 | 0.720 | 0.65 | −0.035 |
| Adam 750 | 0 | 0 | 0, 0 | −1.02 | 1216 | 295 | 0.359 | 0.83 | −0.013 |
| Adam 1500 | 0 | 0 | 0, 0 | −0.48 | 1879 | 368 | 0.046 | 2.77 | **+0.0019** |
| Adam 5000 | 0 | 0 | 0, 0 | −1.79 | 1727 | 499 | 0.015 | 43.5 | **+0.0065** |
| EM 0 | – | – | 0, 0 | 0 | 0 | 0 | 0.997 | 0.99 | −1.413 |
| EM 250 | – | – | 0, 0 | −1.91 | 530 | 60 | 0.689 | 0.017 | −0.0007 |
| EM 500 | – | – | 0, 0 | −21.8 | 1290 | 265 | 0.645 | 0.015 | −0.0004 |
| EM 1500 | – | – | 0, 0 | −25.9 | 2035 | 1073 | 0.562 | 0.006 | −0.0002 |

The detached update always decreases its own MAP surrogate (exact EM step for it). Along the EM trajectory the
detached gradient is ~1–2 % of the mechanism gradient: the 20k EM arms sit near detached stationarity while the
mechanism objective still has a substantial gradient (a shifted-S update would lower J_mech by ~0.008/transition there).

## 9. Answers

1. In the source belief f_t = P_T(z_t | x_{0:t}): its normaliser P_T(x_{0:t}). The destination-observation normaliser
   cancels in L_NLL + L_lat.
2. Genuine probabilistic conditioning on the history, parameter dependent and non-cancelling.
3. Fisher's identity on −log P(x_{0:t}, z_{t+1}) + log P(x_{0:t}) gives S = N⁺ − N⁻; the +log P(x_{0:t}) terms
   contribute −N⁻. Signed entries appear once clamped and free prefix posteriors diverge (from it ~250–500).
4. They invalidate the ordinary Baum–Welch M-step for `mech` with this augmentation (no valid Jensen bound; the
   rowNorm(S + κ) update is undefined). They do not by themselves exclude every closed-form count update (λ-shifted
   S always exists).
5. No.
6. Shared versus nested normalisers: patch EM conditions every prediction on one patch evidence and caps c·m ≤ 1;
   `mech` conditions causally (n nested evidences) with unit weights. Both differences are needed for the patch result.
7. Per iteration an exact EM step on a frozen-belief surrogate; as an optimiser of `mech`, a fixed-point (pseudo-EM)
   iteration that is not EM, GEM or MM.
8. No. The original asymmetric objective does not admit the existing closed-form EM M-step under conditions the
   implementation satisfies; it holds only with frozen source beliefs (a different objective) or with the patch
   construction (a different objective).
9. Ruled out: the Baum–Welch / Jensen bound for the natural augmentation (complete data z_{0:t+1} per term). Not ruled
   out: other augmentations, or growth-transform (extended Baum–Welch) closed-form updates with a sufficiently large
   shift, whose monotonicity would need its own proof. None was developed here.
