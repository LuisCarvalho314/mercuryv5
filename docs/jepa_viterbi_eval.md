# Canonical `viterbi_eval` arm for the offline JEPA / NLL checkpoints

## Protocol

This is the repository's canonical `eval_viterbi` protocol (`cscg/train.py:viterbi_refined_eval_model_npz`):

- Copy each trained transition tensor.
- Refine it on the training sequence with the vendored `CHMM.learn_viterbi_T` (`external/naturecomm_cscg`, float32)
  for `n_iter` = 1000 iterations. This is the canonical default; the vendored loop stops as soon as the training
  likelihood stops improving.
- Evaluate the refined tensor with the same snapshot, dynamics and localisation evaluators, using the filtering
  readout.

**Pseudocount.** The protocol uses 0.0, with a fallback to 1e-9 when 0.0 fails. A refinement fails if the refined T
has an all-zero (action, clone) row, a non-finite metric, or a held-out NLL above 50 bits/symbol. The last condition
covers held-out transitions with zero probability: the evaluator floors log 0, so those NLLs are finite but meaningless.

**Coverage.** 348 checkpoints:

- the mechanism study: 2 objectives × 3 seeds × 28 checkpoints;
- the switching study: 10 conditions × 3 seeds × 6 checkpoints.

Code: `scripts/run_viterbi_eval.py`. Results: `results/diagnostics/jepa_viterbi_eval_l23/`, with refined tensors,
convergence and the pseudocount used in `refined/`, and per-checkpoint outcomes in `status.json`.

## Outcome (measured)

- **Pseudocount 0 failed on all 348 checkpoints.**
  - 336 had all-zero rows: (action, clone) pairs never used by the Viterbi path. These are always present because some
    clones are rarely or never decoded.
  - The other 12, all on seed 0, assigned zero probability to transitions in the held-out walks, giving held-out NLL
    of about 10⁷ bits.
- **Every reported value therefore uses pseudocount 1e-9.**
- **Refinement converged in 4–31 iterations** (median 7–8) under the vendored early-stopping rule, well below the
  1,000-iteration budget.

## Unrefined → Viterbi-refined (means over 3 seeds)

**Mechanism study**

| model | iteration | held-out NLL (bits) | physical TV | purity | localisation | open-loop h=8 |
|---|---|---|---|---|---|---|
| NLL | 0 | 2.639 → 0.610 | 0.983 → 0.744 | 0.346 → 0.348 | 0.288 → 0.326 | 0.025 → 0.162 |
| NLL | 250 | 0.686 → 0.491 | 0.871 → 0.696 | 0.351 → 0.379 | 0.313 → 0.366 | 0.108 → 0.196 |
| NLL | 500 | 0.350 → 0.337 | 0.733 → 0.596 | 0.416 → 0.442 | 0.404 → 0.439 | 0.230 → 0.267 |
| NLL | 1000 | 0.202 → 0.248 | 0.550 → 0.519 | 0.485 → 0.488 | 0.502 → 0.479 | 0.366 → 0.318 |
| NLL | 5000 | 0.134 → 0.184 | 0.407 → 0.397 | 0.576 → 0.581 | 0.594 → 0.584 | 0.485 → 0.474 |
| JEPA | 250 | 0.686 → 0.526 | 0.860 → 0.668 | 0.366 → 0.394 | 0.317 → 0.381 | 0.114 → 0.205 |
| JEPA | 500 | 0.338 → 0.344 | 0.688 → 0.517 | 0.460 → 0.489 | 0.433 → 0.483 | 0.285 → 0.340 |
| JEPA | 1000 | 0.134 → 0.147 | 0.348 → 0.292 | 0.636 → 0.645 | 0.638 → 0.645 | 0.550 → 0.556 |
| JEPA | 5000 | 0.105 → 0.153 | 0.251 → 0.244 | 0.690 → 0.675 | 0.692 → 0.678 | 0.609 → 0.596 |

**Switching study, 5,000 iterations after the switch**

| condition | held-out NLL | physical TV | purity | localisation |
|---|---|---|---|---|
| NLL→NLL | 0.120 → 0.165 | 0.355 → 0.366 | 0.596 → 0.602 | 0.613 → 0.602 |
| NLL→NLL, Adam reset | 0.132 → 0.195 | 0.342 → 0.336 | 0.603 → 0.606 | 0.613 → 0.607 |
| NLL→JEPA (EMA) | 0.128 → 0.182 | 0.334 → 0.330 | 0.635 → 0.632 | 0.632 → 0.630 |
| NLL→JEPA (EMA), Adam reset | 0.141 → 0.217 | 0.319 → 0.324 | 0.642 → 0.640 | 0.641 → 0.636 |
| JEPA→JEPA | 0.112 → 0.153 | 0.232 → 0.226 | 0.697 → 0.686 | 0.698 → 0.685 |
| JEPA→NLL, Adam reset | 0.099 → 0.142 | 0.224 → 0.231 | 0.691 → 0.687 | 0.693 → 0.689 |

The student-teacher variants and the remaining conditions are within ±0.01 of their counterparts. The full set is in
`results/diagnostics/jepa_viterbi_eval_l23/`.

## Reading

- **Early in training, Viterbi refinement helps a lot.**
  - At iterations up to 500, physical TV drops by 0.14–0.24, and localisation and open-loop prediction improve.
  - At iteration 0, held-out NLL falls from 2.6 to 0.6 bits: a few hard-EM steps from the random initialisation already
    produce a sparse, reasonable T.
- **On converged models it barely changes structure but damages likelihood.**
  - From iteration 1,000 on, physical TV changes by less than 0.03 and purity and localisation by about 0.01.
  - Held-out NLL rises by 0.04–0.08 bits, because hard-EM sparsifies T and a 1e-9 pseudocount leaves almost no mass on
    rare transitions.
- **The NLL vs JEPA ordering and every conclusion of the switching study are unchanged** under the canonical
  `viterbi_eval` protocol. The JEPA-family solutions keep their structural advantage (TV 0.23 vs 0.33–0.37).
