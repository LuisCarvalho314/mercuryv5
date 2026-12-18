# grad-CSCG versus EM: level 23, seed 0, 20k transitions, 20k iterations

Same problem (19,999 transitions), same initial tensor T₀, same arms, teachers, EMA rule (probability space,
β = 2^(−1/h) per iteration), pseudocount κ = 0.002 and checkpoint schedule. Only the update differs:

* EM (`scripts/em_prob/train_em.py`): T ← rowNorm(C + κ), C = ξ (nll) or frozen-belief teacher counts D (asym).
* grad-CSCG (`scripts/em_prob/train_grad.py`): one full-batch Adam step (lr 0.01, β 0.9/0.999, eps 1e-7) on logits W,
  T = softmax(W), on the GradCSCG loss (`src/mercury_runs/algorithms/cscg/torch_gradient.py`: window NLL, or the
  ρ = 1 JEPA term KL(q^R ‖ frozen-filter · T)). Same objective as the EM arms; validated against torch GradCSCG
  (`validation_grad.json`: gradients rel. ≤ 2.3e-12 at T₀ and EM checkpoints, NLL 8.6e-11 from the reference's
  −1e10 mask; 5-step Adam trajectories ≤ 1.6e-14). imm stopped after 1,000 iterations: identical to nll (≤ 4e-16).

Results: `results/diagnostics/em_prob_space_l23/{runs_grad, final_grad_vs_em.json, evolution/grad_*, counterfactual/grad_*}`.

## Final state (iteration 20,000)

| arm | optimiser | train NLL | canonical TV | held-out TV | soft TV | held-out NLL (bits) | purity | I_norm | near-unused | FR to truth* | NLL < 0.001 first at |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nll | grad | 0.0671 | 0.342 | 0.428 | 0.513 | 0.096 | 0.605 | 0.464 | 9 | 20.7 | – |
| hl040 | grad | 0.0402 | 0.134 | 0.287 | 0.400 | 0.059 | 0.716 | 0.580 | 2 | 15.5 | – |
| hl080 | grad | 0.0175 | 0.048 | 0.143 | 0.254 | 0.029 | 0.847 | 0.753 | 1 | 8.7 | – |
| hl160 | grad | 0.0176 | 0.049 | 0.140 | 0.256 | 0.029 | 0.847 | 0.753 | 1 | 9.1 | – |
| oracle | grad | 0.0007 | 0.001 | 0.019 | 0.032 | 0.0074 | 0.979 | 0.996 | 0 | 4e-7 | 4,774 |
| nll | EM | 0.0392 | 0.144 | 0.270 | 0.409 | 0.060 | 0.716 | 0.588 | 2 | 15.0 | – |
| hl040 / hl080 / hl160 | EM | 0.0007 | 0.001 | 0.020 | 0.032 | 0.0074 | 0.979 | 0.996 | 0 | 1.5e-5 | 1,228 / 2,109 / 3,848 |
| oracle | EM | 0.0007 | 0.001 | 0.019 | 0.032 | 0.0074 | 0.979 | 0.996 | 0 | 4e-7 | 17 |

\* Fisher–Rao distance to the EM-oracle solution after clone relabelling (Hungarian alignment on posterior
co-occurrence; alignment confidence 1.0 for converged arms, 0.69–0.94 for the others).

* grad nll stops at a worse stationary point than EM nll (canonical TV 0.34 vs 0.14; 9 near-unused clones); it
  reproduces the 5k Adam nll run (0.32), so the Adam–EM gap is the optimiser, not the data size.
* The EMA teacher helps under both optimisers, but only EM reaches the ground truth. grad hl080/hl160 end at canonical
  TV 0.048 (5k Adam hl080: 0.127); hl040 is worse (0.134); the grad arms are different solutions (hl080 vs hl160
  relabelled FR 25). grad hl160 was still descending in its last 5k iterations (NLL 0.0238 → 0.0176).
* grad oracle reaches exactly the EM oracle solution: the softmax parameterisation does not limit recovery.
* Every converged EMA arm has teacher ≈ student (TV 1e-6), where D = ξ: the endpoint is a stationary point of the MAP
  NLL. The teacher changes which NLL stationary point is reached; it does not change the fixed-point condition.

## Counterfactual EM updates along the trajectories (hl080)

Ratio = posterior reorganisation (trajectory KL per transition) of the EMA update over that of the NLL update at
matched Fisher–Rao length. M = missing information per transition along the unit direction.

| it | grad: EMA/NLL ratio | grad: cos(v_nll, v_ema) | grad: M v_ema / v_nll | EM: EMA/NLL ratio | EM: cos | EM: M v_ema / v_nll |
|---|---|---|---|---|---|---|
| 250 | 0.28 | 0.98 | 0.31 | 1.41 | 0.61 | 1.40 |
| 500 | 0.17 | 0.89 | 0.22 | 1.69 | 0.62 | 1.69 |
| 1500 | 0.20 | 0.86 | 0.20 | 1.00 | 0.86 | 1.00 |
| 5000 | 0.69 | 0.99 | 0.55 | (converged) | | |

Along the EM trajectory the teacher update points into higher-missing-information directions than the NLL update
(and has negative observed curvature, 50–1500); along the grad trajectory it points into lower-missing-information
directions, nearly parallel to the NLL update. The EM-trajectory mechanism does not carry over to grad-CSCG.
