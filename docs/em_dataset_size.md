# Offline EM-CSCG: training dataset size, asymmetric supervision and cross-inference (8×5 and 6×6, seeds 0–2)

## Setup

| | |
|---|---|
| Environments | 8×5 empty room (level 23, 18 interior clones), 6×6 empty room (level 26, 16 interior clones); cardinal distance range 1; ground-truth clone allocation |
| Data | one 36,000-transition trajectory per (environment, seed), rand_prob 0.8, `generate_data`; 5k / 10k / 20k / 36k = nested prefixes. Level 23 seed 0: the existing 20,000-step training file is a bit-exact prefix of the new stream |
| Initialisation | T0 = softmax(`deep_cscg.initial_logits(seed, 4, K)`), identical across sizes and arms within (environment, seed) |
| Arms | NLL EM; asymmetric EM with probability-space EMA teacher, half-life 40 / 80 / 160; oracle-teacher EM. κ = 0.002, 20,000 full-batch iterations, one M-step and one EMA update per iteration |
| Implementation | `em_core.EMPacked` (gemm accumulator, float64); equivalent to `em_core.EM`, CHMM `updateC` / `learn_em_T` and `distillation.replay_terms` to ≤ 1e-11 relative (`validation_packed.json`, `validation/room_N12.json`) |
| Evaluation | evaluation-v5, 100 walks × 10,000 steps, rand 0.8, evaluation seed 0, every retained checkpoint; leave-one-walk-in held-out similarity at the final checkpoint |
| Decoders | **full** = `evaluate_frozen_cscg_snapshot` posterior marginal with batch = training-sequence length (conventional EM's training-matched decoder); **lag-1** = `fixed_lag_decode` carried filter, lag 1 (asymmetric and oracle arms' training-matched decoder). Every run is evaluated under both (cross-inference), parameters frozen |
| Coverage | every dataset visits all state–action pairs (minimum 15–21 visits per pair at 5k, 163–194 at 36k); per-dataset visitation distributions in `problem.json` |

Seed 0 reuses two existing configurations exactly: the 6×6 36k smoke-test runs (copied) and, as a reproducibility check, the existing level-23 19,999-transition runs (all metrics reproduced exactly by the new 20,000-transition runs).

## Results: held-out similarity, mean over 3 seeds (own decoder marked *), recovered = own-decoder held-out ≥ 0.99

### 8×5 (level 23)

| transitions | arm | full | lag-1 | recovered | per seed (own / other decoder) |
|---|---|---|---|---|---|
| 5k | nll | 0.796* | 0.733 | 0/3 | 0.833/0.775, 0.729/0.658, 0.827/0.766 |
| | hl040 | 0.976 | 0.952* | 2/3 | 0.997/0.997, 0.861/0.933, 0.997/0.997 |
| | hl080 | 0.898 | 0.851* | 1/3 | 0.742/0.808, 0.815/0.890, 0.997/0.997 |
| | hl160 | 0.878 | 0.808* | 0/3 | 0.740/0.808, 0.850/0.924, 0.835/0.903 |
| | oracle | 0.997 | 0.997* | 3/3 | |
| 10k | nll | 0.877* | 0.801 | 0/3 | 0.874/0.805, 0.822/0.731, 0.935/0.868 |
| | hl040 | 0.954 | 0.908* | 1/3 | 0.867/0.935, 0.860/0.930, 0.998/0.999 |
| | hl080 | 0.977 | 0.954* | 2/3 | 0.998/0.999, 0.865/0.935, 0.998/0.999 |
| | hl160 | 0.977 | 0.954* | 2/3 | 0.998/0.999, 0.865/0.935, 0.998/0.999 |
| | oracle | 0.999 | 0.998* | 3/3 | |
| 20k | nll | 0.830* | 0.745 | 0/3 | 0.820/0.741, 0.825/0.739, 0.844/0.754 |
| | hl040 / hl080 / hl160 | 0.978 | 0.955* | 2/3 each | 0.999/0.999, 0.868/0.936, 0.999/0.999 |
| | oracle | 0.999 | 0.999* | 3/3 | |
| 36k | nll | 0.869* | 0.796 | 0/3 | 0.846/0.788, 0.824/0.734, 0.936/0.868 |
| | hl040 | 0.977 | 0.954* | 2/3 | 0.864/0.932, 0.999/1.000, 0.999/1.000 |
| | hl080 | 0.954 | 0.907* | 1/3 | 0.867/0.936, 0.856/0.928, 0.999/1.000 |
| | hl160 | 0.978 | 0.953* | 2/3 | 0.999/1.000, 0.861/0.934, 0.999/1.000 |
| | oracle | 1.000 | 0.999* | 3/3 | |

### 6×6

| transitions | arm | full | lag-1 | recovered | per seed (own / other decoder) |
|---|---|---|---|---|---|
| 5k | nll | 0.909* | 0.863 | 0/3 | 0.892/0.841, 0.942/0.905, 0.893/0.842 |
| | hl040 / hl080 / hl160 | 0.938–0.942 | 0.901–0.904* | 0/3 each | |
| | oracle | 0.998 | 0.998* | 3/3 | |
| 10k | nll | 0.892* | 0.834 | 0/3 | |
| | hl040 | 0.958 | 0.933* | 1/3 | 0.905/0.942, 0.999/0.999, 0.896/0.934 |
| | hl080 | 0.943 | 0.905* | 0/3 | |
| | hl160 | 0.961 | 0.936* | 1/3 | 0.904/0.941, 0.999/0.999, 0.906/0.944 |
| | oracle | 0.999 | 0.999* | 3/3 | |
| 20k | nll | 0.916* | 0.871 | 0/3 | 0.908/0.862, 0.944/0.906, 0.896/0.845 |
| | hl040 / hl080 / hl160 | 0.942–0.943 | 0.903–0.904* | 0/3 each | |
| | oracle | 0.999 | 0.999* | 3/3 | |
| 36k | nll | 0.928* | 0.888 | 0/3 | 0.946/0.910, 0.944/0.906, 0.893/0.846 |
| | hl040 / hl080 / hl160 | 0.958–0.963 | 0.933–0.938* | 1/3 each (seed 1) | |
| | oracle | 1.000 | 0.999* | 3/3 | |

Full per-seed tables (all canonical metrics, I_norm, effective clones, plateau iteration, both decoders): `results/diagnostics/em_rooms/dataset_size/per_seed.csv`, `summary.json`.

## Findings

1. **The data always suffice.** The oracle recovers both rooms at every size and seed (held-out ≥ 0.997 under both decoders, plateau by iteration 50). Every learning-arm failure is an optimisation failure, not insufficient information, down to 5,000 transitions.
2. **Conventional EM never recovers either room** (0/24 runs). On level 23 it ends at held-out 0.73–0.94 with no trend in size; on 6×6 at 0.89–0.95.
3. **Asymmetric EM recovers sometimes.** Level 23: 18/36 asymmetric runs recover, from 5k upwards. 6×6: 5/36, all on seed 1 (hl040 and hl160 at 10k, all three half-lives at 36k).
4. **Recovery is not monotone in dataset size or half-life.** With nested prefixes, a run can recover at 10k, fail at 20k (a superset of the same data) and recover again at 36k (6×6 seed 1, hl040 and hl160). With the same data and initial tensor, hl080 fails where hl040 and hl160 recover (6×6 seed 1, 10k). Which basin a run reaches depends on the specific data prefix and teacher speed, not on the amount of data. With 3 seeds, no size or half-life is reliably better.
5. **Failures fall into a few shared partial solutions.**
   - 6×6: almost every non-recovered asymmetric run, and conventional EM on seed 1 at 5k and 20k, ends at the same map: S_TV^A ≈ 0.938, held-out 0.942 (full) / 0.905 (lag-1), interior purity 0.918 / 0.860.
   - Level 23: an upper partial solution (S_TV^A ≈ 0.94–0.95, held-out 0.93–0.94 full / 0.86–0.87 lag-1), which conventional EM also reaches on seed 2 at 10k and 36k (0.935/0.868, 0.936/0.868); and a lower one at 5k (S_TV^A ≈ 0.85, held-out 0.81 full / 0.74 lag-1).
   - The difference between the two rules is therefore largely which basins they reach and how often: conventional EM mostly ends in lower basins and never in the recovered one.
6. **Cross-inference separates map quality from inference.**
   - The decoder barely changes S_TV^A (≤ 0.03), so S_TV^A reflects the learned map. It does change held-out similarity and purity for every partial map: full is 0.035–0.09 higher than lag-1, whichever rule trained the map. Recovered maps score ≥ 0.997 under both.
   - Under a common decoder, asymmetric maps are better than conventional EM's in most conditions:
     - level 23, full decoder: 0.95–0.98 vs 0.80–0.88;
     - 6×6, full decoder: 0.94–0.96 vs 0.89–0.93.
   - The exceptions are the lower level-23 basin at 5k (0.81 vs 0.83, seed 0) and 6×6 conditions where both rules reach the same basin (identical scores).
   - Own-decoder comparisons understate the asymmetric arms, because their training-matched decoder is the weaker short-context one. On 6×6 seed 0 at 36k, conventional EM's apparent lead (0.946 vs 0.908) is entirely the decoder: under the same decoder the maps are equivalent (0.946/0.911 vs 0.945/0.908).
7. **Clone differentiation and fit.** Asymmetric arms reach higher I_norm and effective interior clones than conventional EM even when they fail (6×6: I_norm 0.82–0.89 vs 0.73–0.81; held-out NLL 0.023–0.038 vs 0.044–0.066 bits). Recovered runs match the oracle (I_norm ≥ 0.99, all interior clones used).
8. **Convergence.** Conventional EM settles within 100–250 iterations. Asymmetric arms take 800–3,000, in half-life order. The oracle takes ≤ 50. One run (level 23 seed 0 5k hl160) was still changing between iterations 10,000 and 20,000; the asymmetric runs keep a slow parameter drift (~1e-7 per iteration) without metric change.

## Caveats

- Three seeds. Recovery rates (e.g. 2/3) are not estimates of a probability; expand to 10 seeds before attributing effects to size or half-life.
- The full decoder uses the training-sequence length as its batch, so at 5k each 10,000-step evaluation walk is decoded in two batches.
- I_norm / effective clones come from training-stream filtering posteriors (existing `Metrics.assignment` definition).

## Reproduce

```
PYTHONPATH=.:src .venv/bin/python scripts/em_prob/ablation_prepare.py --seeds 0 1 2
PYTHONPATH=.:src .venv/bin/python scripts/em_prob/room_sweep.py --problems results/diagnostics/em_rooms/{L23,N6}_n{5000,10000,20000,36000}/seed={0,1,2} \
    --train-slots 8 --eval-slots 2 --single-thread --status sweep_status_dataset_size.json
PYTHONPATH=.:src .venv/bin/python scripts/em_prob/ablation_report.py
PYTHONPATH=.:src .venv/bin/python scripts/em_prob/ablation_figure.py --seed 0      # line plots + heat maps
```
Training runs under `.venv-jax` (JAX 0.12.1, float64). The empty rooms are registered as levels 26–32 in `src/maze_environment/LEVEL.py` (uncommitted; see below).
