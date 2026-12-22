# Capacity sweep state at the graceful stop (2026-12-22 17:00)

Scheduler (`room_sweep.py`, pid 19831) terminated at 16:59 so no run could start; the six active trainers were resumed
only until their next atomic `latest.npz` (or the end) and then stopped (`trainer_stop.log`). Nothing was deleted or
overwritten. Machine-readable inventory: `sweep_stop_2026-12-22/run_inventory.json` (one row per problem, seed, rule).

## Scheduled runs (`schedule.txt`, 2,240 problem × seed × rule)

| Allocation | Rule | Completed | Partial | Not started |
|---|---|---|---|---|
| GT | nll | 160 | 0 | 0 |
| GT | hl005 | 0 | 0 | 160 |
| GT | hl010 | 0 | 0 | 160 |
| GT | hl020 | 0 | 0 | 160 |
| GT | hl040 | 160 | 0 | 0 |
| GT | hl080 | 160 | 0 | 0 |
| GT | hl160 | 160 | 0 | 0 |
| GT2 | nll | 160 | 0 | 0 |
| GT2 | hl005 | 159 | 1 | 0 |
| GT2 | hl010 | 159 | 1 | 0 |
| GT2 | hl020 | 159 | 1 | 0 |
| GT2 | hl040 | 159 | 1 | 0 |
| GT2 | hl080 | 159 | 0 | 1 |
| GT2 | hl160 | 158 | 1 | 1 |

Each allocation: rooms L23, N6, N7, R9x5 × transitions 5k, 10k, 20k, 40k × seeds 0–9; 20,000 iterations.

## Partial (resume from `runs/<rule>/latest.npz`)

| Problem | Seed | Rule | Resume from |
|---|---|---|---|
| N7_GT2_n40000 | 9 | hl160 | 16500 |
| R9x5_GT2_n40000 | 9 | hl005 | 10500 |
| R9x5_GT2_n40000 | 9 | hl010 | 8000 |
| R9x5_GT2_n40000 | 9 | hl020 | 8000 |
| R9x5_GT2_n40000 | 9 | hl040 | 5000 |

## Completed but not yet evaluated by the sweep

- R9x5_GT2_n40000 seed 9 nll (finished during the stop; `room_eval.py` not run; the desmoothing evaluator covers its checkpoints)

## Outside the schedule

| Allocation | Status | Count | Notes |
|---|---|---|---|
| GT5 | data_only | 112 | problem data only |
| GT5 | partial | 48 | earlier hl080 pilot runs, stopped early (resumable) |
| U100 | data_only | 112 | problem data only |
| U100 | partial | 48 | earlier hl080 pilot runs, stopped early (resumable) |
| U50 | data_only | 160 | Uniform50: problem data only, kept |

## Evaluation state

- Sweep evaluation (`eval/<rule>/canonical.json`, matched decoder): 1752 of 1753 completed runs; cross-decoder files beside them; historical lag-1 results kept.
- Desmoothing cache (`desmooth/results/`): 15777 checkpoint files; the backfill of filtering-decoder metrics was still running at the stop (evaluation only, no training).
- Reports: `capacity_fp32/report/` (per-run CSVs, dense_metrics.html).
