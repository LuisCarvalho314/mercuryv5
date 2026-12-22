# Diagnostics code (tracked copy)

`results/` is git-ignored, so the exploratory diagnostics written next to their outputs in
`results/diagnostics/<name>/` were never in version control. This folder is a code-only copy of them
(`*.py`, `*.sh`, same relative layout); data, caches, checkpoints and reports stay in `results/`.
The scripts still read and write their original `results/diagnostics/...` locations.

- `desmooth/` – single-process batched evaluator for the capacity sweep (`evaluator.py`, `gpu/pipeline.py`):
  smoothed vs algebraically unsmoothed tensors; canonical metrics for the smoothing (full forward–backward)
  and causal filtering decoders (`canonical_filtering`); hard/soft-calibrated held-out TV for both decoders;
  soft/hard open-loop (causal filter, GPU propagation, checked against CPU float64); cache backfill.
  `validation/` holds the checks run against the float64 reference implementations.
- `dense_page/` – builder for `capacity_fp32/report/dense_metrics.html` (`dense_live.py`) and its 30-minute
  refresh loop (`refresh.sh`, expects the folder holding `dense_live.py` as its argument).
- other folders – smaller studies (calibration methods, open-loop, planning, pseudocount, SSL→EM switch,
  filter/stride benchmarks).

The live evaluator runs from `results/diagnostics/desmooth/`; copy changes back here when they are final.
