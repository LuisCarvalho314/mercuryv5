"""Reconstructed (from the sweep's smoothed checkpoints) vs actual stored unsmoothed tensors of the trained inference-only arms, same iteration."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import reconstruct as rc  # noqa: E401
ROOT = HERE.parents[2]; CAP = ROOT / "results/diagnostics/capacity_fp32"; IP = ROOT / "results/diagnostics/inference_pseudocount"
CASES = [("GT", "L23_n5000/seed=7", "hl080", IP / "runs/inference_kappa"), ("GT", "L23_n5000/seed=7", "nll", IP / "runs/inference_kappa_nll"),
         ("GT2", "L23_GT2_n5000/seed=0", "hl080", IP / "GT2_seed0/runs/inference_kappa"), ("GT2", "L23_GT2_n5000/seed=0", "nll", IP / "GT2_seed0/runs/inference_kappa_nll")]
rows = []
for alloc, prob, arm, run in CASES:
    P = np.load(CAP / prob / "problem.npz"); m = rc.zero_count_mask(P)
    for k in (50, 100, 250, 500, 1000, 2000, 5000, 10000, 20000):
        Ts = np.load(CAP / prob / f"runs/{arm}/iteration={k}.npz")["T"]; S = np.load(run / f"iteration={k}.npz")["S"].astype(np.float64)
        assert np.array_equal(np.load(run / f"iteration={k}.npz")["Ti"], Ts), "smoothed checkpoint differs from the trained arm's inference tensor"
        R, rep = rc.reconstruct(Ts, m); d = np.abs(R - S); tv = 0.5 * d.sum(-1)
        rows.append(dict(alloc=alloc, arm=arm, step=k, max_abs=float(d.max()), mean_abs=float(d.mean()), max_tv=float(tv.max()), mean_tv=float(tv.mean()),
                         max_rel_on_support=float((d[S > 0] / S[S > 0]).max()), support_agree=bool(np.array_equal(R == 0, S == 0)),
                         zeros_recon=int((R == 0).sum()), zeros_actual=int((S == 0).sum()), actual_row_norm_error=float(np.abs(S.sum(-1) - 1).max()), **rep))
(HERE / "validation_tensors.json").write_text(json.dumps(rows, indent=1))
for r in rows:
    print(r["alloc"], r["arm"], r["step"], "max|d| %.1e mean|d| %.1e maxTV %.1e meanTV %.1e maxrel %.1e" % (r["max_abs"], r["mean_abs"], r["max_tv"], r["mean_tv"], r["max_rel_on_support"]),
          "support", r["support_agree"], r["zeros_recon"], r["zeros_actual"], "| spread_ulp %.2f rneg %d gneg %d near %d unid %d zero %d ill %d minmass %.2e normerr %.1e (actual %.1e) failed %s" % (
          r["baseline_spread_ulp"], r["rounding_negatives"], r["genuine_negatives"], r["near_baseline"], r["unidentifiable_rows"], r["zero_count_rows"], r["ill_conditioned_rows"],
          r["min_row_mass"], r["row_norm_error"], r["actual_row_norm_error"], r["failed"]))
