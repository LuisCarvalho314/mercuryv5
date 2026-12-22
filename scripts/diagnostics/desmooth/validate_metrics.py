"""Metric-level validation: reconstructed tensors vs the actual stored unsmoothed tensors' existing evaluations (same iteration),
and the seed-1 one-step maps (iteration k + 1, so an iteration-shifted comparison)."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import evalcore as ev, reconstruct as rc  # noqa: E401,E402
IP = ev.ROOT / "results/diagnostics/inference_pseudocount"; out = HERE / "validation_metrics.json"
rows = json.loads(out.read_text()) if out.exists() else []; have = {(r["set"], r["alloc"], r["arm"], r["step"]) for r in rows}
CASES = [("same_iteration", "GT", "L23_n5000/seed=7", "hl080", IP / "eval", (50, 100, 250, 500, 1000, 2000, 5000, 10000, 20000)),
         ("same_iteration", "GT", "L23_n5000/seed=7", "nll", IP / "eval_nll", (50, 100, 250, 500, 1000, 2000, 5000, 10000, 20000)),
         ("same_iteration", "GT2", "L23_GT2_n5000/seed=0", "hl080", IP / "GT2_seed0/eval", (50, 100, 250, 500, 1000, 2000, 5000, 10000, 20000)),
         ("same_iteration", "GT2", "L23_GT2_n5000/seed=0", "nll", IP / "GT2_seed0/eval_nll", (50, 100, 250, 500, 1000, 2000, 5000, 10000, 20000)),
         ("seed1_shifted", "GT", "L23_n5000/seed=1", "hl080", None, (1000, 2000, 5000, 20000)), ("seed1_shifted", "GT", "L23_n5000/seed=1", "nll", None, (1000, 2000, 5000, 20000)),
         ("seed1_shifted", "GT2", "L23_GT2_n5000/seed=1", "hl080", None, (1000, 2000, 5000, 20000)), ("seed1_shifted", "GT2", "L23_GT2_n5000/seed=1", "nll", None, (1000, 2000, 5000, 20000))]
S1 = {(r["alloc"], r["rule"], r["step"]): r for r in json.loads((IP / "seed1_check/eval.json").read_text()) if r["tensor"] == "stored"}
for setname, alloc, prob, arm, refdir, steps in CASES:
    pr = ev.Problem(ev.CAP / prob); mask = rc.zero_count_mask(pr.P)
    for k in steps:
        if (setname, alloc, arm, k) in have:
            continue
        R, rep = rc.reconstruct(np.load(ev.CAP / prob / f"runs/{arm}/iteration={k}.npz")["T"], mask)
        f, ff = pr.full(R, arm, k); o, fo = pr.openloop(R)
        if refdir is not None:
            ref = json.loads((refdir / f"inference_kappa__stored__{k}.json").read_text())
        else:
            ref = S1[(alloc, arm, k)]
            z = np.load(IP / f"seed1_check/tensors/{alloc}_{arm}_{k}.npz")["S"].astype(np.float64); rep["tv_vs_onestep_max"] = float(0.5 * np.abs(R - z).sum(-1).max())
        r = dict(set=setname, alloc=alloc, arm=arm, step=k, recon=rep, failures=ff + fo, ref_failures=ref.get("failures", []), seconds=dict(f.pop("_seconds", {}), openloop=o.pop("_openloop_seconds")))
        for q in ("heldout_similarity", "heldout_nll_bits", "interior_purity"):
            r[q] = [f.get(q), ref.get(q)]
        r["openloop"] = {h: [o.get("openloop", {}).get(h), ref.get("openloop", {}).get(h)] for h in ev.HORIZONS}
        rows.append(r); out.write_text(json.dumps(rows, indent=1))
        print(setname, alloc, arm, k, {q: "%.4f/%.4f" % tuple(r[q]) for q in ("heldout_similarity", "heldout_nll_bits", "interior_purity")},
              {h: "%.4f/%.4f" % tuple(r["openloop"][h]) for h in ("0", "8", "64")}, r["failures"], {q: round(v, 1) for q, v in r["seconds"].items()}, flush=True)
