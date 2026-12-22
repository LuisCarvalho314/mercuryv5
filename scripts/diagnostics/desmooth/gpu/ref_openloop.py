"""CPU-only reference open-loop (evalcore: CPU JAX block filter + float64 propagation) for the models bench_staged reported; prints diffs."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent)]
import evalcore as ev  # noqa: E402
rows = [json.loads(l) for l in open(HERE / "bench_staged.jsonl") if '"openloop_values"' in l][-int(sys.argv[1]):]
pr = ev.Problem(ev.CAP / rows[0]["problem"] / "seed=0")
for r in rows:
    ref, fails = pr.openloop(np.load(r["file"])["T"].astype(np.float32).astype(np.float64))
    d = [abs(ref["openloop"][h] - v) for h, v in zip(ev.HORIZONS, r["values"])]
    out = dict(stage="openloop_check_cpu", model=r["model"], max_abs_diff=max(d), per_horizon_diff=d, ref_seconds=ref["_openloop_seconds"], ref_failures=fails)
    print(json.dumps(out)); open(HERE / "bench_staged.jsonl", "a").write(json.dumps(out) + "\n")
