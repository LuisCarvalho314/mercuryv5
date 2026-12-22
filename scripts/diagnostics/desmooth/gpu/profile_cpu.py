"""Component profile of the reference CPU evaluator (evalcore) per tensor, numba vs JAX-CPU decoder, under current load."""
import cProfile, io, json, pstats, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent)]
import evalcore as ev  # noqa: E402
re_ = ev.re_; backend = sys.argv[1]; out = []
if backend == "jax":
    re_.BACKEND, re_.DEVICE = "jax", "cpu"; re_.BATCH.update(model_batch=1, walk_batch=25, dtype="float32")
for prob, seed, arm, k in (("L23_GT2_n10000", 3, "hl080", 500), ("L23_GT2_n10000", 3, "nll", 20000), ("L23_GT_n5000", 4, "hl080", 1000)):
    pr = ev.Problem(ev.CAP / prob / f"seed={seed}"); T = np.load(pr.pd / f"runs/{arm}/iteration={k}.npz")["T"].astype(np.float64) if hasattr(pr, "pd") else np.load(ev.CAP / prob / f"seed={seed}/runs/{arm}/iteration={k}.npz")["T"].astype(np.float64)
    pr.full(T, arm, k); pr.openloop(T)                                                   # warm (compile / caches)
    prof = cProfile.Profile(); t0 = time.perf_counter(); prof.enable(); f, _ = pr.full(T, arm, k); o, _ = pr.openloop(T); prof.disable(); tot = time.perf_counter() - t0
    s = io.StringIO(); pstats.Stats(prof, stream=s).sort_stats("cumulative").print_stats(14)
    r = dict(backend=backend, case=[prob, seed, arm, k], total=tot, **f["_seconds"], openloop=o["_openloop_seconds"]); out.append(r); print(json.dumps(r), flush=True)
    print("\n".join(l[:150] for l in s.getvalue().splitlines()[8:30]))
open(HERE / "profile_cpu.jsonl", "a").write("".join(json.dumps(r) + "\n" for r in out))
