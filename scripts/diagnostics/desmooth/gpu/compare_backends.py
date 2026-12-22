"""evalcore.full + openloop with the reference CHMM decoder vs the JAX-CPU WalkDecoder (float32), same tensors: per-component time and every metric."""
import json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent)]
import evalcore as ev, reconstruct as rc  # noqa: E401
re_ = ev.re_; rows = []
for prob, seed, cases in (("L23_GT2_n10000", 3, [("hl080", 500), ("hl080", 20000), ("nll", 500), ("nll", 20000)]), ("L23_GT2_n5000", 4, [("hl080", 1000), ("nll", 20000)])):
    pr = ev.Problem(ev.CAP / prob / f"seed={seed}"); mask = rc.zero_count_mask(pr.P)
    for arm, k in cases:
        S = np.load(ev.CAP / prob / f"seed={seed}/runs/{arm}/iteration={k}.npz")["T"]
        for lab, T in (("smoothed", S.astype(np.float64)), ("unsmoothed", rc.reconstruct(S, mask)[0])):
            res = {}
            for be in ("numba", "jax"):
                re_.BACKEND, re_.DEVICE = be, "cpu"; re_.BATCH.update(model_batch=1, walk_batch=25, dtype="float32")
                if be == "jax" and not rows:
                    pr.full(T, arm, k)                                                      # compile once
                f, ff = pr.full(T, arm, k); res[be] = (f, ff)
            fn, fj = res["numba"][0], res["jax"][0]
            d = {q: abs(fn[q] - fj[q]) for q in fn if isinstance(fn[q], (int, float)) and q in fj}
            r = dict(case=[prob, seed, arm, k, lab], max_metric_diff=max(d.values()), worst=max(d, key=d.get), recovered=[fn["heldout_similarity"] >= .95, fj["heldout_similarity"] >= .95],
                     seconds_numba=fn["_seconds"], seconds_jax=fj["_seconds"], failures=[res["numba"][1], res["jax"][1]])
            rows.append(r); print(json.dumps(r), flush=True)
open(HERE / "compare_backends.jsonl", "a").write("".join(json.dumps(r) + "\n" for r in rows))
