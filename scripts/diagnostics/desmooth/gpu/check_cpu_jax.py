"""CPU JAX WalkDecoder vs numba reference decoder: thread use (CPU time / wall) and decode agreement on the same tensors."""
import json, resource, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent)]
import evalcore as ev, reconstruct as rc  # noqa: E401
re_ = ev.re_; prob, seed = sys.argv[1], int(sys.argv[2]); pd = ev.CAP / prob / f"seed={seed}"
P = dict(np.load(pd / "problem.npz")); walks, gt, src = re_.walk_context(int(P["level"]), str(ev.CAP)); n_train = len(P["a"]); mask = rc.zero_count_mask(P)
Ts = []
for arm, k in (("hl080", 500), ("hl080", 20000), ("nll", 500), ("nll", 20000)):
    S = np.load(pd / f"runs/{arm}/iteration={k}.npz")["T"]; Ts += [S.astype(np.float64), rc.reconstruct(S, mask)[0]]
def timed(f):
    r0 = resource.getrusage(resource.RUSAGE_SELF); t0 = time.perf_counter(); out = f(); w = time.perf_counter() - t0
    r1 = resource.getrusage(resource.RUSAGE_SELF); return out, w, (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
re_.BACKEND = "numba"; ref, wn, cn = timed(lambda: re_.decode_models(Ts, "full", P, walks, n_train))
re_.BACKEND, re_.DEVICE = "jax", "cpu"; re_.BATCH.update(model_batch=1, walk_batch=25, dtype="float32"); re_._DECODERS.clear()
timed(lambda: re_.decode_models(Ts[:1], "full", P, walks, n_train))                       # compile
got, wj, cj = timed(lambda: re_.decode_models(Ts, "full", P, walks, n_train))
st = [float(np.mean(np.concatenate([a[0] == b[0] for a, b in zip(mr, mg)]))) for mr, mg in zip(ref, got)]
nl = [float(np.max(np.abs(np.concatenate([a[1] for a in mr]) - np.concatenate([b[1] for b in mg])))) for mr, mg in zip(ref, got)]
fails = [[bool(np.isnan(np.concatenate([a[1] for a in m])).any()) for m in x] for x in (ref, got)]
r = dict(problem=prob, seed=seed, models=len(Ts), numba=dict(wall_per_model=wn / len(Ts), cpu_over_wall=cn / wn),
         jax_cpu=dict(wall_per_model=wj / len(Ts), cpu_over_wall=cj / wj), state_agreement=st, nll_max_abs_diff=nl, nan_numba=fails[0], nan_jax=fails[1])
print(json.dumps(r)); open(HERE / "check_cpu_jax.jsonl", "a").write(json.dumps(r) + "\n")
