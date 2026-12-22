"""Existing JAX WalkDecoder (full decoder) through room_eval.decode_models: throughput vs model batch, on GPU (jax-mps) or CPU.
  python bench_jax_decode.py <gpu|cpu> <group problem dir> <M1,M2,...> [history GB budget]"""
import json, os, subprocess, sys, threading, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent)]
import evalcore as ev  # noqa: E402
re_ = ev.re_; dev, prob, Ms = sys.argv[1], sys.argv[2], [int(v) for v in sys.argv[3].split(",")]; budget = float(sys.argv[4]) if len(sys.argv) > 4 else 1.5
pd = ev.CAP / prob; P = dict(np.load(pd / "seed=0/problem.npz")); walks, gt, source = re_.walk_context(int(P["level"]), str(ev.CAP)); n_train = len(P["a"])
runs = sorted(pd.glob("seed=*/runs/*/iteration=20000.npz")) + sorted(pd.glob("seed=*/runs/*/iteration=1000.npz"))
pool = [np.load(f)["T"].astype(np.float32) for f in runs[:max(Ms)]]
while len(pool) < max(Ms):
    pool += pool[:max(Ms) - len(pool)]
B = int(np.bincount(P["clone_obs"]).max()); L = 10000
low = [1e9]
def mem():
    while not stop:
        v = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
        g = lambda k: int(next(l for l in v.splitlines() if l.startswith(k)).split(":")[1].strip(". "))  # noqa: E731
        low[0] = min(low[0], (g("Pages free") + g("Pages inactive")) * 16384 / 2**30); time.sleep(0.5)
re_.BACKEND, re_.DEVICE = "jax", dev; out = []
for M in Ms:
    wb = int(max(1, min(25, budget * 2**30 // (8 * M * L * B))))
    re_.BATCH.update(model_batch=M, walk_batch=wb, dtype="float32"); re_._DECODERS.clear()
    stop = False; low[0] = 1e9; th = threading.Thread(target=mem, daemon=True); th.start()
    t0 = time.perf_counter(); re_.decode_models(pool[:M], "full", P, walks, n_train); t_first = time.perf_counter() - t0      # includes compilation
    t0 = time.perf_counter(); pre = re_.decode_models(pool[:M], "full", P, walks, n_train); t = time.perf_counter() - t0
    stop = True; th.join()
    bad = sum(not np.isfinite(np.concatenate([q[1] for q in m])).all() for m in pre)
    r = dict(device=dev, problem=prob, M=M, walk_batch=wb, seconds=t, seconds_per_model=t / M, models_per_hour=3600 * M / t, compile_overhead=t_first - t,
             min_avail_gb=low[0], nonfinite_models=bad); out.append(r); print(json.dumps(r), flush=True)
f = HERE / "bench_jax_decode.jsonl"
with open(f, "a") as fh:
    for r in out:
        fh.write(json.dumps(r) + "\n")
