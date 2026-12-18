"""Benchmark em_core.EMPacked per room size and accumulator -> one JSON line per (N, stats, chunk).

Problem: validate_packed.room_problem(N) (exact N x N room, 1,000 transitions per cell, p0.8 policy). Measures
compile seconds of step_nll / step_asym, sustained seconds per iteration (median of `reps` after one warm call),
XLA temp bytes, and the process peak RSS. One configuration per process (run sequentially for clean timings):

  <jax python> scripts/em_prob/bench_packed.py N stats chunk [reps]
"""
from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import em_core as ec  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from validate_packed import room_problem  # noqa: E402


def main():
    N, stats, chunk = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]); reps = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    P = room_problem(N); L = ec.layout(P["x"], P["a"], P["clone_obs"])
    t0 = time.perf_counter(); E = ec.EMPacked(L, stats=stats, chunk=chunk); build_s = time.perf_counter() - t0
    T = jnp.asarray(P["T0"]); R = 0.5 * T + 0.5 / T.shape[-1]                 # a distinct, row-normalised teacher
    out = dict(N=N, n=E.n, M=L.M, S=L.n_seg, stats=stats, chunk=chunk, build_seconds=build_s)
    for name, f, args in (("nll", E.step_nll, (T,)), ("asym", E.step_asym, (T, R))):
        t0 = time.perf_counter(); c = f.lower(*args).compile(); comp = time.perf_counter() - t0
        jax.block_until_ready(c(*args)); times = []
        for _ in range(reps):
            t0 = time.perf_counter(); jax.block_until_ready(c(*args)); times.append(time.perf_counter() - t0)
        m = c.memory_analysis()
        out[name] = dict(compile_seconds=comp, seconds_per_iteration=float(np.median(times)),
                         temp_GB=m.temp_size_in_bytes / 1e9, argument_GB=m.argument_size_in_bytes / 1e9)
    out["peak_rss_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
