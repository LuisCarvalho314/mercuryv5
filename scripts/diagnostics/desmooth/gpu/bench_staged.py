"""Staged JAX-GPU benchmark (models x walks x rollout starts). One stage per invocation; results appended to bench_staged.jsonl.
  python bench_staged.py equiv  <group>                       CkptWalkDecoder vs WalkDecoder, bitwise (states, nll)
  python bench_staged.py decode <group> <M> <wb1,wb2,...>     synchronised decode throughput
  python bench_staged.py ol     <group> <Mfilt> <Mol1,..> <Sc1,..>   batched filter + calibration, then open-loop (models x starts)
"""
import json, os, subprocess, sys, threading, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
import jax_eval as je  # noqa: E402
DEV = os.environ.get("BENCH_DEVICE", "gpu"); jax = je.setup(DEV); import jax.numpy as jnp  # noqa: E402
import evalcore as ev  # noqa: E402
from scripts.analysis import evaluate_v5 as v5  # noqa: E402
OUT = HERE / "bench_staged.jsonl"; mode, prob = sys.argv[1], sys.argv[2]
pd = ev.CAP / prob; P = dict(np.load(pd / "seed=0/problem.npz")); walks, gt, source = ev.re_.walk_context(int(P["level"]), str(ev.CAP)); n_train = len(P["a"])
nc = np.bincount(P["clone_obs"]).astype(np.int64)
files = sorted(pd.glob("seed=*/runs/*/iteration=20000.npz")) + sorted(pd.glob("seed=*/runs/*/iteration=1000.npz")) + sorted(pd.glob("seed=*/runs/*/iteration=250.npz"))
pool = [np.load(f)["T"].astype(np.float32) for f in files[:512]]
while len(pool) < 512:
    pool += pool[:512 - len(pool)]
seqs = ev.re_.indexed_walks(P, walks); segs = [(b.observations, b.actions) for x, a in seqs for b in v5.iter_training_matched_batches(x, a, batch_size=n_train)]
low = [1e9]; stop = [False]


def mem():
    while not stop[0]:
        v = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
        g = lambda k: int(next(l for l in v.splitlines() if l.startswith(k)).split(":")[1].strip(". "))  # noqa: E731
        low[0] = min(low[0], (g("Pages free") + g("Pages inactive")) * 16384 / 2**30); time.sleep(0.5)


def measured(fn):
    stop[0] = False; low[0] = 1e9; th = threading.Thread(target=mem, daemon=True); th.start()
    t0 = time.perf_counter(); r = fn(); t = time.perf_counter() - t0; stop[0] = True; th.join(); return r, t, low[0]


def emit(r):
    r = dict(device=DEV, problem=prob, **r); print(json.dumps(r), flush=True)
    with open(OUT, "a") as f:
        f.write(json.dumps(r) + "\n")


if mode == "equiv":
    sys.path.insert(0, str(ev.ROOT / "scripts")); from jax_landscape_projection import WalkDecoder
    Ts = pool[:8]; ref = WalkDecoder(nc, walk_batch=8, model_batch=8, dtype="float32").models(Ts, segs, None)
    got = je.CkptWalkDecoder(nc, 8, 8).models(Ts, segs)
    st = all(np.array_equal(a[0], b[0]) for ma, mb in zip(ref, got) for a, b in zip(ma, mb))
    nl = max(float(np.nanmax(np.abs(a[1] - b[1]))) for ma, mb in zip(ref, got) for a, b in zip(ma, mb))
    emit(dict(stage="equiv", models=8, sequences=len(segs), states_identical=st, nll_max_abs_diff=nl))

elif mode == "decode":
    M = int(sys.argv[3])
    for wb in [int(v) for v in sys.argv[4].split(",")]:
        dec = je.CkptWalkDecoder(nc, M, wb)
        _, tc, _ = measured(lambda: dec.models(pool[:M], segs))                       # first call: compile + run
        pre, t, lo = measured(lambda: dec.models(pool[:M], segs))
        bad = sum(not np.isfinite(np.concatenate([q[1] for q in m])).all() for m in pre)
        emit(dict(stage="decode", M=M, walk_batch=wb, seconds=t, seconds_per_model=t / M, models_per_hour=3600 * M / t, compile_overhead=tc - t,
                  min_avail_gb=lo, nonfinite_models=bad))

elif mode == "ol":
    # ol <group> <M models> <M_ol1,..> <Sc1,..> [ref models]: filter (GPU, vmapped over models) -> dense + calibrate (host) -> open-loop GPU
    Mf = int(sys.argv[3]); pr0 = ev.Problem(pd / "seed=0"); D0 = pr0.D0; sb, fb = ev.sb, ev.fb; nref = int(sys.argv[6]) if len(sys.argv) > 6 else 3
    bf = pr0.bf; run_m = jax.jit(jax.vmap(bf.run, in_axes=(0, None, None, None, None)))
    x, inc, cells, o, W = D0["x"], D0["inc"], D0["cells"], D0["o"], D0["W"]; m = len(nc); K = len(P["clone_obs"])
    seg_all = (inc[:, 1:] * m + x[:, :-1]) * m + x[:, 1:]
    args = tuple(jnp.asarray(v, jnp.int32) for v in (seg_all.T, x.T, cells.T, o))
    blocks_m = jax.jit(jax.vmap(bf.blocks)); Tset = np.stack(pool[:Mf])

    def filt(Mb):
        outs = []
        for m0 in range(0, Mf, Mb):
            ms = list(range(m0, min(Mf, m0 + Mb))); pad = ms + [ms[-1]] * (Mb - len(ms))
            r = run_m(blocks_m(jnp.asarray(Tset[pad])), *args); outs.append([np.asarray(v)[:len(ms)] for v in r])
        return [np.concatenate([q[i] for q in outs]) for i in range(3)]
    for Mb in [int(v) for v in sys.argv[4].split(",")][:1]:
        _, tc, _ = measured(lambda: filt(Mb)); (F0, C, KP), tf, lo = measured(lambda: filt(Mb))
        emit(dict(stage="filter", M=Mf, M_batch=Mb, seconds=tf, seconds_per_model=tf / Mf, compile_overhead=tc - tf, min_avail_gb=lo))
    t0 = time.perf_counter(); B0s, Dts = [], []
    for j in range(Mf):
        Cw, B0 = bf.to_dense(D0, F0[j], C[j], KP[:, :, j] if KP.shape[2] == Mf and KP.shape[0] != Mf else KP[j])
        B0s.append(np.concatenate(B0)); Dts.append(fb.calibrate(Cw).astype(np.float32))
    t_dense = time.perf_counter() - t0; emit(dict(stage="dense_calibrate_host", M=Mf, seconds_per_model=t_dense / Mf))
    for Sc in [int(v) for v in sys.argv[5].split(",")]:
        t0 = time.perf_counter(); plan = je.openloop_plan(sb, D0, Sc); t_plan = time.perf_counter() - t0; ol = je.make_openloop(plan, K)
        for Mo in [int(v) for v in sys.argv[4].split(",")]:
            def run():
                res = []
                for m0 in range(0, Mf, Mo):
                    ms = list(range(m0, min(Mf, m0 + Mo))); pad = ms + [ms[-1]] * (Mo - len(ms))
                    Tj = jnp.asarray(Tset[pad]); Dj = jnp.asarray(np.stack([Dts[i] for i in pad])); acc = None
                    for c in plan["chunks"]:
                        bi = np.zeros((Mo, Sc, K), np.float32); bi[:, :c["n_live"]] = np.stack([B0s[i][c["idx"]] for i in pad])
                        g = ol(Tj, Dj, jnp.asarray(bi), jnp.asarray(c["act"]), jnp.asarray(c["perm"]), jnp.asarray(c["bin"]))
                        acc = g if acc is None else acc + g
                    res.append(np.asarray(acc, np.float64)[:len(ms)])
                return np.concatenate(res)
            _, tc, _ = measured(run); Gacc, to, lo = measured(run)
            vals = [sb.value(Gacc[j].reshape(len(plan["H"]), W, plan["PER"], W), plan["N"], np.ones((W, plan["PER"]), bool))[0] for j in range(Mf)]
            emit(dict(stage="openloop", M=Mf, M_ol=Mo, start_chunk=Sc, n_chunks=len(plan["chunks"]), group_pad=plan["Gm"], seconds=to,
                      seconds_per_model=to / Mf, compile_overhead=tc - to, plan_seconds=t_plan, min_avail_gb=lo,
                      nonfinite=int(sum((~np.isfinite(v)).sum() for v in vals))))
    for j in range(nref):                                                             # reference values come from a CPU-only process (ref_openloop.py)
        emit(dict(stage="openloop_values", model=j, file=str(files[j % len(files)]), values=[float(v) for v in vals[j]]))
