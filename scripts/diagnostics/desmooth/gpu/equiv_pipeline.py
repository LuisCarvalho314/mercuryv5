"""Equivalence of each de-duplicated piece with the original (CPU only): held-out, fused decode + filter, JAX f32 open-loop vs np64."""
import json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
import pipeline as pl
jax = pl.init("cpu")
import evalcore as ev, reconstruct as rc  # noqa: E401,E402
re_ = ev.re_; re_.BACKEND, re_.DEVICE = "jax", "cpu"; re_.BATCH.update(model_batch=1, walk_batch=25, dtype="float32")
out = []
for prob, seed, arm, k in (("N7_n20000", 2, "hl040", 5000), ("L23_GT2_n5000", 4, "hl080", 1000), ("R9x5_n5000", 1, "nll", 20000)):
    pr = ev.Problem(ev.CAP / prob / f"seed={seed}"); P = pr.P; S = np.load(ev.CAP / prob / f"seed={seed}/runs/{arm}/iteration={k}.npz")["T"]
    R = rc.reconstruct(S, rc.zero_count_mask(P))[0]; nc = np.bincount(P["clone_obs"]).astype(np.int64)
    seqs = re_.indexed_walks(P, pr.walks); full_walks = pr.n_train >= 10000
    segs = seqs if full_walks else [(b.observations, b.actions) for x, a in seqs for b in re_.v5.iter_training_matched_batches(x, a, batch_size=pr.n_train)]
    fd = pl.FusedDecoder(nc, pr.D0)
    for lab, T in (("smoothed", S.astype(np.float64)), ("unsmoothed", R)):
        r = dict(case=[prob, seed, arm, k, lab])
        ref_pre = re_.decode_models([T], "full", P, pr.walks, pr.n_train)[0]
        t0 = time.perf_counter(); pre, filt = fd.decode(T, segs, pr.D0 if full_walks else None); r["fused_decode_s"] = time.perf_counter() - t0
        r["decode_states_identical"] = all(np.array_equal(a[0], b[0]) for a, b in zip(ref_pre, pre))
        r["decode_nll_maxdiff"] = max(float(np.max(np.abs(a[1] - b[1]))) for a, b in zip(ref_pre, pre))
        row, rec, dec = re_.canonical(T, arm, P, pr.walks, pr.gt, pr.source, k, pr.n_train, "full", pre=pre)
        t0 = time.perf_counter(); h0 = re_.leave_one_walk_in(T, P, pr.walks, pr.gt, dec)["stats"]; r["heldout_orig_s"] = time.perf_counter() - t0
        pl.heldout_fast(re_, T, P, pr.walks, pr.gt, dec)
        t0 = time.perf_counter(); h1 = pl.heldout_fast(re_, T, P, pr.walks, pr.gt, dec)["stats"]; r["heldout_fast_s"] = time.perf_counter() - t0
        r["heldout_identical"] = h0 == h1
        d = dict(pr.D0, T32=np.asarray(T, np.float32))
        t0 = time.perf_counter(); F0, C, Kb = pr.bf(d); r["filter_s"] = time.perf_counter() - t0
        if filt is not None:
            r["fused_filter_maxdiff"] = [float(np.max(np.abs(a - b))) for a, b in zip((F0, C, Kb), filt)]
            r["fused_filter_identical"] = all(np.array_equal(a, b) for a, b in zip((F0, C, Kb), filt))
        Cw, B0 = pr.bf.to_dense(d, F0, C, Kb); Dt = ev.fb.calibrate(Cw)
        t0 = time.perf_counter(); m64, per64, nst, dr64 = pl.openloop_np64_mass(d, Dt, B0, ev.sb); r["np64_s"] = time.perf_counter() - t0
        prop = pl.Propagator(ev.sb, pr.D0, len(P["clone_obs"]), Mo=1); B0c = np.concatenate(B0).astype(np.float32)
        prop.collect(prop.submit([d["T32"]], [Dt], [B0c]))
        t0 = time.perf_counter(); m32, per32, _, dr32 = prop.collect(prop.submit([d["T32"]], [Dt], [B0c]))[0]; r["jax32_cpu_s"] = time.perf_counter() - t0
        r["openloop_f32_vs_f64"] = [float(v) for v in np.abs(m32 - m64)]
        r["mass_drift_max_f64"] = dr64[:, 0].tolist(); r["mass_drift_max_f32"] = dr32[:, 0].tolist()
        out.append(r); print(json.dumps(r), flush=True)
open(HERE / "equiv_pipeline.jsonl", "a").write("".join(json.dumps(r) + "\n" for r in out))
