"""Exploratory benchmark: causal filtering for the stride-16 soft-aligned open-loop evaluation (standalone; evaluation only).

Variants (each run in its own process: clean timing and peak RSS):
  R        reference: the stride benchmark's dense NumPy filter (float64 of the stored float32 T), 10 walks per chunk,
           full posteriors materialised, calibration counts by np.add.at, starts gathered at stride 16
  A        existing JAX evaluator: room_eval/WalkDecoder lag-one pass (JIT lax.scan over deterministic emission blocks,
           25 walks per batch). It returns argmax clones and NLL only, so it is timed but cannot feed the open-loop metric.
  E<bs>    new: em_core.batch_forward's recursion on WalkDecoder's emission blocks, float32, walk batch bs; per-walk
           posterior-weighted calibration counts accumulated inside the scan, beliefs kept only at stride-16 starts
  dense    ablation of the block restriction: the same E kernel on dense K x K transitions with an emission mask
Each variant is followed by the same calibration, open-loop propagation and 100-fold scoring as stride_bench.one.

  python filter_bench.py run <ckpt> <variant> <out.json>
  python filter_bench.py validate <ckpt>
"""
from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = next(_p for _p in Path(__file__).resolve().parents if (_p / "pyproject.toml").exists())
HERE = Path(__file__).resolve().parent
STRIDE_DIR = ROOT / "results/diagnostics/stride_benchmark"
sys.path[:0] = [str(STRIDE_DIR), str(ROOT / "results/diagnostics/calibration_methods_smoke")]
STRIDE, CACHE = 16, HERE / "jax_cache"


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def jax_setup():
    import importlib.util
    if importlib.util.find_spec("jax") is None:                  # legacy layout (unified uv env: JAX installed)
        site = str(next((ROOT / ".venv-jax" / "lib").glob("python3.*")) / "site-packages")
        if site not in sys.path:
            sys.path.append(site)
    sys.path.insert(0, str(ROOT / "scripts" / "em_prob")); sys.path.insert(0, str(ROOT / "scripts"))
    import em_core as ec  # noqa: F401  (CPU, single-thread XLA flags before JAX starts)
    import jax
    jax.config.update("jax_compilation_cache_dir", str(CACHE)); jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.2)
    jax.config.update("jax_enable_x64", False)
    return ec, jax, jax.numpy


def load(label):
    import calib_study as cs
    import stride_bench as sb
    room, arm, it = sb.CKPTS[label]; base = cs.CAP / room / "seed=0"
    P = np.load(base / "problem.npz"); co = np.asarray(P["clone_obs"]); level = int(P["level"])
    walks, gt, source = cs.re_.walk_context(level, str(cs.CAP)); seqs = cs.re_.indexed_walks(P, walks)
    x = np.stack([s[0] for s in seqs]); inc = np.stack([s[1] for s in seqs])
    cells = np.stack([np.asarray(c, np.int64) for c in walks["gt_exact_per_walk"]]); n = int(cells.max()) + 1
    sym = np.asarray(P["sym_of_pos"]); assert np.array_equal(sym[cells], x)
    T32 = np.load(base / f"runs/{arm}/iteration={it}.npz")["T"]
    W, L = x.shape; o = sb.offsets(W)[0] % STRIDE; S = L - sb.HMAX
    starts = [np.arange(o[w], S, STRIDE) for w in range(W)]
    return dict(cs=cs, sb=sb, co=co, x=x, inc=inc, cells=cells, n=n, sym=sym, T32=T32, W=W, L=L, o=o, S=S, starts=starts, P=P)


# ------------------------------------------------------------------ R: reference
def filter_reference(d):
    cs, T = d["cs"], d["T32"].astype(np.float64); W, K = d["W"], len(d["co"]); Cw = np.zeros((W, d["n"], K)); B0 = []
    for c0 in range(0, W, 10):
        ids = list(range(c0, min(W, c0 + 10))); F = cs.filters(T, d["co"], d["x"][ids], d["inc"][ids])
        for j, w in enumerate(ids):
            np.add.at(Cw[w], d["cells"][w], F[j]); B0.append(F[j, d["starts"][w]].astype(np.float32))
        del F
    return Cw, B0


# ------------------------------------------------------------------ E: block filter with in-scan calibration
class BlockFilter:
    def __init__(self, d, bs, dense=False):
        ec, jax, jnp = jax_setup(); self.jax, self.jnp, self.bs, self.dense = jax, jnp, bs, dense
        co = d["co"]; K = len(co); m = int(co.max()) + 1; n_clones = np.bincount(co)
        ids, valid = ec.padded_clones(co); M = ids.shape[1]; self.ids, self.valid, self.m, self.K, self.M = ids, valid, m, K, M
        a, xx, yy = (v.ravel() for v in np.meshgrid(np.arange(4), np.arange(m), np.arange(m), indexing="ij"))
        val = (valid[xx][:, :, None] & valid[yy][:, None, :]).astype(np.float32)
        self.blocks = jax.jit(lambda T: T[a[:, None, None], ids[xx][:, :, None], ids[yy][:, None, :]] * val)   # WalkDecoder's blocks
        mask = jnp.asarray(valid, jnp.float32); clones = jnp.asarray(n_clones, jnp.float32); n = d["n"]
        E = np.zeros((m, K), np.float32); E[co, np.arange(K)] = 1; Ej = jnp.asarray(E)
        L = d["L"]; nch = (L - 1) // STRIDE; tail = (L - 1) - nch * STRIDE; self.nch = nch
        Sdim = K if dense else M

        def run(G, seg, x, cell, o):                    # seg/x/cell: [L(-1), B]; o: [B]
            B = x.shape[1]; br = jnp.arange(B)
            f0 = Ej[x[0]] / clones[x[0]][:, None] if dense else mask[x[0]] / clones[x[0]][:, None]
            C0 = jnp.zeros((B, n, Sdim), jnp.float32).at[br, cell[0]].add(f0)

            def step(carry, inp):
                f, C, keep = carry; s, xt, ct, t = inp
                if dense:
                    p = jnp.einsum("bi,bij->bj", f, G[s]) * Ej[xt]           # s = action into x_t
                else:
                    p = jnp.einsum("bi,bij->bj", f, G[s])                    # block of (a_t, x_{t-1}, x_t)
                f = p / p.sum(-1, keepdims=True); C = C.at[br, ct].add(f)
                keep = jnp.where(((t - o) % STRIDE == 0)[:, None], f, keep)
                return (f, C, keep), None

            ts = jnp.arange(1, L)
            inp = (seg, x[1:], cell[1:], ts)
            head = jax.tree_util.tree_map(lambda v: v[:nch * STRIDE].reshape((nch, STRIDE) + v.shape[1:]), inp)
            rest = jax.tree_util.tree_map(lambda v: v[nch * STRIDE:], inp)

            def chunk(carry, cin):
                carry, _ = jax.lax.scan(step, carry, cin); return carry, carry[2]
            carry, keeps = jax.lax.scan(chunk, (f0, C0, f0), head)
            if tail:
                carry, _ = jax.lax.scan(step, carry, rest)
            return f0, carry[1], keeps                                        # keeps[j] = belief at t = 16 j + o (o >= 1) / 16 (j + 1) (o = 0)
        self.run = jax.jit(run)

    def __call__(self, d):
        jnp = self.jnp; T = d["T32"]; x, inc, cells, o, W = d["x"], d["inc"], d["cells"], d["o"], d["W"]
        G = jnp.asarray(T) if self.dense else self.blocks(jnp.asarray(T))
        seg_all = inc[:, 1:] if self.dense else (inc[:, 1:] * self.m + x[:, :-1]) * self.m + x[:, 1:]
        Cb, Kb, F0 = [], [], []
        for c0 in range(0, W, self.bs):
            ids = list(range(c0, min(W, c0 + self.bs))); pad = ids + [ids[-1]] * (self.bs - len(ids))
            f0, C, keeps = self.run(G, jnp.asarray(seg_all[pad].T, jnp.int32), jnp.asarray(x[pad].T, jnp.int32),
                                    jnp.asarray(cells[pad].T, jnp.int32), jnp.asarray(o[pad], jnp.int32))
            f0, C, keeps = (np.asarray(v.block_until_ready()) for v in (f0, C, keeps))
            F0.append(f0[:len(ids)]); Cb.append(C[:len(ids)]); Kb.append(keeps[:, :len(ids)])
        return np.concatenate(F0), np.concatenate(Cb), np.concatenate(Kb, 1)

    def to_dense(self, d, F0, Cb, Kb):
        """Block outputs -> Cw [W, n, K] (float64 sums of float32 terms) and starting beliefs as R gives them."""
        W, K, n = d["W"], self.K, d["n"]; Cw = np.zeros((W, n, K)); B0 = []
        if self.dense:
            Cw[:] = Cb
        else:
            sc = d["sym"][np.arange(n)]
            for s in range(n):
                v = self.valid[sc[s]]; Cw[:, s, self.ids[sc[s]][v]] = Cb[:, s, v]
        for w in range(W):
            o = d["o"][w]; tt = d["starts"][w]
            j = (tt - o) // STRIDE - (0 if o else 1)                          # chunk index holding t
            blk = np.where((tt == 0)[:, None], F0[w][None], Kb[np.maximum(j, 0), w])
            if self.dense:
                B0.append(blk.astype(np.float32)); continue
            out = np.zeros((len(tt), K), np.float32); sy = d["x"][w, tt]
            for q in np.unique(sy):
                sel = sy == q; v = self.valid[q]; out[np.ix_(sel, self.ids[q][v])] = blk[sel][:, v]
            B0.append(out)
        return Cw, B0


# ------------------------------------------------------------------ calibration, propagation, scoring (as stride_bench.one)
def calibrate(Cw):
    col = Cw.sum(1)
    D = np.where(col[:, :, None] > 0, np.transpose(Cw, (0, 2, 1)) / np.where(col > 0, col, 1)[:, :, None], 0.)
    return np.ascontiguousarray(np.transpose(D, (2, 1, 0)))


def openloop(d, Dt, B0):
    sb = d["sb"]; H, PER, W = sb.H, sb.PER, d["W"]; T = d["T32"].astype(np.float64); cells, inc = d["cells"], d["inc"]
    G = np.zeros((len(H), W, PER, W)); N = np.zeros((W, PER)); tp = ts = 0.
    wi_all = np.concatenate([np.full(len(s), w) for w, s in enumerate(d["starts"])]); t_all = np.concatenate(d["starts"])
    b_all = np.concatenate(B0); np.add.at(N, (wi_all, t_all % PER), 1)
    for c0 in range(0, len(t_all), 40000):
        wi, t, b = wi_all[c0:c0 + 40000], t_all[c0:c0 + 40000], b_all[c0:c0 + 40000].astype(np.float64)
        bin_ = wi * PER + t % PER; order = np.argsort(bin_, kind="stable"); ub, first = np.unique(bin_[order], return_index=True)
        for k in range(sb.HMAX + 1):
            if k in H:
                a = time.perf_counter(); truth = cells[wi, t + k]; sc = np.empty((len(t), W))
                for s in np.unique(truth):
                    sel = truth == s; sc[sel] = b[sel] @ Dt[s]
                Gh = G[H.index(k)].reshape(W * PER, W); Gh[ub] += np.add.reduceat(sc[order], first, axis=0); ts += time.perf_counter() - a
            if k < sb.HMAX:
                a = time.perf_counter(); act = inc[wi, t + k + 1]; nb = np.empty_like(b)
                for a_ in range(4):
                    sel = act == a_; nb[sel] = b[sel] @ T[a_]
                b = nb; tp += time.perf_counter() - a
    return sb.value(G, N, np.ones((W, PER), bool))[0], tp, ts


def run(label, variant, out):
    t_start = time.perf_counter(); d = load(label); tm = dict(load=time.perf_counter() - t_start); res = dict(label=label, variant=variant, K=len(d["co"]))
    if variant == "A":
        ec, jax, jnp = jax_setup()
        sys.path.insert(0, str(ROOT / "scripts")); from jax_landscape_projection import WalkDecoder
        a = time.perf_counter(); dec = WalkDecoder(np.bincount(d["co"]), walk_batch=25, dtype="float32", cache_dir=CACHE); tm["setup"] = time.perf_counter() - a
        seqs = [(d["x"][w], d["inc"][w]) for w in range(d["W"])]
        for k in ("first_call", "steady"):
            a = time.perf_counter(); r = dec(d["T32"], seqs, 1); tm[k] = time.perf_counter() - a
        tm["compile"] = tm["first_call"] - tm["steady"]; tm["filter"] = tm["steady"]
    else:
        if variant == "R":
            a = time.perf_counter(); Cw, B0 = filter_reference(d); tm["filter"] = time.perf_counter() - a; tm["compile"] = 0.
        else:
            bs = d["W"] if variant == "dense" else int(variant[1:])
            a = time.perf_counter(); bf = BlockFilter(d, bs, dense=variant == "dense"); tm["setup"] = time.perf_counter() - a
            a = time.perf_counter(); outb = bf(d); tm["first_call"] = time.perf_counter() - a
            a = time.perf_counter(); outb = bf(d); tm["steady"] = time.perf_counter() - a
            a = time.perf_counter(); Cw, B0 = bf.to_dense(d, *outb); tm["unpack"] = time.perf_counter() - a
            tm["compile"] = tm["first_call"] - tm["steady"]; tm["filter"] = tm["steady"] + tm["unpack"]
        a = time.perf_counter(); Dt = calibrate(Cw); tm["calibration"] = time.perf_counter() - a
        val, tm["propagation"], tm["scoring"] = openloop(d, Dt, B0)
        ref = np.load(STRIDE_DIR / "runs" / f"{label.replace(' ', '_')}_s{STRIDE}.npz")
        rv = d["sb"].value(ref["G"], ref["N"], np.ones((d["W"], d["sb"].PER), bool))[0]
        res.update(value=val.tolist(), max_abs_diff_vs_stride16_reference=float(np.abs(val - rv).max()))
    tm["total"] = time.perf_counter() - t_start
    # steady-state end to end: what a long-lived process pays once the program is compiled (and the walk cache loaded)
    # steady state in a long-lived process: compiled program and walk cache already loaded
    tm["steady_end_to_end"] = None if variant == "A" else tm["filter"] + tm["calibration"] + tm["propagation"] + tm["scoring"]
    res.update(timings=tm, peak_rss_mb=rss()); Path(out).write_text(json.dumps(res, indent=1))
    print(label, variant, {k: (round(v, 2) if v is not None else None) for k, v in tm.items()}, "peakMB", round(rss()),
          "dev", res.get("max_abs_diff_vs_stride16_reference"), flush=True)


def validate(label):
    """Full causal posteriors, calibration counts and open-loop values of E against the reference, all 100 walks."""
    d = load(label); cs = d["cs"]; T = d["T32"].astype(np.float64); bf = BlockFilter(d, 25); jax, jnp = bf.jax, bf.jnp
    G = bf.blocks(jnp.asarray(d["T32"])); m = bf.m; mask = jnp.asarray(bf.valid, jnp.float32); clones = jnp.asarray(np.bincount(d["co"]), jnp.float32)

    @jax.jit
    def full(G, seg, x0):                                                   # all block posteriors (validation only)
        f0 = mask[x0] / clones[x0][:, None]

        def step(f, s):
            p = jnp.einsum("bi,bij->bj", f, G[s]); f = p / p.sum(-1, keepdims=True); return f, f
        return f0, jax.lax.scan(step, f0, seg)[1]
    worst_post = 0.; worst_rel_calib = 0.
    F0, Cb, Kb = bf(d); Cw_e, B0_e = bf.to_dense(d, F0, Cb, Kb); Cw_r, B0_r = filter_reference(d)
    for c0 in range(0, d["W"], 10):
        ids = list(range(c0, c0 + 10)); Fr = cs.filters(T, d["co"], d["x"][ids], d["inc"][ids])
        seg = (d["inc"][ids, 1:] * m + d["x"][ids, :-1]) * m + d["x"][ids, 1:]
        f0, Fb = (np.asarray(v) for v in full(G, jnp.asarray(seg.T, jnp.int32), jnp.asarray(d["x"][ids, 0], jnp.int32)))
        Fb = np.concatenate([f0[None], Fb])                                  # [L, B, M]
        for j, w in enumerate(ids):
            Fe = np.zeros((d["L"], bf.K))
            for q in np.unique(d["x"][w]):
                sel = d["x"][w] == q; v = bf.valid[q]; Fe[np.ix_(sel, bf.ids[q][v])] = Fb[sel, j][:, v]
            worst_post = max(worst_post, float(np.abs(Fe - Fr[j]).max()))
    worst_rel_calib = float((np.abs(Cw_e - Cw_r).max(axis=(1, 2)) / Cw_r.max(axis=(1, 2))).max())
    Dr, De = calibrate(Cw_r), calibrate(Cw_e)
    vr, _, _ = openloop(d, Dr, B0_r); ve, _, _ = openloop(d, De, B0_e)
    res = dict(label=label, max_abs_posterior_diff_all_walks_all_steps=worst_post, max_rel_calibration_count_diff=worst_rel_calib,
               max_abs_soft_map_diff=float(np.abs(Dr - De).max()), max_abs_start_belief_diff=float(max(np.abs(a - b).max() for a, b in zip(B0_r, B0_e))),
               value_reference=vr.tolist(), value_E=ve.tolist(), max_abs_value_diff=float(np.abs(vr - ve).max()))
    (HERE / f"validate_{label.replace(' ', '_')}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        validate(sys.argv[2])
