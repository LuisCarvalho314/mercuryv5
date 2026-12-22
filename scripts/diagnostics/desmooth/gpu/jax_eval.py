"""Batched JAX evaluation kernels (jax-mps GPU or CPU), float32, no floors. Import after selecting the device with setup().

CkptWalkDecoder   jax_landscape_projection.WalkDecoder's full decoder (same blocks, start, pick, em_core recursions and the same
                  nll formula), vmapped over models, with a checkpointed backward: the forward stores only the filter at every
                  R-th step and the per-step normaliser c; each R-step chunk is recomputed for the backward pass. Memory per
                  (model, walk) pair: ~8 bytes per step (c, state) instead of 8 B.  Blocks are shared by index across walks.
BatchFilter       filter_bench.BlockFilter.run vmapped over models (in-scan calibration counts, beliefs at stride starts).
batch_openloop    backfill.openloop for M models x all starts: per step the 4 action GEMMs on dense beliefs, selected by action
                  (no per-start transition copies); scoring aggregates beliefs per (bin, true cell) before applying each model's
                  calibration matrices (no per-start calibration copies).
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[4]                      # repository root (tracked copy under scripts/diagnostics)


def setup(device):
    if device == "gpu":
        os.environ.setdefault("JAX_PLATFORMS", "mps")
    import importlib.util
    if importlib.util.find_spec("jax") is None:                  # legacy layout (unified uv env: JAX installed)
        site = str(next((ROOT / (".venv-jax" if device == "cpu" else ".venv-jaxmps") / "lib").glob("python3.*")) / "site-packages")
        if site not in sys.path:
            sys.path.append(site)
    sys.path.insert(0, str(ROOT / "scripts/em_prob")); sys.path.insert(0, str(ROOT / "scripts"))
    import em_core  # noqa: F401  (CPU / threading flags before JAX starts)
    import jax
    jax.config.update("jax_enable_x64", False)
    return jax


class CkptWalkDecoder:
    def __init__(self, n_clones, model_batch, walk_batch, R=100):
        import jax, jax.numpy as jnp, em_core as ec
        n_clones = np.asarray(n_clones, int); self.Bm, self.Bw, self.R = int(model_batch), int(walk_batch), int(R)
        self.K, self.m = int(n_clones.sum()), len(n_clones); self.jax, self.jnp = jax, jnp
        self.ids, self.valid = ids, valid = ec.padded_clones(np.repeat(np.arange(self.m), n_clones)); m = self.m; D = jnp.float32
        a, x, y = (v.ravel() for v in np.meshgrid(np.arange(4), np.arange(m), np.arange(m), indexing="ij"))
        val = (valid[x][:, :, None] & valid[y][:, None, :]).astype(np.float32); clones = jnp.asarray(n_clones); mask = jnp.asarray(valid)
        self.blocks = jax.jit(jax.vmap(lambda T: T[a[:, None, None], ids[x][:, :, None], ids[y][:, None, :]] * val))
        pick = lambda w, sym: jnp.where(mask[sym], w, -1.).argmax(-1)  # noqa: E731
        start = lambda x0: mask[x0].astype(D) / clones[x0][:, None].astype(D)  # noqa: E731
        R = self.R

        def step_f(f, s, G):
            p = jnp.einsum("bi,bij->bj", f, G[s]); c = p.sum(-1); return p / c[:, None], c

        def full(G, seg, xs):                       # seg [n-1, Bw] (n-1 = nch * R + tail handled by padding), xs [n, Bw]
            n1 = seg.shape[0]; nch = -(-n1 // R); pad = nch * R - n1
            segp = jnp.concatenate([seg, jnp.zeros((pad, seg.shape[1]), seg.dtype)]); live = jnp.arange(nch * R) < n1
            f0 = start(xs[0])

            def fchunk(f, inp):                     # forward over one chunk: carry the filter, emit c; store chunk-start filter
                sc, lv = inp

                def st(f, z):
                    s, l = z; g, c = step_f(f, s, G); return jnp.where(l, g, f), c
                fN, c = jax.lax.scan(st, f, (sc, lv)); return fN, (f, c)
            _, (fstart, c) = jax.lax.scan(fchunk, f0, (segp.reshape(nch, R, -1), live.reshape(nch, R)))
            xsp = jnp.concatenate([xs[1:], jnp.zeros((pad, xs.shape[1]), xs.dtype)]).reshape(nch, R, -1)

            def bchunk(b, inp):                     # recompute the chunk's filters, then the backward steps of the chunk
                fs, sc, lv, xc = inp

                def st(f, z):
                    s, l = z; g, _ = step_f(f, s, G); g = jnp.where(l, g, f); return g, g
                _, nxt = jax.lax.scan(st, fs, (sc, lv))                     # nxt[r] = f_{t+1}

                def bs(b, z):
                    s, l, nx, xx = z; nb = jnp.einsum("bij,bj->bi", G[s], b); nb = nb / nb.sum(-1, keepdims=True)
                    return jnp.where(l, nb, b), pick(nx * b, xx)
                b, stt = jax.lax.scan(bs, b, (sc, lv, nxt, xc), reverse=True); return b, stt
            b0, st = jax.lax.scan(bchunk, start(xs[-1]), (fstart, segp.reshape(nch, R, -1), live.reshape(nch, R), xsp), reverse=True)
            st = st.reshape(nch * R, -1)[:n1]
            return jnp.concatenate([pick(f0 * b0, xs[0])[None], st]), c.reshape(nch * R, -1)[:n1]
        self.run = jax.jit(jax.vmap(full, in_axes=(0, None, None)))

    def models(self, Ts, sequences):
        """Same output as WalkDecoder.models(Ts, sequences, None): per tensor, per sequence (global states, nll bits)."""
        jnp = self.jnp; out = []
        for k in range(0, len(Ts), self.Bm):
            part_T = list(Ts[k:k + self.Bm]); G = self.blocks(jnp.asarray(np.stack(part_T + [part_T[-1]] * (self.Bm - len(part_T))), jnp.float32))
            res = [[None] * len(sequences) for _ in part_T]; first = self.ids[:, 0]; m = self.m
            for n in sorted({len(x) for x, _ in sequences}):
                same = [i for i, (x, _) in enumerate(sequences) if len(x) == n]
                for j0 in range(0, len(same), self.Bw):
                    part = same[j0:j0 + self.Bw]; pad = part + [part[-1]] * (min(self.Bw, len(same)) - len(part))
                    x = np.stack([sequences[i][0] for i in pad], 1); a = np.stack([sequences[i][1] for i in pad], 1)
                    st, c = (np.asarray(v) for v in self.run(G, jnp.asarray((a[1:] * m + x[:-1]) * m + x[1:], jnp.int32), jnp.asarray(x, jnp.int32)))
                    c = c.astype(np.float64); st = st.astype(np.int64)
                    for b in range(len(part_T)):
                        for j, i in enumerate(part):
                            k0 = self.valid[x[0, j]].sum(); ok = np.isfinite(c[b, :, j]).all() and (c[b, :, j] > 0).all()
                            res[b][i] = (first[x[:, j]] + st[b, :, j], -np.log2(np.r_[k0 / self.K, c[b, :, j]]) if ok else np.full(n, np.nan))
            out += res
        return out


def batch_filter(fb_mod, d):
    """filter_bench.BlockFilter.run vmapped over models (same scan, same in-scan calibration); blocks come from the decoder
    (identical construction). Returns (bf, run_m(G [M,...], seg, x, cell, o))."""
    import jax
    bf = fb_mod.BlockFilter(d, d["W"])
    return bf, jax.jit(jax.vmap(bf.run, in_axes=(0, None, None, None, None)))


def openloop_plan(sb, D0, Sc):
    """Model-independent schedule of the open-loop protocol (backfill.openloop): starts in the reference order, cut into chunks of
    Sc; per chunk: actions [HMAX, Sc], and per scored horizon the starts grouped by true cell (perm [nH, n, Gm], bin [nH, n, Gm];
    padding -> dropped bin W*PER). Gm is common to all chunks (one compilation)."""
    H, HMAX, PER, W, n = list(sb.H), sb.HMAX, sb.PER, D0["W"], D0["n"]; cells, inc = D0["cells"], D0["inc"]
    wi = np.concatenate([np.full(len(s), w) for w, s in enumerate(D0["starts"])]); t = np.concatenate(D0["starts"]); S = len(t)
    N = np.zeros((W, PER)); np.add.at(N, (wi, t % PER), 1); bins = wi * PER + t % PER; chunks = []
    for c0 in range(0, S, Sc):
        idx = np.arange(c0, min(S, c0 + Sc)); tr = np.stack([cells[wi[idx], t[idx] + k] for k in H])
        chunks.append(dict(idx=idx, act=np.stack([inc[wi[idx], t[idx] + k + 1] for k in range(HMAX)]), truth=tr))
    Gm = max(int(np.bincount(c["truth"][h], minlength=n).max()) for c in chunks for h in range(len(H)))
    for c in chunks:
        nI = len(c["idx"]); perm = np.zeros((len(H), n, Gm), np.int32); bn = np.full((len(H), n, Gm), W * PER, np.int32)
        for h in range(len(H)):
            o = np.argsort(c["truth"][h], kind="stable"); cnt = np.bincount(c["truth"][h], minlength=n); st = np.r_[0, np.cumsum(cnt)[:-1]]
            for q in np.nonzero(cnt)[0]:
                sel = o[st[q]:st[q] + cnt[q]]; perm[h, q, :cnt[q]] = sel; bn[h, q, :cnt[q]] = bins[c["idx"][sel]]
        act = np.zeros((HMAX, Sc), np.int32); act[:, :nI] = c["act"]
        c.update(perm=perm, bin=bn, act=act, n_live=nI)
    return dict(chunks=chunks, N=N, S=S, Gm=Gm, H=H, HMAX=HMAX, PER=PER, W=W, n=n, Sc=Sc)


def make_openloop(plan, K):
    """jit(vmap over models) of one start chunk: f(T [M,4,K,K], Dt [M,n,K,W], b [M,Sc,K], act, perm, bin) -> [M, nH, W*PER, W] scores
    summed per (bin, walk). Propagation is dense (beliefs carry no evidence); scoring is one GEMM per true-cell group."""
    import jax, jax.numpy as jnp
    H, W, PER, n, Gm = plan["H"], plan["W"], plan["PER"], plan["n"], plan["Gm"]; nb = W * PER + 1

    def prop(b, act_seg, T):
        def st(b, a):
            P = jnp.einsum("sk,akj->asj", b, T); return jnp.take_along_axis(P, a[None, :, None], 0)[0], None
        return jax.lax.scan(st, b, act_seg)[0]

    def one(T, Dt, b, act, perm, bn):
        out = []; k0 = 0
        for hi, k in enumerate(H):
            if k > k0:
                b = prop(b, act[k0:k], T); k0 = k
            sc = jnp.einsum("ngk,nkw->ngw", b[perm[hi]], Dt)
            out.append(jax.ops.segment_sum(sc.reshape(n * Gm, W), bn[hi].reshape(-1), num_segments=nb)[:W * PER])
        return jnp.stack(out)
    return jax.jit(jax.vmap(one, in_axes=(0, 0, 0, None, None, None)))
