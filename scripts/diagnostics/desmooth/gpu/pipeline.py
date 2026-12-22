"""Isolated, de-duplicated evaluation pipeline for the desmoothing trial (same metrics as evalcore.Problem / backfill_desmooth).

Redundancy removed (exact):
  heldout_fast      leave_one_walk_in with the model-independent per-level constants cached (positions, T_cell, walk records,
                    per-walk action counts), row_normalise(T) hoisted out of the 100-fold loop, and the per-walk co-occurrence
                    of one-hot decoded states computed as an integer bincount (np.add.at on an identity row per step before).
  FusedDecoder      the full decoder (WalkDecoder.full: same blocks / start / pick / em_core recursions / nll); for full-walk groups
                    (n_train >= 10k: one training-matched segment = the whole walk) its forward history is the E8 block filter
                    run from the same uniform start, so the open-loop calibration counts and stride-16 start beliefs are taken
                    from it (same sequential float32 accumulation as BlockFilter.run) instead of a second forward pass.
Open-loop propagation (the protocol's filter + calibration unchanged):
  "np64"  backfill.openloop (float64, the validated reference)
  "jax32" jax_eval.make_openloop on CPU (float32)        "gpu32" the same kernel on the GPU (float32)
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent)]


def init(platforms="cpu"):
    """Before any JAX import. platforms: "cpu" (CPU worker) or "mps,cpu" (GPU service)."""
    os.environ["JAX_PLATFORMS"] = platforms
    import jax_eval as je
    jax = je.setup("gpu" if "mps" in platforms else "cpu"); os.environ["JAX_PLATFORMS"] = platforms
    return jax


_LEVEL = {}


def heldout_fast(re_, T, P, walks, gt, decoded, soft_maps=None):
    """room_eval.leave_one_walk_in (hard calibration: decoded clone -> argmax cell of calibration walk c), exact.
    soft_maps [W, K, n] (optional): calibration_methods_smoke method C soft maps of the same calibration walks, i.e. walk c's
    filtered-posterior occupancy normalised per clone (fb.calibrate of the open-loop filter counts; unseen clones -> unmatched).
    The soft variant uses the same test walks, source weights (hard, decoded) and TV weighting; only the map differs."""
    key = (int(P["level"]), id(walks))
    if key not in _LEVEL:
        positions = np.asarray(re_.pp.exact_cartesian_reference_positions(int(P["level"]))); n = len(positions)
        T_cell = re_.dd.cell_transitions(positions, re_.dd.infer_displacements(np.asarray(gt["T_GT"]), positions))
        obs_rows = np.asarray(gt["T_GT"]).sum(-1) > 0
        assert np.allclose(re_.row_normalise(np.asarray(gt["T_GT"], float))[obs_rows], T_cell[obs_rows])
        W = []
        for inc_raw, truth, ga in zip(walks["filtered_actions_per_walk"], walks["gt_exact_per_walk"], walks["gt_action_per_walk"]):
            inc = np.argmax(np.asarray(inc_raw), axis=1); assert np.array_equal(inc, np.asarray(ga))
            W.append(dict(a=inc[1:], pos=np.asarray(truth, np.int64), inc=inc))
        N_w = np.zeros((len(W), 4, n))
        for i, w in enumerate(W):
            np.add.at(N_w[i], (w["a"], w["pos"][:-1]), 1)
        _LEVEL[key] = (n, T_cell, W, N_w, N_w.sum(0))
    n, T_cell, W, N_w, Nt = _LEVEL[key]; K = len(P["clone_obs"]); dd = re_.dd
    Cw = np.stack([np.bincount(np.asarray(d, np.int64) * n + w["pos"], minlength=K * n).reshape(K, n).astype(np.float64) for d, w in zip(decoded, W)])
    Hw = np.stack([re_.hard_source_weights([d], [w], K, n) for d, w in zip(decoded, W)]); Ht = Hw.sum(0)
    Tn = re_.row_normalise(T); rows = []
    for c in range(len(W)):
        C_cal = Cw[c]; seen = C_cal.sum(1) > 0
        hard_map = np.zeros((K, n)); hard_map[np.flatnonzero(seen), C_cal[seen].argmax(1)] = 1
        Wh, N_ai = Ht - Hw[c], Nt - N_w[c]; valid = N_ai > 0
        Pj = dd.soft_projection(Tn, hard_map, Wh); src = Wh.sum((0, 2))
        rows.append(dict(heldout_similarity=1 - dd.action_tv(Pj, T_cell, valid, N_ai)[0],
                         heldout_nonself_similarity=1 - dd.non_self_tv(Pj, T_cell, valid, N_ai),
                         heldout_unmatched_mass=float((Pj[..., -1] * N_ai).sum() / N_ai.sum()),
                         clones_mapped=int(seen.sum()), clones_decoded_test=int((src > 0).sum()),
                         test_source_mass_mapped=float(src[seen].sum() / src.sum()),
                         cells_covered=int(len(np.unique(C_cal[seen].argmax(1))))))
        if soft_maps is not None:
            Ps = dd.soft_projection(Tn, np.asarray(soft_maps[c], np.float64), Wh)
            rows[-1].update(heldout_soft_similarity=1 - dd.action_tv(Ps, T_cell, valid, N_ai)[0],
                            heldout_soft_nonself_similarity=1 - dd.non_self_tv(Ps, T_cell, valid, N_ai),
                            heldout_soft_unmatched_mass=float((Ps[..., -1] * N_ai).sum() / N_ai.sum()))
    v = {k: np.array([r[k] for r in rows], float) for k in rows[0]}
    return dict(stats={k: dict(mean=float(a.mean()), sd=float(a.std(ddof=1)), min=float(a.min()), max=float(a.max())) for k, a in v.items()},
                per_calibration_walk=rows)


class FusedDecoder:
    """WalkDecoder(float32).full on B walks at a time, optionally returning the block-filter outputs of full walks."""

    def __init__(self, n_clones, D0, walk_batch=25, device=None):
        import jax, jax.numpy as jnp, em_core as ec, filter_bench as fb
        self.jax, self.jnp, self.dev = jax, jnp, device
        n_clones = np.asarray(n_clones, int); self.B, self.K, self.m = int(walk_batch), int(n_clones.sum()), len(n_clones)
        self.ids, self.valid = ids, valid = ec.padded_clones(np.repeat(np.arange(self.m), n_clones)); m = self.m; D = jnp.float32
        a, x, y = (v.ravel() for v in np.meshgrid(np.arange(4), np.arange(m), np.arange(m), indexing="ij"))
        val = (valid[x][:, :, None] & valid[y][:, None, :]).astype(np.float32); clones = jnp.asarray(n_clones); mask = jnp.asarray(valid)
        self.blocks = jax.jit(lambda T: T[a[:, None, None], ids[x][:, :, None], ids[y][:, None, :]] * val)
        pick = lambda w, sym: jnp.where(mask[sym], w, -1.).argmax(-1)  # noqa: E731
        start = lambda x0: mask[x0].astype(D) / clones[x0][:, None].astype(D)  # noqa: E731
        STRIDE = fb.STRIDE; n = D0["n"]; L = D0["L"]; nch = (L - 1) // STRIDE; tail = (L - 1) - nch * STRIDE; M = ids.shape[1]

        def full(G, seg, xs):
            f0 = start(xs[0]); _, (nxt, c) = ec.batch_forward(G, seg, f0, lambda f, p, c, s: (p / c[:, None], c))
            b0, st = ec.batch_backward(G, seg, start(xs[-1]), (nxt, xs[1:]), lambda b, i: pick(i[0] * b, i[1]))
            return jnp.concatenate([pick(f0 * b0, xs[0])[None], st]), c, f0, nxt

        def calib(f0, nxt, cell, o):                    # BlockFilter.run's in-scan accumulation, fed the decoder's filters
            Bw = f0.shape[0]; br = jnp.arange(Bw); C0 = jnp.zeros((Bw, n, M), jnp.float32).at[br, cell[0]].add(f0)

            def step(carry, inp):
                C, keep = carry; f, ct, t = inp; C = C.at[br, ct].add(f)
                return (C, jnp.where(((t - o) % STRIDE == 0)[:, None], f, keep)), None
            inp = (nxt, cell[1:], jnp.arange(1, L))
            head = jax.tree_util.tree_map(lambda v: v[:nch * STRIDE].reshape((nch, STRIDE) + v.shape[1:]), inp)
            rest = jax.tree_util.tree_map(lambda v: v[nch * STRIDE:], inp)

            def chunk(carry, cin):
                carry, _ = jax.lax.scan(step, carry, cin); return carry, carry[1]
            carry, keeps = jax.lax.scan(chunk, (C0, f0), head)
            if tail:
                carry, _ = jax.lax.scan(step, carry, rest)
            return carry[0], keeps

        self.full = jax.jit(full); self.calib = jax.jit(calib)

    def decode(self, T, sequences, D0=None):
        """-> (pre [(states, nll)] per sequence, filt (F0 [W,M], C [W,n,M], Kb [nch,W,M]) or None). filt only when D0 is given
        (full-walk group: sequences are the W walks in order)."""
        jnp = self.jnp; m = self.m; first = self.ids[:, 0]
        put = (lambda v: self.jax.device_put(v, self.dev)) if self.dev is not None else (lambda v: v)
        G = self.blocks(put(jnp.asarray(np.asarray(T, np.float32))))
        out = [None] * len(sequences); F0s, Cs, Ks = [], [], []
        for nlen in sorted({len(x) for x, _ in sequences}):
            same = [i for i, (x, _) in enumerate(sequences) if len(x) == nlen]
            for k in range(0, len(same), self.B):
                part = same[k:k + self.B]; pad = part + [part[-1]] * (min(self.B, len(same)) - len(part))
                x = np.stack([sequences[i][0] for i in pad], 1); a = np.stack([sequences[i][1] for i in pad], 1)
                st, c, f0, nxt = self.full(G, put(jnp.asarray((a[1:] * m + x[:-1]) * m + x[1:], jnp.int32)), put(jnp.asarray(x, jnp.int32)))
                if D0 is not None:
                    C, keeps = self.calib(f0, nxt, put(jnp.asarray(D0["cells"][pad].T, jnp.int32)), put(jnp.asarray(D0["o"][pad], jnp.int32)))
                    F0s.append(np.asarray(f0)[:len(part)]); Cs.append(np.asarray(C)[:len(part)]); Ks.append(np.asarray(keeps)[:, :len(part)])
                st, c = np.asarray(st).astype(np.int64), np.asarray(c).astype(np.float64)
                for j, i in enumerate(part):
                    k0 = self.valid[x[0, j]].sum(); ok = np.isfinite(c[:, j]).all() and (c[:, j] > 0).all()
                    out[i] = (first[x[:, j]] + st[:, j], -np.log2(np.r_[k0 / self.K, c[:, j]]) if ok else np.full(nlen, np.nan))
        filt = (np.concatenate(F0s), np.concatenate(Cs), np.concatenate(Ks, 1)) if D0 is not None else None
        return out, filt


def calibrate_hard(Cw):
    """calibration_methods_smoke method B on the open-loop filter counts Cw [W, n, K]: clone k -> one-hot argmax_s Cw[w, s, k]
    (unseen clones map nowhere: their mass scores 0, as unknown). Same layout as fb.calibrate: Dt [n, K, W]."""
    W, n, K = Cw.shape; col = Cw.sum(1); D = np.zeros((W, K, n))
    w_, k_ = np.nonzero(col > 0); D[w_, k_, Cw.argmax(1)[w_, k_]] = 1.
    return np.ascontiguousarray(np.transpose(D, (2, 1, 0)))


def openloop_np64_mass(d, Dt, B0, sb):
    """backfill.openloop (float64) plus the probability-mass drift of the propagated beliefs at every scored horizon."""
    H, PER, W = sb.H, sb.PER, d["W"]; T = d["T32"].astype(np.float64); cells, inc = d["cells"], d["inc"]
    G = np.zeros((len(H), W, PER, W)); N = np.zeros((W, PER)); drift = np.zeros((len(H), 2))
    wi_all = np.concatenate([np.full(len(s), w) for w, s in enumerate(d["starts"])]); t_all = np.concatenate(d["starts"])
    b_all = np.concatenate(B0); np.add.at(N, (wi_all, t_all % PER), 1)
    for c0 in range(0, len(t_all), 40000):
        wi, t, b = wi_all[c0:c0 + 40000], t_all[c0:c0 + 40000], b_all[c0:c0 + 40000].astype(np.float64)
        bin_ = wi * PER + t % PER; order = np.argsort(bin_, kind="stable"); ub, first = np.unique(bin_[order], return_index=True)
        for k in range(sb.HMAX + 1):
            if k in H:
                e = np.abs(b.sum(1) - 1); hi = H.index(k); drift[hi, 0] = max(drift[hi, 0], e.max()); drift[hi, 1] += e.sum()
                truth = cells[wi, t + k]; sc = np.empty((len(t), W))
                for s in np.unique(truth):
                    sel = truth == s; sc[sel] = b[sel] @ Dt[s]
                Gh = G[hi].reshape(W * PER, W); Gh[ub] += np.add.reduceat(sc[order], first, axis=0)
            if k < sb.HMAX:
                act = inc[wi, t + k + 1]; nb = np.empty_like(b)
                for a_ in range(T.shape[0]):
                    sel = act == a_; nb[sel] = b[sel] @ T[a_]
                b = nb
    drift[:, 1] /= len(t_all)
    mean, per = sb.value(G, N, np.ones((W, PER), bool))
    return mean, per, int(len(t_all)), drift


class Propagator:
    """JAX open-loop (float32) for one clone layout / walk set, on CPU or GPU, model batch Mo, start chunks Sc; also mass drift."""

    def __init__(self, sb, D0, K, Mo=8, Sc=16384, device=None):
        import jax, jax.numpy as jnp, jax_eval as je
        self.jax, self.jnp, self.dev, self.Mo, self.Sc, self.sb, self.D0 = jax, jnp, device, Mo, Sc, sb, D0
        self.plan = plan = je.openloop_plan(sb, D0, Sc); H, W, PER, n, Gm = plan["H"], plan["W"], plan["PER"], plan["n"], plan["Gm"]; nb = W * PER + 1

        def prop(b, act_seg, T):
            def st(b, a):
                P = jnp.einsum("sk,akj->asj", b, T); return jnp.take_along_axis(P, a[None, :, None], 0)[0], None
            return jax.lax.scan(st, b, act_seg)[0]

        def one(T, Dt, b, act, perm, bn, live):
            out, drift = [], []; k0 = 0
            for hi, k in enumerate(H):
                if k > k0:
                    b = prop(b, act[k0:k], T); k0 = k
                e = jnp.where(live, jnp.abs(b.sum(-1) - 1), 0.); drift.append(jnp.stack([e.max(), e.sum()]))
                sc = jnp.einsum("ngk,nkw->ngw", b[perm[hi]], Dt)
                out.append(jax.ops.segment_sum(sc.reshape(n * Gm, sc.shape[-1]), bn[hi].reshape(-1), num_segments=nb)[:W * PER])
            return jnp.stack(out), jnp.stack(drift)
        self.k = jax.jit(jax.vmap(one, in_axes=(0, 0, 0, None, None, None, None)))
        put = (lambda v: jax.device_put(v, device)) if device is not None else (lambda v: jnp.asarray(v))
        self.put = put
        self.chunks = [dict(c, act_j=put(c["act"]), perm_j=put(c["perm"]), bin_j=put(c["bin"]), live_j=put(np.arange(Sc) < c["n_live"])) for c in plan["chunks"]]

    def submit(self, Ts, Dts, B0s):
        """Asynchronous: dispatch all chunks for <= Mo models; returns device arrays (Gacc, drift) without blocking."""
        jnp, Mo, Sc = self.jnp, self.Mo, self.Sc; k = len(Ts); pad = list(range(k)) + [k - 1] * (Mo - k)
        K = Ts[0].shape[-1]; Tj = self.put(np.stack([np.asarray(Ts[i], np.float32) for i in pad])); Dj = self.put(np.stack([np.asarray(Dts[i], np.float32) for i in pad]))
        acc = dr = None
        for c in self.chunks:
            bi = np.zeros((Mo, Sc, K), np.float32); bi[:, :c["n_live"]] = np.stack([B0s[i][c["idx"]] for i in pad])
            g, d = self.k(Tj, Dj, self.put(bi), c["act_j"], c["perm_j"], c["bin_j"], c["live_j"])
            if acc is None:
                acc, dr = g, d
            else:
                acc = acc + g; dr = jnp.stack([jnp.maximum(dr[..., 0], d[..., 0]), dr[..., 1] + d[..., 1]], -1)
        return acc, dr, k

    def collect(self, handle, n_maps=1):
        """-> per model (mean, per, nst, drift); with n_maps > 1 (Dt stacked [n, K, n_maps * W]) mean and per are lists, one per
        calibration, each scored exactly as the single-map case (sb.value on its own W columns)."""
        acc, dr, k = handle; G = np.asarray(acc, np.float64)[:k]; dr = np.asarray(dr, np.float64)[:k]; dr[..., 1] /= self.plan["S"]
        p = self.plan; res = []; W = p["W"]
        for j in range(k):
            Gj = G[j].reshape(len(p["H"]), W, p["PER"], n_maps * W); mp = []
            for m in range(n_maps):
                mp.append(self.sb.value(np.ascontiguousarray(Gj[..., m * W:(m + 1) * W]), p["N"], np.ones((W, p["PER"]), bool)))
            if n_maps == 1:
                res.append((mp[0][0], mp[0][1], p["S"], dr[j]))
            else:
                res.append(([q[0] for q in mp], [q[1] for q in mp], p["S"], dr[j]))
        return res


def openloop_record(mean, per, nst, drift, bad, badw, HORIZONS):
    res = dict(openloop=dict(zip(HORIZONS, [float(v) for v in mean])), openloop_fold_sd=dict(zip(HORIZONS, per.std(1, ddof=1).tolist())),
               openloop_starts=int(nst), openloop_nonfinite_start_beliefs=bad, openloop_walks_nonfinite=badw,
               openloop_mass_drift_max=dict(zip(HORIZONS, drift[:, 0].tolist())), openloop_mass_drift_mean=dict(zip(HORIZONS, drift[:, 1].tolist())))
    fails = [] if (not bad and np.all(np.isfinite(mean))) else [f"open-loop: zero-probability evidence: {bad} start beliefs non-finite in {badw} walks"]
    return res, fails


# ------------------------------------------------------------------ held-out TV for both decoders (smoothing, causal filtering)
class DecoderStats:
    """Per-walk posterior statistics of the smoothing (full forward-backward) and causal filtering decoders, accumulated from the
    passes the evaluation already runs, for deep_cscg_dynamics_eval.cell_metrics' two calibrations on leave-one-walk-in splits:
      hard  co-occurrence of the posterior argmax with cells  (C_hard [W, K, n]) and hard_source_weights (W_hard [W, 4, K, n])
      soft  soft_cooccurrence of the posterior                (C_soft [W, K, n]) and source_weights      (W_soft [W, 4, K, n])
    Source steps are t < L - 1 with action inc[t + 1] (as hard_source_weights / source_weights); training-matched segments drop
    their overlap steps exactly as evaluate_v5 assembles decoded walks."""

    def __init__(self, fd, D0):
        import jax, jax.numpy as jnp
        import em_core as ec
        self.fd, self.jax, self.jnp = fd, jax, jnp; K, M = fd.K, fd.ids.shape[1]; n = int(D0["n"]); self.n = n; self.W = int(D0["W"])
        ids_j, valid_j = jnp.asarray(fd.ids), jnp.asarray(fd.valid); clones = jnp.asarray(np.bincount(np.repeat(np.arange(fd.m), fd.valid.sum(1))))
        pick = lambda w, sym: jnp.where(valid_j[sym], w, -1.).argmax(-1)  # noqa: E731  (FusedDecoder's pick)
        start = lambda x0: valid_j[x0].astype(jnp.float32) / clones[x0][:, None].astype(jnp.float32)  # noqa: E731

        def stats(Bp, hidx, xs, pos, act, wco, wsrc):
            """Bp [L, B, M] posterior (unnormalised), hidx [L, B] its argmax slot; -> per sequence C_soft, W_soft, C_hard, W_hard."""
            L, B, _ = Bp.shape; g = ids_j[xs]; vm = valid_j[xs].astype(jnp.float32)
            s = (Bp * vm).sum(-1, keepdims=True); Bn = jnp.where(s > 0, Bp * vm / jnp.where(s > 0, s, 1.), 0.)
            b = jnp.arange(B)[None, :, None]; p3 = pos[..., None]; a3 = act[..., None]
            Cs = jax.ops.segment_sum((Bn * wco[..., None]).ravel(), ((b * K + g) * n + p3).ravel(), num_segments=B * K * n).reshape(B, K, n)
            Ws = jax.ops.segment_sum((Bn * wsrc[..., None]).ravel(), (((b * 4 + a3) * K + g) * n + p3).ravel(), num_segments=B * 4 * K * n).reshape(B, 4, K, n)
            gh = jnp.take_along_axis(g, hidx[..., None], -1)[..., 0]; b2 = jnp.arange(B)[None, :]
            Ch = jax.ops.segment_sum(wco.ravel(), ((b2 * K + gh) * n + pos).ravel(), num_segments=B * K * n).reshape(B, K, n)
            Wh = jax.ops.segment_sum(wsrc.ravel(), (((b2 * 4 + act) * K + gh) * n + pos).ravel(), num_segments=B * 4 * K * n).reshape(B, 4, K, n)
            return Cs, Ws, Ch, Wh

        def smooth(G, seg, xs, pos, act, wco, wsrc):
            """FusedDecoder.full's passes (same ops) also emitting the posterior product; + both decoders' statistics."""
            f0 = start(xs[0]); _, (nxt, c) = ec.batch_forward(G, seg, f0, lambda f, p, c, s: (p / c[:, None], c))
            b0, (st, pr_) = ec.batch_backward(G, seg, start(xs[-1]), (nxt, xs[1:]), lambda b, i: (pick(i[0] * b, i[1]), i[0] * b))
            P = jnp.concatenate([(f0 * b0)[None], pr_]); H = jnp.concatenate([pick(f0 * b0, xs[0])[None], st])
            F = jnp.concatenate([f0[None], nxt]); Hf = pick(F, xs)
            return jnp.concatenate([pick(f0 * b0, xs[0])[None], st]), c, f0, nxt, stats(P, H, xs, pos, act, wco, wsrc), stats(F, Hf, xs, pos, act, wco, wsrc), Hf

        def filt(G, seg, xs, pos, act, wco, wsrc):
            """Causal filter only (the forward of FusedDecoder.full) + filtering statistics."""
            f0 = start(xs[0]); _, (nxt, c) = ec.batch_forward(G, seg, f0, lambda f, p, c, s: (p / c[:, None], c))
            F = jnp.concatenate([f0[None], nxt]); Hf = pick(F, xs); return f0, nxt, stats(F, Hf, xs, pos, act, wco, wsrc), Hf, c
        self.smooth = jax.jit(smooth); self.filt = jax.jit(filt)

    def _meta(self, D0, metas, nlen):
        """metas: per padded sequence (walk w, walk offset cs, overlap ov) -> pos, act, co-occurrence and source weights [nlen, B]."""
        L = D0["x"].shape[1]; pos = np.zeros((nlen, len(metas)), np.int32); act = np.zeros_like(pos); wco = np.zeros((nlen, len(metas)), np.float32); wsrc = np.zeros_like(wco)
        for j, (w, cs, ov, live) in enumerate(metas):
            t = cs + np.arange(nlen); pos[:, j] = D0["cells"][w, t]; src = t < L - 1
            act[src, j] = D0["inc"][w, t[src] + 1]
            if live:
                wco[ov:, j] = 1.; wsrc[ov:, j] = src[ov:]
        return pos, act, wco, wsrc

    def run(self, T, sequences, metas, D0, fused):
        """sequences as FusedDecoder.decode; metas[i] = (walk, offset, overlap). fused: full-walk group (filter = this forward,
        with the protocol calibration). -> pre, filt (or None), smoothing stats, filtering stats (or None), per walk float64."""
        jnp, fd, m = self.jnp, self.fd, self.fd.m; first = fd.ids[:, 0]; W, K, n = self.W, fd.K, self.n
        G = fd.blocks(jnp.asarray(np.asarray(T, np.float32)))
        z = lambda: [np.zeros((W, K, n)), np.zeros((W, 4, K, n)), np.zeros((W, K, n)), np.zeros((W, 4, K, n))]  # noqa: E731
        S_s, S_f = z(), (z() if fused else None); out = [None] * len(sequences); fout = [None] * len(sequences) if fused else None; F0s, Cs, Ks = [], [], []
        for nlen in sorted({len(x) for x, _ in sequences}):
            same = [i for i, (x, _) in enumerate(sequences) if len(x) == nlen]
            for k in range(0, len(same), fd.B):
                part = same[k:k + fd.B]; pad = part + [part[-1]] * (min(fd.B, len(same)) - len(part))
                x = np.stack([sequences[i][0] for i in pad], 1); a = np.stack([sequences[i][1] for i in pad], 1)
                meta = [tuple(metas[i]) + (j < len(part),) for j, i in enumerate(pad)]; pos, act, wco, wsrc = (jnp.asarray(v) for v in self._meta(D0, meta, nlen))
                st, c, f0, nxt, ss, sf, hf = self.smooth(G, jnp.asarray((a[1:] * m + x[:-1]) * m + x[1:], jnp.int32), jnp.asarray(x, jnp.int32), pos, act, wco, wsrc)
                ws = [metas[i][0] for i in part]
                for acc, v in zip(S_s, ss):
                    np.add.at(acc, ws, np.asarray(v, np.float64)[:len(part)])
                if fused:
                    for acc, v in zip(S_f, sf):
                        np.add.at(acc, ws, np.asarray(v, np.float64)[:len(part)])
                    C, keeps = fd.calib(f0, nxt, jnp.asarray(D0["cells"][[metas[i][0] for i in pad]].T, jnp.int32), jnp.asarray(D0["o"][[metas[i][0] for i in pad]], jnp.int32))
                    F0s.append(np.asarray(f0)[:len(part)]); Cs.append(np.asarray(C)[:len(part)]); Ks.append(np.asarray(keeps)[:, :len(part)])
                st, c, hf = np.asarray(st).astype(np.int64), np.asarray(c).astype(np.float64), np.asarray(hf).astype(np.int64)
                for j, i in enumerate(part):
                    k0 = fd.valid[x[0, j]].sum(); ok = np.isfinite(c[:, j]).all() and (c[:, j] > 0).all()
                    nll = -np.log2(np.r_[k0 / fd.K, c[:, j]]) if ok else np.full(nlen, np.nan)
                    out[i] = (first[x[:, j]] + st[:, j], nll)
                    if fused:                                            # causal filtering decoder: argmax of the same forward pass
                        fout[i] = (first[x[:, j]] + hf[:, j], nll)
        filt = (np.concatenate(F0s), np.concatenate(Cs), np.concatenate(Ks, 1)) if fused else None
        return out, filt, [v.astype(np.float32) for v in S_s], ([v.astype(np.float32) for v in S_f] if fused else None), fout

    def filter_walks(self, T, D0):
        """Segmented groups: the causal filter over the full walks (FusedDecoder's forward + protocol calibration, replacing the
        block filter, validated equivalent) + filtering statistics. -> filt (F0, C, Kb), filtering stats."""
        jnp, fd, m = self.jnp, self.fd, self.fd.m; W, K, n = self.W, fd.K, self.n; G = fd.blocks(jnp.asarray(np.asarray(T, np.float32)))
        S_f = [np.zeros((W, K, n)), np.zeros((W, 4, K, n)), np.zeros((W, K, n)), np.zeros((W, 4, K, n))]; F0s, Cs, Ks = [], [], []
        x_all, inc_all = D0["x"], D0["inc"]; L = x_all.shape[1]; first = fd.ids[:, 0]; fdec = [None] * W
        for k in range(0, W, fd.B):
            part = list(range(k, min(k + fd.B, W))); pad = part + [part[-1]] * (fd.B - len(part)) if W >= fd.B else part
            x = x_all[pad].T; a = inc_all[pad].T; meta = [(w, 0, 0, j < len(part)) for j, w in enumerate(pad)]
            pos, act, wco, wsrc = (jnp.asarray(v) for v in self._meta(D0, meta, L))
            f0, nxt, sf, hf, c = self.filt(G, jnp.asarray((a[1:] * m + x[:-1]) * m + x[1:], jnp.int32), jnp.asarray(x, jnp.int32), pos, act, wco, wsrc)
            hf, c = np.asarray(hf).astype(np.int64), np.asarray(c).astype(np.float64)
            for j, w in enumerate(part):                                 # causal filtering decoder (per walk) + causal NLL
                k0 = fd.valid[x[0, j]].sum(); ok = np.isfinite(c[:, j]).all() and (c[:, j] > 0).all()
                fdec[w] = (first[x[:, j]] + hf[:, j], -np.log2(np.r_[k0 / fd.K, c[:, j]]) if ok else np.full(L, np.nan))
            for acc, v in zip(S_f, sf):
                np.add.at(acc, part, np.asarray(v, np.float64)[:len(part)])
            C, keeps = fd.calib(f0, nxt, jnp.asarray(D0["cells"][pad].T, jnp.int32), jnp.asarray(D0["o"][pad], jnp.int32))
            F0s.append(np.asarray(f0)[:len(part)]); Cs.append(np.asarray(C)[:len(part)]); Ks.append(np.asarray(keeps)[:, :len(part)])
        return (np.concatenate(F0s), np.concatenate(Cs), np.concatenate(Ks, 1)), [v.astype(np.float32) for v in S_f], fdec


def heldout_decoders(re_, T, P, walks, gt, S, decoder, kinds=("hard", "soft")):
    """deep_cscg_dynamics_eval.cell_metrics' heldout_hard and soft TVs (unchanged constructions: argmax map + hard source
    weights; P(cell | latent) map, zero rows below 1e-9 -> unmatched, + posterior source weights), leave-one-walk-in over the
    walks (calibrate on c, test = the rest, test statistics = all - c), occupancy-weighted against the cell dynamics."""
    key = (int(P["level"]), id(walks))
    assert key in _LEVEL, "heldout_fast (which builds the level constants) runs first"
    n, T_cell, W_, N_w, Nt = _LEVEL[key]; dd = re_.dd; Tn = re_.row_normalise(T); Cs, Ws, Ch, Wh = S
    Ws_t, Wh_t = Ws.sum(0), Wh.sum(0); rows = []
    for c in range(len(N_w)):
        N_ai = Nt - N_w[c]; valid = N_ai > 0; K = Ch.shape[1]; r = {}
        seen = Ch[c].sum(1) > 0; hard_map = np.zeros((K, n)); hard_map[np.flatnonzero(seen), Ch[c][seen].argmax(1)] = 1
        rs = Cs[c].sum(1, keepdims=True); soft_map = np.divide(Cs[c], rs, out=np.zeros_like(Cs[c]), where=rs > 1e-9)
        for name in kinds:
            Pj = dd.soft_projection(Tn, hard_map, (Wh_t - Wh[c]).astype(np.float64)) if name == "hard" else dd.soft_projection(Tn, soft_map, (Ws_t - Ws[c]).astype(np.float64))
            r[f"heldout_{decoder}_{name}_similarity"] = 1 - dd.action_tv(Pj, T_cell, valid, N_ai)[0]
            r[f"heldout_{decoder}_{name}_nonself_similarity"] = 1 - dd.non_self_tv(Pj, T_cell, valid, N_ai)
            r[f"heldout_{decoder}_{name}_unmatched_mass"] = float((Pj[..., -1] * N_ai).sum() / N_ai.sum())
        rows.append(r)
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
