import sys, time; from pathlib import Path
H = Path(sys.argv[1]); sys.path[:0] = [str(H), str(H / "gpu"), str(H.parent / "calibration_methods_smoke")]
import pipeline as pl; jax = pl.init("mps,cpu"); jax.config.update("jax_default_device", jax.devices("cpu")[0])
import evalcore as ev, reconstruct as rc, numpy as np, memo
import calib_study as cs
from scripts.analysis.deep_cscg_dynamics_eval import source_weights as dce_source_weights
re_ = ev.re_; memo.install(re_.v5); dd = re_.dd

def ref_post(T, co, x, inc, smooth):
    """float64 numpy: causal filter f_t (calib_study.filters) or smoothed marginals f_t*beta_t, one sequence."""
    K = T.shape[1]; E = np.zeros((int(co.max()) + 1, K)); E[co, np.arange(K)] = 1
    F = cs.filters(T, co, x[None], inc[None])[0]
    if not smooth: return F
    L = len(x); b = np.ones(K) * E[x[-1]]; out = np.empty_like(F); out[-1] = F[-1] * b
    for t in range(L - 2, -1, -1):
        b = T[inc[t + 1]] @ (E[x[t + 1]] * b); b /= b.sum(); out[t] = F[t] * b
    return out / out.sum(1, keepdims=True)

for prob, seed, arm, k in (("L23_GT2_n10000", 3, "hl020", 5000), ("L23_GT2_n5000", 2, "hl040", 2000)):
    t0 = time.time(); pd = ev.CAP / prob / f"seed={seed}"; pr = ev.Problem(pd); D0 = pr.D0; fw = pr.n_train >= 10000
    T = np.load(pd / f"runs/{arm}/iteration={k}.npz")["T"]; R, _ = rc.reconstruct(T, rc.zero_count_mask(pr.P)); X = np.asarray(R, np.float64)
    seqs = re_.indexed_walks(pr.P, pr.walks); segs, metas = [], []
    for w, (x, a) in enumerate(seqs):
        if fw: segs.append((x, a)); metas.append((w, 0, 0)); continue
        st = 0
        for b in re_.v5.iter_training_matched_batches(x, a, batch_size=pr.n_train):
            segs.append((b.observations, b.actions)); metas.append((w, st - b.overlap, b.overlap)); st += b.new_samples
    fd = pl.FusedDecoder(np.bincount(pr.P["clone_obs"]), D0); ds = pl.DecoderStats(fd, D0)
    pre0, filt0 = fd.decode(X, segs, D0 if fw else None)
    pre, filt, S_s, S_f = ds.run(X, segs, metas, D0, fw)
    if not fw: filt, S_f = ds.filter_walks(X, D0)
    same_states = all(np.array_equal(p[0], q[0]) for p, q in zip(pre, pre0))
    dec = re_.decode(X, "full", pr.P, pr.walks, pr.n_train, pre)[0]
    h0 = pl.heldout_fast(re_, X, pr.P, pr.walks, pr.gt, dec)["stats"]
    hs = pl.heldout_decoders(re_, X, pr.P, pr.walks, pr.gt, S_s, "smoothing"); hf = pl.heldout_decoders(re_, X, pr.P, pr.walks, pr.gt, S_f, "filtering")
    d = dict(D0, T32=np.asarray(X, np.float32)); Cw_bf, _ = pr.bf.to_dense(d, *pr.bf(d)); Cw_new, _ = pr.bf.to_dense(d, *filt)
    print(f"{prob} seed {seed} {arm} {k}: decoded states identical {same_states} | smoothing-hard vs existing heldout_similarity "
          f"{abs(hs['heldout_smoothing_hard_similarity'] - h0['heldout_similarity']['mean']):.1e}, nonself {abs(hs['heldout_smoothing_hard_nonself_similarity'] - h0['heldout_nonself_similarity']['mean']):.1e}")
    print(f"   filtering soft co-occurrence vs block-filter counts: max rel {np.abs(S_f[0] - np.transpose(Cw_bf, (0, 2, 1))).max() / Cw_bf.max():.1e} | "
          f"open-loop calibration counts (new filter path vs block filter): max rel {np.abs(Cw_new - Cw_bf).max() / Cw_bf.max():.1e}")
    # independent float64 reference (cell_metrics constructions on explicit posteriors)
    co = np.asarray(pr.P["clone_obs"]); K = len(co); n = D0["n"]; Wt = [dict(a=D0["inc"][w, 1:], pos=D0["cells"][w]) for w in range(D0["W"])]
    Ps, Pf = [], []
    for w, (x, a) in enumerate(seqs):
        Pf.append(ref_post(X, co, x, a, False))
        if fw: Ps.append(ref_post(X, co, x, a, True))
        else:
            parts = []
            for b in re_.v5.iter_training_matched_batches(x, a, batch_size=pr.n_train):
                parts.append(ref_post(X, co, b.observations, b.actions, True)[b.overlap:])
            Ps.append(np.concatenate(parts))
    print(f"   reference posteriors {time.time() - t0:.0f}s; smoothing argmax vs decoded: {sum(int((p.argmax(1) != dd_).sum()) for p, dd_ in zip(Ps, dec))} of {sum(len(q) for q in dec)} steps differ")
    for name, post, mine in (("smoothing", Ps, hs), ("filtering", Pf, hf)):
        Sref = [np.stack([cs.soft_cooccurrence(p, w["pos"], n) for p, w in zip(post, Wt)]), np.stack([dce_source_weights([p], [w], n) for p, w in zip(post, Wt)]),
                np.stack([cs.soft_cooccurrence(np.eye(K)[p.argmax(1)], w["pos"], n) for p, w in zip(post, Wt)]), np.stack([cs.hard_source_weights([p.argmax(1)], [w], K, n) for p, w in zip(post, Wt)])]
        Smine = S_s if name == "smoothing" else S_f
        ref = pl.heldout_decoders(re_, X, pr.P, pr.walks, pr.gt, Sref, name)
        print(f"   {name}: stats max |diff| (C_soft, W_soft, C_hard, W_hard) " + ", ".join(f"{np.abs(a_ - b_).max():.1e}" for a_, b_ in zip(Smine, Sref)))
        print("      " + "  ".join(f"{q.replace('heldout_' + name + '_', '')} {mine[q]:.6f} (ref {ref[q]:.6f})" for q in mine if "unmatched" not in q))
