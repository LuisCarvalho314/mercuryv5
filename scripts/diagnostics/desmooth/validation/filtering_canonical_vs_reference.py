import sys, time; from pathlib import Path
H = Path(sys.argv[1]); sys.path[:0] = [str(H), str(H / "gpu")]
import pipeline as pl; jax = pl.init("mps,cpu"); jax.config.update("jax_default_device", jax.devices("cpu")[0])
import evalcore as ev, reconstruct as rc, numpy as np, memo
from scripts.analysis.cscg_distillation_matched_eval import fixed_lag_decode
re_ = ev.re_; memo.install(re_.v5)
SCAN = ("S_TV_A", "nonself_similarity", "heldout_nll_bits", "purity", "recall", "clone_utilisation", "unmatched_mass", "interior_purity", "interior_recall", "interior_clones_used")
for prob, seed, arm, k in (("L23_GT2_n10000", 3, "hl020", 5000), ("N7_n5000", 2, "nll", 20000)):
    pd = ev.CAP / prob / f"seed={seed}"; pr = ev.Problem(pd); D0 = pr.D0; fw = pr.n_train >= 10000
    T = np.load(pd / f"runs/{arm}/iteration={k}.npz")["T"]; R, rep = rc.reconstruct(T, rc.zero_count_mask(pr.P))
    seqs = re_.indexed_walks(pr.P, pr.walks); fd = pl.FusedDecoder(np.bincount(pr.P["clone_obs"]), D0); ds = pl.DecoderStats(fd, D0)
    segs, metas = [], []
    for w, (x, a) in enumerate(seqs):
        if fw: segs.append((x, a)); metas.append((w, 0, 0)); continue
        st = 0
        for b in re_.v5.iter_training_matched_batches(x, a, batch_size=pr.n_train):
            segs.append((b.observations, b.actions)); metas.append((w, st - b.overlap, b.overlap)); st += b.new_samples
    co = np.bincount(pr.P["clone_obs"]).astype(np.int64); starts = np.r_[0, np.cumsum(co)[:-1]].astype(np.int64)
    for lab, X in (("unsmoothed", np.asarray(R, np.float64)), ("smoothed", T.astype(np.float64))):
        if lab == "unsmoothed" and rep["failed"]: continue
        if fw: _, _, _, _, fdec = ds.run(X, segs, metas, D0, True); via = "smoothing pass"
        else: _, _, fdec = ds.filter_walks(X, D0); via = "filter pass"
        t0 = time.time(); ref = [fixed_lag_decode(np.ascontiguousarray(X), starts, co, x, a, 0) for x, a in seqs]
        mis = sum(int((p[0] != q[0]).sum()) for p, q in zip(fdec, ref)); tot = sum(len(q[0]) for q in ref)
        dn = max(float(np.abs(p[1] - q[1]).max()) for p, q in zip(fdec, ref))
        lens = all(len(p[0]) == len(q[0]) for p, q in zip(fdec, ref))
        rA, _, dA = re_.canonical(X, arm, pr.P, pr.walks, pr.gt, pr.source, k, pr.n_train, "lag1", pre=fdec)
        rB, _, dB = re_.canonical(X, arm, pr.P, pr.walks, pr.gt, pr.source, k, pr.n_train, "lag1", pre=ref)
        cA, cB = re_.consolidation(X, pr.P, pr.walks, pr.gt, dA), re_.consolidation(X, pr.P, pr.walks, pr.gt, dB)
        worst = max(abs(rA[q] - rB[q]) for q in SCAN); wc = max(abs(cA[q] - cB[q]) for q in ("S_corrected", "clones_decoded", "cells_covered", "clones_per_cell", "duplicated_cells"))
        print(f"{prob} s{seed} {arm} {k} {lab:10s} via {via}: lengths match {lens}; argmax differs on {mis} of {tot} steps; causal NLL max diff {dn:.1e}; "
              f"canonical max |diff| {worst:.1e}, consolidation {wc:.1e} | S_TV_A filtering {rA['S_TV_A']:.4f}, clones {cA['clones_decoded']}")
