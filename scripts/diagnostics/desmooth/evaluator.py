"""Single persistent batched evaluator for the desmoothing backfill (replaces supervisor + workers + GPU sidecar service).

  python evaluator.py prod                         claim pending units (same locks / cache / PROTOCOL / resume as backfill_desmooth)
  python evaluator.py trial <units.json> <tag>     evaluate a unit list into gpu/trial/<tag>/ (no claims; for sanity checks)
  env: EVAL_BATCH (units per batch, 16), EVAL_MO (GPU model batch cap, 32), EVAL_THREADS (CPU threads, 8)

One process, one persistent JAX context with a CPU and a GPU device. Per batch of compatible checkpoints (same level, clone
layout and segmentation; up to EVAL_BATCH units -> up to 2x tensors), the checkpoint dimension is kept throughout:
  reconstruction      algebraic, float64 (reconstruct.py), all tensors of the batch, thread pool
  decoding            pipeline.FusedDecoder.decode (WalkDecoder.full, float32; production-identical), checkpoints in parallel
                      on the thread pool (vmapping it over checkpoints changes float32 rounding and flips argmax ties)
  filtering           E8 block filter fused into the decoder forward pass on full walks; otherwise the protocol block
                      filter (production CPU path), checkpoints in parallel on the thread pool
  calibration         to_dense + fb.calibrate (float64, as the protocol), thread pool
  open-loop           pipeline.Propagator on the GPU, float32, vmapped over the checkpoints (padded to 1/2/4/.../EVAL_MO),
                      asynchronous: it runs while the CPU computes the metrics; every 10th tensor also CPU64 (agreement record)
  metrics             re_.canonical(pre=), pipeline.heldout_fast, re_.consolidation (the validated code), thread pool
Batch i's GPU propagation + metrics + cache writes overlap batch i+1's reconstruction and decoding.
When nothing is pending: older cache files lacking the calibration-extension fields are backfilled first (only those fields
are merged; existing ones are kept, and the reproduction of stored values is recorded); then, if the sweep was paused for the backlog (sweep_paused.json), it is resumed (SIGCONT); then the evaluator
polls for new checkpoints every 120 s, and exits when the sweep has finished and nothing is pending. Stop: touch evaluator.stop.
"""
import json, os, signal, sys, threading, time, resource
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "gpu")]
import pipeline as pl  # noqa: E402
jax = pl.init("mps,cpu"); jnp = jax.numpy; CPU = jax.devices("cpu")[0]; GPU = [d for d in jax.devices() if d.platform != "cpu"][0]
jax.config.update("jax_default_device", CPU)
import evalcore as ev, reconstruct as rc, backfill_desmooth as bd  # noqa: E401,E402
bd.use_decoder(ev)
import memo  # noqa: E402
memo.install(ev.re_.v5)            # walk-index mappings: identical per problem, memoised by identity (outputs verified identical)
MODE = sys.argv[1]; NB = int(os.environ.get("EVAL_BATCH", 16)); MO = int(os.environ.get("EVAL_MO", 32)); NT = int(os.environ.get("EVAL_THREADS", 8))
SIZES = [s for s in (1, 2, 4, 8, 16, 32, 64) if s <= MO]; CHECK_EVERY = int(os.environ.get("EVAL_CHECK_EVERY", 10)); IDLE_POLL = 120
STOP = HERE / "evaluator.stop"; PAUSED = HERE / "sweep_paused.json"
LOG = HERE / "evaluator.log" if MODE == "prod" else HERE / "gpu" / "trial" / f"{sys.argv[3]}.eval.jsonl"
OUT = None if MODE == "prod" else HERE / "gpu" / "trial" / sys.argv[3]
POOL = ThreadPoolExecutor(NT); FIN = ThreadPoolExecutor(1); _lock = threading.Lock(); n_check = [0]
SCAN = ("S_TV_A", "nonself_similarity", "heldout_nll_bits", "purity", "recall", "clone_utilisation", "unmatched_mass", "interior_purity",
        "interior_recall", "interior_clones_used")


def log(**r):
    with open(LOG, "a") as f:
        f.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), **r), default=float) + "\n")


def pad_to(n):
    return next((s for s in SIZES if s >= n), SIZES[-1])


# ---------------------------------------------------------------- shared constants (per problem, per layout)
PROBS = {}            # problem dir -> (Problem, zero-count mask); small LRU
KEYS = {}             # problem name -> layout key


def problem(pd):
    with _lock:
        if pd in PROBS:
            PROBS[pd] = PROBS.pop(pd); return PROBS[pd]
    pr = ev.Problem(pd); v = (pr, rc.zero_count_mask(pr.P))
    with _lock:
        PROBS[pd] = v
        while len(PROBS) > 24:
            PROBS.pop(next(iter(PROBS)))
    return v


def layout_key(prob):
    if prob not in KEYS:
        P = np.load(next((ev.CAP / prob).glob("seed=*/problem.npz")))
        KEYS[prob] = (int(P["level"]), np.asarray(P["clone_obs"]).tobytes(), len(P["a"]) >= 10000)
    return KEYS[prob]


class Layout:
    """Everything shared by checkpoints of one clone layout / segmentation: walk constants, decoder chunks, compiled programs
    (decoder and filter vmapped over checkpoints on the CPU device, open-loop propagators on the GPU). Evaluation walks and
    start beliefs are identical across seeds and training sizes of a room (checked), so one instance serves the whole layout."""

    def __init__(self, pr):
        P = pr.P; re_ = ev.re_; self.fw = pr.n_train >= 10000; self.D0 = D0 = pr.D0; self.K = len(P["clone_obs"]); self.bf = pr.bf
        seqs = re_.indexed_walks(P, pr.walks)
        self.segs, self.metas = [], []                                     # metas: (walk, walk offset, overlap) of every sequence
        for w, (x, a) in enumerate(seqs):
            if self.fw:
                self.segs.append((x, a)); self.metas.append((w, 0, 0)); continue
            st = 0
            for b in re_.v5.iter_training_matched_batches(x, a, batch_size=pr.n_train):
                self.segs.append((b.observations, b.actions)); self.metas.append((w, st - b.overlap, b.overlap)); st += b.new_samples
        self.fd = fd = pl.FusedDecoder(np.bincount(P["clone_obs"]), D0, walk_batch=25); m = fd.m; self.ds = pl.DecoderStats(fd, D0)
        self.full_m = jax.jit(jax.vmap(fd.full, in_axes=(0, None, None))); self.calib_m = jax.jit(jax.vmap(fd.calib, in_axes=(0, 0, None, None)))
        self.blocks_m = jax.jit(jax.vmap(fd.blocks)); self.bf_m = jax.jit(jax.vmap(pr.bf.run, in_axes=(0, None, None, None, None)))
        x, inc = D0["x"], D0["inc"]; ij = lambda v: jnp.asarray(v, jnp.int32)  # noqa: E731
        self.fargs = (ij(((inc[:, 1:] * m + x[:, :-1]) * m + x[:, 1:]).T), ij(x.T), ij(D0["cells"].T), ij(D0["o"]))
        self.chunks = []
        for nlen in sorted({len(xx) for xx, _ in self.segs}):
            same = [i for i, (xx, _) in enumerate(self.segs) if len(xx) == nlen]
            for k in range(0, len(same), fd.B):
                part = same[k:k + fd.B]; padi = part + [part[-1]] * (min(fd.B, len(same)) - len(part))
                xs = np.stack([self.segs[i][0] for i in padi], 1); a = np.stack([self.segs[i][1] for i in padi], 1)
                self.chunks.append(dict(part=part, xs=xs, nlen=nlen, seg_j=ij((a[1:] * m + xs[:-1]) * m + xs[1:]), xs_j=ij(xs),
                                        cell_j=ij(D0["cells"][padi].T) if self.fw else None, o_j=ij(D0["o"][padi]) if self.fw else None))
        self.props = {}

    def prop(self, n):
        s = pad_to(n)
        if s not in self.props:
            self.props[s] = pl.Propagator(ev.sb, self.D0, self.K, Mo=s, Sc=16384, device=GPU)
        return self.props[s]

    def decode_filter(self, Xs, want_pre):
        """Xs: checkpoint tensors (float64). Batched over checkpoints (padded to a compiled size).
        -> pre per tensor (or None) [list over sequences of (states, nll)], filter outputs (F0, C, Kb) per tensor."""
        n = len(Xs); s = pad_to(n); Tp = [np.asarray(X, np.float32) for X in Xs]; Tp += [Tp[-1]] * (s - n)
        G = self.blocks_m(jnp.asarray(np.stack(Tp))); fd = self.fd; first = fd.ids[:, 0]
        pre = [[None] * len(self.segs) for _ in range(n)] if want_pre else [None] * n; F0s, Cs, Ks = ([[] for _ in range(n)] for _ in range(3))
        if want_pre:
            for ch in self.chunks:
                st, c, f0, nxt = self.full_m(G, ch["seg_j"], ch["xs_j"]); L = len(ch["part"])
                if self.fw:
                    C, keeps = self.calib_m(f0, nxt, ch["cell_j"], ch["o_j"]); f0h, Ch, Kh = np.asarray(f0), np.asarray(C), np.asarray(keeps)
                    for b in range(n):
                        F0s[b].append(f0h[b, :L]); Cs[b].append(Ch[b, :L]); Ks[b].append(Kh[b, :, :L])
                st, c = np.asarray(st).astype(np.int64), np.asarray(c).astype(np.float64); xs = ch["xs"]
                for b in range(n):
                    for j, i in enumerate(ch["part"]):
                        k0 = fd.valid[xs[0, j]].sum(); ok = np.isfinite(c[b, :, j]).all() and (c[b, :, j] > 0).all()
                        pre[b][i] = (first[xs[:, j]] + st[b, :, j], -np.log2(np.r_[k0 / fd.K, c[b, :, j]]) if ok else np.full(ch["nlen"], np.nan))
        if want_pre and self.fw:
            filt = [(np.concatenate(F0s[b]), np.concatenate(Cs[b]), np.concatenate(Ks[b], 1)) for b in range(n)]
        else:
            F0, C, Kb = (np.asarray(v) for v in self.bf_m(G, *self.fargs)); filt = [(F0[b], C[b], Kb[b]) for b in range(n)]
        return pre, filt


LAYOUTS = {}


# ---------------------------------------------------------------- stages
DEC_FIELDS = tuple(f"heldout_{d}_{k}_{q}" for d, ks in (("smoothing", ("soft",)), ("filtering", ("hard", "soft"))) for k in ks
                   for q in ("similarity", "nonself_similarity", "unmatched_mass"))
NEW_FIELDS = DEC_FIELDS + ("heldout_soft_similarity", "heldout_soft_nonself_similarity", "heldout_soft_unmatched_mass", "openloop_hard", "openloop_hard_fold_sd", "openloop_hard_check_vs_cpu64")


def backfill_units():
    """Cache files evaluated before the calibration extension: units with a tensor lacking the soft-TV / hard-open-loop fields."""
    out = []
    for f in sorted((HERE / "results").rglob("step=*.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError) as ex:
            log(event="backfill_skip_unreadable", file=str(f), error=str(ex)[:200]); continue
        if d.get("protocol") != bd.PROTOCOL or "unsmoothed" not in d or "smoothed" not in d:
            if d.get("protocol") == bd.PROTOCOL:
                log(event="backfill_skip_malformed", file=str(f), keys=sorted(d)[:20])
            continue
        need = [l for l in ("unsmoothed", "smoothed") if ("heldout_filtering_soft_similarity" not in d[l] or "canonical_filtering" not in d[l])
                and not (l == "unsmoothed" and d["reconstruction"]["failed"])]
        if need:
            out.append((d["problem"], d["seed"], d["arm"], d["step"], d["final_step"]))
    return sorted(out, key=lambda u: (u[0], u[1]))


def plan_unit(u, backfill=False):
    """Load + reconstruct + decide what each tensor needs (exactly as evaluate_unit_fast). backfill: recompute decode, filter and
    propagation for the tensors lacking the calibration-extension fields; their canonical fields are taken from the cache file."""
    prob, seed, arm, k, final = u; pd = ev.CAP / prob / f"seed={seed}"; pr, mask = problem(pd)
    if backfill:
        T = np.load(pd / f"runs/{arm}/iteration={k}.npz")["T"]; R, rep = rc.reconstruct(T, mask); d = json.loads(bd.cache_file(prob, seed, arm, k).read_text())
        tens = []
        for l in ("unsmoothed", "smoothed"):
            if l == "unsmoothed" and d["reconstruction"]["failed"]:
                continue
            full_ = "heldout_filtering_soft_similarity" not in d[l]          # calibration-extension fields: decode + filter + GPU
            if full_ or "canonical_filtering" not in d[l]:                  # else filtering-decoder canonical only: causal filter
                tens.append(dict(lab=l, X=(R if l == "unsmoothed" else T.astype(np.float64)), nf=full_, no=full_, ff=True, canon=d[l]))
        return dict(u=u, pr=pr, rep=rep, got={}, tens=tens, t0=time.perf_counter(), stages={}, backfill=True, cached=d)
    T = np.load(pd / f"runs/{arm}/iteration={k}.npz")["T"]; R, rep = rc.reconstruct(T, mask); got = bd.reuse_smoothed(ev, prob, seed, arm, k)
    tens = []
    if not rep["failed"]:
        tens.append(dict(lab="unsmoothed", X=R, nf=True, no=True))
    nf_s = not ("canonical" in got and "heldout" in got); no_s = "openloop" not in got
    tens.append(dict(lab="smoothed", X=T.astype(np.float64), nf=nf_s, no=no_s, ff=True,   # canonical row cached (intermediates):
                     canon=got.get("canonical") if nf_s else None))     # compute only the rest; filtering decoder always
    return dict(u=u, pr=pr, rep=rep, got=got, tens=tens, t0=time.perf_counter(), stages={})


def calibrate(lay, e):
    d = dict(lay.D0, T32=np.asarray(e["X"], np.float32)); Cw, B0 = lay.bf.to_dense(d, *e["filt"]); Dt = ev.fb.calibrate(Cw)
    Dh = pl.calibrate_hard(Cw); e["soft_maps"] = np.transpose(Dt, (2, 1, 0))        # [W, K, n] method C maps, reused by held-out
    e["bad"] = int(sum((~np.isfinite(b)).any(1).sum() for b in B0)); e["badw"] = int(sum((~np.isfinite(b)).any() for b in B0))
    e["ol_in"] = (d["T32"], np.concatenate([Dt, Dh], -1).astype(np.float32), np.concatenate(B0).astype(np.float32))  # soft | hard
    with _lock:
        chk = n_check[0] % CHECK_EVERY == 0; n_check[0] += 1
    if chk:
        e["ol_ref"] = (d, Dt, Dh, B0)


def metrics(un, e):
    """canonical / held-out / consolidation with the validated code; the unit's own Problem (training data differ by seed)."""
    prob, seed, arm, k, final = un["u"]; pr = un["pr"]; re_ = ev.re_; r = dict(failures=[]); t0 = time.perf_counter()
    try:
        if e.get("canon") is not None:                                   # cached canonical row (validated: <= 2.5e-6 vs recompute)
            dec = re_.decode(e["X"], "full", pr.P, pr.walks, pr.n_train, e["pre"])[0]; r.update({q: e["canon"][q] for q in SCAN})
        else:
            row, rec, dec = re_.canonical(e["X"], arm, pr.P, pr.walks, pr.gt, pr.source, k, pr.n_train, "full", pre=e["pre"])
            r.update({q: row[q] for q in SCAN})
        t1 = time.perf_counter()
        h = pl.heldout_fast(re_, e["X"], pr.P, pr.walks, pr.gt, dec, soft_maps=e.get("soft_maps"))["stats"]; t2 = time.perf_counter()
        r.update(heldout_similarity=h["heldout_similarity"]["mean"], heldout_nonself_similarity=h["heldout_nonself_similarity"]["mean"],
                 heldout_unmatched_mass=h["heldout_unmatched_mass"]["mean"])
        if e.get("S_s") is not None:                                     # smoothing: hard = heldout_similarity (identical), soft new;
            r.update(pl.heldout_decoders(re_, e["X"], pr.P, pr.walks, pr.gt, e["S_s"], "smoothing", kinds=("soft",)))   # filtering: both
            r.update(pl.heldout_decoders(re_, e["X"], pr.P, pr.walks, pr.gt, e["S_f"], "filtering"))
            e["S_s"] = e["S_f"] = None                                   # release the per-walk arrays
        if "heldout_soft_similarity" in h:
            r.update(heldout_soft_similarity=h["heldout_soft_similarity"]["mean"], heldout_soft_nonself_similarity=h["heldout_soft_nonself_similarity"]["mean"],
                     heldout_soft_unmatched_mass=h["heldout_soft_unmatched_mass"]["mean"])
        c = re_.consolidation(e["X"], pr.P, pr.walks, pr.gt, dec)
        r.update({q: c[q] for q in ("S_corrected", "clones_decoded", "cells_covered", "clones_per_cell", "duplicated_cells")})
        r["canonical_filtering"] = filtering_canonical(un, e)
        r["_seconds"] = dict(decode=e.get("decode_s", 0.), canonical=t1 - t0, heldout=t2 - t1, consolidation=time.perf_counter() - t2)
        r["failures"] += [f"full: non-finite {q}" for q, v in r.items() if isinstance(v, float) and not np.isfinite(v)]
    except Exception as ex:
        r["failures"].append(f"full: {type(ex).__name__}: {str(ex)[:300]}")
    return r


def filtering_canonical(un, e):
    """Canonical + consolidation metrics of the causal filtering decoder (argmax of the causal filter posterior, from the filter
    pass that already runs), through re_.canonical's carried-filter path (fixed_lag_decode with lag 0 = this decoder) and
    re_.consolidation: the validated code, decodes supplied (pre=)."""
    prob, seed, arm, k, final = un["u"]; pr = un["pr"]; re_ = ev.re_; t0 = time.perf_counter()
    row, rec, dec = re_.canonical(e["X"], arm, pr.P, pr.walks, pr.gt, pr.source, k, pr.n_train, "lag1", pre=e["fdec"])
    c = re_.consolidation(e["X"], pr.P, pr.walks, pr.gt, dec); e["fdec"] = None
    out = {q: row[q] for q in SCAN}; out.update({q: c[q] for q in ("S_corrected", "clones_decoded", "cells_covered", "clones_per_cell", "duplicated_cells")})
    out["decoder"] = "causal_filter_argmax (lag 0, full walks)"; out["_seconds"] = time.perf_counter() - t0
    bad = [q for q, v in out.items() if isinstance(v, float) and not np.isfinite(v)]
    if bad:
        out["failures"] = [f"filtering: non-finite {q}" for q in bad]
    return out


def metrics_ff(un, e):
    """Filter-only tensors (smoothing results cached): the filtering decoder's canonical metrics."""
    try:
        return dict(failures=[], canonical_filtering=filtering_canonical(un, e))
    except Exception as ex:
        return dict(failures=[f"filtering: {type(ex).__name__}: {str(ex)[:300]}"])


def openloop_ref(e):
    d, Dt, Dh, B0 = e["ol_ref"]; mean, per, nst, drift = pl.openloop_np64_mass(d, Dt, B0, ev.sb)
    r = pl.openloop_record(mean, per, nst, drift, e["bad"], e["badw"], ev.HORIZONS)[0]
    r["openloop_hard"] = dict(zip(ev.HORIZONS, [float(v) for v in pl.openloop_np64_mass(d, Dh, B0, ev.sb)[0]])); return r


def ol_result(e, mean, per, nst, drift, src):
    """Soft (existing protocol, unchanged) and hard (method B) open-loop of the same propagated beliefs."""
    o, fo = pl.openloop_record(mean[0], per[0], nst, drift, e["bad"], e["badw"], ev.HORIZONS); o["openloop_source"] = src
    o["openloop_hard"] = dict(zip(ev.HORIZONS, [float(v) for v in mean[1]])); o["openloop_hard_fold_sd"] = dict(zip(ev.HORIZONS, per[1].std(1, ddof=1).tolist()))
    return o, fo


def write_unit(un, res):
    prob, seed, arm, k, final = un["u"]; rep, got = un["rep"], un["got"]
    out = dict(problem=prob, room=prob.split("_")[0], allocation=(prob.split("_")[1] if prob.count("_") == 2 else "GT"),
               transitions=int(prob.rsplit("_n", 1)[1]), seed=seed, arm=arm, rule="EM" if arm == "nll" else "SSL",
               half_life=None if arm == "nll" else int(arm[2:]), step=k, final_step=final, protocol=bd.PROTOCOL, reconstruction=rep,
               decoder=dict(bd.DECODER, jax=jax.__version__, note="single-process GPU context: jax-mps environment (CPU workers used jax 0.12.1; float32 argmax ties can differ)"),
               pipeline=dict(name="evaluator", held_out="bincount co-occurrence, cached level constants (identical)",
                             filter="fused with the decoder forward pass on full walks (<= 7e-10 on open-loop); protocol block filter otherwise",
                             openloop="GPU float32 propagation batched over checkpoints; every 10th tensor checked against CPU float64",
                             calibration=dict(
                                 heldout="hard: decoded clone -> argmax cell of calibration walk c (heldout_*); soft: method C map of the same "
                                         "walk c, filtered-posterior occupancy normalised per clone (heldout_soft_*); same leave-one-walk-in "
                                         "splits, source weights and TV weighting",
                                 canonical_decoders="smoothing (full forward-backward, training-matched batches): the flat canonical "
                                                    "fields; causal filtering (argmax of the causal filter posterior, full walks): "
                                                    "canonical_filtering; the historical lag-1 results stay in capacity_fp32 eval/",
                                 heldout_decoders="deep_cscg_dynamics_eval.cell_metrics heldout_hard / soft per decoder, leave-one-walk-in: "
                                                  "smoothing = full forward-backward posterior (hard = heldout_*, identical; soft = "
                                                  "heldout_smoothing_soft_*), filtering = causal filter posterior (heldout_filtering_hard_*, "
                                                  "heldout_filtering_soft_*); statistics accumulated in the existing passes",
                                 openloop="soft: method C (openloop, the existing protocol); hard: method B, one-hot argmax of the same "
                                          "calibration counts (openloop_hard); both score the same propagated beliefs, starts, actions and "
                                          "leave-one-walk-out folds in one GPU pass")))
    un_r = res.get("unsmoothed", dict(failures=[]))
    if rep["failed"]:
        un_r["failures"].append("reconstruction: " + json.dumps({q: rep[q] for q in ("genuine_negatives", "unidentifiable_rows", "zero_count_rows", "baseline_spread_ulp")}))
    out["unsmoothed"] = un_r
    sm = dict(res.get("smoothed", {}), reused=[]); sm.setdefault("failures", [])      # (filter-only result: canonical_filtering)
    if "canonical" in got and "heldout" in got:
        sm.update({q: got["canonical"][q] for q in SCAN})
        sm.update(heldout_similarity=got["heldout"]["heldout_similarity"]["mean"], heldout_nonself_similarity=got["heldout"]["heldout_nonself_similarity"]["mean"],
                  heldout_unmatched_mass=got["heldout"]["heldout_unmatched_mass"]["mean"]); sm["reused"] += ["canonical", "heldout"]
    elif "canonical" in got and "_seconds" in sm:                        # canonical taken from the cache; held-out etc. computed
        sm["reused"].append("canonical")
    if "openloop" in got:
        sm.update(openloop=got["openloop"], openloop_fold_sd=got["openloop_fold_sd"]); sm["reused"].append("openloop")
    out["smoothed"] = sm; out["seconds"] = time.perf_counter() - un["t0"]; out["stages"] = un["stages"]
    f = (OUT / prob / f"seed={seed}" / arm / f"step={k}.json") if OUT else bd.cache_file(prob, seed, arm, k)
    f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(out, indent=1)); tmp.replace(f)
    return out


def merge_unit(un, res):
    """Backfill: add only the calibration-extension fields to the existing cache file; every existing field is kept. Records how
    closely this recomputation reproduces the stored hard held-out and soft open-loop values (decoder environment may differ)."""
    prob, seed, arm, k, final = un["u"]; f = bd.cache_file(prob, seed, arm, k); d = json.loads(f.read_text())
    for lab, r in res.items():
        old = d[lab]; new = {q: r[q] for q in NEW_FIELDS if q in r and q not in old}      # existing fields are never overwritten
        if "canonical_filtering" in r and "canonical_filtering" not in old:
            old["canonical_filtering"] = r["canonical_filtering"]
            old["filtering_backfill"] = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), jax=jax.__version__,
                                             decoder="causal filter argmax (DecoderStats forward pass, float32), full walks")
        elif "canonical_filtering" not in old:
            log(event="backfill_incomplete", unit=list(un["u"]), tensor=lab, what="canonical_filtering", failures=r.get("failures"))
        if "heldout_similarity" not in r:                                # filter-only tensor: nothing else to merge
            continue
        if not all(q in old or q in new for q in ("heldout_soft_similarity", "openloop_hard", "heldout_filtering_soft_similarity")):
            log(event="backfill_incomplete", unit=list(un["u"]), tensor=lab, failures=r.get("failures")); continue
        repro = dict(heldout_similarity=abs(r["heldout_similarity"] - old["heldout_similarity"]) if old.get("heldout_similarity") is not None else None,
                     heldout_nonself_similarity=abs(r["heldout_nonself_similarity"] - old["heldout_nonself_similarity"]) if old.get("heldout_nonself_similarity") is not None else None,
                     openloop_max=max(abs(r["openloop"][h] - old["openloop"][h]) for h in r["openloop"]) if "openloop" in old else None,
                     clones_decoded=(r["clones_decoded"] - old["clones_decoded"]) if old.get("clones_decoded") is not None else None)
        old.update(new); old["calibration_backfill"] = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), jax=jax.__version__, decoder="full (FusedDecoder, float32)",
                                                           fields=sorted(new), reproduction_of_stored=repro)
    d["seconds_calibration_backfill"] = time.perf_counter() - un["t0"]
    tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(d, indent=1)); tmp.replace(f)
    return d


def front(units, backfill=False):
    """Reconstruct (threads) + batched decode/filter (CPU XLA) + calibration (threads) + async GPU open-loop dispatch."""
    t0 = time.perf_counter(); uns = list(POOL.map(lambda u: plan_unit(u, backfill), units)); t1 = time.perf_counter()
    lk = layout_key(units[0][0])
    if lk not in LAYOUTS:
        LAYOUTS[lk] = Layout(uns[0]["pr"])
    lay = LAYOUTS[lk]; ents = [(un, e) for un in uns for e in un["tens"]]
    def dec(e):                                                          # validated per-checkpoint decoder (bitwise = production);
        ta = time.perf_counter(); e["pre"], f_, e["S_s"], S_f, fd_ = lay.ds.run(e["X"], lay.segs, lay.metas, lay.D0, lay.fw)
        if lay.fw:
            e["filt"], e["S_f"], e["fdec"] = f_, S_f, fd_
        e["decode_s"] = time.perf_counter() - ta                         # a vmapped float32 decoder flips argmax ties by batch
    list(POOL.map(dec, [e for _, e in ents if e["nf"]]))
    def filt(e):                                                         # causal filter over the full walks (+ filtering-decoder
        e["filt"], e["S_f"], e["fdec"] = lay.ds.filter_walks(e["X"], lay.D0)  # statistics, decodes); calibration counts identical to
    list(POOL.map(filt, [e for _, e in ents if (e["no"] or e["nf"] or e.get("ff")) and e.get("filt") is None]))  # the block filter
    t2 = time.perf_counter(); ol = [e for _, e in ents if e["no"]]; list(POOL.map(lambda e: calibrate(lay, e), ol)); t3 = time.perf_counter()
    handles = []
    for i in range(0, len(ol), MO):
        part = ol[i:i + MO]; pr_ = lay.prop(len(part))
        handles.append((pr_, part, pr_.submit([e["ol_in"][0] for e in part], [e["ol_in"][1] for e in part], [e["ol_in"][2] for e in part])))
    return dict(uns=uns, ents=ents, handles=handles, t=dict(reconstruct=t1 - t0, decode_filter=t2 - t1, calibrate=t3 - t2, dispatch=time.perf_counter() - t3))


def back(b):
    """Metrics (threads, while the GPU propagates), open-loop collection, cache writes, lock release."""
    t0 = time.perf_counter(); full = [(un, e) for un, e in b["ents"] if e["nf"]]
    ffo = [(un, e) for un, e in b["ents"] if not e["nf"] and e.get("ff")]; fffut = [POOL.submit(metrics_ff, un, e) for un, e in ffo]
    mfut = [POOL.submit(metrics, un, e) for un, e in full]; rfut = {id(e): POOL.submit(openloop_ref, e) for _, e in b["ents"] if "ol_ref" in e}
    tg = time.perf_counter()
    for pr_, part, h in b["handles"]:
        try:
            for e, (mean, per, nst, drift) in zip(part, pr_.collect(h, n_maps=2)):
                e["ol"] = ol_result(e, mean, per, nst, drift, "gpu32")
        except Exception as ex:                                              # fallback: CPU float64 for this part
            log(event="gpu_error", error=f"{type(ex).__name__}: {str(ex)[:300]}")
            lay = LAYOUTS[layout_key(b["uns"][0]["u"][0])]
            for e in part:
                dd = dict(lay.D0, T32=np.asarray(e["X"], np.float32))
                Cw, B0 = lay.bf.to_dense(dd, *e["filt"]); Dt = ev.fb.calibrate(Cw); Dh = pl.calibrate_hard(Cw)
                ms, ps, nst, drift = pl.openloop_np64_mass(dd, Dt, B0, ev.sb); mh, ph, _, _ = pl.openloop_np64_mass(dd, Dh, B0, ev.sb)
                e["ol"] = ol_result(e, [ms, mh], [ps, ph], nst, drift, "cpu64")
    tg = time.perf_counter() - tg
    res = {id(un): {} for un in b["uns"]}
    for (un, e), f in zip(full, mfut):
        res[id(un)][e["lab"]] = f.result()
    for (un, e), f in zip(ffo, fffut):
        res[id(un)][e["lab"]] = f.result()
    for un, e in b["ents"]:
        r = res[id(un)].setdefault(e["lab"], dict(failures=[]))
        if e["no"]:
            o, fo = e["ol"]; r.update(o); r["failures"] += fo
            if id(e) in rfut:
                r64 = rfut[id(e)].result(); r["openloop_check_vs_cpu64"] = {h: abs(o["openloop"][h] - r64["openloop"][h]) for h in ev.HORIZONS}
                r["openloop_hard_check_vs_cpu64"] = {h: abs(o["openloop_hard"][h] - r64["openloop_hard"][h]) for h in ev.HORIZONS}
    tw = time.perf_counter(); outs = []
    for un in b["uns"]:
        un["stages"] = dict(b["t"], back=time.perf_counter() - t0)
        try:
            outs.append(merge_unit(un, res[id(un)]) if un.get("backfill") else write_unit(un, res[id(un)]))
        except Exception as ex:
            log(event="unit_error", unit=list(un["u"]), error=f"{type(ex).__name__}: {str(ex)[:300]}")
        finally:
            if MODE == "prod":
                bd.release(un["u"])
    chk = [max(max(o[l].get("openloop_check_vs_cpu64", {0: 0}).values()), max(o[l]["openloop_hard_check_vs_cpu64"].values()))
           for o in outs for l in ("unsmoothed", "smoothed") if "openloop_hard_check_vs_cpu64" in o.get(l, {})]
    fails = sum(bool(o["unsmoothed"]["failures"]) + bool(o["smoothed"]["failures"]) for o in outs)
    return dict(n=len(outs), gpu_wait=tg, write=time.perf_counter() - tw, back=time.perf_counter() - t0, check=max(chk) if chk else None, fails=fails,
                last=[outs[-1]["problem"], outs[-1]["seed"], outs[-1]["arm"], outs[-1]["step"]] if outs else None)


# ---------------------------------------------------------------- batch selection, idle, resume
def select(pend, start, claim=True):
    """Up to NB claimable units of one layout, scanning ahead of the head of the priority order."""
    batch, key, i = [], None, start
    while i < len(pend) and len(batch) < NB and i < start + 600:
        u = pend[i]; k_ = layout_key(u[0])
        if key is None or k_ == key:
            if MODE != "prod" or not claim or bd.claim(u):
                batch.append(u); key = k_
            pend[i] = None
        i += 1
    return [u for u in batch], key


def resume_sweep():
    if not PAUSED.exists():
        return
    d = json.loads(PAUSED.read_text()); done = []
    for p in [d["scheduler"], *d["trainers"]]:
        try:
            os.kill(p, signal.SIGCONT); done.append(p)
        except ProcessLookupError:
            pass
    PAUSED.rename(PAUSED.with_suffix(".resumed.json")); log(event="sweep_resumed", pids=done)
    with open(bd.CAP / "sweep_pause_note.log", "a") as f:
        f.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), event="RESUMED (SIGCONT) by desmoothing evaluator: backlog cleared", pids=done)) + "\n")


def main():
    log(event="start", pid=os.getpid(), mode=MODE, batch_units=NB, gpu_model_batch_cap=MO, threads=NT, devices=[str(CPU), str(GPU)])
    trial = [tuple(u) for u in json.loads(Path(sys.argv[2]).read_text())] if MODE == "trial" else None
    t_start = time.perf_counter(); n_units = 0; fut = None; pend, t_pend = [], 0.; BF = None; n_bf = 0; bf_logged = False
    while not STOP.exists():
        if MODE == "trial":
            pend = [u for u in trial if u is not None] if not pend else pend
        elif time.time() - t_pend > 120 or not any(u is not None for u in pend):
            pend = [tuple(u) for u in bd.pending()]; t_pend = time.time()
            fin = [u for u in pend if u[3] == u[4]]                          # finals first; then grouped by (problem, seed) so each
            pend = fin + sorted((u for u in pend if u[3] != u[4]), key=lambda u: (u[0], u[1]))  # Problem is loaded once
        live = [u for u in pend if u is not None]
        if not live:
            if fut is not None:
                n_units += fut.result()["n"]; fut = None
            if MODE == "trial":
                break
            if BF is None:
                BF = backfill_units(); log(event="backfill_start", units=len(BF))
            if any(u is not None for u in BF):                               # older units: calibration-extension fields
                BF = [u for u in BF if u is not None]; batch, _ = select(BF, 0, claim=False)
                b = front(batch, backfill=True); fut = FIN.submit(back, b); n_bf += len(batch)
                n_units += fut.result()["n"]; fut = None
                log(event="backfill_progress", done=n_bf, left=sum(u is not None for u in BF)); pend = []; t_pend = 0.; continue
            if not bf_logged:
                log(event="backfill_done", units=n_bf); bf_logged = True
            resume_sweep()
            if not bd.sweep_alive():
                log(event="done: sweep finished, nothing pending"); break
            time.sleep(IDLE_POLL); pend = []; continue
        pend = live; batch, key = select(pend, 0)
        if not batch:
            pend = []; time.sleep(5); continue
        b = front(batch)                                                     # overlaps the previous batch's back half
        if fut is not None:
            r = fut.result(); n_units += r["n"]; wall = time.perf_counter() - t_start; ru = resource.getrusage(resource.RUSAGE_SELF)
            log(units_done=n_units, rate_per_h=round(3600 * n_units / wall), batch=r, front=b["t"], tensors=len(b["ents"]),
                cpu_cores_avg=round((ru.ru_utime + ru.ru_stime) / wall, 2), rss_mb=round(ru.ru_maxrss / 2**20))
        fut = FIN.submit(back, b)
        if MODE == "trial" and not any(u is not None for u in pend):
            pend = [None]
    if fut is not None:
        n_units += fut.result()["n"]
    ru = resource.getrusage(resource.RUSAGE_SELF); wall = time.perf_counter() - t_start
    log(event="exit", units=n_units, wall=wall, rate_per_h=3600 * n_units / max(wall, 1), cpu_s=ru.ru_utime + ru.ru_stime)


if __name__ == "__main__":
    main()
