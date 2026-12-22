"""Single persistent GPU evaluator for the desmoothing backfill (no sidecars, no IPC, no producer-side preparation).

  python gpu_evaluator.py prod  <M>                      claim pending units (same locks / cache / PROTOCOL as backfill_desmooth)
  python gpu_evaluator.py trial <M> <units.json> <tag>   evaluate a unit list into gpu/trial/<tag>/ (no claims)

Per batch of compatible checkpoints (same level, clone layout, segmentation; up to M tensors):
  host     load + algebraic reconstruction (float64 by definition; vectorised numpy, ms)
  GPU      blocks -> model-batched full decode (WalkDecoder.full semantics, float32) with the E8 block filter fused into the forward
           pass on full walks (protocol block filter on the GPU for segmented groups) -> open-loop propagation (float32), the padded
           model batch sized to the batch (1/2/4/8/16; one compilation each); walk constants, plans and indices stay on the device
  host     densify + calibrate (float64, as the protocol) ; metric reductions (canonical / exact held-out / consolidation, the
           validated code paths so cached values keep their semantics) on a CPU thread, overlapped with the next GPU batch
Stop: touch desmooth/gpu_evaluator.stop.
"""
import json, os, resource, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; DS = HERE.parent; sys.path[:0] = [str(HERE), str(DS)]
import pipeline as pl  # noqa: E402
jax = pl.init("mps,cpu"); CPU = jax.devices("cpu")[0]; GPU = [d for d in jax.devices() if d.platform != "cpu"][0]; jnp = jax.numpy
import evalcore as ev, reconstruct as rc, backfill_desmooth as bd  # noqa: E401,E402
MODE, M = sys.argv[1], int(sys.argv[2]); STOP = DS / "gpu_evaluator.stop"; LOG = DS / "gpu_evaluator.log" if MODE == "prod" else HERE / "trial" / f"{sys.argv[4]}.eval.jsonl"
SIZES = [s for s in (1, 2, 4, 8, 16, 32, 64, 128) if s <= M] or [1]


def pad_to(n):
    return next(s for s in SIZES if s >= n) if n <= SIZES[-1] else SIZES[-1]


def log(**r):
    with open(LOG, "a") as f:
        f.write(json.dumps(dict(t=time.time(), **r)) + "\n")


class Group:
    def __init__(self, pd):
        with jax.default_device(CPU):
            self.pr = pr = ev.Problem(pd)
        P = pr.P; re_ = ev.re_; self.fw = pr.n_train >= 10000; nc = np.bincount(P["clone_obs"]).astype(np.int64); self.K = len(P["clone_obs"])
        seqs = re_.indexed_walks(P, pr.walks)
        self.segs = seqs if self.fw else [(b.observations, b.actions) for x, a in seqs for b in re_.v5.iter_training_matched_batches(x, a, batch_size=pr.n_train)]
        self.fd = fd = pl.FusedDecoder(nc, pr.D0, walk_batch=25); D0 = self.D0 = pr.D0; m = fd.m
        self.full_m = jax.jit(jax.vmap(fd.full, in_axes=(0, None, None))); self.calib_m = jax.jit(jax.vmap(fd.calib, in_axes=(0, 0, None, None)))
        self.blocks_m = jax.jit(jax.vmap(fd.blocks)); self.bf_run = jax.jit(jax.vmap(pr.bf.run, in_axes=(0, None, None, None, None)))
        put = lambda v: jax.device_put(jnp.asarray(v, jnp.int32), GPU)  # noqa: E731
        x, inc = D0["x"], D0["inc"]
        self.fargs = tuple(put(v) for v in (((inc[:, 1:] * m + x[:, :-1]) * m + x[:, 1:]).T, x.T, D0["cells"].T, D0["o"]))
        self.chunks = []                                                   # decoder walk batches, device-resident indices
        for nlen in sorted({len(xx) for xx, _ in self.segs}):
            same = [i for i, (xx, _) in enumerate(self.segs) if len(xx) == nlen]
            for k in range(0, len(same), fd.B):
                part = same[k:k + fd.B]; padi = part + [part[-1]] * (min(fd.B, len(same)) - len(part))
                xs = np.stack([self.segs[i][0] for i in padi], 1); a = np.stack([self.segs[i][1] for i in padi], 1)
                self.chunks.append(dict(part=part, x0=xs[0], xs=xs, seg_j=put((a[1:] * m + xs[:-1]) * m + xs[1:]), xs_j=put(xs),
                                        cell_j=put(D0["cells"][padi].T) if self.fw else None, o_j=put(D0["o"][padi]) if self.fw else None, nlen=nlen))
        self.props = {}

    def prop(self, n):
        s = pad_to(n)
        if s not in self.props:
            self.props[s] = pl.Propagator(ev.sb, self.D0, self.K, Mo=s, Sc=16384, device=GPU)
        return self.props[s]

    def decode(self, Ts, want):
        """Ts: <= M float32 tensors. -> (pre per tensor or None, filter outputs per tensor). Padded to a compiled size."""
        n = len(Ts); s = pad_to(n); Tp = list(Ts) + [Ts[-1]] * (s - n); G = self.blocks_m(jax.device_put(jnp.asarray(np.stack(Tp)), GPU))
        fd = self.fd; first = fd.ids[:, 0]; pre = [[None] * len(self.segs) for _ in range(n)] if want else [None] * n
        F0s, Cs, Ks = [[] for _ in range(n)], [[] for _ in range(n)], [[] for _ in range(n)]
        if want:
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
        if want and self.fw:
            filt = [(np.concatenate(F0s[b]), np.concatenate(Cs[b]), np.concatenate(Ks[b], 1)) for b in range(n)]
        else:
            F0, C, Kb = (np.asarray(v) for v in self.bf_run(G, *self.fargs)); filt = [(F0[b], C[b], Kb[b]) for b in range(n)]
        return pre, filt


GROUPS = {}


def group_of(prob, seed):
    pd = ev.CAP / prob / f"seed={seed}"; P = np.load(pd / "problem.npz"); key = (int(P["level"]), np.asarray(P["clone_obs"]).tobytes(), len(P["a"]) >= 10000)
    if key not in GROUPS:
        GROUPS[key] = Group(pd)
    return key, GROUPS[key], pd


def plan_unit(u, masks):
    """Host: load, reconstruct, decide which tensors need what (exactly as evaluate_unit_fast)."""
    prob, seed, arm, k, final = u; key, g, pd = group_of(prob, seed)
    if pd not in masks:
        masks.clear(); masks[pd] = rc.zero_count_mask(np.load(pd / "problem.npz"))
    T = np.load(pd / f"runs/{arm}/iteration={k}.npz")["T"]; R, rep = rc.reconstruct(T, masks[pd]); got = bd.reuse_smoothed(ev, prob, seed, arm, k)
    tens = []
    if not rep["failed"]:
        tens.append(dict(lab="unsmoothed", X=R, nf=True, no=True))
    nf_s = not ("canonical" in got and "heldout" in got); no_s = "openloop" not in got
    if nf_s or no_s:
        tens.append(dict(lab="smoothed", X=T.astype(np.float64), nf=nf_s, no=no_s))
    return dict(u=u, key=key, g=g, rep=rep, got=got, tens=tens, t0=time.perf_counter())


def gpu_stage(units):
    """All tensors of compatible units: decode (+fused filter) / filter, calibrate, open-loop. Fills ent['pre'], ent['ol']."""
    g = units[0]["g"]; ents = [e for un in units for e in un["tens"]]; t0 = time.perf_counter()
    for want in (True, False):
        sel = [e for e in ents if e["nf"] == want and (e["nf"] or e["no"])]
        for i in range(0, len(sel), M):
            part = sel[i:i + M]; pre, filt = g.decode([np.asarray(e["X"], np.float32) for e in part], want)
            for e, p, f in zip(part, pre, filt):
                e["pre"], e["filt"] = p, f
    tg = time.perf_counter() - t0; th = 0.
    ol = [e for e in ents if e["no"]]
    for i in range(0, len(ol), M):
        part = ol[i:i + M]; t1 = time.perf_counter(); ins = []
        for e in part:
            d = dict(g.D0, T32=np.asarray(e["X"], np.float32)); Cw, B0 = g.pr.bf.to_dense(d, *e["filt"]); Dt = ev.fb.calibrate(Cw)
            e["bad"] = int(sum((~np.isfinite(b)).any(1).sum() for b in B0)); e["badw"] = int(sum((~np.isfinite(b)).any() for b in B0))
            ins.append((d["T32"], Dt.astype(np.float32), np.concatenate(B0).astype(np.float32)))
        th += time.perf_counter() - t1; t2 = time.perf_counter(); pr_ = g.prop(len(part))
        res = pr_.collect(pr_.submit([q[0] for q in ins], [q[1] for q in ins], [q[2] for q in ins]))
        for e, (mean, per, nst, drift) in zip(part, res):
            o, fo = pl.openloop_record(mean, per, nst, drift, e["bad"], e["badw"], ev.HORIZONS); o["openloop_source"] = "gpu32_resident"; e["ol"] = (o, fo)
        tg += time.perf_counter() - t2
    return tg, th


def finish_unit(un, out_dir):
    """CPU: metric reductions with the validated code, then the cache record (same schema as evaluate_unit_fast)."""
    prob, seed, arm, k, final = un["u"]; g = un["g"]; pr = g.pr; re_ = ev.re_; rep = un["rep"]; got = un["got"]; stages = {}
    out = dict(problem=prob, room=prob.split("_")[0], allocation=(prob.split("_")[1] if prob.count("_") == 2 else "GT"),
               transitions=int(prob.rsplit("_n", 1)[1]), seed=seed, arm=arm, rule="EM" if arm == "nll" else "SSL",
               half_life=None if arm == "nll" else int(arm[2:]), step=k, final_step=final, protocol=bd.PROTOCOL, reconstruction=rep,
               decoder=dict(backend="jax", device="gpu", dtype="float32", model_batch=M, walk_batch=25),
               pipeline=dict(name="gpu_resident", held_out="bincount co-occurrence, cached level constants (identical)",
                             filter="fused with the decoder forward pass on full walks; protocol block filter on the GPU otherwise",
                             openloop="GPU float32 propagation"))
    res = {}
    for e in un["tens"]:
        r = dict(failures=[])
        if e["nf"]:
            t0 = time.perf_counter()
            try:
                row, rec, dec = re_.canonical(e["X"], arm, pr.P, pr.walks, pr.gt, pr.source, k, pr.n_train, "full", pre=e["pre"]); t1 = time.perf_counter()
                r.update({q: row[q] for q in ("S_TV_A", "nonself_similarity", "heldout_nll_bits", "purity", "recall", "clone_utilisation",
                                              "unmatched_mass", "interior_purity", "interior_recall", "interior_clones_used")})
                h = pl.heldout_fast(re_, e["X"], pr.P, pr.walks, pr.gt, dec)["stats"]; t2 = time.perf_counter()
                r.update(heldout_similarity=h["heldout_similarity"]["mean"], heldout_nonself_similarity=h["heldout_nonself_similarity"]["mean"],
                         heldout_unmatched_mass=h["heldout_unmatched_mass"]["mean"])
                c = re_.consolidation(e["X"], pr.P, pr.walks, pr.gt, dec)
                r.update({q: c[q] for q in ("S_corrected", "clones_decoded", "cells_covered", "clones_per_cell", "duplicated_cells")})
                r["_seconds"] = dict(canonical=t1 - t0, heldout=t2 - t1, consolidation=time.perf_counter() - t2)
                for q, v in r["_seconds"].items():
                    stages[q] = stages.get(q, 0) + v
                r["failures"] += [f"full: non-finite {q}" for q, v in r.items() if isinstance(v, float) and not np.isfinite(v)]
            except Exception as ex:
                r["failures"].append(f"full: {type(ex).__name__}: {str(ex)[:300]}")
        if e["no"]:
            o, fo = e["ol"]; r.update(o); r["failures"] += fo
        res[e["lab"]] = r
    un_r = res.get("unsmoothed", dict(failures=[]))
    if rep["failed"]:
        un_r["failures"].append("reconstruction: " + json.dumps({q: rep[q] for q in ("genuine_negatives", "unidentifiable_rows", "zero_count_rows", "baseline_spread_ulp")}))
    out["unsmoothed"] = un_r
    sm = dict(res.get("smoothed", {}), reused=[]); sm.setdefault("failures", [])
    if "canonical" in got and "heldout" in got:
        sm.update({q: got["canonical"][q] for q in ("S_TV_A", "nonself_similarity", "heldout_nll_bits", "purity", "recall", "clone_utilisation",
                                                     "unmatched_mass", "interior_purity", "interior_recall", "interior_clones_used")})
        sm.update(heldout_similarity=got["heldout"]["heldout_similarity"]["mean"], heldout_nonself_similarity=got["heldout"]["heldout_nonself_similarity"]["mean"],
                  heldout_unmatched_mass=got["heldout"]["heldout_unmatched_mass"]["mean"]); sm["reused"] += ["canonical", "heldout"]
    elif "canonical" in got and "_seconds" in sm:
        sm["reuse_check"] = {q: abs(sm[q] - got["canonical"][q]) for q in ("heldout_nll_bits", "interior_purity", "S_TV_A") if q in sm}
    if "openloop" in got:
        sm.update(openloop=got["openloop"], openloop_fold_sd=got["openloop_fold_sd"]); sm["reused"].append("openloop")
    out["smoothed"] = sm; out["seconds"] = time.perf_counter() - un["t0"]; out["stages"] = stages
    f = (out_dir / prob / f"seed={seed}" / arm / f"step={k}.json") if out_dir else bd.cache_file(prob, seed, arm, k)
    f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(out, indent=1)); tmp.replace(f)
    if MODE == "prod":
        bd.release(un["u"])
    return out


def main():
    out_dir = None if MODE == "prod" else HERE / "trial" / sys.argv[4]
    trial_units = [tuple(u) for u in json.loads(Path(sys.argv[3]).read_text())] if MODE == "trial" else None
    log(event="start", pid=os.getpid(), mode=MODE, M=M, sizes=SIZES); masks = {}; ex = ThreadPoolExecutor(1); fut = None
    t_start = time.perf_counter(); n_units = 0; gpu_s = host_s = 0.; pending, t_pend, pos = [], 0., 0
    while not STOP.exists():
        if MODE == "prod":                                                   # claim a batch of compatible pending units
            if time.time() - t_pend > 60 or pos >= len(pending):
                pending = [tuple(u) for u in bd.pending()]; t_pend = time.time(); pos = 0
                if not pending:
                    if not bd.sweep_alive():
                        break
                    time.sleep(30); continue
            batch, key, ntens = [], None, 0
            while pos < len(pending) and ntens < M:
                u = pending[pos]; k_, _, _ = group_of(u[0], u[1])
                if key is not None and k_ != key:
                    break
                pos += 1
                if not bd.claim(u):
                    continue
                key = k_; un = plan_unit(u, masks); batch.append(un); ntens += len(un["tens"])
            if not batch:                                                    # everything left is claimed by other workers
                time.sleep(5); continue
        else:
            if pos >= len(trial_units):
                break
            batch, key, ntens = [], None, 0
            while pos < len(trial_units) and ntens < M:
                u = trial_units[pos]; k_, _, _ = group_of(u[0], u[1])
                if key is not None and k_ != key:
                    break
                pos += 1; key = k_; un = plan_unit(u, masks); batch.append(un); ntens += len(un["tens"])
        tg, th = gpu_stage(batch); gpu_s += tg; host_s += th
        if fut is not None:
            for o in fut.result():
                n_units += 1
        fut = ex.submit(lambda b=batch: [finish_unit(un, out_dir) for un in b])
        ru = resource.getrusage(resource.RUSAGE_SELF)
        log(units_done=n_units, batch_units=len(batch), batch_tensors=ntens, gpu_s=tg, host_s=th, cpu_s=ru.ru_utime + ru.ru_stime,
            wall=time.perf_counter() - t_start, rate_per_h=3600 * n_units / (time.perf_counter() - t_start), rss_mb=ru.ru_maxrss / 2**20,
            last=[list(un["u"]) for un in batch])
    if fut is not None:
        n_units += len(fut.result())
    ru = resource.getrusage(resource.RUSAGE_SELF)
    log(event="exit", units=n_units, wall=time.perf_counter() - t_start, cpu_s=ru.ru_utime + ru.ru_stime, gpu_s=gpu_s, host_s=host_s)


if __name__ == "__main__":
    main()
