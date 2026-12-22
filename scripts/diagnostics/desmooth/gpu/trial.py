"""Isolated end-to-end trial of desmoothing-evaluation pipelines (writes only under gpu/trial/; production caches are read-only).

  python trial.py units <n_final> <n_inter> <name>      snapshot the next pending units (backfill order) -> trial/<name>.units.json
  python trial.py cpu <config> <units> <tag> [sidecars] one CPU worker: base | ref64 | cpu64 | cpu32 | hybrid
  python trial.py gpu <units> <tag> <overlap 0|1>       open-loop sidecar service (filter + calibration on CPU, propagation on GPU)
  python trial.py monitor <tag>                         sweep iteration rate, memory, thermal, GPU utilisation, CPU by process class

configs  base    production evaluator (evalcore: JAX-CPU f32 decoder, original held-out, block filter, np64 open-loop)
         ref64   float64 reference: JAX-CPU f64 decoder, np64 open-loop on the unrounded float64 tensor (protocol filter f32)
         cpu64   de-duplicated (fused decode+filter, fast held-out) + np64 open-loop
         cpu32   de-duplicated + JAX-CPU f32 open-loop
         hybrid  de-duplicated; open-loop from the GPU service's sidecar, CPU f32 fallback when the sidecar is not there yet
"""
from __future__ import annotations
import json, os, subprocess, sys, threading, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
TR = HERE / "trial"; TR.mkdir(exist_ok=True)
FULLQ = ("S_TV_A", "nonself_similarity", "heldout_nll_bits", "purity", "recall", "clone_utilisation", "unmatched_mass", "interior_purity",
         "interior_recall", "interior_clones_used")
CONSQ = ("S_corrected", "clones_decoded", "cells_covered", "clones_per_cell", "duplicated_cells")


def jl(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def side_path(sd, prob, seed, arm, k, lab):
    return Path(sd) / prob / f"seed={seed}" / arm / f"step={k}.{lab}.json"


def write_atomic(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(obj)); tmp.replace(p)


def tasks_of(bd, ev, u):
    """Tensors of a unit that need full metrics / open-loop, exactly as backfill_desmooth.evaluate_unit decides."""
    prob, seed, arm, k, final = u; got = bd.reuse_smoothed(ev, prob, seed, arm, k)
    return dict(unsmoothed=(True, True), smoothed=(not ("canonical" in got and "heldout" in got), "openloop" not in got)), got


# ------------------------------------------------------------------------------------------------------------------ units
def make_units(n_final, n_inter, name):
    import backfill_desmooth as bd
    pend = bd.pending(); fin = [u for u in pend if u[3] == u[4]][:n_final]; inter = [u for u in pend if u[3] != u[4]][:n_inter]
    (TR / f"{name}.units.json").write_text(json.dumps(fin + inter)); print(len(fin), len(inter), fin[:1], inter[:1])


# ------------------------------------------------------------------------------------------------------------------ CPU worker
def cpu_worker(cfg, units_file, tag, sidecars=None):
    import pipeline as pl
    pl.init("cpu")
    import evalcore as ev, reconstruct as rc, backfill_desmooth as bd  # noqa: E401
    re_ = ev.re_; re_.BACKEND, re_.DEVICE = "jax", "cpu"
    re_.BATCH.update(model_batch=1, walk_batch=25, dtype="float64" if cfg == "ref64" else "float32")
    units = [tuple(u) for u in json.loads(Path(units_file).read_text())]; out = TR / f"{tag}.jsonl"; HZ = ev.HORIZONS
    groups, layouts, props = {}, {}, {}; stats = dict(sidecar_hits=0, fallbacks=0); t_start = time.perf_counter()
    for u in units:
        prob, seed, arm, k, final = u; tu = time.perf_counter(); lap = {}; tl = [time.perf_counter()]

        def mark(name):
            now = time.perf_counter(); lap[name] = lap.get(name, 0.) + now - tl[0]; tl[0] = now
        pd = ev.CAP / prob / f"seed={seed}"
        if pd not in groups:
            groups.clear(); pr = ev.Problem(pd); groups[pd] = (pr, rc.zero_count_mask(pr.P))
        pr, mask = groups[pd]; P = pr.P; full_walks = pr.n_train >= 10000
        lk = (int(P["level"]), np.asarray(P["clone_obs"]).tobytes(), pr.n_train >= 10000)
        if lk not in layouts:
            seqs = re_.indexed_walks(P, pr.walks)
            segs = seqs if full_walks else [(b.observations, b.actions) for x, a in seqs for b in re_.v5.iter_training_matched_batches(x, a, batch_size=pr.n_train)]
            layouts[lk] = (pl.FusedDecoder(np.bincount(P["clone_obs"]), pr.D0), segs)
        fd, segs = layouts[lk]
        T = np.load(pd / f"runs/{arm}/iteration={k}.npz")["T"]; R, rep = rc.reconstruct(T, mask); mark("load_reconstruct")
        need, got = tasks_of(bd, ev, u); res = dict(unit=list(u), config=cfg)
        for lab, X in (("unsmoothed", R), ("smoothed", T.astype(np.float64))):
            nf, no = need[lab]; r = dict(failures=[])
            if lab == "unsmoothed" and rep["failed"]:
                r["failures"].append("reconstruction failed"); res[lab] = r; continue
            if cfg == "base":
                if nf:
                    f, ff = pr.full(X, arm, k); r.update(f); r["failures"] += ff; [lap.__setitem__(q, lap.get(q, 0) + v) for q, v in f["_seconds"].items()]
                if no:
                    o, fo = pr.openloop(X); r.update(o); r["failures"] += fo; lap["openloop"] = lap.get("openloop", 0) + o["_openloop_seconds"]
                tl[0] = time.perf_counter(); res[lab] = r; continue
            filt = None
            try:
                if nf:
                    if cfg == "ref64":
                        pre = re_.decode_models([X], "full", P, pr.walks, pr.n_train)[0]
                    else:
                        pre, filt = fd.decode(X, segs, pr.D0 if full_walks else None)
                    mark("decode")
                    row, rec, dec = re_.canonical(X, arm, P, pr.walks, pr.gt, pr.source, k, pr.n_train, "full", pre=pre); mark("canonical_metrics")
                    r.update({q: row[q] for q in FULLQ})
                    h = pl.heldout_fast(re_, X, P, pr.walks, pr.gt, dec)["stats"]; mark("heldout")
                    r.update(heldout_similarity=h["heldout_similarity"]["mean"], heldout_nonself_similarity=h["heldout_nonself_similarity"]["mean"],
                             heldout_unmatched_mass=h["heldout_unmatched_mass"]["mean"])
                    c = re_.consolidation(X, P, pr.walks, pr.gt, dec); r.update({q: c[q] for q in CONSQ}); mark("consolidation")
                    r["failures"] += [f"full: non-finite {q}" for q, v in r.items() if isinstance(v, float) and not np.isfinite(v)]
            except Exception as e:
                r["failures"].append(f"full: {type(e).__name__}: {str(e)[:300]}")
            if no:
                sp = side_path(sidecars, prob, seed, arm, k, lab) if sidecars else None
                if cfg == "hybrid" and sp.exists():
                    s = json.loads(sp.read_text()); r.update(s["record"]); r["failures"] += s["failures"]; stats["sidecar_hits"] += 1; r["openloop_source"] = "sidecar"
                    mark("sidecar_read")
                else:
                    if cfg == "hybrid":
                        stats["fallbacks"] += 1; r["openloop_source"] = "cpu_fallback"
                    try:
                        d = dict(pr.D0, T32=np.asarray(X, np.float32))
                        if filt is None:
                            filt = pr.bf(d)
                        mark("filter")
                        Cw, B0 = pr.bf.to_dense(d, *filt); Dt = ev.fb.calibrate(Cw); mark("calibrate")
                        bad = int(sum((~np.isfinite(b)).any(1).sum() for b in B0)); badw = int(sum((~np.isfinite(b)).any() for b in B0))
                        if cfg in ("cpu64", "ref64"):
                            dd_ = dict(d, T32=X) if cfg == "ref64" else d                            # ref64 propagates the unrounded tensor
                            mean, per, nst, drift = pl.openloop_np64_mass(dd_, Dt, B0, ev.sb)
                        else:
                            if lk not in props:
                                props[lk] = pl.Propagator(ev.sb, pr.D0, len(P["clone_obs"]), Mo=1)
                            mean, per, nst, drift = props[lk].collect(props[lk].submit([d["T32"]], [Dt], [np.concatenate(B0).astype(np.float32)]))[0]
                        mark("propagate")
                        o, fo = pl.openloop_record(mean, per, nst, drift, bad, badw, HZ); r.update(o); r["failures"] += fo
                    except Exception as e:
                        r["failures"].append(f"open-loop: {type(e).__name__}: {str(e)[:300]}")
            res[lab] = r
        res.update(seconds=time.perf_counter() - tu, stages=lap, t_done=time.time(), elapsed=time.perf_counter() - t_start, **stats)
        write_atomic(TR / tag / prob / f"seed={seed}" / arm / f"step={k}.json", res); mark("io")
        res["stages"] = lap; jl(out, res); print(json.dumps(dict(unit=u, seconds=round(res["seconds"], 2), stages={q: round(v, 2) for q, v in lap.items()}, **stats)), flush=True)
    import resource; ru = resource.getrusage(resource.RUSAGE_SELF)
    jl(out, dict(summary=True, config=cfg, units=len(units), wall=time.perf_counter() - t_start, worker_cpu_s_total=ru.ru_utime + ru.ru_stime, **stats))


# ------------------------------------------------------------------------------------------------------------------ GPU service
def gpu_service(units_file, tag, overlap, Mo=8, Sc=16384):
    import pipeline as pl
    jax = pl.init("mps,cpu"); cpu = jax.devices("cpu")[0]; gpu = [d for d in jax.devices() if d.platform != "cpu"][0]
    import evalcore as ev, reconstruct as rc, backfill_desmooth as bd  # noqa: E401
    from concurrent.futures import ThreadPoolExecutor
    units = [tuple(u) for u in json.loads(Path(units_file).read_text())]; sd = TR / f"{tag}.sidecars"; log = TR / f"{tag}.jsonl"
    tasks = []
    for u in units:
        need, _ = tasks_of(bd, ev, u)
        tasks += [(u, lab) for lab in ("unsmoothed", "smoothed") if need[lab][1]]
    probs = {}

    def problem(prob, seed):
        pd = ev.CAP / prob / f"seed={seed}"
        if pd not in probs:
            with jax.default_device(cpu):
                pr = ev.Problem(pd)
            probs[pd] = (pr, rc.zero_count_mask(pr.P))
        return probs[pd]

    def key(t):
        pr, _ = problem(t[0][0], t[0][1]); return (int(pr.P["level"]), np.asarray(pr.P["clone_obs"]).tobytes())
    batches, cur = [], []
    for t in tasks:
        if cur and (len(cur) == Mo or key(cur[0]) != key(t)):
            batches.append(cur); cur = []
        cur.append(t)
    batches += [cur] if cur else []

    def prep(batch):                                   # CPU: load, reconstruct, protocol filter (JAX CPU), densify, calibrate
        t0 = time.perf_counter(); items = []
        with jax.default_device(cpu):
            for (u, lab) in batch:
                prob, seed, arm, k, _ = u; pr, mask = problem(prob, seed)
                T = np.load(ev.CAP / prob / f"seed={seed}/runs/{arm}/iteration={k}.npz")["T"]
                X = rc.reconstruct(T, mask)[0] if lab == "unsmoothed" else T.astype(np.float64)
                d = dict(pr.D0, T32=np.asarray(X, np.float32)); Cw, B0 = pr.bf.to_dense(d, *pr.bf(d)); Dt = ev.fb.calibrate(Cw)
                bad = int(sum((~np.isfinite(b)).any(1).sum() for b in B0)); badw = int(sum((~np.isfinite(b)).any() for b in B0))
                items.append(dict(u=u, lab=lab, T=d["T32"], Dt=Dt.astype(np.float32), B0=np.concatenate(B0).astype(np.float32), bad=bad, badw=badw, pr=pr))
        return items, time.perf_counter() - t0
    props = {}; ex = ThreadPoolExecutor(1); t_start = time.perf_counter(); wait_prep = busy = 0.; n_done = 0
    fut = ex.submit(prep, batches[0]) if batches else None
    for i, b in enumerate(batches):
        t0 = time.perf_counter(); items, tprep = fut.result(); wait_prep += time.perf_counter() - t0
        if overlap and i + 1 < len(batches):
            fut = ex.submit(prep, batches[i + 1])
        pr = items[0]["pr"]; kk = key(b[0])
        if kk not in props:
            props[kk] = pl.Propagator(ev.sb, pr.D0, len(pr.P["clone_obs"]), Mo=Mo, Sc=Sc, device=gpu)
        prop = props[kk]; t1 = time.perf_counter()
        acc, dr, kn = prop.submit([q["T"] for q in items], [q["Dt"] for q in items], [q["B0"] for q in items])
        Gh = np.asarray(acc, np.float64)[:kn]; Dr = np.asarray(dr, np.float64)[:kn]; tb = time.perf_counter() - t1; busy += tb
        if not overlap and i + 1 < len(batches):
            fut = ex.submit(prep, batches[i + 1])
        res = prop.collect((acc, dr, kn))
        for q, (mean, per, nst, drift) in zip(items, res):
            o, fo = pl.openloop_record(mean, per, nst, drift, q["bad"], q["badw"], ev.HORIZONS)
            write_atomic(side_path(sd, *q["u"][:4], q["lab"]), dict(record=o, failures=fo, unit=list(q["u"]), lab=q["lab"])); n_done += 1
        jl(log, dict(batch=i, n=len(items), prep_seconds=tprep, gpu_seconds=tb, t=time.perf_counter() - t_start, done=n_done))
    wall = time.perf_counter() - t_start
    jl(log, dict(summary=True, overlap=overlap, tensors=n_done, batches=len(batches), wall=wall, gpu_busy=busy, gpu_idle=wall - busy,
                 wait_for_prep=wait_prep, tensors_per_hour=3600 * n_done / wall))
    print("gpu service done", n_done, f"{wall:.1f}s busy {busy:.1f}s wait_prep {wait_prep:.1f}s", flush=True)


# ------------------------------------------------------------------------------------------------------------------ monitor
def monitor(tag):
    cap = HERE.parent.parent / "capacity_fp32"; out = TR / f"{tag}.monitor.jsonl"; last = {}

    def sh(c):
        return subprocess.run(c, shell=True, capture_output=True, text=True).stdout
    while not (TR / f"{tag}.stop").exists():
        now = time.time(); its = {}
        for f in cap.glob("*/seed=*/runs/*/latest.npz"):
            try:
                if now - f.stat().st_mtime < 300:
                    its[str(f.parent)] = int(np.load(f)["iteration"])
            except Exception:
                pass
        rate = sum(max(0, v - last[p][0]) / (now - last[p][1]) for p, v in its.items() if p in last and v >= last[p][0])
        for p, v in its.items():
            last[p] = (v, now)
        v = sh("vm_stat"); g = lambda k: int(next(l for l in v.splitlines() if l.startswith(k)).split(":")[1].strip(". "))  # noqa: E731
        ps = sh("ps -A -o %cpu=,command="); cls = dict(sweep=0., backfill=0., trial=0., other=0.)
        for line in ps.splitlines():
            try:
                c, cmd = float(line.split(None, 1)[0]), line.split(None, 1)[1]
            except Exception:
                continue
            cls["sweep" if "room_train" in cmd or "room_sweep" in cmd else "backfill" if "backfill_desmooth" in cmd else "trial" if "trial.py" in cmd else "other"] += c
        io = sh("ioreg -r -d 1 -c IOAccelerator"); gu = [int(x.split("=")[1]) for x in io.split() if x.startswith('"Device') and False]
        try:
            gu = int(io.split('"Device Utilization %"=')[1].split(",")[0].split("}")[0])
        except Exception:
            gu = None
        th = sh("pmset -g therm").strip().replace("\n", " | ")
        phase = (TR / "phase").read_text().strip() if (TR / "phase").exists() else ""
        jl(out, dict(t=now, phase=phase, sweep_iter_per_s=rate, active_runs=len(its), avail_gb=(g("Pages free") + g("Pages inactive")) * 16384 / 2**30,
                     cpu=cls, gpu_util=gu, therm=th))
        time.sleep(15)


# ------------------------------------------------------------------------------------------------------------------ daemon clients
def cpu_worker_gpu(cfg, units_file, tag, sock, window=8):
    """direct   : CPU fused decode + densify/calibrate, open-loop submitted to the daemon (overlapped with CPU metrics)
       resident : CPU reconstruct; decode + filter + calibration + open-loop on the daemon (window units in flight); CPU metrics"""
    import pipeline as pl, resource
    pl.init("cpu")
    import evalcore as ev, reconstruct as rc, backfill_desmooth as bd  # noqa: E401
    from multiprocessing.connection import Client
    re_ = ev.re_; re_.BACKEND, re_.DEVICE = "jax", "cpu"; re_.BATCH.update(model_batch=1, walk_batch=25, dtype="float32")
    units = [tuple(u) for u in json.loads(Path(units_file).read_text())]; out = TR / f"{tag}.jsonl"; HZ = ev.HORIZONS
    conn = Client(sock, family="AF_UNIX"); replies = {}; nid = [0]; groups, layouts = {}, {}
    io = dict(send_s=0., wait_s=0., busy=0, requests=0); t_start = time.perf_counter(); r0 = resource.getrusage(resource.RUSAGE_SELF)

    def send(msg):
        nid[0] += 1; msg["id"] = nid[0]; t0 = time.perf_counter(); conn.send(msg); io["send_s"] += time.perf_counter() - t0; io["requests"] += 1; return nid[0]

    def get(i):
        t0 = time.perf_counter()
        while i not in replies:
            r = conn.recv(); replies[r["id"]] = r
        io["wait_s"] += time.perf_counter() - t0; return replies.pop(i)

    def ctx(prob, seed):
        pd = ev.CAP / prob / f"seed={seed}"
        if pd not in groups:
            if len(groups) > 4:
                groups.clear()
            pr = ev.Problem(pd); groups[pd] = (pr, rc.zero_count_mask(pr.P))
        pr, mask = groups[pd]; P = pr.P; fw = pr.n_train >= 10000; lk = (int(P["level"]), np.asarray(P["clone_obs"]).tobytes(), fw)
        if lk not in layouts:
            seqs = re_.indexed_walks(P, pr.walks)
            segs = seqs if fw else [(b.observations, b.actions) for x, a in seqs for b in re_.v5.iter_training_matched_batches(x, a, batch_size=pr.n_train)]
            layouts[lk] = (pl.FusedDecoder(np.bincount(P["clone_obs"]), pr.D0), segs)
        return pr, mask, fw, layouts[lk]

    def metrics(r, pr, X, arm, k, pre, lap):
        try:
            t0 = time.perf_counter(); row, rec, dec = re_.canonical(X, arm, pr.P, pr.walks, pr.gt, pr.source, k, pr.n_train, "full", pre=pre)
            r.update({q: row[q] for q in FULLQ}); t1 = time.perf_counter()
            h = pl.heldout_fast(re_, X, pr.P, pr.walks, pr.gt, dec)["stats"]; t2 = time.perf_counter()
            r.update(heldout_similarity=h["heldout_similarity"]["mean"], heldout_nonself_similarity=h["heldout_nonself_similarity"]["mean"],
                     heldout_unmatched_mass=h["heldout_unmatched_mass"]["mean"])
            c = re_.consolidation(X, pr.P, pr.walks, pr.gt, dec); r.update({q: c[q] for q in CONSQ}); t3 = time.perf_counter()
            for q, v in (("canonical_metrics", t1 - t0), ("heldout", t2 - t1), ("consolidation", t3 - t2)):
                lap[q] = lap.get(q, 0) + v
            r["failures"] += [f"full: non-finite {q}" for q, v in r.items() if isinstance(v, float) and not np.isfinite(v)]
        except Exception as e:
            r["failures"].append(f"full: {type(e).__name__}: {str(e)[:300]}")

    def cpu64(pr, X, filt):
        d = dict(pr.D0, T32=np.asarray(X, np.float32)); filt = filt if filt is not None else pr.bf(d)
        Cw, B0 = pr.bf.to_dense(d, *filt); Dt = ev.fb.calibrate(Cw)
        bad = int(sum((~np.isfinite(b)).any(1).sum() for b in B0)); badw = int(sum((~np.isfinite(b)).any() for b in B0))
        return pl.openloop_record(*pl.openloop_np64_mass(d, Dt, B0, ev.sb), bad, badw, HZ)

    def start(u):
        """Claim-free trial: prepare a unit and submit its GPU requests. Returns the in-flight state."""
        prob, seed, arm, k, final = u; tu = time.perf_counter(); lap = {}
        pr, mask, fw, (fd, segs) = ctx(prob, seed)
        T = np.load(ev.CAP / prob / f"seed={seed}/runs/{arm}/iteration={k}.npz")["T"]; R, rep = rc.reconstruct(T, mask)
        need, got = tasks_of(bd, ev, u); st = dict(u=u, tu=tu, lap=lap, pr=pr, fw=fw, fd=fd, segs=segs, got=got, rep=rep, tens={})
        lap["load_reconstruct"] = time.perf_counter() - tu
        for lab, X in (("unsmoothed", R), ("smoothed", T.astype(np.float64))):
            nf, no = need[lab]
            if (lab == "unsmoothed" and rep["failed"]) or not (nf or no):
                continue
            ent = dict(X=X, nf=nf, no=no, req=None, pre=None, filt=None)
            if cfg == "resident":
                ent["req"] = send(dict(kind="full", prob=prob, seed=seed, T32=np.asarray(X, np.float32), want_pre=nf))
            st["tens"][lab] = ent
        return st

    def finish(st):
        u = st["u"]; prob, seed, arm, k, final = u; lap = st["lap"]; pr = st["pr"]; res = dict(unit=list(u), config=cfg)
        for lab, ent in st["tens"].items():
            r = dict(failures=[]); X = ent["X"]
            if cfg == "direct":
                t0 = time.perf_counter()
                if ent["nf"]:
                    ent["pre"], ent["filt"] = st["fd"].decode(X, st["segs"], pr.D0 if st["fw"] else None)
                lap["decode"] = lap.get("decode", 0) + time.perf_counter() - t0
                if ent["no"]:
                    t0 = time.perf_counter()
                    if ent["filt"] is not None:
                        d = dict(pr.D0, T32=np.asarray(X, np.float32)); Cw, B0 = pr.bf.to_dense(d, *ent["filt"]); Dt = ev.fb.calibrate(Cw)
                        bad = int(sum((~np.isfinite(b)).any(1).sum() for b in B0)); badw = int(sum((~np.isfinite(b)).any() for b in B0))
                        ent["req"] = send(dict(kind="ol", prob=prob, seed=seed, T32=d["T32"], Dt=Dt.astype(np.float32), B0=np.concatenate(B0).astype(np.float32), bad=bad, badw=badw))
                    else:                                                  # segmented group: the daemon runs the protocol filter
                        ent["req"] = send(dict(kind="full", prob=prob, seed=seed, T32=np.asarray(X, np.float32), want_pre=False))
                    lap["submit"] = lap.get("submit", 0) + time.perf_counter() - t0
                if ent["nf"]:
                    metrics(r, pr, X, arm, k, ent["pre"], lap)
            else:
                rep = get(ent["req"]); ent["rep"] = rep
                if ent["nf"] and not rep.get("busy") and "error" not in rep:
                    metrics(r, pr, X, arm, k, rep["pre"], lap)
                elif ent["nf"]:                                            # daemon busy / error: CPU decode
                    pre, ent["filt"] = st["fd"].decode(X, st["segs"], pr.D0 if st["fw"] else None); metrics(r, pr, X, arm, k, pre, lap)
            ent["r"] = r
        for lab, ent in st["tens"].items():
            r = ent["r"]
            if ent["no"]:
                rep = ent.get("rep") or (get(ent["req"]) if ent["req"] else dict(busy=True))
                if rep.get("busy") or "error" in rep:
                    io["busy"] += 1; t0 = time.perf_counter(); o, fo = cpu64(pr, ent["X"], ent["filt"]); o["openloop_source"] = "cpu64_fallback"
                    lap["fallback"] = lap.get("fallback", 0) + time.perf_counter() - t0
                else:
                    o, fo = rep["record"], rep["failures"]; o["openloop_source"] = "gpu32_direct"
                r.update(o); r["failures"] += fo
            res[lab] = r
        if st["rep"]["failed"]:
            res["unsmoothed"] = dict(failures=["reconstruction failed"])
        got = st["got"]
        if "smoothed" not in res or not st["tens"].get("smoothed", {}).get("nf", True):
            res.setdefault("smoothed", {})["reused"] = [q for q in ("canonical", "heldout", "openloop") if q in got]
        res.update(seconds=time.perf_counter() - st["tu"], stages=lap, t_done=time.time(), elapsed=time.perf_counter() - t_start)
        write_atomic(TR / tag / prob / f"seed={seed}" / arm / f"step={k}.json", res); jl(out, res)
        print(json.dumps(dict(unit=u, seconds=round(res["seconds"], 2), stages={q: round(v, 2) for q, v in lap.items()})), flush=True)

    inflight = []
    for u in units:
        inflight.append(start(u))
        while len(inflight) >= (window if cfg == "resident" else 1):
            finish(inflight.pop(0))
    while inflight:
        finish(inflight.pop(0))
    conn.send(dict(kind="bye")); r1 = resource.getrusage(resource.RUSAGE_SELF)
    jl(out, dict(summary=True, config=cfg, window=window, units=len(units), wall=time.perf_counter() - t_start,
                 worker_cpu_s=(r1.ru_utime + r1.ru_stime) - (r0.ru_utime + r0.ru_stime), **io))


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "units":
        make_units(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif m == "cpu":
        cpu_worker(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else None)
    elif m == "gpu":
        gpu_service(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif m == "client":
        cpu_worker_gpu(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]) if len(sys.argv) > 6 else 8)
    elif m == "monitor":
        monitor(sys.argv[2])
