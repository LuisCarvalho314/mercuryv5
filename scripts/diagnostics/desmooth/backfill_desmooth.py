"""Backfill: unsmoothed (algebraically reconstructed) vs smoothed evaluation of every finished EM / SSL student checkpoint
of the capacity_fp32 sweep. Read-only on the sweep; tensors reconstructed on demand (nothing duplicated); no retraining.

  python backfill_desmooth.py bench [n]      time n units spread over rooms / allocations (default 8), write bench.json
  python backfill_desmooth.py drive          loop: evaluate pending units, rediscover every 30 min, stop when the sweep has
                                             exited and nothing is pending (one process, run it under nice)
  python backfill_desmooth.py report         paired tables / figures from the cache

Unit = (problem, seed, arm, step), arm in {nll, hlXXX}, step a retained non-initial checkpoint of a finished run.
Cache: results/<problem>/seed=<s>/<arm>/step=<k>.json (atomic; protocol-stamped; resumable).
Per unit
  unsmoothed  reconstruct.reconstruct(T) -> evalcore full (canonical + held-out + consolidation) + open-loop
  smoothed    the checkpoint T itself. Reused where the protocol matches: canonical row (eval/<arm>[/cross_decoder=full]/canonical.json,
              full decoder), held-out similarity (heldout_loo.json, full decoder, same step), open-loop (openloop_backfill cache,
              same PROTOCOL and step). Otherwise computed with the same code; when canonical is recomputed it is checked
              against the stored row (reuse_check).
Order: steps 20000, 5000, 1000, 2000, 10000, 500, 250, 100, 50; within a step rooms L23, N6, N7, R9x5.
"""
from __future__ import annotations
import json, os, re, resource, subprocess, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
RES = HERE / "results"; LOG = HERE / "backfill.log"; POLL = 1800
ORDER = (20000, 5000, 1000, 2000, 10000, 500, 250, 100, 50); ROOMS = ("L23", "N6", "N7", "R9x5")
PROTOCOL = dict(reconstruction="algebraic, float64, baseline from training-stream zero-count triples (reconstruct.py)",
                full="room_eval canonical + leave_one_walk_in + consolidation, shared full decoder, 100 walks x 10000, eval seed 10000",
                openloop="openloop_backfill PROTOCOL (E8 block filter, method C, exact 100-fold LOWO, stride 16, offset draw 0, horizons 0-64)",
                version=1)


# Full-decoder implementation (not part of PROTOCOL: same decoder semantics; validated against the CHMM reference on 12 tensors,
# every metric within 4e-8, identical recovery and failures - gpu/compare_backends.jsonl). Units cached before 2026-12-21 23:10 used chmm.
DECODER = dict(backend=os.environ.get("DESMOOTH_DECODER", "jax"), device="cpu", dtype="float32", model_batch=1, walk_batch=25)


# Evaluation pipeline (same metrics; validated in gpu/trial, gpu/equiv_pipeline.jsonl):
#   hybrid  de-duplicated evaluation (fused decode + filter, exact held-out) with open-loop from the paced GPU service's
#           sidecars (float32 propagation, <= 2e-5 from float64); CPU64 fallback when no sidecar is ready
#   cpu64   the same de-duplicated evaluation, open-loop always on the CPU in float64 (<= 3e-8 from the reference)
#   legacy  evalcore.Problem (units cached before 2026-12-22 01:40)
PIPELINE = os.environ.get("DESMOOTH_PIPELINE", "cpu64")  # GPU open-loop: evaluator.py (single persistent process)
SIDECARS = HERE / "sidecars"; CHECK_EVERY = 10; _LAYOUT = {}


def side_path(prob, seed, arm, k, lab):
    return SIDECARS / prob / f"seed={seed}" / arm / f"step={k}.{lab}.json"


def _full_fast(ev, pl, pr, fd, segs, X, arm, k, full_walks, stages):
    re_ = ev.re_; out, fails, filt = {}, [], None; t0 = time.perf_counter()
    try:
        pre, filt = fd.decode(X, segs, pr.D0 if full_walks else None); t1 = time.perf_counter()
        row, rec, dec = re_.canonical(X, arm, pr.P, pr.walks, pr.gt, pr.source, k, pr.n_train, "full", pre=pre); t2 = time.perf_counter()
        out.update({q: row[q] for q in ("S_TV_A", "nonself_similarity", "heldout_nll_bits", "purity", "recall", "clone_utilisation",
                                         "unmatched_mass", "interior_purity", "interior_recall", "interior_clones_used")})
        h = pl.heldout_fast(re_, X, pr.P, pr.walks, pr.gt, dec)["stats"]; t3 = time.perf_counter()
        out.update(heldout_similarity=h["heldout_similarity"]["mean"], heldout_nonself_similarity=h["heldout_nonself_similarity"]["mean"],
                   heldout_unmatched_mass=h["heldout_unmatched_mass"]["mean"])
        c = re_.consolidation(X, pr.P, pr.walks, pr.gt, dec); t4 = time.perf_counter()
        out.update({q: c[q] for q in ("S_corrected", "clones_decoded", "cells_covered", "clones_per_cell", "duplicated_cells")})
        out["_seconds"] = dict(decode=t1 - t0, canonical=t2 - t1, heldout=t3 - t2, consolidation=t4 - t3)
        for q, v in out["_seconds"].items():
            stages[q] = stages.get(q, 0) + v
        fails += [f"full: non-finite {q}" for q, v in out.items() if isinstance(v, float) and not np.isfinite(v)]
    except Exception as e:
        fails.append(f"full: {type(e).__name__}: {str(e)[:300]}")
    return out, fails, filt


def _cpu64_openloop(ev, pl, pr, X, filt):
    d = dict(pr.D0, T32=np.asarray(X, np.float32))
    if filt is None:
        filt = pr.bf(d)
    Cw, B0 = pr.bf.to_dense(d, *filt); Dt = ev.fb.calibrate(Cw)
    bad = int(sum((~np.isfinite(b)).any(1).sum() for b in B0)); badw = int(sum((~np.isfinite(b)).any() for b in B0))
    mean, per, nst, drift = pl.openloop_np64_mass(d, Dt, B0, ev.sb)
    return pl.openloop_record(mean, per, nst, drift, bad, badw, ev.HORIZONS)


def _openloop_fast(ev, pl, pr, X, filt, key, stages, n_check):
    t0 = time.perf_counter(); sp = side_path(*key); rec, fails = None, []
    try:
        if PIPELINE == "hybrid":
            inflight = sp.with_suffix(".inflight"); deadline = time.time() + 8
            while not sp.exists() and inflight.exists() and time.time() < deadline:
                time.sleep(0.2)
            if sp.exists():
                s = json.loads(sp.read_text()); rec, fails = dict(s["record"]), list(s["failures"]); rec["openloop_source"] = "gpu32_sidecar"
                if n_check[0] % CHECK_EVERY == 0:                                   # agreement sample against CPU64
                    r64, _ = _cpu64_openloop(ev, pl, pr, X, filt)
                    rec["openloop_check_vs_cpu64"] = {h: abs(rec["openloop"][h] - r64["openloop"][h]) for h in ev.HORIZONS}
                n_check[0] += 1
        if rec is None:
            rec, fails = _cpu64_openloop(ev, pl, pr, X, filt); rec["openloop_source"] = "cpu64"
    except Exception as e:
        rec = rec or {}; fails = [f"open-loop: {type(e).__name__}: {str(e)[:300]}"]
    rec["_openloop_seconds"] = time.perf_counter() - t0; stages["openloop"] = stages.get("openloop", 0) + rec["_openloop_seconds"]
    return rec, fails


def evaluate_unit_fast(ev, rc, cache, u, n_check=[0]):
    import pipeline as pl
    prob, seed, arm, k, final = u; t0 = time.perf_counter(); pd = ev.CAP / prob / f"seed={seed}"; re_ = ev.re_
    if pd not in cache:
        cache.clear(); pr = ev.Problem(pd); cache[pd] = (pr, rc.zero_count_mask(pr.P))
    pr, mask = cache[pd]; P = pr.P; full_walks = pr.n_train >= 10000
    lk = (int(P["level"]), np.asarray(P["clone_obs"]).tobytes(), full_walks)
    if lk not in _LAYOUT:
        seqs = re_.indexed_walks(P, pr.walks)
        segs = seqs if full_walks else [(b.observations, b.actions) for x, a in seqs for b in re_.v5.iter_training_matched_batches(x, a, batch_size=pr.n_train)]
        _LAYOUT[lk] = (pl.FusedDecoder(np.bincount(P["clone_obs"]), pr.D0), segs)
    fd, segs = _LAYOUT[lk]; stages = {}
    T = np.load(pd / f"runs/{arm}/iteration={k}.npz")["T"]; R, rep = rc.reconstruct(T, mask)
    out = dict(problem=prob, room=prob.split("_")[0], allocation=(prob.split("_")[1] if prob.count("_") == 2 else "GT"),
               transitions=int(prob.rsplit("_n", 1)[1]), seed=seed, arm=arm, rule="EM" if arm == "nll" else "SSL",
               half_life=None if arm == "nll" else int(arm[2:]), step=k, final_step=final, protocol=PROTOCOL, reconstruction=rep,
               decoder=dict(DECODER), pipeline=dict(name=PIPELINE, held_out="bincount co-occurrence, cached level constants (identical)",
                                                    filter="fused with the decoder forward pass on full walks (<= 7e-10 on open-loop)"))
    un = dict(failures=[])
    if rep["failed"]:
        un["failures"].append("reconstruction: " + json.dumps({q: rep[q] for q in ("genuine_negatives", "unidentifiable_rows", "zero_count_rows", "baseline_spread_ulp")}))
    else:
        f, ff, filt = _full_fast(ev, pl, pr, fd, segs, R, arm, k, full_walks, stages); un.update(f); un["failures"] += ff
        o, fo = _openloop_fast(ev, pl, pr, R, filt, (prob, seed, arm, k, "unsmoothed"), stages, n_check); un.update(o); un["failures"] += fo
    out["unsmoothed"] = un
    sm = dict(failures=[], reused=[]); got = reuse_smoothed(ev, prob, seed, arm, k); T64 = T.astype(np.float64); filt = None
    if "canonical" in got and "heldout" in got:
        sm.update({q: got["canonical"][q] for q in ("S_TV_A", "nonself_similarity", "heldout_nll_bits", "purity", "recall", "clone_utilisation",
                                                     "unmatched_mass", "interior_purity", "interior_recall", "interior_clones_used")})
        sm.update(heldout_similarity=got["heldout"]["heldout_similarity"]["mean"], heldout_nonself_similarity=got["heldout"]["heldout_nonself_similarity"]["mean"],
                  heldout_unmatched_mass=got["heldout"]["heldout_unmatched_mass"]["mean"]); sm["reused"] += ["canonical", "heldout"]
    else:
        f, ff, filt = _full_fast(ev, pl, pr, fd, segs, T64, arm, k, full_walks, stages); sm.update(f); sm["failures"] += ff
        if "canonical" in got:
            sm["reuse_check"] = {q: abs(f[q] - got["canonical"][q]) for q in ("heldout_nll_bits", "interior_purity", "S_TV_A") if q in f}
    if "openloop" in got:
        sm.update(openloop=got["openloop"], openloop_fold_sd=got["openloop_fold_sd"]); sm["reused"].append("openloop")
    else:
        o, fo = _openloop_fast(ev, pl, pr, T64, filt, (prob, seed, arm, k, "smoothed"), stages, n_check); sm.update(o); sm["failures"] += fo
    out["smoothed"] = sm; out["seconds"] = time.perf_counter() - t0; out["stages"] = stages
    f = cache_file(prob, seed, arm, k); f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1)); tmp.replace(f)
    for lab in ("unsmoothed", "smoothed"):                                          # consumed sidecars
        side_path(prob, seed, arm, k, lab).unlink(missing_ok=True)
    return out


def use_decoder(ev):
    if DECODER["backend"] == "jax":
        ev.re_.BACKEND, ev.re_.DEVICE = "jax", "cpu"; ev.re_.BATCH.update(model_batch=1, walk_batch=25, dtype="float32")


def log(*a):
    with open(LOG, "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(map(str, a)) + "\n")


def inventory():
    import evalcore as ev
    units = []
    for d in sorted(ev.CAP.glob("*_n*/seed=*/runs/*")):
        arm = d.name; prob, seed = d.parents[1].parent.name, int(d.parents[1].name.split("=")[1])
        if not re.fullmatch(r"nll|hl\d+", arm) or not (d / "done.json").exists():
            continue
        final = int(json.loads((d / "done.json").read_text())["iterations"])
        if not (d / f"iteration={final}.npz").exists():
            continue
        for f in d.glob("iteration=*.npz"):
            k = int(f.stem.split("=")[1])
            if k > 0:
                units.append((prob, seed, arm, k, final))
    room = lambda p: p.split("_")[0]  # noqa: E731
    units.sort(key=lambda u: (ORDER.index(u[3]) if u[3] in ORDER else len(ORDER), ROOMS.index(room(u[0])) if room(u[0]) in ROOMS else 9, u[0], u[1], u[2]))
    return units


def cache_file(prob, seed, arm, k):
    return RES / prob / f"seed={seed}" / arm / f"step={k}.json"


def pending():
    out = []
    for u in inventory():
        f = cache_file(*u[:4])
        if not f.exists() or json.loads(f.read_text()).get("protocol") != PROTOCOL:
            out.append(u)
    return out


def reuse_smoothed(ev, prob, seed, arm, k):
    """Existing smoothed results whose protocol matches ours (full decoder; same step; same open-loop protocol)."""
    base = ev.CAP / prob / f"seed={seed}" / "eval" / arm; base = base if arm == "nll" else base / "cross_decoder=full"
    got = {}
    f = base / "canonical.json"
    if f.exists():
        d = json.loads(f.read_text())
        if d.get("decoder") == "full":
            row = next((r for r in d["rows"] if r["step"] == k), None)
            if row is not None:
                got["canonical"] = row
    f = base / "heldout_loo.json"
    if f.exists():
        d = json.loads(f.read_text())
        if d.get("decoder") == "full" and d.get("step") == k:
            got["heldout"] = d["stats"]
    import backfill as bk
    f = bk.cache_file(prob, seed, arm)
    if f.exists():
        d = json.loads(f.read_text())
        if d.get("protocol") == bk.PROTOCOL and bk.PROTOCOL["iteration"] == k:
            got["openloop"] = d["openloop"]; got["openloop_fold_sd"] = d.get("openloop_fold_sd")
    return got


def evaluate_unit(ev, rc, cache, u):
    prob, seed, arm, k, final = u; t0 = time.perf_counter()
    pd = ev.CAP / prob / f"seed={seed}"
    if pd not in cache:
        cache.clear(); pr = ev.Problem(pd); cache[pd] = (pr, rc.zero_count_mask(pr.P))
    pr, mask = cache[pd]
    T = np.load(pd / f"runs/{arm}/iteration={k}.npz")["T"]; R, rep = rc.reconstruct(T, mask)
    out = dict(problem=prob, room=prob.split("_")[0], allocation=(prob.split("_")[1] if prob.count("_") == 2 else "GT"),
               transitions=int(prob.rsplit("_n", 1)[1]), seed=seed, arm=arm, rule="EM" if arm == "nll" else "SSL",
               half_life=None if arm == "nll" else int(arm[2:]), step=k, final_step=final, protocol=PROTOCOL, reconstruction=rep,
               decoder=dict(DECODER) if DECODER["backend"] == "jax" else dict(backend="chmm"))
    un = dict(failures=[])
    if rep["failed"]:
        un["failures"].append("reconstruction: " + json.dumps({q: rep[q] for q in ("genuine_negatives", "unidentifiable_rows", "zero_count_rows", "baseline_spread_ulp")}))
    else:
        f, ff = pr.full(R, arm, k); o, fo = pr.openloop(R); un.update(f, **o); un["failures"] += ff + fo
    out["unsmoothed"] = un
    sm = dict(failures=[], reused=[]); got = reuse_smoothed(ev, prob, seed, arm, k); T64 = T.astype(np.float64)
    if "canonical" in got and "heldout" in got:
        sm.update({q: got["canonical"][q] for q in ("S_TV_A", "nonself_similarity", "heldout_nll_bits", "purity", "recall", "clone_utilisation",
                                                     "unmatched_mass", "interior_purity", "interior_recall", "interior_clones_used")})
        sm.update(heldout_similarity=got["heldout"]["heldout_similarity"]["mean"], heldout_nonself_similarity=got["heldout"]["heldout_nonself_similarity"]["mean"],
                  heldout_unmatched_mass=got["heldout"]["heldout_unmatched_mass"]["mean"]); sm["reused"] += ["canonical", "heldout"]
    else:
        f, ff = pr.full(T64, arm, k); sm.update(f); sm["failures"] += ff
        if "canonical" in got:
            sm["reuse_check"] = {q: abs(f[q] - got["canonical"][q]) for q in ("heldout_nll_bits", "interior_purity", "S_TV_A") if q in f}
    if "openloop" in got:
        sm.update(openloop=got["openloop"], openloop_fold_sd=got["openloop_fold_sd"]); sm["reused"].append("openloop")
    else:
        o, fo = pr.openloop(T64); sm.update(o); sm["failures"] += fo
    out["smoothed"] = sm; out["seconds"] = time.perf_counter() - t0
    f = cache_file(prob, seed, arm, k); f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1)); tmp.replace(f)
    return out


def claim(u):
    """Per-unit lock (O_EXCL lock file holding the pid); stale locks of dead pids are reclaimed. True if this process owns the unit."""
    f = cache_file(*u[:4]); lk = f.with_suffix(".lock"); f.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd)
            if f.exists() and json.loads(f.read_text()).get("protocol") == PROTOCOL:    # finished by another worker meanwhile
                lk.unlink(missing_ok=True); return False
            return True
        except FileExistsError:
            try:
                pid = int(lk.read_text() or 0)
                if pid <= 0 and time.time() - lk.stat().st_mtime > 60:              # empty lock (writer died before writing its pid)
                    raise ProcessLookupError
                if pid > 0:
                    os.kill(pid, 0)
                return False                                                       # owner alive (or a lock just being written)
            except (ProcessLookupError, ValueError):
                lk.unlink(missing_ok=True)                                         # stale: owner gone
            except PermissionError:
                return False
    return False


def release(u):
    cache_file(*u[:4]).with_suffix(".lock").unlink(missing_ok=True)


def desired_workers():
    f = HERE / "desired_workers"
    try:
        return int(f.read_text())
    except (FileNotFoundError, ValueError):
        return 1


def worker(idx):
    """Supervised worker idx (0-based): claims pending units; exits when idx >= the supervisor's desired count or nothing is claimable."""
    if PIPELINE != "legacy":
        sys.path.insert(0, str(HERE / "gpu")); import pipeline as pl; pl.init("cpu")  # noqa: E401,E702
    import evalcore as ev, reconstruct as rc  # noqa: E401
    use_decoder(ev)
    cache = {}; log(f"worker {idx} start pid {os.getpid()} decoder {DECODER} pipeline {PIPELINE}"); n = 0; t0 = time.perf_counter()
    while True:
        todo = pending(); took = False
        for u in todo:
            if idx >= desired_workers():
                log(f"worker {idx} exit: desired {desired_workers()}"); return
            if not claim(u):
                continue
            took = True
            try:
                o = (evaluate_unit if PIPELINE == "legacy" else evaluate_unit_fast)(ev, rc, cache, u); n += 1
                src = ",".join(o[l].get("openloop_source", "-") for l in ("unsmoothed", "smoothed"))
                log(f"w{idx}", *u[:4], f"{o['seconds']:.1f}s", "fail_un", len(o["unsmoothed"]["failures"]), "fail_sm", len(o["smoothed"]["failures"]), "ol", src,
                    "reused", ",".join(o["smoothed"]["reused"]) or "-", f"rate {n / (time.perf_counter() - t0) * 3600:.0f}/h",
                    f"peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.0f}MB")
            except Exception as e:
                log(f"w{idx}", "ERROR", *u[:4], type(e).__name__, str(e)[:300])
            finally:
                release(u)
        if not took:
            log(f"worker {idx} exit: nothing claimable"); return


def sweep_alive():
    return subprocess.run(["pgrep", "-f", "room_sweep.py --schedule"], capture_output=True).returncode == 0


def work(units, limit=None, tag=""):
    import evalcore as ev, reconstruct as rc  # noqa: E401
    cache = {}; done = 0; t_start = time.perf_counter()
    for u in units[:limit]:
        try:
            o = evaluate_unit(ev, rc, cache, u); done += 1
            log(tag, *u[:4], f"{o['seconds']:.1f}s", "fail_un", len(o["unsmoothed"]["failures"]), "fail_sm", len(o["smoothed"]["failures"]),
                "reused", ",".join(o["smoothed"]["reused"]) or "-", f"rate {done / (time.perf_counter() - t_start) * 3600:.0f}/h",
                f"peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.0f}MB")
        except Exception as e:  # recorded, not swallowed silently: the unit stays pending and is retried on the next pass
            log(tag, "ERROR", *u[:4], type(e).__name__, str(e)[:300])
    return done


def drive():
    log("drive start")
    while True:
        todo = pending(); log("pending", len(todo))
        if todo:
            work(todo, tag="unit")
            continue
        if not sweep_alive():
            log("sweep finished and nothing pending: exit"); return
        log(f"waiting {POLL} s for new checkpoints"); time.sleep(POLL)


def bench(n):
    """n units spread across rooms and allocations, at final and intermediate steps; written to bench_results/ (not the cache)."""
    global RES
    RES = HERE / "bench_results"; units = inventory(); pick, seen = [], set()
    for u in units:
        key = (u[0].split("_")[0], "GT2" in u[0], u[2] == "nll", u[3] == u[4])
        if key not in seen and u[1] in (3, 4):
            seen.add(key); pick.append(u)
    pick = pick[:n]; t0 = time.perf_counter(); work(pick, tag="bench"); wall = time.perf_counter() - t0
    rows = [json.loads(cache_file(*u[:4]).read_text()) for u in pick if cache_file(*u[:4]).exists()]
    allu = inventory(); left = len(pending()) if (HERE / "results").exists() else len(allu)
    per = wall / max(len(rows), 1); fin = [r["seconds"] for r in rows if r["step"] == r["final_step"]]; mid = [r["seconds"] for r in rows if r["step"] != r["final_step"]]
    est = dict(units_total=len(allu), units_pending=left, sampled=len(rows), wall_seconds=wall, mean_seconds_per_unit=per,
               mean_seconds_final=float(np.mean(fin)) if fin else None, mean_seconds_intermediate=float(np.mean(mid)) if mid else None,
               finals=sum(u[3] == u[4] for u in allu))
    m_f = est["mean_seconds_final"] or per; m_i = est["mean_seconds_intermediate"] or per
    est["estimate_hours_finals"] = est["finals"] * m_f / 3600; est["estimate_hours_all"] = (est["finals"] * m_f + (len(allu) - est["finals"]) * m_i) / 3600
    est["per_unit"] = [dict(problem=r["problem"], seed=r["seed"], arm=r["arm"], step=r["step"], seconds=r["seconds"], reused=r["smoothed"]["reused"],
                            failures_un=r["unsmoothed"]["failures"], failures_sm=r["smoothed"]["failures"], recon_failed=r["reconstruction"]["failed"],
                            reuse_check=r["smoothed"].get("reuse_check")) for r in rows]
    (HERE / "bench.json").write_text(json.dumps(est, indent=1)); print(json.dumps({q: v for q, v in est.items() if q != "per_unit"}, indent=1))


if __name__ == "__main__":
    {"drive": drive, "worker": lambda: worker(int(sys.argv[2])), "bench": lambda: bench(int(sys.argv[2]) if len(sys.argv) > 2 else 8)}[sys.argv[1]]()
