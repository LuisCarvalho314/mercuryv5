"""Production open-loop sidecar service for the desmoothing backfill, paced to CPU-worker demand.

Follows the workers' pending order; keeps at most AHEAD prepared-but-unconsumed tensors (sidecars + in-flight); prepares batch n+1
(load, reconstruct, protocol block filter on the CPU, densify, calibrate) on a CPU thread while the GPU propagates batch n
(model batch 8, start chunks 16384, float32). Workers consume and delete sidecars; without a sidecar they compute CPU64 themselves.
Stop: touch desmooth/gpu_service.stop. Log: desmooth/gpu_service.log.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; DS = HERE.parent; sys.path[:0] = [str(HERE), str(DS)]
import pipeline as pl  # noqa: E402
jax = pl.init("mps,cpu"); CPU = jax.devices("cpu")[0]; GPU = [d for d in jax.devices() if d.platform != "cpu"][0]
import evalcore as ev, reconstruct as rc, backfill_desmooth as bd  # noqa: E401,E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
AHEAD, MO, SC = int(os.environ.get("GPU_AHEAD", 16)), 8, 16384; LOG = DS / "gpu_service.log"; STOP = DS / "gpu_service.stop"


def log(**r):
    with open(LOG, "a") as f:
        f.write(json.dumps(dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), **r)) + "\n")


probs, props, needs = {}, {}, {}


def problem(prob, seed):
    pd = ev.CAP / prob / f"seed={seed}"
    if pd not in probs:
        if len(probs) > 24:
            probs.clear()
        with jax.default_device(CPU):
            pr = ev.Problem(pd)
        probs[pd] = (pr, rc.zero_count_mask(pr.P))
    return probs[pd]


def gkey(u):
    pr, _ = problem(u[0], u[1]); return (int(pr.P["level"]), np.asarray(pr.P["clone_obs"]).tobytes())


def need(u):
    if u not in needs:
        got = bd.reuse_smoothed(ev, *u[:4]); needs[u] = ["unsmoothed"] + ([] if "openloop" in got else ["smoothed"])
    return needs[u]


def outstanding():
    return sum(1 for _ in bd.SIDECARS.rglob("*.json")) + sum(1 for _ in bd.SIDECARS.rglob("*.inflight"))


def cleanup():
    for f in bd.SIDECARS.rglob("*.json"):
        prob, seed, arm = f.parts[-4], int(f.parts[-3].split("=")[1]), f.parts[-2]; k = int(f.name.split(".")[0].split("=")[1])
        if bd.cache_file(prob, seed, arm, k).exists():
            f.unlink(missing_ok=True)


def select(pending, budget, busy):
    """Next tensors in worker order that have no sidecar, are not in flight, and share the first one's clone layout."""
    out, key = [], None
    for u in pending:
        if len(out) >= min(MO, budget):
            break
        if bd.cache_file(*u[:4]).exists():
            continue
        for lab in need(u):
            sp = bd.side_path(*u[:4], lab)
            if sp.exists() or sp.with_suffix(".inflight").exists() or (u, lab) in busy:
                continue
            k = gkey(u)
            if key is None:
                key = k
            if k != key or len(out) >= min(MO, budget):
                break
            out.append((u, lab))
    return out


def prep(batch):
    t0 = time.perf_counter(); items = []
    with jax.default_device(CPU):
        for (u, lab) in batch:
            prob, seed, arm, k, _ = u; pr, mask = problem(prob, seed)
            T = np.load(ev.CAP / prob / f"seed={seed}/runs/{arm}/iteration={k}.npz")["T"]
            if lab == "unsmoothed":
                X, rep = rc.reconstruct(T, mask)
                if rep["failed"]:
                    continue
            else:
                X = T.astype(np.float64)
            d = dict(pr.D0, T32=np.asarray(X, np.float32)); Cw, B0 = pr.bf.to_dense(d, *pr.bf(d)); Dt = ev.fb.calibrate(Cw)
            bad = int(sum((~np.isfinite(b)).any(1).sum() for b in B0)); badw = int(sum((~np.isfinite(b)).any() for b in B0))
            items.append(dict(u=u, lab=lab, T=d["T32"], Dt=Dt.astype(np.float32), B0=np.concatenate(B0).astype(np.float32), bad=bad, badw=badw, pr=pr))
    return items, time.perf_counter() - t0


def run(items):
    pr = items[0]["pr"]; key = (int(pr.P["level"]), np.asarray(pr.P["clone_obs"]).tobytes())
    if key not in props:
        props[key] = pl.Propagator(ev.sb, pr.D0, len(pr.P["clone_obs"]), Mo=MO, Sc=SC, device=GPU)
    prop = props[key]; t0 = time.perf_counter(); h = prop.submit([q["T"] for q in items], [q["Dt"] for q in items], [q["B0"] for q in items])
    np.asarray(h[0]); tg = time.perf_counter() - t0
    for q, (mean, per, nst, drift) in zip(items, prop.collect(h)):
        o, fo = pl.openloop_record(mean, per, nst, drift, q["bad"], q["badw"], ev.HORIZONS)
        sp = bd.side_path(*q["u"][:4], q["lab"]); sp.parent.mkdir(parents=True, exist_ok=True); tmp = sp.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(record=o, failures=fo, unit=list(q["u"]), lab=q["lab"], propagation="gpu32"))); tmp.replace(sp)
    return tg


def main():
    bd.SIDECARS.mkdir(exist_ok=True)
    for f in bd.SIDECARS.rglob("*.inflight"):
        f.unlink(missing_ok=True)
    log(event="start", pid=os.getpid(), ahead=AHEAD, model_batch=MO, start_chunk=SC)
    ex = ThreadPoolExecutor(1); pending, t_pend = [], 0.; fut = None; cur = []; n = 0; busy_gpu = 0.; t_start = time.perf_counter(); last_log = 0.
    while not STOP.exists():
        if time.time() - t_pend > 30:
            pending = [tuple(u) for u in bd.pending()]; t_pend = time.time(); cleanup()
            if not pending and not bd.sweep_alive():
                break
        if fut is None:                                                    # nothing being prepared: select within the pacing budget
            budget = AHEAD - outstanding()
            cur = select(pending, budget, set()) if budget > 0 else []
            if not cur:
                time.sleep(1.0 if budget <= 0 else 5.0); continue
            for u, lab in cur:
                bd.side_path(*u[:4], lab).with_suffix(".inflight").parent.mkdir(parents=True, exist_ok=True)
                bd.side_path(*u[:4], lab).with_suffix(".inflight").touch()
            fut = ex.submit(prep, cur)
        items, tprep = fut.result(); done_batch = cur; fut = None
        budget = AHEAD - outstanding()                                     # overlap: prepare the next batch while the GPU runs
        nxt = select(pending, budget, set(done_batch)) if budget > 0 else []
        if nxt:
            for u, lab in nxt:
                bd.side_path(*u[:4], lab).parent.mkdir(parents=True, exist_ok=True); bd.side_path(*u[:4], lab).with_suffix(".inflight").touch()
            fut = ex.submit(prep, nxt); cur = nxt
        tg = run(items) if items else 0.; busy_gpu += tg; n += len(items)
        for u, lab in done_batch:
            bd.side_path(*u[:4], lab).with_suffix(".inflight").unlink(missing_ok=True)
        if time.time() - last_log > 60:
            wall = time.perf_counter() - t_start
            log(tensors=n, per_hour=3600 * n / wall, gpu_busy_frac=busy_gpu / wall, last_prep_s=tprep, last_gpu_s=tg, outstanding=outstanding()); last_log = time.time()
    log(event="exit", tensors=n, stop=STOP.exists())


if __name__ == "__main__":
    main()
