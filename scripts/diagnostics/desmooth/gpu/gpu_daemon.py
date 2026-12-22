"""GPU evaluation daemon fed directly by CPU workers (no producer-side CPU preparation).

  python gpu_daemon.py <socket path> <log jsonl> [qmax] [model batch]

Requests (dict over multiprocessing.connection, one connection per worker; replies may arrive in any order):
  kind="ol"    {id, prob, seed, T32 [4,K,K] f32, Dt [n,K,W] f32, B0 [S,K] f32, bad, badw}  -> open-loop record (GPU float32 propagation)
  kind="full"  {id, prob, seed, T32, want_pre}  -> on the GPU: model-batched decode (WalkDecoder.full semantics) fused with the E8 block
               filter for full-walk groups (protocol block filter on the GPU otherwise), densify + calibrate on the host (tiny), then
               open-loop; returns pre [(states, nll)] per sequence (if want_pre) and the open-loop record
  kind="bye"   closes the connection
Bounded queue: a request arriving when qmax are waiting is answered {"busy": True} at once (the worker computes on the CPU instead).
"""
import json, os, queue, resource, sys, threading, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
import pipeline as pl  # noqa: E402
jax = pl.init("mps,cpu"); CPU = jax.devices("cpu")[0]; GPU = [d for d in jax.devices() if d.platform != "cpu"][0]; jnp = jax.numpy
import evalcore as ev  # noqa: E402
from multiprocessing.connection import Listener  # noqa: E402
SOCK, LOG = sys.argv[1], Path(sys.argv[2]); QMAX = int(sys.argv[3]) if len(sys.argv) > 3 else 32; MB = int(sys.argv[4]) if len(sys.argv) > 4 else 8
Q = queue.Queue(); STATS = dict(requests=0, busy=0, batches=0, gpu_s=0., host_s=0., recv_s=0., send_s=0.); T0 = time.perf_counter()


def log(**r):
    with open(LOG, "a") as f:
        f.write(json.dumps(dict(t=time.time(), **r)) + "\n")


class Group:
    """Everything shared by tensors of one (level, clone layout, segmentation): walks, decoder, filter, propagator."""

    def __init__(self, pd):
        with jax.default_device(CPU):
            self.pr = pr = ev.Problem(pd)
        P = pr.P; re_ = ev.re_; self.full_walks = pr.n_train >= 10000; nc = np.bincount(P["clone_obs"]).astype(np.int64)
        seqs = re_.indexed_walks(P, pr.walks)
        self.segs = seqs if self.full_walks else [(b.observations, b.actions) for x, a in seqs for b in re_.v5.iter_training_matched_batches(x, a, batch_size=pr.n_train)]
        fd = pl.FusedDecoder(nc, pr.D0, walk_batch=25); self.fd = fd
        self.full_m = jax.jit(jax.vmap(fd.full.__wrapped__ if hasattr(fd.full, "__wrapped__") else fd.full, in_axes=(0, None, None)))
        self.calib_m = jax.jit(jax.vmap(fd.calib, in_axes=(0, 0, None, None)))
        self.blocks_m = jax.jit(jax.vmap(fd.blocks))
        self.bf_run = jax.jit(jax.vmap(pr.bf.run, in_axes=(0, None, None, None, None)))
        self.prop = pl.Propagator(ev.sb, pr.D0, len(P["clone_obs"]), Mo=MB, Sc=16384, device=GPU)
        D0 = pr.D0; m = fd.m; self.D0 = D0
        x, inc = D0["x"], D0["inc"]
        self.fargs = tuple(jax.device_put(jnp.asarray(v, jnp.int32), GPU) for v in (((inc[:, 1:] * m + x[:, :-1]) * m + x[:, 1:]).T, x.T, D0["cells"].T, D0["o"]))

    def decode(self, Ts, want_decode=True):
        """Model-batched full decode (+ fused filter on full walks). -> pre per model, (F0, C, Kb) per model.
        want_decode=False on segmented groups: only the protocol block filter (no decode is needed for the filter there)."""
        fd, m = self.fd, self.fd.m; Mb = len(Ts); G = self.blocks_m(jax.device_put(jnp.asarray(np.stack(Ts)), GPU))
        pre = [[None] * len(self.segs) for _ in range(Mb)]; F0s, Cs, Ks = [[] for _ in range(Mb)], [[] for _ in range(Mb)], [[] for _ in range(Mb)]
        first = fd.ids[:, 0]
        for nlen in (sorted({len(x) for x, _ in self.segs}) if want_decode else []):
            same = [i for i, (x, _) in enumerate(self.segs) if len(x) == nlen]
            for k in range(0, len(same), fd.B):
                part = same[k:k + fd.B]; pad = part + [part[-1]] * (min(fd.B, len(same)) - len(part))
                x = np.stack([self.segs[i][0] for i in pad], 1); a = np.stack([self.segs[i][1] for i in pad], 1)
                st, c, f0, nxt = self.full_m(G, jax.device_put(jnp.asarray((a[1:] * m + x[:-1]) * m + x[1:], jnp.int32), GPU), jax.device_put(jnp.asarray(x, jnp.int32), GPU))
                if self.full_walks and want_decode:
                    C, keeps = self.calib_m(f0, nxt, jax.device_put(jnp.asarray(self.D0["cells"][pad].T, jnp.int32), GPU), jax.device_put(jnp.asarray(self.D0["o"][pad], jnp.int32), GPU))
                    f0h, Ch, Kh = np.asarray(f0), np.asarray(C), np.asarray(keeps)
                    for b in range(Mb):
                        F0s[b].append(f0h[b, :len(part)]); Cs[b].append(Ch[b, :len(part)]); Ks[b].append(Kh[b, :, :len(part)])
                st, c = np.asarray(st).astype(np.int64), np.asarray(c).astype(np.float64)
                for b in range(Mb):
                    for j, i in enumerate(part):
                        k0 = fd.valid[x[0, j]].sum(); ok = np.isfinite(c[b, :, j]).all() and (c[b, :, j] > 0).all()
                        pre[b][i] = (first[x[:, j]] + st[b, :, j], -np.log2(np.r_[k0 / fd.K, c[b, :, j]]) if ok else np.full(nlen, np.nan))
        if self.full_walks and want_decode:
            filt = [(np.concatenate(F0s[b]), np.concatenate(Cs[b]), np.concatenate(Ks[b], 1)) for b in range(Mb)]
        else:                                                              # protocol block filter on the GPU, all walks, batched over models
            F0, C, Kb = (np.asarray(v) for v in self.bf_run(G, *self.fargs))
            filt = [(F0[b], C[b], Kb[b]) for b in range(Mb)]
        return pre, filt


GROUPS = {}


def group(prob, seed):
    pd = ev.CAP / prob / f"seed={seed}"; P = np.load(pd / "problem.npz"); key = (int(P["level"]), np.asarray(P["clone_obs"]).tobytes(), len(P["a"]) >= 10000)
    if key not in GROUPS:
        GROUPS[key] = Group(pd)
    return key, GROUPS[key]


def process(batch):
    """batch: [(conn, lock, msg)] -> replies. Groups by layout; full requests decode first, then all open-loops of a group in one call."""
    by = {}
    for it in batch:
        k, g = group(it[2]["prob"], it[2]["seed"]); by.setdefault(k, (g, []))[1].append(it)
    for k, (g, items) in by.items():
        th = 0.; tg = 0.; ol_in = []
        for want in (True, False):
          fulls = [it for it in items if it[2]["kind"] == "full" and bool(it[2].get("want_pre", True)) == want]
          for i in range(0, len(fulls), MB):
            part = fulls[i:i + MB]; t0 = time.perf_counter(); pre, filt = g.decode([it[2]["T32"] for it in part], want); tg += time.perf_counter() - t0
            t0 = time.perf_counter()
            for it, p, fl in zip(part, pre, filt):
                d = dict(g.D0, T32=it[2]["T32"]); Cw, B0 = g.pr.bf.to_dense(d, *fl); Dt = ev.fb.calibrate(Cw)
                bad = int(sum((~np.isfinite(b)).any(1).sum() for b in B0)); badw = int(sum((~np.isfinite(b)).any() for b in B0))
                it[2]["_pre"] = p if want else None
                ol_in.append((it, Dt.astype(np.float32), np.concatenate(B0).astype(np.float32), bad, badw))
            th += time.perf_counter() - t0
        for it in items:
            if it[2]["kind"] == "ol":
                ol_in.append((it, it[2]["Dt"], it[2]["B0"], it[2]["bad"], it[2]["badw"]))
        for i in range(0, len(ol_in), MB):
            part = ol_in[i:i + MB]; t0 = time.perf_counter(); h = g.prop.submit([q[0][2]["T32"] for q in part], [q[1] for q in part], [q[2] for q in part])
            res = g.prop.collect(h); tg += time.perf_counter() - t0
            for (it, _, _, bad, badw), (mean, per, nst, drift) in zip(part, res):
                o, fo = pl.openloop_record(mean, per, nst, drift, bad, badw, ev.HORIZONS)
                reply = dict(id=it[2]["id"], record=o, failures=fo, pre=it[2].get("_pre"), daemon_batch=len(items))
                t0 = time.perf_counter()
                with it[1]:
                    it[0].send(reply)
                STATS["send_s"] += time.perf_counter() - t0
        STATS["gpu_s"] += tg; STATS["host_s"] += th; STATS["batches"] += 1


def gpu_loop():
    while True:
        it = Q.get()
        if it is None:
            return
        batch = [it]; deadline = time.perf_counter() + 0.05                # brief gather window to batch across workers
        while len(batch) < 2 * MB:
            try:
                batch.append(Q.get(timeout=max(0, deadline - time.perf_counter())))
            except queue.Empty:
                break
        if None in batch:
            batch = [b for b in batch if b is not None]; Q.put(None)
        try:
            process(batch)
        except Exception as e:
            for c, lk, msg in batch:
                with lk:
                    c.send(dict(id=msg["id"], error=f"{type(e).__name__}: {str(e)[:300]}"))
        ru = resource.getrusage(resource.RUSAGE_SELF)
        log(qsize=Q.qsize(), batch=len(batch), cpu_s=ru.ru_utime + ru.ru_stime, wall=time.perf_counter() - T0, rss_mb=ru.ru_maxrss / 2**20, **STATS)


def serve(conn):
    lk = threading.Lock()
    while True:
        try:
            t0 = time.perf_counter(); msg = conn.recv(); STATS["recv_s"] += time.perf_counter() - t0
        except (EOFError, OSError):
            return
        if msg.get("kind") == "bye":
            return
        STATS["requests"] += 1
        if Q.qsize() >= QMAX:
            STATS["busy"] += 1
            with lk:
                conn.send(dict(id=msg["id"], busy=True))
            continue
        Q.put((conn, lk, msg))


def main():
    if os.path.exists(SOCK):
        os.unlink(SOCK)
    lst = Listener(SOCK, family="AF_UNIX"); threading.Thread(target=gpu_loop, daemon=True).start()
    log(event="start", pid=os.getpid(), qmax=QMAX, model_batch=MB)
    stop = Path(SOCK + ".stop")
    lst._listener._socket.settimeout(1.0)
    while not stop.exists():
        try:
            c = lst.accept()
        except Exception:
            continue
        threading.Thread(target=serve, args=(c,), daemon=True).start()
    ru = resource.getrusage(resource.RUSAGE_SELF); log(event="exit", cpu_s=ru.ru_utime + ru.ru_stime, wall=time.perf_counter() - T0, **STATS)


if __name__ == "__main__":
    main()
