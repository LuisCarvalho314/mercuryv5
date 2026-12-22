"""CSCG results dashboard: read-only, loopback-only, standard library only.

Watches <repo>/results/*/ for the CUDA pilot / expanded sweep (problems/, sweep/, bench/) and serves aggregates plus a static page.
  * results are never written: parsed values go to a private SQLite cache (--cache), keyed by file mtime and size, so a restart or a
    scan of a 65,000-run sweep reads only files that changed;
  * a background thread rescans continuously (idle at least ten times as long as the scan took), so new results appear without a restart;
  * the pre-existing dashboard is served unmodified from --existing at /existing/ (dropping files there needs no restart either).
Evaluation sources, never mixed in one response:
  strict   eval_strict/<arm>/metrics.json  unsmoothed tensors, 100 walks x 10,000 transitions, full smoothing + causal filter (default)
  legacy   eval/<arm>/**/canonical.json    pseudocount-smoothed tensors, CPU evaluator, full smoothing + lag-1 decoder

python3 dashboard/server.py --repo ~/mercury/mercuryv5 --port 8787
"""
from __future__ import annotations

import argparse
import collections
import gzip
import itertools
import json
import mimetypes
import os
import re
import shutil
import sqlite3
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

HERE = Path(__file__).resolve().parent
SCHEMA = 3
HORIZONS = (0, 1, 2, 4, 8, 16, 32, 64)
BASE = ("S_TV_A", "nonself_similarity", "macro_similarity", "heldout_nll_bits", "purity", "recall", "clone_utilisation", "state_coverage", "unmatched_mass")
METRICS = [f"{b}_{d}" for b in BASE for d in ("full", "causal")] + ["loo_hard_full", "loo_hard_causal", "loo_soft_full", "loo_soft_causal"] \
    + [f"ol{h}" for h in HORIZONS] + [f"olh{h}" for h in HORIZONS] + [f"fp{h}" for h in HORIZONS] + ["fb_rows", "fb_filter", "fb_smooth"]
ARMS = ("nll", "imm", "hl0.5", "hl001", "hl002", "hl003", "hl005", "hl010", "hl020")
PROBLEM = re.compile(r"^(?P<env>[^_]+)_(?P<alloc>.+)_n(?P<n>\d+)$"); SEEDS = re.compile(r"^walk=(\d+)_init=(\d+)$")
LIVE_S = 45                                            # a status / log file younger than this belongs to a running process


def read_json(f):
    return json.loads(Path(f).read_text())


def jsonl(f):
    out = []
    try:
        for l in Path(f).read_text().splitlines():
            if l.startswith("{"):
                try:
                    out.append(json.loads(l))
                except ValueError:                       # line still being written
                    pass
    except OSError:
        pass
    return out


def age(f):
    try:
        return time.time() - os.stat(f).st_mtime
    except OSError:
        return float("inf")


def parse_strict(path):
    """-> ({step: (valid, {metric: value})}, coverage or None)"""
    d = read_json(path); out = {}
    for r in d["rows"]:
        v = {}
        if r.get("valid"):
            cf = r["canonical_filtering"]
            for b in BASE:
                v[b + "_full"], v[b + "_causal"] = r.get(b), cf.get(b)
            v.update(loo_hard_full=r.get("heldout_similarity"), loo_hard_causal=r.get("heldout_filtering_hard_similarity"),
                     loo_soft_full=r.get("heldout_smoothing_soft_similarity"), loo_soft_causal=r.get("heldout_filtering_soft_similarity"),
                     fb_filter=r.get("fallback_mass_filter"), fb_smooth=r.get("fallback_mass_smoothing"))
            for p, k in (("ol", "openloop"), ("olh", "openloop_hard"), ("fp", "openloop_fallback_passes")):
                for h in HORIZONS:
                    v[f"{p}{h}"] = (r.get(k) or {}).get(str(h))
        v["fb_rows"] = r.get("fallback_rows")
        out[r["step"]] = (bool(r.get("valid")), v)
    for r in d.get("unresolved", ()):
        out[r["step"]] = (False, {})
    return out, d.get("coverage")


def parse_legacy(paths):
    out = {}
    for f in paths:
        d = read_json(f); dec = {"full": "full", "lag1": "causal"}.get(d.get("decoder"))
        for r in d["rows"] if dec else ():
            v = out.setdefault(r["step"], (True, {}))[1]
            for b in BASE:
                v[f"{b}_{dec}"] = r.get(b)
    return out, None


class Store:
    def __init__(self, repo, cache):
        self.repo, self.cache = Path(repo).resolve(), Path(cache); self.cache.parent.mkdir(parents=True, exist_ok=True)
        self.version, self.scanned, self.scan_s, self.errors = 0, 0.0, 0.0, {}; self.ready = threading.Event(); self.local = threading.local()
        c = self.db()
        if c.execute("PRAGMA user_version").fetchone()[0] != SCHEMA:
            for t in ("files", "runs", "problems", "ckpt"):
                c.execute(f"DROP TABLE IF EXISTS {t}")
            c.executescript(f"""
              CREATE TABLE files(path TEXT PRIMARY KEY, sig TEXT);
              CREATE TABLE problems(id INTEGER PRIMARY KEY, root TEXT, env TEXT, alloc TEXT, n INT, walk INT, init INT, m INT, k INT, empty_rows REAL, rows REAL,
                                    ev_total REAL, ev_empty REAL, ev_impossible REAL, UNIQUE(root, env, alloc, n, walk, init));
              CREATE TABLE runs(id INTEGER PRIMARY KEY, pid INT, arm TEXT, iterations INT, backend TEXT, train_s REAL, UNIQUE(pid, arm));
              CREATE TABLE ckpt(rid INT, src TEXT, step INT, valid INT, {', '.join(m + ' REAL' for m in ('"' + m + '"' for m in METRICS))}, PRIMARY KEY(rid, src, step)) WITHOUT ROWID;
              PRAGMA user_version={SCHEMA};""")
            c.commit()

    def db(self):
        if not hasattr(self.local, "c"):
            self.local.c = sqlite3.connect(self.cache, timeout=60); self.local.c.execute("PRAGMA journal_mode=WAL"); self.local.c.execute("PRAGMA synchronous=NORMAL")
        return self.local.c

    def roots(self):
        return sorted(p.parent for p in (self.repo / "results").glob("*/problems") if p.is_dir())

    def scan(self):
        t0 = time.time(); c = self.db(); known = dict(c.execute("SELECT path, sig FROM files")); seen = set(); changed = 0; errors = {}
        pids = {r[1:]: r[0] for r in c.execute("SELECT id, root, env, alloc, n, walk, init FROM problems")}
        rids = {(p, a): i for i, p, a in c.execute("SELECT id, pid, arm FROM runs")}

        def sig(*fs):
            s = []
            for f in fs:
                try:
                    st = os.stat(f); s.append(f"{st.st_mtime_ns}:{st.st_size}")
                except OSError:
                    s.append("-")
            return None if all(x == "-" for x in s) else "|".join(s)

        def rid(pid, arm):
            if (pid, arm) not in rids:
                rids[pid, arm] = c.execute("INSERT INTO runs(pid, arm) VALUES(?, ?)", (pid, arm)).lastrowid
            return rids[pid, arm]

        def update(key, s, fn):
            """Runs fn when the file set changed; a file that cannot be read yet stays unrecorded and is retried in the next scan."""
            nonlocal changed
            if s is None:
                return
            seen.add(key)
            if known.get(key) == s:
                return
            try:
                fn()
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
                errors[key] = f"{type(e).__name__}: {e}"[:200]; return
            c.execute("INSERT OR REPLACE INTO files VALUES(?, ?)", (key, s)); changed += 1
            if changed % 500 == 0:
                c.commit(); self.version += 1

        def store(pid, arm, src, parsed):
            rows, cov = parsed; r = rid(pid, arm); c.execute("DELETE FROM ckpt WHERE rid=? AND src=?", (r, src))
            c.executemany(f"INSERT INTO ckpt VALUES(?, ?, ?, ?{', ?' * len(METRICS)})", [(r, src, k, int(ok), *(v.get(m) for m in METRICS)) for k, (ok, v) in rows.items()])
            if cov:
                c.execute("UPDATE problems SET empty_rows=?, rows=?, ev_total=?, ev_empty=?, ev_impossible=? WHERE id=?", (cov.get("empty_rows"), cov.get("rows"),
                          cov.get("evaluation_transitions"), cov.get("evaluation_transitions_empty_row"), cov.get("evaluation_transitions_impossible"), pid))

        def listing(d):
            try:
                return sorted(e.name for e in os.scandir(d) if e.is_dir())
            except OSError:
                return []

        for root in self.roots():
            for name in listing(root / "problems"):
                m = PROBLEM.match(name)
                for sd in listing(root / "problems" / name) if m else ():
                    s = SEEDS.match(sd)
                    if not s:
                        continue
                    pd = root / "problems" / name / sd; rel = str(pd.relative_to(self.repo)); pk = (root.name, m["env"], m["alloc"], int(m["n"]), int(s[1]), int(s[2]))
                    if pk not in pids:
                        pids[pk] = c.execute("INSERT INTO problems(root, env, alloc, n, walk, init) VALUES(?, ?, ?, ?, ?, ?)", pk).lastrowid
                    pid = pids[pk]

                    def problem():
                        q = read_json(pd / "problem.json"); c.execute("UPDATE problems SET m=?, k=? WHERE id=?", (max(q["clones_per_symbol"]), q["clones"], pid))
                    update(rel, sig(pd / "problem.json"), problem)
                    for arm in listing(pd / "runs"):
                        def done():
                            q = read_json(pd / "runs" / arm / "done.json")
                            c.execute("UPDATE runs SET iterations=?, backend=?, train_s=? WHERE id=?", (q["iterations"], q.get("backend", "cpu"), q.get("train_seconds"), rid(pid, arm)))
                        update(f"{rel}/runs/{arm}", sig(pd / "runs" / arm / "done.json"), done)
                    for arm in listing(pd / "eval_strict"):
                        f = pd / "eval_strict" / arm / "metrics.json"; update(f"{rel}/strict/{arm}", sig(f), lambda: store(pid, arm, "strict", parse_strict(f)))
                    for arm in listing(pd / "eval"):
                        b = pd / "eval" / arm; fs = [b / "canonical.json", b / "cross_decoder=full/canonical.json", b / "cross_decoder=lag1/canonical.json"]
                        update(f"{rel}/legacy/{arm}", sig(*fs), lambda: store(pid, arm, "legacy", parse_legacy([f for f in fs if f.exists()])))
        for key in set(known) - seen - set(errors):                          # removed files: drop what they contributed
            parts = key.rsplit("/", 2); changed += 1; c.execute("DELETE FROM files WHERE path=?", (key,))
            if parts[-2] in ("runs", "strict", "legacy"):
                name, sd = parts[0].split("/")[-2:]; m, s = PROBLEM.match(name), SEEDS.match(sd); r = rids.get((pids.get((parts[0].split("/")[1], m["env"], m["alloc"], int(m["n"]), int(s[1]), int(s[2]))), parts[-1]))
                if parts[-2] == "runs":
                    c.execute("UPDATE runs SET iterations=NULL WHERE id=?", (r,))
                else:
                    c.execute("DELETE FROM ckpt WHERE rid=? AND src=?", (r, parts[-2]))
        c.commit(); self.scanned, self.scan_s, self.errors = time.time(), time.time() - t0, errors
        if changed or not self.ready.is_set():
            self.version += 1
        self.ready.set(); return changed

    def watch(self, period):
        while True:
            try:
                n = self.scan()
                if n:
                    print(f"scan: {n} changed file sets in {self.scan_s:.1f} s", flush=True)
            except Exception as e:  # noqa: BLE001  (the watcher must outlive a transient error)
                self.errors = {"scan": repr(e)}; print("scan failed:", repr(e), flush=True)
            time.sleep(max(period, 10 * self.scan_s))

    # ------------------------------------------------------------------------------------------------ queries
    def meta(self):
        c = self.db(); col = lambda q: [r[0] for r in c.execute(q)]
        return dict(version=self.version, scanned=self.scanned, scan_seconds=round(self.scan_s, 2), errors=len(self.errors), error_examples=list(self.errors.items())[:3],
                    roots=col("SELECT DISTINCT root FROM problems ORDER BY 1"), envs=col("SELECT DISTINCT env FROM problems ORDER BY 1"),
                    walks=col("SELECT DISTINCT walk FROM problems ORDER BY 1"), inits=col("SELECT DISTINCT init FROM problems ORDER BY 1"),
                    steps={s: [r[0] for r in c.execute("SELECT DISTINCT step FROM ckpt WHERE src=? ORDER BY 1", (s,))] for s in ("strict", "legacy")},
                    counts={s: dict(checkpoints=n, valid=v or 0) for s, n, v in c.execute("SELECT src, COUNT(*), SUM(valid) FROM ckpt GROUP BY src")},
                    trained=c.execute("SELECT COUNT(*) FROM runs WHERE iterations IS NOT NULL").fetchone()[0])

    def data(self, q):
        c = self.db(); src = q.get("src", ["strict"])[0]
        if src not in ("strict", "legacy"):
            raise ValueError("src")
        where, args = "1", []
        for key, col, conv in (("root", "p.root", str), ("env", "p.env", str), ("walk", "p.walk", int), ("init", "p.init", int)):
            v = [conv(x) for x in ",".join(q.get(key, [])).split(",") if x != ""]
            if v:
                where += f" AND {col} IN ({','.join('?' * len(v))})"; args += v
        steps = [r[0] for r in c.execute("SELECT DISTINCT step FROM ckpt WHERE src=? ORDER BY 1", (src,))]
        step = int(q["step"][0]) if q.get("step", [""])[0].isdigit() else (steps[-1] if steps else 0)
        aggs = ", ".join(f'AVG(CASE WHEN k.valid THEN k."{m}" END)' for m in METRICS); sq = 'AVG(CASE WHEN k.valid THEN k."{0}" * k."{0}" END)'
        rows = c.execute(f"""SELECT p.alloc, p.n, r.arm, k.step, SUM(k.valid), COUNT(*), {sq.format('S_TV_A_full')}, {sq.format('S_TV_A_causal')}, {aggs}
                             FROM ckpt k JOIN runs r ON r.id=k.rid JOIN problems p ON p.id=r.pid WHERE k.src=? AND {where} GROUP BY 1, 2, 3, 4""", [src, *args]).fetchall()
        rnd = lambda x: None if x is None else float(f"{x:.6g}")
        pts = c.execute(f"""SELECT p.env, p.alloc, p.n, p.walk, p.init, r.arm, k.S_TV_A_causal, k.S_TV_A_full FROM ckpt k JOIN runs r ON r.id=k.rid JOIN problems p ON p.id=r.pid
                            WHERE k.src=? AND k.step=? AND k.valid AND {where} ORDER BY (k.rid * 2654435761) % 4294967296 LIMIT 2000""", [src, step, *args]).fetchall()
        cov = c.execute(f"""SELECT p.env, p.alloc, p.n, AVG(p.empty_rows / p.rows), AVG(p.ev_empty / p.ev_total), AVG(p.ev_impossible / p.ev_total), COUNT(*), AVG(p.rows)
                            FROM problems p WHERE p.rows > 0 AND {where} GROUP BY 1, 2, 3""", args).fetchall()
        return dict(version=self.version, src=src, step=step, steps=steps, cols=["alloc", "n", "arm", "step", "valid", "total", "sq_full", "sq_causal", *METRICS],
                    rows=[[*r[:6], *map(rnd, r[6:])] for r in rows], pts=[[*r[:6], rnd(r[6]), rnd(r[7])] for r in pts], cov=[[*r[:3], *map(rnd, r[3:])] for r in cov])


# ---------------------------------------------------------------------------------------------------- sweeps, benchmarks, resources
_memo = {}


def cached(f, fn):
    """fn(f), recomputed only when the file changed."""
    try:
        st = os.stat(f)
    except OSError:
        return None
    k = (str(f), fn.__name__); s = (st.st_mtime_ns, st.st_size)
    if _memo.get(k, (None,))[0] != s:
        _memo[k] = (s, fn(f))
    return _memo[k][1]


def listing_arg(s):
    return [x.strip().strip("'\"") for x in s.strip("[]").split(",") if x.strip()]


def eta(remaining, done, active_s, since_last):
    """Seconds left at the pace of the completed batches; None before the first one finished."""
    if remaining <= 0:
        return 0.0
    return max(0.0, remaining * active_s / done - since_last) if done > 0 and active_s > 0 else None


def sweep_status(store, root, tag, now=None):
    now = now or time.time(); ev = cached(tag / "events.jsonl", jsonl) or []; starts = [i for i, e in enumerate(ev) if e.get("kind") == "info" and "args" in e]
    if not starts or ev[starts[-1]]["args"].get("dry_run") == "True":
        return None
    full = max((ev[i]["args"] for i in starts), key=lambda a: len(listing_arg(a["walk_seeds"])) * len(listing_arg(a["init_seeds"])) * len(listing_arg(a["sizes"])) * len(listing_arg(a["envs"])))
    a = ev[starts[-1]]["args"]; t0 = ev[starts[-1]]["time"]; its = int(a["iterations"]); ses = ev[starts[-1]:]; c = store.db()
    grid = list(itertools.product(listing_arg(a["envs"]), listing_arg(a["allocations"]), map(int, listing_arg(a["sizes"])), map(int, listing_arg(a["walk_seeds"])), map(int, listing_arg(a["init_seeds"]))))
    arms = listing_arg(a["arms"]); info = {r[1:]: r[0] for r in c.execute("SELECT m, env, alloc, n, walk, init FROM problems WHERE root=?", (root.name,))}
    work = lambda g: g[2] * ((info.get(g) or 8) + 8) ** 2                                       # the scheduler's own per-iteration cost proxy
    trained = {r[:6] for r in c.execute("SELECT p.env, p.alloc, p.n, p.walk, p.init, r.arm FROM runs r JOIN problems p ON p.id=r.pid WHERE p.root=? AND r.iterations>=?", (root.name, its))}
    label = lambda g, arm: f"{g[0]}_{g[1]}_n{g[2]}/walk={g[3]}_init={g[4]}/{arm}"
    byl = {label(g, arm): work(g) for g in grid for arm in arms}; have = {label(t[:5], t[5]) for t in trained}
    ends = [e for e in ses if e["kind"] == "end" and e["worker"] in ("gpu", "cpu")]; ended = {j for e in ends for j in e["jobs"]}; have |= ended
    d_train = sum(l in have for l in byl); evs = [e for e in ses if e["kind"] == "end" and e["worker"] == "eval"]; done_msg = next((e for e in ses if e.get("msg") == "sweep complete"), None)
    status = {}
    try:
        status = read_json(tag / "status.json")
    except (OSError, ValueError):
        pass
    live = done_msg is None and age(tag / "status.json") < LIVE_S
    last = max((e["time"] for e in ends), default=t0); w_done = sum(byl.get(j, 0) for j in ended); w_left = sum(w for l, w in byl.items() if l not in have)
    train_eta = eta(w_left, w_done, last - t0, now - last); n_ev = sum(e["n_jobs"] for e in evs); last_ev = max((e["time"] for e in evs), default=t0)
    pend_ev = status.get("pending_eval", 0) + sum(r["n"] for r in status.get("running", ()) if r["kind"] == "eval") + (len(byl) - d_train)
    eval_eta = eta(pend_ev, n_ev, last_ev - t0, now - last_ev) if a.get("eval") == "True" else 0.0; parts = [train_eta, eval_eta]
    total_eta = None if None in parts else max(parts)
    return dict(root=root.name, tag=tag.name, state="running" if live else "complete" if done_msg or d_train == len(byl) else "stopped", started=t0, updated=max(e["time"] for e in ses),
                total=len(byl), trained=d_train, iterations=its, walks=len(listing_arg(a["walk_seeds"])), inits=len(listing_arg(a["init_seeds"])), seeds_max=len(listing_arg(full["walk_seeds"])) * len(listing_arg(full["init_seeds"])),
                failed=sum(len(e.get("jobs", ())) for e in ses if e["kind"] == "fail"), pending_eval=status.get("pending_eval") if live else None, running=status.get("running", []) if live else [],
                eta_s=total_eta if live else None, eta_train_s=train_eta if live else None, elapsed_s=(done_msg["time"] if done_msg else now if live else max(e["time"] for e in ses)) - t0,
                gpu_train_s=sum(e["seconds"] for e in ev if e.get("kind") == "end" and e.get("worker") == "gpu"), gpu_train_jobs=sum(e["n_jobs"] for e in ev if e.get("kind") == "end" and e.get("worker") == "gpu"),
                cpu_eval_runs=sum(e["n_jobs"] for e in ev if e.get("kind") == "end" and e.get("worker") == "eval"), cpu_eval_span_s=eval_span(ev))


def eval_span(ev):
    """Wall time during which at least one CPU evaluation worker ran (union of the workers' intervals)."""
    iv = sorted((e["time"] - e["seconds"], e["time"]) for e in ev if e.get("kind") == "end" and e.get("worker") == "eval"); total = 0.0; hi = 0.0
    for a, b in iv:
        total += max(0.0, b - max(a, hi)); hi = max(hi, b)
    return total


def eval_status(root, log):
    ev = cached(log, jsonl) or []; st = [i for i, e in enumerate(ev) if e.get("event") == "start"]
    if not st:
        return None
    ses = ev[st[-1]:]; end = next((e for e in ses if e["event"] == "done"), None); pr = [e for e in ses if e["event"] == "progress"]; p = end or (pr[-1] if pr else {}); total = ses[0]["checkpoints"]
    n = p.get("evaluated", 0) + p.get("unresolved", 0); s = p.get("seconds", 0); live = end is None and age(log) < LIVE_S
    return dict(root=root.name, name=f"{log.parent.name}/{log.stem}", state="running" if live else "complete" if end or total == 0 else "stopped", total=total, done=n, seconds=s, device=ses[0].get("device"),
                rate=p.get("evaluated", 0) / s if s else None, eta_s=eta(total - n, n, s, age(log)) if live else None, stages=end.get("stage_seconds") if end else None, updated=os.stat(log).st_mtime)


def live(store, res):
    sweeps, evals, mons = [], [], []
    for root in store.roots():
        for tag in sorted((root / "sweep").glob("*/")):
            if (tag / "events.jsonl").exists() and (s := sweep_status(store, root, tag)):
                sweeps.append(s)
            evals += [e for l in sorted(tag.glob("run*.log")) if (e := eval_status(root, l))]
        mons += [str(f.relative_to(store.repo / "results")) for f in sorted((root / "sweep").rglob("*monitor*.jsonl"))]
    sweeps.sort(key=lambda s: (s["state"] != "running", -s["updated"])); evals.sort(key=lambda s: (s["state"] != "running", -s["updated"]))
    return dict(now=time.time(), version=store.version, sweeps=sweeps, evals=evals, monitors=mons, resources=res.view())


def bench(store):
    out = dict(gpu_batch=[], modes=[], cpu_workers=[], baselines=[], chunk=[])
    for root in store.roots():
        for f in sorted((root / "bench").glob("*.jsonl")):
            for r in cached(f, jsonl) or []:
                r = dict(r, file=f"{root.name}/{f.name}")
                if "mode" in r and "aggregate" in r:
                    out["modes"].append(r)
                elif "workers" in r:
                    out["cpu_workers"].append(r)
                elif "method" in r:
                    out["baselines"].append(r)
                elif "model_iter_per_s" in r and str(r.get("label", "")).startswith("chunk"):
                    out["chunk"].append(r)
                elif "model_iter_per_s" in r and PROBLEM.match(str(r.get("label", ""))):
                    out["gpu_batch"].append({k: r.get(k) for k in ("B", "label", "blocks", "model_iter_per_s", "peak_alloc_mib", "gpu_util_mean", "power_mean", "temp_max", "file")})
    return out


def monitor(store, name, points=300):
    f = (store.repo / "results" / name).resolve()
    if not f.is_relative_to(store.repo / "results") or "monitor" not in f.name or f.suffix != ".jsonl":
        raise ValueError("monitor")
    rows = jsonl(f); k = max(1, -(-len(rows) // points)); keys = Resources.KEYS; out = []
    for i in range(0, len(rows), k):
        b = rows[i:i + k]; o = dict(time=b[0]["time"])
        for q in keys:
            v = [r[q] for r in b if r.get(q) is not None]; o[q] = round(sum(v) / len(v), 3) if v else None
        out.append(o)
    return out


class Resources:
    """GPU / CPU / RAM samples, taken only while somebody is looking at the page (a poll within the last 30 s)."""
    KEYS = ("gpu_util", "gpu_mem_mib", "gpu_temp", "gpu_power", "cpu_util", "ram_used_gb")

    def __init__(self, repo, period=5.0):
        self.repo, self.period, self.seen, self.ring = repo, period, 0.0, collections.deque(maxlen=720); self.smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"; self.gpu_total = None
        self.wake = threading.Event(); threading.Thread(target=self.run, daemon=True).start()

    @staticmethod
    def cpu():
        v = list(map(int, Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:9])); return sum(v), v[3] + v[4]

    def run(self):
        while True:
            self.wake.wait(); prev = self.cpu(); time.sleep(1)
            while time.time() - self.seen < 30:
                cur = self.cpu(); mem = {l.split(":")[0]: int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines()[:3]}
                row = dict(time=time.time(), cpu_util=1 - (cur[1] - prev[1]) / max(cur[0] - prev[0], 1), ram_used_gb=(mem["MemTotal"] - mem["MemAvailable"]) / 2**20, ram_total_gb=mem["MemTotal"] / 2**20); prev = cur
                try:
                    g = subprocess.run([self.smi, "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.split("\n")[0].split(", ")
                    row.update(gpu_util=float(g[0]), gpu_mem_mib=float(g[1]), gpu_mem_total_mib=float(g[2]), gpu_temp=float(g[3]), gpu_power=float(g[4]))
                except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
                    pass
                self.ring.append(row); time.sleep(self.period)
            self.wake.clear()

    def view(self):
        self.seen = time.time(); self.wake.set(); d = shutil.disk_usage(self.repo)
        return dict(latest=self.ring[-1] if self.ring and time.time() - self.ring[-1]["time"] < 3 * self.period else None, history=list(self.ring), disk_free_gb=d.free / 2**30, disk_total_gb=d.total / 2**30, cores=os.cpu_count())


# ---------------------------------------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"; store = res = existing = None; hosts = ("localhost", "127.0.0.1")

    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        body = body if isinstance(body, bytes) else body.encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Cache-Control", "no-cache"); self.send_header("X-Content-Type-Options", "nosniff")
        if len(body) > 2000 and "gzip" in self.headers.get("Accept-Encoding", "") and not ctype.startswith(("image/", "video/", "font/")):
            body = gzip.compress(body, 5); self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body))); self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def file(self, base, rel):
        base = Path(base).resolve(); f = (base / rel.lstrip("/")).resolve()
        if f.is_dir():
            f = f / "index.html"
        if not f.is_relative_to(base) or not f.is_file():
            return False
        ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        self.send(200, f.read_bytes(), ctype + ("; charset=utf-8" if ctype.startswith("text/") or "javascript" in ctype else "")); return True

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if self.headers.get("Host", "").rsplit(":", 1)[0] not in self.hosts:                 # DNS rebinding: a web page may not read this server
            return self.send(403, '{"error": "host"}')
        u = urlsplit(self.path); p = unquote(u.path); q = parse_qs(u.query); st = self.store
        try:
            if p.startswith("/api/"):
                st.ready.wait(0 if p == "/api/live" else 60)
                fn = {"/api/meta": lambda: dict(st.meta(), existing=(Path(self.existing) / "index.html").is_file(), existing_dir=str(self.existing)), "/api/data": lambda: st.data(q), "/api/live": lambda: live(st, self.res),
                      "/api/bench": lambda: bench(st), "/api/monitor": lambda: monitor(st, q["name"][0])}.get(p)
                return self.send(200, json.dumps(fn())) if fn else self.send(404, '{"error": "not found"}')
            if p.startswith("/existing/"):
                ok = self.file(self.existing, p[len("/existing/"):])
            else:                                       # paths this server does not own may be root-relative links of the existing dashboard
                ok = self.file(HERE / "static", p) or self.file(self.existing, p)
            if not ok:
                self.send(404, "not found", "text/plain")
        except (ValueError, KeyError) as e:
            self.send(400, json.dumps(dict(error=repr(e))))
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    p = argparse.ArgumentParser(); p.add_argument("--repo", type=Path, default=HERE.parent); p.add_argument("--port", type=int, default=8787)
    p.add_argument("--existing", type=Path, default=Path.home() / "mercury/existing-dashboard"); p.add_argument("--cache", type=Path, default=Path.home() / ".cache/cscg-dashboard/results.sqlite")
    p.add_argument("--period", type=float, default=10.0, help="minimum seconds between scans"); a = p.parse_args()
    store = Store(a.repo.expanduser(), a.cache.expanduser()); threading.Thread(target=store.watch, args=(a.period,), daemon=True).start()
    Handler.store, Handler.res, Handler.existing = store, Resources(store.repo), a.existing.expanduser()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)                                  # loopback only, by design: reach it through SSH
    print(f"http://127.0.0.1:{a.port}  repo {store.repo}", flush=True); srv.serve_forever()


if __name__ == "__main__":
    main()
