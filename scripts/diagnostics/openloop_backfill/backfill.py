"""Open-loop backfill, seeds 0-2, final student tensors (standalone exploratory diagnostic; not part of the sweep).

Protocol (identical for every rule and allocation; validated in stride_benchmark / filter_benchmark):
  carried causal filter (JAX block filter, float32, walk batch 8) on all 100 evaluation walks of the room;
  fold c: soft map D_c[i,s] = C_c[s,i] / sum_r C_c[r,i] from walk c's filtered posteriors (method C);
  starts t = (o_w mod 16) + 16 k, t < L - 64, o_w fixed per walk (stride_bench.offsets draw 0), shared by all models;
  open-loop belief b = f_t T[a_{t+1}] ... T[a_{t+h}], h in (0,1,2,4,8,16,32,64); score b . D_c[:, true cell at t+h];
  fold value = mean over starts of the 99 other walks; reported value = mean over the 100 folds.
Held-out transition similarity (stats.heldout_similarity.mean of eval/<arm>/heldout_loo.json) is stored alongside.

  python backfill.py drive          # rooms in turn, one long-lived low-priority worker at a time; repeats for new
                                    # checkpoints (e.g. the GT half-lives 5-20) until the sweep scheduler has exited
  python backfill.py worker <room>  # every pending checkpoint of one room, then exit
  python backfill.py report         # tables and figures from the cache
Results are cached per checkpoint (results/<problem>/seed=<s>/<arm>.json) with the protocol; reruns skip them.
"""
from __future__ import annotations

import json
import os
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = next(_p for _p in Path(__file__).resolve().parents if (_p / "pyproject.toml").exists())
HERE = Path(__file__).resolve().parent; RES = HERE / "results"
CAP = ROOT / "results/diagnostics/capacity_fp32"
ROOMS = ("L23", "N6", "N7", "R9x5"); SEEDS = (0, 1, 2); ITER = 20000; STRIDE = 16; BATCH = 8; POLL = 1800
sys.path[:0] = [str(ROOT / "results/diagnostics/filter_benchmark"), str(ROOT / "results/diagnostics/stride_benchmark"),
                str(ROOT / "results/diagnostics/calibration_methods_smoke")]
PROTOCOL = dict(metric="soft-aligned open-loop correct-cell probability, method C, exact 100-fold leave-one-walk-out",
                filter="carried causal filter, JAX emission-block scan, float32", stride=STRIDE, offset_seed=20261221, offset_draw=0,
                horizons=[0, 1, 2, 4, 8, 16, 32, 64], eligible="t < L - 64 for every horizon", walks=100, iteration=ITER)


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def inventory(room):
    """Completed final checkpoints of one room (GT and GT2 allocations, seeds 0-2)."""
    pat = re.compile(rf"^{room}(_GT2)?_n\d+$"); out = []
    for d in sorted(p for p in CAP.iterdir() if pat.match(p.name)):
        for s in SEEDS:
            for run in sorted((d / f"seed={s}" / "runs").glob("*")):
                if (run / "done.json").exists() and (run / f"iteration={ITER}.npz").exists():
                    out.append((d.name, s, run.name))
    return out


def cache_file(prob, seed, arm):
    return RES / prob / f"seed={seed}" / f"{arm}.json"


def pending(room):
    out = []
    for prob, s, arm in inventory(room):
        f = cache_file(prob, s, arm)
        if not f.exists() or json.loads(f.read_text()).get("protocol") != PROTOCOL:
            out.append((prob, s, arm))
    return out


def heldout(prob, seed, arm):
    f = CAP / prob / f"seed={seed}" / "eval" / arm / "heldout_loo.json"
    if not f.exists():
        return None
    st = json.loads(f.read_text())["stats"]
    return dict(similarity=st["heldout_similarity"]["mean"], nonself=st["heldout_nonself_similarity"]["mean"],
                unmatched=st["heldout_unmatched_mass"]["mean"], decoder=json.loads(f.read_text()).get("decoder"))


def openloop(d, Dt, B0):
    """filter_bench.openloop, also returning the per-fold values."""
    sb = d["sb"]; H, PER, W = sb.H, sb.PER, d["W"]; T = d["T32"].astype(np.float64); cells, inc = d["cells"], d["inc"]
    G = np.zeros((len(H), W, PER, W)); N = np.zeros((W, PER))
    wi_all = np.concatenate([np.full(len(s), w) for w, s in enumerate(d["starts"])]); t_all = np.concatenate(d["starts"])
    b_all = np.concatenate(B0); np.add.at(N, (wi_all, t_all % PER), 1)
    for c0 in range(0, len(t_all), 40000):
        wi, t, b = wi_all[c0:c0 + 40000], t_all[c0:c0 + 40000], b_all[c0:c0 + 40000].astype(np.float64)
        bin_ = wi * PER + t % PER; order = np.argsort(bin_, kind="stable"); ub, first = np.unique(bin_[order], return_index=True)
        for k in range(sb.HMAX + 1):
            if k in H:
                truth = cells[wi, t + k]; sc = np.empty((len(t), W))
                for s in np.unique(truth):
                    sel = truth == s; sc[sel] = b[sel] @ Dt[s]
                Gh = G[H.index(k)].reshape(W * PER, W); Gh[ub] += np.add.reduceat(sc[order], first, axis=0)
            if k < sb.HMAX:
                act = inc[wi, t + k + 1]; nb = np.empty_like(b)
                for a_ in range(T.shape[0]):
                    sel = act == a_; nb[sel] = b[sel] @ T[a_]
                b = nb
    mean, per = sb.value(G, N, np.ones((W, PER), bool))
    return mean, per, int(len(t_all))


def worker(room):
    import calib_study as cs
    import filter_bench as fb
    import stride_bench as sb
    todo = pending(room); log(room, "pending", len(todo))
    if not todo:
        return
    walks_by_level, filters = {}, {}
    for prob, seed, arm in todo:
        t0 = time.perf_counter(); base = CAP / prob / f"seed={seed}"
        P = np.load(base / "problem.npz"); co = np.asarray(P["clone_obs"]); level = int(P["level"])
        if level not in walks_by_level:
            walks, gt, source = cs.re_.walk_context(level, str(CAP)); walks_by_level[level] = (walks, source)
        walks, source = walks_by_level[level]; seqs = cs.re_.indexed_walks(P, walks)
        x = np.stack([q[0] for q in seqs]); inc = np.stack([q[1] for q in seqs])
        cells = np.stack([np.asarray(c, np.int64) for c in walks["gt_exact_per_walk"]]); n = int(cells.max()) + 1
        sym = np.asarray(P["sym_of_pos"]); assert np.array_equal(sym[cells], x)
        W, L = x.shape; o = sb.offsets(W)[0] % STRIDE; S = L - sb.HMAX
        d = dict(sb=sb, co=co, x=x, inc=inc, cells=cells, n=n, sym=sym, W=W, L=L, o=o, S=S,
                 starts=[np.arange(o[w], S, STRIDE) for w in range(W)],
                 T32=np.load(base / f"runs/{arm}/iteration={ITER}.npz")["T"].astype(np.float32))
        key = (co.tobytes(), L)
        if key not in filters:
            filters[key] = fb.BlockFilter(d, BATCH)
        bf = filters[key]
        a = time.perf_counter(); Cw, B0 = bf.to_dense(d, *bf(d)); t_filter = time.perf_counter() - a
        Dt = fb.calibrate(Cw); mean, per, nstarts = openloop(d, Dt, B0)
        if not np.all(np.isfinite(mean)):
            raise RuntimeError(f"non-finite open-loop value for {prob} seed={seed} {arm}")
        out = dict(problem=prob, room=room, allocation="GT2" if "_GT2_" in prob else "GT", transitions=int(prob.rsplit("_n", 1)[1]),
                   seed=seed, rule=arm, K=len(co), protocol=PROTOCOL, walk_cache=str(source), starts=nstarts,
                   openloop=dict(zip(map(str, sb.H), mean.tolist())), openloop_fold_sd=dict(zip(map(str, sb.H), per.std(1, ddof=1).tolist())),
                   heldout=heldout(prob, seed, arm), seconds=time.perf_counter() - t0, filter_seconds=t_filter)
        f = cache_file(prob, seed, arm); f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(out, indent=1)); tmp.replace(f)        # atomic: safe to resume
        log(prob, f"seed={seed}", arm, f"h0 {mean[0]:.4f} h64 {mean[-1]:.4f}", f"{out['seconds']:.1f}s",
            f"peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.0f}MB")


def sweep_alive():
    return subprocess.run(["pgrep", "-f", "room_sweep.py --schedule"], capture_output=True).returncode == 0


def drive():
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
    py = str(ROOT.parent.parent.parent / ".venv/bin/python")
    while True:
        alive = sweep_alive(); did = False                       # read before the pass: a final pass always follows the sweep's end
        for room in ROOMS:
            if pending(room):
                did = True; log("worker", room)
                r = subprocess.run(["nice", "-n", "15", py, __file__, "worker", room], env=env)
                if r.returncode:
                    log("worker FAILED", room, r.returncode); sys.exit(r.returncode)
        if did:
            subprocess.run(["nice", "-n", "15", py, __file__, "report"], env=env)
        if not alive and not any(pending(r) for r in ROOMS):
            log("backfill complete; sweep scheduler has exited"); break
        log("waiting", POLL, "s for new checkpoints"); time.sleep(POLL)


def report():
    rows = [json.loads(f.read_text()) for f in RES.rglob("*.json")]
    rows = [r for r in rows if r.get("protocol") == PROTOCOL]
    for r in rows:                                               # held-out similarity may have appeared after the open-loop run
        r["heldout"] = heldout(r["problem"], r["seed"], r["rule"]) or r.get("heldout")
    H = PROTOCOL["horizons"]; import csv
    with open(HERE / "openloop_per_run.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["room", "allocation", "transitions", "seed", "rule", "K", "starts"] + [f"openloop_h{h}" for h in H] +
                                       ["heldout_similarity", "heldout_decoder"])
        for r in sorted(rows, key=lambda r: (r["room"], r["allocation"], r["transitions"], r["rule"], r["seed"])):
            w.writerow([r["room"], r["allocation"], r["transitions"], r["seed"], r["rule"], r["K"], r["starts"]] +
                       [r["openloop"][str(h)] for h in H] + [r["heldout"]["similarity"] if r["heldout"] else "", r["heldout"]["decoder"] if r["heldout"] else ""])
    from scipy import stats
    groups = {}
    for r in rows:
        groups.setdefault((r["room"], r["allocation"], r["transitions"], r["rule"]), []).append(r)
    with open(HERE / "openloop_by_condition.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["room", "allocation", "transitions", "rule", "n_seeds", "seeds"] +
                                       [f"{q}_h{h}" for h in H for q in ("mean", "ci95")] + ["heldout_mean", "heldout_ci95"])
        for k in sorted(groups):
            g = groups[k]; nn = len(g); tq = stats.t.ppf(0.975, nn - 1) if nn > 1 else float("nan"); row = []
            for h in H:
                v = np.array([r["openloop"][str(h)] for r in g]); row += [v.mean(), tq * v.std(ddof=1) / np.sqrt(nn) if nn > 1 else ""]
            hv = np.array([r["heldout"]["similarity"] for r in g if r["heldout"]])
            row += [hv.mean() if len(hv) else "", tq * hv.std(ddof=1) / np.sqrt(len(hv)) if len(hv) > 1 else ""]
            w.writerow(list(k) + [nn, " ".join(str(r["seed"]) for r in sorted(g, key=lambda r: r["seed"]))] + row)
    comp = {}
    for alloc in ("GT", "GT2"):
        rs = [r for r in rows if r["allocation"] == alloc and r["heldout"]]
        if len(rs) > 2:
            hs = np.array([r["heldout"]["similarity"] for r in rs])
            comp[alloc] = {str(h): dict(spearman=float(stats.spearmanr(hs, [r["openloop"][str(h)] for r in rs])[0]),
                                        pearson=float(np.corrcoef(hs, [r["openloop"][str(h)] for r in rs])[0, 1])) for h in H}
            comp[alloc]["n"] = len(rs)
    (HERE / "comparison.json").write_text(json.dumps(dict(n_runs=len(rows), heldout_vs_openloop=comp), indent=1))
    figure(rows)
    log("report", len(rows), "runs")


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9a9993", "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e"})
    RC = {"nll": ("Conv. EM", "#eb6834"), "hl005": ("HL 5", "#b7d4f7"), "hl010": ("HL 10", "#84b9f3"), "hl020": ("HL 20", "#519ced"),
          "hl040": ("HL 40", "#2370cd"), "hl080": ("HL 80", "#1757ac"), "hl160": ("HL 160", "#0e3d7e")}
    f, ax = plt.subplots(2, 3, figsize=(15, 9), sharex=True, sharey="row", constrained_layout=True)
    for r_, alloc in enumerate(("GT", "GT2")):
        for c_, h in enumerate((0, 16, 64)):
            a = ax[r_, c_]
            for rule, (lab, col) in RC.items():
                rs = [r for r in rows if r["allocation"] == alloc and r["rule"] == rule and r["heldout"]]
                if rs:
                    a.scatter([r["heldout"]["similarity"] for r in rs], [r["openloop"][str(h)] for r in rs], s=16, color=col, alpha=.8,
                              lw=.5, edgecolor="white", label=lab, marker="D" if rule == "nll" else "o")
            a.plot([0, 1], [0, 1], color="#9a9993", lw=.8, ls=":")
            a.set_xlim(0.45, 1.01); a.set_ylim(0, 1.01); a.grid(color="#e1e0d9", lw=.6); a.set_axisbelow(True)
            a.set_title(f"{'Exact clones (GT)' if alloc == 'GT' else 'Doubled clones (GT2)'} · open loop at horizon {h}", loc="left", fontsize=9.5, color="#0b0b0b")
            if r_ == 1:
                a.set_xlabel("Held-out transition similarity (existing evaluator)")
            if c_ == 0:
                a.set_ylabel("Open-loop similarity (soft-aligned)")
        ax[r_, 0].legend(frameon=False, fontsize=8.5, loc="upper left")
    f.suptitle("Open-loop prediction against held-out transition similarity, every final checkpoint of seeds 0–2 (all rooms and data sizes, one point per run)",
               x=.01, ha="left", fontsize=11, color="#0b0b0b")
    f.savefig(HERE / "openloop_vs_heldout.png", dpi=140); plt.close(f)


if __name__ == "__main__":
    {"drive": lambda: drive(), "worker": lambda: worker(sys.argv[2]), "report": lambda: report()}[sys.argv[1]]()
