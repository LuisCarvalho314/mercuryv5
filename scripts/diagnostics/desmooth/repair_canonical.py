"""One-off repair (2026-12-22): unsmoothed canonical fields dropped by an evaluator edit (03:24-03:33). Recomputes ONLY those
fields for the affected cache files, with the evaluator's environment and code path (FusedDecoder.decode per checkpoint ->
room_eval.canonical(pre=)), checks the held-out result of the same decode equals the stored one exactly, and merges the
fields into the existing file (all other fields untouched). Writes atomically (the evaluator only writes units without a valid cache file, so it never touches these)."""
import json, math, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "gpu")]
import pipeline as pl  # noqa: E402
jax = pl.init("mps,cpu"); jax.config.update("jax_default_device", jax.devices("cpu")[0])
import evalcore as ev, reconstruct as rc, backfill_desmooth as bd, memo  # noqa: E401,E402
bd.use_decoder(ev); memo.install(ev.re_.v5); re_ = ev.re_
SCAN = ("S_TV_A", "nonself_similarity", "heldout_nll_bits", "purity", "recall", "clone_utilisation", "unmatched_mass", "interior_purity",
        "interior_recall", "interior_clones_used")
todo = []
for f in sorted((HERE / "results").rglob("step=*.json")):
    d = json.loads(f.read_text()); r = d["unsmoothed"]
    if not d["reconstruction"]["failed"] and r.get("S_TV_A") is None and "heldout_similarity" in r and not r.get("failures"):
        todo.append((f, (d["problem"], d["seed"], d["arm"], d["step"], d["final_step"])))
print("affected files:", len(todo), flush=True)
PR, FD = {}, {}


def fix(item):
    f, u = item; prob, seed, arm, k, final = u; pd = ev.CAP / prob / f"seed={seed}"
    if pd not in PR:
        pr = ev.Problem(pd); PR[pd] = (pr, rc.zero_count_mask(pr.P))
    pr, mask = PR[pd]; fw = pr.n_train >= 10000; lk = (prob.split("_n")[0], fw, pr.n_train if not fw else 0)
    if lk not in FD:
        seqs = re_.indexed_walks(pr.P, pr.walks)
        segs = seqs if fw else [(b.observations, b.actions) for x, a in seqs for b in re_.v5.iter_training_matched_batches(x, a, batch_size=pr.n_train)]
        FD[lk] = (pl.FusedDecoder(np.bincount(pr.P["clone_obs"]), pr.D0), segs)
    fd, segs = FD[lk]
    T = np.load(pd / f"runs/{arm}/iteration={k}.npz")["T"]; R, rep = rc.reconstruct(T, mask)
    pre, _ = fd.decode(R, segs, pr.D0 if fw else None)
    row, rec, dec = re_.canonical(R, arm, pr.P, pr.walks, pr.gt, pr.source, k, pr.n_train, "full", pre=pre)
    h = pl.heldout_fast(re_, R, pr.P, pr.walks, pr.gt, dec)["stats"]
    if True:   # no claim: bd.claim refuses units whose cache file is valid; the evaluator never writes complete units
        d = json.loads(f.read_text()); r = d["unsmoothed"]
        if r.get("S_TV_A") is not None:
            return "already"
        if h["heldout_similarity"]["mean"] != r["heldout_similarity"] or h["heldout_unmatched_mass"]["mean"] != r["heldout_unmatched_mass"]:
            return f"decode mismatch {h['heldout_similarity']['mean'] - r['heldout_similarity']:.1e}"
        r.update({q: row[q] for q in SCAN}); r.setdefault("_seconds", {})
        d.setdefault("repairs", []).append(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), fields=list(SCAN), tensor="unsmoothed",
                                                 reason="canonical fields dropped by evaluator edit 03:24-03:33; recomputed with the same code path, held-out of the same decode verified identical"))
        tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(d, indent=1)); tmp.replace(f)
        return "fixed"


res = {}
with ThreadPoolExecutor(4) as ex:
    for i, out in enumerate(ex.map(fix, todo)):
        res[out] = res.get(out, 0) + 1
        if i % 50 == 0:
            print(i, res, flush=True)
print("done", res)
