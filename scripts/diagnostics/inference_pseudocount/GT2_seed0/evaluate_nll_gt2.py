"""Full-decoder and open-loop evaluation, no floors, of every checkpoint of:
  inference_kappa  stored S (unsmoothed) and inference Ti (rowNorm(C + kappa))      [this directory's run]
  shared / teacher_only / student_kappa_2e-5   existing runs, read only               [comparison]
Full: room_eval canonical / leave_one_walk_in (held-out similarity, held-out NLL, interior purity).
Open-loop: openloop_backfill protocol (E8 JAX block filter, method-C calibration, exact 100-fold leave-one-walk-out, stride 16,
offset draw 0, horizons 0..64). Any non-finite belief, score or exception is recorded as a failure, never floored.
Results cached per (arm, tensor, step) in eval/; rerun skips cached entries."""
import json, os, sys, time, traceback
from pathlib import Path
import numpy as np
ROOT = next(_p for _p in Path(__file__).resolve().parents if (_p / "pyproject.toml").exists())
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts/em_prob"), str(ROOT / "scripts"), str(ROOT / "results/diagnostics/openloop_backfill")]
os.chdir(ROOT)
import backfill as bk  # noqa: E402  (adds filter/stride/calibration modules to the path; __main__-guarded)
import calib_study as cs  # noqa: E402
import filter_bench as fb  # noqa: E402
import stride_bench as sb  # noqa: E402
re_ = cs.re_
HERE = Path(__file__).resolve().parent.parent; CAP = ROOT / "results/diagnostics/capacity_fp32"; SRC = CAP / "L23_GT2_n5000/seed=0"
OUT = HERE / "GT2_seed0/eval_nll"; OUT.mkdir(exist_ok=True)
STEPS = (0, 50, 100, 250, 500, 1000, 2000, 5000, 10000, 20000)
JOBS = [("inference_kappa", "stored", HERE / "GT2_seed0/runs/inference_kappa_nll", "S"), ("inference_kappa", "inference", HERE / "GT2_seed0/runs/inference_kappa_nll", "Ti")]
_UNUSED = [
        ("shared", "student", SRC / "runs/hl080", "T"),
        ("teacher_only", "student", ROOT / "results/diagnostics/teacher_pseudocount/run", "T"),
        ("student_kappa_2e-5", "student", ROOT / "results/diagnostics/teacher_pseudocount/run_student_kappa_2e-5", "T")]
P = dict(np.load(SRC / "problem.npz")); co = np.asarray(P["clone_obs"]); n_train = len(P["a"])
walks, gt, source = re_.walk_context(int(P["level"]), str(CAP))
seqs = re_.indexed_walks(P, walks); x = np.stack([q[0] for q in seqs]); inc = np.stack([q[1] for q in seqs])
cells = np.stack([np.asarray(c, np.int64) for c in walks["gt_exact_per_walk"]]); sym = np.asarray(P["sym_of_pos"]); assert np.array_equal(sym[cells], x)
W, L = x.shape; o = sb.offsets(W)[0] % bk.STRIDE; S_ = L - sb.HMAX
D0 = dict(sb=sb, co=co, x=x, inc=inc, cells=cells, n=int(cells.max()) + 1, sym=sym, W=W, L=L, o=o, S=S_,
          starts=[np.arange(o[w], S_, bk.STRIDE) for w in range(W)])
BF = fb.BlockFilter(dict(D0, T32=np.asarray(P["T0"], np.float32)), bk.BATCH)


def full(T, step):
    row, record, decoded = re_.canonical(T, "hl080", P, walks, gt, source, step, n_train, "full")
    h = re_.leave_one_walk_in(T, P, walks, gt, decoded)["stats"]
    r = dict(heldout_similarity=h["heldout_similarity"]["mean"], heldout_nll_bits=row["heldout_nll_bits"], interior_purity=row["interior_purity"],
             purity=row["purity"], S_TV_A=row["S_TV_A"], recovered=bool(h["heldout_similarity"]["mean"] >= 0.95))
    bad = [q for q, v in r.items() if isinstance(v, float) and not np.isfinite(v)]
    return r, bad


def openloop(T):
    d = dict(D0, T32=T.astype(np.float32))
    F0, Cb, Kb = BF(d); Cw, B0 = BF.to_dense(d, F0, Cb, Kb)
    nonfinite_beliefs = int(sum((~np.isfinite(b)).any(1).sum() for b in B0)); walks_hit = int(sum((~np.isfinite(b)).any() for b in B0))
    Dt = fb.calibrate(Cw); mean, per, nst = bk.openloop(d, Dt, B0)
    return dict(zip(map(str, sb.H), mean.tolist())), dict(starts=nst, nonfinite_start_beliefs=nonfinite_beliefs, walks_with_nonfinite_beliefs=walks_hit,
                                                          nonfinite_calibration_counts=int((~np.isfinite(Cw)).sum()))


for arm, tensor, run, key in JOBS:
    for step in STEPS:
        f = OUT / f"{arm}__{tensor}__{step}.json"
        if f.exists():
            continue
        T = np.load(run / f"iteration={step}.npz")[key].astype(np.float64); t0 = time.perf_counter()
        rec = dict(arm=arm, tensor=tensor, step=step, source=str(run / f"iteration={step}.npz"), key=key, exact_zeros=int((T == 0).sum()),
                   min_entry=float(T.min()), failures=[])
        try:
            r, bad = full(T, step); rec.update(r); rec["failures"] += [f"full: non-finite {q}" for q in bad]
        except Exception as e:
            rec["failures"].append(f"full: {type(e).__name__}: {str(e)[:300]}"); rec["full_traceback"] = traceback.format_exc()[-1500:]
        try:
            ol, info = openloop(T); rec["openloop"] = ol; rec["openloop_info"] = info
            if info["nonfinite_start_beliefs"] or info["nonfinite_calibration_counts"] or not all(np.isfinite(v) for v in ol.values()):
                rec["failures"].append(f"open-loop: zero-probability evidence ({info['nonfinite_start_beliefs']} start beliefs in {info['walks_with_nonfinite_beliefs']} walks non-finite)")
        except Exception as e:
            rec["failures"].append(f"open-loop: {type(e).__name__}: {str(e)[:300]}")
        rec["seconds"] = time.perf_counter() - t0
        f.write_text(json.dumps(rec, indent=1))
        print(arm, tensor, step, {q: round(rec[q], 4) for q in ("heldout_similarity", "heldout_nll_bits", "interior_purity") if q in rec},
              {h: round(v, 4) for h, v in rec.get("openloop", {}).items() if h in ("0", "8", "64")}, rec["failures"], f"{rec['seconds']:.0f}s", flush=True)
