"""Full-decoder evaluation (room_eval's canonical / consolidation / leave_one_walk_in) of the teacher-only-pseudocount run:
every retained student checkpoint, plus the final teacher. Failures (e.g. zero-probability test transitions) are recorded."""
import json, sys, time, os, traceback
from pathlib import Path
import numpy as np
ROOT = next(_p for _p in Path(__file__).resolve().parents if (_p / "pyproject.toml").exists()); sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts/em_prob"), str(ROOT / "scripts")]
os.chdir(ROOT)
import room_eval as re_
HERE = Path(__file__).resolve().parent; ORIG = ROOT / "results/diagnostics/capacity_fp32/L23_n5000/seed=7"; RUN = HERE / (sys.argv[1] if len(sys.argv) > 1 else "run"); OUT = sys.argv[2] if len(sys.argv) > 2 else "teacher_kappa_eval.json"
P = dict(np.load(ORIG / "problem.npz")); walks, gt, source = re_.walk_context(int(P["level"]), ROOT / "results/diagnostics/capacity_fp32"); n_train = len(P["a"])
rows = []
jobs = [(int(f.stem.split("=")[1]), "student", f) for f in RUN.glob("iteration=*.npz")]; jobs = sorted(jobs) + [(20000, "teacher", RUN / "iteration=20000.npz")]
for k, which, f in jobs:
    T = np.load(f)["T" if which == "student" else "R"].astype(np.float64); t0 = time.perf_counter()
    try:
        row, record, decoded = re_.canonical(T, "hl080", P, walks, gt, source, k, n_train, "full")
        cons = re_.consolidation(T, P, walks, gt, decoded); h = re_.leave_one_walk_in(T, P, walks, gt, decoded)["stats"]
        r = dict(step=k, tensor=which, heldout_similarity=h["heldout_similarity"]["mean"], heldout_nll_bits=row["heldout_nll_bits"], S_TV_A=row["S_TV_A"],
                 purity=row["purity"], interior_purity=row["interior_purity"], S_corrected=cons["S_corrected"], clones_per_cell=cons["clones_per_cell"],
                 recovered=bool(h["heldout_similarity"]["mean"] >= 0.95), zero_entries=int((T == 0).sum()))
    except Exception as e:
        r = dict(step=k, tensor=which, failed=f"{type(e).__name__}: {str(e)[:300]}", zero_entries=int((T == 0).sum()))
    rows.append(r); print({q: round(v, 4) if isinstance(v, float) else v for q, v in r.items()}, f"{time.perf_counter() - t0:.1f}s", flush=True)
(HERE / OUT).write_text(json.dumps(dict(decoder="full (shared)", walk_cache=str(source), recovery="held-out similarity >= 0.95", rows=rows), indent=1))
