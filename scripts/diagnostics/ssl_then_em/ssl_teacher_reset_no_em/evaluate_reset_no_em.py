"""Full-decoder evaluation (room_eval's canonical / consolidation / leave_one_walk_in) of conventional EM initialised from
the SSL (hl080) tensor at iteration 1000; the original trajectories are reused from ../switch_eval.json."""
import json, sys, time, os
from pathlib import Path
import numpy as np
ROOT = next(_p for _p in Path(__file__).resolve().parents if (_p / "pyproject.toml").exists()); sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts/em_prob"), str(ROOT / "scripts")]
os.chdir(ROOT)
import room_eval as re_
HERE = Path(__file__).resolve().parent; ORIG = ROOT / "results/diagnostics/capacity_fp32/L23_n5000/seed=7"; RUN = HERE / "L23_n5000/seed=7/runs/hl080"
P = dict(np.load(ORIG / "problem.npz")); walks, gt, source = re_.walk_context(int(P["level"]), ROOT / "results/diagnostics/capacity_fp32"); n_train = len(P["a"])
rows = []
for f in sorted(RUN.glob("iteration=*.npz"), key=lambda f: int(f.stem.split("=")[1])):
    k = int(f.stem.split("=")[1]); T = np.load(f)["T"].astype(np.float64); t0 = time.perf_counter()
    row, record, decoded = re_.canonical(T, "hl080", P, walks, gt, source, k, n_train, "full")
    cons = re_.consolidation(T, P, walks, gt, decoded); h = re_.leave_one_walk_in(T, P, walks, gt, decoded)["stats"]
    rows.append(dict(step=k, heldout_similarity=h["heldout_similarity"]["mean"], heldout_unmatched=h["heldout_unmatched_mass"]["mean"],
                     S_TV_A=row["S_TV_A"], heldout_nll_bits=row["heldout_nll_bits"], purity=row["purity"], interior_purity=row["interior_purity"],
                     state_coverage=row["state_coverage"], S_corrected=cons["S_corrected"], clones_per_cell=cons["clones_per_cell"],
                     recovered=bool(h["heldout_similarity"]["mean"] >= 0.95)))
    print(k, {q: round(v, 4) if isinstance(v, float) else v for q, v in rows[-1].items()}, f"{time.perf_counter() - t0:.1f}s", flush=True)
hist = [json.loads(l) for l in (RUN / "history.jsonl").read_text().splitlines() if l.strip()]
(HERE / "reset_no_em_eval.json").write_text(json.dumps(dict(decoder="full (shared)", walk_cache=str(source), branch="SSL 1000 -> SSL with teacher reset to its own student (no EM)", cumulative="1000 + run iteration",
    recovery="held-out similarity >= 0.95", rows=rows, train_nll=[dict(iteration=r["iteration"], nll=r["nll"]) for r in hist]), indent=1))
