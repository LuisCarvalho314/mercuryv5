"""Full-decoder evaluation at every retained checkpoint (room_eval's own canonical / consolidation / leave_one_walk_in)
for: the original nll and hl080 runs of L23_n5000 seed 7, and nll initialised from hl080's final tensor (5,000 iterations)."""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = next(_p for _p in Path(__file__).resolve().parents if (_p / "pyproject.toml").exists()); sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts/em_prob"), str(ROOT / "scripts")]
import os; os.chdir(ROOT)
import room_eval as re_
HERE = Path(__file__).resolve().parent; ORIG = ROOT / "results/diagnostics/capacity_fp32/L23_n5000/seed=7"; SW = HERE / "L23_n5000/seed=7"
P = dict(np.load(ORIG / "problem.npz")); walks, gt, source = re_.walk_context(int(P["level"]), ROOT / "results/diagnostics/capacity_fp32"); n_train = len(P["a"])
out = {}
for name, run, arm in (("SSL (HL 80)", ORIG / "runs/hl080", "hl080"), ("Conventional EM", ORIG / "runs/nll", "nll"), ("Conventional EM after SSL", SW / "runs/nll", "nll")):
    rows = []
    for f in sorted(run.glob("iteration=*.npz"), key=lambda f: int(f.stem.split("=")[1])):
        k = int(f.stem.split("=")[1]); T = np.load(f)["T"].astype(np.float64); t0 = time.perf_counter()
        row, record, decoded = re_.canonical(T, arm, P, walks, gt, source, k, n_train, "full")
        cons = re_.consolidation(T, P, walks, gt, decoded); h = re_.leave_one_walk_in(T, P, walks, gt, decoded)["stats"]
        rows.append(dict(step=k, heldout_similarity=h["heldout_similarity"]["mean"], heldout_unmatched=h["heldout_unmatched_mass"]["mean"],
                         S_TV_A=row["S_TV_A"], heldout_nll_bits=row["heldout_nll_bits"], purity=row["purity"], interior_purity=row["interior_purity"],
                         state_coverage=row["state_coverage"], S_corrected=cons["S_corrected"], clones_per_cell=cons["clones_per_cell"],
                         recovered=bool(h["heldout_similarity"]["mean"] >= 0.95)))
        print(name, k, {q: round(v, 4) if isinstance(v, float) else v for q, v in rows[-1].items()}, f"{time.perf_counter() - t0:.1f}s", flush=True)
    out[name] = rows
hist = [json.loads(l) for l in (SW / "runs/nll/history.jsonl").read_text().splitlines() if l.strip()]
out["train_nll_switched"] = [dict(iteration=r["iteration"], nll=r.get("nll")) for r in hist]
(HERE / "switch_eval.json").write_text(json.dumps(dict(decoder="full (shared)", walk_cache=str(source), recovery="held-out similarity >= 0.95", runs=out), indent=1))
