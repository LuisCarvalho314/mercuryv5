"""Dense structural evaluation around recovery: canonical evaluation-v5 under the common full decoder at the dense
checkpoints (runs/<arm>/dense/iteration=K.npz, every 250 iterations to 5,000) of a run.

Only the dense checkpoints inside the recovery transition are evaluated: strictly between the last retained
checkpoint with full-decoder S_TV_A < 0.99 and the first with S_TV_A >= 0.99 (none for a run that never recovers;
--all evaluates every dense checkpoint). Same walks, ground truth, decoder and canonical metrics as room_eval.py (room_eval.canonical with decoder="full"); no
held-out leave-one-walk-in (final checkpoint only, as before). Output eval/<arm>/dense_full/canonical.json, merged with
the retained checkpoints' full-decoder rows (eval/<arm>/ for nll, eval/<arm>/cross_decoder=full/ otherwise) into a
single sorted trajectory with recovery = first step with S_TV_A >= 0.99.

PYTHONPATH=.:src .venv/bin/python scripts/em_prob/fr_dense_eval.py --problem <dir> --arm adaptive_geodesic_hl020
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import room_eval as re_  # noqa: E402

THRESHOLD = 0.99


def main():
    p = argparse.ArgumentParser(); p.add_argument("--problem", required=True); p.add_argument("--arm", required=True)
    p.add_argument("--all", action="store_true"); args = p.parse_args()
    pd = Path(args.problem).resolve(); P = dict(np.load(pd / "problem.npz")); arm = args.arm
    walks, gt, source = re_.walk_context(int(P["level"]), pd.parents[1])
    run = pd / "runs" / arm; out = pd / "eval" / arm / "dense_full"; out.mkdir(parents=True, exist_ok=True)
    n_train = len(P["a"])
    rows = json.loads((out / "canonical.json").read_text())["rows"] if (out / "canonical.json").exists() else []
    have = {r["step"] for r in rows}
    retained_dir = pd / "eval" / arm if re_.matched_decoder(arm) == "full" else pd / "eval" / arm / "cross_decoder=full"
    retained = json.loads((retained_dir / "canonical.json").read_text())["rows"]
    hit = next((r["step"] for r in retained if r["S_TV_A"] >= THRESHOLD), None)
    lo = max((r["step"] for r in retained if hit is not None and r["step"] < hit), default=0)
    for f in sorted(run.glob("dense/iteration=*.npz"), key=lambda f: int(f.stem.split("=")[1])):
        k = int(f.stem.split("=")[1])
        if k in have or not (args.all or (hit is not None and lo < k < hit)):
            continue
        T = np.load(f)["T"].astype(np.float64)
        row, _, _ = re_.canonical(T, arm, P, walks, gt, source, k, n_train, "full"); rows.append(dict(row, decoder="full", source="dense"))
        (out / "canonical.json").write_text(json.dumps(dict(walk_cache=source, decoder="full", rows=sorted(rows, key=lambda r: r["step"])), indent=1))
    traj = sorted([dict(r, source="dense") for r in rows] + [dict(r, source="retained") for r in retained], key=lambda r: r["step"])
    rec = next((r["step"] for r in traj if r["S_TV_A"] >= THRESHOLD), None)
    summary = dict(arm=arm, decoder="full", threshold=THRESHOLD, recovery_step=rec, retained_recovery_step=hit, dense_window=[lo, hit],
                   trajectory=[dict(step=r["step"], S_TV_A=r["S_TV_A"], interior_purity=r["interior_purity"], source=r["source"]) for r in traj])
    (out / "trajectory.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(dict(arm=arm, recovery_step=rec, S_TV_A={r["step"]: round(r["S_TV_A"], 3) for r in traj if r["step"] <= 5000})))


if __name__ == "__main__":
    main()
