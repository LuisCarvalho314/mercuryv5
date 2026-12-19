"""Calibrate the Fisher-Rao teacher rules on the arithmetic hl080 reference (level 23, 10,000 transitions, seed 0).

Reference: runs/hl080_frlog = the existing hl080 run re-trained with per-iteration Fisher-Rao diagnostics only
(room_train.py; checkpoints must equal runs/hl080's exactly). Window: iterations k = 50 .. 1000 (fixed in advance).
  s_k = D_FR(T_k, T_{k+1})   u_k = D_FR(R_k, R_{k+1})   d_k = D_FR(R_k, T_{k+1})   l_k = D_FR(R_{k+1}, T_{k+1})
  delta = median l_k (fr_lag)   rho = median u_k (fr_step)   kappa_rel = sum u_k / sum s_k (fr_relative)
Writes scripts/em_prob/fr_teacher_config.json (frozen for all seeds) and the distributions to
results/diagnostics/em_rooms/fr_teacher/calibration.json. Not tuned on any recovery metric.

PYTHONPATH=.:src .venv/bin/python scripts/em_prob/fr_calibrate.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
REF = ROOT / "results/diagnostics/em_rooms/L23_n10000/seed=0/runs"
OUT = ROOT / "results/diagnostics/em_rooms/fr_teacher"
WINDOW = (50, 1000)
RETAIN = (0, 50, 100, 250, 500, 1000, 2000, 5000, 10000, 20000)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    repro = {}
    for k in RETAIN:
        a, b = np.load(REF / "hl080_frlog" / f"iteration={k}.npz"), np.load(REF / "hl080" / f"iteration={k}.npz")
        repro[k] = dict(T=float(np.abs(a["T"] - b["T"]).max()), R=float(np.abs(a["R"] - b["R"]).max()))
    assert all(v["T"] == 0 and v["R"] == 0 for v in repro.values()), repro
    H = [json.loads(l) for l in (REF / "hl080_frlog" / "history.jsonl").read_text().splitlines()]
    H0 = [json.loads(l) for l in (REF / "hl080" / "history.jsonl").read_text().splitlines()]
    assert all(h["nll"] == g["nll"] and h["total"] == g["total"] for h, g in zip(H, H0)) and len(H) == len(H0)
    w = [h for h in H if WINDOW[0] <= h["iteration"] <= WINDOW[1]]
    s, u, d, l = (np.array([h[f] for h in w]) for f in ("fr_student_step", "fr_teacher_step", "fr_sep_before", "fr_sep_after"))
    q = [0, .05, .25, .5, .75, .95, 1]
    dist = {name: dict(zip(map(str, q), np.quantile(x, q).tolist()), mean=float(x.mean()), n=len(x))
            for name, x in dict(s=s, u=u, d=d, l=l, u_over_s=u / s).items()}
    delta, rho, kappa_rel = float(np.median(l)), float(np.median(u)), float(u.sum() / s.sum())
    flags = [f"{n} = {v:.3g} is near zero" for n, v in (("delta", delta), ("rho", rho), ("kappa_rel", kappa_rel)) if v < 1e-6]
    cal = dict(reference="L23_n10000/seed=0 arithmetic hl080 (runs/hl080_frlog, identical to runs/hl080)", window=list(WINDOW),
               definitions=dict(delta="median l_k", rho="median u_k", kappa_rel="sum u_k / sum s_k"),
               reproduction_max_abs_diff=repro, distributions=dist, flags=flags,
               whole_run=dict(final_separation=H[-1]["fr_sep_after"], cum_student=H[-1]["fr_cum_student"],
                              cum_teacher=H[-1]["fr_cum_teacher"]))
    (OUT / "calibration.json").write_text(json.dumps(cal, indent=1))
    (HERE / "fr_teacher_config.json").write_text(json.dumps(dict(
        delta=delta, rho=rho, kappa_rel=kappa_rel,
        calibration=dict(reference=cal["reference"], window=list(WINDOW), definitions=cal["definitions"],
                         distance="D_FR = sqrt(mean over A x S action-conditioned rows of d_FR^2), uniform weights",
                         script="scripts/em_prob/fr_calibrate.py")), indent=1) + "\n")
    print(json.dumps(dict(delta=delta, rho=rho, kappa_rel=kappa_rel, flags=flags, reproduction="exact"), indent=1))
    for n, x in dist.items():
        print(f"{n:9s} " + "  ".join(f"q{k}={v:.3g}" for k, v in x.items() if k not in ("n",)))


if __name__ == "__main__":
    main()
