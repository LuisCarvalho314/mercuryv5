"""Analysis B: probabilistic changes across CONSECUTIVE saved checkpoints of one training arm.

Sources
  em    results/diagnostics/em_prob_space_l23/runs/<arm>   genuine full-batch EM trajectories (19,999 transitions)
  adam  the existing Adam mechanism / transverse runs (5k prefix; historical references, not EM trajectories)
All posterior quantities use the arm's OWN training sequence and full-sequence inference.

Per checkpoint k: training NLL, structural / held-out metrics (metrics.Metrics), and (teacher arms) student-teacher
divergences: trajectory KL both ways, marginal KL, Fisher-Rao.
Per interval (k_prev -> k): prob_core.summary(student_prev, student_k) (trajectory KL both directions, marginal,
pairwise, NLL difference, uniform / occupancy-weighted FR and row TV), metric changes, the same for the teacher, all
also divided by the interval length (iterations). Intervals between non-adjacent saved checkpoints aggregate several
updates and are labelled with their length; they are never presented as single updates.
Cached and resumable: <out>/evolution/<source>_<arm>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "scripts")]
import em_core as ec  # noqa: E402
import metrics as mt  # noqa: E402
import prob_core as pc  # noqa: E402

OUT = ROOT / "results/diagnostics/em_prob_space_l23"
RUNS = dict(em="runs", grad="runs_grad")   # grad: train_grad.py (GradCSCG, Adam on logits, 20k)
MECH = ROOT / "results/diagnostics/jepa_mechanism_l23/runs"
TRANS = ROOT / "results/diagnostics/transverse_intervention_l23/runs"
ADAM = dict(nll=MECH / "nll", hl040=MECH / "jepa", hl080=MECH / "hl080", hl160=MECH / "hl160", imm=MECH / "ema000",
            oracle=TRANS / "ofull")
SCALAR = ("canonical_tv", "heldout_tv", "soft_tv", "heldout_nll_bits", "heldout_purity", "heldout_localisation",
          "I_norm", "eff18", "near_unused")


def softmax(W):
    e = np.exp(W - W.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)


def load(source, arm, it):
    if source in ("em", "grad"):
        z = np.load(OUT / RUNS[source] / arm / f"iteration={it}.npz"); return z["T"], z["R"]
    z = np.load(ADAM[arm] / "seed=0" / f"iteration={it}.npz")
    R = z["teacher"] if "teacher" in z.files else None
    if R is not None and not np.allclose(R.sum(-1), 1, atol=1e-8):
        R = None
    return softmax(z["W"]), R


def iterations(source, arm):
    d = OUT / RUNS[source] / arm if source in RUNS else ADAM[arm] / "seed=0"
    return sorted(int(f.stem.split("=")[1]) for f in d.glob("iteration=*.npz"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--source", required=True); ap.add_argument("--arm", required=True)
    ap.add_argument("--max-iteration", type=int, default=None); args = ap.parse_args()
    P = np.load(OUT / "problem_seed=0.npz"); n_obs = len(P["x"]) if args.source in ("em", "grad") else 5000
    x, a, pos = P["x"][:n_obs], P["a"][:n_obs - 1], P["pos"][:n_obs]
    E = ec.EM(ec.layout(x, a, P["clone_obs"])); M = mt.Metrics(P["clone_obs"], x, a, pos, P["sym_of_pos"])
    f = OUT / "evolution" / f"{args.source}_{args.arm}.json"; f.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(f.read_text()) if f.exists() else []
    done = {r["iteration"] for r in rows}
    its = [i for i in iterations(args.source, args.arm) if args.max_iteration is None or i <= args.max_iteration]
    prev = None; t0 = time.perf_counter()
    for k, it in enumerate(its):
        if it in done and (k + 1 < len(its) and its[k + 1] in done):
            prev = None; continue
        T, R = load(args.source, args.arm, it)
        S = pc.Post(E, T)
        if it in done:
            prev = (it, S, T, R, None, next(r for r in rows if r["iteration"] == it)); continue
        row = dict(iteration=it, train_nll=-S.loglik / E.n, **M.all(T))
        RP = None
        if R is not None and not (args.source in ("em", "grad") and args.arm == "nll"):
            RP = pc.Post(E, R)
            row["teacher"] = dict(train_nll=-RP.loglik / E.n, traj_kl_student_teacher=pc.trajectory_kl(S, RP) / E.n,
                                  traj_kl_teacher_student=pc.trajectory_kl(RP, S) / E.n,
                                  marginal_kl_teacher_student=pc.marginal_kl_fast(RP, S),
                                  fr_uniform=pc.fisher_rao(R, T), row_tv=pc.row_tv(R, T))
            if args.arm != "oracle":
                row["teacher"].update({k_: v for k_, v in M.all(R).items() if k_ in SCALAR})
        if prev is None and k > 0:
            pit = its[k - 1]; pT, pR = load(args.source, args.arm, pit); pS = pc.Post(E, pT)
            prow = next((r for r in rows if r["iteration"] == pit), None)
            pRP = pc.Post(E, pR) if (RP is not None and pR is not None) else None
            prev = (pit, pS, pT, pR, pRP, prow)
        if prev is not None:
            pit, pS, pT, pR, pRP, prow = prev; dt = it - pit
            st = pc.summary(pS, S); st.update(interval=dt, interval_start=pit)
            st["per_iteration"] = {k_: v / dt for k_, v in st.items() if isinstance(v, float)}
            if prow is not None:
                st["metric_change"] = {k_: row[k_] - prow[k_] for k_ in SCALAR + ("train_nll",) if row.get(k_) is not None and prow.get(k_) is not None}
            if RP is not None and pR is not None:
                if pRP is None:
                    pRP = pc.Post(E, pR)
                st["teacher_step"] = {k_: v for k_, v in pc.summary(pRP, RP).items()}
            row["step"] = st
        rows = [r for r in rows if r["iteration"] != it] + [row]; rows.sort(key=lambda r: r["iteration"])
        f.write_text(json.dumps(rows, default=float))
        prev = (it, S, T, R, RP, row)
        st = row.get("step", {})
        print(f"{args.source}/{args.arm} it {it}: nll {row['train_nll']:.4f} canon {row['canonical_tv']:.3f} heldout {row['heldout_tv']:.3f}"
              f" | step KL {st.get('traj_kl_ab_per_transition', float('nan')):.3g}/tr FR {st.get('fr_uniform', float('nan')):.3g}"
              f" | {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
