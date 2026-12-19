"""Summaries and figures for the free-energy analysis (fe_analysis.py outputs), level 23, 10,000 transitions.

Structural information comes only from existing evaluations: canonical S_TV^A under the common full decoder
(eval/<arm>/cross_decoder=full, or eval/nll), the dense recovery-window rows (eval/<arm>/dense_full) where present,
held-out leave-one-walk-in similarity (final checkpoint), training-stream I_norm and clone statistics (assignment.jsonl,
retained checkpoints), converged_at (done.json). Existing definitions: recovery = first evaluated checkpoint with
S_TV^A >= 0.99 (censored otherwise); plateau = first retained checkpoint with I_norm within 0.01 of its final value;
convergence = converged_at. Phase boundaries used here (the first is a new operational definition, flagged as such):
  P1 symmetry breaking   [0, b1): b1 = first iteration with student posterior entropy H_sC <= 0.9 H_sC(0)
  P2 differentiation     [b1, b2): b2 = recovery iteration, or the plateau iteration for runs that do not recover
  P3 recovery / plateau  [b2, b3): b3 = converged_at (or the last analysed iteration)
  P4 terminal            [b3, end)
Per-iteration decompositions exist for every iteration < 5,000 and every 50th after; sums over P3/P4 beyond 5,000 use
the sampled rows times 50 and are flagged 'sampled'.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "results/diagnostics/em_rooms/L23_n10000"; FE = ROOT / "results/diagnostics/em_rooms/free_energy"
FIG = FE / "figures"
KEY = ["nll", "oracle", "hl080", "geo_hl080", "fr_step", "fr_step_arith", "movement_stability_arithmetic",
       "movement_stability_geodesic", "movement_distance_arithmetic_unbounded"]
LABEL = dict(nll="conventional EM", oracle="oracle", hl080="arith EMA hl080", geo_hl080="geo EMA hl080", fr_step="geo FR-step",
             fr_step_arith="arith FR-step", movement_stability_arithmetic="stability arith", movement_stability_geodesic="stability geo",
             movement_distance_arithmetic_unbounded="distance unbounded")
TOL = 1e-15


def structure(seed, arm):
    pd = E / f"seed={seed}"; ev = pd / "eval" / arm
    full = ev if arm == "nll" else ev / "cross_decoder=full"
    rows = json.loads((full / "canonical.json").read_text())["rows"] if (full / "canonical.json").exists() else []
    dense = json.loads((ev / "dense_full/trajectory.json").read_text())["trajectory"] if (ev / "dense_full/trajectory.json").exists() else []
    S = {r["step"]: r["S_TV_A"] for r in rows}; S.update({r["step"]: r["S_TV_A"] for r in dense})
    steps = sorted(S); rec = next((k for k in steps if S[k] >= 0.99), None)
    A = [json.loads(l) for l in (pd / "runs" / arm / "assignment.jsonl").open()]
    fin = A[-1]["I_norm"]; plateau = next(a["iteration"] for a in A if abs(a["I_norm"] - fin) <= 0.01)
    done = json.loads((pd / "runs" / arm / "done.json").read_text())
    def ho(d):
        f = d / "heldout_loo.json"; return json.loads(f.read_text())["stats"]["heldout_similarity"]["mean"] if f.exists() else None
    return dict(S=S, steps=steps, recovery=rec, plateau=plateau, converged=done.get("converged_at"),
                heldout_full=ho(full), clone_util={r["step"]: r["clone_utilisation"] for r in rows},
                I_norm={a["iteration"]: a["I_norm"] for a in A}, final_S=S[max(steps)] if steps else None)


def load(seed, arm):
    f = FE / f"seed={seed}/{arm}_iter.npz"
    if not f.exists():
        return None
    z = dict(np.load(f)); sch = [json.loads(l) for l in (FE / f"seed={seed}/{arm}_sched.jsonl").open()]
    hist = [json.loads(l) for l in (E / f"seed={seed}/runs/{arm}/history.jsonl").open()]
    cum_s = np.cumsum([h["step_fr"] / np.sqrt(160) for h in hist])                    # D_FR student path (exact conversion)
    return dict(z=z, sched=sch, cum_student=cum_s, st=structure(seed, arm))


def phases(d):
    z = d["z"]; it = z["iteration"].astype(int); st = d["st"]
    b1 = int(it[np.argmax(z["H_sC"] <= 0.9 * z["H_sC"][0])]) if (z["H_sC"] <= 0.9 * z["H_sC"][0]).any() else int(it[-1])
    b2 = st["recovery"] if st["recovery"] is not None else st["plateau"]; b2 = max(b2, b1)
    b3 = st["converged"] if st["converged"] is not None else int(it[-1]) + 1; b3 = max(b3, b2)
    return [("P1 symmetry breaking", 0, b1), ("P2 differentiation", b1, b2), ("P3 recovery/plateau", b2, b3), ("P4 terminal", b3, 10 ** 9)]


def phase_summary(d):
    z = d["z"]; it = z["iteration"].astype(int); w = np.where(it < 5000, 1., 50.)
    ds = z["F01"] - z["F00"]; dS = z["S01"] - z["S00"]; dt = z["F11"] - z["F01"]; G = z["F00"] - z["S00"]
    At = np.where(z["M_t"] > 1e-12, z["Rec_t_L"] / np.where(z["M_t"] > 1e-12, z["M_t"], 1.), np.nan)
    out = []
    for name, lo, hi in phases(d):
        m = (it >= lo) & (it < hi)
        if not m.any():
            out.append(dict(phase=name, start=lo, end=hi, n=0)); continue
        i0 = np.flatnonzero(m)[0]; i1 = np.flatnonzero(m)[-1]
        mean = lambda v: float(np.nanmean(v[m]))
        out.append(dict(phase=name, start=lo, end=min(hi, int(it[-1]) + 1), n=int(m.sum()), sampled=bool((it[m] >= 5000).any()),
                        S_start=float(z["S00"][i0]), S_end=float(z["S00"][i1]), G_start=float(G[i0]), G_end=float(G[i1]), G_mean=mean(G),
                        H_tL_start=float(z["H_tL"][i0]), H_tL_end=float(z["H_tL"][i1]),
                        G_info=mean(z["G_info"]), G_lag=mean(z["G_lag"]), G_int=mean(z["G_int"]),
                        dF_student=float((ds * w)[m].sum()), dS_student=float((dS * w)[m].sum()), dG_student=float(((ds - dS) * w)[m].sum()),
                        dF_teacher=float((dt * w)[m].sum()), teacher_tighten=float((dt[m] < -TOL).mean()), teacher_loosen=float((dt[m] > TOL).mean()),
                        student_increase=float((ds[m] > TOL).mean()), M_s=mean(z["M_s"]), M_t=mean(z["M_t"]),
                        Rec_s_C=mean(z["Rec_s_C"]), Rec_t_L=mean(z["Rec_t_L"]), A_t_median=float(np.nanmedian(At[m])) if np.isfinite(At[m]).any() else None,
                        param_sep=mean(z["param_sep"]), post_sep=mean(z["post_sep"])))
    return out


def run_summary(seed, arm, d):
    z = d["z"]; st = d["st"]; s_end = d["sched"][-1]; it = z["iteration"].astype(int)
    ds = z["F01"] - z["F00"]; dt = z["F11"] - z["F01"]
    seq_k = {r["iteration"]: r for r in d["sched"]}
    return dict(seed=seed, arm=arm, recovered=(st["recovery"] is not None) if st["steps"] else None,   # None: no structural evaluation exists recovery=st["recovery"], plateau=st["plateau"],
                converged=st["converged"], final_S_TV_A=st["final_S"], heldout_full=st["heldout_full"],
                final=dict(train={k: s_end["train"][k] for k in ("F", "S", "G", "G_info", "G_lag", "G_int", "H_tL", "H_sC")},
                           heldout={k: s_end["heldout"][k] for k in ("F", "S", "G", "G_info", "G_lag", "G_int", "H_tL", "H_sC")},
                           G_seq_per_transition=s_end["train_seq"]["G_seq"] / s_end["n_train"],
                           heldout_G_seq_per_transition=s_end["heldout_seq"]["G_seq"] / s_end["n_heldout"], prior=s_end["prior"]),
                identity_max_err=dict(
                    F_vs_S_plus_G=max(abs(r["train"]["S"] + r["train"]["G"] - r["train"]["F"]) for r in d["sched"]),
                    joint_vs_kl=max(abs(r["train"]["F_joint"] - r["train"]["F"]) for r in d["sched"]),
                    logged=max((abs(r["logged"]["total"] - r["train"]["F"]) for r in d["sched"] if "logged" in r), default=None),
                    numpy=max((abs(r["numpy"]["F_joint"] - r["train"]["F"]) for r in d["sched"] if "numpy" in r), default=None),
                    factorial=max(abs(r["train"]["G_info"] + r["train"]["G_lag"] + r["train"]["G_int"] - r["train"]["G"]) for r in d["sched"]),
                    dS_teacher=float(np.abs(z["S11"] - z["S01"]).max()),
                    chain=float(np.abs(z["F11"][:-1] - z["F00"][1:])[np.diff(it) == 1].max())),
                teacher_loosen_frac=float((dt > TOL).mean()), teacher_tighten_frac=float((dt < -TOL).mean()),
                student_increase_frac=float((ds > TOL).mean()), phases=phase_summary(d))


def figures(D):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    arms = [a for a in KEY if any((s, a) in D for s in range(3))]
    ls = {0: "-", 1: "--", 2: ":"}
    col = lambda rec: "#2a6fdb" if rec else "#d9822b"

    def grid(title, fname, panels, xlog=True, x="iter"):
        fig, ax = plt.subplots(len(panels), len(arms), figsize=(2.6 * len(arms), 2.2 * len(panels)), sharex=(x == "iter"), sharey="row", squeeze=False)
        for j, a in enumerate(arms):
            ax[0, j].set_title(LABEL[a], fontsize=8)
            for s in range(3):
                d = D.get((s, a))
                if d is None:
                    continue
                z = d["z"]; it = z["iteration"]; xx = it + 1 if x == "iter" else d["cum_student"][it.astype(int)]
                for i, (lab, fn) in enumerate(panels):
                    ax[i, j].plot(xx, fn(z), ls[s], color=col(d["st"]["recovery"] is not None), lw=1, label=f"seed {s}")
                    if d["st"]["recovery"] is not None and x == "iter":
                        ax[i, j].axvline(d["st"]["recovery"] + 1, color="#2e9e5b", lw=.6, ls=ls[s])
            for i, (lab, _) in enumerate(panels):
                if xlog:
                    ax[i, j].set_xscale("log")
                ax[i, j].grid(alpha=.25); ax[i, 0].set_ylabel(lab, fontsize=8); ax[i, j].tick_params(labelsize=6)
        ax[-1, 0].set_xlabel("iteration + 1" if x == "iter" else "cumulative student D_FR", fontsize=8)
        fig.suptitle(title + "  (blue = recovered, orange = not; line style = seed; green line = recovery)", fontsize=9)
        fig.tight_layout(); fig.savefig(FIG / fname, dpi=120); plt.close(fig)

    G = lambda z: z["F00"] - z["S00"]
    grid("1 Free-energy decomposition (training stream, nats / transition)", "1_free_energy.png",
         [("F", lambda z: z["F00"]), ("S (surprisal)", lambda z: z["S00"]), ("G (gap)", G)])
    grid("1b Free-energy decomposition vs cumulative student Fisher-Rao path", "1b_free_energy_vs_path.png",
         [("F", lambda z: z["F00"]), ("S", lambda z: z["S00"]), ("G", G)], xlog=False, x="path")
    grid("2 Joint update dynamics: cumulative student and teacher contributions", "2_joint_updates.png",
         [("cum dF student", lambda z: np.cumsum(z["F01"] - z["F00"])), ("cum dF teacher", lambda z: np.cumsum(z["F11"] - z["F01"])),
          ("dF teacher / |dF student|", lambda z: (z["F11"] - z["F01"]) / np.maximum(np.abs(z["F01"] - z["F00"]), 1e-12))])
    grid("3 Sources of asymmetry: G_info, G_lag, interaction", "3_asymmetry.png",
         [("G_info", lambda z: z["G_info"]), ("G_lag", lambda z: z["G_lag"]), ("G_int (signed)", lambda z: z["G_int"])])
    grid("4 Recognition geometry: teacher parameter vs posterior displacement", "4_recognition_geometry.png",
         [("M_tau (param D_FR)", lambda z: z["M_t"]), ("R_tau (posterior FR)", lambda z: z["Rec_t_L"]),
          ("A_tau = R/M", lambda z: np.where(z["M_t"] > 1e-12, z["Rec_t_L"] / np.where(z["M_t"] > 1e-12, z["M_t"], 1), np.nan)),
          ("A_s = R_s/M_s", lambda z: np.where(z["M_s"] > 1e-12, z["Rec_s_C"] / np.where(z["M_s"] > 1e-12, z["M_s"], 1), np.nan))])
    grid("7 Teacher and student posterior entropy", "7_entropy.png",
         [("H teacher (tau,L)", lambda z: z["H_tL"]), ("H student filter (s,C)", lambda z: z["H_sC"]), ("H student smoother (s,L)", lambda z: z["H_sL"])])

    # 5 structural discovery: canonical S_TV^A with G and G_lag at evaluated checkpoints
    fig, ax = plt.subplots(2, len(arms), figsize=(2.6 * len(arms), 4.6), squeeze=False, sharey="row")
    for j, a in enumerate(arms):
        ax[0, j].set_title(LABEL[a], fontsize=8)
        for s in range(3):
            d = D.get((s, a))
            if d is None:
                continue
            z = d["z"]; it = z["iteration"].astype(int); st = d["st"]; ks = [k for k in st["steps"] if k < it[-1]]
            idx = [np.searchsorted(it, k) for k in ks]
            ax[0, j].plot([G(z)[i] for i in idx], [st["S"][k] for k in ks], ls[s] + "o", ms=3, color=col(st["recovery"] is not None))
            ax[1, j].plot([z["G_lag"][i] for i in idx], [st["S"][k] for k in ks], ls[s] + "o", ms=3, color=col(st["recovery"] is not None))
        ax[0, j].grid(alpha=.25); ax[1, j].grid(alpha=.25); ax[0, j].set_xlabel("G", fontsize=7); ax[1, j].set_xlabel("G_lag", fontsize=7)
    ax[0, 0].set_ylabel("canonical S_TV^A", fontsize=8); ax[1, 0].set_ylabel("canonical S_TV^A", fontsize=8)
    fig.suptitle("5 Structural discovery: variational gap and lag at evaluated checkpoints vs canonical S_TV^A", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "5_structural.png", dpi=120); plt.close(fig)

    # 6 phase portraits S vs G coloured by log iteration
    fig, ax = plt.subplots(3, len(arms), figsize=(2.6 * len(arms), 6.6), squeeze=False, sharex=False, sharey=True)
    for j, a in enumerate(arms):
        ax[0, j].set_title(LABEL[a], fontsize=8)
        for s in range(3):
            d = D.get((s, a))
            if d is None:
                continue
            z = d["z"]; sc = ax[s, j].scatter(G(z), z["S00"], c=np.log10(z["iteration"] + 1), s=2, cmap="viridis", vmin=0, vmax=4.3)
            ax[s, j].set_yscale("log"); ax[s, j].set_xscale("log"); ax[s, j].set_xlim(5e-4, 3); ax[s, j].grid(alpha=.25)
            ax[s, j].text(.02, .9, f"seed {s} {'rec' if d['st']['recovery'] is not None else 'fail'}", transform=ax[s, j].transAxes, fontsize=6)
    for s in range(3):
        ax[s, 0].set_ylabel("S", fontsize=8)
    ax[-1, 0].set_xlabel("G (log)", fontsize=8); fig.colorbar(sc, ax=ax, shrink=.6, label="log10(iteration + 1)")
    fig.suptitle("6 Phase portraits: surprisal vs variational gap", fontsize=9); fig.savefig(FIG / "6_phase_portraits.png", dpi=120); plt.close(fig)

    # 8 paired comparisons: same seed, recovered vs failed key arms
    pairs = [(a, b) for a in ("hl080", "geo_hl080", "fr_step", "fr_step_arith", "movement_stability_arithmetic", "movement_stability_geodesic")
             for b in ("hl080", "geo_hl080", "fr_step", "fr_step_arith", "movement_stability_arithmetic", "movement_stability_geodesic") if a < b]
    rows = []
    for s in range(3):
        for a, b in pairs:
            da, db = D.get((s, a)), D.get((s, b))
            if da is None or db is None or (da["st"]["recovery"] is None) == (db["st"]["recovery"] is None):
                continue
            r_, f_ = (da, db) if da["st"]["recovery"] is not None else (db, da)
            rows.append((s, r_, f_, a if r_ is da else b, b if r_ is da else a))
    if rows:
        fig, ax = plt.subplots(len(rows), 4, figsize=(13, 2.0 * len(rows)), squeeze=False, sharex=True)
        for i, (s, r_, f_, an, bn) in enumerate(rows):
            for j, (lab, fn) in enumerate([("F", lambda z: z["F00"]), ("G", G), ("G_lag", lambda z: z["G_lag"]), ("H teacher", lambda z: z["H_tL"])]):
                for d, c in ((r_, "#2a6fdb"), (f_, "#d9822b")):
                    ax[i, j].plot(d["z"]["iteration"] + 1, fn(d["z"]), color=c, lw=1)
                ax[i, j].set_xscale("log"); ax[i, j].grid(alpha=.25); ax[i, j].tick_params(labelsize=6)
                rec = r_["st"]["recovery"]; ax[i, j].axvline(rec + 1, color="#2e9e5b", lw=.7)
                ax[0, j].set_title(lab, fontsize=8)
            ax[i, 0].set_ylabel(f"s{s}: {LABEL[an]} (blue)\nvs {LABEL[bn]}", fontsize=6)
        fig.suptitle("8 Seed-matched recovered (blue) vs failed (orange); green = recovery of the blue run", fontsize=9)
        fig.tight_layout(); fig.savefig(FIG / "8_paired.png", dpi=120); plt.close(fig)


def main():
    D = {}
    for s in range(3):
        for f in sorted((FE / f"seed={s}").glob("*_iter.npz")):
            a = f.name[:-len("_iter.npz")]
            try:
                D[(s, a)] = load(s, a)
            except Exception as e:                                    # missing structural evaluation etc.
                print("skip", s, a, repr(e))
    S = [run_summary(s, a, d) for (s, a), d in sorted(D.items())]
    (FE / "summary.json").write_text(json.dumps(S, indent=1))
    print(f"{len(S)} runs summarised -> {FE / 'summary.json'}")
    if "--no-figures" not in sys.argv:
        figures(D); print("figures ->", FIG)


if __name__ == "__main__":
    main()
