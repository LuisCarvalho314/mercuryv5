import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
H = Path(__file__).resolve().parent; B = json.load(open(H.parent / "ssl_then_em/switch_eval.json"))["runs"]
K = json.load(open(H / "teacher_kappa_eval.json"))["rows"]; S = [q for q in K if q["tensor"] == "student" and q["step"] > 0]; Tf = [q for q in K if q["tensor"] == "teacher"][0]
h = json.load(open(H / "run/history.json"))
K2 = json.load(open(H / "student_kappa_2e-5_eval.json"))["rows"]; S2 = [q for q in K2 if q["tensor"] == "student" and q["step"] > 0]; h2 = json.load(open(H / "run_student_kappa_2e-5/history.json"))
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9a9993", "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e"})
M = [("heldout_similarity", "Held-out transition similarity"), ("heldout_nll_bits", "Held-out observation NLL (bits)"), ("interior_purity", "Interior latent purity")]
f, ax = plt.subplots(1, 4, figsize=(19, 4.6), constrained_layout=True)
for a, (key, lab) in zip(ax, M):
    for name, col, ls, lab2 in (("SSL (HL 80)", "#0e3d7e", "-", "Shared κ = 2e-3 (baseline HL 80)"), ("Conventional EM", "#eb6834", "--", "Conventional EM")):
        rows = [q for q in B[name] if q["step"] > 0]
        a.plot([q["step"] for q in rows], [q[key] for q in rows], color=col, lw=2, ls=ls, marker="o", ms=4.5, mec="white", mew=1, label=lab2)
    a.plot([q["step"] for q in S], [q[key] for q in S], color="#519ced", lw=2, marker="s", ms=4.5, mec="white", mew=1, label="Student κ = 0, teacher κ = 2e-3")
    a.plot([q["step"] for q in S2], [q[key] for q in S2], color="#5b2a86", lw=2, ls=":", marker="^", ms=5, mec="white", mew=1, label="Student κ = 2e-5, teacher κ = 2e-3")
    a.scatter([20000], [Tf[key]], marker="*", s=90, color="#519ced", edgecolor="#0e3d7e", zorder=5, label="Student κ = 0: final teacher")
    if key == "heldout_similarity":
        a.axhline(0.95, color="#9a9993", lw=1, ls="-.")
    if key == "heldout_nll_bits":
        a.set_yscale("log")
    a.set_xscale("log"); a.set_xlabel("Training iteration (log scale)"); a.set_title(lab, loc="left", fontsize=9.5, color="#0b0b0b"); a.grid(color="#e1e0d9", lw=.7); a.set_axisbelow(True)
ax[0].legend(frameon=False, fontsize=8.5, loc="lower right")
b = [json.loads(l) for l in open((next(_p for _p in Path(__file__).resolve().parents if (_p / "pyproject.toml").exists()) / "results/diagnostics/capacity_fp32/L23_n5000/seed=7/runs/hl080/history.jsonl"))]
a = ax[3]
a.plot([max(r["iteration"], 1) for r in b], [r["nll"] for r in b], color="#0e3d7e", lw=2, marker="o", ms=4.5, mec="white", mew=1, label="Shared κ = 2e-3")
hh = [r for r in h if r["iteration"] in (0, 50, 100, 250, 500, 1000, 2000, 5000, 10000, 19999)]
a.plot([max(r["iteration"], 1) for r in hh], [r["nll"] for r in hh], color="#519ced", lw=2, marker="s", ms=4.5, mec="white", mew=1, label="Student κ = 0")
hh2 = [r for r in h2 if r["iteration"] in (0, 50, 100, 250, 500, 1000, 2000, 5000, 10000, 19999)]
a.plot([max(r["iteration"], 1) for r in hh2], [r["nll"] for r in hh2], color="#5b2a86", lw=2, ls=":", marker="^", ms=5, mec="white", mew=1, label="Student κ = 2e-5")
a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("Training iteration (log scale)"); a.set_title("Training NLL of the student (bits)", loc="left", fontsize=9.5, color="#0b0b0b")
a.grid(color="#e1e0d9", lw=.7); a.legend(frameon=False, fontsize=8.5)
f.suptitle("Student pseudocount 0 / 2e-5 (teacher 2e-3) vs shared 2e-3, HL 80, 8×5 GT, 5k transitions, seed 7; full decoder; held-out over 100 walks", x=.01, ha="left", fontsize=11, color="#0b0b0b")
f.savefig(H / "teacher_kappa_trajectory.png", dpi=140)
