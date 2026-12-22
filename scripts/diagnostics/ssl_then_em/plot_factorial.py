"""All arms of the switch factorial at SSL iteration 1000 (8x5 GT 5k seed 7), cumulative iterations, full decoder."""
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
H = Path(__file__).resolve().parent; O = json.load(open(H / "switch_eval.json"))["runs"]
EM = [q for q in json.load(open(H / "switch_at_1000/switch_1000_eval.json"))["rows"] if q["step"] <= 100]
ARMS = [("SSL uninterrupted", [(q["step"], q) for q in O["SSL (HL 80)"] if q["step"] > 0], "#0e3d7e", "-", "o"),
        ("No EM, teacher reset", [(1000 + q["step"], q) for q in json.load(open(H / "ssl_teacher_reset_no_em/reset_no_em_eval.json"))["rows"]], "#84b9f3", "-", "^"),
        ("EM 100, teacher kept", [(1099 + q["step"], q) for q in json.load(open(H / "ssl_em_ssl_keep_teacher/keep_teacher_eval.json"))["rows"]], "#eb6834", "--", "D"),
        ("EM 100, teacher reset", [(1100 + q["step"], q) for q in json.load(open(H / "ssl_em_ssl/ssl_em_ssl_eval.json"))["rows"]], "#519ced", "-", "s")]
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9a9993", "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e"})
M = [("heldout_similarity", "Held-out transition similarity"), ("heldout_nll_bits", "Held-out observation NLL (bits)"), ("interior_purity", "Interior latent purity")]
f, ax = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
for a, (key, lab) in zip(ax, M):
    a.plot([1000 + q["step"] for q in EM], [q[key] for q in EM], color="#9a9993", lw=2.4, marker="s", ms=4, mec="white", mew=1, label="EM polish (100 iterations)")
    for name, pts, col, ls, mk in ARMS:
        a.plot([x for x, _ in pts], [q[key] for _, q in pts], color=col, lw=2, ls=ls, marker=mk, ms=4.5, mec="white", mew=1, label=name)
    a.axvline(1000, color="#9a9993", lw=.8, ls=":")
    if key == "heldout_nll_bits":
        a.set_yscale("log")
    a.set_xscale("log"); a.set_xlim(700, 25000); a.set_xlabel("Cumulative training iterations (log scale)")
    a.set_title(lab, loc="left", fontsize=9.5, color="#0b0b0b"); a.grid(color="#e1e0d9", lw=.7); a.set_axisbelow(True)
ax[0].legend(frameon=False, fontsize=8.5, loc="lower right")
f.suptitle("Switch factorial at SSL iteration 1,000: EM polish (yes/no) × teacher reset (yes/no); 8×5 GT, 5k transitions, seed 7; full decoder",
           x=.01, ha="left", fontsize=11, color="#0b0b0b")
f.savefig(H / "switch_factorial.png", dpi=140)
