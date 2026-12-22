import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
H = Path(__file__).resolve().parent; O = json.load(open(H.parent / "switch_eval.json"))["runs"]
EM = [q for q in json.load(open(H.parent / "switch_at_1000/switch_1000_eval.json"))["rows"] if q["step"] <= 100]
BR = json.load(open(H.parent / "ssl_em_ssl/ssl_em_ssl_eval.json"))["rows"]; KT = json.load(open(H / "keep_teacher_eval.json"))["rows"]
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9a9993", "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e"})
M = [("heldout_similarity", "Held-out transition similarity"), ("heldout_nll_bits", "Held-out observation NLL (bits)"), ("interior_purity", "Interior latent purity")]
f, ax = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
for a, (key, lab) in zip(ax, M):
    rows = [q for q in O["SSL (HL 80)"] if q["step"] > 0]
    a.plot([q["step"] for q in rows], [q[key] for q in rows], color="#0e3d7e", lw=2, marker="o", ms=4.5, mec="white", mew=1, label="SSL uninterrupted")
    a.plot([1000 + q["step"] for q in EM], [q[key] for q in EM], color="#9a9993", lw=2.4, marker="s", ms=4.5, mec="white", mew=1, label="EM polish, 100 iterations")
    a.plot([1100 + q["step"] for q in BR], [q[key] for q in BR], color="#519ced", lw=2, marker="o", ms=4.5, mec="white", mew=1, label="SSL resumed, teacher reset to polished student")
    a.plot([1099 + q["step"] for q in KT], [q[key] for q in KT], color="#eb6834", lw=2, ls="--", marker="D", ms=4.5, mec="white", mew=1, label="SSL resumed, original SSL teacher kept (control)")
    for x in (1000, 1100):
        a.axvline(x, color="#9a9993", lw=.8, ls=":")
    if key == "heldout_nll_bits":
        a.set_yscale("log")
    a.set_xscale("log"); a.set_xlim(700, 25000); a.set_xlabel("Cumulative training iterations (log scale)")
    a.set_title(lab, loc="left", fontsize=9.5, color="#0b0b0b"); a.grid(color="#e1e0d9", lw=.7); a.set_axisbelow(True)
ax[0].legend(frameon=False, fontsize=8.5, loc="lower right")
f.suptitle("SSL 1,000 → EM 100 → SSL: teacher reset vs teacher kept, against uninterrupted SSL, 8×5 GT, 5k transitions, seed 7; full decoder; held-out over 100 walks",
           x=.01, ha="left", fontsize=11, color="#0b0b0b")
f.savefig(H / "keep_teacher_trajectory.png", dpi=140)
