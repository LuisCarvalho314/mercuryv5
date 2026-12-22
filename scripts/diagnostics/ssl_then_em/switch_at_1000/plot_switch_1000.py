import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
H = Path(__file__).resolve().parent; O = json.load(open(H.parent / "switch_eval.json"))["runs"]; S = json.load(open(H / "switch_1000_eval.json"))["rows"]
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9a9993", "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e"})
M = [("heldout_similarity", "Held-out transition similarity"), ("heldout_nll_bits", "Held-out observation NLL (bits)"), ("interior_purity", "Interior latent purity")]
f, ax = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
for a, (key, lab) in zip(ax, M):
    for name, col, ls in (("SSL (HL 80)", "#0e3d7e", "-"), ("Conventional EM", "#eb6834", "--")):
        rows = [q for q in O[name] if q["step"] > 0]
        a.plot([q["step"] for q in rows], [q[key] for q in rows], color=col, lw=2, ls=ls, marker="o", ms=4.5, mec="white", mew=1, label=name + " (original run)")
    a.plot([1000 + q["step"] for q in S], [q[key] for q in S], color="#519ced", lw=2, marker="s", ms=4.5, mec="white", mew=1, label="Conventional EM from SSL at iteration 1,000")
    a.axvline(1000, color="#9a9993", lw=1, ls=":")
    if key == "heldout_similarity":
        a.axhline(0.95, color="#9a9993", lw=1, ls="-."); a.text(60, 0.955, "recovery threshold 0.95", fontsize=8.5, color="#52514e")
    if key == "heldout_nll_bits":
        a.set_yscale("log")
    a.set_xscale("log"); a.set_xlabel("Cumulative training iterations (log scale)"); a.set_title(lab, loc="left", fontsize=9.5, color="#0b0b0b")
    a.grid(color="#e1e0d9", lw=.7); a.set_axisbelow(True)
ax[0].legend(frameon=False, fontsize=8.5, loc="lower right")
f.suptitle("Switching SSL to conventional EM at iteration 1,000 (dotted line), 8×5 GT, 5k transitions, seed 7; full decoder; held-out over 100 walks",
           x=.01, ha="left", fontsize=11, color="#0b0b0b")
f.savefig(H / "switch_1000_trajectory.png", dpi=140)
