import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
H = Path(__file__).resolve().parent; E = json.load(open(H / "switch_eval.json"))["runs"]
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9a9993", "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e"})
C = {"SSL (HL 80)": "#0e3d7e", "Conventional EM": "#eb6834", "Conventional EM after SSL": "#2370cd"}
M = [("heldout_similarity", "Held-out transition similarity"), ("heldout_nll_bits", "Held-out observation NLL (bits)"), ("interior_purity", "Interior latent purity")]
f, ax = plt.subplots(3, 2, figsize=(12, 9.5), sharey="row", gridspec_kw=dict(width_ratios=[1.6, 1]), constrained_layout=True)
for r, (key, lab) in enumerate(M):
    a = ax[r, 0]
    for name in ("SSL (HL 80)", "Conventional EM"):
        rows = [q for q in E[name] if q["step"] > 0]
        a.plot([q["step"] for q in rows], [q[key] for q in rows], color=C[name], lw=2, marker="o", ms=4.5, mec="white", mew=1, label=name, ls="--" if "Conv" in name else "-")
    a.set_xscale("log"); a.set_ylabel(lab); a.grid(color="#e1e0d9", lw=.7); a.set_axisbelow(True)
    b = ax[r, 1]; rows = E["Conventional EM after SSL"]
    b.plot([q["step"] for q in rows], [q[key] for q in rows], color=C["Conventional EM after SSL"], lw=2, marker="o", ms=4.5, mec="white", mew=1, label="Conventional EM after SSL")
    for name, ls in (("SSL (HL 80)", ":"), ("Conventional EM", "--")):
        b.axhline(E[name][-1][key], color=C[name], lw=1.2, ls=ls, label=f"{name} endpoint (iteration 20,000)")
    b.grid(color="#e1e0d9", lw=.7); b.set_axisbelow(True)
    if key == "heldout_similarity":
        for a_ in (a, b):
            a_.axhline(0.95, color="#9a9993", lw=1, ls="-."); 
        a.text(60, 0.955, "recovery threshold 0.95", fontsize=8.5, color="#52514e")
    if key == "heldout_nll_bits":
        a.set_yscale("log"); b.set_yscale("log")
ax[0, 0].legend(frameon=False, fontsize=8.5, loc="lower right"); ax[0, 1].legend(frameon=False, fontsize=8.5, loc="lower right")
ax[2, 0].set_xlabel("Training iteration (original runs, log scale)"); ax[2, 1].set_xlabel("Iterations of conventional EM after the switch")
ax[0, 0].set_title("Original runs from the shared initialisation", loc="left", fontsize=9.5, color="#0b0b0b")
ax[0, 1].set_title("After switching SSL's final tensor to conventional EM", loc="left", fontsize=9.5, color="#0b0b0b")
f.suptitle("Objective switch, 8×5 GT, 5k transitions, seed 7; full decoder for every model; held-out = leave-one-walk-in over 100 walks",
           x=.01, ha="left", fontsize=11, color="#0b0b0b")
f.savefig(H / "switch_trajectory.png", dpi=140)
