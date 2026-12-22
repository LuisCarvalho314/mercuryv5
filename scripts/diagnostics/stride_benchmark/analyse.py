"""Analysis of the stride benchmark: accuracy from exact stride-1 subsets (all offset draws), runtime from the timed runs."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

D = Path(__file__).resolve().parent; sys.path.insert(0, str(D)); import stride_bench as sb  # noqa: E402
H = sb.H; ST = sb.STRIDES; LAB = list(sb.CKPTS); OFF = sb.offsets(100)
PAIRS = [("8×5 GT, final", "GT nll", "GT hl080"), ("8×5 GT2, final", "GT2 nll", "GT2 hl080"),
         ("8×5 GT2, iteration 500", "GT2 nll it500", "GT2 hl080 it500"), ("7×7 GT2, final", "7x7 GT2 nll", "7x7 GT2 hl080")]
run = {(l, s): np.load(D / "runs" / f"{l.replace(' ', '_')}_s{s}.npz") for l in LAB for s in ST}
ALL = np.ones((100, sb.PER), bool)

# ---------------- accuracy (exact subsets of stride-1 work; draw 0 is the timed configuration)
val = {}                         # (label, stride) -> (DRAWS, H)
nst = {}
for l in LAB:
    G, N = run[(l, 1)]["G"], run[(l, 1)]["N"]
    for s in ST:
        val[(l, s)] = np.stack([sb.value(G, N, sb.mask_for(s, OFF[d]) if s > 1 else ALL)[0] for d in range(sb.DRAWS)])
        nst[(l, s)] = [int(N[sb.mask_for(s, OFF[d]) if s > 1 else ALL].sum()) for d in range(sb.DRAWS)]
    for s in ST:   # timed run must equal the stride-1 subset for offset draw 0
        tv = sb.value(run[(l, s)]["G"], run[(l, s)]["N"], ALL)[0]
        assert np.abs(tv - val[(l, s)][0]).max() < 1e-12, (l, s, np.abs(tv - val[(l, s)][0]).max())
        assert int(run[(l, s)]["N"].sum()) == nst[(l, s)][0]

out = dict(checkpoints={}, pairs={}, rankings={}, runtime={}, backfill={})
for l in LAB:
    ref = val[(l, 1)][0]; c = {}
    for s in ST:
        v = val[(l, s)]; dev = v - ref
        c[s] = dict(value_draw0=v[0].tolist(), abs_dev_draw0=np.abs(dev[0]).tolist(), max_abs_dev_all_draws=np.abs(dev).max(0).tolist(),
                    sd_across_draws=v.std(0, ddof=1).tolist() if s > 1 else [0.] * len(H), starts=nst[(l, s)][0],
                    drop_dev_max=float(np.abs((v[:, :1] - v) - (ref[:1] - ref)).max()))
    out["checkpoints"][l] = c
for name, em, ema in PAIRS:
    dref = val[(ema, 1)][0] - val[(em, 1)][0]; p = {}
    for s in ST:
        d = val[(ema, s)] - val[(em, s)]; dd = d - dref
        p[s] = dict(diff_draw0=d[0].tolist(), dev_draw0=dd[0].tolist(), max_abs_dev_all_draws=np.abs(dd).max(0).tolist(),
                    sd_across_draws=d.std(0, ddof=1).tolist() if s > 1 else [0.] * len(H),
                    sign_flips=int((np.sign(d) != np.sign(dref)).sum()), ratio_dev_to_diff=float((np.abs(dd).max(0) / np.abs(dref)).max()))
    out["pairs"][name] = dict(em=em, ema=ema, stride1_diff=dref.tolist(), strides=p)
# rankings within each room-allocation-iteration group and across the four 8x5 final checkpoints
groups = {"8×5 final (4 checkpoints)": ["GT nll", "GT hl080", "GT2 nll", "GT2 hl080"], "all 8 checkpoints": LAB}
for g, ls in groups.items():
    refr = [tuple(np.argsort([-val[(l, 1)][0][h] for l in ls])) for h in range(len(H))]; r = {}
    for s in ST[1:]:
        r[s] = int(sum(tuple(np.argsort([-val[(l, s)][d][h] for l in ls])) != refr[h] for d in range(sb.DRAWS) for h in range(len(H))))
    out["rankings"][g] = dict(changed_orderings_of_draws_x_horizons=r, total=sb.DRAWS * len(H))
# smallest gaps between any two checkpoints at stride 1 (context for sampling error)
gaps = sorted((abs(val[(a, 1)][0][h] - val[(b, 1)][0][h]), a, b, H[h]) for i, a in enumerate(LAB) for b in LAB[i + 1:] for h in range(len(H)))
out["smallest_gaps"] = [dict(gap=g, a=a, b=b, h=h) for g, a, b, h in gaps[:8]]
for g, a, b, h in gaps[:8]:
    hi = H.index(h); refsign = np.sign(val[(a, 1)][0][hi] - val[(b, 1)][0][hi])
    out["smallest_gaps"][[x["gap"] for x in out["smallest_gaps"]].index(g)]["flips_by_stride"] = {
        s: int(sum(np.sign(val[(a, s)][d][hi] - val[(b, s)][d][hi]) != refsign for d in range(sb.DRAWS))) for s in ST[1:]}

# ---------------- runtime
for l in LAB:
    out["runtime"][l] = {s: dict(**json.loads(str(run[(l, s)]["timings"])), peak_rss_mb=float(run[(l, s)]["peak_rss_mb"]),
                                 starts=int(run[(l, s)]["starts"]), K=int(run[(l, s)]["K"])) for s in ST}
# backfill estimate: final checkpoints, seeds 0-2, 4 rooms x 4 sizes x 7 rules x {GT, GT2}; time ~ fixed + per-start(K)
rooms = {"8×5": 40, "6×6": 36, "7×7": 49, "9×5": 45}
Ks = np.array([out["runtime"][l][1]["K"] for l in LAB])
for s in ST:
    tot = np.array([out["runtime"][l][s]["total"] for l in LAB])
    A = np.c_[np.ones_like(Ks, float), Ks.astype(float) ** 2]; coef = np.linalg.lstsq(A, tot, rcond=None)[0]
    per = {f"{r} {al}": float(coef[0] + coef[1] * (m * n) ** 2) for r, n in rooms.items() for al, m in (("GT", 1), ("GT2", 2))}
    out["backfill"][s] = dict(fit_seconds=coef.tolist(), per_checkpoint=per, checkpoints=3 * 4 * 7 * 8,
                              hours=float(sum(per.values()) * 3 * 4 * 7 / 3600))
(D / "analysis.json").write_text(json.dumps(out, indent=1, default=float))

# ---------------- figures
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9a9993", "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e"})
SC = {1: "#0b0b0b", 8: "#0e3d7e", 16: "#2370cd", 32: "#519ced", 64: "#84b9f3"}; x = np.arange(len(H))
f, ax = plt.subplots(2, 4, figsize=(16, 7.4), sharex=True, constrained_layout=True)
for a, l in zip(ax.flat, LAB):
    for s in ST[::-1]:
        v = val[(l, s)]
        if s > 1:
            a.fill_between(x, v.min(0), v.max(0), color=SC[s], alpha=.18, lw=0)
        a.plot(x, v[0], color=SC[s], lw=2 if s == 1 else 1.6, ls="-" if s == 1 else "--", marker="o", ms=3.5, label=f"stride {s}")
    a.set_title(l.replace("x", "×").replace(" it500", ", iteration 500").replace("nll", "Conv. EM").replace("hl080", "HL 80"), loc="left", fontsize=9.5, color="#0b0b0b")
    a.set_xticks(x, [str(h) for h in H]); a.grid(axis="y", color="#e1e0d9", lw=.8); a.set_axisbelow(True)
for a in ax[1]:
    a.set_xlabel("Prediction horizon (steps)")
for a in ax[:, 0]:
    a.set_ylabel("Soft-aligned open-loop similarity")
ax[0, 0].legend(frameon=False, fontsize=8.5)
f.suptitle("Open-loop prediction similarity against horizon for five strides (leave-one-walk-out average over 100 walks)\n"
           "Lines: the timed offset draw; bands: range over 8 predetermined per-walk offset draws. Strides overlap at this scale.", x=.01, ha="left", fontsize=11, color="#0b0b0b")
f.savefig(D / "stride_similarity.png", dpi=140)
f, ax = plt.subplots(1, 4, figsize=(16, 4.2), sharey=True, constrained_layout=True)
for a, (name, em, ema) in zip(ax, PAIRS):
    dref = val[(ema, 1)][0] - val[(em, 1)][0]
    for s in ST[1:][::-1]:
        dd = (val[(ema, s)] - val[(em, s)]) - dref
        a.fill_between(x, dd.min(0), dd.max(0), color=SC[s], alpha=.2, lw=0); a.plot(x, dd[0], color=SC[s], lw=1.6, marker="o", ms=3.5, label=f"stride {s}")
    a.axhline(0, color="#0b0b0b", lw=1)
    a.set_title(f"{name}\nHL 80 − Conv. EM at stride 1: {dref.min():+.4f} to {dref.max():+.4f}", loc="left", fontsize=9.5, color="#0b0b0b")
    a.set_xticks(x, [str(h) for h in H]); a.set_xlabel("Prediction horizon (steps)"); a.grid(axis="y", color="#e1e0d9", lw=.8); a.set_axisbelow(True)
ax[0].set_ylabel("Deviation of (HL 80 − Conv. EM) from stride 1"); ax[0].legend(frameon=False, fontsize=8.5)
f.suptitle("Sampling error in the EMA-minus-EM difference (bands: 8 offset draws)", x=.01, ha="left", fontsize=11, color="#0b0b0b")
f.savefig(D / "stride_difference_deviation.png", dpi=140)
f, ax = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
KC = {40: "#eb6834", 80: "#2370cd", 98: "#0e3d7e"}
for l in LAB:
    K = out["runtime"][l][1]["K"]; ax[0].plot(ST, [out["runtime"][l][s]["total"] for s in ST], color=KC[K], lw=1.6, marker="o", ms=4, alpha=.85)
for K, c in KC.items():
    ax[0].plot([], [], color=c, lw=2, label=f"{K} clones")
ax[0].set_xscale("log", base=2); ax[0].set_xticks(ST, [str(s) for s in ST]); ax[0].set_ylim(0, None)
ax[0].set_xlabel("Stride"); ax[0].set_ylabel("Wall-clock seconds per checkpoint"); ax[0].legend(frameon=False)
ax[0].set_title("Total runtime per checkpoint (one line per checkpoint)", loc="left", fontsize=9.5, color="#0b0b0b"); ax[0].grid(axis="y", color="#e1e0d9", lw=.8)
l = "7x7 GT2 hl080"; stages = [("load", "Cache loading", "#d9d8d2"), ("filter", "Causal filtering", "#b0aea6"), ("calibration", "Soft calibration", "#eb6834"),
                               ("propagation", "Open-loop propagation", "#2370cd"), ("scoring", "Scoring (100 folds)", "#0e3d7e")]
bot = np.zeros(len(ST))
for k, name, c in stages:
    v = np.array([out["runtime"][l][s][k] for s in ST]); ax[1].bar(range(len(ST)), v, 0.6, bottom=bot, color=c, label=name, edgecolor="white", lw=1); bot += v
ax[1].set_xticks(range(len(ST)), [str(s) for s in ST]); ax[1].set_xlabel("Stride"); ax[1].set_ylabel("Seconds")
ax[1].set_title("Stage breakdown, largest checkpoint (7×7 GT2 HL 80, 98 clones)", loc="left", fontsize=9.5, color="#0b0b0b"); ax[1].legend(frameon=False, fontsize=8.5)
ax[1].grid(axis="y", color="#e1e0d9", lw=.8); ax[1].set_axisbelow(True)
f.savefig(D / "stride_runtime.png", dpi=140)
print("ok")
