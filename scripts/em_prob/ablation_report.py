"""Dataset-size study report: per-seed table, aggregates, asymmetric-vs-NLL differences, plots.

Reads em_rooms/{L23,N6,N7,R9x5}_n{n}/seed={s}/{eval,runs}/<arm>/ (room_eval.py / room_train.py outputs); no new metrics: the
canonical rows (S_TV^A, non-self, macro similarity, held-out NLL bits, purity, interior purity, clone utilisation),
leave-one-walk-in held-out similarity, and the training-stream assignment statistics (I_norm, effective interior
clones) at the final checkpoint. Convergence is summarised from the retained checkpoints as the first iteration whose
S_TV^A is within 0.01 of the final value (a reading of existing checkpoint metrics). Asymmetric advantage = arm - nll
within (environment, size, seed); mean and SD over seeds. Partial results are reported as they exist.
Cross-inference: each run is also read under the other family's decoder (eval/<arm>/cross_decoder=<d>/, room_eval.py);
the per-seed table carries both, and the summary gives the four training x inference combinations (conventional /
asymmetric training x full / lag-1 decoding), the asymmetric - nll differences under each common decoder, and the
recovery count (held-out similarity >= 0.99, or 0.95 for the capacity study, under the arm's own decoder).
-> em_rooms/dataset_size/{per_seed.csv, summary.json, similarity_vs_size.png, convergence.png}

PYTHONPATH=.:src .venv/bin/python scripts/em_prob/ablation_report.py
Capacity study (--root results/diagnostics/capacity_fp32 --sizes 5000 10000 20000 40000 [--allocation GT2]): the same report on
{env}_{allocation}_n{n}; output in <root>/report/<allocation>/. Recovery counts carry the 95 % Wilson interval.
--progress: completion counts, time remaining and disk projection of the sweep over <root>/problems.txt, from the measured
training time and size of finished runs; conditions without one use the benchmark rates AGG40 (aggregate iterations / s of
six workers at 40,000 transitions) and MB.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "results/diagnostics/em_rooms"; REP = OUT / "dataset_size"
ENVS = (("L23", "8x5 (level 23)"), ("N6", "6x6"), ("N7", "7x7"), ("R9x5", "9x5"))
SIZES = (5000, 10000, 20000, 36000); ARMS = ("nll", "hl040", "hl080", "hl160", "oracle")
COLOURS = dict(zip(ARMS, ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")))       # validated default slots 1-5
METRICS = ("S_TV_A", "heldout_similarity", "nonself_similarity", "macro_similarity", "heldout_nll_bits", "purity",
           "interior_purity", "clone_utilisation", "I_norm", "eff_interior_clones", "train_nll", "iterations_to_plateau")


def row(env, n, seed, arm):
    d = OUT / f"{env}_n{n}" / f"seed={seed}"; e = d / "eval" / arm; r = d / "runs" / arm
    if not (e / "heldout_loo.json").exists():
        return None
    rows = json.loads((e / "canonical.json").read_text())["rows"]; f = rows[-1]
    h = json.loads((e / "heldout_loo.json").read_text())["stats"]
    asg = [json.loads(l) for l in (r / "assignment.jsonl").read_text().splitlines() if l.strip()]
    a = [x for x in asg if x["iteration"] == f["step"]][0]
    interior = str(int(np.argmax(np.bincount(np.load(d / "problem.npz")["sym_of_pos"]))))        # the symbol with most cells
    hist = (r / "history.jsonl").read_text().splitlines(); last = json.loads(hist[-1]) if hist else {}
    plateau = next(x["step"] for x in rows if abs(x["S_TV_A"] - f["S_TV_A"]) <= 0.01)
    own = "full" if arm == "nll" else "lag1"; other = "lag1" if own == "full" else "full"; cd = e / f"cross_decoder={other}"
    cross = {}
    if (cd / "heldout_loo.json").exists():
        cf = json.loads((cd / "canonical.json").read_text())["rows"][-1]
        cross = dict(S_TV_A=cf["S_TV_A"], heldout_similarity=json.loads((cd / "heldout_loo.json").read_text())["stats"]["heldout_similarity"]["mean"],
                     purity=cf["purity"], interior_purity=cf["interior_purity"], heldout_nll_bits=cf["heldout_nll_bits"])
    by = {own: dict(S_TV_A=f["S_TV_A"], heldout_similarity=h["heldout_similarity"]["mean"], purity=f["purity"],
                    interior_purity=f["interior_purity"], heldout_nll_bits=f["heldout_nll_bits"]), other: cross}
    return dict(environment=env, transitions=n, seed=seed, arm=arm, final_iteration=f["step"], S_TV_A=f["S_TV_A"],
                heldout_similarity=h["heldout_similarity"]["mean"], heldout_similarity_sd=h["heldout_similarity"]["sd"],
                nonself_similarity=f["nonself_similarity"], macro_similarity=f["macro_similarity"],
                heldout_nll_bits=f["heldout_nll_bits"], purity=f["purity"], interior_purity=f["interior_purity"],
                clone_utilisation=f["clone_utilisation"], I_norm=a["I_norm"], eff_interior_clones=a["eff_clones_per_symbol"][interior],
                train_nll=last.get("nll"), iterations_to_plateau=plateau, own_decoder=own,
                **{f"{d}_{k}": by[d].get(k) for d in ("full", "lag1") for k in ("S_TV_A", "heldout_similarity", "purity", "interior_purity", "heldout_nll_bits")},
                trajectory=[(x["step"], x["S_TV_A"], x["interior_purity"]) for x in rows])


def stats(v):
    v = np.asarray([x for x in v if x is not None], float)
    return dict(n=int(len(v)), mean=float(v.mean()) if len(v) else None, sd=float(v.std(ddof=1)) if len(v) > 1 else None,
                values=v.tolist())


RECOVERED = 0.99
AGG40 = dict(GT=dict(L23=220, N6=270, N7=125, R9x5=180), GT2=dict(L23=80, N6=90, N7=36, R9x5=55), U50=dict(L23=40, N6=40, N7=40, R9x5=40))
MB = dict(GT=2.8, GT2=3.6, U50=34.)                                # run + evaluation files


def progress(root, workers=6, iterations=20000):
    import shutil
    runs = {}
    for d in map(Path, (root / "problems.txt").read_text().split()):
        head, n = d.parent.name.split("_n"); env, _, al = head.partition("_"); al = al or "GT"
        for a in ARMS[:4]:
            f = d / "runs" / a / "done.json"; j = json.loads(f.read_text()) if f.exists() else None; e = (d / "eval" / a / "heldout_loo.json").exists()
            size = sum(x.stat().st_size for p in (d / "runs" / a, d / "eval" / a) for x in p.rglob("*") if x.is_file()) / 1e6 if j and e else None
            runs[al, env, int(n), a, d.name] = dict(done=j is not None, evaluated=e, mb=size, s=j["train_seconds"] if j and not j["resumed_from"] else None)
    mean = lambda v: float(np.mean(v)) if v else None; left_h = left_gb = 0.
    print(f"{'':6}{'trained':>12}{'evaluated':>12}{'left (h)':>10}{'left (GB)':>10}")
    for al in dict.fromkeys(k[0] for k in runs):
        R = {k: r for k, r in runs.items() if k[0] == al}; todo = [k for k, r in R.items() if not r["done"]]; sec = 0.
        for _, env, n, a, _ in todo:
            own = mean([r["s"] for k, r in R.items() if k[1:4] == (env, n, a) and r["s"]])
            sec += own or iterations * workers / (AGG40[al][env] * 40000 / n * 0.9) * (0.67 if a == "nll" else 1.)
        mb = mean([r["mb"] for r in R.values() if r["mb"]]) or MB[al]; gb = sum(not r["evaluated"] for r in R.values()) * mb / 1e3
        left_h += sec / workers / 3600; left_gb += gb
        print(f"{al:6}{sum(r['done'] for r in R.values()):>7}/{len(R)}{sum(r['evaluated'] for r in R.values()):>8}/{len(R)}{sec / workers / 3600:>10.1f}{gb:>10.1f}")
    free = shutil.disk_usage(root).free / 1e9
    print(f"total: {left_h:.0f} h of training left ({left_h / 24:.1f} days); {left_gb:.0f} GB still to write, {free:.0f} GB free, 10 GB reserve -> "
          f"{'sufficient' if free - left_gb > 10 else 'NOT sufficient'}")


def fmt(x):
    return "-" if x is None else f"{x:.3f}"                      # "-": that decoder is not evaluated yet


def recovery(k, n, z=1.959964):
    c, h = (k / n + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{k}/{n} [{max(c - h, 0):.2f}, {min(c + h, 1):.2f}]"


def main():
    global OUT, REP, ENVS, SIZES, RECOVERED
    p = argparse.ArgumentParser(); p.add_argument("--root", type=Path); p.add_argument("--allocation", default="GT")
    p.add_argument("--sizes", type=int, nargs="+", default=list(SIZES)); p.add_argument("--progress", action="store_true")
    p.add_argument("--recovered", type=float, help="held-out similarity that counts as recovered (default 0.95 with --root, else 0.99)")
    args = p.parse_args()
    if args.progress:
        return progress(args.root.resolve())
    SIZES = tuple(args.sizes)
    RECOVERED = args.recovered or (0.95 if args.root else 0.99)
    if args.root:
        OUT = args.root.resolve(); REP = OUT / "report" / args.allocation
    if args.allocation != "GT":
        ENVS = tuple((f"{e}_{args.allocation}", f"{name}, {args.allocation}") for e, name in ENVS)
    REP.mkdir(parents=True, exist_ok=True)
    seeds = sorted({int(p.name.split("=")[1]) for env, _ in ENVS for p in OUT.glob(f"{env}_n*/seed=*")})
    rows = [r for env, _ in ENVS for n in SIZES for s in seeds for a in ARMS if (r := row(env, n, s, a))]
    with (REP / "per_seed.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, [k for k in rows[0] if k != "trajectory"]) if rows else None
        if w:
            w.writeheader(); [w.writerow({k: v for k, v in r.items() if k != "trajectory"}) for r in rows]
    agg, adv = {}, {}
    for env, _ in ENVS:
        for n in SIZES:
            for a in ARMS:
                sel = [r for r in rows if (r["environment"], r["transitions"], r["arm"]) == (env, n, a)]
                if sel:
                    agg[f"{env}/{n}/{a}"] = {m: stats([r[m] for r in sel]) for m in METRICS}
                if a in ("nll", "oracle"):
                    continue
                pairs = [(r, q) for r in sel for q in rows if (q["environment"], q["transitions"], q["arm"], q["seed"]) == (env, n, "nll", r["seed"])]
                if pairs:
                    adv[f"{env}/{n}/{a}-nll"] = {m: stats([r[m] - q[m] for r, q in pairs]) for m in
                                                 ("S_TV_A", "heldout_similarity", "interior_purity", "I_norm", "heldout_nll_bits")}
    four, common = {}, {}
    for env, _ in ENVS:
        for n in SIZES:
            for a in ARMS:
                sel = [r for r in rows if (r["environment"], r["transitions"], r["arm"]) == (env, n, a)]
                if sel:
                    four[f"{env}/{n}/{a}"] = {d: {k: stats([r[f"{d}_{k}"] for r in sel]) for k in ("heldout_similarity", "S_TV_A", "interior_purity")}
                                             for d in ("full", "lag1")}
                    four[f"{env}/{n}/{a}"]["recovered"] = recovery(sum(r["heldout_similarity"] >= RECOVERED for r in sel), len(sel))
                if a in ("nll", "oracle"):
                    continue
                pairs = [(r, q) for r in sel for q in rows if (q["environment"], q["transitions"], q["arm"], q["seed"]) == (env, n, "nll", r["seed"])]
                if pairs:
                    common[f"{env}/{n}/{a}-nll"] = {d: stats([r[f"{d}_heldout_similarity"] - q[f"{d}_heldout_similarity"] for r, q in pairs
                                                              if r[f"{d}_heldout_similarity"] is not None and q[f"{d}_heldout_similarity"] is not None])
                                                    for d in ("full", "lag1")}
    (REP / "summary.json").write_text(json.dumps(dict(seeds_present=seeds, runs=len(rows), recovered_threshold=RECOVERED, aggregate=agg, asymmetric_minus_nll=adv,
                                                      training_x_inference=four, asymmetric_minus_nll_common_decoder=common), indent=1))
    if not rows:
        print("no evaluated runs yet"); return
    plot(rows)
    for env, name in ENVS:
        print(f"\n{name}  (mean over seeds; n = seeds evaluated)")
        print(f"{'transitions':>11} {'arm':>7} {'n':>2} {'S_TV_A':>7} {'heldout':>8} {'int.pur':>8} {'I_norm':>7} {'bits':>7} {'plateau':>8}")
        for n in SIZES:
            for a in ARMS:
                g = agg.get(f"{env}/{n}/{a}")
                if g:
                    print(f"{n:>11} {a:>7} {g['S_TV_A']['n']:>2} {g['S_TV_A']['mean']:7.4f} {g['heldout_similarity']['mean']:8.4f} "
                          f"{g['interior_purity']['mean']:8.4f} {g['I_norm']['mean']:7.4f} {g['heldout_nll_bits']['mean']:7.4f} "
                          f"{g['iterations_to_plateau']['mean']:8.0f}")
        print(f"\n{name}: held-out similarity, mean over seeds, under each decoder (own decoder starred); recovered = own >= {RECOVERED}")
        print(f"{'transitions':>11} {'arm':>7} {'full':>7} {'lag1':>7} {'recovered (95% CI)':>20} {'per seed (own / other)':>s}")
        for n in SIZES:
            for a in ARMS:
                g = four.get(f"{env}/{n}/{a}")
                if not g:
                    continue
                own = "full" if a == "nll" else "lag1"; oth = "lag1" if own == "full" else "full"
                sel = sorted((r for r in rows if (r["environment"], r["transitions"], r["arm"]) == (env, n, a)), key=lambda r: r["seed"])
                ps = "  ".join(f"s{r['seed']} {fmt(r[own + '_heldout_similarity'])}/{fmt(r[oth + '_heldout_similarity'])}" for r in sel)
                fm, lm = g["full"]["heldout_similarity"]["mean"], g["lag1"]["heldout_similarity"]["mean"]
                print(f"{n:>11} {a:>7} {fm:6.3f}{'*' if own == 'full' else ' '} {lm:6.3f}{'*' if own == 'lag1' else ' '} {g['recovered']:>20}  {ps}")


def plot(rows):
    import matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ink, ink2, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2, "ytick.color": ink2,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(2, len(ENVS), figsize=(5 * len(ENVS), 7), sharex=True, squeeze=False)
    for i, (env, name) in enumerate(ENVS):
        for j, (m, lab) in enumerate((("S_TV_A", "canonical structural similarity S_TV^A"), ("heldout_similarity", "held-out similarity (leave-one-walk-in)"))):
            A = ax[j, i]; A.grid(axis="y", color=grid, lw=0.8); A.set_axisbelow(True)
            for k, a in enumerate(ARMS):
                pts = [(r["transitions"], r[m]) for r in rows if r["environment"] == env and r["arm"] == a]
                if not pts:
                    continue
                off = 1 + 0.03 * (k - 2)                                  # small horizontal offset so seeds don't overlap
                A.scatter([x * off for x, _ in pts], [y for _, y in pts], s=16, color=COLOURS[a], alpha=0.55, lw=0, zorder=3)
                xs = sorted({x for x, _ in pts}); ms = [np.mean([y for x2, y in pts if x2 == x]) for x in xs]
                A.plot([x * off for x in xs], ms, color=COLOURS[a], lw=2, marker="o", ms=5, label=a, zorder=4,
                       markeredgecolor="white", markeredgewidth=1)
            A.set_xscale("log"); A.set_xticks(SIZES); A.set_xticklabels([f"{s // 1000}k" for s in SIZES]); A.minorticks_off()
            A.set_title(name if j == 0 else "", color=ink, fontsize=10, loc="left"); A.set_ylabel(lab)
            if j == 1:
                A.set_xlabel("training transitions (nested prefixes)")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, 0.005, "lines: mean over seeds; dots: individual seeds", ha="center", color=ink2, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96)); fig.savefig(REP / "similarity_vs_size.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(len(ENVS), len(SIZES), figsize=(14, 3.25 * len(ENVS)), sharey=True, squeeze=False)
    for i, (env, name) in enumerate(ENVS):
        for j, n in enumerate(SIZES):
            A = ax[i, j]; A.grid(axis="y", color=grid, lw=0.8); A.set_axisbelow(True)
            for a in ARMS:
                for r in [r for r in rows if (r["environment"], r["transitions"], r["arm"]) == (env, n, a)]:
                    t = [(k, s) for k, s, _ in r["trajectory"] if k > 0]
                    A.plot([k for k, _ in t], [s for _, s in t], color=COLOURS[a], lw=1.6, alpha=0.8, label=a if r["seed"] == min(x["seed"] for x in rows) else None)
            A.set_xscale("log"); A.set_title(f"{name}, {n // 1000}k", color=ink, fontsize=9, loc="left")
            if j == 0:
                A.set_ylabel("S_TV^A")
            if i == len(ENVS) - 1:
                A.set_xlabel("EM iteration")
    h, l = [], []
    for A in ax.flat:
        for hh, ll in zip(*A.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, 0.005, "one line per seed; retained checkpoints 50 ... 20,000", ha="center", color=ink2, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95)); fig.savefig(REP / "convergence.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
