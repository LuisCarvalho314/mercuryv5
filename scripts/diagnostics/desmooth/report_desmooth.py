"""Paired smoothed-vs-unsmoothed report from the backfill cache (results/**/step=*.json). Means with 95% t-CIs over seeds;
nothing pooled across room, allocation, data size, rule / half-life or iteration.
Outputs (report/): units.csv, paired.csv, recovery.csv, gap.csv, degradation.csv, accuracy_dependence.csv, summary.json, figures."""
import csv, glob, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats
HERE = Path(__file__).resolve().parent; OUT = HERE / "report"; OUT.mkdir(exist_ok=True)
H = ["0", "1", "2", "4", "8", "16", "32", "64"]; THR = 0.95
METRICS = ["heldout_similarity", "heldout_nll_bits", "interior_purity"] + [f"openloop_h{h}" for h in H]


def flat(side):
    r = {q: side.get(q) for q in ("heldout_similarity", "heldout_nll_bits", "interior_purity", "clones_decoded", "clones_per_cell")}
    for h in H:
        r[f"openloop_h{h}"] = side.get("openloop", {}).get(h)
    return r


def ci(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return (None, None, 0)
    if len(v) == 1:
        return (float(v[0]), None, 1)
    return (float(v.mean()), float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))), len(v))


units = []
for f in glob.glob(str(HERE / "results/*/seed=*/*/step=*.json")):
    d = json.loads(Path(f).read_text()); u, s = flat(d["unsmoothed"]), flat(d["smoothed"])
    units.append(dict(room=d["room"], allocation=d["allocation"], transitions=d["transitions"], rule=d["rule"], arm=d["arm"], seed=d["seed"], step=d["step"],
                      final=d["step"] == d["final_step"], fail_un=len(d["unsmoothed"]["failures"]), fail_sm=len(d["smoothed"]["failures"]),
                      recon_failed=d["reconstruction"]["failed"], **{f"un_{q}": v for q, v in u.items()}, **{f"sm_{q}": v for q, v in s.items()}))
if not units:
    sys.exit("no cached units yet")
keys = list(units[0].keys())
with open(OUT / "units.csv", "w", newline="") as f:
    w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(units)
cond = lambda u: (u["room"], u["allocation"], u["transitions"], u["arm"], u["step"])  # noqa: E731
G = defaultdict(list)
for u in units:
    G[cond(u)].append(u)

paired, recov, degr = [], [], []
for c, us in sorted(G.items()):
    row = dict(zip(("room", "allocation", "transitions", "arm", "step"), c), seeds=len(us))
    for q in METRICS:
        m, h, n = ci([u[f"un_{q}"] - u[f"sm_{q}"] for u in us if u[f"un_{q}"] is not None and u[f"sm_{q}"] is not None])
        row[f"d_{q}"], row[f"d_{q}_ci"] = m, h
        row[f"sm_{q}"] = ci([u[f"sm_{q}"] for u in us])[0]; row[f"un_{q}"] = ci([u[f"un_{q}"] for u in us])[0]
    paired.append(row)
    rs = [u["sm_heldout_similarity"] >= THR for u in us if u["sm_heldout_similarity"] is not None]
    ru = [u["un_heldout_similarity"] >= THR for u in us if u["un_heldout_similarity"] is not None]
    recov.append(dict(row | {}, **{k: row[k] for k in ()}, smoothed_recovered=sum(rs), unsmoothed_recovered=sum(ru), n=len(us),
                      only_unsmoothed=sum(u["un_heldout_similarity"] >= THR > u["sm_heldout_similarity"] for u in us if None not in (u["un_heldout_similarity"], u["sm_heldout_similarity"])),
                      only_smoothed=sum(u["sm_heldout_similarity"] >= THR > u["un_heldout_similarity"] for u in us if None not in (u["un_heldout_similarity"], u["sm_heldout_similarity"]))))
    for side in ("sm", "un"):
        m, h, n = ci([u[f"{side}_openloop_h0"] - u[f"{side}_openloop_h64"] for u in us if u[f"{side}_openloop_h0"] is not None and u[f"{side}_openloop_h64"] is not None])
        degr.append(dict(zip(("room", "allocation", "transitions", "arm", "step"), c), tensor=side, h0_minus_h64=m, ci=h, n=n))

gap = []                                                                       # SSL - EM per seed, matched room / allocation / size / step / seed
EM = {(u["room"], u["allocation"], u["transitions"], u["step"], u["seed"]): u for u in units if u["arm"] == "nll"}
GG = defaultdict(list)
for u in units:
    e = EM.get((u["room"], u["allocation"], u["transitions"], u["step"], u["seed"]))
    if u["arm"] != "nll" and e is not None:
        GG[(u["room"], u["allocation"], u["transitions"], u["arm"], u["step"])].append((u, e))
for c, pr in sorted(GG.items()):
    row = dict(zip(("room", "allocation", "transitions", "arm", "step"), c), seeds=len(pr))
    for q in ("heldout_similarity", "heldout_nll_bits", "openloop_h8", "openloop_h64"):
        for side in ("sm", "un"):
            row[f"gap_{side}_{q}"], row[f"gap_{side}_{q}_ci"], _ = ci([a[f"{side}_{q}"] - b[f"{side}_{q}"] for a, b in pr if a[f"{side}_{q}"] is not None and b[f"{side}_{q}"] is not None])
        row[f"gap_change_{q}"], row[f"gap_change_{q}_ci"], _ = ci([(a[f"un_{q}"] - b[f"un_{q}"]) - (a[f"sm_{q}"] - b[f"sm_{q}"]) for a, b in pr
                                                                  if None not in (a[f"un_{q}"], b[f"un_{q}"], a[f"sm_{q}"], b[f"sm_{q}"])])
    gap.append(row)

acc = []                                                                       # dependence on overallocation and existing accuracy
bins = [0, .5, .7, .8, .9, .95, 1.01]
for alloc in sorted({u["allocation"] for u in units}):
    for rule in ("EM", "SSL"):
        us = [u for u in units if u["allocation"] == alloc and u["rule"] == rule and u["sm_heldout_similarity"] is not None]
        for lo, hi in zip(bins[:-1], bins[1:]):
            b = [u for u in us if lo <= u["sm_heldout_similarity"] < hi]
            row = dict(allocation=alloc, rule=rule, smoothed_heldout_bin=f"[{lo}, {min(hi, 1)})", units=len(b))
            for q in ("heldout_similarity", "heldout_nll_bits", "openloop_h64"):
                row[f"d_{q}_median"] = float(np.median([u[f"un_{q}"] - u[f"sm_{q}"] for u in b if u[f"un_{q}"] is not None and u[f"sm_{q}"] is not None])) if b else None
            acc.append(row)
for name, rows in (("paired", paired), ("recovery", recov), ("gap", gap), ("degradation", degr), ("accuracy_dependence", acc)):
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
fin = [u for u in units if u["final"]]
summ = dict(units=len(units), finals=len(fin), failures_unsmoothed=sum(u["fail_un"] for u in units), failures_smoothed=sum(u["fail_sm"] for u in units),
            reconstruction_failed=sum(u["recon_failed"] for u in units))
for alloc in sorted({u["allocation"] for u in fin}):
    for rule in ("EM", "SSL"):
        b = [u for u in fin if u["allocation"] == alloc and u["rule"] == rule and None not in (u["sm_heldout_similarity"], u["un_heldout_similarity"])]
        if b:
            summ[f"final_{alloc}_{rule}"] = dict(runs=len(b), recovered_smoothed=sum(u["sm_heldout_similarity"] >= THR for u in b), recovered_unsmoothed=sum(u["un_heldout_similarity"] >= THR for u in b),
                                                 median_d_heldout=float(np.median([u["un_heldout_similarity"] - u["sm_heldout_similarity"] for u in b])),
                                                 median_d_nll=float(np.median([u["un_heldout_nll_bits"] - u["sm_heldout_nll_bits"] for u in b])),
                                                 median_d_openloop_h64=float(np.median([u["un_openloop_h64"] - u["sm_openloop_h64"] for u in b if None not in (u["un_openloop_h64"], u["sm_openloop_h64"])])),
                                                 median_sm_h64=float(np.median([u["sm_openloop_h64"] for u in b])), median_un_h64=float(np.median([u["un_openloop_h64"] for u in b])))
(OUT / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))
