"""Persistent GPU evaluator trial: throughput per model batch (pass 2 = execution only) and validation against CPU references."""
import json
from pathlib import Path
import numpy as np
G = Path(__file__).resolve().parent; T = G / "trial"; D = G.parent; HZ = ["0", "1", "2", "4", "8", "16", "32", "64"]
SC = ("S_TV_A", "nonself_similarity", "heldout_nll_bits", "purity", "recall", "clone_utilisation", "unmatched_mass", "interior_purity",
      "interior_recall", "interior_clones_used", "heldout_similarity", "heldout_nonself_similarity", "heldout_unmatched_mass",
      "S_corrected", "clones_decoded", "cells_covered", "clones_per_cell", "duplicated_cells")
mon = [json.loads(l) for l in open(T / "prod.monitor.jsonl")]


def agree(pairs):
    md, ol, rec, fl, worst, n = 0., np.zeros(len(HZ)), 0, 0, "", 0
    for a0, b0 in pairs:
        n += 1
        for lab in ("unsmoothed", "smoothed"):
            a, b = a0.get(lab, {}), b0.get(lab, {})
            for q in SC:
                if a.get(q) is not None and b.get(q) is not None:
                    d = abs(float(a[q]) - float(b[q]))
                    if d > md:
                        md, worst = d, q
            if "openloop" in a and "openloop" in b:
                ol = np.maximum(ol, [abs(a["openloop"][h] - b["openloop"][h]) for h in HZ])
            if a.get("heldout_similarity") is not None and b.get("heldout_similarity") is not None:
                rec += (a["heldout_similarity"] >= .95) != (b["heldout_similarity"] >= .95)
            fl += bool(a.get("failures")) != bool(b.get("failures"))
    return dict(n=n, max_metric=md, worst=worst, openloop=ol.tolist(), recovery_mismatch=rec, failure_mismatch=fl)


def outputs(tag):
    return {tuple(json.loads(f.read_text())[k] for k in ("problem", "seed", "arm", "step")): json.loads(f.read_text()) for f in (T / tag).rglob("step=*.json")}


res = {}
print(f"{'M':>3s} {'pass1 s':>8s} {'pass2 s':>8s} {'compile s':>9s} {'units/h':>8s} {'CPU s/unit':>10s} {'GPU s/unit':>10s} {'rss MB':>7s} {'min GB':>6s} {'GPU%':>7s}")
for m in (8, 16):
    f = T / f"ge_M{m}.eval.jsonl"
    if not f.exists():
        continue
    L = [json.loads(l) for l in open(f)]; ex = next((r for r in L if r.get("event") == "exit"), None); bl = [r for r in L if "units_done" in r]
    if not ex or not bl:
        continue
    p1 = next(r for r in bl if r["units_done"] >= 16 - max(r2["batch_units"] for r2 in bl))     # finishing lags one batch
    p1w = p1["wall"]; p2w = ex["wall"] - p1w; n2 = ex["units"] - p1["units_done"]
    gp2 = ex["gpu_s"] - sum(r["gpu_s"] for r in bl if r["wall"] <= p1w); cp2 = ex["cpu_s"] - p1["cpu_s"]
    ms = [x for x in mon if x["phase"] == f"ge_M{m}"]
    r = dict(pass1=p1w, pass2=p2w, compile=p1w - p2w * p1["units_done"] / max(1, n2), units_per_hour=3600 * n2 / p2w, cpu_s_per_unit=cp2 / n2, gpu_s_per_unit=gp2 / n2,
             rss=max(x["rss_mb"] for x in bl), min_avail=min([x["avail_gb"] for x in ms], default=None), gpu=[float(np.mean([x["gpu_util"] or 0 for x in ms])) if ms else None, max([x["gpu_util"] or 0 for x in ms], default=None)])
    res[f"M{m}"] = r
    print(f"{m:3d} {p1w:8.1f} {p2w:8.1f} {r['compile']:9.1f} {r['units_per_hour']:8.0f} {r['cpu_s_per_unit']:10.2f} {r['gpu_s_per_unit']:10.2f} {r['rss']:7.0f} {r['min_avail'] or 0:6.1f} {r['gpu'][0] or 0:4.0f}/{r['gpu'][1]}")
# validation 1: mixed set vs base (production legacy files / cmp_base) and cmp_ref64
units = [tuple(u[:4]) for u in json.load(open(T / "rep.units.json"))]; got = outputs("ge_valid")
cmpb = {tuple(json.loads(l)["unit"][:4]): json.loads(l) for l in open(T / "cmp_base.jsonl") if '"unit"' in l}
ref64 = {tuple(json.loads(l)["unit"][:4]): json.loads(l) for l in open(T / "cmp_ref64.jsonl") if '"unit"' in l}
base = {}
for u in units:
    p = json.loads((D / "results" / u[0] / f"seed={u[1]}" / u[2] / f"step={u[3]}.json").read_text())
    base[u] = cmpb[u] if ("pipeline" in p and u in cmpb) else p
v1 = agree([(got[u], base[u]) for u in units if u in got]); v2 = agree([(got[u], ref64[u]) for u in units if u in got and u in ref64])
# validation 2: throughput units vs production CPU64 results written meanwhile (open-loop source cpu64)
q = [tuple(u[:4]) for u in json.load(open(T / "ge_q.units.json"))]; gq = {**outputs("ge_M8"), **outputs("ge_M16")}; prod = {}
for u in q:
    f = D / "results" / u[0] / f"seed={u[1]}" / u[2] / f"step={u[3]}.json"
    if f.exists():
        p = json.loads(f.read_text())
        if p["unsmoothed"].get("openloop_source") == "cpu64":
            prod[u] = p
v3 = agree([(gq[u], prod[u]) for u in q if u in gq and u in prod])
for name, v in (("mixed set vs base (CPU f32 decoder, f64 open-loop)", v1), ("mixed set vs ref64", v2), ("throughput units vs production CPU64", v3)):
    print(f"\n{name}: {v['n']} units; max |metric| {v['max_metric']:.1e} ({v['worst']}); open-loop per horizon " + " ".join(f"{x:.0e}" for x in v["openloop"])
          + f"; recovery mismatches {v['recovery_mismatch']}; failure mismatches {v['failure_mismatch']}")
res["validation"] = dict(vs_base=v1, vs_ref64=v2, vs_prod_cpu64=v3)
(T / "ge.summary.json").write_text(json.dumps(res, indent=1, default=float))
