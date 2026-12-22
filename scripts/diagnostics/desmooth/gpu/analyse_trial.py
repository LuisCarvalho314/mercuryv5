"""Summarise trial/<prefix>_*: throughput, stages, agreement with base (CPU f32 decoder) and ref64, drift, sidecars, GPU, monitor."""
import json, sys
from pathlib import Path
import numpy as np
TR = Path(__file__).resolve().parent / "trial"; pre = sys.argv[1] if len(sys.argv) > 1 else "cmp"
HZ = ["0", "1", "2", "4", "8", "16", "32", "64"]
SC = ("S_TV_A", "nonself_similarity", "heldout_nll_bits", "purity", "recall", "clone_utilisation", "unmatched_mass", "interior_purity",
      "interior_recall", "interior_clones_used", "heldout_similarity", "heldout_nonself_similarity", "heldout_unmatched_mass",
      "S_corrected", "clones_decoded", "cells_covered", "clones_per_cell", "duplicated_cells")


def load(tag):
    f = TR / f"{tag}.jsonl"
    if not f.exists():
        return None, None
    rows = [json.loads(l) for l in open(f)]
    return [r for r in rows if "unit" in r], next((r for r in rows if r.get("summary")), None)


def key(r):
    return tuple(r["unit"][:4])


cfgs = sys.argv[2].split(",") if len(sys.argv) > 2 else ["base", "ref64", "cpu64", "cpu32", "hybrid_ov0", "hybrid_ov1"]
refpre = sys.argv[3] if len(sys.argv) > 3 else pre
data = {c: load(f"{pre}_{c}") for c in cfgs}
ref = {c: {key(r): r for r in load(f"{refpre}_{c}")[0]} for c in ("base", "ref64") if load(f"{refpre}_{c}")[0]}
out = {}
print(f"{'config':11s} {'units':>5s} {'wall s':>7s} {'units/h':>8s} {'final s':>8s} {'inter s':>8s}  stages (mean s per unit)")
for c in cfgs:
    rows, summ = data[c]
    if not rows:
        continue
    fin = [r["seconds"] for r in rows if r["unit"][3] == r["unit"][4]]; inter = [r["seconds"] for r in rows if r["unit"][3] != r["unit"][4]]
    st = {}
    for r in rows:
        for q, v in r["stages"].items():
            st[q] = st.get(q, 0) + v / len(rows)
    wall = summ["wall"] if summ else rows[-1]["elapsed"]
    out[c] = dict(units=len(rows), wall=wall, units_per_hour=3600 * len(rows) / wall, final_mean=np.mean(fin) if fin else None,
                  inter_mean=np.mean(inter) if inter else None, stages=st, sidecar_hits=rows[-1].get("sidecar_hits"), fallbacks=rows[-1].get("fallbacks"))
    print(f"{c:11s} {len(rows):5d} {wall:7.1f} {3600*len(rows)/wall:8.0f} {np.mean(fin) if fin else 0:8.2f} {np.mean(inter) if inter else 0:8.2f}  "
          + " ".join(f"{q}={v:.2f}" for q, v in st.items()) + (f"  sidecar hits {rows[-1]['sidecar_hits']} fallbacks {rows[-1]['fallbacks']}" if c.startswith("hybrid") else ""))
print("\nagreement (max |diff| over units and tensors)")
for c in cfgs:
    rows, _ = data[c]
    if not rows:
        continue
    for rn, R in ref.items():
        if rn == c:
            continue
        md, ol, rec, fl = 0., np.zeros(len(HZ)), 0, 0; worst = ""
        for r in rows:
            q0 = R.get(key(r))
            if q0 is None:
                continue
            for lab in ("unsmoothed", "smoothed"):
                a, b = r.get(lab, {}), q0.get(lab, {})
                for q in SC:
                    if q in a and q in b:
                        d = abs(float(a[q]) - float(b[q]))
                        if d > md:
                            md, worst = d, q
                if "openloop" in a and "openloop" in b:
                    ol = np.maximum(ol, [abs(a["openloop"][h] - b["openloop"][h]) for h in HZ])
                if "heldout_similarity" in a and "heldout_similarity" in b:
                    rec += (a["heldout_similarity"] >= .95) != (b["heldout_similarity"] >= .95)
                fl += bool(a.get("failures")) != bool(b.get("failures"))
        out.setdefault(c, {})[f"vs_{rn}"] = dict(max_metric_diff=md, worst=worst, openloop_maxdiff=ol.tolist(), recovery_mismatch=rec, failure_mismatch=fl)
        print(f"  {c:11s} vs {rn:5s}: metrics {md:.1e} ({worst}); open-loop per horizon " + " ".join(f"{v:.0e}" for v in ol) + f"; recovery mismatches {rec}; failure mismatches {fl}")
print("\nprobability-mass drift, max over tensors (per horizon)")
for c in cfgs:
    rows, _ = data[c]
    if not rows:
        continue
    dm = np.zeros(len(HZ)); n = 0
    for r in rows:
        for lab in ("unsmoothed", "smoothed"):
            a = r.get(lab, {})
            if "openloop_mass_drift_max" in a:
                dm = np.maximum(dm, [a["openloop_mass_drift_max"][h] for h in HZ]); n += 1
    if n:
        out[c]["mass_drift_max"] = dm.tolist(); print(f"  {c:11s} " + " ".join(f"h{h}:{v:.0e}" for h, v in zip(HZ, dm)))
print("\nGPU service")
for ov in (0, 1):
    rows = [json.loads(l) for l in open(TR / f"{pre}_gpu_ov{ov}.jsonl")] if (TR / f"{pre}_gpu_ov{ov}.jsonl").exists() else []
    s = next((r for r in rows if r.get("summary")), None)
    if s:
        out[f"gpu_ov{ov}"] = s; print(f"  overlap={ov}: {s['tensors']} tensors in {s['wall']:.1f}s ({s['tensors_per_hour']:.0f}/h); GPU busy {s['gpu_busy']:.1f}s idle {s['gpu_idle']:.1f}s; waited for prep {s['wait_for_prep']:.1f}s")
mon = [json.loads(l) for l in open(TR / f"{pre}.monitor.jsonl")] if (TR / f"{pre}.monitor.jsonl").exists() else []
print("\nmonitor by phase: sweep it/s (mean), active runs, min avail GB, CPU% sweep/backfill/trial, GPU util mean/max, thermal")
for ph in dict.fromkeys(m["phase"] for m in mon):
    ms = [m for m in mon if m["phase"] == ph][1:]                 # first sample of a phase straddles the switch
    if not ms:
        continue
    r = dict(sweep_it_s=float(np.mean([m["sweep_iter_per_s"] for m in ms])), runs=float(np.mean([m["active_runs"] for m in ms])),
             min_avail=min(m["avail_gb"] for m in ms), cpu={k: float(np.mean([m["cpu"][k] for m in ms])) for k in ms[0]["cpu"]},
             gpu=[float(np.mean([m["gpu_util"] or 0 for m in ms])), max(m["gpu_util"] or 0 for m in ms)], therm=sorted({m["therm"] for m in ms}), n=len(ms))
    out.setdefault("monitor", {})[ph] = r
    print(f"  {ph:11s} {r['sweep_it_s']:7.1f} it/s runs {r['runs']:.1f} avail {r['min_avail']:.1f}GB cpu {r['cpu']['sweep']:.0f}/{r['cpu']['backfill']:.0f}/{r['cpu']['trial']:.0f} gpu {r['gpu'][0]:.0f}/{r['gpu'][1]}% n={r['n']} {r['therm'][:1]}")
(TR / f"{pre}.summary.json").write_text(json.dumps(out, indent=1, default=float))
