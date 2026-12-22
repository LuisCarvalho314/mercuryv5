"""t3: direct hybrid vs GPU-resident, 1 and 3 workers, two passes over the same 8 units (pass 1 = compile + run, pass 2 = run)."""
import json
from pathlib import Path
import numpy as np
G = Path(__file__).resolve().parent; T = G / "trial"; D = G.parent; HZ = ["0", "1", "2", "4", "8", "16", "32", "64"]
SC = ("S_TV_A", "nonself_similarity", "heldout_nll_bits", "purity", "recall", "clone_utilisation", "unmatched_mass", "interior_purity",
      "interior_recall", "interior_clones_used", "heldout_similarity", "heldout_nonself_similarity", "heldout_unmatched_mass",
      "S_corrected", "clones_decoded", "cells_covered", "clones_per_cell", "duplicated_cells")
units = [tuple(u[:4]) for u in json.load(open(T / "rep.units.json"))]
base = {u: json.loads((D / "results" / u[0] / f"seed={u[1]}" / u[2] / f"step={u[3]}.json").read_text()) for u in units}
cmpb = {tuple(json.loads(l)["unit"][:4]): json.loads(l) for l in open(T / "cmp_base.jsonl") if '"unit"' in l}
ref64 = {tuple(json.loads(l)["unit"][:4]): json.loads(l) for l in open(T / "cmp_ref64.jsonl") if '"unit"' in l}
for u in units:                                             # the hybrid-written production file of unit 0 is not a base reference: use cmp_base
    if "pipeline" in base[u] and u in cmpb:
        base[u] = cmpb[u]
mon = [json.loads(l) for l in open(T / "prod.monitor.jsonl")]


def rows(tag):
    f = T / f"{tag}.jsonl"
    return [json.loads(l) for l in open(f)] if f.exists() else []


def daemon(tag):
    f = T / f"{tag}.daemon.jsonl"
    return [json.loads(l) for l in open(f)] if f.exists() else []


def agree(rs, R):
    md, ol, rec, fl, worst = 0., np.zeros(len(HZ)), 0, 0, ""
    for r in rs:
        q0 = R.get(tuple(r["unit"][:4]))
        if q0 is None:
            continue
        for lab in ("unsmoothed", "smoothed"):
            a, b = r.get(lab, {}), q0.get(lab, {})
            for q in SC:
                if q in a and q in b and a[q] is not None and b[q] is not None:
                    d = abs(float(a[q]) - float(b[q]))
                    if d > md:
                        md, worst = d, q
            if "openloop" in a and "openloop" in b:
                ol = np.maximum(ol, [abs(a["openloop"][h] - b["openloop"][h]) for h in HZ])
            if "heldout_similarity" in a and "heldout_similarity" in b:
                rec += (a["heldout_similarity"] >= .95) != (b["heldout_similarity"] >= .95)
            fl += bool(a.get("failures")) != bool(b.get("failures"))
    return md, worst, ol, rec, fl


out = {}
print(f"{'config':12s} {'pass1 s':>7s} {'pass2 s':>7s} {'compile s':>9s} {'units/h':>8s} {'CPU s/unit':>10s} {'(worker+daemon)':>16s} {'GPU s':>6s} {'send s':>6s} {'wait s':>6s} {'busy':>4s} {'min GB':>6s} {'GPU%':>6s}")
for mode in ("direct", "resident"):
    for nw in (1, 3):
        tags = [f"t3_{mode}_x1"] if nw == 1 else [f"t3_{mode}_x3_{i}" for i in range(3)]
        R = [rows(t) for t in tags]
        if not all(R):
            continue
        us = [[r for r in rr if "unit" in r] for rr in R]; sm = [next(r for r in rr if r.get("summary")) for rr in R]
        t0 = min(r["t_done"] - r["elapsed"] for x in us for r in x[:1])
        p1_end = max(x[7]["t_done"] for x in us); p2_end = max(x[-1]["t_done"] for x in us)
        p1, p2 = p1_end - t0, p2_end - p1_end; n_units = 8 * nw
        dl = daemon(f"t3_{mode}_x{nw}"); dlb = [d for d in dl if "cpu_s" in d and "batch" in d]
        d_at = lambda t: max([d for d in dlb if d["t"] <= t], key=lambda d: d["t"], default=dict(cpu_s=0., gpu_s=0.))  # noqa: E731
        dcpu2 = d_at(p2_end)["cpu_s"] - d_at(p1_end)["cpu_s"]; dgpu2 = d_at(p2_end)["gpu_s"] - d_at(p1_end)["gpu_s"]
        wcpu = sum(s["worker_cpu_s"] for s in sm) / 2                   # worker CPU is recorded for both passes together
        ms = [m for m in mon if m["phase"] == f"t3_{mode}_x{nw}"]
        md, worst, ol, rec, fl = agree([r for x in us for r in x[8:]], base); md6, _, ol6, _, _ = agree([r for x in us for r in x[8:]], ref64)
        o = dict(pass1=p1, pass2=p2, compile=p1 - p2, units_per_hour=3600 * n_units / p2, cpu_s_per_unit=(wcpu + dcpu2) / n_units, worker_cpu_per_unit=wcpu / n_units,
                 daemon_cpu_per_unit=dcpu2 / n_units, gpu_s_per_unit=dgpu2 / n_units, send_s=sum(s["send_s"] for s in sm) / 2, wait_s=sum(s["wait_s"] for s in sm) / 2,
                 busy=sum(s["busy"] for s in sm), min_avail=min([m["avail_gb"] for m in ms], default=None), gpu_util=[np.mean([m["gpu_util"] or 0 for m in ms]) if ms else None, max([m["gpu_util"] or 0 for m in ms], default=None)],
                 vs_base=dict(max_metric=md, worst=worst, openloop=ol.tolist(), recovery_mismatch=rec, failure_mismatch=fl), vs_ref64=dict(max_metric=md6, openloop=ol6.tolist()))
        out[f"{mode}_x{nw}"] = o
        print(f"{mode+'_x'+str(nw):12s} {p1:7.1f} {p2:7.1f} {p1-p2:9.1f} {o['units_per_hour']:8.0f} {o['cpu_s_per_unit']:10.2f} {'(%.2f+%.2f)' % (o['worker_cpu_per_unit'], o['daemon_cpu_per_unit']):>16s} "
              f"{dgpu2:6.1f} {o['send_s']:6.2f} {o['wait_s']:6.1f} {o['busy']:4d} {o['min_avail'] or 0:6.1f} {o['gpu_util'][0] or 0:4.0f}/{o['gpu_util'][1] or 0}")
print("\nvalidation (pass 2; vs production base results and cmp ref64): max |metric diff| (worst), open-loop max per horizon, recovery / failure mismatches")
for k, o in out.items():
    v = o["vs_base"]
    print(f"  {k:12s} base: {v['max_metric']:.1e} ({v['worst']}) OL " + " ".join(f"{x:.0e}" for x in v["openloop"]) + f"  rec {v['recovery_mismatch']} fail {v['failure_mismatch']}"
          f" | ref64: {o['vs_ref64']['max_metric']:.1e} OL h64 {o['vs_ref64']['openloop'][-1]:.0e}")
(T / "t3.summary.json").write_text(json.dumps(out, indent=1, default=float))
