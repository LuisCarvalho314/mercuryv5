"""Production hybrid deployment report: per phase (monitor phase file) evaluation throughput, open-loop sources, agreement, GPU,
sweep rate, memory; then the combined sweep + backfill ETA."""
import json, re, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; DS = HERE.parent; sys.path[:0] = [str(DS)]
CAP = DS.parent / "capacity_fp32"; HZ = ["0", "1", "2", "4", "8", "16", "32", "64"]
mon = [json.loads(l) for l in open(HERE / "trial/prod.monitor.jsonl")]
phases = []
for m in mon:
    if not phases or phases[-1][0] != m["phase"]:
        phases.append([m["phase"], m["t"], m["t"]])
    phases[-1][2] = m["t"]
ts = lambda s: datetime.strptime(s, "%Y-%m-%d %H:%M:%S").timestamp()  # noqa: E731
units = []
for l in open(DS / "backfill.log"):
    m = re.match(r"(\S+ \S+) w\d+ (\S+) (\d+) (\S+) (\d+) ([\d.]+)s .*?(?:ol (\S+) )?reused", l)
    if m:
        units.append(dict(t=ts(m.group(1)), prob=m.group(2), seed=int(m.group(3)), arm=m.group(4), step=int(m.group(5)), s=float(m.group(6)), ol=m.group(7) or ""))
print(f"{'phase':15s} {'min':>5s} {'units':>5s} {'units/h':>7s} {'final s':>7s} {'inter s':>7s} {'sidecar':>7s} {'cpu64':>5s} | sweep it/s/run  GPU mean/max  min avail  cpu sweep/backfill/other")
rep = {}
for ph, t0, t1 in phases:
    us = [u for u in units if t0 <= u["t"] <= t1]; ms = [m for m in mon if m["phase"] == ph][1:]
    if not ms:
        continue
    dur = (t1 - t0) / 60; fin = [u["s"] for u in us if u["step"] == 20000]; inter = [u["s"] for u in us if u["step"] != 20000]
    src = ",".join(u["ol"] for u in us).split(","); hit = src.count("gpu32_sidecar"); fb = src.count("cpu64")
    sw = sum(m["sweep_iter_per_s"] for m in ms) / max(1, sum(m["active_runs"] for m in ms))
    r = dict(minutes=dur, units=len(us), units_per_hour=60 * len(us) / dur if dur else 0, final_s=np.mean(fin) if fin else None, inter_s=np.mean(inter) if inter else None,
             sidecar=hit, cpu64=fb, sweep_it_per_s_per_run=sw, runs=np.mean([m["active_runs"] for m in ms]), gpu_mean=np.mean([m["gpu_util"] or 0 for m in ms]),
             gpu_max=max(m["gpu_util"] or 0 for m in ms), min_avail=min(m["avail_gb"] for m in ms), cpu={k: np.mean([m["cpu"][k] for m in ms]) for k in ms[0]["cpu"]})
    rep[ph] = r
    print(f"{ph:15s} {dur:5.1f} {len(us):5d} {r['units_per_hour']:7.0f} {r['final_s'] or 0:7.2f} {r['inter_s'] or 0:7.2f} {hit:7d} {fb:5d} | {sw:6.2f} ({r['runs']:.1f} runs)  "
          f"{r['gpu_mean']:4.0f}/{r['gpu_max']:3d}%  {r['min_avail']:5.1f}GB  {r['cpu']['sweep']:.0f}/{r['cpu']['backfill']:.0f}/{r['cpu']['other']:.0f}")
# numerical agreement + failures of units written since deployment
t_dep = next((t0 for ph, t0, _ in phases if ph == "hybrid"), None); chk = np.zeros(len(HZ)); nchk = 0; drift = np.zeros(len(HZ)); fails = 0; n = 0; src = {}
for f in (DS / "results").rglob("step=*.json"):
    if t_dep and f.stat().st_mtime >= t_dep:
        d = json.loads(f.read_text())
        if "pipeline" not in d:
            continue
        n += 1
        for lab in ("unsmoothed", "smoothed"):
            x = d.get(lab, {}); fails += bool(x.get("failures")); s = x.get("openloop_source")
            if s:
                src[s] = src.get(s, 0) + 1
            if "openloop_check_vs_cpu64" in x:
                chk = np.maximum(chk, [x["openloop_check_vs_cpu64"][h] for h in HZ]); nchk += 1
            if "openloop_mass_drift_max" in x:
                drift = np.maximum(drift, [x["openloop_mass_drift_max"][h] for h in HZ])
print(f"\nunits written by the new pipeline: {n}; tensors with failures: {fails}; open-loop sources {src}")
print(f"GPU vs CPU64 agreement on {nchk} sampled tensors, max |diff| per horizon: " + " ".join(f"h{h}:{v:.0e}" for h, v in zip(HZ, chk)))
print("mass drift max per horizon: " + " ".join(f"h{h}:{v:.0e}" for h, v in zip(HZ, drift)))
gl = [json.loads(l) for l in open(DS / "gpu_service.log")]; gl = [g for g in gl if "tensors" in g and "per_hour" in g]
if gl:
    print(f"GPU service (last report): {gl[-1]['tensors']} tensors, {gl[-1]['per_hour']:.0f}/h, GPU busy {100*gl[-1]['gpu_busy_frac']:.0f}% of wall, outstanding {gl[-1]['outstanding']}")
# ETA
import backfill_desmooth as bd
pend = len(bd.pending()); sup = [l for l in open(DS / "supervisor.log") if "unstarted=" in l][-1]; unstarted = int(re.search(r"unstarted=(\d+)", sup).group(1))
ev = [json.loads(l.replace("'", '"')) for l in open(CAP / "sweep.log") if l.startswith("{'time'") and "'event': 'trained " in l]
now = time.time(); recent = [e for e in ev if now - ts(e["time"]) < 6 * 3600]
runs_h = len(recent) / 6; running = 6
sched = sum(1 for l in open(CAP / "schedule.txt") if l.strip() and not l.startswith("#"))
sweep_left = unstarted + running; t_sweep = sweep_left / runs_h if runs_h else float("nan")
r_h = rep.get("hybrid", {}).get("units_per_hour") or 0; r_c = rep.get("cpu64_control", {}).get("units_per_hour") or 0
print(f"\nsweep: {unstarted} unstarted + ~{running} running; {runs_h:.1f} runs/h over the last 6 h -> ~{t_sweep:.1f} h to finish")
print(f"backfill: {pend} units pending (incl. units of runs not yet trained appear as the sweep progresses)")
for name, r1 in (("hybrid", r_h), ("cpu64", r_c)):
    if r1:
        during = r1 * t_sweep; left = max(0, pend + 9 * sweep_left - during)                 # 9 non-initial checkpoints per run still to come
        for nw, eff in ((8, 0.6),):
            after = left / (r1 * nw * eff)
            print(f"  {name:6s}: {r1:.0f} units/h with 1 worker during the sweep -> {during:.0f} units by sweep end; remaining {left:.0f} with {nw} workers "
                  f"(x{eff} efficiency for E-cores/contention) -> +{after:.1f} h; combined ETA ~{t_sweep + after:.1f} h")
(HERE / "trial/prod_report.json").write_text(json.dumps(rep, indent=1, default=float))
