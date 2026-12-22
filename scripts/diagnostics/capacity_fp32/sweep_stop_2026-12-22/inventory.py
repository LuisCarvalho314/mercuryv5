"""Read-only inventory of the capacity_fp32 sweep: every (problem, seed, arm) in the schedule or on disk ->
completed (done.json, iterations >= 20000) / partial (latest.npz or retained checkpoints, no done.json) / pending (scheduled,
nothing on disk); plus the sweep's own evaluation (eval/<arm>/canonical.json, cross_decoder) and desmoothing cache coverage."""
import json, re, sys, collections; from pathlib import Path
import numpy as np
ROOT = Path(sys.argv[1]); C = ROOT / "results/diagnostics/capacity_fp32"; DZ = ROOT / "results/diagnostics/desmooth/results"; OUT = Path(sys.argv[2])
sched = collections.OrderedDict()
for line in (C / "schedule.txt").read_text().splitlines():
    if line.strip():
        q, *arms = line.split(); p = Path(q); sched.setdefault((p.parent.name, p.name), []).extend(arms)   # a pair can span several lines
rows = []; seen = set()
keys = set((pd.name, sd.name, rd.name) for pd in C.iterdir() if pd.is_dir() and "_n" in pd.name for sd in pd.glob("seed=*") for rd in (sd / "runs").glob("*") if rd.is_dir())
keys |= {(pr, sd, a) for (pr, sd), arms in sched.items() for a in arms}
for prob, sd, arm in sorted(keys):
    rd = C / prob / sd / "runs" / arm; ev = C / prob / sd / "eval" / arm
    m = re.match(r"(L23|N6|N7|R9x5)(?:_(GT2|GT5|U50|U100))?_n(\d+)", prob); alloc = m.group(2) or "GT"
    done = rd / "done.json"; dj = json.loads(done.read_text()) if done.exists() else None
    retained = sorted(int(f.stem.split("=")[1]) for f in rd.glob("iteration=*.npz")) if rd.exists() else []
    lat = None
    if (rd / "latest.npz").exists():
        try: lat = int(np.load(rd / "latest.npz")["iteration"])
        except Exception as ex: lat = f"unreadable: {ex}"
    status = "completed" if dj and dj.get("iterations", 0) >= 20000 else "partial" if (lat is not None or retained) else "pending"
    dz = len(list((DZ / prob / sd / arm).glob("step=*.json"))) if (DZ / prob / sd / arm).exists() else 0
    rows.append(dict(problem=prob, room=m.group(1), allocation=alloc, transitions=int(m.group(3)), seed=int(sd.split("=")[1]), arm=arm, status=status,
                     in_schedule=arm in sched.get((prob, sd), []), resume_from=lat if status == "partial" else None, retained_checkpoints=retained,
                     sweep_eval_canonical=(ev / "canonical.json").exists(), sweep_eval_heldout=(ev / "heldout_loo.json").exists(),
                     sweep_eval_cross=[x.name.split("=")[1] for x in ev.glob("cross_decoder=*") if (x / "canonical.json").exists()],
                     desmooth_cache_files=dz))
for pd in sorted(C.iterdir()):                                   # problem folders without any run (e.g. Uniform50): data only
    m = re.match(r"(L23|N6|N7|R9x5)(?:_(GT2|GT5|U50|U100))?_n(\d+)$", pd.name)
    if not m: continue
    for sd in sorted(pd.glob("seed=*")):
        if not any((sd / "runs").glob("*")) and (sd / "problem.npz").exists():
            rows.append(dict(problem=pd.name, room=m.group(1), allocation=m.group(2) or "GT", transitions=int(m.group(3)), seed=int(sd.name.split("=")[1]),
                             arm=None, status="data_only", in_schedule=False, resume_from=None, retained_checkpoints=[], sweep_eval_canonical=False,
                             sweep_eval_heldout=False, sweep_eval_cross=[], desmooth_cache_files=0))
OUT.write_text(json.dumps(dict(generated=__import__("time").strftime("%Y-%m-%d %H:%M:%S"), runs=rows), indent=1))
c = collections.Counter((r["allocation"], r["status"]) for r in rows)
print("by allocation x status:"); [print(f"  {a:5s} {s:9s} {n}") for (a, s), n in sorted(c.items())]
print("partial:"); [print("  ", r["problem"], r["seed"], r["arm"], "resume from", r["resume_from"]) for r in rows if r["status"] == "partial"]
print("completed but sweep evaluation missing:", sum(r["status"] == "completed" and not r["sweep_eval_canonical"] for r in rows))
