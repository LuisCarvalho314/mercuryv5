"""Read-only integrity scan of capacity_fp32 + the desmoothing cache: every checkpoint .npz opens and holds a finite T,
every done.json / eval json / desmoothing json parses."""
import json, sys, zipfile, collections; from pathlib import Path
import numpy as np
ROOT = Path(sys.argv[1]); C = ROOT / "results/diagnostics/capacity_fp32"; DZ = ROOT / "results/diagnostics/desmooth/results"
n = collections.Counter(); bad = []
for f in C.glob("*_n*/seed=*/runs/*/*.npz"):
    try:
        with np.load(f) as z: T = z["T"]; ok = np.isfinite(T).all()
        n["checkpoint_npz"] += 1
        if not ok: bad.append((str(f), "non-finite T"))
    except Exception as ex: bad.append((str(f), repr(ex)[:120]))
for f in C.glob("*_n*/seed=*/problem.npz"):
    try: np.load(f).files; n["problem_npz"] += 1
    except Exception as ex: bad.append((str(f), repr(ex)[:120]))
for pat, key in (("*_n*/seed=*/runs/*/done.json", "done_json"), ("*_n*/seed=*/eval/**/*.json", "eval_json"), ("*_n*/seed=*/problem.json", "problem_json")):
    for f in C.glob(pat):
        try: json.loads(f.read_text()); n[key] += 1
        except Exception as ex: bad.append((str(f), repr(ex)[:120]))
for f in DZ.rglob("step=*.json"):
    try: json.loads(f.read_text()); n["desmooth_json"] += 1
    except Exception as ex: bad.append((str(f), repr(ex)[:120]))
for f in C.glob("report/**/*"):
    if f.is_file(): n["report_files"] += 1
out = dict(counts=dict(n), problems=bad); (Path(sys.argv[2])).write_text(json.dumps(out, indent=1)); print(json.dumps(dict(n)), "| problems:", len(bad)); [print("  ", b) for b in bad[:10]]
