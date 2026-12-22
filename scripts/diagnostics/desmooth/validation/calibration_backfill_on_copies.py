import sys, json; from pathlib import Path
TMP = Path(sys.argv[1]); H = Path(sys.argv[2]); sys.argv = ["evaluator.py", "trial", str(TMP / "units.json"), "bf_test"]; sys.path.insert(0, str(H))
import evaluator as E
E.bd.RES = TMP; E.EVAL_CHECK = None; E.CHECK_EVERY = 1
units = [tuple(u) for u in json.load(open(TMP / "units.json"))]
orig = {u: json.loads(E.bd.cache_file(*u[:4]).read_text()) for u in units}
for u in units:                                                       # one layout per batch
    b = E.front([u], backfill=True); r = E.back(b)
for u in units:
    old, new = orig[u], json.loads(E.bd.cache_file(*u[:4]).read_text())
    changed = [f"{l}.{k}" for l in ("unsmoothed", "smoothed") for k in old[l] if old[l][k] != new[l].get(k)] + [k for k in old if k not in ("unsmoothed", "smoothed") and old[k] != new.get(k)]
    for l in ("unsmoothed", "smoothed"):
        n = new[l]; rb = n.get("calibration_backfill", {})
        print(u[:4], l, "| existing fields changed:", changed or "none", "| new:", sorted(set(n) - set(old[l])),
              "| soft TV %.4f (hard %.4f) | ol_hard@8 %.4f (soft %.4f) | GPU-CPU64 hard %.0e" % (n["heldout_soft_similarity"], n["heldout_similarity"], n["openloop_hard"]["8"], n["openloop"]["8"], max(n["openloop_hard_check_vs_cpu64"].values())),
              "| reproduction:", {k: (f"{v:.0e}" if isinstance(v, float) else v) for k, v in rb.get("reproduction_of_stored", {}).items()})
