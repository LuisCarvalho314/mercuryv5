import sys, json, time; from pathlib import Path
TMP = Path(sys.argv[1]); H = Path(sys.argv[2]); sys.argv = ["evaluator.py", "trial", str(TMP / "units.json"), "ff_test"]; sys.path.insert(0, str(H))
import evaluator as E
E.bd.RES = TMP; E.CHECK_EVERY = 1
units = [tuple(u) for u in json.load(open(TMP / "units.json"))]
orig = {u: json.loads(E.bd.cache_file(*u[:4]).read_text()) for u in units}
for u in units:
    t0 = time.time(); b = E.front([u], backfill=True); r = E.back(b)
    kinds = [(e["lab"], "full" if e["nf"] else "filter-only") for _, e in b["ents"]]
    print(u[:4], "paths", kinds, "| %.1fs (decode+filter %.1fs)" % (time.time() - t0, b["t"]["decode_filter"]), "| GPU dispatched:", bool(b["handles"]))
for u in units:
    old, new = orig[u], json.loads(E.bd.cache_file(*u[:4]).read_text())
    changed = [f"{l}.{k}" for l in ("unsmoothed", "smoothed") for k in old[l] if old[l][k] != new[l].get(k)]
    for l in ("unsmoothed", "smoothed"):
        cf = new[l].get("canonical_filtering", {}); sm = new[l]
        print(u[:4], l, "| existing changed:", changed or "none", "| new:", sorted(set(sm) - set(old[l])),
              "| S_TV_A smoothing %.4f filtering %.4f | clones %s / %s | nll %.4f / %.4f" % (sm["S_TV_A"], cf.get("S_TV_A", float("nan")), sm.get("clones_decoded"), cf.get("clones_decoded"), sm["heldout_nll_bits"], cf.get("heldout_nll_bits", float("nan"))))
