"""Seed-1 check: full decoder + consolidation + open-loop (openloop_backfill protocol), no floors, for stored / smoothed maps."""
import json, os, sys, time
from pathlib import Path
import numpy as np
ROOT = next(_p for _p in Path(__file__).resolve().parents if (_p / "pyproject.toml").exists())
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts/em_prob"), str(ROOT / "scripts"), str(ROOT / "results/diagnostics/openloop_backfill")]
os.chdir(ROOT)
import backfill as bk, calib_study as cs, filter_bench as fb, stride_bench as sb  # noqa: E401,E402
re_ = cs.re_; HERE = Path(__file__).resolve().parent; CAP = ROOT / "results/diagnostics/capacity_fp32"; out = HERE / "eval.json"
rows = json.loads(out.read_text()) if out.exists() else []; have = {(r["alloc"], r["rule"], r["tensor"], r["step"]) for r in rows}
for alloc, prob in (("GT", "L23_n5000/seed=1"), ("GT2", "L23_GT2_n5000/seed=1")):
    P = dict(np.load(CAP / prob / "problem.npz")); co = np.asarray(P["clone_obs"]); walks, gt, source = re_.walk_context(int(P["level"]), str(CAP))
    seqs = re_.indexed_walks(P, walks); x = np.stack([q[0] for q in seqs]); inc = np.stack([q[1] for q in seqs])
    cells = np.stack([np.asarray(c, np.int64) for c in walks["gt_exact_per_walk"]]); sym = np.asarray(P["sym_of_pos"]); assert np.array_equal(sym[cells], x)
    W, L = x.shape; o = sb.offsets(W)[0] % bk.STRIDE; S_ = L - sb.HMAX
    D0 = dict(sb=sb, co=co, x=x, inc=inc, cells=cells, n=int(cells.max()) + 1, sym=sym, W=W, L=L, o=o, S=S_, starts=[np.arange(o[w], S_, bk.STRIDE) for w in range(W)])
    BF = fb.BlockFilter(dict(D0, T32=np.asarray(P["T0"], np.float32)), bk.BATCH)
    for rule in ("hl080", "nll"):
        for k in (1000, 2000, 5000, 20000):
            z = np.load(HERE / f"tensors/{alloc}_{rule}_{k}.npz")
            for tensor, key in (("stored", "S"), ("smoothed", "Ti")):
                if (alloc, rule, tensor, k) in have:
                    continue
                T = z[key].astype(np.float64); t0 = time.perf_counter(); r = dict(alloc=alloc, rule=rule, tensor=tensor, step=k, exact_zeros=int((T == 0).sum()), failures=[])
                try:
                    row, rec, dec = re_.canonical(T, "hl080", P, walks, gt, source, k, len(P["a"]), "full"); c = re_.consolidation(T, P, walks, gt, dec)
                    h = re_.leave_one_walk_in(T, P, walks, gt, dec)["stats"]
                    r.update(heldout_similarity=h["heldout_similarity"]["mean"], heldout_nll_bits=row["heldout_nll_bits"], interior_purity=row["interior_purity"],
                             recall=row["recall"], clones_decoded=c["clones_decoded"], clones_per_cell=c["clones_per_cell"], duplicated_cells=c["duplicated_cells"], cells_covered=c["cells_covered"])
                    r["failures"] += [f"full: non-finite {q}" for q in ("heldout_similarity", "heldout_nll_bits") if not np.isfinite(r[q])]
                except Exception as e:
                    r["failures"].append(f"full: {type(e).__name__}: {str(e)[:200]}")
                try:
                    d = dict(D0, T32=T.astype(np.float32)); Cw, B0 = BF.to_dense(d, *BF(d)); bad = int(sum((~np.isfinite(b)).any(1).sum() for b in B0))
                    mean, per, nst = bk.openloop(d, fb.calibrate(Cw), B0); r["openloop"] = dict(zip(map(str, sb.H), mean.tolist()))
                    if bad or not np.all(np.isfinite(mean)):
                        r["failures"].append(f"open-loop: {bad} non-finite start beliefs")
                except Exception as e:
                    r["failures"].append(f"open-loop: {type(e).__name__}: {str(e)[:200]}")
                rows.append(r); out.write_text(json.dumps(rows, indent=1))
                print(alloc, rule, tensor, k, {q: round(r[q], 4) for q in ("heldout_similarity", "heldout_nll_bits", "recall", "clones_per_cell") if q in r},
                      r.get("clones_decoded"), {h_: round(v, 4) for h_, v in r.get("openloop", {}).items() if h_ in ("0", "8", "64")}, r["failures"], f"{time.perf_counter() - t0:.0f}s", flush=True)
