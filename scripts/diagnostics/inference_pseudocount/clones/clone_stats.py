"""Active clones and concentration for SSL (hl080) and EM, stored (unsmoothed) vs inference (smoothed) tensors.
mode full : room_eval canonical + consolidation, full decoder, 100 held-out walks (project venv)
mode train: metrics.Metrics.assignment on the training stream (JAX venv): eff clones per symbol, near-unused, I_norm"""
import json, os, sys, time
from pathlib import Path
import numpy as np
ROOT = next(_p for _p in Path(__file__).resolve().parents if (_p / "pyproject.toml").exists()); HERE = Path(__file__).resolve().parent; B = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts/em_prob"), str(ROOT / "scripts")]; os.chdir(ROOT)
CAP = ROOT / "results/diagnostics/capacity_fp32"; STEPS = (0, 50, 100, 250, 500, 1000, 2000, 5000, 10000, 20000)
PROBS = dict(GT=(CAP / "L23_n5000/seed=7", B), GT2=(CAP / "L23_GT2_n5000/seed=0", B / "GT2_seed0"))
MODE = sys.argv[1]; out = HERE / f"{MODE}.json"; rows = json.loads(out.read_text()) if out.exists() else []
have = {(r["alloc"], r["rule"], r["tensor"], r["step"]) for r in rows}
for alloc, (src, base) in PROBS.items():
    P = dict(np.load(src / "problem.npz"))
    if MODE == "full":
        import room_eval as re_
        walks, gt, source = re_.walk_context(int(P["level"]), str(CAP))
    else:
        import metrics as mt
        import em_core as ec, jax, jax.numpy as jnp
        M = object.__new__(mt.Metrics)                     # Metrics.__init__ minus the level-23 GT-allocation projection (assignment() only)
        M.co = np.asarray(P["clone_obs"]); M.E = ec.EM(ec.layout(P["x"], P["a"], M.co)); M.pos = np.asarray(P["pos"]); sym = np.asarray(P["sym_of_pos"])
        M.blocks = [(np.flatnonzero(M.co == s), np.flatnonzero(sym == s)) for s in np.unique(M.co)]
        ps = np.bincount(M.pos[1:], minlength=len(sym)) / (len(M.pos) - 1); M.H_SX = 0.
        for I_, Sx in M.blocks:
            px = ps[Sx].sum(); q = ps[Sx] / px; M.H_SX += px * float(-(q[q > 0] * np.log(q[q > 0])).sum())
        M._fnext = jax.jit(lambda T: (lambda I: I["p"] / jnp.exp(I["logc"])[:, None])(M.E.infer(T)))
    for rule, run in (("SSL", "inference_kappa"), ("EM", "inference_kappa_nll")):
        for tensor, key in (("stored", "S"), ("smoothed", "Ti")):
            for k in STEPS:
                if (alloc, rule, tensor, k) in have:
                    continue
                T = np.load(base / f"runs/{run}/iteration={k}.npz")[key].astype(np.float64); t0 = time.perf_counter()
                r = dict(alloc=alloc, rule=rule, tensor=tensor, step=k, K=len(P["clone_obs"]))
                if MODE == "full":
                    row, rec, dec = re_.canonical(T, "hl080", P, walks, gt, source, k, len(P["a"]), "full"); c = re_.consolidation(T, P, walks, gt, dec)
                    r.update({q: row[q] for q in ("recall", "purity", "clone_utilisation", "interior_recall", "interior_purity", "interior_clones_used")},
                             **{q: c[q] for q in ("clones_decoded", "cells_covered", "clones_per_cell", "duplicated_cells")})
                else:
                    a = M.assignment(T); r.update(I_norm=float(a["I_norm"]), near_unused=int(a["near_unused"]) if np.ndim(a["near_unused"]) == 0 else a["near_unused"],
                                                  eff_clones_per_symbol={str(s): float(v) for s, v in a["eff_clones_per_symbol"].items()})
                rows.append(r); out.write_text(json.dumps(rows, indent=1))
                print({q: (round(v, 4) if isinstance(v, float) else v) for q, v in r.items() if q != "eff_clones_per_symbol"}, f"{time.perf_counter() - t0:.0f}s", flush=True)
