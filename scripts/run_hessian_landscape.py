"""Structural metrics over coarse Hessian-landscape grids (W.npy written by scripts/jax_landscape.py --stage planes).

Every grid point is exported with the established snapshot path (rc.snapshot_dc: held-out NLL, top_action_tv = canonical
physical TV, ...) and evaluated with the canonical dynamics evaluator (dyn.evaluate_case: physical / no-self TV, purity,
edge F1, clone utilisation, open-loop accuracy) and ce.dc_extra (calibrated localisation), filtering readout.

PYTHONPATH=.:src .venv/bin/python scripts/run_hessian_landscape.py --tag nll_seed=0_it=5000 [--planes ...] [--bench]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

import deep_cscg_convergence_eval as ce  # noqa: E402
import deep_cscg_dynamics_eval as dyn  # noqa: E402
import run_deep_cscg_convergence as rc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402

LEVEL, STEPS, SEED, ARM = 23, 5000, 0, "land"
LAND = ROOT / "results/diagnostics/jepa_landscape_l23"
dyn.ALIAS[ARM] = "mono_gt"
KEYS = ("mono_analytical_canonical_action_tv", "mono_analytical_canonical_nonself_tv", "mono_analytical_canonical_purity",
        "mono_analytical_canonical_clone_utilisation", "mono_analytical_canonical_edge_f1", "mono_caldecoded_position_accuracy",
        "open1_mono_position_accuracy", "open8_mono_position_accuracy", "nll_bits", "top_action_tv")
CTX = None


def _init():
    global CTX
    torch.set_num_threads(1)
    CTX = rc.context(LAND / "ctx")


def _export(job):
    root, i, W = job
    try:
        eroot = root / f"epoch={i}"
        case = eroot / f"level={LEVEL}" / f"seed={SEED}" / f"steps={STEPS}" / ARM
        if (case / "row.json").exists():
            return "skip"
        rc.write_manifest(eroot, "nll", rc.TEST_SEED, i)
        model = dc.DeepCSCG("monolithic", len(CTX["vocabulary"]), 4, SEED, mono_clones=CTX["capacity"]["gt_clones"])
        with torch.no_grad():
            model.output.W.copy_(torch.as_tensor(W))
        walks, gt, protocol = CTX["roots"]["test"]
        rc.snapshot_dc(model, ARM, SEED, i, [dict(epoch=i, adam_steps=0, train_seconds=0.)], case, walks, gt, protocol, CTX)
        return "ok"
    except Exception as error:
        import traceback
        return f"FAILED {i} {error!r}\n{traceback.format_exc()}"


def collect(root, n):
    out = {k: np.full(n, np.nan) for k in KEYS}
    base = f"level={LEVEL}/seed={SEED}/steps={STEPS}/{ARM}"
    for i in range(n):
        e = root / f"epoch={i}"
        for f in (e / base / "row.json", e / "dynamics" / base / "case.json", e / "extra" / (base + ".json")):
            if f.exists():
                d = json.loads(f.read_text())
                for k in KEYS:
                    if k in d and isinstance(d[k], (int, float)):
                        out[k][i] = d[k]
    return out


def run_plane(pdir, workers, limit=None):
    W = np.load(pdir / "W.npy")
    n = len(W) if limit is None else limit
    root = pdir / "test"
    t = time.perf_counter()
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        for r in as_completed([ex.submit(_export, (root, i, W[i])) for i in range(n)]):
            if r.result() not in ("ok", "skip"):
                print(r.result(), flush=True)
    t_exp = time.perf_counter() - t
    t = time.perf_counter()
    jobs = [j for j in ce.dc_tasks(root, (ARM,)) if j[0] in (dyn.evaluate_case, ce.dc_extra)]
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(ce.call, jobs))
    t_eval = time.perf_counter() - t
    res = collect(root, len(W))
    np.savez_compressed(pdir / "structure.npz", **res)
    print(f"{pdir.name}: {n} points, export {t_exp:.0f}s, evaluate {t_eval:.0f}s ({len(jobs)} jobs)", flush=True)
    return dict(points=n, export_s=t_exp, evaluate_s=t_eval, jobs=len(jobs))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="nll_seed=0_it=5000"); p.add_argument("--planes", nargs="*")
    p.add_argument("--workers", type=int, default=3); p.add_argument("--bench", action="store_true")
    args = p.parse_args()
    base = LAND / "hessian_landscapes" / args.tag / "planes"
    log = {}
    for pdir in sorted(base.glob("*_coarse")):
        if args.planes and not any(pdir.name.startswith(x) for x in args.planes):
            continue
        if (pdir / "structure.npz").exists() and not args.bench:
            continue
        log[pdir.name] = run_plane(pdir, args.workers, limit=2 if args.bench else None)
        if args.bench:
            break
    f = base.parent / ("structure_bench.json" if args.bench else "structure_runs.json")
    old = json.loads(f.read_text()) if f.exists() else {}
    old.update(log); f.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
