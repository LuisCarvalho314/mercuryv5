"""Phase 13 first-layer diagnostic (the Phase 10 procedure): does a sensory expert that fails to recover its axis
dynamics recover with more optimisation on the same data, or only with more experience? All seeds, all four experts,
no selection; the study's checkpoints are not replaced.

  optimisation: N = 5000, epochs in {120, 240, 480, 960}   (Adam steps scale with epochs)
  experience:   N in {10000, 20000}, epochs = 120          (segments train in parallel: Adam steps unchanged)

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_sensory_pretrain_diag.py --run results/diagnostics/deep_cscg_sensory_l23_v1
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
import deep_cscg_sensory_eval as se  # noqa: E402
import run_deep_cscg_experiment as runner  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_sensory as ss  # noqa: E402

SETTINGS = [("opt", 5000, 120), ("opt", 5000, 240), ("opt", 5000, 480), ("opt", 5000, 960),
            ("exp", 10000, 120), ("exp", 20000, 120)]
LN2 = np.log(2.)


def one(args):
    level, seed, setting, manifest, ctx = args
    kind, steps, epochs = setting
    torch.set_num_threads(1)
    sx_, sa, _ = runner.training_stream(level, seed, manifest["rand_prob"], manifest["source_steps"], ctx["vocabulary"])
    x, a = sx_[:steps], sa[:steps - 1]
    W, out = [], dict(seed=seed, kind=kind, steps=steps, epochs=epochs)
    for e, name in enumerate(ss.SENSORS):
        m = dc.DeepCSCG("monolithic", 2, 4, seed, mono_clones=ctx["counts"][e])
        with torch.no_grad():
            m.output.W.copy_(torch.as_tensor(dc.initial_logits([seed, e + 1], 4, int(sum(ctx["counts"][e])))))
        hist = dc.train(m, ctx["smaps"][e][x], a, dc.TrainConfig(window=manifest["window"], segment_length=manifest["segment_length"],
                                                                epochs=epochs, learning_rate=manifest["learning_rate"]))
        W.append(m.output.W.detach().numpy()); out[f"{name}_adam_steps"] = hist[-1]["adam_steps"]
        out[f"{name}_train_nll_bits"] = hist[-1]["train_nll_bits"]
    model = se.build(seed, ctx, W)
    _, tf, cf = se.first_layer_block(model, ctx, out)
    out["product_unrestricted_nll_bits"] = float(-np.concatenate([r["unrestricted_log_p"] for r in tf]).mean() / LN2)
    out["product_compatible_nll_bits"] = float(-np.concatenate([r["compatible_log_p"] for r in tf]).mean() / LN2)
    out["product_incompatible_mass_mean"] = float(np.concatenate([r["removed_mass"] for r in tf]).mean())
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument("--run", type=Path, required=True); p.add_argument("--workers", type=int, default=6)
    args = p.parse_args(); run = args.run.resolve()
    manifest = json.loads((run / "experiment.json").read_text())
    level = manifest["levels"][0]
    ctx = se.context(run, level, manifest, run / "eval")
    tasks = [(level, s, st, manifest, ctx) for s in manifest["seeds"] for st in SETTINGS]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(one, tasks))
    (run / "eval" / "pretrain_diagnostic.json").write_text(json.dumps(rows, indent=1, default=float))
    for r in rows:
        print(r["seed"], r["kind"], r["steps"], r["epochs"], " ".join(
            f"{s}: nll={r[f'{s}_sensor_nll_bits']:.4f} tv={r[f'{s}_tv']:.3f} best={r[f'{s}_best']}" for s in ss.SENSORS),
            f"product={r['product_unrestricted_nll_bits']:.4f}", flush=True)


if __name__ == "__main__":
    main()
