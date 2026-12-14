"""Diagnostic: does a failed pretrained expert recover with extra optimisation on the same data, or only with extra
experience? All seeds, both experts, no seed selection; the composer study keeps its original checkpoints.

  optimisation: N = 5000, epochs in {120, 240, 480, 960}   (Adam steps scale with epochs)
  experience:   N in {10000, 20000}, epochs = 120          (segments train in parallel: Adam steps unchanged)

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_factor_pretrain_diag.py --run results/diagnostics/deep_cscg_factor_l23_v1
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
import deep_cscg_factor_eval as fe  # noqa: E402
import run_deep_cscg_experiment as runner  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_factor as fc  # noqa: E402

SETTINGS = [("opt", 5000, 120), ("opt", 5000, 240), ("opt", 5000, 480), ("opt", 5000, 960),
            ("exp", 10000, 120), ("exp", 20000, 120)]


def one(args):
    run, level, seed, setting, manifest, ctx = args
    kind, steps, epochs = setting
    torch.set_num_threads(1)
    sx, sa, _ = runner.training_stream(level, seed, manifest["rand_prob"], manifest["source_steps"], ctx["vocabulary"])
    x, a = sx[:steps], sa[:steps - 1]
    W, out = [], dict(seed=seed, kind=kind, steps=steps, epochs=epochs)
    for k, name in enumerate(fc.CHANNELS):
        m = dc.DeepCSCG("monolithic", 3, 4, seed, mono_clones=ctx["counts"][k])
        with torch.no_grad():
            m.output.W.copy_(torch.as_tensor(dc.initial_logits([seed, k + 1], 4, int(sum(ctx["counts"][k])))))
        hist = dc.train(m, ctx["chan"][k][x], a, dc.TrainConfig(window=manifest["window"], segment_length=manifest["segment_length"],
                                                                 epochs=epochs, learning_rate=manifest["learning_rate"]))
        W.append(m.output.W.detach().numpy()); out[f"{name}_adam_steps"] = hist[-1]["adam_steps"]
        out[f"{name}_train_nll_bits"] = hist[-1]["train_nll_bits"]
    model = fe.build(Path("/nonexistent"), dict(seed=seed), ctx, W)
    ab = {}
    fe.expert_block(model, ctx, out, ab)
    out["joint_best"] = ab["joint"]["best"]
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument("--run", type=Path, required=True); p.add_argument("--workers", type=int, default=6)
    args = p.parse_args(); run = args.run.resolve()
    manifest = json.loads((run / "experiment.json").read_text())
    level = manifest["levels"][0]
    ctx = fe.context(run, level, manifest, run / "eval")
    tasks = [(run, level, s, st, manifest, ctx) for s in manifest["seeds"] for st in SETTINGS]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(one, tasks))
    (run / "eval" / "pretrain_diagnostic.json").write_text(json.dumps(rows, indent=1, default=float))
    keys = ["row_train_nll_bits", "col_train_nll_bits", "col_adam_steps", "expert1_row_tv", "expert2_col_tv", "expert2_col_nonself_tv",
            "expert2_col_info_given_channel", "expert2_open8_col_accuracy", "expert1_best", "expert2_best",
            "joint_analytical_canonical_action_tv", "joint_nll_bits", "joint_best"]
    for r in rows:
        print(r["seed"], r["kind"], r["steps"], r["epochs"], " ".join(
            f"{k}={r[k]:.3f}" if isinstance(r[k], float) else f"{k}={r[k]}" for k in keys), flush=True)


if __name__ == "__main__":
    main()
