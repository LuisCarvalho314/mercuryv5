"""Summarise the offline grad-CSCG backend benchmark (scripts/benchmark_offline_backends.py).

Runs the established evaluator (deep_cscg_convergence_eval: dynamics = canonical physical TV) on every backend's
snapshots, then writes report.md / summary.json next to the benchmark results.

PYTHONPATH=.:src .venv/bin/python scripts/analysis/offline_backend_report.py --output results/diagnostics/deep_cscg_offline_l23/backend_benchmark
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ORDER = ["torch_cpu_float64", "torch_cpu_float32", "torch_mps_float32", "jax_cpu_float64_dense", "jax_cpu_float32_dense",
         "jax_cpu_float64_block", "jax_cpu_float32_block"]
REF = "torch_cpu_float64"
KEYS = dict(mono_gt=("mono", "mono_gt"), readout_product=("joint_raw", "readout_product"))
ARM = "mono_gt"


def fmt(v, p=3, sci=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return f"{v:.2e}" if sci else f"{v:.{p}f}"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]


def evaluate(out, names, workers):
    for n in names:
        root = out / "eval" / n
        if root.exists():
            subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "scripts/analysis/deep_cscg_convergence_eval.py"), "--output", str(root),
                            "--roots", "test", "--families", "nll", "--workers", str(workers)], check=True,
                           stdout=subprocess.DEVNULL)


def tv(out, name, E):
    for sub, key in (("dynamics", "mono_analytical_canonical_action_tv"),):
        rep, arm = KEYS[ARM]
        p = out / "eval" / name / "test" / "nll" / f"epoch={E}" / sub / f"level=23/seed=0/steps=5000/{arm}" / "case.json"
        if p.exists():
            d = json.loads(p.read_text())
            return d.get(f"{rep}_analytical_canonical_action_tv"), d.get(f"{rep}_analytical_canonical_nonself_tv")
    return None, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--skip-eval", action="store_true")
    args = p.parse_args()
    out = args.output.resolve()
    global ARM
    ARM = json.loads((out / f"{REF}.json").read_text()).get("arm", "mono_gt")
    names = [n for n in ORDER if (out / f"{n}.json").exists()]
    if not args.skip_eval:
        evaluate(out, names, args.workers)
    S = {n: json.loads((out / f"{n}.json").read_text()) for n in names}
    R = {n: np.load(out / f"{n}.npz") for n in names}
    ref = R[REF]
    points = sorted(int(k[len("grad_it"):]) for k in ref.files if k.startswith("grad_it") and not k.endswith("_loss"))
    L = [f"# Offline grad-CSCG backend benchmark ({ARM}, level 23, seed 0)", "",
         f"Full-sequence objective over the N = 5000 training prefix ({S[REF]['transitions']:,} transitions, {S[REF]['states']} clone "
         "states, 4 actions), one Adam step per iteration (lr 0.01, Keras-default Adam), identical initial logits and data. "
         f"{len(ref['losses'])} iterations per backend, one CPU thread per process (torch.set_num_threads(1); XLA "
         "--xla_cpu_multi_thread_eigen=false). Steady-state figures exclude warm-up and the first trajectory iteration; "
         "MPS synchronised before every clock read; JAX timed with block_until_ready, compilation reported separately "
         "(lower + compile of the jitted function). Peak memory: maximum RSS of the backend's own fresh process "
         "(MPS: plus Metal driver allocation).", ""]
    rows = []
    for n in names:
        s = S[n]; c = s.get("compile_seconds") or {}
        rows.append([n, fmt(c.get("forward"), 2) if c else "–", fmt(c.get("iteration"), 2) if c else "–",
                     fmt(s["forward_seconds"] * 1e3, 1), fmt(s.get("backward_seconds", np.nan) * 1e3, 1),
                     fmt(s.get("adam_seconds", np.nan) * 1e3, 2) if "adam_seconds" in s else "(in iteration)",
                     fmt(s["iteration_seconds_mean"] * 1e3, 1), fmt(s["iteration_seconds_first"] * 1e3, 1),
                     fmt(s["iterations_per_second"], 2), f"{s['transitions_per_second']:,.0f}",
                     fmt(S[REF]["iteration_seconds_mean"] / s["iteration_seconds_mean"], 1) + "×",
                     f"{s['peak_rss_mb']:.0f}" + (f" (+{s['mps_driver_peak_mb']:.0f} Metal)" if s.get("mps_driver_peak_mb") else ""),
                     s["first_nonfinite_iteration"] or "none"])
    L += ["## Timing", ""] + table(["backend", "compile fwd (s)", "compile iteration (s)", "forward (ms)", "backward (ms)", "Adam (ms)",
                                    "iteration (ms)", "first iteration (ms)", "iterations / s", "transitions / s",
                                    "speed-up vs torch f64", "peak RSS (MB)", "first non-finite"], rows)
    L += ["JAX forward and backward are separate compiled functions (loss; value_and_grad): backward = value_and_grad − "
          "forward. The JAX iteration is one compiled function (value_and_grad + Optax Adam + finiteness check).", ""]
    rows = []
    for n in names:
        l = R[n]["losses"]
        d = np.abs(l - ref["losses"]) / np.abs(ref["losses"])
        g = []
        for E in points:
            k = f"grad_it{E}"
            if k in R[n].files:
                a, b = R[n][k].ravel(), ref[k].ravel()
                g.append((np.linalg.norm(a - b) / np.linalg.norm(b), a @ b / np.linalg.norm(a) / np.linalg.norm(b),
                          abs(float(R[n][f"{k}_loss"]) - float(ref[f"{k}_loss"])) / abs(float(ref[f"{k}_loss"]))))
        g = np.asarray(g) if g else np.full((1, 3), np.nan)
        wd = max(float(np.abs(R[n][f"W_{E}"] - ref[f"W_{E}"]).max()) for E in points if f"W_{E}" in R[n].files)
        rows.append([n, fmt(float(d[0]), sci=True), fmt(float(d.max()), sci=True), fmt(float(g[:, 2].max()), sci=True),
                     fmt(float(g[:, 0].max()), sci=True), fmt(float(g[:, 1].min()), 12), fmt(wd, sci=True), fmt(float(l[-1]), 6)])
    L += ["## Numerical agreement with PyTorch CPU float64", "",
          f"Loss along each backend's own trajectory; loss and gradient at the SAME parameters (the float64 trajectory at "
          f"iterations {', '.join(map(str, points))}); parameter divergence = max |W − W_float64| over those iterations.", ""]
    L += table(["backend", "loss rel. err. (iteration 1)", "max loss rel. err. (own trajectory)", "max loss rel. err. (same params)",
                "max gradient rel. err. (same params)", "min gradient cosine", "max |ΔW|", "final loss (nats)"], rows)
    rows = []
    for n in names:
        vals = [tv(out, n, E) for E in points]
        rows.append([n] + [fmt(v[0], 4) for v in vals] + [fmt(v[1], 4) for v in vals])
    L += ["## Physical transition TV of each backend's own trajectory (established evaluator, held-out walks)", ""]
    L += table(["backend"] + [f"TV it {E}" for E in points] + [f"no-self TV it {E}" for E in points], rows)
    ident = out / "trainer_identity.json"
    if ident.exists():
        L += ["## Benchmark loop = production trainer", "",
              f"deep_cscg.train (window N − 1, one segment) vs the PyTorch float64 benchmark loop: {ident.read_text()}", ""]
    metal = out / "jax_metal_float32.json"
    if metal.exists():
        L += ["## JAX on the Apple GPU (jax-metal)", "", json.loads(metal.read_text())["note"], ""]
    (out / "report.md").write_text("\n".join(L))
    (out / "summary.json").write_text(json.dumps(dict(summaries=S, tv={n: {E: tv(out, n, E) for E in points} for n in names}), indent=2))
    print("\n".join(L))


if __name__ == "__main__":
    main()
