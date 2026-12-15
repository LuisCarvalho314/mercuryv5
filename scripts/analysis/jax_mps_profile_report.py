"""Report for scripts/jax_mps_latency_profile.py: latency plot, tables, and the measured / inferred decomposition.

PYTHONPATH=.:src .venv/bin/python scripts/analysis/jax_mps_profile_report.py --dir results/diagnostics/deep_cscg_offline_l23/jax_mps_profile
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CPU_REF_S = None   # JAX CPU float64 block steady iteration (read from the backend benchmark if present)


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]


def ms(v):
    return "–" if v is None else (f"{v * 1e3:,.0f}" if v >= 0.1 else f"{v * 1e3:.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--cpu-benchmark", type=Path, default=None)
    args = p.parse_args()
    D = args.dir
    runs = {k: json.loads((D / f"profile_{k}.json").read_text()) for k in ("sync", "async") if (D / f"profile_{k}.json").exists()}
    cpu = None
    cb = args.cpu_benchmark or D.parent / "backend_benchmark" / "jax_cpu_float64_block.json"
    if cb.exists():
        cpu = json.loads(cb.read_text())["iteration_seconds_mean"]

    fig, axes = plt.subplots(1, len(runs), figsize=(7 * len(runs), 4.5), squeeze=False)
    for ax, (mode, R) in zip(axes[0], runs.items()):
        for B, r in R["batches"].items():
            lat = [r["first_exec_s"]] + r["iter_2_21_s"] + r["iter_22_100_sync_s"]
            ax.plot(range(1, len(lat) + 1), lat, marker=".", ms=3, lw=.8, label=f"B = {B}")
        ax.set_yscale("log"); ax.set_xlabel("Adam iteration"); ax.set_ylabel("latency (s, synchronised per iteration)")
        ax.set_title(f"jax-mps, {mode} dispatch ({R['devices'][0]})", fontsize=9); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(D / "latency_vs_iteration.png", dpi=130); plt.close(fig)

    L = ["# jax-mps latency decomposition (GT-sized monolith, block-sparse, float32, full 4,999-step sequence)", "",
         "B identical models (vmap) from the same initial logits; every model's loss must match the JAX CPU float64 "
         "trajectory. Times in ms. Synchronised = block_until_ready after every iteration; pipelined = 79 iterations "
         "dispatched back to back with one synchronisation at the end.", ""]
    for mode, R in runs.items():
        L += [f"## {mode} dispatch (JAX_MPS_ASYNC_DISPATCH={R['async_dispatch']}; platform {R['platform']}, devices {R['devices']})", ""]
        rows = []
        for B, r in R["batches"].items():
            it = r["iter_2_21_s"]
            rows.append([B, ms(r["compile_s"]), ms(r["first_exec_s"]), ms(it[0]), ms(float(np.median(it))), ms(it[-1]),
                         ms(r["steady_sync_mean_s"]), ms(r["steady_sync_median_s"]), ms(r["steady_pipelined_mean_s"]),
                         ms(r["dispatch_median_s"]), f"{int(B) / r['steady_pipelined_mean_s']:.1f}",
                         f"{r['loss_rel_err_max']:.1e}", r["finite"], ",".join(r["platforms"])])
        L += table(["B", "compile", "first exec", "iter 2", "median iter 2–21", "iter 21", "mean 22–100 (sync)",
                    "median 22–100 (sync)", "mean 22–100 (pipelined)", "host dispatch (median)", "model updates / s",
                    "max loss rel. err. vs f64 (100 its)", "finite", "result device"], rows)
        rows = []
        for B, r in R["batches"].items():
            for k, f in r["fused"].items():
                rows.append([B, k, ms(f["compile_s"]), ms(f["first_call_s"]), ms(f["steady_call_s"]), ms(f["per_iteration_s"]),
                             f"{int(B) / f['per_iteration_s']:.1f}", f"{f['loss_rel_err_max']:.1e}"])
        L += ["Adam iterations fused into one compiled call (lax.scan over iterations):", ""]
        L += table(["B", "iterations per call", "compile", "first call", "steady call", "per iteration", "model updates / s",
                    "max loss rel. err."], rows)
        for B, m in R.get("micro", {}).items():
            rows = [[name, *[ms(v[str(T)] if str(T) in v else v[T]) for T in (100, 1000, 5000)],
                     f"{m['fit'][name]['slope_s_per_step'] * 1e6:.1f}", ms(m["fit"][name]["intercept_s"])] for name, v in m["times"].items()]
            L += [f"Per-timestep microbenchmark (B = {B}): scan length vs time (measured)", ""]
            L += table(["body", "T = 100", "T = 1,000", "T = 5,000", "slope (µs / step)", "intercept"], rows)
            L += [f"Same arithmetic without the recurrence (all 5,000 steps at once): forward {ms(m['parallel_forward_5000_s'])} ms, "
                  f"value_and_grad {ms(m['parallel_grad_5000_s'])} ms (measured).", ""]
    # decomposition (sync run, B = 1 and the largest B)
    if "sync" in runs:
        R = runs["sync"]
        L += ["## Decomposition of one Adam iteration", "",
              "Measured: compile, first execution, steady iteration (synchronised and pipelined), host dispatch, scan "
              "times by length and body, non-recurrent arithmetic. Inferred (from those measurements): warm-up excess = "
              "first execution − steady median; loop machinery per iteration = trivial-scan slope × 4,999 (forward + "
              "backward scans: × 2); recurrence-bound remainder = steady − arithmetic − loop machinery.", ""]
        rows = []
        for B, r in R["batches"].items():
            m = R["micro"].get(B) or R["micro"].get(str(B))
            steady = r["steady_sync_median_s"]
            warm = r["first_exec_s"] - steady
            if m:
                loop = 2 * 4999 * m["fit"]["trivial"]["slope_s_per_step"]
                arith = m["parallel_grad_5000_s"]
                grad_slope = m["fit"]["grad"]["slope_s_per_step"]
                rest = steady - arith - loop
                rows.append([B, ms(r["compile_s"]), ms(warm), ms(r["dispatch_median_s"]), ms(steady), ms(r["steady_pipelined_mean_s"]),
                             f"{grad_slope * 1e6:.0f}", ms(loop), ms(arith), ms(rest)])
            else:
                rows.append([B, ms(r["compile_s"]), ms(warm), ms(r["dispatch_median_s"]), ms(steady), ms(r["steady_pipelined_mean_s"]),
                             "–", "–", "–", "–"])
        L += table(["B", "compile (measured)", "warm-up excess (inferred)", "host dispatch (measured)", "steady sync (measured)",
                    "steady pipelined (measured)", "value_and_grad per step µs (measured slope)",
                    "loop machinery (inferred)", "arithmetic lower bound (measured)", "remainder (inferred)"], rows)
        if cpu:
            L += [f"Reference: JAX CPU float64 block-sparse, one thread, B = 1: {cpu * 1e3:.1f} ms per iteration "
                  f"({1 / cpu:.0f} model updates / s per core).", ""]
    (D / "report.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
