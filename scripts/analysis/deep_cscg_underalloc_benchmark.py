"""Phase 12 computational cost: one fresh process per configuration (peak RSS is per process).

Level 23 shapes (N = 5000 -> 10 segments of 500), established window 40, composer next-observation NLL. Each
configuration times `--windows` training windows after one warm-up window (median seconds per window), then
causal inference over 10 x 500 steps (composer stack: expert filtering + composer filtering + readout; monolith:
filtering + readout). Training-time monitors are off. Configurations: the factor composer at every capacity with
random end-to-end experts (expert gradients) and frozen experts (no expert gradients), the monolith with the
composer's allocation, and the monolith parameter-matched to the whole factor stack.

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_underalloc_benchmark.py \
    --output results/diagnostics/deep_cscg_underalloc_l23_v1/benchmark.json
"""
from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CAPACITIES = (9, 16, 23, 30, 40)
CONFIGS = {f"{kind} K={k}": (kind, k) for k in CAPACITIES for kind in ("composer random E2E", "composer frozen", "mono same", "mono matched")}


def child(name, windows):
    sys.path.insert(0, str(ROOT / "scripts"))
    import numpy as np
    import torch
    import run_deep_cscg_experiment as runner
    import run_deep_cscg_factor_experiment as fx
    from mercury_runs.algorithms.cscg import deep_cscg as dc
    from mercury_runs.algorithms.cscg import deep_cscg_composer as cp
    from mercury_runs.algorithms.cscg import deep_cscg_factor as fc
    from mercury_runs.algorithms.cscg.prepare import to_indices
    torch.set_num_threads(1)
    kind, K = CONFIGS[name]
    positions, raw = runner.cell_observations(23); cell_obs, vocabulary = to_indices(raw)
    cap = dict(dc.capacity_table(cell_obs, positions, len(vocabulary), 4), composer_clones=fx.ALLOCATIONS[K])
    counts = fc.channel_clone_counts(positions, cell_obs, fc.channel_maps(vocabulary))
    x, a, _ = runner.training_stream(23, 0, 0.8, 20000, vocabulary); x, a = x[:5000], a[:4999]
    spans = dc.segments(5000, 500)
    X = torch.as_tensor(np.stack([x[s:e] for s, e in spans])); A = torch.as_tensor(np.stack([a[s:e - 1] for s, e in spans]))
    composer = kind.startswith("composer")
    if composer:
        model = fc.FactorComposerModel(vocabulary, 4, 0, counts, "gaussian_obs", **fx.composer_kwargs(cap, "gaussian_obs"))
        if kind == "composer frozen":
            model.set_frozen(True)
        pc = model.parameter_counts(); params = [p for p in model.parameters() if p.requires_grad]
        trans = pc["expert1"] + pc["expert2"] + pc["composer_transition"]; total, trainable = pc["total"], pc["trainable"]
        readout = int(model.composer.K)
    else:
        clones = fx.composer_clones(cap) if kind == "mono same" else fx.matched_mono_clones(vocabulary, counts, cap)[0]
        model = dc.DeepCSCG("monolithic", len(vocabulary), 4, 0, mono_clones=clones)
        params = list(model.parameters()); trans = total = trainable = int(sum(p.numel() for p in params))
        readout = int(sum(clones))
    opt = torch.optim.Adam(params, lr=0.01)
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    times = []

    def fresh():
        if composer:
            lf = model.init_expert_beliefs(X[:, 0])
            return lf, model.composer.init(lf[0], lf[1], X[:, 0], model.composer.params())
        return model.init_state(X[:, 0]), None
    state = fresh()
    for k in range(windows + 1):
        w0 = (k * 40) % 480
        t0 = time.perf_counter()
        opt.zero_grad()
        if composer:
            loss, _, lf, lc, _ = cp.nll_window_loss(model, state[0], state[1], X, A, w0, w0 + 40)
            loss.backward(); opt.step()
            state = ([f.detach() for f in lf], lc.detach())
        else:
            st, nll = state[0], 0.
            for t in range(w0, w0 + 40):
                st, out = model.step(st, A[:, t], X[:, t + 1], X[:, t])
                nll = nll - out.log_p.sum()
            loss = nll / (40 * X.shape[0])
            loss.backward(); opt.step()
            state = (model.detach(st), None)
        if k:
            times.append(time.perf_counter() - t0)
        if w0 + 40 >= 480:
            state = fresh()
    t0 = time.perf_counter()
    for s in range(10):
        xs, as_ = x[s * 500:(s + 1) * 500], a[s * 500:(s + 1) * 500 - 1]
        cp.composer_walk(model, xs, as_) if composer else dc.filter_walk(model, xs, as_)
    infer = (time.perf_counter() - t0) / 5000
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    scale = 1 if sys.platform == "darwin" else 1024
    print(json.dumps(dict(config=name, kind=kind, composer_clones=K, seconds_per_window=float(np.median(times)),
                          windows_timed=windows, peak_rss_mb=peak / scale / 2 ** 20,
                          rss_increase_during_training_mb=(peak - rss0) / scale / 2 ** 20, inference_ms_per_step=1e3 * infer,
                          total_parameters=int(total), trainable_parameters=int(trainable), transition_parameters=int(trans),
                          top_layer_states=readout)))


def main():
    p = argparse.ArgumentParser(); p.add_argument("--output", type=Path); p.add_argument("--windows", type=int, default=30)
    p.add_argument("--child"); args = p.parse_args()
    if args.child:
        child(args.child, args.windows); return
    rows = []
    for name in CONFIGS:
        r = subprocess.run([sys.executable, "-W", "ignore", __file__, "--child", name, "--windows", str(args.windows)],
                           capture_output=True, text=True, cwd=ROOT)
        if r.returncode:
            print(r.stderr[-2000:]); raise SystemExit(1)
        rows.append(json.loads(r.stdout.strip().splitlines()[-1])); print(rows[-1], flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
