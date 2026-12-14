"""Computational cost of each composition, one fresh process per configuration (peak RSS is per process).

Level 23 shapes (N = 5000 -> 10 segments of 500), established window 40 and teacher lookahead 39; K timed training
windows after one warm-up window; inference = causal filtering plus the readout on 10 x 500 test-length walks.
Training-time diagnostics of the logint objective are switched off (they do not affect the loss).

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_logint_benchmark.py --output results/diagnostics/deep_cscg_logint_l23_v1/benchmark.json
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
CONFIGS = {"jepa_mono (GT 40)": ("monolithic", "mono", 0., 1., "gt"),
           "jepa_mono (matched)": ("monolithic", "mono", 0., 1., "matched"),
           "A unrestricted": ("readout_product", "unrestricted", 0., 1., None),
           "B compatible": ("readout_product", "compatible", 0., 1., None),
           "logint lambda=0.5": ("readout_product", "logint", 0.5, 1., None),
           "temperature tau=0.5": ("readout_product", "logint", 0., 0.5, None)}


def child(name, K):
    sys.path.insert(0, str(ROOT / "scripts"))
    import numpy as np
    import torch
    import run_deep_cscg_experiment as runner
    from mercury_runs.algorithms.cscg import deep_cscg as dc
    from mercury_runs.algorithms.cscg import deep_cscg_jepa as dj
    from mercury_runs.algorithms.cscg import deep_cscg_logint as li
    from mercury_runs.algorithms.cscg.prepare import to_indices
    li.DIAGNOSTICS = False
    torch.set_num_threads(1)
    arch, obj, lam, tau, mono = CONFIGS[name]
    positions, raw = runner.cell_observations(23); cell_obs, vocabulary = to_indices(raw)
    cap = dc.capacity_table(cell_obs, positions, len(vocabulary), 4)
    x, a, _ = runner.training_stream(23, 0, 0.8, 20000, vocabulary); x, a = x[:5000], a[:4999]
    clones = cap["gt_clones"] if mono == "gt" else cap["mono_matched_clones"]
    model = dc.DeepCSCG(arch, len(vocabulary), 4, 0, mono_clones=clones, expert_clones=[cap["expert_clones"]] * 2)
    cfg = dj.JepaConfig(objective=obj, interaction=lam, temperature=tau)
    spans = dc.segments(5000, 500)
    X = torch.as_tensor(np.stack([x[s:e] for s, e in spans])); A = torch.as_tensor(np.stack([a[s:e - 1] for s, e in spans]))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    teacher = [l.log_T().detach().clone() for l in dj.layers(model)]
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    lf = dj.init_beliefs(model, X[:, 0]); lh = [f.detach() for f in lf]
    times = []
    for k in range(K + 1):
        w0 = (k * 40) % 480
        t0 = time.perf_counter()
        opt.zero_grad()
        loss, _, lf, lh, _ = dj.window_loss(model, obj, lf, teacher, lh, X, A, w0, w0 + 40, 39, lam, tau)
        loss.backward(); opt.step()
        lf = [f.detach() for f in lf]
        if k:
            times.append(time.perf_counter() - t0)
        if w0 + 40 >= 480:
            lf = dj.init_beliefs(model, X[:, 0]); lh = [f.detach() for f in lf]
    t0 = time.perf_counter()
    for s in range(10):
        dc.filter_walk(model, x[s * 500:(s + 1) * 500], a[s * 500:(s + 1) * 500 - 1])
    infer = (time.perf_counter() - t0) / 5000
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    scale = 1 if sys.platform == "darwin" else 1024
    trans = sum(int(l.W.numel()) for l in dj.layers(model))
    joint = int(np.prod([l.n_states for l in dj.layers(model)])) if arch == "readout_product" else int(dj.layers(model)[0].n_states)
    print(json.dumps(dict(config=name, seconds_per_window=float(np.median(times)), windows_timed=K,
                          peak_rss_mb=peak / scale / 2 ** 20, rss_increase_during_training_mb=(peak - rss0) / scale / 2 ** 20,
                          filter_ms_per_step=1e3 * infer, trainable_parameters=int(sum(p.numel() for p in model.parameters())),
                          transition_parameters=trans, latent_readout_dimension=joint)))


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
