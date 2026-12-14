"""Phase 13 computational cost: one fresh process per configuration (peak RSS is per process).

Level 23 shapes (N = 5000 -> 10 segments of 500), window 40. Each configuration times `--windows` training windows
after one warm-up (median seconds per window), then causal inference over 10 x 500 steps. Configurations:
  expert pretraining   one sensory expert (2-symbol grad-CSCG) on its own next-sensor NLL; x4 for the first layer
  product              inference only: four experts filtered + factorised product readout (no 1,600-state operator)
  composer K, frozen / random E2E / observation-only   four experts + output CSCG, composer NLL
  monoliths            the Phase 13 monolith controls
Two-expert (Phase 12) costs are read from that study's benchmark.json by the report.

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_sensory_benchmark.py \
    --output results/diagnostics/deep_cscg_sensory_l23_v1/benchmark.json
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
CONFIGS = ["expert pretraining (one sensor)", "product (inference)"] + [
    f"composer {kind} K={k}" for k in (23, 40) for kind in ("frozen", "random E2E", "observation-only")] + [
    "mono nll_mono_prod", "mono nll_mono_k23", "mono nll_mono_k40"]


def child(name, windows):
    sys.path.insert(0, str(ROOT / "scripts"))
    import numpy as np
    import torch
    import run_deep_cscg_experiment as runner
    import run_deep_cscg_sensory_experiment as sx
    from mercury_runs.algorithms.cscg import deep_cscg as dc
    from mercury_runs.algorithms.cscg import deep_cscg_composer as cp
    from mercury_runs.algorithms.cscg import deep_cscg_sensory as ss
    from mercury_runs.algorithms.cscg.prepare import to_indices
    torch.set_num_threads(1)
    positions, raw = runner.cell_observations(23); cell_obs, vocabulary = to_indices(raw)
    maps = ss.sensor_maps(vocabulary); counts = ss.sensor_clone_counts(positions, cell_obs, maps)
    capacity = dc.capacity_table(cell_obs, positions, len(vocabulary), 4)
    x, a, _ = runner.training_stream(23, 0, 0.8, 20000, vocabulary); x, a = x[:5000], a[:4999]
    spans = dc.segments(5000, 500)
    X = torch.as_tensor(np.stack([x[s:e] for s, e in spans])); A = torch.as_tensor(np.stack([a[s:e - 1] for s, e in spans]))
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    times, infer, info = [], None, {}
    if name == "product (inference)":
        m = ss.SensoryModel(vocabulary, 4, 0, counts)
        t0 = time.perf_counter()
        for s in range(10):
            m.expert_filter(x[s * 500:(s + 1) * 500], a[s * 500:(s + 1) * 500 - 1])
        infer = (time.perf_counter() - t0) / 5000
        pc = m.parameter_counts(); info = dict(total=pc["total"], trainable=0, transition=pc["transition"], top_states=1600)
    else:
        if name.startswith("expert"):
            model = dc.DeepCSCG("monolithic", 2, 4, 0, mono_clones=counts[2])                 # east (largest, 8 clones)
            Xm = torch.as_tensor(maps[2])[X]
            data = (Xm, A)
        elif name.startswith("mono"):
            clones = sx.monolith_controls(vocabulary, counts, capacity)[name.split()[1]][0]
            model = dc.DeepCSCG("monolithic", len(vocabulary), 4, 0, mono_clones=clones); data = (X, A)
        else:
            K = int(name.split("K=")[1]); kind = name[len("composer "):].split(" K=")[0]
            model = ss.SensoryModel(vocabulary, 4, 0, counts, sx.composer_kwargs(K), fixed_experts=kind == "observation-only")
            if kind == "frozen":
                model.set_frozen(True)
            data = (X, A)
        composer = isinstance(model, ss.SensoryModel)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=0.01)
        Xd, Ad = data

        def fresh():
            if composer:
                lf = model.init_expert_beliefs(Xd[:, 0])
                if model.fixed_experts:
                    lf = [cp.observation_only(l, Xd[:, 0]) for l in model.experts]
                return lf, model.composer.init(*lf, Xd[:, 0], model.composer.params())
            return model.init_state(Xd[:, 0]), None
        state = fresh()
        for k in range(windows + 1):
            w0 = (k * 40) % 480
            t0 = time.perf_counter(); opt.zero_grad()
            if composer:
                loss, _, lf, lc, _ = cp.nll_window_loss(model, state[0], state[1], Xd, Ad, w0, w0 + 40)
                loss.backward(); opt.step(); state = ([f.detach() for f in lf], lc.detach())
            else:
                st, nll = state[0], 0.
                for t in range(w0, w0 + 40):
                    st, out = model.step(st, Ad[:, t], Xd[:, t + 1], Xd[:, t]); nll = nll - out.log_p.sum()
                (nll / (40 * Xd.shape[0])).backward(); opt.step(); state = (model.detach(st), None)
            if k:
                times.append(time.perf_counter() - t0)
            if w0 + 40 >= 480:
                state = fresh()
        t0 = time.perf_counter()
        xs_all = Xd[:, :].reshape(-1).numpy() if not composer else x
        for s in range(10):
            xs, as_ = xs_all[s * 500:(s + 1) * 500], a[s * 500:(s + 1) * 500 - 1]
            cp.composer_walk(model, xs, as_) if composer else dc.filter_walk(model, xs, as_)
        infer = (time.perf_counter() - t0) / 5000
        if composer:
            pc = model.parameter_counts()
            info = dict(total=pc["total"], trainable=pc["trainable"], transition=pc["transition"], top_states=int(model.composer.K))
        else:
            n = int(sum(p.numel() for p in model.parameters()))
            info = dict(total=n, trainable=n, transition=n, top_states=int(model.output.n_states))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    scale = 1 if sys.platform == "darwin" else 1024
    print(json.dumps(dict(config=name, seconds_per_window=float(np.median(times)) if times else None, windows_timed=len(times),
                          peak_rss_mb=peak / scale / 2 ** 20, rss_increase_mb=(peak - rss0) / scale / 2 ** 20,
                          inference_ms_per_step=1e3 * infer, **info)))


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
