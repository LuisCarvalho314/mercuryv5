"""Corrected offline protocol study, trained in JAX (CPU float64), built and evaluated with the established PyTorch code.

Stages (all under --output, default results/diagnostics/deep_cscg_offline_l23/jax):
  problems  build every problem file from the existing PyTorch constructors (same initial logits, clone allocations,
            oracle tensors, composer allocations, sensor / row-column channel streams); level 23, N = 5000, seeds 0-2.
  validate  loss and gradient at the initial parameters, JAX float64 vs the PyTorch float64 trainers run with one
            window covering the whole single segment (one arm of every kind, seed 0).
  train     1,000 full-sequence Adam iterations per problem (jax_deep_cscg.py, one single-threaded process each).
            Layer-wise: composers with a pretrained first layer start from the JAX-trained sensor experts at iteration
            1,000 (second stage of 1,000 iterations; the first layer stays frozen).

Arms
  NLL monoliths      mono_gt (40 clones), mono_matched (two-expert-product size), nll_mono_prod (four-sensor product
                     size), nll_mono_k23, nll_mono_k40 (composer stack sizes)
  readout_product    two full-observation experts, product NLL
  jepa_mono         40-clone monolith, JEPA objective 'mono' (KL over all clones)
  jepa_full_e{1,2}   two full-observation experts, unrestricted product JEPA (separable: one mono_jepa per expert)
  sensor_{s}         four single-sensor experts, own NLL (product = independent; also the layer-wise first layer)
  sensor_jepa_{s}    four single-sensor experts, JEPA (unrestricted product, separable)
  factor_{row,col}   two spatially factorised (row / column channel) experts, own NLL (product exact on the vocabulary)
  comp_{ora,pre,rnd}_k{23,40}  four experts + output CSCG, composer NLL: frozen oracle / frozen JAX-pretrained /
                     random end-to-end first layer
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_deep_cscg_convergence as rc  # noqa: E402
import run_deep_cscg_sensory_experiment as sx  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_factor as fc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_sensory as ss  # noqa: E402

SEEDS = (0, 1, 2)
ITERATIONS = 1000
CHECKPOINTS = (10, 50, 100, 250, 500, 750, 1000)
LR = 0.01
HALF_LIFE = 40.0
JAX_PY = None
MONOS = ("mono_gt", "mono_matched", "nll_mono_prod", "nll_mono_k23", "nll_mono_k40")
COMPOSERS = [f"comp_{v}_k{K}" for K in (23, 40) for v in ("ora", "pre", "rnd")]


def arms():
    return (list(MONOS) + ["readout_product", "jepa_full_e1", "jepa_full_e2", "jepa_mono"] + [f"sensor_{s}" for s in ss.SENSORS] +
            [f"sensor_jepa_{s}" for s in ss.SENSORS] + ["factor_row", "factor_col"] + COMPOSERS)


def base(seed, ctx):
    x, a = rc.stream(seed, ctx)
    return dict(a=a, learning_rate=LR, iterations=ITERATIONS, checkpoints=np.asarray(CHECKPOINTS), half_life=HALF_LIFE, seed=seed)


def mono_clones(name, ctx):
    cap = ctx["capacity"]
    if name == "mono_gt":
        return np.asarray(cap["gt_clones"])
    if name == "mono_matched":
        return np.asarray(cap["mono_matched_clones"])
    return np.asarray(ctx["monos"][name][0])


def sensory_model(name, seed, ctx, expert_logits=None):
    v, K = name.split("_")[1], int(name.split("_k")[1])
    if v == "ora":
        expert_logits = [ss.oracle_logits(T) for T in ctx["oracle"]]
    return ss.SensoryModel(ctx["vocabulary"], 4, seed, ctx["counts"], sx.composer_kwargs(K), expert_logits=expert_logits)


def problem(name, seed, ctx, out, pre_logits=None):
    x, a = rc.stream(seed, ctx)
    P = base(seed, ctx); n_obs = len(ctx["vocabulary"])
    if name in MONOS:
        clones = mono_clones(name, ctx)
        m = dc.DeepCSCG("monolithic", n_obs, 4, seed, mono_clones=clones)
        P.update(kind="mono_nll", x=x, n_sym=n_obs, W0=m.output.W.detach().numpy(), clone_obs=m.output.clone_obs.numpy(),
                 mono_clones=clones)
    elif name == "readout_product":
        m = rc.build("readout_product", seed, ctx)
        P.update(kind="product_nll", x=x, n_sym=n_obs, **{f"W0_{k}": e.W.detach().numpy() for k, e in enumerate(m.experts)},
                 **{f"clone_obs_{k}": e.clone_obs.numpy() for k, e in enumerate(m.experts)})
    elif name == "jepa_mono":
        m = rc.build("jepa_mono", seed, ctx)
        P.update(kind="mono_jepa", x=x, n_sym=n_obs, W0=m.output.W.detach().numpy(), clone_obs=m.output.clone_obs.numpy())
    elif name.startswith("jepa_full_e"):
        k = int(name[-1]) - 1
        m = rc.build("jepa_unrestricted", seed, ctx)
        e = m.experts[k]
        P.update(kind="mono_jepa", x=x, n_sym=n_obs, W0=e.W.detach().numpy(), clone_obs=e.clone_obs.numpy())
    elif name.startswith("sensor_"):
        s = name.split("_")[-1]; e = ss.SENSORS.index(s)
        maps = ss.sensor_maps(ctx["vocabulary"]); counts = ctx["counts"][e]
        W0 = dc.initial_logits([seed, e + 1], 4, int(sum(counts)))
        P.update(kind="mono_jepa" if "jepa" in name else "mono_nll", x=maps[e][x], n_sym=2, W0=W0,
                 clone_obs=np.repeat(np.arange(2), counts))
    elif name.startswith("factor_"):
        k = fc.CHANNELS.index(name.split("_")[1])
        chan = fc.channel_maps(ctx["vocabulary"])
        counts = fc.channel_clone_counts(ctx["positions"], ctx["cell_obs"], chan)[k]
        W0 = dc.initial_logits([seed, k + 1], 4, int(sum(counts)))
        P.update(kind="mono_nll", x=chan[k][x], n_sym=3, W0=W0, clone_obs=np.repeat(np.arange(3), counts))
    else:
        v = name.split("_")[1]
        m = sensory_model(name, seed, ctx, expert_logits=pre_logits if v == "pre" else None)
        comp = m.composer
        P.update(kind="composer_nll", x=x, n_obs=n_obs, n_experts=4, experts_trainable=v == "rnd", fixed_experts=False,
                 **{f"We0_{k}": e.W.detach().numpy() for k, e in enumerate(m.experts)},
                 **{f"eclass_{k}": e.clone_obs.numpy() for k, e in enumerate(m.experts)},
                 **{f"chan_{k}": e.chan_of.numpy() for k, e in enumerate(m.experts)},
                 Wc0=comp.W.detach().numpy(), theta0=comp.theta.detach().numpy(), mask_mu=comp.mask_mu.numpy(),
                 clone_proto=comp.clone_proto.numpy(), comp_obs=comp.clone_obs.numpy(), sigma2=comp.sigma2,
                 composer_clones=comp.K, prototypes=comp.P)
    d = out / "problems" / name; d.mkdir(parents=True, exist_ok=True)
    np.savez(d / f"seed={seed}.npz", **P)
    return d / f"seed={seed}.npz"


def pretrained_logits(out, seed):
    return [np.load(out / "runs" / f"sensor_{s}" / f"seed={seed}" / f"iteration={ITERATIONS}.npz")["W"] for s in ss.SENSORS]


def run_one(name, seed, out):
    d = out / "runs" / name / f"seed={seed}"
    if (d / "done.json").exists():
        return f"skip {name} seed={seed}"
    env = {**os.environ, "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false", "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1"}
    r = subprocess.run([JAX_PY, str(ROOT / "scripts" / "jax_deep_cscg.py"), "--problem", str(out / "problems" / name / f"seed={seed}.npz"),
                        "--out", str(d)], capture_output=True, text=True, env=env)
    if r.returncode:
        (out / "failures").mkdir(exist_ok=True)
        (out / "failures" / f"{name}_seed={seed}.txt").write_text(r.stdout[-3000:] + r.stderr[-6000:])
        return f"FAILED {name} seed={seed}"
    s = json.loads(r.stdout.strip().splitlines()[-1])
    return f"done {name} seed={seed}: {s['seconds_per_iteration'] * 1e3:.1f} ms/it, final NLL {s['final_nll_bits']:.4f} bits"


def train(out, ctx, names, seeds, workers):
    first = [n for n in names if not n.startswith("comp_pre")]
    later = [n for n in names if n.startswith("comp_pre")]
    if later:
        first += [f"sensor_{s}" for s in ss.SENSORS if f"sensor_{s}" not in first]
    with ThreadPoolExecutor(workers) as ex:
        for msg in ex.map(lambda t: run_one(*t, out), [(n, s) for n in first for s in seeds]):
            print(msg, flush=True)
    for n in later:
        for s in seeds:
            problem(n, s, ctx, out, pre_logits=pretrained_logits(out, s))
    with ThreadPoolExecutor(workers) as ex:
        for msg in ex.map(lambda t: run_one(*t, out), [(n, s) for n in later for s in seeds]):
            print(msg, flush=True)


def main():
    global JAX_PY
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, default=ROOT / "results/diagnostics/deep_cscg_offline_l23/jax")
    p.add_argument("--jax-python", required=True)
    p.add_argument("--stage", choices=["problems", "train"], required=True)
    p.add_argument("--arms", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    JAX_PY = args.jax_python
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    ctx = rc.context(out / "ctx")
    names = args.arms or arms()
    if args.stage == "problems":
        for n in names:
            if n.startswith("comp_pre"):
                continue                                    # built after the first layer is trained
            for s in args.seeds:
                problem(n, s, ctx, out)
        print(f"problems written: {len(list((out / 'problems').rglob('*.npz')))}")
    else:
        train(out, ctx, names, args.seeds, args.workers)


if __name__ == "__main__":
    main()
