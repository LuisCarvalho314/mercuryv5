"""Backend benchmark for the offline full-sequence grad-CSCG objective (monolithic GT-sized CSCG, level 23, seed 0).

Backends: PyTorch CPU float64 (reference), PyTorch CPU float32, PyTorch MPS float32, JAX CPU float64, JAX CPU float32
(JAX: dense recursion = the PyTorch computation; block = the cscg_toolkit block-sparse primitive). Identical
initial logits (the established initial_logits(seed) of DeepCSCG('monolithic')), the same N = 5000 trajectory and
the same objective; one Adam step per iteration (Keras defaults, lr 0.01).

Each backend runs in a fresh process (peak memory = that process's maximum RSS). Timings: forward (loss with graph),
backward, Adam step, and complete iterations, after warm-up; MPS synchronised before every clock read; JAX timed
with block_until_ready and its compilation reported separately. Gradients of every backend are evaluated at the SAME
parameters (the PyTorch float64 trajectory at iterations 0, 10, 50, 100) to separate gradient error from trajectory
divergence. Physical TV of every backend's own trajectory is computed with the established dynamics evaluator.

PYTHONPATH=.:src .venv/bin/python scripts/benchmark_offline_backends.py --output results/diagnostics/deep_cscg_offline_l23/backend_benchmark \
    --jax-python /path/to/jax/venv/bin/python [--iterations 100]
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_deep_cscg_convergence as rc  # noqa: E402
import run_deep_cscg_experiment as runner  # noqa: E402
import run_deep_cscg_offline as ro  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402

ARM, SEED = "mono_gt", 0          # ARM overridden by --arm (mono_gt | readout_product)
TORCH = {"torch_cpu_float64": ("cpu", torch.float64), "torch_cpu_float32": ("cpu", torch.float32),
         "torch_mps_float32": ("mps", torch.float32)}
JAX = {"jax_cpu_float64_dense": ("float64", "dense"), "jax_cpu_float32_dense": ("float32", "dense"),
       "jax_cpu_float64_block": ("float64", "block"), "jax_cpu_float32_block": ("float32", "block")}


def sync(dev):
    if dev == "mps":
        torch.mps.synchronize()


def loss_of(model, X, A):
    """Exactly the computation of deep_cscg.train with one window covering the whole single segment."""
    state = model.init_state(X[:, 0])
    nll = 0.
    for t in range(X.shape[1] - 1):
        state, out = model.step(state, A[:, t], X[:, t + 1], X[:, t])
        nll = nll - out.log_p.sum()
    return nll / ((X.shape[1] - 1) * X.shape[0])


def layers(m):
    return [m.output] if m.output is not None else list(m.experts)


def get_flat(m):
    return torch.nn.utils.parameters_to_vector(m.parameters()).detach().cpu().double().numpy().copy()


def set_flat(m, v):
    with torch.no_grad():
        torch.nn.utils.vector_to_parameters(torch.as_tensor(v).to(next(m.parameters())), m.parameters())


def problem(out):
    """Problem file read by jax_cscg_offline.py: parameters in model.parameters() order (flat vectors everywhere)."""
    ctx = rc.context(out / "ctx")
    x, a = rc.stream(SEED, ctx)
    m = rc.build(ARM, SEED, ctx)
    ls = layers(m)
    assert [p.data_ptr() for p in m.parameters()] == [l.W.data_ptr() for l in ls]
    np.savez(out / "problem.npz", arm="monolithic" if m.arm == "monolithic" else m.arm, n_layers=len(ls), n_obs=m.n_obs,
             **{f"W0_{k}": l.W.detach().numpy() for k, l in enumerate(ls)},
             **{f"clone_obs_{k}": l.clone_obs.numpy() for k, l in enumerate(ls)}, x=x, a=a, learning_rate=ro.LEARNING_RATE)
    return ctx


def torch_backend(name, out, iterations, record):
    dev, dt = TORCH[name]
    torch.set_num_threads(1)
    P = np.load(out / "problem.npz")
    ctx = rc.context(out / "ctx")
    model = rc.build(ARM, SEED, ctx)
    assert all(np.array_equal(l.W.detach().numpy(), P[f"W0_{k}"]) for k, l in enumerate(layers(model)))
    model = model.to(dtype=dt).to(device=dev)
    X = torch.as_tensor(P["x"])[None].to(dev); A = torch.as_tensor(P["a"])[None].to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=ro.LEARNING_RATE, betas=(0.9, 0.999), eps=1e-7)

    # warm-up (excluded): two forward/backward passes on a throwaway copy of the optimiser-free graph
    for _ in range(2):
        opt.zero_grad(); loss_of(model, X, A).backward(); sync(dev)
    opt.zero_grad()

    W_rec, losses, t_f, t_b, t_s, t_it, unstable = {0: get_flat(model)}, [], [], [], [], [], None
    mps_peak = 0
    for it in range(1, iterations + 1):
        sync(dev); t0 = time.perf_counter()
        opt.zero_grad()
        loss = loss_of(model, X, A)
        sync(dev); t1 = time.perf_counter()
        loss.backward()
        sync(dev); t2 = time.perf_counter()
        finite = bool(torch.isfinite(loss)) and all(bool(torch.all(torch.isfinite(p.grad))) for p in model.parameters())
        sync(dev); t3 = time.perf_counter()
        opt.step()
        sync(dev); t4 = time.perf_counter()
        losses.append(float(loss)); t_f.append(t1 - t0); t_b.append(t2 - t1); t_s.append(t4 - t3); t_it.append(t4 - t0)
        if not finite and unstable is None:
            unstable = it
        if it in record:
            W_rec[it] = get_flat(model)
        if dev == "mps":
            mps_peak = max(mps_peak, torch.mps.driver_allocated_memory())

    # gradients at the reference (PyTorch float64) parameters
    grads = {}
    ref = out / "reference_points.npz"
    if name == "torch_cpu_float64" and not ref.exists():          # the reference defines the common points itself
        np.savez(ref, **{f"it{E}": W for E, W in W_rec.items()})
    if ref.exists():
        G = np.load(ref)
        for k in G.files:
            set_flat(model, G[k])
            model.zero_grad(set_to_none=True)
            l = loss_of(model, X, A); l.backward(); sync(dev)
            grads[k] = torch.cat([p.grad.detach().cpu().double().ravel() for p in model.parameters()]).numpy()
            grads[f"{k}_loss"] = np.asarray(float(l))
    s = lambda v: float(np.mean(v[1:]))  # noqa: E731  (first trajectory iteration excluded)
    summary = dict(backend=name, torch=torch.__version__, device=dev, dtype=str(dt), states=[int(l.n_states) for l in layers(model)], arm=ARM,
                   transitions=int(X.shape[1] - 1), compile_seconds=None,
                   forward_seconds=s(t_f), backward_seconds=s(t_b), adam_seconds=s(t_s),
                   forward_backward_seconds=s(t_f) + s(t_b), iteration_seconds_mean=s(t_it),
                   iteration_seconds_median=float(np.median(t_it[1:])), iteration_seconds_first=t_it[0],
                   iterations_per_second=1 / s(t_it), transitions_per_second=(X.shape[1] - 1) / s(t_it),
                   adam_steps=iterations, first_nonfinite_iteration=unstable,
                   peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20,
                   mps_driver_peak_mb=mps_peak / 2 ** 20 if dev == "mps" else None)
    np.savez(out / f"{name}.npz", losses=np.asarray(losses), times=np.asarray(t_it),
             **{f"W_{k}": v for k, v in W_rec.items()}, **{f"grad_{k}": v for k, v in grads.items()})
    (out / f"{name}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


def trainer_identity(out, iterations):
    """The benchmark loop is the production trainer: dc.train (window N-1, one segment) gives bit-identical weights."""
    torch.set_num_threads(1)
    ctx = rc.context(out / "ctx")
    m = rc.build(ARM, SEED, ctx)
    x, a = rc.stream(SEED, ctx)
    h = dc.train(m, x, a, ro.offline_config("nll", epochs=iterations))
    ref = np.load(out / "torch_cpu_float64.npz")
    same = bool(np.array_equal(get_flat(m), ref[f"W_{iterations}"]))
    losses_same = bool(np.array_equal([r["train_loss"] for r in h], ref["losses"]))
    res = dict(iterations=iterations, adam_steps=h[-1]["adam_steps"], weights_identical=same, losses_identical=losses_same)
    (out / "trainer_identity.json").write_text(json.dumps(res, indent=2)); print(res, flush=True)


def tv_snapshots(out, names, record):
    """Snapshot every backend's W at each recorded iteration (CPU float64) for the established evaluator."""
    ctx = rc.context(out / "ctx")
    walks, gt, protocol = ctx["roots"]["test"]
    for name in names:
        R = np.load(out / f"{name}.npz")
        losses = R["losses"]
        for E in record:
            if f"W_{E}" not in R.files:
                continue
            m = rc.build(ARM, SEED, ctx)
            set_flat(m, R[f"W_{E}"])
            root = out / "eval" / name / "test" / "nll" / f"epoch={E}"
            ro.manifest(root, "nll", E, name)
            case = root / f"level={rc.LEVEL}" / f"seed={SEED}" / f"steps={rc.STEPS}" / ARM
            if (case / "row.json").exists():
                continue
            hist = [dict(epoch=E, adam_steps=E, train_seconds=0., train_loss=float(losses[E - 1]) if E else None)]
            rc.snapshot_dc(m, ARM, SEED, E, hist, case, walks, gt, protocol, ctx)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jax-python", required=True)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--stage", choices=["all", "torch-one", "identity", "snapshots"], default="all")
    p.add_argument("--backend")
    p.add_argument("--arm", default="mono_gt", choices=["mono_gt", "readout_product"])
    p.add_argument("--torch-backends", nargs="*", default=["torch_cpu_float32", "torch_mps_float32"],
                   help="PyTorch backends besides the float64 reference")
    args = p.parse_args()
    global ARM
    ARM = args.arm
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    record = sorted({0, 10, 50, 100, 250, 500, 750, 1000} & set(range(args.iterations + 1)))
    if args.stage == "torch-one":
        return torch_backend(args.backend, out, args.iterations, record)
    if args.stage == "identity":
        return trainer_identity(out, args.iterations)
    if args.stage == "snapshots":
        return tv_snapshots(out, [n for n in list(TORCH) + list(JAX) if (out / f"{n}.npz").exists()], record)

    problem(out)
    me = [sys.executable, "-W", "ignore", __file__, "--output", str(out), "--jax-python", args.jax_python,
          "--iterations", str(args.iterations), "--arm", ARM]
    # 1. reference trajectory first (its parameters are the common gradient points)
    (out / "reference_points.npz").unlink(missing_ok=True)
    subprocess.run(me + ["--stage", "torch-one", "--backend", "torch_cpu_float64"], check=True)
    for name in args.torch_backends:
        subprocess.run(me + ["--stage", "torch-one", "--backend", name], check=True)
    for name, (dt, variant) in JAX.items():
        subprocess.run([args.jax_python, str(ROOT / "scripts" / "jax_cscg_offline.py"), "--problem", str(out / "problem.npz"),
                        "--dtype", dt, "--variant", variant, "--iterations", str(args.iterations),
                        "--record", *map(str, record), "--gradient-points", str(out / "reference_points.npz"),
                        "--out", str(out / f"{name}.npz")], check=True, env={**os.environ, "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false"})   # one thread, as torch
    subprocess.run(me + ["--stage", "identity"], check=True)
    subprocess.run(me + ["--stage", "snapshots"], check=True)


if __name__ == "__main__":
    main()
