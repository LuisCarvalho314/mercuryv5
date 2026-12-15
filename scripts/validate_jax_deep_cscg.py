"""Validate the JAX offline Deep-CSCG objectives against the PyTorch float64 trainers (seed 0, initial parameters).

PyTorch side: the established trainers run for one epoch with window = N - 1, segment_length = N (one window over the
whole single segment: the corrected offline objective) and learning rate 0, so p.grad holds the full-sequence gradient
and the history the objective value. JAX side: jax_deep_cscg.py --grad-only on the problem files of run_deep_cscg_jax.

PYTHONPATH=.:src .venv/bin/python scripts/validate_jax_deep_cscg.py --jax-python <jax venv>/bin/python
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_deep_cscg_convergence as rc  # noqa: E402
import run_deep_cscg_jax as rj  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_composer as cp  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_jepa as dj  # noqa: E402

N = rc.STEPS


def cfg_nll():
    return dc.TrainConfig(window=N - 1, segment_length=N, epochs=1, learning_rate=0.)


def cfg_jepa(objective):
    return dj.JepaConfig(objective=objective, window=N - 1, segment_length=N, epochs=1, learning_rate=0.)


def torch_case(name, seed, ctx, out):
    x, a = rc.stream(seed, ctx)
    P = np.load(out / "problems" / (name + "_e1" if name == "jepa_full" else name) / f"seed={seed}.npz")
    if name in rj.MONOS or name.startswith("sensor_") and "jepa" not in name:
        m = dc.DeepCSCG("monolithic", int(P["n_sym"]), 4, seed, mono_clones=np.bincount(P["clone_obs"]))
        with torch.no_grad():
            m.output.W.copy_(torch.as_tensor(P["W0"]))
        h = dc.train(m, P["x"], a, cfg_nll())
        return h[-1]["train_loss"], {"W": m.output.W.grad.numpy()}
    if name == "readout_product":
        m = rc.build("readout_product", seed, ctx)
        h = dc.train(m, x, a, cfg_nll())
        return h[-1]["train_loss"], {f"Ws_{k}": e.W.grad.numpy() for k, e in enumerate(m.experts)}
    if name == "jepa_mono":
        m = rc.build("jepa_mono", seed, ctx)
        h, _ = dj.train_jepa(m, x, a, cfg_jepa("mono"))
        return h[-1]["train_loss"], {"W": m.output.W.grad.numpy()}
    if name == "jepa_full":                       # the two-expert unrestricted objective, on the PyTorch product model
        m = rc.build("jepa_unrestricted", seed, ctx)
        h, _ = dj.train_jepa(m, x, a, cfg_jepa("unrestricted"))
        return h[-1]["train_loss"], {f"e{k + 1}": e.W.grad.numpy() for k, e in enumerate(m.experts)}
    m = rj.sensory_model(name, seed, ctx)
    if not name.startswith("comp_rnd"):
        m.set_frozen(True)
    h, _ = cp.train_composer(m, x, a, cfg_jepa("unrestricted"), objective="nll")
    g = {"Wc": m.composer.W.grad.numpy(), "theta": m.composer.theta.grad.numpy()}
    if name.startswith("comp_rnd"):
        g.update({f"experts_{k}": e.W.grad.numpy() for k, e in enumerate(m.experts)})
    return h[-1]["train_loss"], g


def jax_case(name, seed, out, jax_py):
    d = out / "validation" / name
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    subprocess.run([jax_py, str(ROOT / "scripts/jax_deep_cscg.py"), "--problem", str(out / "problems" / name / f"seed={seed}.npz"),
                    "--out", str(d), "--grad-only"], check=True, capture_output=True, env=env)
    R = np.load(d / "grad_at_init.npz")
    return float(R["loss"]), {k: R[k] for k in R.files if k != "loss"}


def compare(tl, tg, jl, jg):
    names = sorted(tg)
    a = np.concatenate([np.asarray(tg[k]).ravel() for k in names]); b = np.concatenate([np.asarray(jg[k]).ravel() for k in names])
    return dict(loss_torch=tl, loss_jax=jl, loss_rel_err=abs(tl - jl) / abs(tl),
                grad_rel_err=float(np.linalg.norm(a - b) / np.linalg.norm(a)), grad_cosine=float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)),
                grad_max_abs_err=float(np.abs(a - b).max()), parameters=names, finite=bool(np.isfinite(b).all()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=ROOT / "results/diagnostics/deep_cscg_offline_l23/jax")
    p.add_argument("--jax-python", required=True)
    p.add_argument("--cases", nargs="+", default=["mono_gt", "readout_product", "jepa_full", "sensor_east", "comp_ora_k40", "comp_rnd_k23"])
    args = p.parse_args()
    out = args.output.resolve(); torch.set_num_threads(1)
    ctx = rc.context(out / "ctx")
    res = {}
    for name in args.cases:
        tl, tg = torch_case(name, 0, ctx, out)
        if name == "jepa_full":
            l1, g1 = jax_case("jepa_full_e1", 0, out, args.jax_python); l2, g2 = jax_case("jepa_full_e2", 0, out, args.jax_python)
            jl, jg = l1 + l2, {"e1": g1["W"], "e2": g2["W"]}
        else:
            jl, jg = jax_case(name, 0, out, args.jax_python)
        res[name] = compare(tl, tg, jl, jg)
        r = res[name]
        print(f"{name:16s} loss torch {tl:.10f} jax {jl:.10f} rel {r['loss_rel_err']:.1e} | grad rel {r['grad_rel_err']:.1e} "
              f"cos {r['grad_cosine']:.12f}", flush=True)
    (out / "validation.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
