"""Evaluation of the transverse-intervention arms (scripts/jax_transverse_intervention.py).

Stage `ckpt`  every checkpoint of every arm and seed: observation NLL, canonical / soft / held-out physical TV
              (jax_landscape_projection.Proj.evaluate, alignments recomputed at W), intrinsic latent consistency
              C = KL(q_theta || alpha_theta) (self-smoothed), NLL-descent productivity cos(-grad NLL, -grad softTV), and
              coordinates / off-plane distance in the fixed global joint-PCA plane (no refit).
              Seeds 1-2 nll / full arms are the existing mechanism runs (seed 0 reproduces them bitwise).
Stage `fd`    matched finite perturbations at NLL-arm checkpoints (seed 0): TV slope along the NLL descent direction,
              -grad TV . n_hat, at W, at W + eps * unit(l_perp) and at W + eps * r for random unit r orthogonal to n
              (same eps). l from the NLL run's diagnostic EMA teacher. Tests whether moving along l_perp makes NLL
              descent more physically productive (a finite-difference H l_perp effect), against matched random moves.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax_hessian as jh  # noqa: E402
import jax_landscape as jl  # noqa: E402
import jax_landscape_geometry as jg  # noqa: E402
import jax_landscape_projection as lp_  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/diagnostics/transverse_intervention_l23"
ARMS = ("nll", "full", "perp", "par", "perp2nll", "rand", "rand2nll", "iperp", "ipar", "lat")


def run_dir(arm, seed):
    if seed != 0 and arm in ("nll", "full"):
        return jl.MECH / "runs" / {"nll": "nll", "full": "jepa"}[arm] / f"seed={seed}"
    return OUT / "runs" / arm / f"seed={seed}"


def its_of(d):
    return sorted(int(p.stem.split("=")[1]) for p in d.glob("iteration=*.npz"))


def stage_ckpt(args):
    jax = jl.jd.setup(); import jax.numpy as jnp
    Pj = lp_.Proj(); Q = jg.Qmat(); G = dict(np.load(jl.LAND / "perturbation/global/global.npz")); B, mu = G["basis"], G["mu"]
    res = json.loads((OUT / "eval.json").read_text()) if (OUT / "eval.json").exists() else {}
    t0 = time.perf_counter()
    for seed in args.seeds:
        P = dict(np.load(jl.MECH / "problems" / f"nll_seed={seed}.npz")); nll, latent, smooth = jh.objectives(P)
        sc = jax.jit(lambda W: (lambda lT: (nll(lT), latent(lT, jax.lax.stop_gradient(smooth(lT)[1]))))(jax.nn.log_softmax(W, -1)))
        gnll = jax.jit(jax.grad(lambda W: nll(jax.nn.log_softmax(W, -1))))
        for arm in ARMS:
            d = run_dir(arm, seed); key = f"{arm}|{seed}"
            if not (d / "done.json").exists() or (key in res and not args.force):
                continue
            rows = []
            for it in its_of(d):
                W = np.load(d / f"iteration={it}.npz")["W"]; Wj = jnp.asarray(W)
                ev_ = Pj.evaluate(Wj); o, c = sc(Wj)
                gt = np.asarray(Pj.soft_full_vg(Wj)[1]).ravel(); gn = np.asarray(gnll(Wj)).ravel()
                z = W.ravel() @ Q - mu; xy = B @ z
                rows.append(dict(iteration=it, nll=float(o), self_kl=float(c), soft_tv=ev_["soft_tv"], canonical_tv=ev_["canonical_tv"],
                                 heldout_tv=ev_["heldout_tv"], nll_tv_cos=float(gn @ gt / (np.linalg.norm(gn) * np.linalg.norm(gt))),
                                 xy=xy.tolist(), off=float(np.linalg.norm(z - B.T @ xy))))
            res[key] = rows; (OUT / "eval.json").write_text(json.dumps(res))
            r = rows[-1]; print(key, len(rows), f"nll {r['nll']:.4f} soft {r['soft_tv']:.3f} canon {r['canonical_tv']:.3f} C {r['self_kl']:.3f}", f"{time.perf_counter() - t0:.0f}s", flush=True)


def stage_fd(args):
    jax = jl.jd.setup(); import jax.numpy as jnp
    Pj = lp_.Proj(); P = dict(np.load(jl.MECH / "problems" / "nll_seed=0.npz")); nll, latent, smooth = jh.objectives(P)
    gn_f = jax.jit(jax.grad(lambda W: nll(jax.nn.log_softmax(W, -1))))
    gl_f = jax.jit(jax.grad(lambda W, lq: latent(jax.nn.log_softmax(W, -1), lq)))
    gt_f = lambda W: np.asarray(Pj.soft_full_vg(jnp.asarray(W))[1]).ravel()                       # noqa: E731
    un = lambda v: v / np.linalg.norm(v)                                                           # noqa: E731

    def slope(W):                                                                                  # -grad TV . n_hat (TV decrease rate along NLL descent)
        gn = np.asarray(gn_f(jnp.asarray(W))).ravel(); return float(gt_f(W) @ un(gn))
    rng = np.random.default_rng(0); res = {}
    for it in args.its:
        C = np.load(OUT / "runs/nll/seed=0" / f"iteration={it}.npz"); W = C["W"]
        lq = smooth(jnp.log(jnp.asarray(C["teacher"])))[1]
        gn = np.asarray(gn_f(jnp.asarray(W))).ravel(); gl = np.asarray(gl_f(jnp.asarray(W), lq)).ravel()
        n = -gn; l = -gl; lperp = l - (l @ n / (n @ n)) * n                               # gradients are row-centred already
        row = dict(base=slope(W))
        rs = []
        for _ in range(args.n_random):
            r = rng.standard_normal(n.size); r = r.reshape(4, 40, 40); r -= r.mean(-1, keepdims=True); r = r.ravel()
            r -= (r @ n / (n @ n)) * n; rs.append(un(r))
        for eps in args.eps:
            row[f"lperp|{eps}"] = slope(W + eps * un(lperp).reshape(W.shape))
            row[f"rand|{eps}"] = [slope(W + eps * r.reshape(W.shape)) for r in rs]
            row[f"neg_lperp|{eps}"] = slope(W - eps * un(lperp).reshape(W.shape))
        res[it] = row; print(it, json.dumps({k: (np.round(v, 5).tolist() if isinstance(v, list) else round(v, 5)) for k, v in row.items()}), flush=True)
    (OUT / "fd.json").write_text(json.dumps(res, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["ckpt", "fd"], required=True)
    p.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    p.add_argument("--force", action="store_true")
    p.add_argument("--its", type=int, nargs="*", default=[150, 250, 500, 750, 1000])
    p.add_argument("--eps", type=float, nargs="*", default=[1., 3.])
    p.add_argument("--n-random", type=int, default=6)
    a = p.parse_args(); {"ckpt": stage_ckpt, "fd": stage_fd}[a.stage](a)


if __name__ == "__main__":
    main()
