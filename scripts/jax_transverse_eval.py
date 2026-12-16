"""Evaluation of the transverse-intervention arms (scripts/jax_transverse_intervention.py).

Stage `ckpt`  every checkpoint of every arm and seed: observation NLL, canonical / soft / held-out physical TV
              (jax_landscape_projection.Proj.evaluate, alignments recomputed at W), intrinsic latent consistency
              C = KL(q_theta || alpha_theta) (self-smoothed), NLL-descent productivity cos(-grad NLL, -grad softTV), and
              coordinates / off-plane distance in the fixed global joint-PCA plane (no refit).
              Seeds 1-2 nll / full arms are the existing mechanism runs (seed 0 reproduces them bitwise).
Stage `rates` symmetric arms (seed 0), selected checkpoints, frozen checkpoint teacher: theoretical first-order rates of
              d = n_perp + l_perp, dL_N = -|n|^2 sin^2 phi and dL_L = -|l|^2 sin^2 phi, vs exact central finite differences
              of both losses along d; then the realised Adam step u (checkpoint optimiser state applied to the arm's
              gradient): first-order g.u, exact change with the teacher frozen, and the latent change after the EMA
              teacher update (what training experiences).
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
ARMS = ("nll", "full", "perp", "par", "perp2nll", "rand", "rand2nll", "iperp", "ipar", "lat", "sym", "symc", "ofull", "operp", "oiperp", "osym", "olat",
        "ema000", "ema010", "ema025", "ema050", "ema090", "hl010", "hl020", "hl030", "hl080", "hl160")      # EMA-coefficient sweep (scripts/jax_ema_sweep.py link)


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
        for arm in (args.arms or ARMS):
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


def stage_rates(args):
    jax = jl.jd.setup(); import jax.numpy as jnp
    import jax_landscape_evolution as ev
    P = dict(np.load(jl.MECH / "problems" / "jepa_seed=0.npz")); _, _, loss_j, _, _, tau, _ = jl.jd.make_step(P)

    def LL(W, T):
        v, aux = loss_j({"W": jnp.asarray(W)}, jnp.log(jnp.asarray(T))); return float(aux["nll"]), float(v - aux["nll"])
    gfun = jax.jit(jax.jacrev(lambda W, T: (lambda v, aux: jnp.stack([aux["nll"], v - aux["nll"]]))(*loss_j({"W": W}, jnp.log(T)))))
    res = {}
    for arm in ("sym", "symc"):
        rows = []
        for it in args.its:
            C = dict(np.load(OUT / "runs" / arm / "seed=0" / f"iteration={it}.npz")); W, T = C["W"], C["teacher"]
            J = np.asarray(gfun(jnp.asarray(W), jnp.asarray(T))); gn, gl = J[0], J[1]
            n, l = -gn.ravel(), -gl.ravel(); nn, ll = n @ n, l @ l; cos = n @ l / np.sqrt(nn * ll)
            nperp = n - (n @ l / ll) * l if ll > 1e-30 else n; lperp = l - (l @ n / nn) * n if nn > 1e-30 else l
            conflict = n @ l < 0; d = nperp + lperp if (arm == "sym" or conflict) else n + l
            sin2 = 1 - cos ** 2
            th = dict(dLN=-nn * sin2, dLL=-ll * sin2) if (arm == "sym" or conflict) else dict(dLN=-(nn + n @ l), dLL=-(ll + n @ l))
            eps = 1e-3 / np.linalg.norm(d); Dp, Dm = (W + eps * d.reshape(W.shape)), (W - eps * d.reshape(W.shape))
            (np_, lp_), (nm_, lm_) = LL(Dp, T), LL(Dm, T)
            fd = dict(dLN=(np_ - nm_) / (2 * eps), dLL=(lp_ - lm_) / (2 * eps))
            u = ev.jh.adam_update(C, -d.reshape(W.shape)).ravel()                      # the step training applies (descent)
            N0, L0 = LL(W, T); N1, L1 = LL(W + u.reshape(W.shape), T)
            T1 = tau * T + (1 - tau) * np.asarray(jax.nn.softmax(jnp.asarray(W + u.reshape(W.shape)), -1)); _, L1e = LL(W + u.reshape(W.shape), T1)
            rows.append(dict(iteration=it, conflict=bool(conflict), cos_nl=float(cos), theory=th, fd=fd,
                             adam=dict(cos_u_d=float(u @ d / (np.linalg.norm(u) * np.linalg.norm(d))), first_order_dLN=float(gn.ravel() @ u), first_order_dLL=float(gl.ravel() @ u),
                                       exact_dLN_frozen=N1 - N0, exact_dLL_frozen=L1 - L0, exact_dLL_ema_teacher=L1e - L0)))
            r = rows[-1]; print(arm, it, "conflict" if conflict else "aligned", f"cos {cos:+.3f} | theory dLN {th['dLN']:.3e} fd {fd['dLN']:.3e} | theory dLL {th['dLL']:.3e} fd {fd['dLL']:.3e} |"
                                  f" Adam: dLN {r['adam']['exact_dLN_frozen']:+.2e} (1st {r['adam']['first_order_dLN']:+.2e}) dLL frozen {r['adam']['exact_dLL_frozen']:+.2e} ema {r['adam']['exact_dLL_ema_teacher']:+.2e} cos(u,d) {r['adam']['cos_u_d']:.2f}", flush=True)
        res[arm] = rows
    (OUT / "rates.json").write_text(json.dumps(res, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["ckpt", "fd", "rates"], required=True)
    p.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    p.add_argument("--force", action="store_true"); p.add_argument("--arms", nargs="*")
    p.add_argument("--its", type=int, nargs="*", default=[150, 250, 500, 750, 1000])
    p.add_argument("--eps", type=float, nargs="*", default=[1., 3.])
    p.add_argument("--n-random", type=int, default=6)
    a = p.parse_args(); {"ckpt": stage_ckpt, "fd": stage_fd, "rates": stage_rates}[a.stage](a)


if __name__ == "__main__":
    main()
