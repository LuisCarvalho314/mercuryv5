"""Causal intervention: is the transverse latent gradient responsible for JEPA-CSCG's physical advantage?

Arms (identical problem, initialisation, sequence, lr 0.01, Adam b1 0.9 b2 0.999 eps 1e-7, half-life 40, 5000 its):
  nll        g = g_n                                (exact jd.make_step update of the NLL problem)
  full       g = g_n + g_l                          (exact jd.make_step update of the JEPA problem)
  perp       g = g_n + g_l_perp
  par        g = g_n + g_l_par
  perp2nll   perp until --switch, then NLL (Adam state and teacher carried over)     [pulse test]
  rand       g = g_n + |g_l_perp| * unit(R projected orthogonal to g_n), R one fixed random row-centred direction
             [magnitude-matched orthogonal control]; rand2nll: rand until --switch, then NLL
  iperp      g = g_l + g_n_perp   inverse transverse: full latent gradient + NLL component orthogonal to it
  ipar       g = g_l + g_n_par    inverse parallel (g_n_par = (g_n.g_l / |g_l|^2) g_l, 0 if |g_l|^2 < 1e-30)
  lat        g = g_l              conditional latent only (EMA teacher unchanged)
  sym        g = g_n_perp(l) + g_l_perp(n)    symmetric transverse: each gradient projected orthogonal to the OTHER original one
  symc       g = g_n + g_l if g_n.g_l >= 0, else sym   conflict-only symmetric transverse
with g_n = grad L_NLL, g_l = grad L_latent (teacher posterior stop-gradient, EMA teacher of the arm's own student),
g_l_par = (g_l.g_n / |g_n|^2) g_n (0 if |g_n|^2 < 1e-30), g_l_perp = g_l - g_l_par, recomputed every step BEFORE Adam.
Gauge: log_softmax gradients are row-centred, so the Euclidean inner product of W-gradients equals the inner product
in gauge-reduced coordinates exactly (Q orthonormal); the decomposition is done in W directly.
g_n and the JEPA gradient come from ONE reverse-mode Jacobian of (L_JEPA, L_NLL) of the same forward pass.
Every step: nll, latent, c = g_l.g_n/|g_n|^2, |g_n|, |g_l_par|, |g_l_perp|, |g applied|, |Adam update| (pre-update state).
Checkpoints (W, teacher, Adam state) on the mechanism schedule, so arms are comparable with the existing runs.
--teacher oracle: the teacher is the FIXED oracle T_oracle (scripts/jax_oracle_teacher.py: exact ground-truth transitions,
fixed within-symbol clone correspondence) instead of the EMA of the student; no teacher update. `full` then applies
g_n + g_l through the same projected-update path (identical Adam step to jd.make_step with that teacher).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax_deep_cscg as jd  # noqa: E402
import jax_jepa_mechanism as jm  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--problems", required=True, help="dir with nll_seed=S.npz / jepa_seed=S.npz")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arm", required=True, choices=["nll", "full", "perp", "par", "perp2nll", "rand", "rand2nll", "iperp", "ipar", "lat", "sym", "symc"])
    p.add_argument("--switch", type=int, default=500)
    p.add_argument("--out", required=True)
    p.add_argument("--iterations", type=int, default=5000)
    p.add_argument("--teacher", choices=["ema", "oracle"], default="ema")
    a = p.parse_args()
    jax = jd.setup(); import jax.numpy as jnp
    Pj = dict(np.load(Path(a.problems) / f"jepa_seed={a.seed}.npz")); Pn = dict(np.load(Path(a.problems) / f"nll_seed={a.seed}.npz"))
    params, opt, loss_j, upd_j, _, tau, _ = jd.make_step(Pj)
    _, _, _, upd_n, _, _, _ = jd.make_step(Pn)
    state = opt.init(params); teacher = jax.nn.softmax(params["W"], -1)
    fixed = a.teacher == "oracle"
    if fixed:
        import jax_oracle_teacher as jo
        teacher = jnp.exp(jnp.asarray(jo.oracle_logT(Pj["clone_obs"])))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    def grads(W, teacher):
        def two(W_):
            v, aux = loss_j({"W": W_}, jnp.log(teacher)); return jnp.stack([v, aux["nll"]])
        vals, vjp = jax.vjp(two, W)
        gt = vjp(jnp.array([1., 0.]))[0]; gn = vjp(jnp.array([0., 1.]))[0]
        gl = gt - gn; nn = jnp.sum(gn * gn); dot = jnp.sum(gl * gn)
        c = jnp.where(nn > 1e-30, dot / jnp.maximum(nn, 1e-30), 0.)
        gpar = c * gn; return vals, gt, gn, gl, gpar, gl - gpar, c

    R0 = np.random.default_rng(12345).standard_normal(np.asarray(params["W"]).shape); R0 -= R0.mean(-1, keepdims=True)
    R0 = jnp.asarray(R0 / np.linalg.norm(R0))                              # fixed random row-centred direction (control)

    def rand_comp(gn, gperp):                                              # |g_l_perp| * unit(R0 projected orthogonal to g_n)
        nn = jnp.sum(gn * gn); r = R0 - jnp.where(nn > 1e-30, jnp.sum(R0 * gn) / jnp.maximum(nn, 1e-30), 0.) * gn
        return jnp.sqrt(jnp.sum(gperp * gperp)) * r / jnp.sqrt(jnp.sum(r * r))

    def inverse(gn, gl):                                                   # NLL gradient split relative to the latent gradient
        ll = jnp.sum(gl * gl); cn = jnp.where(ll > 1e-30, jnp.sum(gn * gl) / jnp.maximum(ll, 1e-30), 0.)
        npar = cn * gl; return npar, gn - npar

    def symmetric(gn, gl, gperp, conflict_only):                            # n_perp(l) + l_perp(n), both from the ORIGINAL gradients
        _, nperp = inverse(gn, gl); d = nperp + gperp
        return jnp.where(jnp.sum(gn * gl) < 0, d, gn + gl) if conflict_only else d

    def make_proj(mode):
        def update(params, state, teacher):
            vals, gt, gn, gl, gpar, gperp, c = grads(params["W"], teacher)
            if mode in ("sym", "symc"):
                g = symmetric(gn, gl, gperp, mode == "symc")
            elif mode in ("iperp", "ipar", "lat"):
                npar, nperp = inverse(gn, gl); g = gl + {"iperp": nperp, "ipar": npar, "lat": 0. * gn}[mode]
            else:
                g = gn + {"full": gl, "perp": gperp, "par": gpar, "rand": rand_comp(gn, gperp)}[mode]
            u, state = opt.update({"W": g}, state, params); params = {"W": params["W"] + u["W"]}
            if not fixed:
                teacher = tau * teacher + (1 - tau) * jax.nn.softmax(params["W"], -1)
            return params, state, teacher, vals, jnp.all(jnp.isfinite(g)), u["W"]
        return update

    def stats(W, teacher, state, mode):
        vals, gt, gn, gl, gpar, gperp, c = grads(W, teacher)
        npar, nperp = inverse(gn, gl)
        g = {"nll": gn, "full": gt, "perp": gn + gperp, "par": gn + gpar, "rand": gn + rand_comp(gn, gperp),
             "iperp": gl + nperp, "ipar": gl + npar, "lat": gl, "sym": symmetric(gn, gl, gperp, False), "symc": symmetric(gn, gl, gperp, True)}[mode]
        u = opt.update({"W": g}, state, {"W": W})[0]["W"]
        nrm = lambda v: jnp.sqrt(jnp.sum(v * v))                                            # noqa: E731
        return jnp.stack([vals[1], vals[0] - vals[1], c, nrm(gn), nrm(gl), nrm(gpar), nrm(gperp), nrm(g), nrm(u)])
    KEYS = ("nll", "latent", "c", "g_n", "g_l", "g_l_par", "g_l_perp", "g_applied", "adam_update")

    step = {"nll": jax.jit(upd_n), "full": jax.jit(make_proj("full") if fixed else upd_j), "perp": jax.jit(make_proj("perp")), "par": jax.jit(make_proj("par")), "rand": jax.jit(make_proj("rand")), **{m: jax.jit(make_proj(m)) for m in ("iperp", "ipar", "lat", "sym", "symc")}}
    stat = {m: jax.jit(lambda W, T, s, m=m: stats(W, T, s, m)) for m in ("nll", "full", "perp", "par", "rand", "iperp", "ipar", "lat", "sym", "symc")}
    ema = jax.jit(lambda T, W: tau * T + (1 - tau) * jax.nn.softmax(W, -1))
    evals = set(jm.eval_iterations(a.iterations))

    def save(it):
        np.savez(out / f"iteration={it}.npz", W=np.asarray(params["W"]), teacher=np.asarray(teacher), adam_mu=np.asarray(state[0].mu["W"]),
                 adam_nu=np.asarray(state[0].nu["W"]), adam_count=np.asarray(state[0].count))
    (out / "config.json").write_text(json.dumps(vars(a)))
    log = (out / "history.jsonl").open("w"); t0 = time.perf_counter()
    for it in range(a.iterations + 1):
        mode = a.arm if not a.arm.endswith("2nll") else (a.arm[:-4] if it < a.switch else "nll")
        rec = dict(iteration=it, mode=mode, **dict(zip(KEYS, map(float, np.asarray(stat[mode](params["W"], teacher, state))))))
        log.write(json.dumps(rec) + "\n")
        if it in evals:
            save(it)
        if it == a.iterations:
            break
        if mode == "nll" or (mode == "full" and not fixed):
            params, state, nt, value, aux, ok, _ = step[mode](params, state, teacher if mode == "full" else jnp.zeros(()))
            teacher = nt if mode == "full" else ema(teacher, params["W"])
        else:
            params, state, teacher, _, ok, _ = step[mode](params, state, teacher)
        if not bool(ok):
            raise FloatingPointError(f"non-finite at {it + 1}")
        if (it + 1) % 250 == 0:
            log.flush(); print(f"{a.arm} s{a.seed} it {it + 1} nll {rec['nll']:.4f} lat {rec['latent']:.4f} c {rec['c']:+.3f} {time.perf_counter() - t0:.0f}s", flush=True)
    log.close(); (out / "done.json").write_text(json.dumps(dict(arm=a.arm, seed=a.seed, seconds=time.perf_counter() - t0)))


if __name__ == "__main__":
    main()
