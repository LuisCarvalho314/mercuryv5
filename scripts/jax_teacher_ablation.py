"""Teacher-formulation ablation (arms: scripts/ablation_arms.py). Only the latent target changes; architecture, data,
shared initialisation W0, Adam (lr 0.01, eps 1e-7), 5000 full-sequence iterations, checkpoint schedule and the loss
L = L_NLL + L_latent(q) = mean_t -log P(x_{t+1}|x_<=t) + mean_t KL(q_{t+1} || p~_{t+1}) (q stop-gradient) are as in the
existing runs (identical to jd.make_step; checked by `validate` against the existing oracle run).

Stages (jax env, PYTHONPATH=.:src):
  tables          entropy-matching schedules (EMA h40/80/160 teacher smoothed-posterior entropy per observation group
                  and per timestep at every checkpoint; softened-oracle entropy inverted on a 2001-point eps grid;
                  matching error incl. unmatchable targets) and deterministic eps matched to the expected entropy of
                  each noisy target                                      -> ablation/entmatch_{h}.npz, tables.json
  validate        eps = 0 target through this trainer for 100 iterations vs the existing oracle run (runs/ofull)
  train --arm A   -> runs/A/seed=0 (checkpoints W, teacher [allocation / frozen T], Adam state; history.jsonl with the
                  transverse statistics every iteration + target entropy / eps / noise KL); linked into the mechanism
                  tree (runs + problem copy) so the Jacobian tools can read it
  target --arm A  per checkpoint: target entropy (mean, per group), KL(target || student smoothed / filtered), latent
                  loss, target and student purity / localisation w.r.t. ground-truth cells (evaluation only), clone-
                  symmetric / asymmetric fractions of g_NLL, g_latent, Adam update     -> ablation/target_{A}.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablation_arms as AA  # noqa: E402
import jax_hessian as jh  # noqa: E402
import jax_jepa_mechanism as jm  # noqa: E402
import jax_landscape as jl  # noqa: E402
import jax_oracle_teacher as jo  # noqa: E402
import jax_transverse_eval as te  # noqa: E402

OUT = te.OUT / "ablation"
KEYS = ("nll", "latent", "c", "g_n", "g_l", "g_l_par", "g_l_perp", "g_applied", "adam_update")
EPS_GRID = np.linspace(0., 1., 2001)


def row_entropy(lq, M):
    q = np.exp(lq) * M; return -(np.where(q > 0, q * np.log(np.where(q > 0, q, 1.)), 0.)).sum(-1)


class Targets:
    """Latent targets q_t (log, [N, K]) for every ablation arm; masked (observation-incompatible) entries keep the
    oracle's ~ -690 log value, i.e. zero probability, exactly as the existing oracle target."""

    def __init__(self):
        import jax.numpy as jnp
        self.jnp = jnp; self.Or = Or = jo.Oracle(0); self.co = co = np.asarray(Or.clone_obs)
        P = dict(np.load(jl.MECH / "problems" / "jepa_seed=0.npz")); self.x = np.asarray(P["x"]); self.P = P
        self.M = (co[None, :] == self.x[:, None]).astype(float); self.u = self.M / self.M.sum(1, keepdims=True)
        self.lq0 = np.asarray(Or.lq); self.q0 = np.exp(self.lq0) * self.M; self.lT = np.asarray(Or.lT)
        self.groups = np.unique(co); self._ent = {}

    def soft(self, eps):
        e = np.asarray(eps, float); e = e[:, None] if e.ndim == 1 else e
        q = (1 - e) * self.q0 + e * self.u; return np.where(q > 0, np.log(np.where(q > 0, q, 1.)), self.lq0)

    def noisy(self, sigma, xi):
        lg = np.where(self.M > 0, self.soft(AA.NOISE_EPS) + sigma * xi, -np.inf)
        m = lg.max(1, keepdims=True); ls = lg - m - np.log(np.exp(lg - m).sum(1, keepdims=True))
        return np.where(self.M > 0, ls, self.lq0)

    def xi(self, arm, it):
        s = AA.NOISY[arm]; k = list(AA.SIGMAS.values()).index(s["sigma"])
        seed = [AA.NOISE_SEED, k] if s["mode"] == "f" else [AA.NOISE_SEED, k, 1, it]
        return np.random.default_rng(seed).standard_normal(self.M.shape)

    def entmatch(self, arm):
        if arm not in self._ent:
            self._ent[arm] = dict(np.load(OUT / f"entmatch_{arm[3:]}.npz"))
        return self._ent[arm]

    def eps_of(self, arm, it):
        """eps (scalar or per-row) of a softened-oracle arm at iteration `it`."""
        if arm in AA.SOFT:
            return AA.SOFT[arm]
        if arm in AA.MATCHED:
            return json.loads((OUT / "tables.json").read_text())["noise_match"][arm]["eps_matched"]
        if arm in AA.ANNEAL:
            kind, T = AA.ANNEAL[arm]
            return AA.ANNEAL_EPS0 * (max(0., 1 - it / T) if kind == "lin" else np.exp(-it / T))
        if arm in AA.ENTMATCH:
            E = self.entmatch(arm); its = E["its"]; key = "eps_g" if AA.ENTMATCH[arm]["level"] == "g" else "eps_t"
            j = np.searchsorted(its, it, side="right") - 1; j = min(max(j, 0), len(its) - 2); w = np.clip((it - its[j]) / (its[j + 1] - its[j]), 0, 1)
            e = (1 - w) * E[key][j] + w * E[key][j + 1]
            return e[np.searchsorted(self.groups, self.x)] if key == "eps_g" else e
        raise KeyError(arm)

    def lq(self, arm, it):
        """(log target, teacher array stored in checkpoints, info) at iteration `it`."""
        if arm in AA.FROZEN:
            return None, None, {}
        if arm in AA.NOISY:
            s = AA.NOISY[arm]; lq = self.noisy(s["sigma"], self.xi(arm, it)); ls = self.soft(AA.NOISE_EPS)
            q = np.exp(lq) * self.M; kl = float(np.mean(np.sum(np.where(q > 0, q * (lq - ls), 0.), 1)))
            return lq, self.lT, dict(eps=AA.NOISE_EPS, kl_from_expected=kl)
        e = self.eps_of(arm, it); return self.soft(e), self.lT, dict(eps=float(np.mean(e)))


def frozen_target(arm, smooth):
    import jax.numpy as jnp
    T = np.load(jl.MECH / "runs" / AA.FROZEN[arm] / "seed=0" / "iteration=5000.npz")["teacher"]
    return np.asarray(smooth(jnp.log(jnp.asarray(T)))[1]), T


def make_train(P):
    jax = jl.jd.setup(); import jax.numpy as jnp
    params, opt, _, _, _, _, _ = jl.jd.make_step(P); nll, latent, smooth = jh.objectives(P)

    def two(W, lq):
        lT = jax.nn.log_softmax(W, -1); n = nll(lT); return jnp.stack([n + latent(lT, lq), n])

    @jax.jit
    def step(W, state, lq):
        vals, vjp = jax.vjp(lambda W_: two(W_, lq), W)
        gt = vjp(jnp.array([1., 0.]))[0]; gn = vjp(jnp.array([0., 1.]))[0]; gl = gt - gn
        nn = jnp.sum(gn * gn); c = jnp.where(nn > 1e-30, jnp.sum(gl * gn) / jnp.maximum(nn, 1e-30), 0.); gpar = c * gn
        u, state = opt.update({"W": gt}, state, {"W": W}); nrm = lambda v: jnp.sqrt(jnp.sum(v * v))   # noqa: E731
        st = jnp.stack([vals[1], vals[0] - vals[1], c, nrm(gn), nrm(gl), nrm(gpar), nrm(gl - gpar), nrm(gt), nrm(u["W"])])
        return W + u["W"], state, st, jnp.all(jnp.isfinite(gt))
    return params, opt, step, smooth


def train(arm, out, iterations=5000):
    jax = jl.jd.setup(); import jax.numpy as jnp
    Tg = Targets(); params, opt, step, smooth = make_train(Tg.P); state = opt.init(params); W = params["W"]
    out.mkdir(parents=True, exist_ok=True); evals = set(jm.eval_iterations(iterations)); t0 = time.perf_counter()
    fixed = arm in AA.FROZEN or arm in AA.SOFT or arm in AA.MATCHED or (arm in AA.NOISY and AA.NOISY[arm]["mode"] == "f") or arm == "_eps0"
    if arm in AA.FROZEN:
        lq, teacher = frozen_target(arm, smooth); info = {}
    elif arm == "_eps0":
        lq, teacher, info = Tg.lq0, Tg.lT, dict(eps=0.)
    else:
        lq, teacher, info = Tg.lq(arm, 0)
    teacher = teacher if arm in AA.FROZEN else np.exp(teacher)                     # frozen: converged EMA T; q*: oracle allocation T
    lqj = jnp.asarray(lq); H = float(np.mean(row_entropy(lq, Tg.M)))
    (out / "config.json").write_text(json.dumps(dict(arm=arm, family=AA.FAMILY.get(arm), fixed_target=fixed, noise_seed=AA.NOISE_SEED, init="shared W0 (jepa_seed=0)")))
    log = (out / "history.jsonl").open("w")
    for it in range(iterations + 1):
        if not fixed and it > 0:
            lq, _, info = Tg.lq(arm, it); lqj = jnp.asarray(lq); H = float(np.mean(row_entropy(lq, Tg.M)))
        if it in evals:
            mu, nu = state[0].mu["W"], state[0].nu["W"]; tmp = out / f".iteration={it}.npz.tmp"
            with open(tmp, "wb") as fh:
                np.savez(fh, W=np.asarray(W), teacher=np.asarray(teacher), adam_mu=np.asarray(mu), adam_nu=np.asarray(nu), adam_count=np.asarray(state[0].count),
                         target_entropy=H, eps=float(info.get("eps", np.nan)))
            tmp.replace(out / f"iteration={it}.npz")
        if it == iterations:
            break
        W, state, st, ok = step(W, state, lqj)
        log.write(json.dumps(dict(iteration=it, mode="full", **dict(zip(KEYS, map(float, np.asarray(st)))), target_entropy=H, **info)) + "\n")
        if not bool(ok):
            raise FloatingPointError(f"non-finite at {it}")
        if (it + 1) % 500 == 0:
            log.flush(); print(arm, it + 1, f"nll {float(st[0]):.4f} lat {float(st[1]):.4f} c {float(st[2]):+.3f} H {H:.3f} {time.perf_counter() - t0:.0f}s", flush=True)
    log.close(); (out / "done.json").write_text(json.dumps(dict(arm=arm, seconds=time.perf_counter() - t0)))


def stage_train(a):
    out = te.OUT / "runs" / a.arm / "seed=0"; train(a.arm, out)
    m = jl.MECH / "runs" / a.arm                                     # mechanism-tree link for the Jacobian tools
    m.mkdir(parents=True, exist_ok=True)
    if not (m / "seed=0").exists():
        os.symlink(out.resolve(), m / "seed=0")
    shutil.copy(jl.MECH / "problems" / "jepa_seed=0.npz", jl.MECH / "problems" / f"{a.arm}_seed=0.npz")


def stage_validate(a):
    out = Path(os.environ.get("CLAUDE_JOB_DIR", "/tmp")) / "tmp" / "ablation_validate"; shutil.rmtree(out, ignore_errors=True)
    train("_eps0", out, iterations=100); ref = te.OUT / "runs" / "ofull" / "seed=0"; res = {}
    for it in (10, 50, 100):
        A, B = np.load(out / f"iteration={it}.npz"), np.load(ref / f"iteration={it}.npz")
        res[it] = dict(max_dW=float(np.abs(A["W"] - B["W"]).max()), rel=float(np.linalg.norm(A["W"] - B["W"]) / np.linalg.norm(B["W"] - np.load(ref / "iteration=0.npz")["W"])))
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "validate.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res))


def stage_tables(a):
    jax = jl.jd.setup(); import jax.numpy as jnp
    Tg = Targets(); _, _, smooth = jh.objectives(Tg.P); OUT.mkdir(parents=True, exist_ok=True)
    rows_g = [np.flatnonzero(Tg.x == g) for g in Tg.groups]
    Hor = np.stack([row_entropy(Tg.soft(e), Tg.M) for e in EPS_GRID])                       # [grid, N]
    assert np.all(np.diff(Hor, axis=0) >= -1e-12), "softened-oracle entropy not monotone in eps"
    Hg_or = np.stack([Hor[:, r].mean(1) for r in rows_g], 1)                                   # [grid, groups]
    res = {"entmatch": {}, "noise_match": {}}
    for h, src in AA.ENTSRC.items():
        d = jl.MECH / "runs" / src / "seed=0"; its = sorted(int(p.stem.split("=")[1]) for p in d.glob("iteration=*.npz"))
        eg, et, Hg_t, Hg_a, Ht_err = [], [], [], [], []
        for it in its:
            T = np.load(d / f"iteration={it}.npz")["teacher"]; lqT = np.asarray(smooth(jnp.log(jnp.asarray(T)))[1]); Ht = row_entropy(lqT, Tg.M)
            hg = np.array([Ht[r].mean() for r in rows_g]); e_g = np.array([np.interp(hg[k], Hg_or[:, k], EPS_GRID) if Hg_or[-1, k] > 1e-12 else 0. for k in range(len(rows_g))])
            ach_g = np.array([np.interp(e_g[k], EPS_GRID, Hg_or[:, k]) for k in range(len(rows_g))])
            e_t = np.empty(len(Ht))
            for n in range(len(Ht)):
                e_t[n] = np.interp(Ht[n], Hor[:, n], EPS_GRID) if Hor[-1, n] > 1e-12 else 0.
            ach_t = np.array([np.interp(e_t[n], EPS_GRID, Hor[:, n]) for n in range(len(Ht))])
            eg.append(e_g); et.append(e_t); Hg_t.append(hg); Hg_a.append(ach_g); Ht_err.append(np.abs(Ht - ach_t))
            if it in (0, 250, 500, 1000, 5000):
                print(f"h{h} it {it}: group target H {np.round(hg, 3).tolist()} eps {np.round(e_g, 3).tolist()} | timestep |err| mean {np.mean(np.abs(Ht - ach_t)):.2e} max {np.max(np.abs(Ht - ach_t)):.2e}", flush=True)
        eg, et, Hg_t, Hg_a, Ht_err = map(np.array, (eg, et, Hg_t, Hg_a, Ht_err))
        np.savez_compressed(OUT / f"entmatch_{h}.npz", its=np.array(its), eps_g=eg, eps_t=et, H_group_target=Hg_t, H_group_achieved=Hg_a, H_timestep_abs_err=Ht_err, groups=Tg.groups)
        res["entmatch"][h] = dict(src=src, group_abs_err_max=float(np.abs(Hg_t - Hg_a).max()), group_unmatchable=int((Hg_t > Hg_or[-1][None] + 1e-9).sum()),
                                  timestep_abs_err_mean=float(Ht_err.mean()), timestep_abs_err_max=float(Ht_err.max()),
                                  timestep_unmatchable_frac=float((Ht_err > 1e-3).mean()), eps_g_at={str(i): e.tolist() for i, e in zip(its, eg) if i in (0, 100, 250, 500, 1000, 5000)})
    Hmean_or = Hor.mean(1)
    for k, sig in AA.SIGMAS.items():
        Hs = [float(np.mean(row_entropy(Tg.noisy(sig, np.random.default_rng([AA.NOISE_SEED + 7, j]).standard_normal(Tg.M.shape)), Tg.M))) for j in range(16)]
        em = float(np.interp(np.mean(Hs), Hmean_or, EPS_GRID))
        res["noise_match"][f"qnm{k}"] = dict(sigma=sig, base_eps=AA.NOISE_EPS, expected_entropy=float(np.mean(Hs)), entropy_sd_over_draws=float(np.std(Hs)),
                                            eps_matched=em, achieved=float(np.interp(em, EPS_GRID, Hmean_or)), base_entropy=float(np.interp(AA.NOISE_EPS, EPS_GRID, Hmean_or)))
        print(f"sigma {sig}: E[H] {np.mean(Hs):.4f} (sd {np.std(Hs):.1e}) -> matched eps {em:.4f}", flush=True)
    (OUT / "tables.json").write_text(json.dumps(res, indent=1)); print(json.dumps({h: {k: v for k, v in r.items() if k != "eps_g_at"} for h, r in res["entmatch"].items()}, indent=1))


def stage_target(a):
    jax = jl.jd.setup(); import jax.numpy as jnp
    import jax_soft_assignment as sa
    Tg = Targets(); P = Tg.P; nll, latent, smooth = jh.objectives(P); Or = Tg.Or
    gn_f = jax.jit(jax.grad(lambda W: nll(jax.nn.log_softmax(W, -1)))); gl_f = jax.jit(jax.grad(lambda W, lq: latent(jax.nn.log_softmax(W, -1), lq)))
    lat_f = jax.jit(lambda W, lq: latent(jax.nn.log_softmax(W, -1), lq)); sm = jax.jit(lambda W: smooth(jax.nn.log_softmax(W, -1))[1])
    D = np.load(jl.MECH.parent / "jepa_landscape_l23/evolution/train_positions.npz"); pos = D["pos"]; S1 = np.eye(int(pos.max()) + 1)[pos]
    d = te.run_dir(a.arm, 0); rows = []; fz = frozen_target(a.arm, smooth)[0] if a.arm in AA.FROZEN else None

    def kl(lp, lq_, M):
        p = np.exp(lp) * M; return float(np.mean(np.sum(np.where(p > 0, p * (lp - lq_), 0.), -1)))

    def purity(lq_):
        q = np.exp(lq_) * Tg.M; J = q.T @ S1[:len(q)]; return float(J.max(1).sum() / J.sum()), float(q.max(1).mean())

    def asym(V):
        V = V - V.mean(-1, keepdims=True); A = V - sa.sym_project(V, Tg.co); t = float((V * V).sum()); return float((A * A).sum() / t) if t > 0 else None
    for it in te.its_of(d):
        C = dict(np.load(d / f"iteration={it}.npz")); W = C["W"]
        if a.arm in AA.FROZEN:
            lq = fz
        elif a.arm in AA.ORACLE_TARGET:
            lq = Tg.lq(a.arm, it)[0]
        elif a.arm == "ofull":
            lq = Tg.lq0
        else:                                                                                   # EMA arms and the NLL arm's diagnostic teacher
            lq = np.asarray(smooth(jnp.log(jnp.asarray(C["teacher"])))[1])
        ls = np.asarray(sm(jnp.asarray(W))); lf = np.asarray(Or.filt_post(jnp.asarray(W)))
        Ht = row_entropy(lq, Tg.M); gn = np.asarray(gn_f(jnp.asarray(W))); gl = np.asarray(gl_f(jnp.asarray(W), jnp.asarray(lq)))
        u = np.asarray(jh.adam_update(C, gn if a.arm == "nll" else gn + gl)).reshape(W.shape)
        rows.append(dict(iteration=it, H_target=float(Ht.mean()), H_target_group={int(g): float(Ht[Tg.x == g].mean()) for g in Tg.groups},
                         H_student_smooth=float(row_entropy(ls, Tg.M).mean()), kl_target_student_smooth=kl(lq, ls, Tg.M),
                         kl_target_student_filter=kl(lq[1:], lf, Tg.M[1:]), latent=float(lat_f(jnp.asarray(W), jnp.asarray(lq))),
                         target_purity_localisation=purity(lq), student_purity_localisation=purity(ls),
                         asym=dict(g_nll=asym(gn), g_lat=asym(gl), adam=asym(u)), g_nll=float(np.linalg.norm(gn)), g_lat=float(np.linalg.norm(gl)),
                         cos_gn_gl=float((gn * gl).sum() / max(np.linalg.norm(gn) * np.linalg.norm(gl), 1e-300))))
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"target_{a.arm}.json").write_text(json.dumps(dict(arm=a.arm, rows=rows)))
    r = {x["iteration"]: x for x in rows}
    print(a.arm, "H_target 0/250/500/5000", [round(r[i]["H_target"], 3) for i in (0, 250, 500, 5000) if i in r], "| KL(target||student smooth)", [round(r[i]["kl_target_student_smooth"], 4) for i in (250, 500, 5000) if i in r])


def main():
    p = argparse.ArgumentParser(); p.add_argument("stage", choices=["tables", "validate", "train", "target"]); p.add_argument("--arm")
    a = p.parse_args(); {"tables": stage_tables, "validate": stage_validate, "train": stage_train, "target": stage_target}[a.stage](a)


if __name__ == "__main__":
    main()
