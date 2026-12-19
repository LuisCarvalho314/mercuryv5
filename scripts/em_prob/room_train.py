"""Train one arm on one (room, seed) problem with em_core.EMPacked -> <problem dir>/runs/<arm>/

The iteration is train_em.py's, branch for branch (arm_config imported from it): NLL EM T' = rowNorm(xi + kappa);
asymmetric EM T' = rowNorm(D(T; R) + kappa) with the EMA teacher R' = beta R + (1 - beta) T' in probability space
after every M-step (beta = 2^(-1/h)); oracle teacher R = T_true[a, pi, pi] fixed. One full-sequence pass per
iteration with T and R fixed; kappa = 0.002; no Viterbi, no ground truth except the oracle arm. EMPacked is validated
against em_core.EM, CHMM and distillation.replay_terms (validate_packed.py).

Storage: history.jsonl (scalars of T_k every iteration, train_em.py's fields + teacher step); full checkpoints
iteration=K.npz (T, R) at RETAIN, at convergence (converged.npz) and at the last iteration; latest.npz (rotating,
atomic) every `latest_every` iterations for resumption. Assignment statistics (metrics.Metrics.assignment's I_norm,
effective clones, near-unused, plus per-symbol I_x / H(S | X = x)) on the training stream at every retained checkpoint
-> assignment.jsonl. Converged: max(|T' - T|, |R' - R|) < tol for `patience` consecutive iterations; recorded at the
streak's first iteration (training continues to --iterations).

Fisher-Rao teacher modes (fisher_rao.py; optional, selected by arm name; existing arms run the unchanged code path):
  geo_hlXXX    R' = Geo(R, T'; 1 - beta)                       same timescale as hlXXX, geodesic instead of arithmetic
  fr_lag       R' = Geo(R, T'; max(0, 1 - delta / d))           d = D_FR(R, T'); separation kept <= delta
  fr_step      R' = Geo(R, T'; min(1, rho / d))                 teacher movement <= rho per iteration
  fr_step_arith R' = (1 - lam) R + lam T', lam = max lam in [0, 1] with D_FR(R, R') <= rho (bisection; lam = 1 when
               d <= rho); same calibrated rho as fr_step. Logs fr_lambda, equivalent half-life -1 / log2(1 - lam), cap flag.
  fr_relative  R' = Geo(R, T'; min(1, kappa_rel s / d))         movement <= kappa_rel x student step s = D_FR(T, T')
  The teacher update is at the same point as the arithmetic EMA's (after the M-step); delta, rho and kappa_rel are
  frozen in fr_teacher_config.json (calibrated on the arithmetic hl080 reference, fr_calibrate.py).
  <arm>_frlog  the existing arm unchanged, plus the Fisher-Rao diagnostics (the calibration reference run).
  Sensitivity variants: fr_lag_qtr / fr_lag_half (delta x 1/4, 1/2), fr_step_qtr / fr_step_half (rho x 1/4, 1/2),
  fr_relative_k<N> (kappa_rel = N); geo_hl<h> takes any half-life.
  FR-adaptive EMA  adaptive_{arithmetic|geodesic}_hl<h>: d = D_FR(R, T'); beta_t = max(beta_min, 1 - rho / d),
  beta_min = 2^(-1/h), alpha_t = 1 - beta_t (= min(rho / d, 1 - beta_min)); d = 0 -> teacher unchanged; rho = the
  calibrated FR-step value. Arithmetic: R' = (1 - alpha) R + alpha T'; geodesic: R' = Geo(R, T'; alpha). Extra
  per-iteration fields: beta_t, effective half-life, requested movement alpha d (actual = fr_teacher_step), regime
  (1 = FR cap determines beta_t, 0 = minimum half-life). Dense checkpoints every 250 iterations up to 5,000 in
  runs/<arm>/dense/ (outside the retained schedule, so room_eval's checkpoints are unchanged).
  Student-movement-adaptive EMA  movement_{distance|stability}_{arithmetic|geodesic}: s_t = D_FR(T, T') (this
  iteration's student update); distance: h_t = h_ref s_ref / s_t (s_t = 0 -> h_max); stability: h_t = h_ref s_t / s_ref
  (s_t = 0 -> h_min); clipped to [h_min, h_max] before beta_t = 2^(-1/h_t); alpha_t = 1 - beta_t, arithmetic or
  geodesic interpolation. h_ref, s_ref, h_min, h_max from fr_movement_config.json. Logs unclipped / clipped half-life,
  beta_t, bound flags; cumulative log2 retention sum log2 beta_t (host side). Dense checkpoints as above.
  Suffix _unbounded: h_min = 0, h_max = inf (the ideal rule; distance s_t = 0 -> h = inf, beta = 1, teacher unchanged;
  stability s_t = 0 -> h = 0, beta = 0, teacher = student).
  Diagnostics (every iteration, for these runs only; computed by a separate jitted function after the update, so the
  training computation itself is untouched): D_FR student step s_k, teacher step u_k, separation before (d_k) and after
  (l_k) the teacher update, interpolation fraction, the rule's budget and whether it binds, cumulative path lengths.

<jax python> scripts/em_prob/room_train.py --problem <dir> --arm nll [--iterations 20000]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import em_core as ec  # noqa: E402
import fisher_rao as fr  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from train_em import KAPPA, arm_config  # noqa: E402

RETAIN = (0, 50, 100, 250, 500, 1000, 2000, 5000, 10000, 20000)
TOL, PATIENCE = 1e-9, 100
FR_CONFIG = HERE / "fr_teacher_config.json"
FR_RULES = ("fr_lag", "fr_step", "fr_relative")
ADAPTIVE = ("adaptive_arithmetic", "adaptive_geodesic")
DENSE = tuple(range(250, 5001, 250))
MOVEMENT = tuple(f"movement_{h}_{i}" for h in ("distance", "stability") for i in ("arithmetic", "geodesic"))
MOVEMENT_CONFIG = HERE / "fr_movement_config.json"


def run_config(arm):
    """arm_config of train_em.py, extended with the optional Fisher-Rao teacher modes; fr_log = Fisher-Rao diagnostics."""
    if arm.endswith("_frlog"):
        return dict(arm_config(arm[:-len("_frlog")]), fr_log=True)
    if arm.startswith("geo_hl"):
        h = float(arm[len("geo_hl"):]); b = 2 ** (-1 / h)
        return dict(method="asym", teacher="geo", beta=b, half_life=h, fr_log=True)
    m = re.fullmatch(r"(fr_lag|fr_step|fr_relative)(?:_(qtr|half|k(\d+)))?", arm)
    if m:
        rule, var, k = m.groups(); c = json.loads(FR_CONFIG.read_text())
        key = dict(fr_lag="delta", fr_step="rho", fr_relative="kappa_rel")[rule]
        if var in ("qtr", "half"):                      # sensitivity: calibrated value x 1/4 or 1/2
            assert rule in ("fr_lag", "fr_step"), arm
            value, setting = float(c[key]) * dict(qtr=0.25, half=0.5)[var], f"{dict(qtr='1/4', half='1/2')[var]} x calibrated {key}"
        elif k is not None:                             # sensitivity: absolute relative-movement coefficient
            assert rule == "fr_relative", arm
            value, setting = float(k), f"kappa_rel = {k}"
        else:
            value, setting = float(c[key]), f"calibrated {key}"
        return dict(method="asym", teacher=rule, beta=None, half_life=None, fr_log=True, **{key: value}, fr_setting=setting,
                    fr_config=dict(file=FR_CONFIG.name, calibrated=float(c[key]), calibration=c.get("calibration")))
    if arm == "fr_step_arith":
        c = json.loads(FR_CONFIG.read_text())
        return dict(method="asym", teacher="fr_step_arith", beta=None, half_life=None, fr_log=True, rho=float(c["rho"]),
                    fr_setting="calibrated rho (same as fr_step)", dense=DENSE,
                    fr_config=dict(file=FR_CONFIG.name, calibrated=float(c["rho"]), calibration=c.get("calibration")))
    mv = re.fullmatch(r"movement_(distance|stability)_(arithmetic|geodesic)(_unbounded)?", arm)
    if mv:
        c = json.loads(MOVEMENT_CONFIG.read_text()); hyp, interp, unb = mv.groups()
        lo, hi = (0., float("inf")) if unb else (float(c["h_min"]), float(c["h_max"]))
        return dict(method="asym", teacher="movement", hypothesis=hyp, interpolation=interp, beta=None, half_life=None,
                    h_ref=float(c["h_ref"]), s_ref=float(c["s_ref"]), h_min=lo, h_max=hi, bounded=not unb,
                    fr_log=True, dense=DENSE, movement_config=dict(file=MOVEMENT_CONFIG.name, **c))
    m = re.fullmatch(r"adaptive_(arithmetic|geodesic)_hl(\d+)", arm)
    if m:
        kind, h = m.group(1), float(m.group(2)); c = json.loads(FR_CONFIG.read_text())
        return dict(method="asym", teacher=f"adaptive_{kind}", beta=None, half_life=None, h_min=h, beta_min=2 ** (-1 / h),
                    rho=float(c["rho"]), fr_log=True, dense=DENSE,
                    fr_config=dict(file=FR_CONFIG.name, calibrated_rho=float(c["rho"]), calibration=c.get("calibration")))
    return dict(arm_config(arm), fr_log=False)


def build(E, P, cfg):
    """train_em.py's iterate with E.counts(I, q) == EM.scatter(EM.resp(I, q))."""
    n = E.n
    T = jnp.asarray(P["T0"]); R = T
    if cfg["teacher"] == "oracle":
        R = jnp.asarray(ec.oracle_tensor(P["T_true"], P["pi"]))
        qO = E.infer(R)["q_next"]
    beta = cfg["beta"]

    @jax.jit
    def iterate(T, R):
        if cfg["method"] == "nll":
            Tn, s = E.step_nll(T)
        elif cfg["teacher"] == "oracle":
            I = E.infer(T); C = E.counts(I, qO); kl, nlls = E.kl_terms(I, qO)
            total, nll = kl.sum() / n, nlls.sum() / n
            Tn = E.m_step(C); s = dict(nll=nll, total=total, latent=total - nll, surrogate_map_objective=total - KAPPA * jnp.sum(jnp.log(T)) / n)
        else:
            Tn, s = E.step_asym(T, R)
        bc = jnp.clip(jnp.sum(jnp.sqrt(T * Tn), -1), 0., 1.)
        s = dict(s, step_fr=jnp.sqrt(jnp.sum((2 * jnp.arccos(bc)) ** 2)), step_maxabs=jnp.abs(Tn - T).max(),
                 teacher_student_tv=0.5 * jnp.abs(R - T).sum(-1).mean())
        if cfg["teacher"] == "ema":
            Rn = beta * R + (1 - beta) * Tn
        elif cfg["teacher"] in ("geo",) + FR_RULES:
            d = fr.distance(R, Tn)
            if cfg["teacher"] == "geo":
                lam = jnp.asarray(1 - beta); budget = None; active = None
            elif cfg["teacher"] == "fr_lag":
                lam = fr.lag_fraction(d, cfg["delta"]); budget = cfg["delta"]; active = (d > cfg["delta"]) * 1.
            elif cfg["teacher"] == "fr_step":
                lam = fr.step_fraction(d, cfg["rho"]); budget = cfg["rho"]; active = (d > cfg["rho"]) * 1.
            else:
                sk = fr.distance(T, Tn); budget = cfg["kappa_rel"] * sk
                lam = fr.relative_fraction(d, sk, cfg["kappa_rel"]); active = (d > budget) * 1.
            Rn = fr.geodesic(R, Tn, lam)
            s = dict(s, fr_lambda=lam, **({} if budget is None else dict(fr_budget=budget, fr_rule_active=active)))
        elif cfg["teacher"] == "fr_step_arith":
            d = fr.distance(R, Tn); lam = fr.arithmetic_step_fraction(R, Tn, cfg["rho"])
            Rn = (1 - lam) * R + lam * Tn
            s = dict(s, fr_lambda=lam, fr_budget=jnp.asarray(cfg["rho"]), fr_rule_active=(d > cfg["rho"]) * 1.,
                     fr_h_eff=jnp.where(lam < 1, -1. / jnp.log2(jnp.where(lam < 1, 1 - lam, .5)), 0.))
        elif cfg["teacher"] in ADAPTIVE:
            d = fr.distance(R, Tn); rho, bmin = cfg["rho"], cfg["beta_min"]; dsafe = jnp.where(d > 0, d, 1.)
            alpha = jnp.where(d > 0, jnp.minimum(rho / dsafe, 1. - bmin), 0.)
            cap = ((rho / dsafe) < (1. - bmin)) & (d > 0)
            Rn = (1 - alpha) * R + alpha * Tn if cfg["teacher"] == "adaptive_arithmetic" else fr.geodesic(R, Tn, alpha)
            b = 1. - alpha
            s = dict(s, fr_lambda=alpha, fr_beta=b, fr_h_eff=jnp.where(alpha > 0, -jnp.log(2.) / jnp.log(jnp.where(alpha > 0, b, .5)), -1.),
                     fr_requested=alpha * d, fr_regime_cap=cap * 1., fr_budget=jnp.asarray(rho))
        elif cfg["teacher"] == "movement":
            st = fr.distance(T, Tn); hr, sr, lo, hi = cfg["h_ref"], cfg["s_ref"], cfg["h_min"], cfg["h_max"]
            if cfg["hypothesis"] == "distance":
                hu = jnp.where(st > 0, hr * sr / jnp.where(st > 0, st, 1.), jnp.inf)
            else:
                hu = hr * st / sr
            h = jnp.clip(hu, lo, hi); b = 2. ** (-1. / h); alpha = 1. - b
            Rn = (1 - alpha) * R + alpha * Tn if cfg["interpolation"] == "arithmetic" else fr.geodesic(R, Tn, alpha)
            s = dict(s, fr_lambda=alpha, fr_beta=b, fr_h_unclipped=hu, fr_h_eff=h, fr_at_hmin=(hu <= lo) * 1., fr_at_hmax=(hu >= hi) * 1.,
                     fr_requested=alpha * fr.distance(R, Tn))
        else:
            Rn = R
        return Tn, Rn, dict(s, teacher_step_maxabs=jnp.abs(Rn - R).max())
    return T, R, iterate


def fr_diagnostics():
    """D_FR student step, teacher step, separation before / after the teacher update (one jitted call, after the step)."""
    return jax.jit(lambda T, R, Tn, Rn: dict(fr_student_step=fr.distance(T, Tn), fr_teacher_step=fr.distance(R, Rn),
                                             fr_sep_before=fr.distance(R, Tn), fr_sep_after=fr.distance(Rn, Tn)))


class Assignment:
    """metrics.Metrics.assignment on the training stream (filtering posteriors f_{t+1}, t >= 0), from EMPacked.infer."""

    def __init__(self, E, P):
        self.E, self.L = E, E.L; self.pos = np.asarray(P["pos"]); co = np.asarray(P["clone_obs"]); sym = np.asarray(P["sym_of_pos"])
        self.co = co; self.blocks = [(np.flatnonzero(co == s), np.flatnonzero(sym == s)) for s in np.unique(co)]
        ps = np.bincount(self.pos[1:], minlength=len(sym)) / (len(self.pos) - 1); self.H_x = {}; self.H_SX = 0.
        for I, Sx in self.blocks:
            px = ps[Sx].sum(); q = ps[Sx] / px; h = float(-(q[q > 0] * np.log(q[q > 0])).sum())
            self.H_x[int(co[I][0])] = h; self.H_SX += px * h
        self._fnext = jax.jit(lambda T: (lambda I: I["p"] / jnp.exp(I["logc"])[:, None])(E.infer(T)))

    def __call__(self, T):
        fn = np.asarray(self._fnext(jnp.asarray(T))); L = self.L; K = len(self.co)
        J = np.zeros((K, int(self.pos.max()) + 1)); cells = self.pos[1:]
        for m in range(L.M):
            ok = L.vdst[:, m]; np.add.at(J, (L.dst[ok, m], cells[ok]), fn[ok, m])
        J /= len(cells)
        I_tot, eff, unused, per = 0., {}, 0, {}
        for I, Sx in self.blocks:
            B = J[np.ix_(I, Sx)]; px = B.sum()
            if px <= 0:
                continue
            Bn = B / px; oz = Bn.sum(1); os_ = Bn.sum(0); m = Bn > 0
            Ix = float((Bn[m] * np.log(Bn[m] / np.outer(oz, os_)[m])).sum()); I_tot += px * Ix
            s = int(self.co[I][0]); h = -(oz[oz > 0] * np.log(oz[oz > 0])).sum(); eff[s] = float(np.exp(h))
            per[s] = Ix / self.H_x[s] if self.H_x[s] > 0 else None; unused += int((oz < 0.1 / len(I)).sum())
        return dict(I_norm=I_tot / self.H_SX, I_norm_per_symbol=per, eff_clones_per_symbol=eff, near_unused=unused)


def save(path, **arrays):
    tmp = path.with_name("." + path.name + ".tmp.npz"); np.savez(tmp, **arrays); os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--problem", required=True); p.add_argument("--arm", required=True)
    p.add_argument("--iterations", type=int, default=20000); p.add_argument("--stats", default="gemm")
    p.add_argument("--latest-every", type=int, default=500)
    args = p.parse_args()
    pd = Path(args.problem).resolve(); P = dict(np.load(pd / "problem.npz")); cfg = run_config(args.arm)
    d = pd / "runs" / args.arm; d.mkdir(parents=True, exist_ok=True)
    L = ec.layout(P["x"], P["a"], P["clone_obs"]); E = ec.EMPacked(L, kappa=KAPPA, stats=args.stats); n = E.n
    retain = sorted(set(k for k in RETAIN if k <= args.iterations) | {args.iterations})
    config = dict(arm=args.arm, **cfg, kappa=KAPPA, iterations=args.iterations, transitions=n, observations=len(P["x"]),
                  problem=str((pd / "problem.npz").resolve()), implementation="em_core.EMPacked", stats=args.stats,
                  initial_student="T0 = softmax(initial_logits(seed, 4, K))", initial_teacher="T_0" if cfg["teacher"] in ("ema", "geo", "movement", "fr_step_arith") + FR_RULES + ADAPTIVE else cfg["teacher"],
                  ema_space="probability", ema_rule="R <- beta R + (1 - beta) T_new after every EM iteration",
                  initial_state="uniform over C(x_0), fixed", float="float64", jax=jax.__version__, retained=retain,
                  convergence=dict(tol=TOL, patience=PATIENCE, quantity="max(|T_{k+1} - T_k|, |R_{k+1} - R_k|)"))
    (d / "config.json").write_text(json.dumps(config, indent=1))
    T, R, iterate = build(E, P, cfg); A = Assignment(E, P)
    start, state = 0, dict(streak=0, converged_at=None, fr_cum_student=0., fr_cum_teacher=0., cum_log2_retention=0.)
    diag = fr_diagnostics() if cfg["fr_log"] else None
    if (d / "latest.npz").exists():
        z = np.load(d / "latest.npz"); start = int(z["iteration"]); T, R = jnp.asarray(z["T"]), jnp.asarray(z["R"])
        state = dict(state, **json.loads(str(z["state"])))
        for f in ("history.jsonl", "assignment.jsonl"):
            if (d / f).exists():
                keep = []
                for l in (d / f).read_text().splitlines():
                    try:                                         # a line cut short by an interruption is dropped
                        if json.loads(l)["iteration"] < start:
                            keep.append(l)
                    except (json.JSONDecodeError, KeyError):
                        pass
                (d / f).write_text("".join(l + "\n" for l in keep))
    t0 = time.perf_counter(); comp = iterate.lower(T, R).compile(); compile_s = time.perf_counter() - t0
    hist = (d / "history.jsonl").open("a"); asg = (d / "assignment.jsonl").open("a")
    started = time.perf_counter()

    def keep(k, T, R):
        save(d / f"iteration={k}.npz", T=np.asarray(T), R=np.asarray(R), iteration=k)
        asg.write(json.dumps(dict(iteration=k, **A(T))) + "\n"); asg.flush()

    if start == 0:
        keep(0, T, R)
    else:                                                    # a resumed run: restore assignment rows of retained checkpoints <= start
        done_rows = {json.loads(l)["iteration"] for l in (d / "assignment.jsonl").read_text().splitlines() if l.strip()} \
            if (d / "assignment.jsonl").exists() else set()
        for k in retain:
            if k <= start and k not in done_rows and (d / f"iteration={k}.npz").exists():
                asg.write(json.dumps(dict(iteration=k, **A(np.load(d / f"iteration={k}.npz")["T"]))) + "\n")
        asg.flush()
    for k in range(start, args.iterations):
        Tn, Rn, s = comp(T, R)
        rec = {key: float(v) for key, v in s.items()}; rec.update(iteration=k, seconds=time.perf_counter() - started)
        if diag is not None:
            g = {key: float(v) for key, v in diag(T, R, Tn, Rn).items()}
            state["fr_cum_student"] += g["fr_student_step"]; state["fr_cum_teacher"] += g["fr_teacher_step"]
            rec.update(g, fr_cum_student=state["fr_cum_student"], fr_cum_teacher=state["fr_cum_teacher"])
            if cfg["teacher"] == "ema":
                rec["fr_lambda"] = 1 - cfg["beta"]
            if cfg["teacher"] == "movement":                   # cumulative EMA retention prod beta_t (as log2), memory 1 / (1 - beta_t)
                state["cum_log2_retention"] += float(np.log2(rec["fr_beta"]))
                rec.update(cum_log2_retention=state["cum_log2_retention"], effective_memory=1. / max(1. - rec["fr_beta"], 1e-300))
        if not np.isfinite(rec["nll"]):
            raise FloatingPointError(f"non-finite objective at iteration {k}")
        hist.write(json.dumps(rec) + "\n")
        if state["converged_at"] is None:
            if max(rec["step_maxabs"], rec["teacher_step_maxabs"]) < TOL:
                state["streak"] += 1
                if state["streak"] == PATIENCE:
                    state["converged_at"] = k - PATIENCE + 1
                    save(d / "converged.npz", T=np.asarray(T), R=np.asarray(R), iteration=k,
                         first_converged_iteration=state["converged_at"])
            else:
                state["streak"] = 0
        T, R = Tn, Rn
        if k + 1 in retain:
            keep(k + 1, T, R); hist.flush()
        elif cfg.get("dense") and k + 1 in cfg["dense"]:
            (d / "dense").mkdir(exist_ok=True); save(d / "dense" / f"iteration={k + 1}.npz", T=np.asarray(T), R=np.asarray(R), iteration=k + 1)
        if (k + 1) % args.latest_every == 0 or k + 1 == args.iterations:
            hist.flush(); save(d / "latest.npz", T=np.asarray(T), R=np.asarray(R), iteration=k + 1, state=json.dumps(state))
    hist.close(); asg.close()
    (d / "done.json").write_text(json.dumps(dict(iterations=args.iterations, compile_seconds=compile_s,
                                                 train_seconds=time.perf_counter() - started, resumed_from=start,
                                                 converged_at=state["converged_at"]), indent=1))


if __name__ == "__main__":
    main()
