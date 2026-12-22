"""Exploratory, evaluation-only: native sum-product planning with frozen CSCG student tensors.

Standalone (not part of room_eval / the sweep). Reuses calibration_methods_smoke/calib_study.py (walk loading, the
carried causal filter, soft co-occurrence) for filtering and method-C calibration.

PLANNER (no ground truth, no calibration map):
  b_0 = f[t_s]  (carried causal filter through t_s)
  L_g(i) = P(x[t_g : t_g+C] | z_{t_g} = i, a)  by ordinary backward inference (normalised per step; includes x[t_g])
  T_bar = sum_a pi(a) T[a],  pi = 1/A;  B[m] = T_bar^m L_g (normalised)   -- m steps remaining after the next action
  step k of horizon H: score(a) = pi(a) b_k T[a] B[H-k-1];  P(a | ...) = score / sum;  a_k = argmax (lowest index on ties)
  b_{k+1} = b_k T[a_k]  (unconditioned predictive belief);  J_H = b_H . L_g
  autonomous proposal = argmax_H J_H (first, i.e. shortest, on exact ties)
EVALUATION (after planning): p_H = b_H D (method C soft map, calibration walk 0, unknown column kept);
  execute actions from the true start in the ground-truth dynamics; optimal path length by BFS on the true graph.
"""
from __future__ import annotations

import itertools
import json
import resource
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

ROOT = next(_p for _p in Path(__file__).resolve().parents if (_p / "pyproject.toml").exists())
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "results/diagnostics/calibration_methods_smoke"))
import calib_study as cs  # noqa: E402  (sets paths, chdir to ROOT)

N_PROB, GAP, CTX, HMAX, SEED, CAL = 32, 8, 50, 6, 20261222, 0
CAP = cs.CAP
MODELS = [("GT", "L23_n10000", a) for a in ("nll", "hl040", "hl080")] + \
         [("GT2", "L23_GT2_n10000", a) for a in ("nll", "hl005", "hl010", "hl020", "hl040", "hl080")]


class ImpossibleEvidence(ValueError):
    pass


# ------------------------------------------------------------------ planner (sees only T, emissions and sensory data)
def emissions(clone_obs):
    E = np.zeros((int(clone_obs.max()) + 1, len(clone_obs))); E[clone_obs, np.arange(len(clone_obs))] = 1; return E


def goal_likelihood(T, E, xs, acts):
    """L(i) = P(xs[0:] | z_0 = i, acts[1:]) up to a positive constant; acts[t] = action into xs[t]."""
    beta = E[xs[-1]].astype(float)
    for t in range(len(xs) - 2, -1, -1):
        beta = E[xs[t]] * (T[acts[t + 1]] @ beta); s = beta.sum()
        if not s > 0:
            raise ImpossibleEvidence(f"goal evidence has zero likelihood at offset {t}")
        beta = beta / s
    return beta


def goal_messages(T, L, hmax=HMAX):
    Tbar = T.mean(0); B = [L / L.sum()]
    for _ in range(hmax - 1):
        v = Tbar @ B[-1]; B.append(v / v.sum())
    return B


def plan(T, b0, B, H):
    A = T.shape[0]; b = b0.copy(); acts, probs = [], []; unreach = 0
    for k in range(H):
        m = B[H - k - 1]; s = np.array([(1.0 / A) * (b @ T[a] @ m) for a in range(A)])
        if not s.sum() > 0:                       # goal evidence unreachable in the remaining steps under this model
            unreach += 1; p = np.full(A, np.nan); a = 0   # shared convention: lowest action index; probabilities undefined
        else:
            p = s / s.sum(); a = int(np.argmax(p))
        acts.append(a); probs.append(p); b = b @ T[a]
    return dict(actions=acts, probs=np.array(probs), b=b, J=float(b @ B[0]), unreachable_steps=unreach)


def plan_problem(T, E, b0, gx, ga):
    L = goal_likelihood(T, E, gx, ga); B = goal_messages(T, L)
    plans = {H: plan(T, b0, B, H) for H in range(1, HMAX + 1)}
    Js = [plans[H]["J"] for H in range(1, HMAX + 1)]
    return plans, int(np.argmax(Js)) + 1, L


# ------------------------------------------------------------------ evaluation-side helpers (ground truth allowed)
def soft_map(f_cal, cells_cal, n):
    C = cs.soft_cooccurrence(f_cal, cells_cal, n); col = C.sum(1); D = np.zeros((C.shape[0], n + 1))
    D[col > 0, :n] = C[col > 0] / col[col > 0, None]; D[col == 0, n] = 1; return D


def bfs(nxt, s, g):
    if s == g:
        return 0
    seen, q = {s: 0}, deque([s])
    while q:
        u = q.popleft()
        for a in range(nxt.shape[0]):
            v = int(nxt[a, u])
            if v not in seen:
                seen[v] = seen[u] + 1
                if v == g:
                    return seen[v]
                q.append(v)
    return None


def execute(nxt, s, acts):
    for a in acts:
        s = int(nxt[a, s])
    return s


def problems(x, inc, rng):
    """(walk, t_s) chosen uniformly; uses only lengths, never cells."""
    L = x.shape[1]; out = []
    for _ in range(N_PROB):
        w = int(rng.integers(1, x.shape[0])); ts = int(rng.integers(0, L - GAP - CTX)); out.append((w, ts))
    return out


def starting_beliefs(T, co, x, inc, probs):
    walks = sorted({w for w, _ in probs}); out = {}
    for c0 in range(0, len(walks), 8):
        ws = walks[c0:c0 + 8]; tmax = max(ts for w, ts in probs if w in ws) + 1
        F = cs.filters(T, co, x[ws, :tmax], inc[ws, :tmax])
        for w, ts in probs:
            if w in ws:
                out[(w, ts)] = F[ws.index(w), ts].copy()
    return out


def run_model(T, co, x, inc, cells, nxt, probs, n, scramble_cells=False):
    E = emissions(co); D = soft_map(cs.filters(T, co, x[CAL][None], inc[CAL][None])[0], cells[CAL], n)
    b0s = starting_beliefs(T, co, x, inc, probs); rows = []; checks = dict(belief_dev=0., prob_dev=0.)
    for w, ts in probs:
        tg = ts + GAP
        plans, Hauto, L = plan_problem(T, E, b0s[(w, ts)], x[w, tg:tg + CTX + 1], inc[w, tg:tg + CTX + 1])
        s0, g = int(cells[w, ts]), int(cells[w, tg]); opt = bfs(nxt, s0, g); r = dict(walk=w, t_s=ts, start=s0, goal=g, opt=opt, H_auto=Hauto)
        for H, p in plans.items():
            pH = p["b"] @ D; end = execute(nxt, s0, p["actions"])
            checks["belief_dev"] = max(checks["belief_dev"], abs(p["b"].sum() - 1)); checks["prob_dev"] = max(checks["prob_dev"], float(np.nan_to_num(np.abs(p["probs"].sum(1) - 1), nan=0).max()))
            r[H] = dict(actions=p["actions"], J=p["J"], p_goal=float(pH[g]), unknown=float(pH[-1]), success=end == g, b=p["b"], unreachable_steps=p["unreachable_steps"],
                        probs=p["probs"].round(6).tolist(), phys=pH)
        rows.append(r)
    return rows, checks, D


def summarise(rows):
    H = range(1, HMAX + 1)
    feas = [r for r in rows if r["opt"] is not None and 1 <= r["opt"] <= HMAX]
    far = [r for r in rows if r["opt"] is not None and r["opt"] > HMAX]; same = [r for r in rows if r["opt"] == 0]

    def block(rs):
        if not rs:
            return None
        out = {}
        for h in H:
            pg = np.array([r[h]["p_goal"] for r in rs])
            out[h] = dict(success=float(np.mean([r[h]["success"] for r in rs])), p_goal=float(pg.mean()),
                          zero=int((pg <= 0).sum()), nll_bits=float(-np.log2(pg).mean()) if (pg > 0).all() else float("inf"),
                          unknown=float(np.mean([r[h]["unknown"] for r in rs])),
                          J=float(np.mean([r[h]["J"] for r in rs])), model_unreachable_plans=int(sum(r[h]["unreachable_steps"] > 0 for r in rs)))
        au = [r[r["H_auto"]] for r in rs]; succ = [r for r, a in zip(rs, au) if a["success"]]
        pg = np.array([a["p_goal"] for a in au])
        out["auto"] = dict(success=float(np.mean([a["success"] for a in au])), p_goal=float(pg.mean()), zero=int((pg <= 0).sum()),
                           nll_bits=float(-np.log2(pg).mean()) if (pg > 0).all() else float("inf"),
                           imp_fallback=float(np.mean([a["success"] and r["H_auto"] < GAP for r, a in zip(rs, au)])),
                           ratio_sp=float(np.mean([r["H_auto"] / r["opt"] for r in succ if r["opt"]])) if any(r["opt"] for r in succ) else None,
                           H_chosen=np.bincount([r["H_auto"] for r in rs], minlength=HMAX + 1)[1:].tolist(),
                           chose_optimal_length=float(np.mean([r["H_auto"] == r["opt"] for r in rs])))
        short = [min((h for h in H if r[h]["success"]), default=None) for r in rs]
        out["evaluator_shortest_success"] = dict(found=float(np.mean([s is not None for s in short])),
                                                 ratio_sp=float(np.mean([s / r["opt"] for s, r in zip(short, rs) if s and r["opt"]])) if any(s and r["opt"] for s, r in zip(short, rs)) else None)
        return out
    return dict(n_feasible=len(feas), n_beyond_horizon=len(far), n_start_equals_goal=len(same),
                feasible=block(feas), beyond_horizon=block(far), start_equals_goal=block(same))


# ------------------------------------------------------------------ sanity checks
def sanity(x, inc, cells, nxt, probs, n, sym):
    res = {}; rng = np.random.default_rng(1)
    # 2. positive rescaling of the backward messages leaves action probabilities unchanged
    T = rng.dirichlet(np.ones(5), size=(3, 5)); b0 = rng.dirichlet(np.ones(5)); L = rng.random(5)
    B = goal_messages(T, L, 4); B2 = [m * c for m, c in zip(B, rng.uniform(0.01, 100, len(B)))]
    res["rescaling_max_prob_diff"] = float(max(np.abs(plan(T, b0, B, H)["probs"] - plan(T, b0, B2, H)["probs"]).max() for H in (1, 2, 3, 4)))
    # 3. exhaustive marginalisation over states and actions on a tiny model
    K, A = 3, 2; T = rng.dirichlet(np.ones(K), size=(A, K)); b0 = rng.dirichlet(np.ones(K)); L = rng.random(K); worst = 0.
    for H in (1, 2, 3):
        p = plan(T, b0, goal_messages(T, L, H), H); b = b0.copy()
        for k in range(H):
            ex = np.zeros(A)
            for a0 in range(A):
                for rest in itertools.product(range(A), repeat=H - k - 1):
                    seq = (a0,) + rest
                    for zs in itertools.product(range(K), repeat=len(seq) + 1):
                        pr = b[zs[0]] * L[zs[-1]] * (1 / A) ** len(seq)
                        for t, a in enumerate(seq):
                            pr *= T[a, zs[t], zs[t + 1]]
                        ex[a0] += pr
            worst = max(worst, float(np.abs(ex / ex.sum() - p["probs"][k]).max())); b = b @ T[p["actions"][k]]
    res["exhaustive_max_prob_diff"] = worst
    # 4. true model vs exactly duplicated true model (planner + soft physical evaluation)
    Tt = np.zeros((nxt.shape[0], n, n)); a_, s_ = np.indices(nxt.shape); Tt[a_, s_, nxt] = 1
    dup = np.repeat(np.arange(n), 2); Td = Tt[:, dup][:, :, dup] / 2
    rt, ct, Dt = run_model(Tt, sym, x, inc, cells, nxt, probs, n); rd, cd, Dd = run_model(Td, sym[dup], x, inc, cells, nxt, probs, n)
    res["true_vs_duplicated"] = dict(
        max_action_prob_diff=float(max(np.nan_to_num(np.abs(np.array(a[h]["probs"]) - np.array(b[h]["probs"])), nan=0).max() for a, b in zip(rt, rd) for h in range(1, HMAX + 1))),
        max_physical_dist_diff=float(max(np.abs(a[h]["phys"] - b[h]["phys"]).max() for a, b in zip(rt, rd) for h in range(1, HMAX + 1))),
        max_goal_prob_diff=float(max(abs(a[h]["p_goal"] - b[h]["p_goal"]) for a, b in zip(rt, rd) for h in range(1, HMAX + 1))),
        same_actions=all(a[h]["actions"] == b[h]["actions"] for a, b in zip(rt, rd) for h in range(1, HMAX + 1)),
        same_success=all(a[h]["success"] == b[h]["success"] for a, b in zip(rt, rd) for h in range(1, HMAX + 1)),
        same_auto_H=all(a["H_auto"] == b["H_auto"] for a, b in zip(rt, rd)))
    # 5. deliberately impure correspondence lowers the soft goal probability
    imp = {}
    for eps in (0.0, 0.1, 0.3, 0.5):
        Dm = Dt.copy(); Dm[:, :n] = (1 - eps) * Dt[:, :n] + eps * np.roll(Dt[:, :n], 1, axis=1)
        imp[eps] = float(np.mean([(r[h]["b"] @ Dm)[r["goal"]] for r in rt for h in range(1, HMAX + 1)]))
    res["impure_mapping_goal_prob"] = imp
    # 6. planning never sees ground truth: scrambling the cell labels changes nothing the planner outputs
    sc = cells.copy(); sc[1:] = np.random.default_rng(7).permutation(n)[cells[1:]]
    r1 = rt; r2, _, _ = run_model(Tt, sym, x, inc, sc, nxt, probs, n)
    res["planner_independent_of_ground_truth"] = all(a[h]["actions"] == b[h]["actions"] and a[h]["J"] == b[h]["J"] for a, b in zip(r1, r2) for h in range(1, HMAX + 1)) and all(a["H_auto"] == b["H_auto"] for a, b in zip(r1, r2))
    # 7. impossible goal evidence is detected (true model, an observation sequence the room cannot produce)
    w, ts = probs[0]; gx = x[w, ts + GAP:ts + GAP + CTX + 1].copy(); ga = inc[w, ts + GAP:ts + GAP + CTX + 1]
    gx[1] = (gx[1] + 1) % (sym.max() + 1)
    while True:
        try:
            goal_likelihood(Tt, emissions(sym), gx, ga); gx[1] = (gx[1] + 1) % (sym.max() + 1)
            if gx[1] == x[w, ts + GAP + 1]:
                res["impossible_evidence_detected"] = None; break
        except ImpossibleEvidence as e:
            res["impossible_evidence_detected"] = str(e); break
    res["true_model_success_feasible"] = summarise(rt)["feasible"]
    return res, rt, rd


def main(models):
    t0 = time.perf_counter(); x, inc, cells, T_cell, n, source = cs.load_walks();
    walks, gt, _ = cs.re_.walk_context(23, str(CAP)); Tgt = np.asarray(gt["T_GT"]); assert np.all((Tgt > 0).sum(-1) == 1)
    nxt = Tgt.argmax(-1); sym = np.asarray(np.load(CAP / "L23_n10000/seed=0/problem.npz")["sym_of_pos"])
    probs = problems(x, inc, np.random.default_rng(SEED))
    out = dict(setup=dict(problems=N_PROB, seed=SEED, gap=GAP, goal_context=CTX, horizons=list(range(1, HMAX + 1)), calibration_walk=CAL,
                          walk_cache=source, problems_list=probs), models={})
    ts = time.perf_counter(); san, rt, rd = sanity(x, inc, cells, nxt, probs, n, sym); out["sanity"] = san
    out["sanity"]["seconds"] = time.perf_counter() - ts; print("sanity", json.dumps({k: v for k, v in san.items() if k != "true_model_success_feasible"}, default=str), flush=True)
    per_problem = {"true model": rt, "duplicated true model": rd}
    out["models"]["true model"] = summarise(rt); out["models"]["duplicated true model"] = summarise(rd)
    for alloc, d, arm in models:
        tm = time.perf_counter(); base = CAP / d / "seed=0"
        co = np.asarray(np.load(base / "problem.npz")["clone_obs"]); T = np.load(base / f"runs/{arm}/iteration=20000.npz")["T"].astype(np.float64)
        rows, checks, _ = run_model(T, co, x, inc, cells, nxt, probs, n)
        s = summarise(rows); s["checks"] = checks; s["seconds"] = time.perf_counter() - tm; out["models"][f"{alloc} {arm}"] = s
        per_problem[f"{alloc} {arm}"] = rows
        f = s["feasible"]; print(alloc, arm, f"{s['seconds']:.1f}s", "feasible", s["n_feasible"], "beyond", s["n_beyond_horizon"], "same", s["n_start_equals_goal"],
                                 "succ/H", [round(f[h]["success"], 2) for h in range(1, HMAX + 1)], "pgoal/H", [round(f[h]["p_goal"], 3) for h in range(1, HMAX + 1)],
                                 "auto", {k: f["auto"][k] for k in ("success", "p_goal", "imp_fallback", "ratio_sp", "H_chosen")}, checks, flush=True)
    out["runtime_seconds"] = time.perf_counter() - t0; out["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    for k, rows in per_problem.items():
        for r in rows:
            for h in range(1, HMAX + 1):
                r[h].pop("phys", None); r[h].pop("b", None)
            r.pop("_b", None)
    (OUT / "results.json").write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))
    (OUT / "per_problem.json").write_text(json.dumps(per_problem, default=lambda o: o.tolist() if hasattr(o, "tolist") else bool(o) if isinstance(o, np.bool_) else float(o)))
    print("runtime", round(out["runtime_seconds"], 1), "s; peak RSS", round(out["peak_rss_mb"]), "MB", flush=True)


if __name__ == "__main__":
    sel = sys.argv[1] if len(sys.argv) > 1 else "all"
    main(MODELS if sel == "all" else [m for m in MODELS if f"{m[0]} {m[2]}" in sel.split(",")])
