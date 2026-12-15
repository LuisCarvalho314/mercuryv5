"""Does the evolving teacher guide the student? Reference landscapes, a ground-truth (oracle) latent objective, moving
in-plane minima and gradient / curvature comparisons, on the fixed joint PCA plane of the seed-0 NLL and JEPA runs.

Ground truth. The level-23 training stream (cardinal-distance sensor) has a paired cartesian-sensor stream (same seed,
actions and collisions), whose observations are the agent's cell. Every symbol has exactly as many clones as cells
(1,1,6,1,3,1,6,3,18 -> 40), so a clone <-> cell bijection exists up to a permutation within each symbol. A mapping pi
is fixed by Hungarian matching of a reference student's smoothed posterior against the true cells; sensitivity uses
the other run's mapping, the initial-parameter mapping and random within-symbol permutations. Oracle targets:
  hard     one-hot on pi(cell_t)                                  (full-state supervision)
  smooth   smoothed posterior under the true model T_true (in clone coordinates via pi)  (Bayes-optimal teacher)
  filter   filtering posterior under the true model     (best achievable causal posterior; latent KL = 0 at T_true)
The latent KL compares a target with the student's FILTERING posterior p(z_t | x_<=t), so with the hard target the
irreducible floor is -mean log p_true(cell_t | x_<=t) (> 0 whenever the history does not identify the cell).

Stages (jax env; outputs under results/diagnostics/jepa_landscape_l23/evolution/guidance/)
  oracle                  mappings, T_true, oracle targets, floors                    -> oracle.npz, oracle.json
  plane --run R           joint PC1-2 plane: self-smoothing targets (student t's own smoothed posterior) for all 28
                          checkpoints, and (nll job) all oracle targets             -> plane_R.npz
  minima --run R          in-plane minima of latent and NLL+latent for every evolving / fixed / oracle target: grid
                          argmin, then continuous refinement on the plane (L-BFGS-B, exact gradients)  -> minima_R.npz
  checkpoints --run R     every actual checkpoint: losses under all references, gradients, cosines, Adam / step
                          alignment, oracle descent rates, posterior quality, HVP curvature   -> checkpoints_R.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax_landscape as jl  # noqa: E402
import jax_landscape_evolution as ev  # noqa: E402
import jax_landscape_geometry as jg  # noqa: E402

G = ev.EVO / "guidance"
REF_ITS = (250, 5000)


def ckpt(run, it):
    return dict(np.load(jl.MECH / "runs" / run / "seed=0" / f"iteration={it}.npz"))


# =========================================================================== mappings and oracle targets
def cooccurrence(logpost, pos, n=40):
    """M[c, p] = sum_t q_t(c) [pos_t = p]."""
    M = np.zeros((n, n)); np.add.at(M.T, pos, np.exp(logpost)); return M


def hungarian(M, clone_obs, sym_of_pos):
    from scipy.optimize import linear_sum_assignment
    pi = np.full(len(clone_obs), -1)                      # pi[c] = cell
    for s in np.unique(clone_obs):
        cs, ps = np.where(clone_obs == s)[0], np.where(sym_of_pos == s)[0]
        r, c = linear_sum_assignment(-M[np.ix_(cs, ps)]); pi[cs[r]] = ps[c]
    assert (np.sort(pi) == np.arange(len(pi))).all()
    return pi


def quality(logpost, pos):
    """Mapping-invariant agreement of a posterior with the true cells: soft purity sum_c max_p M / T, and I(clone; cell) bits."""
    M = cooccurrence(logpost, pos); J = M / M.sum(); pc, pp = J.sum(1, keepdims=True), J.sum(0, keepdims=True); m = J > 0
    return float(M.max(1).sum() / M.sum()), float((J[m] * np.log2(J[m] / (pc @ pp)[m])).sum())


def stage_oracle(args):
    jax = jl.jd.setup(); import jax.numpy as jnp
    from jax_hessian import objectives
    D = np.load(ev.EVO / "train_positions.npz"); pos, sym_of_pos = D["pos"], D["sym_of_pos"]
    P = dict(np.load(jl.MECH / "problems" / "nll_seed=0.npz")); x, a = P["x"], P["a"]; clone_obs = P["clone_obs"]
    assert all(sym_of_pos[p] == s for p, s in zip(pos, x))
    nll, latent, smooth = objectives(P)
    # true transition model over cells (empirical counts of the deterministic environment on this stream)
    N = np.zeros((4, 40, 40)); np.add.at(N, (a, pos[:-1], pos[1:]), 1)
    seen = N.sum(-1) > 0; det = float(((N.max(-1) == N.sum(-1)) | ~seen).mean())
    Tc = np.where(seen[..., None], N / np.maximum(N.sum(-1, keepdims=True), 1), np.eye(40)[None])
    # mappings
    post = lambda W: np.asarray(smooth(jax.nn.log_softmax(jnp.asarray(W), -1))[1])           # noqa: E731
    maps = {"jepa5000": hungarian(cooccurrence(post(ckpt("jepa", 5000)["W"]), pos), clone_obs, sym_of_pos),
            "nll5000": hungarian(cooccurrence(post(ckpt("nll", 5000)["W"]), pos), clone_obs, sym_of_pos),
            "init": hungarian(cooccurrence(post(P["W0"]), pos), clone_obs, sym_of_pos)}
    rng = np.random.default_rng(0)
    for k in range(args.n_random):
        pi = maps["jepa5000"].copy()
        for s in np.unique(clone_obs):
            cs = np.where(clone_obs == s)[0]; pi[cs] = pi[rng.permutation(cs)]
        maps[f"random{k}"] = pi
    targets, names, info = [], [], {"transition_rows_seen": int(seen.sum()), "transition_rows": int(seen.size), "deterministic_frac": det,
                                    "mapping_agreement": {}}
    for k in ("jepa5000", "nll5000", "init"):
        info["mapping_agreement"][k] = {j: float((maps[k] == maps[j]).mean()) for j in ("jepa5000", "nll5000", "init")}
    mask = jl.jd.make_mask(clone_obs, int(P["n_sym"]))
    for mname, pi in maps.items():
        inv = np.argsort(pi)                              # inv[cell] = clone
        Tclone = Tc[:, pi][:, :, pi]                      # Tclone[a, c, c2] = Tc[a, pi(c), pi(c2)]
        lT = np.log(np.maximum(Tclone, 1e-300))
        al, sm = smooth(jnp.asarray(lT))
        hard = np.full((len(x), 40), -np.inf); hard[np.arange(len(x)), inv[pos]] = 0.
        for tname, lq in (("hard", hard), ("smooth", np.asarray(sm)), ("filter", np.asarray(al))):
            if mname.startswith("random") and tname != "hard":
                continue
            targets.append(lq); names.append(f"{mname}:{tname}")
        if mname == "jepa5000":
            # floors: the true model's own latent losses and NLL (best achievable by any student in this model class)
            f_true = float(nll(jnp.asarray(lT)))
            info["true_model"] = {"nll": f_true, **{f"latent_{t}": float(latent(jnp.asarray(lT), jnp.asarray(q)))
                                                    for t, q in (("hard", hard), ("smooth", np.asarray(sm)), ("filter", np.asarray(al)))}}
            info["oracle_posterior_quality"] = {t: quality(np.asarray(q), pos) for t, q in (("smooth", sm), ("filter", al))}
    G.mkdir(parents=True, exist_ok=True)
    np.savez(G / "oracle.npz", targets=np.stack(targets), names=np.array(names), pos=pos, T_cells=Tc,
             **{f"map_{k}": v for k, v in maps.items()})
    (G / "oracle.json").write_text(json.dumps(info, indent=1)); print(json.dumps(info, indent=1))


# =========================================================================== shared helpers
class Ctx:
    def __init__(self, run):
        self.jax = jax = jl.jd.setup(); import jax.numpy as jnp
        from jax_hessian import objectives
        self.jnp = jnp; self.run = run; self.Lt = ev.Light(run)
        P = dict(np.load(jl.MECH / "problems" / f"{run}_seed=0.npz")); self.nll, self.latent, self.smooth = objectives(P)
        self.its = ev.its_of(run); self.Q = jg.Qmat()
        Pz = np.load(ev.EVO / "pca.npz"); self.mu, self.P2 = Pz["equal_joint_mu"], Pz["equal_joint_P"][:, :2]
        self.Pz = Pz
        O = np.load(G / "oracle.npz"); self.onames = [str(s) for s in O["names"]]; self.otargets = O["targets"]; self.pos = O["pos"]
        lat = lambda W, lq: self.latent(jax.nn.log_softmax(W, -1), lq)                       # noqa: E731
        self.vg_lat = jax.jit(jax.value_and_grad(lat)); self.vg_nll = jax.jit(jax.value_and_grad(lambda W: self.nll(jax.nn.log_softmax(W, -1))))
        self.hvp_lat = jax.jit(lambda W, lq, v: jax.jvp(lambda w: jax.grad(lat)(w, lq), (W,), (v,))[1])
        self.hvp_nll = jax.jit(lambda W, v: jax.jvp(jax.grad(lambda w: self.nll(jax.nn.log_softmax(w, -1))), (W,), (v,))[1])
        self.post = jax.jit(lambda W: self.smooth(jax.nn.log_softmax(W, -1)))

    def self_target(self, W):
        return self.post(self.jnp.asarray(W))[1]

    def teacher_target(self, run, it):
        return self.Lt.lq(ckpt(run, it)["teacher"])

    def W_of(self, z):
        return (self.Q @ z).reshape(4, 40, 40)

    def refs(self):
        """Fixed reference targets: frozen teachers of both runs at 250 / 5000 and the oracle targets (main mapping)."""
        R = {f"{r}_teacher@{i}": self.teacher_target(r, i) for r in ("nll", "jepa") for i in REF_ITS}
        for t in ("hard", "smooth", "filter"):
            R[f"oracle_{t}"] = self.jnp.asarray(self.otargets[self.onames.index(f"jepa5000:{t}")])
        return R


# =========================================================================== plane
def stage_plane(args):
    t0 = time.perf_counter(); C = Ctx(args.run)
    old = np.load(ev.EVO / "pcaplane" / "equal_joint_pc1-2" / f"{args.run}.npz"); ga, gb = old["a"], old["b"]
    A, B = np.meshgrid(ga, gb, indexing="ij")
    Zs = C.mu[None] + A.ravel()[:, None] * C.P2[:, 0][None] + B.ravel()[:, None] * C.P2[:, 1][None]
    Ws = (Zs @ C.Q.T).reshape(-1, 4, 40, 40)
    names = [f"self@{i}" for i in C.its]; LQ = [C.self_target(ckpt(args.run, i)["W"]) for i in C.its]
    if args.run == "nll":
        names += [f"oracle:{n}" for n in C.onames if not n.startswith("random")]
        LQ += [C.jnp.asarray(C.otargets[C.onames.index(n.split(":", 1)[1])]) for n in names[len(C.its):]]
    LQ = C.jnp.stack(LQ)
    a_ref, b_ref = C.Lt.eval(Ws[:2], LQ[-1]); a_m, b_m = C.Lt.eval_multi(Ws[:2], LQ)
    assert np.allclose(b_ref, b_m[:, -1], rtol=1e-8, atol=1e-12) and np.allclose(a_ref, a_m, rtol=1e-9)
    nll_s, lat = C.Lt.eval_multi(Ws, LQ)
    assert np.allclose(nll_s.reshape(A.shape), old["nll"], rtol=1e-9, atol=1e-12)
    G.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(G / f"plane_{args.run}.npz", a=ga, b=gb, names=np.array(names), lat=lat.T.reshape(len(names), *A.shape))
    print("plane", args.run, len(names), f"{time.perf_counter() - t0:.0f}s")


# =========================================================================== minima
def stage_minima(args):
    from scipy.optimize import minimize
    t0 = time.perf_counter(); C = Ctx(args.run); run = args.run
    old = np.load(ev.EVO / "pcaplane" / "equal_joint_pc1-2" / f"{run}.npz"); ga, gb = old["a"], old["b"]; NLLg = old["nll"]
    new = np.load(G / f"plane_{run}.npz"); onl = np.load(G / "plane_nll.npz")
    surf = {f"ema@{i}": old["lat"][k] for k, i in enumerate(C.its)}
    surf.update({str(n): new["lat"][k] for k, n in enumerate(new["names"]) if str(n).startswith("self@")})
    surf.update({str(n): onl["lat"][k] for k, n in enumerate(onl["names"]) if str(n).startswith("oracle:")})
    tgt = {f"ema@{i}": (lambda i=i: C.teacher_target(run, i)) for i in C.its}
    tgt.update({f"self@{i}": (lambda i=i: C.self_target(ckpt(run, i)["W"])) for i in C.its})
    tgt.update({n: (lambda n=n: C.jnp.asarray(C.otargets[C.onames.index(n.split(":", 1)[1])])) for n in surf if n.startswith("oracle:")})
    # fixed frozen teachers of BOTH runs (references); their surfaces come from the other run's pcaplane file
    for r in ("nll", "jepa"):
        o = np.load(ev.EVO / "pcaplane" / "equal_joint_pc1-2" / f"{r}.npz"); itr = list(o["its"])
        for i in REF_ITS:
            surf[f"{r}_teacher@{i}"] = o["lat"][itr.index(i)]; tgt[f"{r}_teacher@{i}"] = (lambda r=r, i=i: C.teacher_target(r, i))
    P2, mu, Q = C.P2, C.mu, C.Q
    lo, hi = np.array([ga[0], gb[0]]), np.array([ga[-1], gb[-1]])
    out = {}
    for name, S in surf.items():
        if args.only and not any(name.startswith(o) for o in args.only):
            continue
        lq = tgt[name]()
        for obj, F in (("lat", S), ("jepa", S + NLLg)):
            i, j = np.unravel_index(np.argmin(F), F.shape); g0 = np.array([ga[i], gb[j]])
            on_edge = i in (0, len(ga) - 1) or j in (0, len(gb) - 1)

            def fg(c):
                W = C.jnp.asarray(C.W_of(mu + P2 @ c)); v, g = C.vg_lat(W, lq)
                if obj == "jepa":
                    v2, g2 = C.vg_nll(W); v, g = v + v2, g + g2
                return float(v), (Q.T @ np.asarray(g).ravel()) @ P2
            r = minimize(fg, g0, jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)), options=dict(maxiter=60))
            at_bound = bool(np.any(np.isclose(r.x, lo, atol=1e-6 * (hi - lo)) | np.isclose(r.x, hi, atol=1e-6 * (hi - lo))))
            out[f"{name}|{obj}"] = np.array([*g0, F[i, j], *r.x, r.fun, float(on_edge), float(at_bound), float(np.linalg.norm(r.jac)), r.nit])
        print(run, name, f"{time.perf_counter() - t0:.0f}s", flush=True)
    cols = np.array(["grid_a", "grid_b", "grid_f", "a", "b", "f", "grid_edge", "at_bound", "grad_norm", "nit"])
    prev = G / f"minima_{run}.npz"
    if args.only and prev.exists():
        P = np.load(prev); keep = {str(k): v for k, v in zip(P["keys"], P["vals"]) if str(k) not in out}; keep.update(out); out = keep
    np.savez(G / f"minima_{run}.npz", keys=np.array(list(out)), vals=np.stack(list(out.values())), cols=cols)


# =========================================================================== checkpoints
def stage_checkpoints(args):
    t0 = time.perf_counter(); run = args.run; C = Ctx(run); jnp = C.jnp; R = C.refs(); its = C.its
    Lz = {i: np.load(ev.EVO / "lanczos" / f"{run}_seed=0_it={i}.npz") for i in its}
    pcs = C.Pz["equal_joint_P"][:, :3]
    rows = []
    for k, it in enumerate(its):
        Cd = ckpt(run, it); W = jnp.asarray(Cd["W"])
        T = {"evolving": C.teacher_target(run, it), "self": C.self_target(Cd["W"]), **R}
        if k + 1 < len(its):
            T["next_teacher"] = C.teacher_target(run, its[k + 1])
        nv, gn = C.vg_nll(W); gn = np.asarray(gn).ravel()
        vals, grads = {"nll": float(nv)}, {"nll": gn}
        for n, lq in T.items():
            v, g = C.vg_lat(W, lq); vals[n] = float(v); grads[n] = np.asarray(g).ravel()
        grads["jepa_evolving"] = gn + grads["evolving"]
        for n in ("oracle_hard", "oracle_smooth", "jepa_teacher@5000"):
            grads[f"jepa_{n}"] = gn + grads[n]
        # actual Adam update and actual next displacement
        u = np.asarray(ev.jh.adam_update(Cd, (gn if run == "nll" else grads["jepa_evolving"]).reshape(4, 40, 40))).ravel()
        d_next = (np.asarray(ckpt(run, its[k + 1])["W"]) - Cd["W"]).ravel() if k + 1 < len(its) else None
        vecs = {"adam": u, **({"step_next": d_next} if d_next is not None else {})}
        for n in ("nll", "evolving", "jepa_evolving", "self"):
            vecs[f"-g_{n}"] = -grads[n]
        unit = lambda v: v / max(np.linalg.norm(v), 1e-300)                                 # noqa: E731
        cos = {f"{a_}|{b_}": float(unit(grads[a_]) @ unit(grads[b_])) for a_ in grads for b_ in grads if a_ < b_}
        # descent rate of each reference objective along each movement direction (directional derivative per unit step)
        desc = {v: {n: float(-(grads[n] @ unit(vecs[v]))) for n in grads} for v in vecs}
        # actual change of each reference loss along the actual step (exact, not first order)
        dloss = {}
        if d_next is not None:
            W2 = jnp.asarray(ckpt(run, its[k + 1])["W"]); dloss["nll"] = float(C.vg_nll(W2)[0]) - vals["nll"]
            for n, lq in T.items():
                dloss[n] = float(C.vg_lat(W2, lq)[0]) - vals[n]
        # curvature along joint PCs and Lanczos edges (H_JEPA top / most-negative) for several latent objectives
        dirs = {f"pc{j + 1}": pcs[:, j] for j in range(3)}
        Z = Lz[it]
        for j in range(2):
            dirs[f"jepa_top{j + 1}"] = Z["jepa_top_V"][:, j].astype(np.float64)
            dirs[f"jepa_neg{j + 1}"] = Z["jepa_neg_V"][:, j].astype(np.float64)
            dirs[f"nll_neg{j + 1}"] = Z["nll_neg_V"][:, j].astype(np.float64)
        curv = {}
        for dn, vr in dirs.items():
            v = jnp.asarray((C.Q @ vr).reshape(4, 40, 40)); vv = float(np.sum(np.asarray(v) ** 2))
            curv[dn] = {"nll": float(np.sum(np.asarray(C.hvp_nll(W, v)) * np.asarray(v)) / vv)}
            for n in ("evolving", "self", "jepa_teacher@5000", "nll_teacher@5000", "oracle_hard", "oracle_smooth", "oracle_filter"):
                curv[dn][n] = float(np.sum(np.asarray(C.hvp_lat(W, T[n], v)) * np.asarray(v)) / vv)
        # posterior quality (mapping-invariant): student smoothed, student filtered, teacher smoothed
        al, sm = C.post(W); tq = T["evolving"]
        qual = {"student_smooth": ev.np.asarray(quality(np.asarray(sm), C.pos)).tolist(),
                "student_filter": np.asarray(quality(np.asarray(al), C.pos)).tolist(), "teacher": np.asarray(quality(np.asarray(tq), C.pos)).tolist()}
        # projected position, off-plane distance
        z = C.Q.T @ np.asarray(Cd["W"]).ravel(); c = C.P2.T @ (z - C.mu)
        rows.append(dict(iteration=it, values=vals, cos=cos, descent=desc, dloss=dloss, curvature=curv, quality=qual,
                         norms={n: float(np.linalg.norm(g)) for n, g in grads.items()} | {v: float(np.linalg.norm(x)) for v, x in vecs.items()},
                         proj=c.tolist(), offplane=float(np.linalg.norm(z - C.mu - C.P2 @ c))))
        print(run, it, f"{time.perf_counter() - t0:.0f}s", flush=True)
    # oracle loss under every mapping (sensitivity), best per-checkpoint mapping (permutation-invariant lower bound)
    D = np.load(ev.EVO / "train_positions.npz"); Pp = dict(np.load(jl.MECH / "problems" / f"{run}_seed=0.npz"))
    for k, it in enumerate(its):
        W = jnp.asarray(ckpt(run, it)["W"]); s = {}
        for n in C.onames:
            if n.endswith(":hard"):
                s[n] = float(C.vg_lat(W, jnp.asarray(C.otargets[C.onames.index(n)]))[0])
        pi = hungarian(cooccurrence(np.asarray(C.post(W)[1]), C.pos), Pp["clone_obs"], D["sym_of_pos"]); inv = np.argsort(pi)
        hard = np.full((len(C.pos), 40), -np.inf); hard[np.arange(len(C.pos)), inv[C.pos]] = 0.
        s["best_own_mapping:hard"] = float(C.vg_lat(W, jnp.asarray(hard))[0]); rows[k]["oracle_mappings"] = s
    G.mkdir(parents=True, exist_ok=True); (G / f"checkpoints_{run}.json").write_text(json.dumps(rows))
    print("checkpoints", run, f"{time.perf_counter() - t0:.0f}s")


# =========================================================================== metric-landscape points (evaluated by scripts/landscape_metric_grid.py)
def stage_points(args):
    Q = jg.Qmat(); Pz = np.load(ev.EVO / "pca.npz"); mu, P2 = Pz["equal_joint_mu"], Pz["equal_joint_P"][:, :2]
    old = np.load(ev.EVO / "pcaplane" / "equal_joint_pc1-2" / "nll.npz")
    if args.centre is None:
        ga, gb = np.linspace(old["a"][0], old["a"][-1], args.n), np.linspace(old["b"][0], old["b"][-1], args.n)
    else:                                                       # refinement window
        ca, cb, h = args.centre; ga, gb = np.linspace(ca - h, ca + h, args.n), np.linspace(cb - h, cb + h, args.n)
    A, B = np.meshgrid(ga, gb, indexing="ij"); C = np.stack([A.ravel(), B.ravel()], 1)
    labels = [f"grid:{i}:{j}" for i in range(args.n) for j in range(args.n)]; Ws = [(Q @ (mu + P2 @ c)).reshape(4, 40, 40) for c in C]
    if args.centre is None:
        for r in ("nll", "jepa"):
            for k, it in enumerate(ev.its_of(r)):
                z = Q.T @ ckpt(r, it)["W"].ravel(); c = P2.T @ (z - mu)
                Ws.append((Q @ (mu + P2 @ c)).reshape(4, 40, 40)); labels.append(f"proj:{r}:{it}"); C = np.vstack([C, c])
                Ws.append(ckpt(r, it)["W"]); labels.append(f"actual:{r}:{it}"); C = np.vstack([C, c])
    G.mkdir(parents=True, exist_ok=True)
    np.savez(G / f"points_{args.name}.npz", W=np.stack(Ws), labels=np.array(labels), coords=C, ga=ga, gb=gb)
    print("points", args.name, len(Ws))


# =========================================================================== oracle mapping sensitivity
MAP_REFS = (("nll", 250), ("jepa", 250), ("nll", 5000), ("jepa", 5000))


def stage_mappings(args):
    from scipy.optimize import minimize, linear_sum_assignment
    t0 = time.perf_counter(); C = Ctx("nll"); jnp = C.jnp
    D = np.load(ev.EVO / "train_positions.npz"); pos, sym = D["pos"], D["sym_of_pos"]
    P = dict(np.load(jl.MECH / "problems" / "nll_seed=0.npz")); co = P["clone_obs"]
    maps, info, targets = {}, {}, {}
    for r, it in MAP_REFS:
        M = cooccurrence(np.asarray(C.post(jnp.asarray(ckpt(r, it)["W"]))[1]), pos); pi = hungarian(M, co, sym); key = f"{r}@{it}"
        maps[key] = pi
        # quality: matched mass fraction; ambiguity: per-symbol regret of the best vs the best assignment that avoids
        # each matched pair, and the mean posterior purity of the reference student's clones
        q = {"matched_mass_frac": float(M[np.arange(40), pi].sum() / M.sum()),
             "clone_purity": float((M.max(1) / np.maximum(M.sum(1), 1e-300)).mean()),
             "clone_purity_mass_weighted": float(M.max(1).sum() / M.sum())}
        reg = []
        for s_ in np.unique(co):
            cs, ps = np.where(co == s_)[0], np.where(sym == s_)[0]
            if len(cs) < 2:
                continue
            S = M[np.ix_(cs, ps)]; r_, c_ = linear_sum_assignment(-S); best = S[r_, c_].sum()
            for a_, b_ in zip(r_, c_):
                S2 = S.copy(); S2[a_, b_] = -1e18; r2, c2 = linear_sum_assignment(-S2); reg.append((best - S2[r2, c2].sum()) / max(S.sum(), 1e-300))
        reg = np.array(reg); q["pair_regret_median"] = float(np.median(reg)); q["pairs_regret_below_1pct"] = float((reg < 0.01).mean())
        info[key] = q
        inv = np.argsort(pi); hard = np.full((len(pos), 40), -np.inf); hard[np.arange(len(pos)), inv[pos]] = 0.; targets[key] = hard
    info["agreement"] = {a: {b: float((maps[a] == maps[b]).mean()) for b in maps} for a in maps}
    # plane surfaces
    old = np.load(ev.EVO / "pcaplane" / "equal_joint_pc1-2" / "nll.npz"); ga, gb = old["a"], old["b"]; NLLg = old["nll"]
    A, B = np.meshgrid(ga, gb, indexing="ij")
    Ws = (C.Q @ (C.mu[None] + A.ravel()[:, None] * C.P2[:, 0][None] + B.ravel()[:, None] * C.P2[:, 1][None]).T).T.reshape(-1, 4, 40, 40)
    LQ = jnp.stack([jnp.asarray(targets[k]) for k in maps]); _, lat = C.Lt.eval_multi(Ws, LQ)
    surf = {k: lat[:, i].reshape(A.shape) for i, k in enumerate(maps)}
    print("plane done", f"{time.perf_counter() - t0:.0f}s", flush=True)
    # refined minima and actual checkpoint losses
    mins, ck = {}, {}
    for k in maps:
        lq = jnp.asarray(targets[k])
        for obj, F in (("lat", surf[k]), ("jepa", surf[k] + NLLg)):
            i, j = np.unravel_index(np.argmin(F), F.shape)

            def fg(c):
                W = jnp.asarray(C.W_of(C.mu + C.P2 @ c)); v, g = C.vg_lat(W, lq)
                if obj == "jepa":
                    v2, g2 = C.vg_nll(W); v, g = v + v2, g + g2
                return float(v), (C.Q.T @ np.asarray(g).ravel()) @ C.P2
            r_ = minimize(fg, np.array([ga[i], gb[j]]), jac=True, method="L-BFGS-B", bounds=[(ga[0], ga[-1]), (gb[0], gb[-1])], options=dict(maxiter=60))
            mins[f"{k}|{obj}"] = dict(grid=[float(ga[i]), float(gb[j]), float(F[i, j])], refined=[*map(float, r_.x), float(r_.fun)],
                                      grid_edge=bool(i in (0, len(ga) - 1) or j in (0, len(gb) - 1)))
        for r in ("nll", "jepa"):
            ck[f"{k}|{r}"] = [float(C.vg_lat(jnp.asarray(ckpt(r, it)["W"]), lq)[0]) for it in ev.its_of(r)]
    G.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(G / "mappings.npz", a=ga, b=gb, keys=np.array(list(maps)), lat=np.stack([surf[k] for k in maps]),
                        **{f"map_{k}": v for k, v in maps.items()})
    (G / "mappings.json").write_text(json.dumps(dict(quality=info, minima=mins, checkpoint_losses=ck), indent=1))
    print(json.dumps(info, indent=1)); print(json.dumps(mins, indent=1)); print("mappings", f"{time.perf_counter() - t0:.0f}s")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["oracle", "plane", "minima", "checkpoints", "points", "mappings"])
    p.add_argument("--run", default="nll"); p.add_argument("--n-random", type=int, default=10); p.add_argument("--only", nargs="*")
    p.add_argument("--n", type=int, default=15); p.add_argument("--name", default="coarse"); p.add_argument("--centre", type=float, nargs=3)
    args = p.parse_args()
    dict(oracle=stage_oracle, plane=stage_plane, minima=stage_minima, checkpoints=stage_checkpoints, points=stage_points, mappings=stage_mappings)[args.stage](args)


if __name__ == "__main__":
    main()
