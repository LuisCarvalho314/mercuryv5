"""Do the saddle geometry and trajectory curvature come from within-symbol clone realignment?

Arms (seed 0, no relabelling anywhere): nll (NLL), full (EMA-teacher JEPA, = mechanism jepa run), ofull (oracle teacher).
Pair permutations: for clones i != j of the same symbol, W' = W[:, p][:, :, p] (p swaps i, j: rows and columns of every
action); d = z(W') - z(W) in gauge-reduced logits (jax_landscape_geometry.Qmat). Permutation-invariant metrics (NLL, C,
soft / canonical TV) take identical values at W and W'; the oracle KL does not (fixed oracle correspondence), and neither
does the EMA-JEPA objective unless the teacher is permuted too (it is not: the stored teacher is held fixed).

Stage track   every checkpoint of every arm: clone -> cell assignment (within-symbol Hungarian on smoothed-posterior /
              true-cell co-occurrence; cells used for EVALUATION only), purity, effective cells per clone, filtering and
              smoothed posterior entropy; realignment events between consecutive checkpoints (clones whose cell changes;
              pair swaps); full-dimensional turning angle between consecutive segments; c = g_l.g_n/|g_n|^2 from history;
              stored Lanczos extremes (nll / full only).                                         -> clone_perm/track.json
Stage perm    at PERM_ITS: all within-symbol pair displacements d; Rayleigh curvature d^T H d / |d|^2 (exact HVPs) of the
              NLL and of the arm's own objective (nll: NLL; full: NLL + latent vs the checkpoint's EMA teacher; ofull: NLL +
              oracle latent); overlap of d with the stored Lanczos negative / top eigenspaces (nll: H_NLL; full: H_JEPA,
              H_NLL); the same for matched controls: isotropic random (same norm) and support-matched random (random
              row-centred logits on the same rows / columns i, j, same norm); captured fraction |B d|^2/|d|^2 and off-plane
              distance of the permuted point for the arm's own trajectory-PCA plane and the five objective planes;
              alignment of the next actual segment with the realised swap directions; exact interpolation paths
              (s = 0..1, 9 points; NLL, oracle KL, C, soft TV, canonical TV) for the realised swaps and the 4 cheapest pairs.
                                                                                                  -> clone_perm/perm_{arm}.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax_hessian as jh  # noqa: E402
import jax_landscape as jl  # noqa: E402
import jax_landscape_evolution as ev  # noqa: E402
import jax_landscape_geometry as jg  # noqa: E402
import jax_oracle_teacher as jo  # noqa: E402
import jax_transverse_eval as te  # noqa: E402

ARMS = ("nll", "full", "ofull")
PERM_ITS = (50, 75, 100, 150, 200, 250, 500, 750, 1000, 5000)
N_CTRL = 64
OUT = te.OUT / "clone_perm"
LANCZOS = {"nll": "nll", "full": "jepa", **{a: a for a in ("ema000", "ema010", "ema025", "ema050", "ema090", "hl010", "hl020", "hl030", "hl080", "hl160")}}   # arm -> Lanczos run name
HKIND = {"nll": "nll"}                                                                                 # Hessian kind (default jepa)


class Ctx:
    def __init__(self):
        self.jax = jax = jl.jd.setup(); import jax.numpy as jnp
        self.jnp = jnp; self.Q = jg.Qmat(); self.Qj = jnp.asarray(self.Q)
        self.P = P = dict(np.load(jl.MECH / "problems" / "nll_seed=0.npz")); self.nll, self.latent, self.smooth = jh.objectives(P)
        self.Or = jo.Oracle(0); self.lq_or = jnp.asarray(self.Or.lq); self.clone_obs = np.asarray(P["clone_obs"])
        D = np.load(ev.EVO / "train_positions.npz"); self.pos, self.sym = D["pos"], D["sym_of_pos"]
        self.pairs = [(i, j) for s in np.unique(self.clone_obs) for i, j in combinations(np.flatnonzero(self.clone_obs == s), 2)]
        self.Wof = lambda z: (self.Qj @ z).reshape(4, 40, 40)                                            # noqa: E731
        self.post = jax.jit(lambda W: self.smooth(jax.nn.log_softmax(W, -1))[1])

    def W(self, arm, it):
        return np.load(te.run_dir(arm, 0) / f"iteration={it}.npz")

    def objective(self, arm, C):
        jax, jnp = self.jax, self.jnp
        if arm == "nll":
            return lambda W: self.nll(jax.nn.log_softmax(W, -1))
        lq = self.lq_or if arm == "ofull" else jnp.asarray(np.asarray(self.smooth(jnp.log(jnp.asarray(C["teacher"])))[1]))
        return lambda W: (lambda lT: self.nll(lT) + self.latent(lT, lq))(jax.nn.log_softmax(W, -1))


def permute(W, i, j):
    p = np.arange(W.shape[1]); p[[i, j]] = p[[j, i]]; return W[:, p][:, :, p]


def stage_track(a):
    from scipy.optimize import linear_sum_assignment  # noqa: F401
    import jax_landscape_guidance as gd
    X = Ctx(); jax, jnp = X.jax, X.jnp; res = {}
    if (OUT / "track.json").exists():
        res = json.loads((OUT / "track.json").read_text())
    for arm in a.arms:
        d = te.run_dir(arm, 0); its = te.its_of(d); Z = []; rows = []
        H = {r["iteration"]: r for r in map(json.loads, (te.OUT / "runs" / arm / "seed=0" / "history.jsonl").open())}
        prev = None
        for it in its:
            W = X.W(arm, it)["W"]; Z.append(W.ravel() @ X.Q)
            lq = np.asarray(X.post(jnp.asarray(W))); M = gd.cooccurrence(lq, X.pos); pi = gd.hungarian(M, X.clone_obs, X.sym)
            Mr = M / np.maximum(M.sum(1, keepdims=True), 1e-300); Hc = -(np.where(Mr > 0, Mr * np.log(np.where(Mr > 0, Mr, 1)), 0)).sum(1)
            lf = np.asarray(X.Or.filt_post(jnp.asarray(W))); pf = np.exp(lf); ps = np.exp(lq)
            row = dict(iteration=it, assignment=pi.tolist(), purity=float(M.max(1).sum() / M.sum()), eff_cells_per_clone=float(np.exp(Hc).mean()),
                       H_filter=float(-(np.where(pf > 0, pf * lf, 0)).sum(1).mean()), H_smooth=float(-(np.where(ps > 0, ps * lq, 0)).sum(1).mean()),
                       c=H.get(it, {}).get("c"), lat_over_nll=(H[it]["g_l"] / H[it]["g_n"]) if it in H and H[it]["g_n"] > 0 else None)
            if prev is not None:
                ch = np.flatnonzero(pi != prev); sw = [(int(i), int(j)) for i, j in combinations(ch, 2) if pi[i] == prev[j] and pi[j] == prev[i]]
                row.update(changed=int(len(ch)), swaps=sw, changed_clones=ch.tolist())
            if arm in LANCZOS:
                Lz = np.load(ev.EVO / "lanczos" / f"{LANCZOS[arm]}_seed=0_it={it}.npz"); k = HKIND.get(arm, "jepa")
                row.update(lam_min=float(Lz[f"{k}_neg_lam"][0]), lam_max=float(Lz[f"{k}_top_lam"][0]), lam_min_nll=float(Lz["nll_neg_lam"][0]),
                           n_neg_sig=int((Lz[f"{k}_neg_lam"] < -1e-3 * Lz[f"{k}_top_lam"][0]).sum()))
            rows.append(row); prev = pi
        Z = np.stack(Z); S = np.diff(Z, axis=0)
        for k in range(1, len(rows) - 1):
            u, v = S[k - 1], S[k]; rows[k]["turn_deg"] = float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))))
        res[arm] = rows
        print(arm, "realignment (changed clones) per interval:", [(r["iteration"], r["changed"]) for r in rows[1:] if r.get("changed")], flush=True)
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "track.json").write_text(json.dumps(res))


def stage_perm(a):
    import jax_landscape_projection as lp_
    X = Ctx(); jax, jnp = X.jax, X.jnp; Pj = lp_.Proj(); T = json.loads((OUT / "track.json").read_text())
    OP = np.load(te.OUT / "objective_plane" / "objective_planes.npz"); refs = (0, 100, 250, 500, 5000)
    rng = np.random.default_rng(1)
    for arm in a.arms:
        f = OUT / f"perm_{arm}.json"; res = json.loads(f.read_text()) if f.exists() else {}
        its_all = te.its_of(te.run_dir(arm, 0)); tr = {r["iteration"]: r for r in T[arm]}
        PC = np.load(te.OUT / f"pca_{arm}_s0.npz"); planes = {"own_pca": (PC["mu"], PC["B"])}
        planes.update({f"obj_{r}": (OP[f"zref_{r}"], OP[f"B_{r}"]) for r in refs})

        def mets(W):
            lT = jax.nn.log_softmax(W, -1); return jnp.stack([X.nll(lT), X.latent(lT, X.lq_or), X.latent(lT, X.smooth(lT)[1]), Pj._soft(W, frozen=False)[0]])
        Fm = jax.jit(jax.vmap(mets))

        def can(W):
            M, Om, _ = Pj.hard_objects(W, "canonical"); return float(Pj.hard_all(jnp.asarray(W), jnp.asarray(M), jnp.asarray(Om))[0])
        for it in a.its:
            if str(it) in res:
                continue
            t0 = time.perf_counter(); C = X.W(arm, it); W = C["W"]; z = W.ravel() @ X.Q; zj = jnp.asarray(z)
            fN = lambda z_: X.nll(jax.nn.log_softmax(X.Wof(z_), -1))                                 # noqa: E731
            fA = (lambda L: (lambda z_: L(X.Wof(z_))))(X.objective(arm, C))
            hv = {k: jax.jit(jax.vmap(lambda v, f_=f_: jax.jvp(jax.grad(f_), (zj,), (v,))[1])) for k, f_ in (("nll", fN), ("arm", fA))}
            D = np.stack([permute(W, i, j).ravel() @ X.Q - z for i, j in X.pairs]); nd = np.linalg.norm(D, axis=1)
            # controls: isotropic and support-matched random, norms matched to random pair norms
            ridx = rng.integers(0, len(X.pairs), N_CTRL)
            iso = rng.standard_normal((N_CTRL, z.size)); iso *= (nd[ridx] / np.linalg.norm(iso, axis=1))[:, None]
            sup = []
            for k in ridx:
                i, j = X.pairs[k]; R = np.zeros_like(W); m = np.zeros(W.shape, bool); m[:, [i, j], :] = True; m[:, :, [i, j]] = True
                R[m] = rng.standard_normal(m.sum()); R -= R.mean(-1, keepdims=True); r = R.ravel() @ X.Q; sup.append(r * nd[k] / np.linalg.norm(r))
            sup = np.stack(sup)

            def ray(V, k):
                out = []
                for b in range(0, len(V), 32):
                    Vb = jnp.asarray(V[b:b + 32]); out.append(np.asarray(jnp.sum(Vb * hv[k](Vb), 1)) / np.sum(V[b:b + 32] ** 2, 1))
                return np.concatenate(out)
            row = dict(pairs=[list(map(int, p)) for p in X.pairs], norm=nd.tolist(),
                       ray_nll=dict(perm=ray(D, "nll").tolist(), iso=ray(iso, "nll").tolist(), sup=ray(sup, "nll").tolist()),
                       ray_arm=dict(perm=ray(D, "arm").tolist(), iso=ray(iso, "arm").tolist(), sup=ray(sup, "arm").tolist()))
            if arm in LANCZOS:
                Lz = np.load(ev.EVO / "lanczos" / f"{LANCZOS[arm]}_seed=0_it={it}.npz"); ov = {}
                for nm in {f"{HKIND.get(arm, 'jepa')}_neg", f"{HKIND.get(arm, 'jepa')}_top", "nll_neg", "nll_top"}:
                    V = np.linalg.qr(Lz[f"{nm}_V"].astype(np.float64))[0]
                    fr = lambda A: (((A @ V) ** 2).sum(1) / (A ** 2).sum(1)).tolist()                     # noqa: E731
                    ov[nm] = dict(perm=fr(D), iso=fr(iso), sup=fr(sup), lam=Lz[f"{nm}_lam"].tolist())
                row["overlap"] = ov
            row["planes"] = {}
            for nm, (mu, B) in planes.items():
                cap = ((D @ B.T) ** 2).sum(1) / nd ** 2
                y = (z + D) - mu; off = np.linalg.norm(y - (y @ B.T) @ B, axis=1); y0 = z - mu; off0 = float(np.linalg.norm(y0 - (y0 @ B.T) @ B))
                row["planes"][nm] = dict(captured=cap.tolist(), captured_iso=(((iso @ B.T) ** 2).sum(1) / (iso ** 2).sum(1)).tolist(),
                                         off_perm=off.tolist(), off_ckpt=off0, xy_ckpt=(y0 @ B.T).tolist(), dxy=(D @ B.T).tolist())
            # realised swaps over the NEXT interval, and alignment of the actual next segment with their directions
            nxt = its_all[its_all.index(it) + 1] if it != its_all[-1] else None
            sw = [tuple(s) for s in tr[nxt].get("swaps", [])] if nxt else []
            if nxt:
                seg = X.W(arm, nxt)["W"].ravel() @ X.Q - z; sidx = [X.pairs.index(tuple(sorted(s))) for s in sw]
                cos = lambda A: (A @ seg / (np.linalg.norm(A, axis=1) * np.linalg.norm(seg))).tolist()  # noqa: E731
                row["next"] = dict(iteration=nxt, swaps=[list(s) for s in sw], changed=tr[nxt].get("changed"), seg_norm=float(np.linalg.norm(seg)),
                                   cos_swaps=cos(D[sidx]) if sidx else [], abs_cos_all_pairs_max=float(np.max(np.abs(cos(D)))),
                                   abs_cos_iso_max=float(np.max(np.abs(cos(iso)))), abs_cos_sup_max=float(np.max(np.abs(cos(sup)))))
                if sidx:
                    Bq = np.linalg.qr(D[sidx].T)[0]; row["next"]["seg_frac_in_swap_span"] = float(((seg @ Bq) ** 2).sum() / (seg @ seg))
                    Bc = np.linalg.qr(sup[:len(sidx)].T)[0]; row["next"]["seg_frac_in_ctrl_span"] = float(((seg @ Bc) ** 2).sum() / (seg @ seg))
            # interpolation paths: realised swaps (next interval) + 4 cheapest pairs
            sel = list(dict.fromkeys([X.pairs.index(tuple(sorted(s))) for s in sw][:6] + list(np.argsort(nd)[:4])))
            s_ = np.linspace(0, 1, 9); paths = []
            for k in sel:
                Ws = np.stack([(X.Q @ (z + t * D[k])).reshape(4, 40, 40) for t in s_]); V = np.asarray(Fm(jnp.asarray(Ws)))
                paths.append(dict(pair=list(map(int, X.pairs[k])), realised=bool(tuple(X.pairs[k]) in {tuple(sorted(s)) for s in sw}), norm=float(nd[k]),
                                  s=s_.tolist(), nll=V[:, 0].tolist(), okl=V[:, 1].tolist(), C=V[:, 2].tolist(), soft_tv=V[:, 3].tolist(),
                                  canonical_tv=[can(Wx) for Wx in Ws]))
            row["paths"] = paths; res[str(it)] = row; f.write_text(json.dumps(res))
            rp, rs, ri = np.array(row["ray_arm"]["perm"]), np.array(row["ray_arm"]["sup"]), np.array(row["ray_arm"]["iso"])
            bar = [max(p_["nll"]) - max(p_["nll"][0], p_["nll"][-1]) for p_ in paths]
            print(arm, it, f"|d| med {np.median(nd):.2f} | Rayleigh(arm) perm med {np.median(rp):+.2e} neg-frac {np.mean(rp < 0):.2f} | sup med {np.median(rs):+.2e} neg-frac {np.mean(rs < 0):.2f}"
                  f" | iso med {np.median(ri):+.2e} | ov neg " + (f"{np.mean(row['overlap'][HKIND.get(arm, 'jepa') + '_neg']['perm']):.4f} vs sup {np.mean(row['overlap'][HKIND.get(arm, 'jepa') + '_neg']['sup']):.4f}" if 'overlap' in row else "-")
                  + f" | next swaps {len(sw)} | NLL barrier max {max(bar):.3f}", f"{time.perf_counter() - t0:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument("stage", choices=["track", "perm"]); p.add_argument("--arms", nargs="+", default=list(ARMS))
    p.add_argument("--its", type=int, nargs="+", default=list(PERM_ITS)); a = p.parse_args()
    {"track": stage_track, "perm": stage_perm}[a.stage](a)


if __name__ == "__main__":
    main()
