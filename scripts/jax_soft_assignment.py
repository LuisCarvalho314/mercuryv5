"""Soft clone -> physical-state responsibilities, functional differentiation and clone-symmetric / asymmetric parameters.

No hard clone assignment anywhere. Seed 0 (true cells of the training stream are available for seed 0 only; they are
used for EVALUATION, never for training or alignment). Arms: nll, full (EMA JEPA), ofull (oracle teacher).

Per checkpoint (all 28):
  J[z, s] = (1/T) sum_t p_filter,t(z) [s_t = s]  (filtering posteriors, t >= 1; block-diagonal by symbol since clone z
            emits clone_obs[z] and cell s emits sym_of_pos[s])
  I(Z;S|X) = sum_x P(x) I(Z;S | X = x) from J (exact per-symbol MI of the soft joint), with H(S|X) the ceiling.
            Per symbol I(Z;S|X=x) = occupancy-weighted Jensen-Shannon divergence of the clones' P(s | z): within-symbol
            clone differentiation that automatically discounts near-unused clones.
  occupancy: o_z = sum_s J[z, s]; per-symbol effective clones exp H(o | x); near-unused clones: o_z / P(x) < 0.1 / K_x.
  H_filter: mean filtering-posterior entropy.
  drift (clone identities preserved): occupancy-weighted TV between P(s|z) at consecutive checkpoints; Hellinger step
            |sqrt J_{k+1} - sqrt J_k|.
  embedding e = sqrt(J) on the 418 within-symbol entries (Euclidean = Hellinger): own-run PCA, joint raw-label PCA of
            the three arms, turning angles between consecutive segments, path length / tortuosity.
  permutation-invariant functional distance between arms: G = sqrt(J)^T sqrt(J) (cell x cell kernel, invariant to any
            within-symbol relabelling of clones), |G_A - G_B|_F; also to the ground-truth model's own G (T_true).
Parameters: z = gauge-reduced logits; z_sym = orbit average over all within-symbol permutations (closed form: block
  means; same-symbol blocks split into diagonal / off-diagonal means), an orthogonal projection; z_asym = z - z_sym.
  Tracked: |z_sym - z_sym,0|, |z_asym|, |z_asym - z_asym,0|, asymmetric fraction of each segment |dz_asym|^2/|dz|^2,
  turning angles of the full / symmetric / asymmetric trajectory.
Context joined from existing outputs: c and |g_l|/|g_n| (history), canonical / soft TV (eval.json), stored Lanczos
  extremes and parameter turning angles (clone_perm/track.json).                     -> soft_assign/soft.json, soft.npz
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax_landscape as jl  # noqa: E402
import jax_landscape_evolution as ev  # noqa: E402
import jax_landscape_geometry as jg  # noqa: E402
import jax_oracle_teacher as jo  # noqa: E402
import jax_transverse_eval as te  # noqa: E402

ARMS = ("nll", "full", "ofull")
OUT = te.OUT / "soft_assign"


def sym_project(W, clone_obs):
    """Orbit average of W [A, K, K] over all within-symbol clone permutations (same permutation on rows and columns)."""
    Ws = np.empty_like(W); cls = [np.flatnonzero(clone_obs == s) for s in np.unique(clone_obs)]
    for I in cls:
        for Jc in cls:
            B = W[:, I][:, :, Jc]
            if I is Jc and len(I) > 1:
                d = np.einsum("aii->ai", B).mean(1); off = (B.sum((1, 2)) - np.einsum("aii->ai", B).sum(1)) / (len(I) * (len(I) - 1))
                Bs = np.broadcast_to(off[:, None, None], B.shape).copy(); idx = np.arange(len(I)); Bs[:, idx, idx] = d[:, None]
            else:
                Bs = np.broadcast_to(B.mean((1, 2))[:, None, None], B.shape)
            Ws[np.ix_(np.arange(W.shape[0]), I, Jc)] = Bs
    return Ws


def turning(E):
    S = np.diff(E, axis=0); out = [None]
    for k in range(1, len(S)):
        u, v = S[k - 1], S[k]; nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        out.append(float(np.degrees(np.arccos(np.clip(u @ v / (nu * nv), -1, 1)))) if nu > 1e-12 and nv > 1e-12 else None)
    return out + [None]


def stage_arms(arms):
    jax = jl.jd.setup(); import jax.numpy as jnp
    Or = jo.Oracle(0); Q = jg.Qmat(); co = Or.clone_obs
    D = np.load(ev.EVO / "train_positions.npz"); pos, sym = D["pos"][1:], D["sym_of_pos"]; Tn = len(pos)
    blocks = [(np.flatnonzero(co == s), np.flatnonzero(sym == s)) for s in np.unique(co)]
    mask = np.zeros((40, 40), bool)
    for I, Sx in blocks:
        mask[np.ix_(I, Sx)] = True
    Sone = np.eye(40)[pos]                                                                          # [T, cells]
    H_SX = 0.
    ps = Sone.mean(0)
    for I, Sx in blocks:
        px = ps[Sx].sum(); q = ps[Sx] / px; H_SX += px * float(-(q[q > 0] * np.log(q[q > 0])).sum())

    def joint(W):
        p = np.exp(np.asarray(Or.filt_post(jnp.asarray(W)))); return p.T @ Sone / Tn                # [clones, cells]

    def stats(J):
        I_tot, per, eff, unused = 0., {}, {}, 0
        for k, (I, Sx) in enumerate(blocks):
            B = J[np.ix_(I, Sx)]; px = B.sum()
            if px <= 0:
                continue
            Bn = B / px; oz = Bn.sum(1); os_ = Bn.sum(0); m = Bn > 0
            Ix = float((Bn[m] * np.log(Bn[m] / np.outer(oz, os_)[m])).sum()); I_tot += px * Ix; per[int(np.unique(co[I])[0])] = Ix
            h = -(oz[oz > 0] * np.log(oz[oz > 0])).sum(); eff[int(np.unique(co[I])[0])] = float(np.exp(h)); unused += int((oz < 0.1 / len(I)).sum())
        return I_tot, per, eff, unused

    def G(J):
        R = np.sqrt(J); return R.T @ R
    Jtrue = joint(Or.lT); Gtrue = G(Jtrue); It, _, _, _ = stats(Jtrue)
    E = json.loads((te.OUT / "eval.json").read_text()); TR = json.loads((te.OUT / "clone_perm" / "track.json").read_text()) if (te.OUT / "clone_perm" / "track.json").exists() else {}
    (OUT / "arms").mkdir(parents=True, exist_ok=True)
    (OUT / "meta.json").write_text(json.dumps(dict(H_S_given_X=H_SX, true_model=dict(I=It), mask=mask.tolist(), joint_true=np.sqrt(Jtrue)[mask].tolist())))
    for arm in arms:
        res = dict(arms={}); store = {}
        d = te.run_dir(arm, 0); its = te.its_of(d)
        H = {r["iteration"]: r for r in map(json.loads, (te.OUT / "runs" / arm / "seed=0" / "history.jsonl").open())}
        ev_ = {r["iteration"]: r for r in E[f"{arm}|0"]}; tr = {r["iteration"]: r for r in TR.get(arm, [])}
        Js, Z, Zs, rows = [], [], [], []
        for it in its:
            W = np.load(d / f"iteration={it}.npz")["W"]; J = joint(W); Js.append(J)
            z = W.ravel() @ Q; zs = sym_project(W, co).ravel() @ Q; Z.append(z); Zs.append(zs)
            pf = np.exp(np.asarray(Or.filt_post(jnp.asarray(W)))); Hf = float(-(np.where(pf > 0, pf * np.log(np.where(pf > 0, pf, 1)), 0)).sum(1).mean())
            I_tot, per, eff, unused = stats(J)
            rows.append(dict(iteration=it, I=I_tot, I_norm=I_tot / H_SX, I_per_symbol=per, eff_clones_per_symbol=eff, near_unused=unused, H_filter=Hf,
                             dist_G_true=float(np.linalg.norm(G(J) - Gtrue)), c=H.get(it, {}).get("c"),
                             lat_over_nll=(H[it]["g_l"] / H[it]["g_n"]) if it in H and H[it]["g_n"] > 0 else None,
                             canonical_tv=ev_[it]["canonical_tv"], soft_tv=ev_[it]["soft_tv"], nll=ev_[it]["nll"],
                             lam_min=tr.get(it, {}).get("lam_min"), lam_max=tr.get(it, {}).get("lam_max"), turn_param_deg=tr.get(it, {}).get("turn_deg")))
        Js = np.stack(Js); Z = np.stack(Z); Zs = np.stack(Zs); Za = Z - Zs
        emb = np.sqrt(Js)[:, mask]                                                                  # [ckpt, 418]
        for k, r in enumerate(rows):
            r.update(sym_disp=float(np.linalg.norm(Zs[k] - Zs[0])), asym_norm=float(np.linalg.norm(Za[k])), asym_disp=float(np.linalg.norm(Za[k] - Za[0])),
                     hellinger_from_init=float(np.linalg.norm(emb[k] - emb[0])))
            if k:
                dz, da = Z[k] - Z[k - 1], Za[k] - Za[k - 1]; oz = Js[k - 1].sum(1) + Js[k].sum(1)
                Pp = Js[k - 1] / np.maximum(Js[k - 1].sum(1, keepdims=True), 1e-300); Pn = Js[k] / np.maximum(Js[k].sum(1, keepdims=True), 1e-300)
                r.update(seg_asym_frac=float(da @ da / (dz @ dz)), seg_param=float(np.linalg.norm(dz)), seg_hellinger=float(np.linalg.norm(emb[k] - emb[k - 1])),
                         drift_tv=float((oz / oz.sum()) @ (0.5 * np.abs(Pn - Pp).sum(1))), dI=r["I"] - rows[k - 1]["I"])
        for name, X in (("turn_assign_deg", emb), ("turn_sym_deg", Zs), ("turn_asym_deg", Za)):
            for r, t in zip(rows, turning(X)):
                r[name] = t
        seg = np.linalg.norm(np.diff(emb, axis=0), axis=1)
        res["arms"][arm] = dict(rows=rows, hellinger_path=float(seg.sum()), hellinger_chord=float(np.linalg.norm(emb[-1] - emb[0])),
                                hellinger_tortuosity=float(seg.sum() / np.linalg.norm(emb[-1] - emb[0])))
        store[f"emb_{arm}"] = emb; store[f"its_{arm}"] = np.array(its); store[f"G_{arm}"] = np.stack([G(J) for J in Js])
        r5 = rows[-1]
        print(arm, f"I/H(S|X) {rows[0]['I_norm']:.3f} -> {r5['I_norm']:.3f} | asym |z_a| {rows[0]['asym_norm']:.1f} -> {r5['asym_norm']:.1f} (disp {r5['asym_disp']:.1f}) sym disp {r5['sym_disp']:.1f}"
              f" | Hellinger tortuosity {res['arms'][arm]['hellinger_tortuosity']:.2f} | unused clones {r5['near_unused']}", flush=True)
        X = store[f"emb_{arm}"]; mu = X.mean(0); _, sv, Vt = np.linalg.svd(X - mu, full_matrices=False)
        store[f"pca_{arm}"] = (X - mu) @ Vt[:2].T; res["arms"][arm]["pca_evr"] = (sv ** 2 / (sv ** 2).sum())[:3].tolist()
        (OUT / "arms" / f"{arm}.json").write_text(json.dumps(res["arms"][arm])); np.savez_compressed(OUT / "arms" / f"{arm}.npz", **store)


def stage_merge():
    """Cross-arm quantities over every arm with a per-arm result: joint raw-label PCA of sqrt J and the
    permutation-invariant kernel distances |G_A - G_B|_F at matched checkpoints."""
    meta = json.loads((OUT / "meta.json").read_text()); mask = np.array(meta["mask"])
    order = ["nll", "full", "ofull", "ema000", "ema010", "ema025", "ema050", "ema090", "hl010", "hl020", "hl030", "hl080", "hl160"]
    arms = [a for a in order if (OUT / "arms" / f"{a}.json").exists()] + sorted(p.stem for p in (OUT / "arms").glob("*.json") if p.stem not in order)
    res = dict(H_S_given_X=meta["H_S_given_X"], true_model=meta["true_model"], arms={a: json.loads((OUT / "arms" / f"{a}.json").read_text()) for a in arms})
    S = {a: dict(np.load(OUT / "arms" / f"{a}.npz")) for a in arms}; store = {}
    for a in arms:
        store[f"emb_{a}"], store[f"its_{a}"], store[f"pca_{a}"] = S[a][f"emb_{a}"], S[a][f"its_{a}"], S[a][f"pca_{a}"]
    X = np.concatenate([store[f"emb_{a}"] for a in arms]); w = np.concatenate([np.full(len(store[f"emb_{a}"]), 1 / len(store[f"emb_{a}"])) for a in arms]); w /= w.sum()
    mu = w @ X; _, sv, Vt = np.linalg.svd((X - mu) * np.sqrt(w)[:, None], full_matrices=False)
    for a in arms:
        store[f"joint_{a}"] = (store[f"emb_{a}"] - mu) @ Vt[:2].T
    store["joint_true"] = (np.array(meta["joint_true"]) - mu) @ Vt[:2].T; res["joint_evr"] = (sv ** 2 / (sv ** 2).sum())[:3].tolist(); res["joint_arms"] = arms
    res["cross"] = {}
    for k, a in enumerate(arms):
        for b in arms[k + 1:]:
            ia, ib = list(store[f"its_{a}"]), list(store[f"its_{b}"]); common = [i for i in ia if i in ib]
            res["cross"][f"{a}|{b}"] = [float(np.linalg.norm(S[a][f"G_{a}"][ia.index(i)] - S[b][f"G_{b}"][ib.index(i)])) for i in common]
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "soft.json").write_text(json.dumps(res)); np.savez_compressed(OUT / "soft.npz", **store)
    print("merged", arms, "| joint evr", np.round(res["joint_evr"], 3).tolist())


def main():
    import argparse
    p = argparse.ArgumentParser(); p.add_argument("stage", nargs="?", default="all", choices=["all", "arms", "merge"]); p.add_argument("--arms", nargs="+", default=list(ARMS))
    a = p.parse_args()
    if a.stage in ("all", "arms"):
        stage_arms(a.arms)
    if a.stage in ("all", "merge"):
        stage_merge()

if __name__ == "__main__":
    main()
