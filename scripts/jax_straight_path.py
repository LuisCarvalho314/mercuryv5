"""Is the curved optimisation trajectory imposed by the landscape? Straight-line interpolation vs realised trajectory.

Per arm (seed 0 for the evaluations; tortuosity for every seed):
  line      theta(s) = theta_0 + s (theta_F - theta_0), s in [0, 1] (41 points), full-dimensional gauge-reduced logits
  values    exact observation NLL, intrinsic consistency C = KL(q || alpha), soft TV, canonical TV, effective clones
            exp H(mean q), filtering entropy, on the line and at every realised checkpoint
  geometry  in full dimensions: chord c = z_F - z_0; per checkpoint progress p_k = (z_k - z_0).c / |c|^2 and orthogonal
            excursion d_k = |(z_k - z_0) - p_k c|; per-segment cosine with the chord
  length    lower bound: sum of checkpoint chords |z_{k+1} - z_k| (also at half sampling density, to show convergence);
            upper bound: sum over every step of the raw Adam update norm (history.jsonl; W-space, >= gauge-reduced norm)
  tortuosity tau = path length / |z_F - z_0| (lower and upper bound)
  okl       oracle-conditioned latent KL (scripts/jax_oracle_teacher.py) on the line and checkpoints, with the
            trajectory's single within-symbol alignment (oracle_align.json); added to existing rows if missing
Output: results/diagnostics/transverse_intervention_l23/straight_path.json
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
import jax_transverse_eval as te  # noqa: E402


def okl_add(row, d, Or, sigma, Q):
    jax, jnp = Or.jax, Or.jnp; lqp = jnp.asarray(Or.target(np.asarray(sigma)))
    F = jax.jit(jax.vmap(lambda W: Or.latent(jax.nn.log_softmax(W, -1), lqp)))
    Z = np.stack([np.load(d / f"iteration={it}.npz")["W"].ravel() @ Q for it in row["its"]])
    Wl = np.stack([(Q @ (Z[0] + t * (Z[-1] - Z[0]))).reshape(4, 40, 40) for t in row["s"]]); Wc = np.stack([(Q @ z).reshape(4, 40, 40) for z in Z])
    ev = lambda Ws: np.concatenate([np.asarray(F(jnp.asarray(Ws[i:i + 16]))) for i in range(0, len(Ws), 16)]).tolist()   # noqa: E731
    row["line"]["okl"], row["ckpt"]["okl"] = ev(Wl), ev(Wc)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", default=["nll", "full", "perp", "par", "perp2nll", "rand", "rand2nll", "iperp", "ipar", "lat", "sym", "ofull", "operp", "oiperp", "osym", "olat"])
    p.add_argument("--n", type=int, default=41); a = p.parse_args()
    jax = jl.jd.setup(); import jax.numpy as jnp
    Q = jg.Qmat(); Pj = lp_.Proj(); t0 = time.perf_counter()
    import jax_oracle_teacher as jo
    AL = json.loads((te.OUT / "oracle_align.json").read_text()) if (te.OUT / "oracle_align.json").exists() else {}
    out = json.loads((te.OUT / "straight_path.json").read_text()) if (te.OUT / "straight_path.json").exists() else {}
    for seed in (0, 1, 2):
        P = dict(np.load(jl.MECH / "problems" / f"nll_seed={seed}.npz")); nll, latent, smooth = jh.objectives(P)

        def m(W):
            lT = jax.nn.log_softmax(W, -1); la, lq = smooth(lT); q = jnp.exp(lq[1:]); occ = q.mean(0)
            hm = -jnp.sum(jnp.where(occ > 0, occ * jnp.log(jnp.where(occ > 0, occ, 1.)), 0.))
            pa = jnp.exp(la[1:]); Ha = -jnp.sum(jnp.where(pa > 0, pa * la[1:], 0.), -1).mean()
            return jnp.stack([nll(lT), latent(lT, lq), Pj._soft(W, frozen=False)[0], jnp.exp(hm), Ha])
        F = jax.jit(jax.vmap(m))

        def can(W):
            M, Om, _ = Pj.hard_objects(W, "canonical"); return float(Pj.hard_all(jnp.asarray(W), jnp.asarray(M), jnp.asarray(Om))[0])

        def evaluate(Ws):
            V = np.concatenate([np.asarray(F(jnp.asarray(Ws[i:i + 16]))) for i in range(0, len(Ws), 16)])
            return dict(nll=V[:, 0].tolist(), C=V[:, 1].tolist(), soft_tv=V[:, 2].tolist(), eff_clones=V[:, 3].tolist(), H_filter=V[:, 4].tolist(),
                        canonical_tv=[can(W) for W in Ws])
        Or = jo.Oracle(seed) if seed == 0 else None
        for arm in a.arms:
            d = te.run_dir(arm, seed); key = f"{arm}|{seed}"
            if seed == 0 and key in out and "okl" not in out[key]["line"] and key in AL:
                okl_add(out[key], d, Or, AL[key]["sigma"], Q); (te.OUT / "straight_path.json").write_text(json.dumps(out)); print(key, "okl added", flush=True)
            if not (d / "done.json").exists() or key in out:
                continue
            its = te.its_of(d); Z = np.stack([np.load(d / f"iteration={it}.npz")["W"].ravel() @ Q for it in its])
            c = Z[-1] - Z[0]; cn = float(np.linalg.norm(c)); seg = np.linalg.norm(np.diff(Z, axis=0), axis=1)
            half = np.r_[0, np.arange(2, len(its) - 1, 2), len(its) - 1]; seg_half = np.linalg.norm(np.diff(Z[half], axis=0), axis=1)
            hist = te.OUT / "runs" / arm / f"seed={seed}" / "history.jsonl"
            Hr = [json.loads(l_) for l_ in hist.open()] if hist.exists() else []
            upper = float(sum(r["adam_update"] for r in Hr if r["iteration"] < its[-1])) if len(Hr) > its[-1] else None  # steps actually applied (complete per-step history only)
            prog = ((Z - Z[0]) @ c / cn ** 2).tolist(); exc = np.linalg.norm((Z - Z[0]) - np.outer(prog, c), axis=1).tolist()
            seg_cos = (np.diff(Z, axis=0) @ c / (seg * cn)).tolist()
            row = dict(its=its, chord=cn, L_ckpt=float(seg.sum()), L_ckpt_half=float(seg_half.sum()), L_steps_upper=upper,
                       tau_lower=float(seg.sum() / cn), tau_upper=(upper / cn) if upper else None, cum_dist=np.r_[0, np.cumsum(seg)].tolist(),
                       progress=prog, excursion=exc, seg_cos_chord=seg_cos, norm_z0=float(np.linalg.norm(Z[0])), norm_zF=float(np.linalg.norm(Z[-1])))
            if seed == 0:
                s = np.linspace(0, 1, a.n); Wl = np.stack([(Q @ (Z[0] + t * c)).reshape(4, 40, 40) for t in s])
                Wc = np.stack([(Q @ z).reshape(4, 40, 40) for z in Z])
                row.update(s=s.tolist(), line=evaluate(Wl), ckpt=evaluate(Wc))
                if key in AL:
                    okl_add(row, d, Or, AL[key]["sigma"], Q)
            out[key] = row; (te.OUT / "straight_path.json").write_text(json.dumps(out))
            print(key, f"chord {cn:.1f} L {seg.sum():.1f} (half {seg_half.sum():.1f}, steps<= {upper if upper is None else round(upper, 1)}) tau {seg.sum() / cn:.2f}"
                  f" max excursion {max(exc):.1f} at it {its[int(np.argmax(exc))]}", f"{time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
