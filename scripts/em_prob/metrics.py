"""Structural and generalisation metrics of a CSCG transition tensor, reusing the established evaluators.

  canonical_tv / heldout_tv / soft_tv (+ nonself, unmatched)   jax_landscape_projection.Proj.evaluate (validated
                    against the established dynamics evaluator; alignments recomputed for every tensor), on the
                    level-23 held-out test walks (10 x 500, evaluation seed 10000) and calibration walks (seed 30000)
  heldout_nll_bits  mean -log2 P(x_{t+1} | past) over the test walks (each walk from the uniform prior on C(x_0))
  heldout_purity    clone purity of filtering posteriors on the test walks: sum_clone max_cell M / sum M,
                    M[clone, cell] = sum_t f_t(clone) [pos_t = cell]    (as jax_landscape heldout_purity)
  heldout_localisation  cell concentration: sum_cell max_clone M / sum M
  I_norm, eff_clones_per_symbol, near_unused   jax_soft_assignment.stats on the TRAINING stream: joint
                    J[clone, cell] = mean_t f_t(clone) [pos_t = cell] (filtering posteriors, t >= 1);
                    I(Z; S | X) / H(S | X) (intragroup functional differentiation), exp H(o | x) per symbol (effective
                    clone utilisation), clones with o_z / P(x) < 0.1 / K_x (near-unused)
Inputs T with exact zeros are passed to Proj as log(max(T, 1e-300)).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "scripts")]
import em_core as ec  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402


class Metrics:
    def __init__(self, clone_obs, train_x, train_a, train_pos, sym_of_pos, two_step=False):
        import jax_landscape_projection as lp
        self.proj = lp.Proj(); self.two = two_step
        assert np.array_equal(self.proj.clone_obs, clone_obs)
        P = self.proj; self.co = np.asarray(clone_obs)
        self.walks = [ec.EM(ec.layout(P.tx[b], P.ta[b], self.co)) for b in range(len(P.tx))]
        self.E = ec.EM(ec.layout(train_x, train_a, self.co)); self.pos = np.asarray(train_pos)
        sym = np.asarray(sym_of_pos)
        self.blocks = [(np.flatnonzero(self.co == s), np.flatnonzero(sym == s)) for s in np.unique(self.co)]
        ps = np.bincount(self.pos[1:], minlength=len(sym)) / (len(self.pos) - 1); self.H_SX = 0.
        for I, Sx in self.blocks:
            px = ps[Sx].sum(); q = ps[Sx] / px; self.H_SX += px * float(-(q[q > 0] * np.log(q[q > 0])).sum())

        def fnext(T):
            I = self.E.infer(T); return I["p"] / jnp.exp(I["logc"])[:, None]
        self._fnext = jax.jit(fnext)
        self._evaluate_no_two = None

    def proj_tvs(self, T):
        W = np.log(np.maximum(np.asarray(T), 1e-300)); P = self.proj
        if self.two:
            return P.evaluate(W)
        Wj = P.jnp.asarray(W); out = {}
        tv, ex = P.soft_full(Wj)
        out.update(soft_tv=float(tv), soft_nonself_tv=float(ex["nonself"]), soft_unmatched=float(ex["unmatched"]))
        for kind in ("canonical", "heldout"):
            M, Om, A = P.hard_objects(W, kind)
            tv, ex = P.hard_all(Wj, P.jnp.asarray(M), P.jnp.asarray(Om))
            out.update({f"{kind}_tv": float(tv), f"{kind}_nonself_tv": float(ex["nonself"]),
                        f"{kind}_unmatched": float(ex["unmatched"])})
        return out

    def heldout(self, T):
        T = jnp.asarray(T); P = self.proj; ll, M = 0., np.zeros((len(self.co), P.n)); n = 0
        for b, E in enumerate(self.walks):
            I = E.infer(T); ll += float(I["logc"].sum()); n += E.n
            L = E.L; f = np.zeros((E.n + 1, len(self.co)))
            f0 = np.asarray(L.init); f[0, L.src[0][L.vsrc[0]]] = f0[L.vsrc[0]]
            fn = np.asarray(I["p"]) / np.exp(np.asarray(I["logc"]))[:, None]
            rows = np.repeat(np.arange(1, E.n + 1), L.M); cols = L.dst.ravel(); v = (fn * L.vdst).ravel()
            np.add.at(f, (rows, cols), v)
            np.add.at(M.T, P.tp[b], f)
        return dict(heldout_nll_bits=-ll / n / np.log(2), heldout_purity=float(M.max(1).sum() / M.sum()),
                    heldout_localisation=float(M.max(0).sum() / M.sum()))

    def assignment(self, T):
        fn = np.asarray(self._fnext(jnp.asarray(T))); L = self.E.L; K = len(self.co)
        J = np.zeros((K, int(self.pos.max()) + 1)); cells = self.pos[1:]
        for m in range(L.M):
            ok = L.vdst[:, m]; np.add.at(J, (L.dst[ok, m], cells[ok]), fn[ok, m])
        J /= len(cells)
        I_tot, eff, unused = 0., {}, 0
        for I, Sx in self.blocks:
            B = J[np.ix_(I, Sx)]; px = B.sum()
            if px <= 0:
                continue
            Bn = B / px; oz = Bn.sum(1); os_ = Bn.sum(0); m = Bn > 0
            I_tot += px * float((Bn[m] * np.log(Bn[m] / np.outer(oz, os_)[m])).sum())
            h = -(oz[oz > 0] * np.log(oz[oz > 0])).sum(); eff[int(self.co[I][0])] = float(np.exp(h))
            unused += int((oz < 0.1 / len(I)).sum())
        return dict(I_norm=I_tot / self.H_SX, eff_clones_per_symbol=eff, eff18=eff.get(8), near_unused=unused)

    def all(self, T):
        return {**self.proj_tvs(T), **self.heldout(T), **self.assignment(T)}
