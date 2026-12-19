"""Ground-truth dynamics reference by transition projection (learned CSCG -> physical-state space), in JAX.

Re-expresses the established projections of scripts/analysis/deep_cscg_dynamics_eval.py so that they can be
differentiated, and checks that they reproduce the established evaluator exactly:

  canonical   runner.canonical / paper_precision.evaluate_transition_structure_canonical: hard alignment
              A(k) = argmax_i C[k, i] on the held-out test walks (decoded = argmax filtering belief), action-specific
              weights omega[a, k, i] = H[a, k, i] / sum_{k: A(k)=i} H[a, k, i], targets of unaligned clones -> unmatched,
              empty projected rows -> all unmatched (TV 1), occupancy weights N_ai from the true test states.
  heldout     hard alignment from the calibration walks, hard source weights on the test walks (cell_metrics).
  soft        P(cell | latent) from calibration filtering posteriors, soft source weights W[a, k, s] from the test
              filtering posteriors (dd.soft_projection), occupancy-weighted action-conditioned TV (dd.action_tv).
Non-self TV follows dd.non_self_tv / the canonical non-self-loop convention.

Every alignment is recomputed for every evaluated parameter vector. Derivatives:
  - soft, full:    through T and through both alignment objects (P(cell | latent) and W), which depend on the student
                   via its filtering posteriors;
  - soft, frozen:  alignment objects held fixed at the evaluated point (stop_gradient), derivative through T only;
  - canonical / heldout: the alignment is piecewise constant (argmax), so the frozen-alignment derivative is the
                   exact derivative almost everywhere; the objective jumps where an argmax changes.

Stages
  validate     JAX == established evaluator at all actual checkpoints and all evaluated grid points; true model
               -> zero projected TV; invariance to within-observation clone permutations (JAX and established).
  landscape    dense JAX landscapes of every projected TV on the joint PC1-2 plane (+ unmatched mass), continuous
               in-plane minimum of the soft objective, exact TV at the evolving teacher minima.
  checkpoints  per actual checkpoint: projected TVs, aggregation diagnostics (per-latent disaggregated TV and two-step
               homomorphism defect), full vs frozen ground-truth gradients and their alignment with NLL / latent /
               JEPA gradients, Adam updates and actual steps; curvature of the ground-truth objectives along PCs,
               Lanczos edges and gradient directions (HVPs), and a short Lanczos on H_soft.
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
import jax_landscape_guidance as gd  # noqa: E402

G = gd.G
OUT = G / "projection"
TVS = ("canonical", "heldout", "soft")


class Proj:
    """Projected transition distances of a CSCG parameterised by logits W [4, K, K]."""

    def __init__(self, ctx=None):
        """ctx: any environment and clone layout, keys clone_obs, T_cell [4, n, n], N_ai [4, n], cell_obs [n], test walks
        tx, tp [B, L], ta [B, L - 1] (action between t and t + 1) and calibration walks cx, cp, ca. Default: level 23."""
        self.jax = jax = jl.jd.setup(); import jax.numpy as jnp
        self.jnp = jnp
        X = np.load(G / "projection_ctx.npz") if ctx is None else ctx
        co = np.load(jl.MECH / "problems" / "nll_seed=0.npz")["clone_obs"] if ctx is None else ctx["clone_obs"]
        self.clone_obs = np.asarray(co); self.K = K = len(self.clone_obs)
        self.n = n = X["T_cell"].shape[1]
        self.T_cell, self.N_ai = X["T_cell"], X["N_ai"]
        self.truth = np.concatenate([self.T_cell, np.zeros((4, n, 1))], -1)                 # [A, n, n + 1]
        self.w = self.N_ai / self.N_ai.sum()
        self.tx, self.ta, self.tp, self.cx, self.ca, self.cp = (X[k] for k in ("tx", "ta", "tp", "cx", "ca", "cp"))
        assert (self.cell_symbol_check(X)), "clone vocabulary does not match the evaluator's cell observations"
        mask = np.where(self.clone_obs[None, :] == np.arange(self.clone_obs.max() + 1)[:, None], 0., -np.inf)   # [n_obs, K]
        self.mask = jnp.asarray(mask)
        # one-hot helpers
        self.TA = jnp.asarray(np.eye(4)[self.ta]); self.TP = jnp.asarray(np.eye(n)[self.tp[:, :-1]])   # [B, L-1, *]
        self.CP = jnp.asarray(np.eye(n)[self.cp])                                                       # [B, L, n]
        # non-self rows: truth not a pure self-loop (all rows observed)
        self.move = np.array([[self.T_cell[a, s, s] < 1 - 1e-12 for s in range(n)] for a in range(4)])
        self.idx = np.arange(n)
        jit = jax.jit
        self.beliefs = jit(lambda logT: (self._filter(logT, self.tx, self.ta), self._filter(logT, self.cx, self.ca)))
        self.soft_full = jit(lambda W: self._soft(W, frozen=False))
        self.soft_frozen_vg = jit(jax.value_and_grad(lambda W, Wr: self._soft(W, frozen=True, Wref=Wr)[0]))
        self.soft_full_vg = jit(jax.value_and_grad(lambda W: self._soft(W, frozen=False)[0]))
        self.hvp_full = jit(lambda W, v: jax.jvp(jax.grad(lambda w: self._soft(w, frozen=False)[0]), (W,), (v,))[1])
        self.hvp_frozen = jit(lambda W, v: jax.jvp(jax.grad(lambda w: self._soft(w, frozen=True, Wref=W)[0]), (W,), (v,))[1])
        self.hard_vg = jit(jax.value_and_grad(lambda W, M, Om: self._hard(W, M, Om)[0]))
        self.hard_hvp = jit(lambda W, M, Om, v: jax.jvp(jax.grad(lambda w: self._hard(w, M, Om)[0]), (W,), (v,))[1])
        self.hard_all = jit(lambda W, M, Om: self._hard(W, M, Om))

    def cell_symbol_check(self, X):
        """Each observed symbol along the walks must be emitted by some clone of the same index."""
        co = X["cell_obs"]
        return bool(np.all(co[X["tp"]] == X["tx"]) and np.all(co[X["cp"]] == X["cx"]))

    # ------------------------------------------------------------------ filtering (as dc.filter_walk, monolithic)
    def _filter(self, logT, x, a):
        jax, jnp = self.jax, self.jnp
        from jax.scipy.special import logsumexp

        def one(xw, aw):
            b0 = self.mask[xw[0]]; b0 = b0 - logsumexp(b0)

            def step(b, inp):
                at, xn = inp
                nb = logsumexp(b[:, None] + logT[at], axis=0) + self.mask[xn]
                nb = nb - logsumexp(nb)
                return nb, nb
            _, bs = jax.lax.scan(step, b0, (aw, xw[1:]))
            return jnp.exp(jnp.concatenate([b0[None], bs], 0))
        return jax.vmap(one)(jnp.asarray(x), jnp.asarray(a))                                   # [B, L, K]

    # ------------------------------------------------------------------ projections
    def _tv_parts(self, P):
        """Occupancy-weighted action TV and non-self TV of P [A, n, n + 1] against the cell truth."""
        jnp = self.jnp
        tv_rows = 0.5 * jnp.abs(P - self.truth).sum(-1)
        tv = (tv_rows * self.w).sum()
        Pn = P.at[:, self.idx, self.idx].set(0.)
        Pn = jnp.where(Pn.sum(-1, keepdims=True) > 0, Pn / jnp.maximum(Pn.sum(-1, keepdims=True), 1e-300),
                       jnp.zeros_like(Pn).at[..., -1].set(1.))
        tn = self.truth.copy(); tn[:, self.idx, self.idx] = 0.
        tn = tn / np.maximum(tn.sum(-1, keepdims=True), 1e-300)
        nrows = 0.5 * jnp.abs(Pn - tn).sum(-1)
        wm = np.where(self.move, self.N_ai, 0.)
        return tv, (nrows * wm).sum() / wm.sum(), tv_rows

    def _soft(self, W, frozen, Wref=None):
        jax, jnp = self.jax, self.jnp
        logT = jax.nn.log_softmax(W, -1); T = jnp.exp(logT)
        if frozen:                                                       # alignment evaluated at Wref, no gradient
            bt, bc = (jax.lax.stop_gradient(b) for b in self.beliefs(jax.nn.log_softmax(Wref, -1)))
        else:
            bt, bc = self.beliefs(logT)
        S = jnp.einsum("blk,bln->kn", bc, self.CP)                                             # calibration co-occurrence
        smap = S / jnp.maximum(S.sum(1, keepdims=True), 1e-300)
        seen = (S.sum(1) > 1e-9).astype(S.dtype)
        to_cell = jnp.concatenate([smap * seen[:, None], (1 - seen)[:, None]], 1)              # [K, n + 1]
        Wsrc = jnp.einsum("blk,bla,bls->aks", bt[:, :-1], self.TA, self.TP)                    # [A, K, n]
        dest = jnp.einsum("akl,lj->akj", T, to_cell)
        mass = Wsrc.sum(1)                                                                     # [A, n]
        P = jnp.einsum("aks,akj->asj", Wsrc, dest) / jnp.maximum(mass[..., None], 1e-300)
        P = jnp.where(mass[..., None] > 0, P, jnp.zeros_like(P).at[..., -1].set(1.))
        tv, ntv, rows = self._tv_parts(P)
        unmatched = (P[..., -1] * self.w).sum()
        # per-latent disaggregated TV: sum_k omega[a, k, s] TV(dest[a, k], truth[a, s]) >= aggregated TV (convexity)
        om = Wsrc / jnp.maximum(mass[:, None, :], 1e-300)
        tv_k = 0.5 * jnp.abs(dest[:, :, None, :] - self.truth[:, None, :, :]).sum(-1)          # [A, K, n]
        disagg = ((om * tv_k).sum(1) * self.w).sum()
        return tv, dict(nonself=ntv, unmatched=unmatched, disagg=disagg, P=P, to_cell=to_cell, omega=om)

    def hard_objects(self, W, kind):
        """Alignment map M [K, n + 1] and weights Omega [A, K, n] of the canonical or held-out-hard projection."""
        bt, bc = (np.asarray(b) for b in self.beliefs(np.asarray(self.jax.nn.log_softmax(self.jnp.asarray(W), -1))))
        dt = bt.argmax(-1)                                                                     # [B, L]
        if kind == "canonical":                                                                # alignment on the test walks
            C = np.zeros((self.K, self.n)); np.add.at(C, (dt.ravel(), self.tp.ravel()), 1)
        else:                                                                                  # calibration argmax
            dc = bc.argmax(-1); C = np.zeros((self.K, self.n)); np.add.at(C, (dc.ravel(), self.cp.ravel()), 1)
        A = np.full(self.K, -1); seen = C.sum(1) > 0; A[seen] = C[seen].argmax(1)
        M = np.zeros((self.K, self.n + 1)); M[A >= 0, A[A >= 0]] = 1; M[A < 0, -1] = 1
        H = np.zeros((4, self.K, self.n)); np.add.at(H, (self.ta.ravel(), dt[:, :-1].ravel(), self.tp[:, :-1].ravel()), 1)
        if kind == "canonical":                                                                # omega: only aligned (k -> i)
            Om = np.zeros_like(H)
            for i in range(self.n):
                Ki = np.flatnonzero(A == i)
                if Ki.size:
                    d = H[:, Ki, i].sum(1)
                    for a in np.flatnonzero(d > 0):
                        Om[a, Ki, i] = H[a, Ki, i] / d[a]
        else:                                                                                  # all decoded latents
            Om = H / np.maximum(H.sum(1, keepdims=True), 1e-300)
        return M, Om, A

    def _hard(self, W, M, Om):
        jax, jnp = self.jax, self.jnp
        T = jnp.exp(jax.nn.log_softmax(W, -1))
        dest = jnp.einsum("akl,lj->akj", T, M)
        P = jnp.einsum("aks,akj->asj", Om, dest)
        empty = Om.sum(1) == 0
        P = jnp.where(empty[..., None], jnp.zeros_like(P).at[..., -1].set(1.), P)
        tv, ntv, _ = self._tv_parts(P)
        tv_k = 0.5 * jnp.abs(dest[:, :, None, :] - self.truth[:, None, :, :]).sum(-1)
        disagg = ((Om * tv_k).sum(1) * self.w).sum() + (empty * self.w).sum()
        return tv, dict(nonself=ntv, unmatched=(P[..., -1] * self.w).sum(), disagg=disagg, P=P)

    def evaluate(self, W):
        """All projected TVs at W (alignments recomputed at W)."""
        W = self.jnp.asarray(W); out = {}
        tv, ex = self.soft_full(W)
        out.update(soft_tv=float(tv), soft_nonself_tv=float(ex["nonself"]), soft_unmatched=float(ex["unmatched"]),
                   soft_disagg=float(ex["disagg"]))
        for kind in ("canonical", "heldout"):
            M, Om, A = self.hard_objects(W, kind)
            tv, ex = self.hard_all(W, self.jnp.asarray(M), self.jnp.asarray(Om))
            out.update({f"{kind}_tv": float(tv), f"{kind}_nonself_tv": float(ex["nonself"]),
                        f"{kind}_unmatched": float(ex["unmatched"]), f"{kind}_disagg": float(ex["disagg"]),
                        f"{kind}_coverage": len(np.unique(A[A >= 0])) / self.n})
        out.update(self.two_step(W))
        return out

    def two_step(self, W):
        """Homomorphism defect under the soft projection: project the two-step model (T[a1] T[a2]) vs compose the
        projected one-step model (P[a1] P[a2]); both against the true two-step dynamics. Second action uniform."""
        jax, jnp = self.jax, self.jnp
        W = jnp.asarray(W); _, ex = self.soft_full(W)
        T = np.asarray(jnp.exp(jax.nn.log_softmax(W, -1))); P = np.asarray(ex["P"]); tc = np.asarray(ex["to_cell"])
        om = np.asarray(ex["omega"]); n = self.n
        Pe = np.concatenate([P, np.zeros((4, 1, n + 1))], 1); Pe[:, n, n] = 1                  # unmatched absorbing
        Te = np.concatenate([self.T_cell, np.zeros((4, n, 1))], -1)
        d_proj, d_comp = 0., 0.
        for a1 in range(4):
            for a2 in range(4):
                direct = np.einsum("ks,kj->sj", om[a1], (T[a1] @ T[a2]) @ tc)                  # project two-step
                comp = (P[a1] @ Pe[a2])                                                        # compose projections
                truth = self.T_cell[a1] @ Te[a2]
                wa = self.w[a1] / 4
                d_proj += float((0.5 * np.abs(direct - truth).sum(-1) * wa).sum())
                d_comp += float((0.5 * np.abs(comp - truth).sum(-1) * wa).sum())
        return dict(two_step_tv_projected=d_proj, two_step_tv_composed=d_comp)


class WalkDecoder:
    """JAX backend of the two evaluation-v5 decoders for any clone layout (em_core's batched recursions). float64 is the
    reference; float32 (CPU, or Apple GPU, which has no float64) decodes in single precision, scores stay float64 sums.

      lag = 1     carried filter x lag-one evidence        == cscg_distillation_matched_eval.fixed_lag_decode(lag=1)
      lag = None  smoothed marginal of the whole sequence  == CHMM.forward x CHMM.backward, as evaluate_v5 uses them
    Both start from the uniform clone prior, return argmax clones (smallest id on ties) and causal -log2 p(x_t | x_<t).
    Sequences are passed as arguments, so one compilation serves every tensor of the same layout and sequence length.
    Several tensors T [B_m, 4, K, K] are decoded together by a vmap over the models only: the walks, their block
    indices and masks are shared. At most model_batch models x walk_batch walks are in flight; the full decoder then
    holds one filter history of 8 B_m B_w L M bytes (the smoothed argmax is taken inside the backward scan), lag-one
    none. Trajectories are never cut in time, and padded entries of a partial batch are discarded.
    """

    def __init__(self, n_clones, walk_batch=25, model_batch=1, dtype="float64", cache_dir=None):
        sys.path.insert(0, str(Path(__file__).resolve().parent / "em_prob")); import em_core as ec
        import jax, jax.numpy as jnp
        if cache_dir:                                            # compiled programs survive across evaluation processes
            jax.config.update("jax_compilation_cache_dir", str(cache_dir)); jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.2)
        jax.config.update("jax_enable_x64", dtype == "float64"); self.dtype = D = jnp.dtype(dtype)
        n_clones = np.asarray(n_clones, int); self.B, self.Bm, self.K, self.n_sym = int(walk_batch), int(model_batch), int(n_clones.sum()), len(n_clones)
        self.ids, self.valid = ids, valid = ec.padded_clones(np.repeat(np.arange(self.n_sym), n_clones)); m = self.n_sym
        a, x, y = (v.ravel() for v in np.meshgrid(np.arange(4), np.arange(m), np.arange(m), indexing="ij"))
        val = (valid[x][:, :, None] & valid[y][:, None, :]).astype(dtype); self.jax, self.jnp = jax, jnp
        clones = jnp.asarray(n_clones); mask = jnp.asarray(valid)

        def blocks(T):
            return T[a[:, None, None], ids[x][:, :, None], ids[y][:, None, :]] * val
        self.blocks = jax.jit(jax.vmap(blocks))

        def pick(w, sym):                                        # argmax over the valid clones of the symbol
            return jnp.where(mask[sym], w, -1.).argmax(-1)

        def start(x0):
            return mask[x0].astype(D) / clones[x0][:, None].astype(D)

        def lag1(G, seg, xs):
            row = G.sum(-1)
            fN, (st, c) = ec.batch_forward(G, seg, start(xs[0]), lambda f, p, c, s: (pick(f * row[s], s // m % m), c))
            return jnp.concatenate([st, pick(fN, xs[-1])[None]]), c

        def full(G, seg, xs):
            f0 = start(xs[0]); _, (nxt, c) = ec.batch_forward(G, seg, f0, lambda f, p, c, s: (p / c[:, None], c))
            b0, st = ec.batch_backward(G, seg, start(xs[-1]), (nxt, xs[1:]), lambda b, i: pick(i[0] * b, i[1]))
            return jnp.concatenate([pick(f0 * b0, xs[0])[None], st]), c
        self.run = {k: jax.jit(jax.vmap(f, in_axes=(0, None, None))) for k, f in ((1, lag1), (None, full))}

    def __call__(self, T, sequences, lag):
        """One tensor: [(states, nll bits)] per sequence (x, incoming), incoming[t] = action into x_t."""
        return self.models([T], sequences, lag)[0]

    def models(self, Ts, sequences, lag):
        """Several tensors of this clone layout on the same sequences -> one result list per tensor."""
        out = []
        for k in range(0, len(Ts), self.Bm):
            out += self._batch(list(Ts[k:k + self.Bm]), sequences, lag)
        return out

    def _batch(self, Ts, sequences, lag):
        jnp = self.jnp; G = self.blocks(jnp.asarray(np.stack(Ts + [Ts[-1]] * (self.Bm - len(Ts))), self.dtype)); m = self.n_sym
        out = [[None] * len(sequences) for _ in Ts]; first = self.ids[:, 0]
        for n in sorted({len(x) for x, _ in sequences}):
            same = [i for i, (x, _) in enumerate(sequences) if len(x) == n]
            for k in range(0, len(same), self.B):
                part = same[k:k + self.B]; pad = part + [part[-1]] * (min(self.B, len(same)) - len(part))       # one shape per length
                x = np.stack([sequences[i][0] for i in pad], 1); a = np.stack([sequences[i][1] for i in pad], 1)
                st, c = (np.asarray(v) for v in self.run[lag](G, jnp.asarray((a[1:] * m + x[:-1]) * m + x[1:], jnp.int32), jnp.asarray(x, jnp.int32)))
                c = c.astype(np.float64); st = st.astype(np.int64)
                for b in range(len(Ts)):
                    for j, i in enumerate(part):                 # a zero probability shows up as a non-finite score of this model only
                        k0 = self.valid[x[0, j]].sum(); ok = np.isfinite(c[b, :, j]).all() and (c[b, :, j] > 0).all()
                        out[b][i] = (first[x[:, j]] + st[b, :, j], -np.log2(np.r_[k0 / self.K, c[b, :, j]]) if ok else np.full(n, np.nan))
        return out


def true_model_W(eps, perm_seed=None):
    """CSCG logits of the true environment: clones bijectively assigned to cells within each symbol."""
    D = np.load(ev.EVO / "train_positions.npz"); P = dict(np.load(jl.MECH / "problems" / "nll_seed=0.npz"))
    clone_obs = np.asarray(P["clone_obs"]); X = np.load(G / "projection_ctx.npz"); co = X["cell_obs"]
    rng = np.random.default_rng(perm_seed)
    pi = np.full(len(clone_obs), -1)
    for s in np.unique(clone_obs):
        cs, ps = np.flatnonzero(clone_obs == s), np.flatnonzero(co == s)
        pi[cs] = ps if perm_seed is None else rng.permutation(ps)
    Tc = X["T_cell"][:, pi][:, :, pi]                                                        # clone -> clone
    return np.log(Tc + eps) - np.log1p(Tc.shape[-1] * eps), pi


def within_obs_perm(clone_obs, seed):
    rng = np.random.default_rng(seed); p = np.arange(len(clone_obs))
    for s in np.unique(clone_obs):
        idx = np.flatnonzero(clone_obs == s); p[idx] = rng.permutation(idx)
    return p


# =========================================================================== validate
def stored(names):
    rows = []
    for nm in names:
        f = G / f"metrics_{nm}.json"
        if f.exists():
            for r in json.loads(f.read_text()):
                rows.append((nm, r))
    return rows


KEYMAP = {"canonical_tv": "mono_analytical_canonical_action_tv", "canonical_nonself_tv": "mono_analytical_canonical_nonself_tv",
          "heldout_tv": "mono_analytical_heldout_hard_tv", "heldout_nonself_tv": "mono_analytical_heldout_hard_nonself_tv",
          "heldout_unmatched": "mono_analytical_heldout_hard_unmatched_mass", "soft_tv": "mono_analytical_soft_tv",
          "soft_nonself_tv": "mono_analytical_soft_nonself_tv", "soft_unmatched": "mono_analytical_soft_unmatched_mass"}


def stage_validate(args):
    t0 = time.perf_counter(); Pj = Proj(); OUT.mkdir(parents=True, exist_ok=True)
    pts = {nm: np.load(G / f"points_{nm}.npz") for nm in ("coarse", "lowerright", "upperright", "validation") if (G / f"points_{nm}.npz").exists()}
    errs = {k: [] for k in KEYMAP}; worst = {}
    for nm, r in stored(pts):
        lab = list(pts[nm]["labels"]).index(r["label"]) if "label" in r else r["index"]
        ours = Pj.evaluate(pts[nm]["W"][lab])
        for k, ek in KEYMAP.items():
            if ek in r and r[ek] is not None:
                e = abs(ours[k] - r[ek]); errs[k].append(e)
                if e > worst.get(k, (0, ""))[0]:
                    worst[k] = (e, f"{nm}:{r.get('label')}")
    summary = {k: dict(n=len(v), max_abs=float(max(v)) if v else None, worst=worst.get(k)) for k, v in errs.items()}
    print(json.dumps(summary, indent=1))
    # true model and permutation invariance (JAX)
    tm = {}
    for eps in (1e-4, 1e-6, 1e-8, 1e-10):
        W, _ = true_model_W(eps); tm[f"eps={eps:g}"] = Pj.evaluate(W)
    for sd in range(3):
        W, _ = true_model_W(1e-8, perm_seed=sd); tm[f"eps=1e-08,relabelled{sd}"] = Pj.evaluate(W)
    perm = {}
    for run, it in (("nll", 250), ("jepa", 250), ("nll", 5000), ("jepa", 5000)):
        W = gd.ckpt(run, it)["W"]; base = Pj.evaluate(W); d = {}
        for sd in range(5):
            p = within_obs_perm(Pj.clone_obs, sd); Wp = W[:, p][:, :, p]
            e = Pj.evaluate(Wp); d = {k: max(d.get(k, 0.), abs(e[k] - base[k])) for k in base}
        perm[f"{run}@{it}"] = d
    (OUT / "validation.json").write_text(json.dumps(dict(vs_established=summary, true_model=tm, permutation_max_abs=perm), indent=1))
    print(json.dumps(tm, indent=1)); print(json.dumps(perm, indent=1)); print(f"{time.perf_counter() - t0:.0f}s")


def stage_points(args):
    """Validation points for the established evaluator: true model, relabelled true model, permuted checkpoints."""
    Pj_clone_obs = np.asarray(dict(np.load(jl.MECH / "problems" / "nll_seed=0.npz"))["clone_obs"])
    Ws, labels = [], []
    for eps in (1e-6, 1e-10):
        W, _ = true_model_W(eps); Ws.append(W); labels.append(f"truth:eps={eps:g}")
    for sd in range(2):
        W, _ = true_model_W(1e-10, perm_seed=sd); Ws.append(W); labels.append(f"truth:eps=1e-10:relabel{sd}")
    for run, it in (("nll", 250), ("jepa", 5000)):
        W = gd.ckpt(run, it)["W"]
        for sd in range(2):
            p = within_obs_perm(Pj_clone_obs, sd); Ws.append(W[:, p][:, :, p]); labels.append(f"perm{sd}:{run}:{it}")
    np.savez(G / "points_validation.npz", W=np.stack(Ws), labels=np.array(labels), coords=np.zeros((len(Ws), 2)),
             ga=np.zeros(1), gb=np.zeros(1))
    print("validation points", labels)


# =========================================================================== landscape
def stage_landscape(args):
    from scipy.optimize import minimize
    t0 = time.perf_counter(); Pj = Proj(); jnp = Pj.jnp; Q = jg.Qmat()
    Pz = np.load(ev.EVO / "pca.npz"); mu, P2 = Pz["equal_joint_mu"], Pz["equal_joint_P"][:, :2]
    W_of = lambda c: (Q @ (mu + P2 @ np.asarray(c))).reshape(4, 40, 40)                       # noqa: E731
    lo, hi, n = args.box[0], args.box[1], args.n
    ga = np.linspace(lo, hi, n); gb = np.linspace(args.box[2], args.box[3], n)
    keys = None; F = {}
    for i, a in enumerate(ga):
        for j, b in enumerate(gb):
            e = Pj.evaluate(W_of((a, b)))
            if keys is None:
                keys = list(e); F = {k: np.full((n, n), np.nan) for k in keys}
            for k in keys:
                F[k][i, j] = e[k]
        if i % 10 == 0:
            print("row", i, f"{time.perf_counter() - t0:.0f}s", flush=True)
    # continuous in-plane minimum of the soft objective (full derivative, alignments recomputed at every point)
    QP = Q @ P2
    def fg(c):
        v, g = Pj.soft_full_vg(jnp.asarray(W_of(c)))
        return float(v), QP.T @ np.asarray(g).ravel()
    starts = [np.unravel_index(np.nanargmin(F[k]), F[k].shape) for k in ("soft_tv", "canonical_tv", "heldout_tv")]
    mins = []
    for (i, j) in starts:
        r = minimize(fg, [ga[i], gb[j]], jac=True, method="L-BFGS-B", options=dict(maxiter=500))
        mins.append(dict(start=[float(ga[i]), float(gb[j])], x=r.x.tolist(), f=float(r.fun), nit=int(r.nit),
                         grad_norm=float(np.linalg.norm(r.jac)), evaluation=Pj.evaluate(W_of(r.x))))
    # exact projected TVs at the moving teacher minima and at the projected students
    at_min = {}
    for run in ("nll", "jepa"):
        M = np.load(G / f"minima_{run}.npz"); cols = [str(c) for c in M["cols"]]
        for key, row in zip(M["keys"], M["vals"]):
            key = str(key); d = dict(zip(cols, row))
            if key.startswith(("ema@", "self@")) and key.endswith(("|lat", "|jepa")):
                at_min[f"{run}:{key}"] = dict(a=float(d["a"]), b=float(d["b"]), **Pj.evaluate(W_of((d["a"], d["b"]))))
    np.savez(OUT / f"landscape_{args.name}.npz", ga=ga, gb=gb, **{k: v for k, v in F.items()})
    np.savez(OUT / f"landscape_{args.name}.npz", ga=ga, gb=gb, **{k: v for k, v in F.items()})
    (OUT / f"landscape_{args.name}.json").write_text(json.dumps(dict(minima=mins, at_teacher_minima=at_min), indent=1))
    print(json.dumps(mins, indent=1)[:3000]); print(f"{time.perf_counter() - t0:.0f}s")


# =========================================================================== checkpoints
def stage_checkpoints(args):
    t0 = time.perf_counter(); run = args.run; Pj = Proj(); C = gd.Ctx(run); jnp = C.jnp; its = C.its
    pcs = C.Pz["equal_joint_P"][:, :3]; div = C.Pz["divergence_P"][:, :1]
    rows = []
    unit = lambda v: v / max(np.linalg.norm(v), 1e-300)                                       # noqa: E731
    for k, it in enumerate(its):
        Cd = gd.ckpt(run, it); W = jnp.asarray(Cd["W"])
        ev_ = Pj.evaluate(Cd["W"])
        grads, vals = {}, {}
        v, g = Pj.soft_full_vg(W); grads["gt_soft_full"] = np.asarray(g).ravel(); vals["gt_soft"] = float(v)
        v, g = Pj.soft_frozen_vg(W, W); grads["gt_soft_frozen"] = np.asarray(g).ravel()
        hard = {}
        for kind in ("canonical", "heldout"):
            M, Om, _ = Pj.hard_objects(Cd["W"], kind); hard[kind] = (jnp.asarray(M), jnp.asarray(Om))
            v, g = Pj.hard_vg(W, *hard[kind]); grads[f"gt_{kind}"] = np.asarray(g).ravel(); vals[f"gt_{kind}"] = float(v)
        nv, gn = C.vg_nll(W); grads["nll"] = np.asarray(gn).ravel(); vals["nll"] = float(nv)
        lq_ev = C.teacher_target(run, it); lq_self = C.self_target(Cd["W"]); lq_fin = C.teacher_target("jepa", 5000)
        for nm, lq in (("lat_evolving", lq_ev), ("lat_self", lq_self), ("lat_jepa_teacher@5000", lq_fin)):
            v, g = C.vg_lat(W, lq); grads[nm] = np.asarray(g).ravel(); vals[nm] = float(v)
        grads["jepa_evolving"] = grads["nll"] + grads["lat_evolving"]
        u = np.asarray(ev.jh.adam_update(Cd, (grads["nll"] if run == "nll" else grads["jepa_evolving"]).reshape(4, 40, 40))).ravel()
        vecs = {"adam": u}
        if k + 1 < len(its):
            Wn = gd.ckpt(run, its[k + 1])["W"]; vecs["step_next"] = (Wn - Cd["W"]).ravel()
        gt_names = ("gt_soft_full", "gt_soft_frozen", "gt_canonical", "gt_heldout")
        cos = {f"{a}|{b}": float(unit(grads[a]) @ unit(grads[b])) for a in grads for b in grads if a < b}
        desc = {vn: {g_: float(-(grads[g_] @ unit(vv))) for g_ in grads} for vn, vv in vecs.items()}
        # curvature (Rayleigh quotients) of ground-truth and training objectives along fixed direction sets
        Z = np.load(ev.EVO / "lanczos" / f"{run}_seed=0_it={it}.npz")
        dirs = {f"pc{j + 1}": C.Q @ pcs[:, j] for j in range(3)}
        dirs["div_pc1"] = C.Q @ div[:, 0]
        for j in range(2):
            for h in ("jepa_top", "jepa_neg", "nll_neg", "nll_top", "lat_top"):
                dirs[f"{h}{j + 1}"] = C.Q @ Z[f"{h}_V"][:, j].astype(np.float64)
        for gname in ("gt_soft_full", "nll", "lat_evolving", "jepa_evolving"):
            dirs[f"-g_{gname}"] = -grads[gname]
        for vn, vv in vecs.items():
            dirs[vn] = vv
        curv = {}
        for dn, d in dirs.items():
            d = d / np.linalg.norm(d); v = jnp.asarray(d.reshape(4, 40, 40))
            q = lambda h: float(np.asarray(h).ravel() @ d)                                    # noqa: E731
            curv[dn] = dict(gt_soft_full=q(Pj.hvp_full(W, v)), gt_soft_frozen=q(Pj.hvp_frozen(W, v)),
                            gt_canonical=q(Pj.hard_hvp(W, *hard["canonical"], v)),
                            nll=q(C.hvp_nll(W, v)), lat_evolving=q(C.hvp_lat(W, lq_ev, v)),
                            lat_self=q(C.hvp_lat(W, lq_self, v)))
            curv[dn]["jepa_evolving"] = curv[dn]["nll"] + curv[dn]["lat_evolving"]
        rows.append(dict(iteration=it, evaluation=ev_, values=vals, cos=cos, descent=desc, curvature=curv,
                         norms={g_: float(np.linalg.norm(grads[g_])) for g_ in grads}))
        print(run, it, f"soft {ev_['soft_tv']:.4f} canon {ev_['canonical_tv']:.4f}",
              f"cos(soft_full,lat_ev) {cos['gt_soft_full|lat_evolving']:+.3f}", f"{time.perf_counter() - t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"checkpoints_{run}.json").write_text(json.dumps(rows))
    print("checkpoints", run, f"{time.perf_counter() - t0:.0f}s")


def stage_lanczos(args):
    """Short Lanczos (exact HVPs, full reorthogonalisation) on H_soft (full derivative) in reduced coordinates at
    selected checkpoints; overlap of its edge subspaces with the stored H_NLL / H_latent / H_JEPA Ritz subspaces."""
    t0 = time.perf_counter(); Pj = Proj(); jnp = Pj.jnp; Q = jg.Qmat(); res = {}
    for run in ("nll", "jepa"):
        for it in args.its:
            W = jnp.asarray(gd.ckpt(run, it)["W"])
            def mv(Zb):
                return np.stack([Q.T @ np.asarray(Pj.hvp_full(W, jnp.asarray((Q @ z).reshape(4, 40, 40)))).ravel()
                                 for z in Zb.T], 1)
            th, Y, est = ev.lanczos(mv, Q.shape[1], args.m, 0)
            o = np.argsort(th); top, neg = o[::-1][:10], o[:10]
            res_ = {e: np.linalg.norm(mv(Y[:, i]) - Y[:, i] * th[i], axis=0).tolist() for e, i in (("top", top), ("neg", neg))}
            Z = np.load(ev.EVO / "lanczos" / f"{run}_seed=0_it={it}.npz")
            ov = {}
            for end, idx in (("top", top), ("neg", neg)):
                Vg = Y[:, idx]
                for h in ("nll", "lat", "jepa"):
                    for e2 in ("top", "neg"):
                        U = Z[f"{h}_{e2}_V"][:, :20].astype(np.float64)
                        ov[f"gt_{end}10|{h}_{e2}20"] = float(np.linalg.norm(U.T @ Vg) ** 2 / Vg.shape[1])
                ov[f"gt_{end}10|random20"] = 20 / Q.shape[1]
            res[f"{run}@{it}"] = dict(top=th[top].tolist(), neg=th[neg].tolist(), residual=res_, overlap=ov)
            np.savez(OUT / f"lanczos_gt_{run}_{it}.npz", th=th, top=Y[:, top], neg=Y[:, neg])
            print(run, it, "top", th[top][:3], "neg", th[neg][:3], f"{time.perf_counter() - t0:.0f}s", flush=True)
    (OUT / "lanczos_gt.json").write_text(json.dumps(res, indent=1))


# =========================================================================== ground-truth transition NLL
FLOORS = (0., 1e-12, 1e-9, 1e-6, 1e-3)
REP_TEACHERS = (("jepa", 100), ("jepa", 250), ("jepa", 500), ("jepa", 1000), ("jepa", 5000), ("nll", 250), ("nll", 5000))


def gt_nll_parts(P, T_cell, w):
    """Occupancy-weighted NLL (nats) of the true transitions under a projected model P [A, n, n + 1] (last column =
    unmatched mass, never a valid target), for each probability floor; plus the occupancy mass on zero-probability
    true targets and the NLL over the finite rows only."""
    tgt = np.einsum("asj,asj->as", P[..., :-1], T_cell) if np.allclose(T_cell.max(-1), 1) else None
    out = {}
    zero = (tgt <= 0); out["zero_mass"] = float((w * zero).sum())
    fin = ~zero
    out["nll_finite_rows"] = float((w * np.where(fin, -np.log(np.where(fin, tgt, 1.)), 0.)).sum() / max((w * fin).sum(), 1e-300))
    for f in FLOORS:
        out[f"nll_floor={f:g}"] = float((w * -np.log(np.maximum(tgt, f))).sum()) if (f > 0 or not zero.any()) else float("inf")
    out["unmatched_mass"] = float((w * P[..., -1]).sum())
    return out


def gt_nll_all(Pj, W):
    W = Pj.jnp.asarray(W); res = {}
    _, ex = Pj.soft_full(W); res["soft"] = gt_nll_parts(np.asarray(ex["P"]), Pj.T_cell, Pj.w)
    M, Om, A = Pj.hard_objects(np.asarray(W), "canonical")
    tv, ex = Pj.hard_all(W, Pj.jnp.asarray(M), Pj.jnp.asarray(Om))
    res["canonical"] = gt_nll_parts(np.asarray(ex["P"]), Pj.T_cell, Pj.w); res["canonical"]["tv"] = float(tv)
    return res


def stage_gtnll(args):
    from scipy.optimize import minimize
    t0 = time.perf_counter(); Pj = Proj(); jax, jnp = Pj.jax, Pj.jnp; Q = jg.Qmat()
    Pz = np.load(ev.EVO / "pca.npz"); mu, P2 = Pz["equal_joint_mu"], Pz["equal_joint_P"][:, :2]
    W_of = lambda c: (Q @ (mu + P2 @ np.asarray(c))).reshape(4, 40, 40)                       # noqa: E731
    D = np.load(OUT / "landscape_dense.npz"); ga, gb = D["ga"], D["gb"]; n = len(ga)
    # ---- validation: true model
    val = {}
    for eps in (1e-4, 1e-6, 1e-8, 1e-10, 1e-12):
        W, _ = true_model_W(eps); val[f"truth eps={eps:g}"] = gt_nll_all(Pj, W)
    for sd in range(3):
        W, _ = true_model_W(1e-10, perm_seed=sd); val[f"truth eps=1e-10 relabelled{sd}"] = gt_nll_all(Pj, W)
    print(json.dumps({k: {m: (v[m]["nll_floor=0"], v[m]["zero_mass"]) for m in v} for k, v in val.items()}), flush=True)
    # ---- grid: ground-truth NLL (canonical / soft), observation NLL, latent KL at representative teachers
    keys = None; F = {}
    Ls = {r: ev.Light(r) for r in ("nll", "jepa")}
    LQ = {r: jnp.stack([Ls[r].lq(gd.ckpt(r, it)["teacher"]) for rr, it in REP_TEACHERS if rr == r]) for r in ("nll", "jepa")}
    tnames = {r: [f"{r}@{it}" for rr, it in REP_TEACHERS if rr == r] for r in ("nll", "jepa")}
    Ws = np.stack([W_of((a, b)) for a in ga for b in gb])
    for r in ("nll", "jepa"):
        on, lat = Ls[r].eval_multi(Ws, LQ[r])
        F["obs_nll"] = on.reshape(n, n)
        for k, nm in enumerate(tnames[r]):
            F[f"lat_{nm}"] = lat[:, k].reshape(n, n); F[f"jepa_{nm}"] = (on + lat[:, k]).reshape(n, n)
    print("training-objective grid", f"{time.perf_counter() - t0:.0f}s", flush=True)
    for idx, W in enumerate(Ws):
        e = gt_nll_all(Pj, W)
        flat = {f"{m}_{k}": v for m in e for k, v in e[m].items()}
        if keys is None:
            keys = list(flat); F.update({k: np.full(n * n, np.nan) for k in keys})
        for k in keys:
            F[k][idx] = flat[k]
        if idx % 400 == 0:
            print("gt grid", idx, f"{time.perf_counter() - t0:.0f}s", flush=True)
    for k in keys:
        F[k] = F[k].reshape(n, n)
    # ---- continuous in-plane minimum of the soft ground-truth NLL (smooth; floor irrelevant: soft targets > 0)
    def soft_nll(Wj):
        _, ex = Pj._soft(Wj, frozen=False); P = ex["P"]
        return (Pj.w * -jnp.log(jnp.einsum("asj,asj->as", P[..., :-1], Pj.T_cell))).sum()
    vg = jax.jit(jax.value_and_grad(soft_nll)); QP = Q @ P2
    def fg(c):
        v, g = vg(jnp.asarray(W_of(c))); return float(v), QP.T @ np.asarray(g).ravel()
    mins = []
    for k in ("soft_nll_floor=0", "canonical_nll_floor=1e-12", "obs_nll"):
        i, j = np.unravel_index(np.nanargmin(F[k]), F[k].shape)
        r_ = minimize(fg, [ga[i], gb[j]], jac=True, method="L-BFGS-B", options=dict(maxiter=500))
        mins.append(dict(start_from=k, start=[float(ga[i]), float(gb[j])], x=r_.x.tolist(), f=float(r_.fun), nit=int(r_.nit),
                         grad_norm=float(np.linalg.norm(r_.jac))))
    # ---- actual and projected checkpoints
    ck = {}
    for r in ("nll", "jepa"):
        for it in ev.its_of(r):
            W = gd.ckpt(r, it)["W"]; z = Q.T @ W.ravel(); c = P2.T @ (z - mu)
            ck[f"actual:{r}:{it}"] = gt_nll_all(Pj, W); ck[f"proj:{r}:{it}"] = gt_nll_all(Pj, W_of(c))
            ck[f"proj:{r}:{it}"]["coords"] = c.tolist()
    np.savez(OUT / "gtnll_dense.npz", ga=ga, gb=gb, **F)
    (OUT / "gtnll.json").write_text(json.dumps(dict(validation=val, soft_minima=mins, checkpoints=ck, teachers=tnames), indent=1))
    print(json.dumps(mins, indent=1)); print(f"{time.perf_counter() - t0:.0f}s")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=("validate", "points", "landscape", "checkpoints", "lanczos", "gtnll"))
    p.add_argument("--run", choices=("nll", "jepa"))
    p.add_argument("--name", default="dense")
    p.add_argument("--n", type=int, default=61)
    p.add_argument("--box", type=float, nargs=4, default=(-140., 260., -160., 160.))
    p.add_argument("--its", type=int, nargs="+", default=(250, 500, 1000, 5000))
    p.add_argument("--m", type=int, default=120)
    a = p.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    dict(validate=stage_validate, points=stage_points, landscape=stage_landscape, checkpoints=stage_checkpoints,
         lanczos=stage_lanczos, gtnll=stage_gtnll)[a.stage](a)


if __name__ == "__main__":
    main()
