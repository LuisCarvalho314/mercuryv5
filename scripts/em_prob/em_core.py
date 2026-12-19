"""JAX full-sequence EM for CSCG: conventional (Baum-Welch) and asymmetric teacher-supervised EM.

Model (unchanged from the mechanism study): T[a, i, j] = P(z' = j | z = i, a), rows normalised per (action, source
clone) ("action-conditioned"); deterministic emissions clone_obs (clones contiguous per symbol); initial belief
uniform over the clones of x_0, fixed, not learned. Actions are source aligned: a[t] causes x[t + 1].

Inference is block-sparse: belief at t lives on C(x_t) only, padded to M = max clones per symbol; the transition
block B_t = T[a_t, C(x_t), C(x_{t+1})] is gathered once per tensor ([n, M, M]); scaled (normalised) forward and
backward recursions in probability space inside lax.scan. Exact zeros (oracle teacher) are kept as zeros.

Sufficient statistics (n = number of transitions)
  xi_t(i, j)  = alpha_t(i) B_t(i, j) beta_{t+1}(j) / Z_t                       Baum-Welch pair posterior
              = f_t(i) T_ij q_{t+1}(j) / p_{t+1}(j)                             (identity; f = alpha, p = f_t B_t)
  D_t(i, j)   = f_t(i) T_ij q^R_{t+1}(j) / p_{t+1}(j)                           teacher-supervised responsibilities
  with q^R the smoothed full-trajectory posterior of the teacher tensor R (distillation.replay_terms' D with the
  full-sequence causal filter as source belief and full-sequence teacher smoothing as target).

Updates (pseudocount kappa added to every entry, then row normalisation, as offline_jepa / distillation EM):
  NLL EM          T' = rowNorm(sum_t xi_t + kappa)
  asymmetric EM   T' = rowNorm(sum_t D_t(T; R) + kappa)
  EMA teacher     R' = beta R + (1 - beta) T'  (probability space, after every EM iteration; beta = 2^(-1/h);
                  beta = 0 is the immediate teacher R = T, for which D == xi exactly)

Objectives (per transition, nats)
  nll      = -(1/n) sum_t log P_T(x_{t+1} | x_{<=t})
  total    = (1/n) sum_t KL(q^R_{t+1} || p_{t+1})  over all clones            (== gradient mono_jepa loss)
  latent   = total - nll = (1/n) sum_t KL(q^R_{t+1} || p~_{t+1})               (within-class KL vs student filter)
The asymmetric M-step is the exact minimiser of (1/n) sum_t CE(q^R_{t+1}, f_t T[a_t]) - (kappa/n) sum log T with
the student's filtering beliefs f_t held at their E-step values (an MM / generalised-EM step for that surrogate).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import lax  # noqa: E402

jax.config.update("jax_enable_x64", True)


@dataclass
class Layout:
    """Static gather indices of one observation/action sequence (numpy, built once)."""
    n_states: int
    M: int
    src: np.ndarray       # [n, M] clone ids of C(x_t) (padded with 0)
    dst: np.ndarray       # [n, M] clone ids of C(x_{t+1})
    vsrc: np.ndarray      # [n, M] bool validity
    vdst: np.ndarray
    act: np.ndarray       # [n]
    init: np.ndarray      # [M] uniform over C(x_0)
    seg: np.ndarray       # [n] index of the (a, x_t, x_{t+1}) triple
    seg_a: np.ndarray     # [S] per-triple action, source symbol, destination symbol
    seg_x: np.ndarray
    seg_y: np.ndarray
    n_seg: int
    x: np.ndarray
    a: np.ndarray
    clone_obs: np.ndarray


def layout(x, a, clone_obs):
    x = np.asarray(x, int); a = np.asarray(a, int); co = np.asarray(clone_obs, int)
    n_sym = co.max() + 1; counts = np.bincount(co, minlength=n_sym); starts = np.r_[0, np.cumsum(counts)][:-1]
    assert np.array_equal(co, np.repeat(np.arange(n_sym), counts)), "clones must be contiguous per symbol"
    M = int(counts.max()); r = np.arange(M)
    ids = starts[:, None] + np.minimum(r[None, :], counts[:, None] - 1); valid = r[None, :] < counts[:, None]
    trip = a * n_sym * n_sym + x[:-1] * n_sym + x[1:]
    uniq, seg = np.unique(trip, return_inverse=True)
    init = valid[x[0]] / counts[x[0]]
    return Layout(len(co), M, ids[x[:-1]], ids[x[1:]], valid[x[:-1]], valid[x[1:]], a, init.astype(float),
                  seg, uniq // (n_sym * n_sym), (uniq // n_sym) % n_sym, uniq % n_sym, len(uniq), x, a, co)


class EM:
    """Jitted full-sequence inference and EM updates for one Layout."""

    def __init__(self, L: Layout, kappa: float = 0.002):
        self.L, self.kappa = L, float(kappa)
        src, dst = jnp.asarray(L.src), jnp.asarray(L.dst)
        vmask = jnp.asarray(L.vsrc[:, :, None] & L.vdst[:, None, :], dtype=jnp.float64)
        act = jnp.asarray(L.act); init = jnp.asarray(L.init); seg = jnp.asarray(L.seg)
        K = L.n_states
        # scatter map of per-triple [M, M] blocks into dense [A, K, K]
        n_sym = L.clone_obs.max() + 1; counts = np.bincount(L.clone_obs, minlength=n_sym)
        starts = np.r_[0, np.cumsum(counts)][:-1]; r = np.arange(L.M)
        ids = starts[:, None] + np.minimum(r[None, :], counts[:, None] - 1); valid = r[None, :] < counts[:, None]
        sa, sx, sy = L.seg_a, L.seg_x, L.seg_y
        flat = (sa[:, None, None] * K * K + ids[sx][:, :, None] * K + ids[sy][:, None, :])        # [S, M, M]
        sval = (valid[sx][:, :, None] & valid[sy][:, None, :]).astype(float)
        flat_j, sval_j = jnp.asarray(flat.reshape(-1)), jnp.asarray(sval.reshape(-1))
        n = len(L.act)

        def blocks(T):
            return T[act[:, None, None], src[:, :, None], dst[:, None, :]] * vmask                 # [n, M, M]

        def forward(B):
            def step(f, b):
                p = f @ b; c = p.sum()
                return p / c, (f, p, c)
            fN, (fs, ps, cs) = lax.scan(step, init, B)
            return fs, ps, cs, fN                    # f_t (t < n), unnormalised p_{t+1} = f_t B_t, c_t, f_n

        def backward(B):
            def step(b, blk):
                nb = blk @ b; nb = nb / nb.sum()
                return nb, b                          # emits beta_{t+1}
            ones = jnp.asarray(L.vdst[-1], dtype=jnp.float64)
            b0, bnext = lax.scan(step, ones, B, reverse=True)
            return b0, bnext                          # beta_0, beta_{t+1} for t < n

        def infer(T):
            """Full-sequence smoothing: f_t, p_{t+1}, log c_t, beta_{t+1}, q_{t+1} (all t < n), q_0, blocks."""
            B = blocks(T)
            fs, ps, cs, fN = forward(B)
            b0, bnext = backward(B)
            q0 = init * b0; q0 = q0 / q0.sum()
            fnext = ps / cs[:, None]
            qn = fnext * bnext; qn = qn / qn.sum(-1, keepdims=True)
            return dict(B=B, f=fs, p=ps, logc=jnp.log(cs), q_next=qn, q0=q0)

        def scatter(stat):                           # [n, M, M] -> dense [A, K, K]
            per = jax.ops.segment_sum(stat, seg, num_segments=L.n_seg)
            return jnp.zeros(4 * K * K).at[flat_j].add(per.reshape(-1) * sval_j).reshape(4, K, K)

        def resp(I, q_target):
            """Responsibilities f_t(i) B_t(i, j) q_{t+1}(j) / p_{t+1}(j); == xi_t when q_target = own q_next."""
            ratio = jnp.where(q_target > 0, q_target / jnp.where(I["p"] > 0, I["p"], 1.), 0.)
            return I["f"][:, :, None] * I["B"] * ratio[:, None, :]

        def resp_exact(I, q_target):
            """Exact statistics S of the full objective J = sum_t KL(q_{t+1} || f_t(T) T[a_t]) (filter NOT detached):
            dJ/dT = -sum_u S_u / T (Fisher identity on both terms of -log p_{t+1}(j) = -log P(x_{0:t}, z_{t+1}=j)
            + log P(x_{0:t})). S_u = D_u + f_u(i) B_u(i,j) [G_{u+1} - H_{u+1}](j) / c_u, with
              G_u = w_u + B_u G_{u+1} / c_u,  w_u(i) = sum_j B_u(i,j) q_{u+1}(j) / p_{u+1}(j)   (clamped prefixes)
              H_u = 1_{C(x_u)} + B_u H_{u+1} / c_u                                            (free prefixes)
            G_n = H_n = 0. The correction is sum_{t>u} Cov_{z | x_{0:t}}(pair_u, w_t(z_t)): zero total mass, may be
            negative entrywise."""
            ratio = jnp.where(q_target > 0, q_target / jnp.where(I["p"] > 0, I["p"], 1.), 0.)
            D = I["f"][:, :, None] * I["B"] * ratio[:, None, :]
            w = D.sum(-1) / jnp.where(I["f"] > 0, I["f"], 1.)                           # [n, M] on C(x_u)
            cs = jnp.exp(I["logc"]); ones = jnp.asarray(L.vsrc, dtype=jnp.float64)

            def step(carry, inp):
                G, H = carry; blk, wu, cu, one = inp
                emit = (G - H) / cu
                return (wu + blk @ G / cu, one + blk @ H / cu), emit
            z = jnp.zeros(L.M)
            _, diff = lax.scan(step, (z, z), (I["B"], w, cs, ones), reverse=True)
            return D + I["f"][:, :, None] * I["B"] * diff[:, None, :]

        def kl_terms(I, q_target):
            """per-step KL(q || p) over all clones and the NLL; p_{t+1}(j) = (f_t B_t)_j on C(x_{t+1})."""
            lq = jnp.log(jnp.where(q_target > 0, q_target, 1.)); lp = jnp.log(jnp.where(I["p"] > 0, I["p"], 1.))
            kl = jnp.sum(jnp.where(q_target > 0, q_target * (lq - lp), 0.), -1)
            return kl, -I["logc"]

        def m_step(C):
            C = C + self.kappa
            return C / C.sum(-1, keepdims=True)

        def prior_term(T):
            return -self.kappa * jnp.sum(jnp.log(T))

        def step_nll(T):
            I = infer(T)
            C = scatter(resp(I, I["q_next"]))
            nll = -I["logc"].sum() / n
            return m_step(C), dict(nll=nll, map_objective=nll + prior_term(T) / n)

        def step_asym(T, R):
            I = infer(T); IR = infer(R)
            C = scatter(resp(I, IR["q_next"]))
            kl, nlls = kl_terms(I, IR["q_next"])
            total, nll = kl.sum() / n, nlls.sum() / n
            return m_step(C), dict(nll=nll, total=total, latent=total - nll, teacher_nll=-IR["logc"].sum() / n,
                                   surrogate_map_objective=total + prior_term(T) / n)

        self.blocks, self.infer, self.scatter, self.resp = jax.jit(blocks), jax.jit(infer), jax.jit(scatter), jax.jit(resp)
        self.kl_terms, self.m_step, self.resp_exact = jax.jit(kl_terms), jax.jit(m_step), jax.jit(resp_exact)
        self.step_nll, self.step_asym = jax.jit(step_nll), jax.jit(step_asym)
        self.n = n

    def counts_nll(self, T):
        I = self.infer(T); return self.scatter(self.resp(I, I["q_next"]))

    def counts_asym(self, T, R=None, q_target=None):
        I = self.infer(T)
        if q_target is None:
            q_target = self.infer(R)["q_next"]
        return self.scatter(self.resp(I, q_target))


def oracle_tensor(T_true, pi):
    """Oracle teacher in clone coordinates: T_true[a, pi(c), pi(c')] (exact zeros kept)."""
    return np.asarray(T_true)[:, pi][:, :, pi]


def fisher_rao_rows(T1, T2):
    """Per-row categorical Fisher-Rao geodesic distance 2 arccos(sum sqrt(p q)) [A, K]."""
    bc = np.clip(np.sum(np.sqrt(np.asarray(T1) * np.asarray(T2)), -1), 0., 1.)
    return 2 * np.arccos(bc)


class EMPacked:
    """Memory-efficient full-sequence EM with the same inference, statistics and updates as EM (validated against EM,
    CHMM Baum-Welch and distillation.replay_terms): no [n, M, M] array is formed.

    Blocks are gathered once per distinct (action, x_t, x_{t+1}) triple, G [S, M, M] (S <= 4 n_sym^2), and indexed per
    step inside the forward / backward lax.scan (exact full-sequence messages; only [n, M] messages are stored). Since
    B_t = G[seg_t], the per-triple sum of the responsibilities f_t(i) B_t(i, j) r_t(j) (r = q_target / p) is
    G[s] * (sum_{t in s} f_t r_t^T), accumulated by `stats`:
      'gemm'     transitions sorted by triple once (static), one [M, n_s] @ [n_s, M] product per triple
      'chunked'  lax.scan over fixed chunks of `chunk` transitions, segment_sum of the chunk's outer products
      'scan'     lax.scan over transitions, acc[seg_t] += f_t r_t^T
    The tensors T (and R) are fixed for the whole pass; one M-step per call, exactly as EM.step_nll / EM.step_asym.

    `inference` selects how the same exact messages are computed (temporal parallelisation of Hassan, Sarkka and
    Garcia-Fernandez 2021 on the observation-conditioned blocks B_t; every product is rescaled, and the per-step scales
    c_t = sum(f_t B_t) are recomputed from the normalised filter, so likelihoods are those of the sequential pass):
      'sequential'   the lax.scan recursions above, O(n M^2) work, O(n) depth
      'associative'  lax.associative_scan prefix (and reverse suffix) products, O(n M^3) work, O(log n) depth
      'tree'         pairwise products up a binary tree once, then filter and backward VECTORS down it: one set of
                     n - 1 matrix products shared by both passes, O(log n) depth
    The two parallel forms hold [n, M, M] blocks.
    """

    def __init__(self, L: Layout, kappa: float = 0.002, stats: str = "gemm", chunk: int = 1024, inference: str = "sequential"):
        self.L, self.kappa, self.stats, self.chunk = L, float(kappa), stats, int(chunk)
        K, M, n = L.n_states, L.M, len(L.act)
        n_sym = L.clone_obs.max() + 1; counts = np.bincount(L.clone_obs, minlength=n_sym)
        starts = np.r_[0, np.cumsum(counts)][:-1]; r = np.arange(M)
        ids = starts[:, None] + np.minimum(r[None, :], counts[:, None] - 1); valid = r[None, :] < counts[:, None]
        sa, sx, sy = L.seg_a, L.seg_x, L.seg_y
        g_a, g_src, g_dst = jnp.asarray(sa), jnp.asarray(ids[sx]), jnp.asarray(ids[sy])
        sval = jnp.asarray((valid[sx][:, :, None] & valid[sy][:, None, :]).astype(float))           # [S, M, M]
        flat = (sa[:, None, None] * K * K + ids[sx][:, :, None] * K + ids[sy][:, None, :])
        flat_j, sval_j = jnp.asarray(flat.reshape(-1)), sval.reshape(-1)
        seg = jnp.asarray(L.seg); init = jnp.asarray(L.init); S = L.n_seg
        last = jnp.asarray(L.vdst[-1], dtype=jnp.float64)
        order = np.argsort(L.seg, kind="stable"); bounds = np.r_[0, np.cumsum(np.bincount(L.seg, minlength=S))]
        order_j = jnp.asarray(order)
        if stats == "chunked":                                   # padding rows have f = r = 0: no contribution
            assert self.chunk > 0, "chunked accumulation needs a positive chunk size"
            n_pad = -n % self.chunk; seg_pad = jnp.asarray(np.r_[L.seg, np.zeros(n_pad, int)].reshape(-1, self.chunk))

        def gather(T):
            return T[g_a[:, None, None], g_src[:, :, None], g_dst[:, None, :]] * sval                   # [S, M, M]

        def forward(G):
            def step(f, s):
                p = f @ G[s]; c = p.sum()
                return p / c, (f, p, c)
            fN, (fs, ps, cs) = lax.scan(step, init, seg)
            return fs, ps, cs, fN

        def backward(G):
            def step(b, s):
                nb = G[s] @ b; nb = nb / nb.sum()
                return nb, b
            b0, bnext = lax.scan(step, last, seg, reverse=True)
            return b0, bnext

        def scaled(V, axes=(-1,)):
            return V / V.sum(axes, keepdims=True)

        def from_filter(B, fs):                                  # per-step predictions and scales of the normalised filter
            ps = jnp.einsum("ti,tij->tj", fs, B); cs = ps.sum(-1)
            return fs, ps, cs, ps[-1] / cs[-1]

        def forward_associative(B):
            P = lax.associative_scan(lambda a, b: scaled(a @ b, (-2, -1)), B)                          # B_0 ... B_t
            return from_filter(B, jnp.concatenate([init[None], scaled(jnp.einsum("i,tij->tj", init, P[:-1]))]))

        def backward_associative(B):
            P = lax.associative_scan(lambda a, b: scaled(b @ a, (-2, -1)), B, reverse=True)            # B_t ... B_{n-1}
            b = scaled(jnp.einsum("tij,j->ti", P, last))
            return b[0], jnp.concatenate([b[1:], last[None]])

        def tree_products(B):
            levels = [B]
            while len(levels[-1]) > 1:
                C = levels[-1]; h = len(C) // 2; D = scaled(C[0:2 * h:2] @ C[1:2 * h:2], (-2, -1))
                levels.append(jnp.concatenate([D, C[2 * h:]]) if len(C) % 2 else D)
            return levels

        def interleave(left, right):                             # left has one more entry when the level is odd
            h = len(right); out = jnp.stack([left[:h], right], 1).reshape(2 * h, M)
            return jnp.concatenate([out, left[h:]]) if len(left) > h else out

        def forward_tree(levels, init=init):
            f = init[None]                                       # filter at the start of every node
            for C in levels[-2::-1]:
                h = len(C) // 2; f = interleave(f, scaled(jnp.einsum("ti,tij->tj", f[:h], C[0:2 * h:2])))
            return from_filter(levels[0], f)

        def backward_tree(levels, last=last):
            b = last[None]                                       # backward message at the end of every node
            for C in levels[-2::-1]:
                h = len(C) // 2; l = scaled(jnp.einsum("tij,tj->ti", C[1:2 * h:2], b[:h]))
                b = interleave(jnp.concatenate([l, b[h:]]), b[:h])
            return scaled(levels[0][0] @ b[0]), b

        def messages(G):
            if inference == "sequential":
                return forward(G), backward(G)
            B = G[seg]
            if inference == "associative":
                return forward_associative(B), backward_associative(B)
            assert inference == "tree", inference
            levels = tree_products(B)
            return forward_tree(levels), backward_tree(levels)

        def infer(T):
            G = gather(T)
            (fs, ps, cs, fN), (b0, bnext) = messages(G)
            q0 = init * b0; q0 = q0 / q0.sum()
            fnext = ps / cs[:, None]
            qn = fnext * bnext; qn = qn / qn.sum(-1, keepdims=True)
            return dict(G=G, f=fs, p=ps, logc=jnp.log(cs), q_next=qn, q0=q0)

        def outer_sums(f, r):                                                                          # [S, M, M]
            if self.stats == "gemm":
                fo, ro = f[order_j], r[order_j]
                return jnp.stack([fo[bounds[s]:bounds[s + 1]].T @ ro[bounds[s]:bounds[s + 1]] for s in range(S)])
            if self.stats == "chunked":
                fc = jnp.concatenate([f, jnp.zeros((n_pad, M))]).reshape(-1, self.chunk, M)
                rc = jnp.concatenate([r, jnp.zeros((n_pad, M))]).reshape(-1, self.chunk, M)

                def step(acc, inp):
                    fb, rb, sb = inp
                    return acc + jax.ops.segment_sum(fb[:, :, None] * rb[:, None, :], sb, num_segments=S), None
                acc, _ = lax.scan(step, jnp.zeros((S, M, M)), (fc, rc, seg_pad))
                return acc
            if self.stats == "scan":
                def step(acc, inp):
                    ft, rt, st = inp
                    return acc.at[st].add(ft[:, None] * rt[None, :]), None
                acc, _ = lax.scan(step, jnp.zeros((S, M, M)), (f, r, seg))
                return acc
            raise ValueError(self.stats)

        def counts(I, q_target):
            """Dense [A, K, K] sum_t f_t(i) B_t(i, j) q_target(j) / p_{t+1}(j)  (== EM.scatter(EM.resp(I, q_target)))."""
            ratio = jnp.where(q_target > 0, q_target / jnp.where(I["p"] > 0, I["p"], 1.), 0.)
            per = I["G"] * outer_sums(I["f"], ratio)
            return jnp.zeros(4 * K * K).at[flat_j].add(per.reshape(-1) * sval_j).reshape(4, K, K)

        def kl_terms(I, q_target):
            lq = jnp.log(jnp.where(q_target > 0, q_target, 1.)); lp = jnp.log(jnp.where(I["p"] > 0, I["p"], 1.))
            kl = jnp.sum(jnp.where(q_target > 0, q_target * (lq - lp), 0.), -1)
            return kl, -I["logc"]

        def m_step(C):
            C = C + self.kappa
            return C / C.sum(-1, keepdims=True)

        def prior_term(T):
            return -self.kappa * jnp.sum(jnp.log(T))

        def step_nll(T):
            I = infer(T)
            C = counts(I, I["q_next"])
            nll = -I["logc"].sum() / n
            return m_step(C), dict(nll=nll, map_objective=nll + prior_term(T) / n)

        def step_asym(T, R):
            I = infer(T); IR = infer(R)
            C = counts(I, IR["q_next"])
            kl, nlls = kl_terms(I, IR["q_next"])
            total, nll = kl.sum() / n, nlls.sum() / n
            return m_step(C), dict(nll=nll, total=total, latent=total - nll, teacher_nll=-IR["logc"].sum() / n,
                                   surrogate_map_objective=total + prior_term(T) / n)

        self.gather, self.messages, self.forward, self.backward = gather, messages, forward, backward
        self.forward_associative, self.backward_associative = forward_associative, backward_associative
        self.tree_products, self.forward_tree, self.backward_tree = tree_products, forward_tree, backward_tree; self.seg_j = seg
        self.infer, self.counts, self.kl_terms, self.m_step = jax.jit(infer), jax.jit(counts), jax.jit(kl_terms), jax.jit(m_step)
        self.step_nll, self.step_asym = jax.jit(step_nll), jax.jit(step_asym)
        self.n = n


# --------------------------------------------------------------------------- batches of sequences
def padded_clones(clone_obs):
    """Clone ids [n_sym, M] of every symbol (padded with the last clone) and their validity mask."""
    co = np.asarray(clone_obs, int); counts = np.bincount(co); starts = np.r_[0, np.cumsum(counts)][:-1]; r = np.arange(counts.max())
    return starts[:, None] + np.minimum(r[None, :], counts[:, None] - 1), r[None, :] < counts[:, None]


def batch_forward(G, seg, init, keep=lambda f, p, c, s: (f, p, c)):
    """EMPacked's scaled forward recursion for B sequences at once: G [Q, M, M] blocks, seg [n, B] block of every step,
    init [B, M]. Returns the final filter and the per-step outputs keep(f_t, f_t B_t, c_t, seg_t)."""
    def step(f, s):
        p = jnp.einsum("bi,bij->bj", f, G[s]); c = p.sum(-1)
        return p / c[:, None], keep(f, p, c, s)
    return lax.scan(step, init, seg)


def batch_backward(G, seg, last, xs=None, keep=lambda b, x: b):
    """The matching backward recursion; per-step outputs keep(beta_{t+1}, xs_t)."""
    def step(b, inp):
        s, x = inp; nb = jnp.einsum("bij,bj->bi", G[s], b)
        return nb / nb.sum(-1, keepdims=True), keep(b, x)
    return lax.scan(step, last, (seg, xs), reverse=True)


class EMBatch:
    """EMPacked's updates (gemm statistics) for B independent problems of one clone layout and one length in a single
    compiled call. Every quantity has a leading problem axis; problems share nothing but the program, and the
    sufficient statistics are accumulated separately from each problem's own sequence."""

    def __init__(self, layouts, kappa: float = 0.002):
        L = layouts[0]; B, K, M, n = len(layouts), L.n_states, L.M, len(L.act); self.n, self.kappa = n, float(kappa)
        assert all(np.array_equal(l.clone_obs, L.clone_obs) and len(l.act) == n for l in layouts), "incompatible layouts"
        ids, valid = padded_clones(L.clone_obs); n_sym = len(ids)
        code = np.stack([l.a * n_sym * n_sym + l.x[:-1] * n_sym + l.x[1:] for l in layouts], 1); uniq, seg = np.unique(code, return_inverse=True)
        seg = seg.reshape(n, B); S = len(uniq); sa, sx, sy = uniq // (n_sym * n_sym), (uniq // n_sym) % n_sym, uniq % n_sym
        sval = jnp.asarray((valid[sx][:, :, None] & valid[sy][:, None, :]).astype(float))
        src, dst = ids[sx][:, :, None], ids[sy][:, None, :]; flat = jnp.asarray((sa[:, None, None] * K * K + src * K + dst).reshape(-1))
        segB = jnp.asarray(seg + np.arange(B) * S); init = jnp.asarray(np.stack([l.init for l in layouts]))
        last = jnp.asarray(np.stack([l.vdst[-1] for l in layouts]).astype(float))
        order = [jnp.asarray(np.argsort(seg[:, b], kind="stable")) for b in range(B)]
        bounds = [np.r_[0, np.cumsum(np.bincount(seg[:, b], minlength=S))] for b in range(B)]

        def infer(T):
            G = T[:, sa[:, None, None], src, dst] * sval                                             # [B, S, M, M]
            Gf = G.reshape(B * S, M, M); _, (f, p, c) = batch_forward(Gf, segB, init); _, bn = batch_backward(Gf, segB, last)
            q = p / c[:, :, None] * bn
            return dict(G=G, f=f, p=p, logc=jnp.log(c), q_next=q / q.sum(-1, keepdims=True))        # f, p, q [n, B, M]

        def update(I, q):
            r = jnp.where(q > 0, q / jnp.where(I["p"] > 0, I["p"], 1.), 0.); out = []
            for b in range(B):
                fo, ro, e = I["f"][order[b], b], r[order[b], b], bounds[b]
                per = I["G"][b] * jnp.stack([fo[e[s]:e[s + 1]].T @ ro[e[s]:e[s + 1]] for s in range(S)])
                out.append(jnp.zeros(4 * K * K).at[flat].add((per * sval).reshape(-1)).reshape(4, K, K))
            C = jnp.stack(out) + self.kappa
            return C / C.sum(-1, keepdims=True)

        def prior(T):
            return -self.kappa * jnp.sum(jnp.log(T), (1, 2, 3))

        def step_nll(T):
            I = infer(T); nll = -I["logc"].sum(0) / n
            return update(I, I["q_next"]), dict(nll=nll, map_objective=nll + prior(T) / n)

        def step_asym(T, R):
            I = infer(T); J = infer(R); q, p = J["q_next"], I["p"]
            kl = jnp.where(q > 0, q * (jnp.log(jnp.where(q > 0, q, 1.)) - jnp.log(jnp.where(p > 0, p, 1.))), 0.)
            total, nll = kl.sum((0, 2)) / n, -I["logc"].sum(0) / n
            return update(I, q), dict(nll=nll, total=total, latent=total - nll, teacher_nll=-J["logc"].sum(0) / n,
                                      surrogate_map_objective=total + prior(T) / n)

        self.step_nll, self.step_asym = step_nll, step_asym
