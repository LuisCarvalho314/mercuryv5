"""Deep-CSCG: jointly optimised compositions of differentiable CSCGs (research prototype).

See docs/deep_cscg_formulation.md. Every layer is a grad-CSCG layer in the convention of
torch_gradient.GradCSCG: logits W with T = softmax_row(W) (action-conditioned, normalised over
destinations), log-space filtering, float64 and Keras-default Adam. Actions are source aligned:
a[t] causes x[t] -> x[t+1].

Architectures (``arm``):
  monolithic       one CSCG over observations (deterministic clone emissions).
  readout_linear   two expert CSCGs; next-observation readout softmax(R[a] [f1; f2] + c[a]).
  readout_product  two expert CSCGs; Cartesian-product readout over compatible clone pairs,
                   p(x') ∝ sum_{(i,j): o(i)=o(j)=x'} pi1(i) pi2(j) = p1(x') p2(x') (product of experts).
  concat_uniform   experts -> evidence [f1; f2] / 2 over expert-clone symbols -> output CSCG.
  concat_gated     as concat_uniform with w = softmax(V [f1; f2] + b) scaling each expert block.
  product          experts -> compatibility potentials f1(i) f2(j) over compatible clone pairs
                   -> output CSCG whose symbols are those pairs.

The composed vector is used as virtual (likelihood) evidence by the output CSCG. It is a
differentiable compatibility potential, not a calibrated joint posterior: the experts filter
independently, so f1 (x) f2 ignores their dependence.

Causality: at each step every layer first forms its prediction for x[t+1] from beliefs that
contain x[<=t] only; the scored next-observation probability is read from that prediction; only
then is x[t+1] (and the experts' updated beliefs) incorporated.

The objective of every arm is the same: mean next-observation NLL of the top readout, plus an
optional expert_nll_weight * sum_k (expert k's own next-observation NLL) (default 0).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time

import numpy as np
import torch

from .torch_gradient import NEG_INF
from .distillation import NumericalInstabilityError

ARMS = ("monolithic", "readout_linear", "readout_product", "concat_uniform", "concat_gated", "product")
EXPERT_ARMS = ARMS[1:]
OUTPUT_ARMS = ("monolithic", "concat_uniform", "concat_gated", "product")


def initial_logits(seed, n_actions, n_states, pseudocount=0.002):
    """log of the existing runners' initial tensor rowNorm(RandomState(seed).rand + kappa)."""
    T = np.random.RandomState(seed).rand(n_actions, n_states, n_states) + pseudocount
    return np.log(T / T.sum(-1, keepdims=True))


def compatible_pairs(obs1, obs2):
    """Clone pairs (i, j) with o1(i) = o2(j), ordered by observation then i then j."""
    pairs = [(i, j) for x in np.unique(np.r_[obs1, obs2])
             for i in np.flatnonzero(obs1 == x) for j in np.flatnonzero(obs2 == x)]
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


class Layer(torch.nn.Module):
    """One grad-CSCG layer over a symbol alphabet with deterministic clone -> symbol emission."""

    def __init__(self, logits, clone_symbol, clone_obs, n_obs):
        super().__init__()
        self.W = torch.nn.Parameter(torch.as_tensor(np.asarray(logits, dtype=np.float64)))
        self.register_buffer("clone_symbol", torch.as_tensor(np.asarray(clone_symbol, dtype=np.int64)))
        self.register_buffer("clone_obs", torch.as_tensor(np.asarray(clone_obs, dtype=np.int64)))
        # obs_mask[x, j] = 0 if clone j emits observation x else NEG_INF
        mask = np.where(np.arange(n_obs)[:, None] == np.asarray(clone_obs)[None, :], 0., NEG_INF)
        self.register_buffer("obs_mask", torch.as_tensor(mask))

    @property
    def n_states(self):
        return self.W.shape[1]

    def log_T(self):
        return torch.log_softmax(self.W, dim=-1)

    @staticmethod
    def normalise(log_b):
        return log_b - torch.logsumexp(log_b, dim=-1, keepdim=True)

    def predict(self, log_b, action, log_T):
        """log P(z_{t+1} | x_{<=t}): [B, N]."""
        return torch.logsumexp(log_b[:, :, None] + log_T[action], dim=1)

    def obs_log_prob(self, log_pred):
        """log P(x_{t+1} = x | x_{<=t}) for every x: [B, n_obs]."""
        return torch.logsumexp(log_pred[:, None, :] + self.obs_mask[None], dim=-1)

    def prior(self, batch):
        return torch.full((batch, self.n_states), -math.log(self.n_states), dtype=self.W.dtype,
                          device=self.W.device)


@dataclass
class StepOutput:
    log_p: torch.Tensor                       # [B] top-readout log P(x_{t+1} | x_{<=t}, a_{<=t})
    expert_log_p: list = field(default_factory=list)   # [B] per expert, own predictive
    gate: torch.Tensor | None = None          # [B, 2] gate weights used for x_{t+1}


class DeepCSCG(torch.nn.Module):
    """All six arms behind one filtering interface (init_state / step)."""

    def __init__(self, arm, n_obs, n_actions, seed, *, mono_clones=None, expert_clones=None,
                 concat_multiplicity=1, pseudocount=0.002):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        self.arm, self.n_obs, self.n_actions = arm, int(n_obs), int(n_actions)
        self.experts = torch.nn.ModuleList()
        self.output = None
        if arm == "monolithic":
            obs = np.repeat(np.arange(n_obs), mono_clones)
            self.output = Layer(initial_logits(seed, n_actions, len(obs), pseudocount), obs, obs, n_obs)
            return
        obs_k = [np.repeat(np.arange(n_obs), np.asarray(c)) for c in expert_clones]
        for k, obs in enumerate(obs_k):
            # Distinct sub-seeds: identical experts would receive identical gradients forever.
            self.experts.append(Layer(initial_logits([seed, k + 1], n_actions, len(obs), pseudocount),
                                      obs, obs, n_obs))
        offsets = np.r_[0, np.cumsum([len(o) for o in obs_k])]
        self.register_buffer("expert_offsets", torch.as_tensor(offsets))
        if arm == "readout_linear":
            width = int(offsets[-1])
            self.readout_R = torch.nn.Parameter(torch.zeros(n_actions, n_obs, width, dtype=torch.float64))
            self.readout_c = torch.nn.Parameter(torch.zeros(n_actions, n_obs, dtype=torch.float64))
        if arm in ("readout_product", "product"):
            pairs = compatible_pairs(obs_k[0], obs_k[1])
            self.register_buffer("pairs", torch.as_tensor(pairs))
            symbol_obs = obs_k[0][pairs[:, 0]]
        if arm in ("concat_uniform", "concat_gated"):
            symbol_obs = np.concatenate(obs_k)
            if arm == "concat_gated":
                # V = 0, b = 0: the gated arm starts exactly at the uniform arm.
                self.gate_V = torch.nn.Parameter(torch.zeros(2, int(offsets[-1]), dtype=torch.float64))
                self.gate_b = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
        if arm in OUTPUT_ARMS:
            m = int(concat_multiplicity) if arm.startswith("concat") else 1
            clone_symbol = np.repeat(np.arange(len(symbol_obs)), m)
            # Output clones grouped by observation for readability: sort by (obs, symbol).
            order = np.lexsort((clone_symbol, symbol_obs[clone_symbol]))
            clone_symbol = clone_symbol[order]
            self.output = Layer(initial_logits([seed, 0], n_actions, len(clone_symbol), pseudocount),
                                clone_symbol, symbol_obs[clone_symbol], n_obs)
        if arm == "readout_product":
            self.register_buffer("pair_obs", torch.as_tensor(symbol_obs))

    # ----------------------------------------------------------------- composition
    def parameter_groups(self):
        groups = {f"expert{k + 1}": [e.W] for k, e in enumerate(self.experts)}
        if self.output is not None:
            groups["output"] = [self.output.W]
        if self.arm == "concat_gated":
            groups["gate"] = [self.gate_V, self.gate_b]
        if self.arm == "readout_linear":
            groups["readout"] = [self.readout_R, self.readout_c]
        return groups

    def parameter_count(self):
        return int(sum(p.numel() for p in self.parameters()))

    def evidence(self, log_f, x):
        """Output-clone log-evidence [B, M_out] from expert log-beliefs (all supported on C_k(x)).

        Returns (log_evidence, gate). For the monolithic arm it is the hard observation mask.
        """
        if self.arm == "monolithic":
            return self.output.obs_mask[x], None
        gate = None
        if self.arm == "product":
            log_c = log_f[0][:, self.pairs[:, 0]] + log_f[1][:, self.pairs[:, 1]]
        else:
            if self.arm == "concat_gated":
                features = torch.cat([lf.exp() for lf in log_f], dim=-1)
                log_w = torch.log_softmax(features @ self.gate_V.T + self.gate_b, dim=-1)
                gate = log_w.exp()
            else:
                log_w = torch.full((log_f[0].shape[0], 2), -math.log(2.), dtype=log_f[0].dtype, device=log_f[0].device)
            log_c = torch.cat([log_f[0] + log_w[:, :1], log_f[1] + log_w[:, 1:]], dim=-1)
        log_e = log_c[:, self.output.clone_symbol]
        # Exact zeros outside C(x): the potentials are already NEG_INF there; re-mask so the
        # floor does not depend on how many NEG_INF terms were summed.
        return torch.maximum(log_e + self.output.obs_mask[x], torch.tensor(NEG_INF, dtype=log_e.dtype, device=log_e.device)), gate

    @staticmethod
    def lesioned(layer, log_f, x):
        """Uniform belief over C_k(x): the expert carries observation identity only."""
        return Layer.normalise(layer.obs_mask[x].expand_as(log_f).clone())

    # ----------------------------------------------------------------- filtering
    def init_state(self, x0, lesion=()):
        x0 = torch.as_tensor(x0)
        B = x0.shape[0]
        log_f = [Layer.normalise(e.prior(B) + e.obs_mask[x0]) for e in self.experts]
        state = dict(log_f=log_f, log_g=None)
        if self.output is not None:
            fed = self._fed(log_f, x0, lesion)
            log_e, _ = self.evidence(fed, x0)
            state["log_g"] = Layer.normalise(self.output.prior(B) + log_e)
        return state

    def _fed(self, log_f, x, lesion):
        return [self.lesioned(e, lf, x) if k in lesion else lf
                for k, (e, lf) in enumerate(zip(self.experts, log_f))]

    def step(self, state, action, x_next, x_now, lesion=()):
        """Predict x_{t+1} from x_{<=t}, score it, then incorporate x_{t+1}.

        x_now (x_t) is needed only for evidence lesions of the beliefs fed at time t.
        """
        action, x_next = torch.as_tensor(action), torch.as_tensor(x_next)
        rows = torch.arange(x_next.shape[0], device=x_next.device)
        logs_T = [e.log_T() for e in self.experts]
        expert_pred = [e.predict(lf, action, lT) for e, lf, lT in zip(self.experts, state["log_f"], logs_T)]
        expert_obs = [e.obs_log_prob(p) for e, p in zip(self.experts, expert_pred)]
        expert_log_p = [o[rows, x_next] for o in expert_obs]
        gate = None
        # ---- 1. top-level prediction of x_{t+1} (no x_{t+1} information used)
        if self.output is not None:
            log_U = self.output.log_T()
            out_pred = self.output.predict(state["log_g"], action, log_U)
            log_p = self.output.obs_log_prob(out_pred)[rows, x_next]
        else:
            fed = self._fed(state["log_f"], x_now, lesion) if lesion else state["log_f"]
            if self.arm == "readout_product":
                fed_obs = ([e.obs_log_prob(e.predict(lf, action, lT))
                            for e, lf, lT in zip(self.experts, fed, logs_T)] if lesion else expert_obs)
                joint = fed_obs[0] + fed_obs[1]          # [B, n_obs] = log sum over compatible pairs
                log_p = joint[rows, x_next] - torch.logsumexp(joint, dim=-1)
            else:  # readout_linear
                features = torch.cat([lf.exp() for lf in fed], dim=-1)
                logits = torch.einsum("bon,bn->bo", self.readout_R[action], features) + self.readout_c[action]
                log_p = torch.log_softmax(logits, dim=-1)[rows, x_next]
        # ---- 2. incorporate x_{t+1}
        new_f = [Layer.normalise(p + e.obs_mask[x_next]) for e, p in zip(self.experts, expert_pred)]
        new_state = dict(log_f=new_f, log_g=None)
        if self.output is not None:
            fed_next = self._fed(new_f, x_next, lesion)
            log_e, gate = self.evidence(fed_next, x_next)
            new_state["log_g"] = Layer.normalise(out_pred + log_e)
        return new_state, StepOutput(log_p=log_p, expert_log_p=expert_log_p, gate=gate)

    @staticmethod
    def detach(state):
        return dict(log_f=[lf.detach() for lf in state["log_f"]],
                    log_g=None if state["log_g"] is None else state["log_g"].detach())

    # ----------------------------------------------------------------- learned tensors
    def tensors(self):
        """NumPy transition tensors: experts, output, and the implied pair tensor for readout_product."""
        with torch.no_grad():
            out = dict(experts=[e.log_T().exp().numpy().copy() for e in self.experts])
            if self.output is not None:
                out["output"] = self.output.log_T().exp().numpy().copy()
            if self.arm in ("readout_product", "readout_linear"):
                out["pair"] = self.pair_tensor()
            return out

    def pair_tensor(self):
        """Implied transition over compatible pairs: T1[a,i,i'] T2[a,j,j'] restricted to compatible
        destinations and renormalised (the readout_product predictive started from a point pair)."""
        pairs = (self.pairs if hasattr(self, "pairs") else
                 torch.as_tensor(compatible_pairs(self.experts[0].clone_obs.numpy(), self.experts[1].clone_obs.numpy())))
        with torch.no_grad():
            T1, T2 = (e.log_T().exp() for e in self.experts)
            P = T1[:, pairs[:, 0]][:, :, pairs[:, 0]] * T2[:, pairs[:, 1]][:, :, pairs[:, 1]]
            return (P / P.sum(-1, keepdim=True)).numpy()

    def pair_index(self):
        """Map (i, j) -> compatible-pair index (for decoding expert-pair states)."""
        pairs = (self.pairs.numpy() if hasattr(self, "pairs") else
                 compatible_pairs(self.experts[0].clone_obs.numpy(), self.experts[1].clone_obs.numpy()))
        return {(int(i), int(j)): p for p, (i, j) in enumerate(pairs)}


# --------------------------------------------------------------------------- capacity
def capacity_table(cell_obs, cell_rowcol, n_obs, n_actions):
    """Per-observation-class capacity of every arm (oracle cell geometry, as the GT allocation).

    Expert allocation n_k(x) = max(#distinct rows, #distinct cols) among cells of class x: the
    same for both experts (no role assignment), and the smallest symmetric allocation in which a
    factorised (column, row) code is representable by each expert alone. Concatenation output
    multiplicity m is the smallest integer with m (n_1 + n_2) >= cells in every class.
    The parameter-matched monolith adds clones (to the class with most cells per clone) to the
    product allocation n_1 n_2 until A N^2 reaches the product arm's parameter count.
    """
    cell_obs = np.asarray(cell_obs); rc = np.asarray(cell_rowcol)
    rows = []
    for x in range(n_obs):
        cells = rc[cell_obs == x]
        n_rows, n_cols = len(np.unique(cells[:, 0])), len(np.unique(cells[:, 1]))
        rows.append(dict(observation=x, cells=len(cells), distinct_rows=n_rows, distinct_cols=n_cols,
                         expert_clones=max(n_rows, n_cols, 1)))
    gt = np.array([r["cells"] for r in rows]); nk = np.array([r["expert_clones"] for r in rows])
    m = int(max(1, max(math.ceil(c / (2 * n)) for c, n in zip(gt, nk))))
    product = nk * nk
    experts_params = 2 * n_actions * int(nk.sum()) ** 2
    product_params = experts_params + n_actions * int(product.sum()) ** 2
    mono = product.copy()
    while n_actions * int(mono.sum() + 1) ** 2 <= product_params:
        mono[np.argmax(gt / mono)] += 1
    for r, p, mm in zip(rows, product, mono):
        r.update(product_symbols=int(p), concat_symbols=int(2 * r["expert_clones"]),
                 concat_output_clones=int(2 * m * r["expert_clones"]), mono_matched_clones=int(mm),
                 product_covers_cells=bool(p >= r["cells"]), concat_covers_cells=bool(2 * m * r["expert_clones"] >= r["cells"]),
                 factorisable=bool(r["expert_clones"] >= r["distinct_rows"] and r["expert_clones"] >= r["distinct_cols"]))
    return dict(rows=rows, gt_clones=gt, expert_clones=nk, concat_multiplicity=m, mono_matched_clones=mono,
                ok=all(r["product_covers_cells"] and r["concat_covers_cells"] and r["factorisable"] for r in rows))


# --------------------------------------------------------------------------- training
@dataclass(frozen=True)
class TrainConfig:
    window: int = 40                  # transitions per truncated-BPTT window
    segment_length: int = 500         # observations per parallel stream segment
    epochs: int = 40
    learning_rate: float = 0.03
    betas: tuple = (0.9, 0.999)
    epsilon: float = 1e-7             # Keras Adam default, as in torch_gradient
    expert_nll_weight: float = 0.     # beta: optional expert-specific next-observation NLL (ablation)


def segments(n, segment_length):
    if n % segment_length and n > segment_length:
        raise ValueError("Training length must be a multiple of the segment length")
    S = max(1, n // segment_length)
    L = n // S
    return [(s * L, (s + 1) * L) for s in range(S)]


def train(model, x, a, config: TrainConfig, callback=None, resume=None, checkpoint=None):
    """Truncated BPTT over a fixed training prefix, identical for every arm.

    The prefix is split into S equal contiguous segments processed as a batch (S = N / 500); each
    segment is filtered causally window by window. Every window starts from the detached carried
    belief of the previous window (computed under the parameters in force then), is scored by
    the next-observation NLL, and is followed by one Adam step. Beliefs reset to the clone prior at
    every epoch start. Transitions between segments (S - 1 of N - 1) are not used.

    resume / checkpoint (optional, Phase 14): resume = dict(epoch, steps, optimiser, [teacher], elapsed) restores the
    epoch-boundary training state (the caller restores the parameters); checkpoint(state) is called after every
    epoch with that state. Beliefs reset at every epoch start, so this state is complete and a resumed run is
    bit-identical to an uninterrupted one.
    """
    torch.set_num_threads(1)
    x = np.asarray(x, dtype=np.int64); a = np.asarray(a, dtype=np.int64)
    if len(a) != len(x) - 1:
        raise ValueError("Actions must be source aligned with length n - 1")
    spans = segments(len(x), config.segment_length)
    device = next(model.parameters()).device                              # CPU unless the model was moved
    X = torch.as_tensor(np.stack([x[s:e] for s, e in spans])).to(device)            # [S, L]
    A = torch.as_tensor(np.stack([a[s:e - 1] for s, e in spans])).to(device)        # [S, L - 1]
    L = X.shape[1]
    optimiser = torch.optim.Adam(model.parameters(), lr=config.learning_rate, betas=config.betas,
                                 eps=config.epsilon)
    groups = model.parameter_groups()
    history, started, steps, first = [], time.perf_counter(), 0, 0
    if resume is not None:
        optimiser.load_state_dict(resume["optimiser"])
        steps, first, started = resume["steps"], resume["epoch"], started - resume.get("elapsed", 0.)
    for epoch in range(first, config.epochs):
        state = model.init_state(X[:, 0])
        totals = dict(loss=0., nll=0., transitions=0, **{f"grad_{g}": 0. for g in groups})
        windows = 0
        for w0 in range(0, L - 1, config.window):
            w1 = min(w0 + config.window, L - 1)
            optimiser.zero_grad()
            nll = 0.; expert_nll = 0.
            for t in range(w0, w1):
                state, out = model.step(state, A[:, t], X[:, t + 1], X[:, t])
                nll = nll - out.log_p.sum()
                if config.expert_nll_weight:
                    expert_nll = expert_nll - sum(lp.sum() for lp in out.expert_log_p)
            count = (w1 - w0) * X.shape[0]
            loss = (nll + config.expert_nll_weight * expert_nll) / count
            if not torch.isfinite(loss):
                raise NumericalInstabilityError(f"Nonfinite loss at epoch {epoch}, window {w0}")
            loss.backward()
            for g, params in groups.items():
                if any(p.grad is None or not torch.all(torch.isfinite(p.grad)) for p in params):
                    raise NumericalInstabilityError(f"Missing or nonfinite gradient in {g}")
                totals[f"grad_{g}"] += float(torch.sqrt(sum((p.grad ** 2).sum() for p in params)))
            optimiser.step()
            steps += 1; windows += 1
            state = model.detach(state)
            totals["loss"] += loss.item() * count; totals["nll"] += nll.item(); totals["transitions"] += count
        record = dict(epoch=epoch + 1, adam_steps=steps, train_seconds=time.perf_counter() - started,
                      train_loss=totals["loss"] / totals["transitions"],
                      train_nll_bits=totals["nll"] / totals["transitions"] / math.log(2),
                      **{k: v / windows for k, v in totals.items() if k.startswith("grad_")})
        history.append(record)
        if callback:
            callback(record)
        if checkpoint:
            checkpoint(dict(epoch=epoch + 1, steps=steps, optimiser=optimiser.state_dict(),
                            elapsed=time.perf_counter() - started))
    return history


# --------------------------------------------------------------------------- inference
@torch.no_grad()
def filter_walk(model, x, a, lesion=()):
    """Causal filtering of one walk. Returns per-transition log P(x_{t+1} | past) (top readout and
    per expert) and per-step beliefs of every layer (time-aligned with x)."""
    x = torch.as_tensor(np.asarray(x, dtype=np.int64)); a = torch.as_tensor(np.asarray(a, dtype=np.int64))
    state = model.init_state(x[:1], lesion)
    f = [[lf[0].exp()] for lf in state["log_f"]]
    g = [] if state["log_g"] is None else [state["log_g"][0].exp()]
    log_p, expert_log_p, gates = [], [[] for _ in model.experts], []
    for t in range(len(x) - 1):
        state, out = model.step(state, a[t:t + 1], x[t + 1:t + 2], x[t:t + 1], lesion)
        log_p.append(float(out.log_p[0]))
        for k, lp in enumerate(out.expert_log_p):
            expert_log_p[k].append(float(lp[0])); f[k].append(state["log_f"][k][0].exp())
        if state["log_g"] is not None:
            g.append(state["log_g"][0].exp())
        if out.gate is not None:
            gates.append(out.gate[0].numpy())
    return dict(log_p=np.asarray(log_p), expert_log_p=[np.asarray(e) for e in expert_log_p],
                expert_beliefs=[torch.stack(b).numpy() for b in f],
                top_beliefs=torch.stack(g).numpy() if g else None,
                gates=np.asarray(gates) if gates else None)
