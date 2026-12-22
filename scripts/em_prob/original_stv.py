"""Original S_TV^A recomputed on existing checkpoints, plus a one-factor ladder from it to the canonical / Proj metrics.

S_TV^A = 1 - latent_action_conditioned_mean_total_variation (label in src/mercury_runs/analysis/plots/
batch_summary_forest.py). Original computation (commit 56baa7a, 2026-03-30; unchanged since): the CSCG paper-precision
path compute_cscg_paper_precision_metrics_from_model -> paper_precision.compute_action_conditioned_structure_metrics,
with scope exact_level and ground_truth_source empirical_walks. This script calls those functions UNCHANGED:
  walks      paper_precision.generate_random_start_walks (level 23, rand_prob 0.3, base seed 0; the level-23 study
             protocol: 20 walks x 5,000 steps; valid_trajectories_only false)
  decoding   CHMM.decode (Viterbi, max-product over the whole walk) of external/naturecomm_cscg/chmm_actions.py with
             model.T = T (float32) and align_post_step_actions_to_cscg(actions), as the original
  truth      build_action_conditioned_tensor_from_walks(gt exact cell ids, post-step actions)
  metric     compute_action_conditioned_structure_metrics(..., epsilon=0.2, ignore_self_loops=False | True)
The only adaptation: these models were trained on the 9-symbol stream, so a walk's observation is the symbol of its
cell (sym_of_pos), the vocabulary the checkpoints were trained in, instead of the raw sensor value.

Ladder (same original walks; each rung changes one thing; L1 and L4 checked against the real implementations):
  L0 original                                   (Viterbi decoding)
  L1 + online filtering argmax decoding          (reset per walk)
  L2 + unobserved clones unaligned (-1), unmatched-target sink (bot), empty rows -> bot
  L3 + action-conditioned source weights omega[a,k,i]
  L4 + evaluation-occupancy weighting of rows   (== paper_precision.evaluate_transition_structure_canonical)
  L5 = L4 on the Proj test walks (10 x 500)      (== Proj canonical TV used in the em_prob reports)
  H5 = Proj held-out TV on the Proj walks         (calibration-walk alignment, all decoded clones as sources)

.venv/bin/python scripts/em_prob/original_stv.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(next(_p / "external/naturecomm_cscg" for _p in Path(__file__).resolve().parents if (_p / "external/naturecomm_cscg").exists())))
import chmm_actions as ch  # noqa: E402
from mercury_runs.algorithms.cscg.prepare import align_post_step_actions_to_cscg  # noqa: E402
from mercury_runs.infrastructure import paper_precision as pp  # noqa: E402

OUT = ROOT / "results/diagnostics/em_prob_space_l23"
MECH = ROOT / "results/diagnostics/jepa_mechanism_l23/runs"; TRANS = ROOT / "results/diagnostics/transverse_intervention_l23/runs"
ADAM = dict(nll=MECH / "nll", hl040=MECH / "jepa", hl080=MECH / "hl080", hl160=MECH / "hl160", oracle=TRANS / "ofull")
CTX = ROOT / "results/diagnostics/jepa_landscape_l23/evolution/guidance/projection_ctx.npz"
POS = ROOT / "results/diagnostics/jepa_landscape_l23/evolution/train_positions.npz"
LEVEL, RAND, NW, WL, SEED, EPS = 23, 0.3, 20, 5000, 0, 0.2


# ------------------------------------------------------------------ walks and decoding
def original_walks(P):
    C = np.load(POS)["positions"]; cidx = {tuple(int(v) for v in c): i for i, c in enumerate(C)}
    ref = pp.exact_cartesian_reference_positions(LEVEL)
    assert {tuple(int(v) for v in r) for r in ref} == set(cidx), "cell coordinate conventions differ"
    walks = pp.generate_random_start_walks(level=LEVEL, sensor="cartesian", sensor_range=None, rand_prob=RAND,
                                           num_walks=NW, walk_length=WL, base_seed=SEED, valid_trajectories_only=False)
    out = []
    for w in walks:
        pos = np.array([cidx[tuple(int(v) for v in p)] for p in w.cartesian_observations])
        act = pp.action_ids_from_action_vectors(w.actions)                         # post-step convention
        # convention check: every transition pos[t] -> pos[t+1] under act[t+1] is a true transition of the problem
        assert np.all(P["T_true"][act[1:], pos[:-1], pos[1:]] == 1), "action / cell convention mismatch"
        gt = pp.exact_cartesian_state_ids_for_level(level_index=LEVEL, positions=np.asarray(w.cartesian_observations))
        out.append(dict(x=P["sym_of_pos"][pos].astype(np.int64), a=act.astype(np.int64), gt=gt.astype(np.int64), pos=pos))
    return out


def viterbi(T, n_clones, w):
    m = ch.CHMM(n_clones=n_clones, x=w["x"], a=w["a"], pseudocount=0.002, dtype=np.float32, seed=0)
    m.T = np.asarray(T, dtype=np.float32)
    _, states = m.decode(w["x"], align_post_step_actions_to_cscg(w["a"]))
    return np.asarray(states, dtype=np.int64)


def filtering(T, clone_obs, x, a_src):
    """Online filtering argmax, reset per walk, uniform over C(x_0); a_src[t] causes x[t] -> x[t+1]."""
    b = (clone_obs == x[0]).astype(float); b /= b.sum(); d = [int(b.argmax())]
    for t in range(len(x) - 1):
        b = (b @ T[a_src[t]]) * (clone_obs == x[t + 1]); b /= b.sum(); d.append(int(b.argmax()))
    return np.array(d)


# ------------------------------------------------------------------ ladder (transition-aligned arrays)
def ladder(T, dec, src_true, tgt_true, act, n_true, sink, omega_action, occupancy, all_steps_dec=None, all_steps_true=None,
           align_from=None):
    """Generic hard projection TV. dec/src_true/tgt_true/act: concatenated transition-aligned arrays (source decoded clone,
    true source, true target, action). Alignment and unconditional occupancy use all time steps (all_steps_*), as the
    original. align_from: (decoded, true) pairs for the alignment if not the scored walks (held-out)."""
    K, A = T.shape[1], T.shape[0]
    ad, at = align_from if align_from is not None else (all_steps_dec, all_steps_true)
    Cm = np.zeros((K, n_true)); np.add.at(Cm, (ad, at), 1)
    Al = Cm.argmax(1)
    if sink:
        Al = np.where(Cm.sum(1) > 0, Al, -1)
    M = np.zeros((K, n_true + 1)); M[Al >= 0, Al[Al >= 0]] = 1; M[Al < 0, n_true] = 1
    Tn = T / T.sum(-1, keepdims=True); dest = np.einsum("akl,lj->akj", Tn, M)
    if omega_action == "all":                                     # held-out: every decoded clone in cell i, any alignment
        H = np.zeros((A, K, n_true)); np.add.at(H, (act, dec, src_true), 1)
        Om = H / np.maximum(H.sum(1, keepdims=True), 1e-300)
    elif omega_action:
        H = np.zeros((A, K, n_true)); np.add.at(H, (act, dec, src_true), 1)
        Om = np.zeros_like(H)
        for i in range(n_true):
            Ki = np.flatnonzero(Al == i); d = H[:, Ki, i].sum(1)
            for a in np.flatnonzero(d > 0):
                Om[a, Ki, i] = H[a, Ki, i] / d[a]
    else:                                                         # original: unconditional decoded occupancy mu_k
        mu = np.bincount(all_steps_dec, minlength=K).astype(float); Om = np.zeros((A, K, n_true))
        for i in range(n_true):
            Ki = np.flatnonzero(Al == i)
            if Ki.size and mu[Ki].sum() > 0:
                Om[:, Ki, i] = mu[Ki] / mu[Ki].sum()
    P = np.einsum("aki,akj->aij", Om, dest)
    Tt = np.zeros((A, n_true, n_true)); np.add.at(Tt, (act, src_true, tgt_true), 1)
    N = Tt.sum(-1); valid = N > 0
    truth = np.concatenate([Tt / np.maximum(N[..., None], 1), np.zeros((A, n_true, 1))], -1)
    rs = P.sum(-1); P = np.where(rs[..., None] > 0, P / np.maximum(rs[..., None], 1e-300), 0.)
    if sink:
        P[valid & (rs <= 0), n_true] = 1.
    tv = 0.5 * np.abs(P - truth).sum(-1)
    if not sink:
        tv = np.where(rs > EPS, tv, 1.)                           # original: empty predicted row -> TV 1
    if occupancy:
        return float((tv * N)[valid].sum() / N[valid].sum())
    return float(tv[valid].mean())


def flat(walks, decs, post_step=True):
    """Transition-aligned concatenation: source t -> target t+1 under action a[t+1] (post-step) or a[t] (source)."""
    dec, s, t_, act, ad, at = [], [], [], [], [], []
    for w, d in zip(walks, decs):
        L = min(len(d), len(w["gt"]))
        dec.append(d[:L - 1]); s.append(w["gt"][:L - 1]); t_.append(w["gt"][1:L])
        act.append(w["a"][1:L] if post_step else w["a"][:L - 1]); ad.append(d[:L]); at.append(w["gt"][:L])
    return [np.concatenate(v) for v in (dec, s, t_, act, ad, at)]


# ------------------------------------------------------------------ one checkpoint
def evaluate(T, P, walks, ctx, n_clones):
    T = np.asarray(T, dtype=np.float64); co = P["clone_obs"]; n_true = 40; r = {}
    vit = [viterbi(T, n_clones, w) for w in walks]
    gt_w, act_w = [w["gt"] for w in walks], [w["a"] for w in walks]
    T_true = pp.build_action_conditioned_tensor_from_walks(state_walks=gt_w, action_walks=act_w, n_states=n_true, n_actions=4)
    for flag in (False, True):
        m = pp.compute_action_conditioned_structure_metrics(decoded_walks=vit, true_walks=gt_w, action_walks=act_w, T_hat=T,
                                                            n_true=n_true, T_true=T_true, epsilon=EPS, ignore_self_loops=flag)
        r["S_TV_A_original" if not flag else "S_TV_A_original_no_self_loops"] = 1 - m["mean_total_variation"]
    Cv = pp.compute_contingency_matrix(decoded_states=np.concatenate(vit), true_states=np.concatenate(gt_w), n_learned=len(co), n_true=n_true)
    r["S_TV_A_v2_project_and_evaluate"] = 1 - pp.project_and_evaluate_transition_structure(
        T_hat=T, T_true=T_true, cooccurrence=Cv, ignore_self_loops=False, edge_thresholds=(EPS,)).action_tv
    fil = [filtering(T, co, w["x"], align_post_step_actions_to_cscg(w["a"])) for w in walks]
    for name, decs in (("viterbi", vit), ("filter", fil)):
        dec, s, t_, act, ad, at = flat(walks, decs)
        base = dict(all_steps_dec=ad, all_steps_true=at)
        r[f"L_{name}_orig"] = 1 - ladder(T, dec, s, t_, act, n_true, False, False, False, **base)
        r[f"L_{name}_sink"] = 1 - ladder(T, dec, s, t_, act, n_true, True, False, False, **base)
        r[f"L_{name}_omega"] = 1 - ladder(T, dec, s, t_, act, n_true, True, True, False, **base)
        r[f"L_{name}_occ"] = 1 - ladder(T, dec, s, t_, act, n_true, True, True, True, **base)
    # real implementations for the endpoints
    m = pp.compute_action_conditioned_structure_metrics(decoded_walks=fil, true_walks=gt_w, action_walks=act_w, T_hat=T,
                                                        n_true=n_true, T_true=T_true, epsilon=EPS, ignore_self_loops=False)
    r["check_L1_real"] = 1 - m["mean_total_variation"]
    C, H, N = pp.compute_transition_statistics(decoded_walks=fil, true_walks=gt_w, action_walks=act_w, n_learned=len(co),
                                               n_true=n_true, n_actions=4)
    can = pp.evaluate_transition_structure_canonical(T_hat=T, T_true=T_true, cooccurrence=C, action_source_cooccurrence=H,
                                                     source_action_counts=N, edge_thresholds=(EPS,))
    r["check_L4_real"] = 1 - can.tv_occupancy
    # Proj walks (10 x 500 test, 10 x 500 calibration; source-aligned actions, cell ids in train_positions order)
    tw = [dict(x=ctx["tx"][b], a=ctx["ta"][b], gt=ctx["tp"][b]) for b in range(len(ctx["tx"]))]
    cw = [dict(x=ctx["cx"][b], a=ctx["ca"][b], gt=ctx["cp"][b]) for b in range(len(ctx["cx"]))]
    ft = [filtering(T, co, w["x"], w["a"]) for w in tw]; fc = [filtering(T, co, w["x"], w["a"]) for w in cw]
    dec, s, t_, act, ad, at = flat(tw, ft, post_step=False)
    r["L5_proj_canonical"] = 1 - ladder(T, dec, s, t_, act, n_true, True, True, True, all_steps_dec=ad, all_steps_true=at)
    cdec, _, _, _, cad, cat = flat(cw, fc, post_step=False)
    r["H5_proj_heldout"] = 1 - ladder(T, dec, s, t_, act, n_true, True, "all", True, all_steps_dec=ad, all_steps_true=at,
                                      align_from=(cad, cat))
    r["L0_proj_walks_original_def_filter"] = 1 - ladder(T, dec, s, t_, act, n_true, False, False, False, all_steps_dec=ad, all_steps_true=at)
    vt = [viterbi(T, n_clones, dict(x=w["x"], a=np.r_[0, w["a"]])) for w in tw]   # post-step form for CHMM decode
    dec, s, t_, act, ad, at = flat(tw, vt, post_step=False)
    r["L0_proj_walks_original_def_viterbi"] = 1 - ladder(T, dec, s, t_, act, n_true, False, False, False, all_steps_dec=ad, all_steps_true=at)
    return r


def checkpoints():
    for src, d in (("em", OUT / "runs"), ("grad", OUT / "runs_grad")):
        for arm in ("nll", "hl040", "hl080", "hl160", "oracle"):
            for it in (0, 500, 1000, 2000, 5000, 20000):
                f = d / arm / f"iteration={it}.npz"
                if f.exists():
                    yield src, arm, it, np.load(f)["T"]
    for arm, d in ADAM.items():
        z = np.load(d / "seed=0" / "iteration=5000.npz"); W = z["W"]
        T = np.exp(W - W.max(-1, keepdims=True)); yield "adam5k", arm, 5000, T / T.sum(-1, keepdims=True)


def main():
    P = dict(np.load(OUT / "problem_seed=0.npz")); ctx = dict(np.load(CTX))
    assert np.array_equal(ctx["cell_obs"], P["sym_of_pos"]), "Proj walks use a different cell -> symbol map"
    walks = original_walks(P); n_clones = np.bincount(P["clone_obs"])
    f = OUT / "original_stv.json"; res = json.loads(f.read_text()) if f.exists() else {}
    for src, arm, it, T in checkpoints():
        key = f"{src}/{arm}/{it}"
        if key in res:
            continue
        t0 = time.perf_counter(); r = evaluate(T, P, walks, ctx, n_clones); r["seconds"] = time.perf_counter() - t0
        res[key] = r; f.write_text(json.dumps(res, indent=1))
        print(key, " ".join(f"{k}={v:.4f}" for k, v in r.items()), flush=True)


if __name__ == "__main__":
    main()
