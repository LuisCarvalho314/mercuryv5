"""Joint transition-dynamics evaluation of trained Deep-CSCG checkpoints (no training).

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_dynamics_eval.py \
    --run results/diagnostics/deep_cscg_l23_v1 --steps 5000 --seeds 0 1 2 3 4 5 6 7 8 9 \
    --output results/diagnostics/deep_cscg_l23_dynamics_v1

Per case (seed, steps, arm) writes case.json (+ figures data). Representations evaluated:
  mono_gt, mono_matched                   monolith CSCG states
  <arm>/expert1, <arm>/expert2            individual experts (cells and abstractions)
  <arm>/joint_raw                         T1 (x) T2 over all N1*N2 joint states (unmodified)
  <arm>/joint_cond                        T1 (x) T2 conditioned on observation compatibility
  product/output                          the learned output CSCG
Primary metrics follow the established canonical protocol (evaluate_transition_structure_canonical: hard
argmax alignment on the run's held-out evaluation walks, occupancy-weighted TV, unaligned mass to ⊥), applied to
cells, and -- with the same evaluator -- to abstraction values for individual experts; open-loop positions are
decoded through that same canonical alignment. Sensitivity only: alignment fitted on separate calibration
walks (hard, and soft P(cell | latent) projection).
readout_linear readout weights were not saved by the run; they are rebuilt by re-running the identical
deterministic training and accepted only if both expert tensors match the saved ones to 1e-12.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import run_deep_cscg_experiment as runner  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_composer as cp  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_composition as cc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_dynamics as dd  # noqa: E402
from mercury_runs.algorithms.cscg.prepare import map_to_indices, to_indices  # noqa: E402
from mercury_runs.application.evaluation_protocol import default_canonical_v4_protocol  # noqa: E402
from mercury_runs.application.evaluation_service import (  # noqa: E402
    build_empirical_ground_truth, generate_and_cache_walks,
)
from mercury_runs.infrastructure.paper_precision import (  # noqa: E402
    compute_transition_statistics, evaluate_transition_structure_canonical, exact_cartesian_reference_positions, exact_valid_sensorimotor_transitions,
    infer_num_actions_from_valid_transitions,
)

LN2 = np.log(2)
HORIZONS = (1, 2, 4, 8)
ABSTRACTIONS = ("row", "col", "horizontal_boundary_distance", "vertical_boundary_distance", "corner_region",
                "corner_distance")
BURN_IN = 10


# --------------------------------------------------------------------------- environment / walks
def load_walks(study_root, level, rand_prob, evaluation_seed, n_walks, length, vocabulary):
    sensor, sensor_range = runner.level_sensor(level)
    protocol = default_canonical_v4_protocol(level=level, sensor=sensor, sensor_range=sensor_range, rand_prob=rand_prob,
                                             evaluation_seed=evaluation_seed, number_of_walks=n_walks,
                                             walk_length=length, valid_trajectories_only=False, edge_thresholds=[1e-6])
    protocol.decoder = "causal_filter_argmax_top_layer"   # as run_deep_cscg_experiment (same walk cache)
    walks = generate_and_cache_walks(study_root=study_root, protocol=protocol, level=level)
    gt = build_empirical_ground_truth(
        walk_data=walks, n_true=len(exact_cartesian_reference_positions(level)),
        n_actions=infer_num_actions_from_valid_transitions(exact_valid_sensorimotor_transitions(level_index=level)),
        level=level)
    out = []
    for x, incoming, truth, gt_actions in zip(walks["filtered_obs_per_walk"], walks["filtered_actions_per_walk"],
                                              walks["gt_exact_per_walk"], walks["gt_action_per_walk"]):
        inc = np.argmax(np.asarray(incoming), axis=1)
        if not np.array_equal(inc, np.asarray(gt_actions)):
            raise ValueError("Model and ground-truth action indices differ")
        out.append(dict(x=map_to_indices(vocabulary, np.asarray(x)), a=inc[1:], pos=np.asarray(truth), inc=inc))
    return out, gt, protocol


# --------------------------------------------------------------------------- models
# Arms trained by other runners, evaluated as the architecture they share (same tensors, same filtering).
ALIAS = {"jepa_mono": "mono_gt", "jepa_unrestricted": "readout_product", "jepa_compatible": "readout_product",
         "jepa_mono_matched": "mono_matched",
         **{f"jepa_logint_l{lam}": "readout_product" for lam in ("0", "0.1", "0.5", "1.0")},
         **{f"jepa_temp_l{lam}": "readout_product" for lam in ("0.1", "0.5", "1.0")},
         **{f"jepa_{c}_{v}": "readout_product" for c in ("mix", "bilinear", "concat") for v in ("gt", "pairs")},
         **{a: "readout_product" for a in ("jepa_dcomposer", "jepa_ccomp_obs1", "jepa_ccomp_obsK", "jepa_ccomp_free",
                                           "nll_ccomp_obs1", "nll_ccomp_obsK", "nll_ccomp_obsK_fixed",
                                           "nll_pcomp_obsK", "jepa_pcomp_obsK", "nll_pcomp_obsK_bw", "jepa_pcomp_obsK_bw",
                                           "nll_pcomp_obsK_fixed", "nll_pcomp_obsK_bw_fixed")},
         "nll_mono_ci": "mono_gt", "jepa_mono_ci": "mono_gt", "nll_mono_pm": "mono_pm", "jepa_mono_pm": "mono_pm"}
COMPOSER_ARMS = ("jepa_dcomposer", "jepa_ccomp_obs1", "jepa_ccomp_obsK", "jepa_ccomp_free",
                 "nll_ccomp_obs1", "nll_ccomp_obsK", "nll_ccomp_obsK_fixed", "nll_pcomp_obsK", "jepa_pcomp_obsK",
                 "nll_pcomp_obsK_bw", "jepa_pcomp_obsK_bw", "nll_pcomp_obsK_fixed", "nll_pcomp_obsK_bw_fixed")


def load_composer(case_dir, row, model, capacity, n_obs, seed):
    cm = cp.ComposerModel(n_obs, 4, seed, capacity["expert_clones"], row["composer_kind"],
                          fixed_experts=row.get("fixed_experts", False), **row["composer_kwargs"])
    with torch.no_grad():
        for k, e in enumerate(cm.experts):
            e.W.copy_(model.experts[k].W)
    cm.composer.load_state_dict(torch.load(case_dir / "composer.pt"))
    return cm


def product_composer(model, capacity, n_obs, seed):
    """The NLL 'product' Deep-CSCG is exactly the pair-product composer (same evidence, mask and clone order;
    tested): wrap its trained tensors so it receives the composer diagnostics."""
    cm = cp.ComposerModel(n_obs, 4, seed, capacity["expert_clones"], "pair_product")
    with torch.no_grad():
        for k, e in enumerate(cm.experts):
            e.W.copy_(model.experts[k].W)
        cm.composer.W.copy_(model.output.W)
    return cm


def composer_representations(case_dir, row, model, capacity, n_obs, seed, test_walks, cal_walks, gt, protocol, cm=None):
    """The composer's own latent space (explicit transition tensor) and collapse / dependence diagnostics."""
    cm = cm or load_composer(case_dir, row, model, capacity, n_obs, seed)
    comp = cm.composer
    T = comp.log_T().exp().detach().numpy()
    tw = [cp.composer_walk(cm, w["x"], w["a"]) for w in test_walks]
    cw = [cp.composer_walk(cm, w["x"], w["a"]) for w in cal_walks]
    reps = {"composer": dict(T=T, test_b=[r["filtered"] for r in tw], cal_b=[r["filtered"] for r in cw])}
    extra = {}
    x_test = np.concatenate([w["x"] for w in test_walks]); pos_test = np.concatenate([w["pos"] for w in test_walks])
    h_cell = runner.conditional_entropy(pos_test, x_test)
    b = np.concatenate([r["filtered"] for r in tw])
    cobs = comp.clone_obs.numpy()
    extra["composer_cell_info_frac"] = runner.fraction(runner.conditional_mi(b, pos_test, x_test), h_cell)
    extra["composer_within_class_utilisation"] = cp.within_class_utilisation(np.where(cobs < 0, 0, cobs), b.sum(0))
    extra["composer_occupied_states"] = int(len(np.unique(b.argmax(1))))
    extra["composer_states"] = int(comp.K)
    extra["composer_belief_entropy_bits"] = float(entropy_bits(b).mean())
    extra["composer_transition_row_entropy_bits"] = float(-(T * np.log(np.clip(T, 1e-300, None))).sum(-1).mean() / LN2)
    # raw observation identity recoverable from the composer state (unconstrained arm: not built in)
    extra["composer_obs_info_frac"] = runner.fraction(runner.conditional_mi(b, x_test, np.zeros_like(x_test)),
                                                      runner.conditional_entropy(x_test, np.zeros_like(x_test)))
    if tw[0]["log_p"] is not None:
        extra["composer_nll_bits"] = float(-np.concatenate([r["log_p"] for r in tw]).mean() / LN2)
    if comp.continuous:
        P = np.zeros((len(b), comp.P)); np.add.at(P.T, comp.clone_proto.numpy(), b.T)
        occ = P.sum(0); pp = occ[occ > 0] / occ.sum()
        extra["prototype_effective_count"] = float(np.exp(-(pp * np.log(pp)).sum()))
        extra["prototype_count"] = int(comp.P)
        extra["prototype_assignment_entropy_bits"] = float(entropy_bits(P).mean())
        extra["prototype_cell_info_frac"] = runner.fraction(runner.conditional_mi(P, pos_test, x_test), h_cell)
        pobs = comp.proto_obs.numpy()
        if (pobs >= 0).all():
            extra["prototype_within_class_utilisation"] = cp.within_class_utilisation(pobs, occ)
        extra.update(cp.prototype_statistics(comp))
        extra.update({f"composer_{k}": v for k, v in cp.evidence_diagnostics(cm, test_walks).items()})
    hard = canonical_hard_map([r["filtered"].argmax(1) for r in tw], [w["pos"] for w in test_walks], comp.K, int(np.sum(capacity["gt_clones"])))
    for name, lesion in (("lesion1", (0,)), ("lesion2", (1,)), ("lesion_both", (0, 1))):
        lw = [cp.composer_walk(cm, w["x"], w["a"], lesion=lesion) for w in test_walks]
        lcw = [cp.composer_walk(cm, w["x"], w["a"], lesion=lesion) for w in cal_walks]
        reps[f"composer_{name}"] = dict(T=T, test_b=[r["filtered"] for r in lw], cal_b=[r["filtered"] for r in lcw])
        lb = np.concatenate([r["filtered"] for r in lw])
        extra[f"{name}_composer_tv"] = float(0.5 * np.abs(lb - b).sum(1).mean())
        extra[f"{name}_composer_cell_info_frac"] = runner.fraction(runner.conditional_mi(lb, pos_test, x_test), h_cell)
        if lw[0]["log_p"] is not None:
            extra[f"{name}_composer_nll_bits"] = float(-np.concatenate([r["log_p"] for r in lw]).mean() / LN2)
        can = runner.canonical(T, [r["filtered"].argmax(1) for r in lw], [w["pos"] for w in test_walks],
                               [w["inc"] for w in test_walks], gt, protocol)
        extra[f"{name}_composer_canonical_action_tv"] = can.get("action_tv")
        dec = (lb @ hard).argmax(1); mapped = (lb @ hard).sum(1) > 0
        extra[f"{name}_composer_position_accuracy"] = float(((dec == pos_test) & mapped).mean())
    dec = (b @ hard).argmax(1)
    extra["composer_position_accuracy"] = float(((dec == pos_test) & ((b @ hard).sum(1) > 0)).mean())
    return cm, reps, extra


def is_composed(arm):
    parts = arm.split("_")
    return len(parts) == 3 and parts[0] == "jepa" and parts[1] in ("mix", "bilinear", "concat")


def load_composed(case_dir, row, model, capacity, n_obs, seed):
    cm = cc.ComposedModel(n_obs, 4, seed, capacity["expert_clones"], row["composition"], np.asarray(row["output_counts"]))
    with torch.no_grad():
        for k, e in enumerate(cm.experts):
            e.W.copy_(model.experts[k].W)
    cm.composition.load_state_dict(torch.load(case_dir / "composition.pt"))
    return cm


def composed_representations(case_dir, row, model, capacity, n_obs, seed, test_walks, cal_walks):
    """Composed representations (learned composition of the experts' filtered beliefs) and diagnostics.
    composed_empirical: soft transition model of the composed beliefs estimated on the calibration walks;
    composed_induced: row-stochastic projection of the least-squares induced operator (mixture, bilinear)."""
    cm = load_composed(case_dir, row, model, capacity, n_obs, seed)
    comp = cm.composition
    tw = [cc.composed_walk(cm, w["x"], w["a"]) for w in test_walks]
    cw = [cc.composed_walk(cm, w["x"], w["a"]) for w in cal_walks]
    test_b, cal_b = [r["filtered"] for r in tw], [r["filtered"] for r in cw]
    _, soft = empirical_tensors(cal_b, [b.argmax(1) for b in cal_b], cal_walks, comp.V)
    reps = {"composed_empirical": dict(T=row_normalise(soft), test_b=test_b, cal_b=cal_b)}
    extra = {}
    T1, T2 = (e.log_T().exp().detach().numpy() for e in cm.experts)

    def belief_tv(T):
        v = [0.5 * np.abs(r["predicted"] - np.einsum("tv,tvw->tw", r["filtered"][:-1], T[w["a"]])).sum(1)
             for r, w in zip(tw, test_walks)]
        return float(np.concatenate(v).mean())
    extra["composed_empirical_operator_belief_tv"] = belief_tv(reps["composed_empirical"]["T"])
    op = cc.induced_operator(comp, T1, T2)
    if op is not None:
        reps["composed_induced"] = dict(T=op["A_projected"], test_b=test_b, cal_b=cal_b)
        extra.update(composed_operator_relative_residual=float(np.mean(op["relative_residual"])),
                     composed_operator_relative_residual_by_action=op["relative_residual"],
                     composed_operator_negative_mass=op["negative_mass"],
                     composed_induced_operator_belief_tv=belief_tv(op["A_projected"]))
    x_test = np.concatenate([w["x"] for w in test_walks]); pos_test = np.concatenate([w["pos"] for w in test_walks])
    h_cell = runner.conditional_entropy(pos_test, x_test)
    b_flat = np.concatenate(test_b)
    extra["composed_nll_bits"] = float(-np.concatenate([r["log_p"] for r in tw]).mean() / LN2)
    extra["composed_cell_info_frac"] = runner.fraction(runner.conditional_mi(b_flat, pos_test, x_test), h_cell)
    extra["composed_output_utilisation"] = cc.output_utilisation(comp.out_obs.numpy(), b_flat.sum(0))
    extra["composed_occupied_states"] = int(len(np.unique(b_flat.argmax(1))))
    extra["composed_states"] = int(comp.V)
    extra["composed_belief_entropy_bits"] = float(entropy_bits(b_flat).mean())
    for k in (0, 1):
        lw = [cc.composed_walk(cm, w["x"], w["a"], lesion=(k,)) for w in test_walks]
        lb = np.concatenate([r["filtered"] for r in lw])
        extra[f"lesion{k + 1}_composed_nll_bits"] = float(-np.concatenate([r["log_p"] for r in lw]).mean() / LN2)
        extra[f"lesion{k + 1}_composed_tv"] = float(0.5 * np.abs(lb - b_flat).sum(1).mean())
        extra[f"lesion{k + 1}_composed_cell_info_frac"] = runner.fraction(runner.conditional_mi(lb, pos_test, x_test), h_cell)
    stats = cc.map_statistics(comp.point_maps())
    for who in sorted({w for _, w in stats}):
        sel = [v for (o, w), v in stats.items() if w == who]
        extra[f"map_{who}_effective_rank_frac"] = float(np.mean([v["effective_rank_frac"] for v in sel if v["effective_rank_frac"] is not None]))
        extra[f"map_{who}_mean_cosine"] = float(np.mean([v["mean_cosine"] for v in sel]))
    return cm, reps, extra


def build_model(arm, tensors, capacity, n_obs, seed):
    mono_clones = (tensors["mono_clones"].tolist() if "mono_clones" in tensors else
                   capacity["gt_clones"] if arm == "mono_gt" else capacity["mono_matched_clones"])
    model = dc.DeepCSCG(arm if not arm.startswith("mono") else "monolithic", n_obs, 4, seed, mono_clones=mono_clones,
                        expert_clones=[capacity["expert_clones"]] * 2, concat_multiplicity=capacity["concat_multiplicity"])
    with torch.no_grad():
        for k, e in enumerate(model.experts):
            e.W.copy_(torch.as_tensor(np.log(tensors[f"expert{k + 1}"])))
        if model.output is not None:
            model.output.W.copy_(torch.as_tensor(np.log(tensors["output"])))
    return model


def reconstruct_linear(case_dir, cache_path, level, seed, steps, capacity, n_obs, vocabulary, manifest):
    """Re-run the identical deterministic training to recover readout weights; verify against saved T."""
    saved = np.load(case_dir / "tensors.npz")
    if cache_path.exists():
        model = build_model("readout_linear", saved, capacity, n_obs, seed)
        model.load_state_dict(torch.load(cache_path))
        return model, json.loads(cache_path.with_suffix(".json").read_text())
    source = manifest.get("source_steps") or max(2000, max(manifest["steps"]))   # older manifests: runner default
    x, a, _ = runner.training_stream(level, seed, manifest["rand_prob"], source, vocabulary)
    model = dc.DeepCSCG("readout_linear", n_obs, 4, seed, expert_clones=[capacity["expert_clones"]] * 2,
                        concat_multiplicity=capacity["concat_multiplicity"])
    config = dc.TrainConfig(window=manifest["window"], segment_length=manifest["segment_length"],
                            epochs=manifest["epochs"], learning_rate=manifest["learning_rates"]["readout_linear"],
                            expert_nll_weight=manifest.get("expert_nll_weight", 0.))
    dc.train(model, x[:steps], a[:steps - 1], config)
    rebuilt = model.tensors()["experts"]
    err = max(float(np.abs(rebuilt[k] - saved[f"expert{k + 1}"]).max()) for k in range(2))
    if err > 1e-12:
        raise ValueError(f"Reconstruction mismatch {err:.3g}: not the saved checkpoint")
    torch.save(model.state_dict(), cache_path)
    info = dict(max_abs_tensor_difference=err, note="identical deterministic re-run; readout weights recovered")
    cache_path.with_suffix(".json").write_text(json.dumps(info))
    return model, info


def filtered(model, walks):
    return [dc.filter_walk(model, w["x"], w["a"]) for w in walks]


# --------------------------------------------------------------------------- generic representation evaluation
def soft_cooccurrence(beliefs, labels, n_labels):
    M = np.zeros((beliefs.shape[1], n_labels))
    np.add.at(M.T, labels, beliefs)
    return M


def source_weights(beliefs_list, walks, n_labels, label_key="pos", label_map=None):
    """W[a, k, v]: soft occupancy of latent k at source steps with action a and source label v."""
    K = beliefs_list[0].shape[1]
    W = np.zeros((4, K, n_labels))
    for b, w in zip(beliefs_list, walks):
        lab = w[label_key] if label_map is None else label_map[w[label_key]]
        for a in range(4):
            t = np.flatnonzero(w["a"] == a)
            np.add.at(W[a].T, lab[t], b[t])
    return W


def hard_source_weights(decoded_list, walks, K, n_labels, label_map=None):
    W = np.zeros((4, K, n_labels))
    for d, w in zip(decoded_list, walks):
        lab = w["pos"] if label_map is None else label_map[w["pos"]]
        np.add.at(W, (w["a"], d[:-1], lab[:-1]), 1.)
    return W


def empirical_tensors(beliefs_list, decoded_list, walks, K):
    hard = np.zeros((4, K, K)); soft = np.zeros((4, K, K))
    for b, d, w in zip(beliefs_list, decoded_list, walks):
        np.add.at(hard, (w["a"], d[:-1], d[1:]), 1.)
        for a in range(4):
            t = np.flatnonzero(w["a"] == a)
            soft[a] += b[t].T @ b[t + 1]
    return hard, soft


def row_normalise(T):
    s = T.sum(-1, keepdims=True)
    return np.divide(T, s, out=np.zeros_like(T), where=s > 0)


def cell_metrics(T_hat, test_b, test_d, cal_b, cal_d, test_walks, cal_walks, gt, protocol, T_cell, n_cells, prefix):
    """Existing canonical protocol + held-out hard alignment + soft projection, all against cell dynamics."""
    K = T_hat.shape[1]
    out = {}
    can = runner.canonical(T_hat, test_d, [w["pos"] for w in test_walks], [w["inc"] for w in test_walks], gt, protocol)
    out.update({f"{prefix}canonical_{k}": v for k, v in can.items()})
    # true cell dynamics on observed (a, s) rows, weighted by test occupancy (as the canonical metric)
    N_ai = np.zeros((4, n_cells))
    for w in test_walks:
        np.add.at(N_ai, (w["a"], w["pos"][:-1]), 1)
    valid = N_ai > 0
    # held-out hard alignment (calibration argmax) and soft projection (calibration P(cell | latent))
    C_cal = soft_cooccurrence(np.eye(K)[np.concatenate(cal_d)], np.concatenate([w["pos"] for w in cal_walks]), n_cells)
    hard_map = np.zeros((K, n_cells))
    seen = C_cal.sum(1) > 0
    hard_map[np.flatnonzero(seen), C_cal[seen].argmax(1)] = 1
    S_cal = soft_cooccurrence(np.concatenate(cal_b), np.concatenate([w["pos"] for w in cal_walks]), n_cells)
    soft_map = np.divide(S_cal, S_cal.sum(1, keepdims=True), out=np.zeros_like(S_cal), where=S_cal.sum(1, keepdims=True) > 1e-9)
    Wh = hard_source_weights(test_d, test_walks, K, n_cells)
    Ws = source_weights(test_b, test_walks, n_cells)
    for name, P in (("heldout_hard", dd.soft_projection(row_normalise(T_hat), hard_map, Wh)),
                    ("soft", dd.soft_projection(row_normalise(T_hat), soft_map, Ws))):
        out[f"{prefix}{name}_tv"] = dd.action_tv(P, T_cell, valid, N_ai)[0]
        out[f"{prefix}{name}_nonself_tv"] = dd.non_self_tv(P, T_cell, valid, N_ai)
        out[f"{prefix}{name}_unmatched_mass"] = float((P[..., -1] * N_ai).sum() / N_ai.sum())
    out[f"{prefix}occupied_states"] = int(len(np.unique(np.concatenate(test_d))))
    occ = np.concatenate(test_b).sum(0); p = occ[occ > 0] / occ.sum()
    out[f"{prefix}effective_states"] = float(np.exp(-(p * np.log(p)).sum()))
    out[f"{prefix}n_states"] = K
    return out, soft_map


def canonical_hard_map(decoded_list, truth_list, K, n_true):
    """Established-protocol alignment A(k) = argmax_i C[k, i] on the evaluated walks; -1 rows map nowhere."""
    C = np.zeros((K, n_true))
    np.add.at(C, (np.concatenate(decoded_list), np.concatenate(truth_list)), 1.)
    M = np.zeros((K, n_true))
    seen = C.sum(1) > 0
    M[np.flatnonzero(seen), C[seen].argmax(1)] = 1.
    return M


def canonical_abstraction(T_hat, decoded_list, walks, lab, V, orth):
    """The established canonical evaluator with an abstraction value as the 'true state'.

    Ground truth = empirical abstract transition counts on the same walks (as T_GT is built for cells)."""
    T_true = np.zeros((4, V, V))
    for w in walks:
        np.add.at(T_true, (w["a"], lab[w["pos"][:-1]], lab[w["pos"][1:]]), 1.)
    C, H, N = compute_transition_statistics(decoded_walks=decoded_list, true_walks=[lab[w["pos"]] for w in walks],
                                            action_walks=[w["inc"] for w in walks], n_learned=T_hat.shape[1],
                                            n_true=V, n_actions=4)
    r = evaluate_transition_structure_canonical(T_hat=T_hat, T_true=T_true, cooccurrence=C,
                                                action_source_cooccurrence=H, source_action_counts=N)
    w = r.evaluation_occupancy_weights
    out = dict(tv=r.tv_occupancy, nonself_tv=r.tv_non_self_loop_occupancy, unmatched=r.total_unmatched_target_mass,
               tv_by_action=[float((r.tv_by_pair_full[a] * r.valid_action_rows[a] * r.source_action_counts[a]).sum()
                                   / max(1., (r.valid_action_rows[a] * r.source_action_counts[a]).sum())) for a in range(4)])
    if orth:
        out["orthogonal_preservation"] = float(np.mean([
            (np.diagonal(r.P_hat_full[a, :, :V]) * r.source_action_counts[a]).sum() / r.source_action_counts[a].sum()
            for a in orth]))
    return out, r


# --------------------------------------------------------------------------- open loop
def open_loop(start_beliefs, steps_actions, T, horizon):
    """Propagate many start beliefs [n, K] by their own action sequences [n, h] (no observations)."""
    b = start_beliefs.copy()
    for k in range(horizon):
        nxt = np.empty_like(b)
        for a in range(4):
            rows = steps_actions[:, k] == a
            nxt[rows] = b[rows] @ T[a]
        b = nxt
    return b


def starts(walks, horizon):
    idx = []
    for w_i, w in enumerate(walks):
        for t in range(BURN_IN, len(w["x"]) - horizon):
            idx.append((w_i, t))
    return idx


def position_scores(pos_dist, true_pos, positions):
    mass = pos_dist.sum(1)
    p = np.divide(pos_dist, mass[:, None], out=np.full_like(pos_dist, 1 / pos_dist.shape[1]), where=mass[:, None] > 0)
    rows = positions[:, 0]; cols = positions[:, 1]
    row_p = np.stack([p[:, rows == r].sum(1) for r in np.unique(rows)], 1)
    col_p = np.stack([p[:, cols == c].sum(1) for c in np.unique(cols)], 1)
    r_true = np.searchsorted(np.unique(rows), rows[true_pos]); c_true = np.searchsorted(np.unique(cols), cols[true_pos])
    return dict(position_accuracy=float((p.argmax(1) == true_pos).mean()),
                position_tv=float(np.mean(1 - p[np.arange(len(p)), true_pos])),
                row_accuracy=float((row_p.argmax(1) == r_true).mean()), col_accuracy=float((col_p.argmax(1) == c_true).mean()),
                unmapped_mass=float(np.mean(1 - np.minimum(mass, 1))))


def entropy_bits(p):
    q = np.clip(p, 1e-300, None)
    return -(p * np.log2(q)).sum(1)


# --------------------------------------------------------------------------- one case
def evaluate_case(args):
    (run, out_dir, level, seed, steps, arm, capacity, n_obs, vocabulary, positions, cell_obs, T_cell, labels,
     test_walks, cal_walks, gt, protocol, manifest) = args
    case_dir = run / f"level={level}" / f"seed={seed}" / f"steps={steps}" / arm
    dest = out_dir / f"level={level}" / f"seed={seed}" / f"steps={steps}" / arm
    if (dest / "case.json").exists():
        return json.loads((dest / "case.json").read_text())
    dest.mkdir(parents=True, exist_ok=True)
    arch = ALIAS.get(arm, arm)
    try:
        torch.set_num_threads(1)
        started = time.perf_counter()
        tensors = np.load(case_dir / "tensors.npz")
        row = json.loads((case_dir / "row.json").read_text())
        result = dict(level=level, seed=seed, steps=steps, arm=arm, model_nll_bits=row["nll_bits"])
        if arch == "readout_linear":
            model, info = reconstruct_linear(case_dir, dest / "reconstructed.pt", level, seed, steps, capacity, n_obs,
                                             vocabulary, manifest)
            result["reconstruction"] = info
        else:
            model = build_model(arch, tensors, capacity, n_obs, seed)
        test_f, cal_f = filtered(model, test_walks), filtered(model, cal_walks)
        nll = float(-np.concatenate([r["log_p"] for r in test_f]).mean() / LN2)
        if abs(nll - row["nll_bits"]) > 1e-9:
            raise ValueError(f"Rebuilt model NLL {nll} != recorded {row['nll_bits']}")
        n_cells = len(positions)
        reps = {}
        if arch.startswith("mono") or arch == "product":
            T = tensors["output"]
            reps["mono" if arch.startswith("mono") else "output"] = dict(
                T=T, test_b=[r["top_beliefs"] for r in test_f], cal_b=[r["top_beliefs"] for r in cal_f])
        figures = {}
        if arch in dc.EXPERT_ARMS:
            T1, T2 = tensors["expert1"], tensors["expert2"]
            obs1, obs2 = (e.clone_obs.numpy() for e in model.experts)
            N1, N2 = len(obs1), len(obs2)
            ok = dd.compatible(obs1, obs2)
            T_raw = dd.kron_tensor(T1, T2)
            T_cond_pairs, pairs = dd.conditioned_joint(T1, T2, obs1, obs2)
            def joint_beliefs(f):
                return [(r["expert_beliefs"][0][:, :, None] * r["expert_beliefs"][1][:, None, :]).reshape(len(r["log_p"]) + 1, -1)
                        for r in f]
            test_j, cal_j = joint_beliefs(test_f), joint_beliefs(cal_f)
            reps["joint_raw"] = dict(T=T_raw, test_b=test_j, cal_b=cal_j)
            reps["joint_cond"] = dict(T=T_cond_pairs, test_b=[b[:, pairs] for b in test_j], cal_b=[b[:, pairs] for b in cal_j])
            for k, (T_k, key) in enumerate(((T1, 0), (T2, 1))):
                reps[f"expert{k + 1}"] = dict(T=T_k, test_b=[r["expert_beliefs"][key] for r in test_f],
                                              cal_b=[r["expert_beliefs"][key] for r in cal_f])
            # ---- 1. Joint target-mass categories (hard-decoded sources along test walks; soft predictive)
            source = manifest.get("source_steps") or max(2000, max(manifest["steps"]))
            x_train, a_train, _ = runner.training_stream(level, seed, manifest["rand_prob"], source, vocabulary)
            train_f = dc.filter_walk(model, x_train[:steps], a_train[:steps - 1])
            seen_train = np.zeros(N1 * N2, bool)
            seen_train[train_f["expert_beliefs"][0].argmax(1) * N2 + train_f["expert_beliefs"][1].argmax(1)] = True
            test_dec = [b.argmax(1) for b in test_j]
            occupied_test = np.zeros(N1 * N2, bool); occupied_test[np.concatenate(test_dec)] = True
            cats = dict(incompatible=~ok, compatible_unseen_in_training=ok & ~seen_train,
                        compatible_seen_in_training_unoccupied_on_test=ok & seen_train & ~occupied_test,
                        compatible_occupied_on_test=ok & occupied_test)
            hard_rows = np.concatenate([T_raw[w["a"], d[:-1]] for w, d in zip(test_walks, test_dec)])
            result.update({f"joint_raw_mass_hard_{k}": v for k, v in dd.target_mass_categories(hard_rows, cats).items()})
            soft_rows = []
            for r, w in zip(test_f, test_walks):
                p1 = np.einsum("tk,tkl->tl", r["expert_beliefs"][0][:-1], T1[w["a"]])
                p2 = np.einsum("tk,tkl->tl", r["expert_beliefs"][1][:-1], T2[w["a"]])
                soft_rows.append((p1[:, :, None] * p2[:, None, :]).reshape(len(p1), -1))
            result.update({f"joint_raw_mass_soft_{k}": v for k, v in dd.target_mass_categories(np.concatenate(soft_rows), cats).items()})
            result.update(joint_compatible_states=int(ok.sum()), joint_states=int(N1 * N2),
                          joint_seen_in_training=int(seen_train.sum()), joint_occupied_on_test=int(occupied_test.sum()))
            # joint NLLs: raw sub-probability (p1 p2) and compatibility-conditioned (product of experts)
            e1 = np.concatenate([r["expert_log_p"][0] for r in test_f]); e2 = np.concatenate([r["expert_log_p"][1] for r in test_f])
            poe = []
            for r, w in zip(test_f, test_walks):
                o = [np.stack([np.bincount(obs_k, weights=row_b @ Tk[a], minlength=n_obs)
                               for row_b, a in zip(r["expert_beliefs"][k][:-1], w["a"])])
                     for k, (obs_k, Tk) in enumerate(((obs1, T1), (obs2, T2)))]
                joint_obs = o[0] * o[1]
                poe.append(np.log(joint_obs[np.arange(len(w["a"])), w["x"][1:]] / joint_obs.sum(1)))
            result.update(joint_raw_nll_bits=float(-(e1 + e2).mean() / LN2),
                          joint_cond_nll_bits=float(-np.concatenate(poe).mean() / LN2),
                          expert1_nll_bits=float(-e1.mean() / LN2), expert2_nll_bits=float(-e2.mean() / LN2))
        cmodel = kmodel = None
        if arm in COMPOSER_ARMS or arch == "product":
            kmodel, kreps, kextra = composer_representations(
                case_dir, row, model, capacity, n_obs, seed, test_walks, cal_walks, gt, protocol,
                cm=product_composer(model, capacity, n_obs, seed) if arch == "product" else None)
            reps.update(kreps); result.update(kextra)
        if is_composed(arm):
            cmodel, creps, cextra = composed_representations(case_dir, row, model, capacity, n_obs, seed, test_walks, cal_walks)
            reps.update(creps); result.update(cextra)
        # ---- 2 + 4A + 4B. Cell-level metrics for every representation (analytical, empirical hard/soft)
        soft_maps, hard_maps = {}, {}
        for name, rep in reps.items():
            test_d = [b.argmax(1) for b in rep["test_b"]]
            hard_maps[name] = canonical_hard_map(test_d, [w["pos"] for w in test_walks], rep["T"].shape[1], n_cells)
            cal_d = [b.argmax(1) for b in rep["cal_b"]]
            K = rep["T"].shape[1]
            metrics, soft_maps[name] = cell_metrics(rep["T"], rep["test_b"], test_d, rep["cal_b"], cal_d, test_walks,
                                                    cal_walks, gt, protocol, T_cell, n_cells, f"{name}_analytical_")
            result.update(metrics)
            hard_emp, soft_emp = empirical_tensors(rep["test_b"], test_d, test_walks, K)
            for kind, T_emp in (("empirical_hard", hard_emp), ("empirical_soft", soft_emp)):
                m, _ = cell_metrics(T_emp + 0., rep["test_b"], test_d, rep["cal_b"], cal_d, test_walks, cal_walks, gt,
                                    protocol, T_cell, n_cells, f"{name}_{kind}_")
                result.update({k: v for k, v in m.items() if "tv" in k or "unmatched" in k})
        # ---- 3. Individual expert abstractions
        if arch in dc.EXPERT_ARMS:
            x_test = np.concatenate([w["x"] for w in test_walks]); pos_test = np.concatenate([w["pos"] for w in test_walks])
            N_ai = np.zeros((4, n_cells))
            for w in test_walks:
                np.add.at(N_ai, (w["a"], w["pos"][:-1]), 1)
            for k in (1, 2):
                rep = reps[f"expert{k}"]
                b_test = np.concatenate(rep["test_b"]); b_cal = np.concatenate(rep["cal_b"])
                infos = {}
                for name in ABSTRACTIONS:
                    lab = labels[name]
                    h = runner.conditional_entropy(lab[pos_test], x_test)
                    infos[name] = runner.fraction(runner.conditional_mi(b_test, lab[pos_test], x_test), h)
                    result[f"expert{k}_{name}_info_frac"] = infos[name]
                best = max(infos, key=lambda n: -1 if infos[n] is None else infos[n])
                result[f"expert{k}_best_abstraction"] = best
                for name in ABSTRACTIONS:
                    lab = labels[name]; V = int(lab.max()) + 1
                    truth = dd.abstract_dynamics(T_cell, lab, N_ai)
                    P_true = truth["P"]; valid = truth["source_weight"] > 0; weights = truth["source_weight"]
                    S_cal = soft_cooccurrence(b_cal, lab[np.concatenate([w["pos"] for w in cal_walks])], V)
                    smap = np.divide(S_cal, S_cal.sum(1, keepdims=True), out=np.zeros_like(S_cal), where=S_cal.sum(1, keepdims=True) > 1e-9)
                    W = source_weights(rep["test_b"], test_walks, V, label_map=lab)
                    test_d = [b.argmax(1) for b in rep["test_b"]]
                    hard_emp, soft_emp = empirical_tensors(rep["test_b"], test_d, test_walks, rep["T"].shape[1])
                    orth = dd.orthogonal_actions(P_true)
                    for kind, T_k in (("analytical", rep["T"]), ("empirical_hard", hard_emp),
                                      ("empirical_soft", soft_emp)):
                        can, can_r = canonical_abstraction(T_k + 0., test_d, test_walks, lab, V, orth)
                        result.update({f"expert{k}_{name}_{kind}_canonical_{m}": v for m, v in can.items()})
                        if name == best and kind == "analytical":
                            figures[f"expert{k}_canonical_projected"] = can_r.P_hat_full[:, :, :V]
                            figures[f"expert{k}_canonical_truth"] = can_r.P_true_full[:, :, :V]
                    for kind, T_k in (("analytical", rep["T"]), ("empirical_hard", row_normalise(hard_emp)),
                                      ("empirical_soft", row_normalise(soft_emp))):
                        P = dd.soft_projection(row_normalise(T_k), smap, W)
                        tv, tv_pairs = dd.action_tv(P, P_true, valid, weights)
                        pre = f"expert{k}_{name}_{kind}"
                        result[f"{pre}_tv"] = tv
                        result[f"{pre}_tv_by_action"] = [float((tv_pairs[a] * weights[a]).sum() / weights[a].sum()) for a in range(4)]
                        if orth:
                            stay = [float((np.diagonal(P[a, :, :V]) * weights[a]).sum() / weights[a].sum()) for a in orth]
                            result[f"{pre}_orthogonal_preservation"] = float(np.mean(stay))
                        if name == best and kind == "analytical":
                            figures[f"expert{k}_projected"] = P[:, :, :V]; figures[f"expert{k}_truth"] = P_true
                    result[f"{name}_irreducible_ambiguity_tv"] = truth["mean_ambiguity_tv"]
                    result[f"{name}_markov"] = truth["markov"]
                # raw expert tensor ordered by aligned best abstraction (for visualisation)
                lab = labels[best]
                S_cal = soft_cooccurrence(b_cal, lab[np.concatenate([w["pos"] for w in cal_walks])], int(lab.max()) + 1)
                order = np.lexsort((S_cal.argmax(1), model.experts[k - 1].clone_obs.numpy()))
                figures[f"expert{k}_T_ordered"] = rep["T"][:, order][:, :, order]
                figures[f"expert{k}_order_value"] = S_cal.argmax(1)[order]
                figures[f"expert{k}_order_obs"] = model.experts[k - 1].clone_obs.numpy()[order]
        # ---- 4C. Open-loop dynamics
        for h in HORIZONS:
            idx = starts(test_walks, h)
            wi = np.array([i for i, _ in idx]); ti = np.array([t for _, t in idx])
            acts = np.stack([test_walks[i]["a"][t:t + h] for i, t in idx])
            true_pos = np.array([test_walks[i]["pos"][t + h] for i, t in idx])
            true_x = np.array([test_walks[i]["x"][t + h] for i, t in idx])
            if kmodel is not None and not kmodel.fixed_experts:      # full stack: experts propagate, their predictions feed the composer
                bc = np.stack([reps["composer"]["test_b"][i][t] for i, t in idx])
                b1 = np.stack([test_f[i]["expert_beliefs"][0][t] for i, t in idx])
                b2 = np.stack([test_f[i]["expert_beliefs"][1][t] for i, t in idx])
                bf = cp.full_stack_open_loop(kmodel, bc, b1, b2, acts)
                scores = position_scores(bf @ hard_maps["composer"], true_pos, positions)
                result.update({f"open{h}_composer_fullstack_{k}": v for k, v in scores.items()})
                if kmodel.composer.kind != "gaussian_free":
                    o = np.stack([np.bincount(kmodel.composer.clone_obs.numpy(), weights=v, minlength=n_obs) for v in bf])
                    result[f"open{h}_composer_fullstack_obs_nll_bits"] = float(-np.log(np.clip(o[np.arange(len(o)), true_x], 1e-300, None)).mean() / LN2)
            if cmodel is not None:      # propagate the experts, compose afterwards (no composed operator needed)
                b1 = np.stack([test_f[i]["expert_beliefs"][0][t] for i, t in idx])
                b2 = np.stack([test_f[i]["expert_beliefs"][1][t] for i, t in idx])
                p1, p2 = open_loop(b1, acts, T1, h), open_loop(b2, acts, T2, h)
                with torch.no_grad():
                    comp = cmodel.composition
                    lpJ = comp.compose(comp.params(), *(torch.log(torch.as_tensor(v)).clamp_min(-1e10) for v in (p1, p2)))
                    bJ = lpJ.exp().numpy()
                    oJ = comp.obs_log_prob(lpJ).numpy()
                result[f"open{h}_composed_propagated_obs_nll_bits"] = float(-oJ[np.arange(len(oJ)), true_x].mean() / LN2)
                scores = position_scores(bJ @ hard_maps["composed_empirical"], true_pos, positions)
                result.update({f"open{h}_composed_propagated_{k}": v for k, v in scores.items()})
                result[f"open{h}_composed_propagated_belief_entropy_bits"] = float(entropy_bits(bJ).mean())
            for name, rep in reps.items():
                if name.startswith("expert"):
                    continue
                if name == "joint_raw":
                    b1 = np.stack([test_f[i]["expert_beliefs"][0][t] for i, t in idx])
                    b2 = np.stack([test_f[i]["expert_beliefs"][1][t] for i, t in idx])
                    p1 = open_loop(b1, acts, T1, h); p2 = open_loop(b2, acts, T2, h)
                    joint = (p1[:, :, None] * p2[:, None, :]).reshape(len(p1), -1)
                    incompatible = joint[:, ~ok].sum(1)
                    pos_sets = dict(canonical=joint @ hard_maps[name], calibsoft=joint @ soft_maps[name])
                    ent = entropy_bits(p1) + entropy_bits(p2)
                    o1 = np.stack([np.bincount(obs1, weights=v, minlength=n_obs) for v in p1])
                    o2 = np.stack([np.bincount(obs2, weights=v, minlength=n_obs) for v in p2])
                    jo = o1 * o2
                    nll_raw = -np.log(jo[np.arange(len(jo)), true_x])
                    nll_cond = -np.log(jo[np.arange(len(jo)), true_x] / jo.sum(1))
                    result[f"open{h}_joint_raw_incompatible_mass"] = float(incompatible.mean())
                    result[f"open{h}_joint_raw_obs_nll_bits"] = float(nll_raw.mean() / LN2)
                    result[f"open{h}_joint_product_readout_obs_nll_bits"] = float(nll_cond.mean() / LN2)
                    if arch == "readout_linear":
                        b1p = open_loop(b1, acts[:, :-1], T1, h - 1) if h > 1 else b1
                        b2p = open_loop(b2, acts[:, :-1], T2, h - 1) if h > 1 else b2
                        with torch.no_grad():
                            feats = torch.as_tensor(np.concatenate([b1p, b2p], 1))
                            last = torch.as_tensor(acts[:, -1])
                            logits = torch.einsum("bon,bn->bo", model.readout_R[last], feats) + model.readout_c[last]
                            lp = torch.log_softmax(logits, -1).numpy()
                        result[f"open{h}_linear_readout_obs_nll_bits"] = float(-lp[np.arange(len(lp)), true_x].mean() / LN2)
                else:
                    b0 = np.stack([rep["test_b"][i][t] for i, t in idx])
                    T_use = rep["T"]
                    bh = open_loop(b0, acts, T_use, h)
                    pos_sets = dict(canonical=bh @ hard_maps[name], calibsoft=bh @ soft_maps[name])
                    ent = entropy_bits(bh / bh.sum(1, keepdims=True))
                    if name == "composer" and kmodel.composer.kind != "gaussian_free":
                        o = np.stack([np.bincount(kmodel.composer.clone_obs.numpy(), weights=v, minlength=n_obs) for v in bh])
                        result[f"open{h}_composer_obs_nll_bits"] = float(-np.log(np.clip(o[np.arange(len(o)), true_x], 1e-300, None)).mean() / LN2)
                    if name in ("mono", "output"):
                        o = np.stack([np.bincount(model.output.clone_obs.numpy(), weights=v, minlength=n_obs) for v in bh])
                        result[f"open{h}_{name}_obs_nll_bits"] = float(-np.log(o[np.arange(len(o)), true_x]).mean() / LN2)
                    if name == "joint_cond":
                        cobs = obs1[pairs // N2]
                        o = np.stack([np.bincount(cobs, weights=v, minlength=n_obs) for v in bh])
                        result[f"open{h}_joint_cond_obs_nll_bits"] = float(-np.log(o[np.arange(len(o)), true_x]).mean() / LN2)
                for decoder, pos in pos_sets.items():
                    scores = position_scores(pos, true_pos, positions)
                    tag = "" if decoder == "canonical" else "calibsoft_"
                    result.update({f"open{h}_{name}_{tag}{k}": v for k, v in scores.items()})
                result[f"open{h}_{name}_belief_entropy_bits"] = float(ent.mean())
        result["eval_seconds"] = time.perf_counter() - started
        (dest / "case.json").write_text(json.dumps(result, indent=1, allow_nan=True))
        if figures:
            np.savez_compressed(dest / "figures.npz", **figures)
        print(f"done seed={seed} N={steps} {arm} ({result['eval_seconds']:.0f}s)", flush=True)
        return result
    except Exception as error:
        (dest / "failure.json").write_text(json.dumps(dict(error=repr(error), traceback=traceback.format_exc())))
        print(f"FAILED seed={seed} N={steps} {arm}: {error!r}", flush=True)
        return None


# --------------------------------------------------------------------------- horizon analysis (section 5)
def horizon_analysis(positions, cell_obs, T_cell, labels, occupancy, rand_prob, max_h, out_dir):
    rows_out = []
    pair_rows = []
    classes = [x for x in np.unique(cell_obs) if (cell_obs == x).sum() > 1]
    minimum = {}
    for h in range(1, max_h + 1):
        keys, cells, probs = dd.policy_histories(T_cell, cell_obs, h, rand_prob)
        for x in classes:
            members = np.flatnonzero(cell_obs == x)
            prior = occupancy[members]
            for name in ("row", "col"):
                h0, info = dd.factor_information(keys, cells, probs, members, labels[name], prior)
                if h0 > 0:
                    rows_out.append(dict(horizon=h, observation=int(x), cells=len(members), factor=name,
                                         prior_entropy_bits=h0, info_bits=info, info_frac=info / h0))
            h0, info = dd.factor_information(keys, cells, probs, members, np.arange(len(positions)), prior)
            rows_out.append(dict(horizon=h, observation=int(x), cells=len(members), factor="cell",
                                 prior_entropy_bits=h0, info_bits=info, info_frac=info / h0 if h0 else None))
            tv = dd.history_distinguishability(keys, cells, probs, members.tolist())
            for (s, t), value in tv.items():
                kind = ("row" if positions[s, 1] == positions[t, 1] else "col" if positions[s, 0] == positions[t, 0] else "both")
                pair_rows.append(dict(horizon=h, observation=int(x), s=int(s), t=int(t), kind=kind, policy_tv=value))
                if value > 1e-12:
                    minimum.setdefault((int(s), int(t)), h)
        print(f"horizon {h} done", flush=True)
    for r in pair_rows:
        r["min_informative_horizon"] = minimum.get((r["s"], r["t"]))
    (out_dir / "horizon_information.json").write_text(json.dumps(rows_out, indent=1))
    (out_dir / "horizon_pairs.json").write_text(json.dumps(pair_rows))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--steps", nargs="+", type=int, default=[5000])
    p.add_argument("--arms", nargs="+", default=["readout_linear", "readout_product", "product", "mono_gt", "mono_matched"])
    p.add_argument("--calibration-seed", type=int, default=20000)
    p.add_argument("--max-horizon", type=int, default=8)
    p.add_argument("--skip-horizon", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    run, out = args.run.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((run / "experiment.json").read_text())
    tasks = []
    for level in manifest["levels"]:
        positions, raw = runner.cell_observations(level)
        cell_obs, vocabulary = to_indices(raw)
        capacity = dc.capacity_table(cell_obs, positions, len(vocabulary), 4)
        test_walks, gt, protocol = load_walks(run, level, manifest["eval_rand_prob"], manifest["evaluation_seed"],
                                              manifest["walks"], manifest["walk_length"], vocabulary)
        cal_walks, _, _ = load_walks(out, level, manifest["eval_rand_prob"], args.calibration_seed,
                                     manifest["walks"], manifest["walk_length"], vocabulary)
        displacements = dd.infer_displacements(np.asarray(gt["T_GT"]), positions)
        T_cell = dd.cell_transitions(positions, displacements)
        T_gt = row_normalise(np.asarray(gt["T_GT"], float))
        observed = np.asarray(gt["T_GT"]).sum(-1) > 0
        if not np.allclose(T_gt[observed], T_cell[observed]):
            raise ValueError("Geometric cell dynamics disagree with the empirical ground truth")
        labels = dd.abstraction_labels(positions)
        (out / f"level={level}").mkdir(exist_ok=True)
        (out / f"level={level}" / "geometry.json").write_text(json.dumps(dict(
            displacements=displacements.tolist(), positions=positions.tolist(), cell_obs=cell_obs.tolist(),
            abstractions={k: dict(markov=dd.abstract_dynamics(T_cell, v, np.ones((4, len(positions))))["markov"],
                                  ambiguity_uniform_occupancy=dd.abstract_dynamics(T_cell, v, np.ones((4, len(positions))))["mean_ambiguity_tv"])
                          for k, v in labels.items()})))
        if not args.skip_horizon and not (out / f"level={level}" / "horizon_information.json").exists():
            occupancy = np.bincount(np.concatenate([w["pos"] for w in test_walks]), minlength=len(positions)).astype(float)
            horizon_analysis(positions, cell_obs, T_cell, labels, occupancy, manifest["eval_rand_prob"], args.max_horizon,
                             out / f"level={level}")
        for seed in args.seeds:
            for steps in args.steps:
                for arm in args.arms:
                    if not (run / f"level={level}" / f"seed={seed}" / f"steps={steps}" / arm / "row.json").exists():
                        print(f"skip (not trained yet) seed={seed} N={steps} {arm}", flush=True)
                        continue
                    tasks.append((run, out, level, seed, steps, arm, capacity, len(vocabulary), vocabulary, positions,
                                  cell_obs, T_cell, labels, test_walks, cal_walks, gt, protocol, manifest))
    if args.workers == 1:
        results = [evaluate_case(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = [f.result() for f in as_completed([ex.submit(evaluate_case, t) for t in tasks])]
    print(f"{sum(r is not None for r in results)}/{len(results)} cases evaluated under {out}", flush=True)


if __name__ == "__main__":
    main()
