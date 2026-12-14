"""Evaluate the Phase 13 four-sensor study (run_deep_cscg_sensory_experiment.py).

Cases per (level, seed, N):
  pretrain   first layer = independently pretrained sensory experts; product arms A (unrestricted) and B (compatible)
  oracle     first layer = exact sensory experts;                    product arms C and D
  <arm>      every output-CSCG arm (E-L, optional rnd2 / preft) and monolith control

First-layer metrics per expert (north, south, east, west), against its axis abstraction (row for N/S, column for E/W):
held-out single-sensor NLL, canonical abstract TV and no-self TV (alignment fitted on calibration walks), purity,
concentration, coverage, coordinate information given its own sensor (and given the full observation), cell
information, clone utilisation, open-loop coordinate accuracy (h = 1, 2, 4, 8) and the identified abstraction.

Product metrics (b_N (x) b_S (x) b_E (x) b_W, 1,600 states at level 23):
  explicit   the dense Cartesian-product operator (x)_e T_e^a, built here only (evaluation diagnostic), on the established
             canonical protocol (argmax alignment) and the held-out hard / soft projections (dyn.cell_metrics)
  empirical  a calibration-fitted soft decoder P(cell | product state) applied to held-out walks: localisation and
             the empirical action-conditioned cell transition TV of the decoded beliefs (no model operator involved)
  NLL        unrestricted (all 16 sensor vectors) and observation-compatible; removed (incompatible) mass
  consistency  mass on configurations where N and S (E and W) disagree about the row (column): exact clone
             coordinates for oracle experts, calibration hard maps for learned experts (also reported for the oracle,
             as a check of the procedure); filtered and one-step predictive beliefs
  information  cell information of each expert, opposing pairs and the four-way product; redundancy, complementarity
  open loop  factorised (each expert by its own T), product decoded through the calibration hard map
  oracle only  TV between the consistency-conditioned product and the exact physical posterior

Output-CSCG metrics: composer NLL, composer explicit TV, calibrated localisation, open loop (composer only and full
stack), composer and distributed information, prototype utilisation / separation, lesions (each expert, opposing
pairs, all experts) and, for end-to-end arms, the first layer after training.

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_sensory_eval.py --run results/diagnostics/deep_cscg_sensory_l23_v1 \
    --steps 5000 --workers 8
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
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

import deep_cscg_dynamics_eval as dyn  # noqa: E402
import deep_cscg_factor_eval as fe  # noqa: E402
import run_deep_cscg_experiment as runner  # noqa: E402
import run_deep_cscg_sensory_experiment as sx  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_abstractions as da  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_composer as cp  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_dynamics as dd  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_factor as fc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_sensory as ss  # noqa: E402
from mercury_runs.algorithms.cscg.torch_gradient import NEG_INF  # noqa: E402

LN2 = np.log(2.)
HORIZONS = (1, 2, 4, 8)
AXIS_NAME = ("row", "col")
LESIONS = {"north": (0,), "south": (1,), "east": (2,), "west": (3,), "north_south": (0, 1), "east_west": (2, 3),
           "all": (0, 1, 2, 3)}


def coord_labels(ctx, e):
    return ctx["coord_idx"][ss.AXIS[ss.SENSORS[e]]]


# --------------------------------------------------------------------------- first layer
def expert_metrics(e, T, tb, cb, sens_lp, ctx, out, prefix):
    s = ss.SENSORS[e]; ax = ss.AXIS[s]; name = AXIS_NAME[ax]
    lab = ctx["labels"][name]
    td = [b.argmax(1) for b in tb]; cd = [b.argmax(1) for b in cb]
    sc, _ = da.evaluate_against(T, lab, ctx["refs"][name]["uniform"]["P"], cd, ctx["cpos"], ctx["cinc"], td, ctx["tpos"], ctx["tinc"])
    out.update({f"{prefix}_{m}": v for m, v in sc.items()})
    orth = [a for a in range(4) if ctx["disp"][a][ax] == 0]
    out[f"{prefix}_orthogonal_stay"] = float(np.mean([sc["preserve_probability"][a] for a in orth]))
    b = np.concatenate(tb); lt = lab[ctx["pos_test"]]; sensor = ctx["smaps"][e][ctx["x_test"]]
    out[f"{prefix}_info_given_sensor"] = runner.fraction(runner.conditional_mi(b, lt, sensor), runner.conditional_entropy(lt, sensor))
    out[f"{prefix}_info_given_obs"] = runner.fraction(runner.conditional_mi(b, lt, ctx["x_test"]), runner.conditional_entropy(lt, ctx["x_test"]))
    out[f"{prefix}_cell_info_frac"] = runner.fraction(runner.conditional_mi(b, ctx["pos_test"], ctx["x_test"]), ctx["h_cell"])
    clone_obs = np.repeat(np.arange(2), ctx["counts"][e])
    out[f"{prefix}_utilisation"] = cp.within_class_utilisation(clone_obs, b.sum(0))
    out[f"{prefix}_occupied"] = int(len(np.unique(b.argmax(1)))); out[f"{prefix}_states"] = int(T.shape[1])
    if sens_lp is not None:
        out[f"{prefix}_sensor_nll_bits"] = float(-np.concatenate(sens_lp).mean() / LN2)
    hard = dyn.canonical_hard_map(td, [lab[p] for p in ctx["tpos"]], T.shape[1], int(lab.max()) + 1)
    for h in HORIZONS:
        idx = dyn.starts(ctx["test"], h)
        b0 = np.stack([tb[i][t] for i, t in idx]); acts = np.stack([ctx["test"][i]["a"][t:t + h] for i, t in idx])
        truth = np.array([lab[ctx["test"][i]["pos"][t + h]] for i, t in idx])
        pr = dyn.open_loop(b0, acts, T, h) @ hard
        out[f"{prefix}_open{h}_accuracy"] = float(((pr.argmax(1) == truth) & (pr.sum(1) > 0)).mean())
    ident = fe.identification(T, tb, cb, ctx)
    out[f"{prefix}_best"] = ident["best"]
    out[f"{prefix}_abstraction_tv"] = {k: ident["scores"][k]["tv"] for k in ("row", "col", "physical") if k in ident["scores"]}


def redundancy(a, b, ab):
    """(I_a + I_b - I_ab) / min(I_a, I_b); None where undefined (no residual uncertainty, or no information)."""
    if None in (a, b, ab) or min(a, b) <= 1e-9:
        return None
    return (a + b - ab) / min(a, b)


def first_layer_block(m, ctx, out, prefix=""):
    """Every expert's own metrics, then the product. Returns the filtered walks."""
    T = [e.log_T().exp().detach().numpy() for e in m.experts]
    tf = [m.expert_filter(w["x"], w["a"]) for w in ctx["test"]]; cf = [m.expert_filter(w["x"], w["a"]) for w in ctx["cal"]]
    for e, s in enumerate(ss.SENSORS):
        expert_metrics(e, T[e], [r["expert_beliefs"][e] for r in tf], [r["expert_beliefs"][e] for r in cf],
                       [r["sensor_log_p"][e] for r in tf], ctx, out, f"{prefix}{s}")
    # opposite-facing experts: equivalent or complementary? (soft co-occurrence of their coordinate decodings)
    for (i, j), nm in zip(ss.OPPOSING, ("north_south", "east_west")):
        bi = np.concatenate([r["expert_beliefs"][i] for r in tf]); bj = np.concatenate([r["expert_beliefs"][j] for r in tf])
        pair = ss.product_beliefs([bi, bj])
        lab = ctx["labels"][AXIS_NAME[ss.AXIS[ss.SENSORS[i]]]][ctx["pos_test"]]
        h = runner.conditional_entropy(lab, ctx["x_test"])
        ii, ij, ip = (runner.fraction(runner.conditional_mi(b, lab, ctx["x_test"]), h) for b in (bi, bj, pair))
        out[f"{prefix}{nm}_axis_info"] = dict(first=ii, second=ij, pair=ip)
        out[f"{prefix}{nm}_axis_redundancy"] = redundancy(ii, ij, ip)
        out[f"{prefix}{nm}_axis_complementarity"] = None if None in (ii, ij, ip) else ip - max(ii, ij)
    return T, tf, cf


def product_block(m, T, tf, cf, ctx, out, abstractions, exact_coords=None, prefix="product"):
    out[f"{prefix}_unrestricted_nll_bits"] = float(-np.concatenate([r["unrestricted_log_p"] for r in tf]).mean() / LN2)
    out[f"{prefix}_compatible_nll_bits"] = float(-np.concatenate([r["compatible_log_p"] for r in tf]).mean() / LN2)
    rm = np.concatenate([r["removed_mass"] for r in tf])
    out[f"{prefix}_incompatible_mass_mean"] = float(rm.mean()); out[f"{prefix}_incompatible_mass_max"] = float(rm.max())
    out[f"{prefix}_incompatible_mass_frac_steps_gt_1pct"] = float((rm > 0.01).mean())
    out[f"{prefix}_per_seed_sensor_nll_bits"] = {s: float(-np.concatenate([r["sensor_log_p"][e] for r in tf]).mean() / LN2)
                                                 for e, s in enumerate(ss.SENSORS)}
    # latent consistency (calibration hard maps; exact coordinates for the oracle)
    n_coords = (len(ctx["rows"]), len(ctx["cols"]))
    cal_maps = [ss.coordinate_map(np.concatenate([r["expert_beliefs"][e] for r in cf]),
                                  np.concatenate([coord_labels(ctx, e)[w["pos"]] for w in ctx["cal"]]), n_coords[ss.AXIS[s]])
                for e, s in enumerate(ss.SENSORS)]
    maps = {"calibrated": cal_maps}
    if exact_coords is not None:
        maps["exact"] = exact_coords
        out[f"{prefix}_calibration_map_matches_exact"] = bool(all(np.array_equal(a, b) for a, b in zip(cal_maps, exact_coords)))
    for mname, cm in maps.items():
        for kind, key in (("filtered", "expert_beliefs"), ("predicted", "expert_predicted")):
            inc = ss.inconsistency([np.concatenate([r[key][e] for r in tf]) for e in range(4)], cm, n_coords)
            for k, v in inc.items():
                out[f"{prefix}_inconsistent_{mname}_{kind}_{k}"] = float(v.mean())
    if exact_coords is not None:
        tvc, tvu = [], []
        for w, r in zip(ctx["test"], tf):
            exact = ss.exact_cell_filter(ctx["T_cell"], ctx["cell_obs"], w["x"], w["a"])
            q = ss.consistent_cell_posterior(r["expert_beliefs"], exact_coords, ctx["positions"])
            tvc.append(0.5 * np.abs(q - exact).sum(1))
        tvc = np.concatenate(tvc)
        out[f"{prefix}_consistent_vs_exact_posterior_tv"] = float(tvc.mean())
        out[f"{prefix}_consistent_vs_exact_posterior_tv_frac_gt_1pct"] = float((tvc > 0.01).mean())
    # explicit operator (dense, evaluation only) and empirical decoding
    tb = [ss.product_beliefs(r["expert_beliefs"]) for r in tf]; cb = [ss.product_beliefs(r["expert_beliefs"]) for r in cf]
    TK = ss.kron_tensor_all(T)
    td = [b.argmax(1) for b in tb]; cd = [b.argmax(1) for b in cb]
    mtr, _ = dyn.cell_metrics(TK, tb, td, cb, cd, ctx["test"], ctx["cal"], ctx["gt"], ctx["protocol"], ctx["T_cell"],
                              ctx["n_cells"], f"{prefix}_explicit_")
    out.update({k: v for k, v in mtr.items() if not isinstance(v, (list, dict))})
    b = np.concatenate(tb)
    out[f"{prefix}_cell_info_frac"] = runner.fraction(runner.conditional_mi(b, ctx["pos_test"], ctx["x_test"]), ctx["h_cell"])
    out[f"{prefix}_joint_states_occupied"] = int(len(np.unique(b.argmax(1)))); out[f"{prefix}_joint_states"] = int(b.shape[1])
    D = fc.fit_decoder(np.concatenate(cb), np.concatenate(ctx["cpos"]), ctx["n_cells"])
    q_test = [x @ D for x in tb]
    sc = dyn.position_scores(np.concatenate(q_test), ctx["pos_test"], ctx["positions"])
    out.update({f"{prefix}_caldecoded_{k}": v for k, v in sc.items()})
    out[f"{prefix}_empirical_tv"], out[f"{prefix}_empirical_nonself_tv"] = empirical_tv(q_test, ctx)
    hard = dyn.canonical_hard_map(cd, ctx["cpos"], b.shape[1], ctx["n_cells"])      # calibration hard map
    for h in HORIZONS:
        idx = dyn.starts(ctx["test"], h)
        acts = np.stack([ctx["test"][i]["a"][t:t + h] for i, t in idx])
        b0 = [np.stack([tf[i]["expert_beliefs"][e][t] for i, t in idx]) for e in range(4)]
        pr = ss.product_beliefs(ss.factorised_open_loop(b0, T, acts)) @ hard
        true_pos = np.array([ctx["test"][i]["pos"][t + h] for i, t in idx])
        out.update({f"open{h}_{prefix}_{k}": v for k, v in dyn.position_scores(pr, true_pos, ctx["positions"]).items()})
    # information of single experts, opposing pairs and the four-way product
    info = {}
    for nm, sub in (("north", (0,)), ("south", (1,)), ("east", (2,)), ("west", (3,)), ("north_south", (0, 1)),
                    ("east_west", (2, 3)), ("all", (0, 1, 2, 3))):
        bb = ss.product_beliefs([np.concatenate([r["expert_beliefs"][e] for r in tf]) for e in sub])
        info[nm] = runner.fraction(runner.conditional_mi(bb, ctx["pos_test"], ctx["x_test"]), ctx["h_cell"])
    out[f"{prefix}_cell_info_by_subset"] = info
    singles = [info[s] for s in ss.SENSORS]
    out[f"{prefix}_redundancy"] = (sum(singles) - info["all"]) / max(singles) if max(singles) > 1e-9 else None
    out[f"{prefix}_complementarity"] = info["all"] - max(singles)
    out[f"{prefix}_vertical_pair_redundancy"] = redundancy(info["north"], info["south"], info["north_south"])
    out[f"{prefix}_horizontal_pair_redundancy"] = redundancy(info["east"], info["west"], info["east_west"])
    abstractions[prefix] = fe.identification(TK, tb, cb, ctx)
    del TK


def empirical_tv(q_test, ctx):
    """Action-conditioned cell transition TV of calibration-decoded beliefs (soft co-occurrence of consecutive decoded
    posteriors), weighted by the held-out (action, cell) occupancy -- no model transition operator involved."""
    n = ctx["n_cells"]; P = np.zeros((4, n, n)); N_ai = np.zeros((4, n))
    for q, w in zip(q_test, ctx["test"]):
        for a in range(4):
            t = np.flatnonzero(w["a"] == a)
            P[a] += q[t].T @ q[t + 1]
        np.add.at(N_ai, (w["a"], w["pos"][:-1]), 1.)
    mass = P.sum(-1, keepdims=True)
    P = np.divide(P, mass, out=np.zeros_like(P), where=mass > 0)
    P = np.concatenate([P, (mass[..., 0] == 0)[..., None].astype(float)], -1)
    valid = N_ai > 0
    return dd.action_tv(P, ctx["T_cell"], valid, N_ai)[0], dd.non_self_tv(P, ctx["T_cell"], valid, N_ai)


# --------------------------------------------------------------------------- output CSCG
def full_stack_open_loop(m, b_c, bs, actions):
    """Composer open loop with every expert propagated by its own T; predicted expert beliefs are continuous evidence
    (no raw mask). Not exact inference (Phase 12)."""
    comp = m.composer; params = comp.params()
    Ts = [e.log_T().exp() for e in m.experts]
    lc = torch.log(torch.as_tensor(b_c)).clamp_min(NEG_INF); p = [torch.as_tensor(b) for b in bs]
    A_ = torch.as_tensor(actions)
    with torch.no_grad():
        for j in range(A_.shape[1]):
            p = [torch.einsum("bk,bkl->bl", pk, T[A_[:, j]]) for pk, T in zip(p, Ts)]
            lp = comp.predict(lc, A_[:, j], params["log_T"])
            lc = dc.Layer.normalise(lp + comp.log_evidence(*(torch.log(v).clamp_min(NEG_INF) for v in p), params))
    return lc.exp().numpy()


def composer_block(m, case, row, ctx, out, abstractions):
    comp = m.composer
    Tc = comp.log_T().exp().detach().numpy()
    started = time.perf_counter()
    tw = [cp.composer_walk(m, w["x"], w["a"]) for w in ctx["test"]]
    out["inference_ms_per_step"] = 1e3 * (time.perf_counter() - started) / sum(len(w["x"]) for w in ctx["test"])
    cw = [cp.composer_walk(m, w["x"], w["a"]) for w in ctx["cal"]]
    tb = [r["filtered"] for r in tw]; cb = [r["filtered"] for r in cw]
    out["composer_nll_bits"] = float(-np.concatenate([r["log_p"] for r in tw]).mean() / LN2)
    hard = fe.rep_metrics("composer", Tc, tb, cb, ctx, out, abstractions)
    fe.decoded("composer", tb, cb, ctx, out)
    b = np.concatenate(tb)
    P = np.zeros((len(b), comp.P)); np.add.at(P.T, comp.clone_proto.numpy(), b.T)
    occ = P.sum(0); pp = occ[occ > 0] / occ.sum()
    out["prototype_effective_count"] = float(np.exp(-(pp * np.log(pp)).sum())); out["prototype_count"] = int(comp.P)
    out["prototype_within_class_utilisation"] = cp.within_class_utilisation(comp.proto_obs.numpy(), occ)
    out["prototype_cell_info_frac"] = runner.fraction(runner.conditional_mi(P, ctx["pos_test"], ctx["x_test"]), ctx["h_cell"])
    out["composer_within_class_utilisation"] = cp.within_class_utilisation(comp.clone_obs.numpy(), b.sum(0))
    out.update(cp.prototype_statistics(comp))
    out.update({f"composer_{k}": v for k, v in cp.evidence_diagnostics(m, ctx["test"][:3]).items()})
    for name, lesion in LESIONS.items():
        lw = [cp.composer_walk(m, w["x"], w["a"], lesion=lesion) for w in ctx["test"]]
        lb = np.concatenate([r["filtered"] for r in lw])
        out[f"lesion_{name}_delta_nll_bits"] = float(-np.concatenate([r["log_p"] for r in lw]).mean() / LN2) - out["composer_nll_bits"]
        sc = dyn.position_scores(lb @ hard, ctx["pos_test"], ctx["positions"])
        out[f"lesion_{name}_position_localisation"] = sc["position_accuracy"]
        out[f"lesion_{name}_composer_tv_shift"] = float(0.5 * np.abs(lb - b).sum(1).mean())
        out[f"lesion_{name}_cell_info_frac"] = runner.fraction(runner.conditional_mi(lb, ctx["pos_test"], ctx["x_test"]), ctx["h_cell"])
    if not row.get("fixed_experts"):
        for h in HORIZONS:
            idx = dyn.starts(ctx["test"], h)
            acts = np.stack([ctx["test"][i]["a"][t:t + h] for i, t in idx])
            bc = np.stack([tb[i][t] for i, t in idx])
            bs = [np.stack([tw[i]["expert_filtered"][e][t] for i, t in idx]) for e in range(4)]
            true_pos = np.array([ctx["test"][i]["pos"][t + h] for i, t in idx])
            sc = dyn.position_scores(full_stack_open_loop(m, bc, bs, acts) @ hard, true_pos, ctx["positions"])
            out.update({f"open{h}_composer_fullstack_{k}": v for k, v in sc.items()})
    # distributed representation: hard tuples (N, S, E, W, composer argmax states) decoded through calibration counts
    def tuples(ws):
        return [np.stack([r["expert_filtered"][e].argmax(1) for e in range(4)] + [r["filtered"].argmax(1)], 1) for r in ws]
    cal_t = np.concatenate(tuples(cw)); cal_p = np.concatenate(ctx["cpos"])
    table = {}
    for tup, p in zip(map(tuple, cal_t), cal_p):
        table.setdefault(tup, np.zeros(ctx["n_cells"]))[p] += 1
    test_t = np.concatenate(tuples(tw))
    pred = np.array([table[t].argmax() if t in table else -1 for t in map(tuple, test_t)])
    out["distributed_hard_caldecoded_position_accuracy"] = float((pred == ctx["pos_test"]).mean())
    out["distributed_hard_unseen_tuple_frac"] = float((pred < 0).mean())
    in_t = [ss.product_beliefs(r["expert_filtered"]) for r in tw]; in_c = [ss.product_beliefs(r["expert_filtered"]) for r in cw]
    fe.decoded("input_product", in_t, in_c, ctx, out)


# --------------------------------------------------------------------------- driver
def build(seed, ctx, W=None, kw=None, fixed=False):
    return ss.SensoryModel(ctx["vocabulary"], 4, seed, ctx["counts"], kw, fixed_experts=fixed, expert_logits=W)


def evaluate_case(args):
    run, out_root, level, seed, steps, arm, ctx = args
    base = run / f"level={level}" / f"seed={seed}" / f"steps={steps}"
    dest = out_root / f"level={level}" / f"seed={seed}" / f"steps={steps}" / arm
    if (dest / "case.json").exists():
        return json.loads((dest / "case.json").read_text())
    dest.mkdir(parents=True, exist_ok=True)
    try:
        torch.set_num_threads(1)
        started = time.perf_counter()
        out = dict(level=level, seed=seed, steps=steps, arm=arm); abstractions = {}
        if arm in ("pretrain", "oracle"):
            if arm == "pretrain":
                P = np.load(base / "pretrain" / "pretrained.npz"); W = [P[f"{s}_W"] for s in ss.SENSORS]
                out["pretrain"] = json.loads((base / "pretrain" / "row.json").read_text())
                exact = None
            else:
                W = [ss.oracle_logits(T) for T in ctx["oracle"]]; exact = ctx["oracle_coords"]
            m = build(seed, ctx, W)
            out["parameters"] = m.parameter_counts()
            T, tf, cf = first_layer_block(m, ctx, out)
            product_block(m, T, tf, cf, ctx, out, abstractions, exact)
        elif arm.startswith("nll_mono"):
            case = base / arm; row = json.loads((case / "row.json").read_text()); t = np.load(case / "tensors.npz")
            model = dc.DeepCSCG("monolithic", ctx["n_obs"], 4, seed, mono_clones=t["mono_clones"].tolist())
            with torch.no_grad():
                model.output.W.copy_(torch.as_tensor(np.log(t["output"])))
            tf = [dc.filter_walk(model, w["x"], w["a"]) for w in ctx["test"]]; cf = [dc.filter_walk(model, w["x"], w["a"]) for w in ctx["cal"]]
            fe.rep_metrics("mono", t["output"], [r["top_beliefs"] for r in tf], [r["top_beliefs"] for r in cf], ctx, out, abstractions)
            fe.decoded("mono", [r["top_beliefs"] for r in tf], [r["top_beliefs"] for r in cf], ctx, out)
            out["nll_bits"] = float(-np.concatenate([r["log_p"] for r in tf]).mean() / LN2)
            out.update({k: row[k] for k in ("parameters", "train_seconds", "adam_steps", "factor_matched_target")})
            out["mono_clones"] = int(sum(t["mono_clones"].tolist()))
        else:
            case = base / arm; row = json.loads((case / "row.json").read_text()); t = np.load(case / "tensors.npz")
            m = build(seed, ctx, [t[f"{s}_W"] for s in ss.SENSORS], row["composer_kwargs"], row.get("fixed_experts", False))
            m.composer.load_state_dict(torch.load(case / "composer.pt"))
            if row["variant"] in ("pre", "ora"):
                m.set_frozen(True)
            if row["variant"] in ("rnd", "rnd2", "preft"):          # first layer after end-to-end training
                T, tf, cf = first_layer_block(m, ctx, out, prefix="e2e_")
                product_block(m, T, tf, cf, ctx, out, abstractions, None, prefix="e2e_product")
            composer_block(m, case, row, ctx, out, abstractions)
            out["nll_bits"] = out["composer_nll_bits"]
            out.update({k: row.get(k) for k in ("variant", "composer_clones", "prototype_count", "parameters", "trainable_parameters",
                                                 "frozen_parameters", "parameters_transition", "parameters_composer_emission",
                                                 "parameters_composer_transition", "parameters_expert_transition",
                                                 "pretrain_adam_steps", "composer_adam_steps", "train_seconds", "pretrain_seconds",
                                                 "total_seconds", "train_nll_bits", "epochs", "nll_curve", "monitor_curve",
                                                 "final_composer_utilisation", "process_peak_rss_mb")})
            out["training"] = [{k: v for k, v in h.items() if k.startswith(("grad_", "alignment_", "monitor_")) or
                                k in ("epoch", "train_nll_bits", "composer_utilisation")} for h in
                               json.loads((case / "history.json").read_text())]
        out["abstractions"] = {k: v["best"] for k, v in abstractions.items()}
        out["eval_seconds"] = time.perf_counter() - started
        (dest / "case.json").write_text(json.dumps(out, indent=1, allow_nan=True, default=float))
        print(f"done seed={seed} {arm} ({out['eval_seconds']:.0f}s)", flush=True)
        return out
    except Exception as error:
        (dest / "failure.json").write_text(json.dumps(dict(error=repr(error), traceback=traceback.format_exc())))
        print(f"FAILED seed={seed} {arm}: {error!r}", flush=True)
        return None


def context(run, level, manifest, out_root):
    ctx = fe.context(run, level, manifest, out_root)
    ctx["smaps"] = ss.sensor_maps(ctx["vocabulary"])
    ctx["counts"] = ss.sensor_clone_counts(ctx["positions"], ctx["cell_obs"], ctx["smaps"])
    ctx["oracle"], ctx["oracle_coords"] = ss.sensor_oracle_tensors(ctx["T_cell"], ctx["positions"], ctx["cell_obs"], ctx["smaps"])
    ctx["rows"], ctx["cols"] = np.unique(ctx["positions"][:, 0]), np.unique(ctx["positions"][:, 1])
    ctx["coord_idx"] = (np.searchsorted(ctx["rows"], ctx["positions"][:, 0]), np.searchsorted(ctx["cols"], ctx["positions"][:, 1]))
    return ctx


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--steps", nargs="+", type=int)
    p.add_argument("--arms", nargs="+")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    run = args.run.resolve(); out_root = (args.output or run / "eval").resolve(); out_root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((run / "experiment.json").read_text())
    arms = args.arms or ["pretrain", "oracle"] + sx.ALL_ARMS
    tasks = []
    for level in manifest["levels"]:
        ctx = context(run, level, manifest, out_root)
        for seed in args.seeds or manifest["seeds"]:
            for steps in args.steps or manifest["steps"]:
                base = run / f"level={level}" / f"seed={seed}" / f"steps={steps}"
                for arm in arms:
                    need = base / ("pretrain" if arm in ("pretrain", "oracle") else arm) / "row.json"
                    if need.exists():
                        tasks.append((run, out_root, level, seed, steps, arm, ctx))
    tasks.sort(key=lambda t: t[5] in ("pretrain", "oracle"), reverse=True)        # slowest first
    if args.workers == 1:
        res = [evaluate_case(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            res = [f.result() for f in as_completed([ex.submit(evaluate_case, t) for t in tasks])]
    print(f"{sum(r is not None for r in res)}/{len(res)} cases evaluated under {out_root}", flush=True)


if __name__ == "__main__":
    main()
