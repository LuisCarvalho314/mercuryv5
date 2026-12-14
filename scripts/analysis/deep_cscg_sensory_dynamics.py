"""Phase 13 transition-fidelity and convergence analysis (evaluation only: no model is trained here).

Uses the existing checkpoints of the main study (120 epochs), the 480-epoch extension (whose first 120 epochs are
bit-identical to the main runs: same seed, initialisation, data and optimiser), the first-layer diagnostic records
(120 / 240 / 480 / 960 epochs; weights not saved), Phase 12 two-expert evaluations and the historical ground-truth-sized
NLL and JEPA monoliths (re-evaluated here through the same code path).

Every physical transition TV is the established canonical metric (runner.canonical via dyn.cell_metrics: argmax
alignment of model states to cells on the held-out walks, occupancy-weighted action-conditioned TV of the model's own
transition tensor); no-self TV is its no-self-loop variant. Families kept apart:
  explicit   a model's own transition tensor: each expert (against its row / column abstraction), the independent
             Cartesian product (x)_e T_e, the composer's T_c, a monolith's T
  privileged the oracle product conditioned on consistent configurations (N, S agree on the row; E, W on the column):
             uses coordinate maps, evaluation only, never used for inference
  empirical  cell posteriors decoded from beliefs with a calibration-fitted decoder (seed-20000 walks), then the
             action-conditioned cell transitions of consecutive decoded posteriors on the held-out walks; for the full
             stack the decoder is the calibration table P(cell | argmax tuple of N, S, E, W and composer states)

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_sensory_dynamics.py --run results/diagnostics/deep_cscg_sensory_l23_v1 \
    --long480 results/diagnostics/deep_cscg_sensory_long480_l23 --phase12 ../deep-cscg-plan/results/diagnostics --workers 6
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

import deep_cscg_dynamics_eval as dyn  # noqa: E402
import deep_cscg_factor_eval as fe  # noqa: E402
import deep_cscg_sensory_eval as se  # noqa: E402
import run_deep_cscg_experiment as runner  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_abstractions as da  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_composer as cp  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_factor as fc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_sensory as ss  # noqa: E402

LN2 = np.log(2.)
HORIZONS = (1, 2, 4, 8)
SENSORS = ss.SENSORS
COMPOSER_ARMS = ("nll_spre_k23", "nll_spre_k40", "nll_sora_k23", "nll_sora_k40", "nll_srnd_k23", "nll_srnd_k40",
                 "nll_sobs_k23", "nll_sobs_k40")
STEPS_PER_EPOCH = 13          # 10 segments x 500 steps, window 40 -> 13 Adam steps per epoch


# =========================================================================== extra evaluation (cached)
def empirical(q_test, ctx, prefix, out):
    out[f"{prefix}_empirical_tv"], out[f"{prefix}_empirical_nonself_tv"] = se.empirical_tv(q_test, ctx)


def soft_decoded(tb, cb, ctx):
    D = fc.fit_decoder(np.concatenate(cb), np.concatenate(ctx["cpos"]), ctx["n_cells"])
    return [b @ D for b in tb]


def eval_monolith(T, clones, ctx):
    model = dc.DeepCSCG("monolithic", ctx["n_obs"], 4, 0, mono_clones=list(clones))
    with torch.no_grad():
        model.output.W.copy_(torch.as_tensor(np.log(np.clip(T, 1e-300, None))))
    tf = [dc.filter_walk(model, w["x"], w["a"]) for w in ctx["test"]]; cf = [dc.filter_walk(model, w["x"], w["a"]) for w in ctx["cal"]]
    tb = [r["top_beliefs"] for r in tf]; cb = [r["top_beliefs"] for r in cf]
    out, ab = {}, {}
    fe.rep_metrics("mono", T, tb, cb, ctx, out, ab)
    fe.decoded("mono", tb, cb, ctx, out)
    out["nll_bits"] = float(-np.concatenate([r["log_p"] for r in tf]).mean() / LN2)
    empirical(soft_decoded(tb, cb, ctx), ctx, "mono", out)
    out["abstraction"] = ab["mono"]["best"]
    return out


def consistent_operator(T, coords, n_rows, n_cols):
    """Oracle product restricted to consistent configurations (privileged; evaluation only). Returns the 40-state
    operator, the index of each consistent configuration in the 1,600-state product, and its cell."""
    sizes = [t.shape[1] for t in T]
    idx, cells = [], []
    for r in range(n_rows):
        for c in range(n_cols):
            iN, iS = int(np.flatnonzero(coords[0] == r)[0]), int(np.flatnonzero(coords[1] == r)[0])
            iE, iW = int(np.flatnonzero(coords[2] == c)[0]), int(np.flatnonzero(coords[3] == c)[0])
            idx.append(np.ravel_multi_index((iN, iS, iE, iW), sizes)); cells.append((r, c))
    idx = np.asarray(idx)
    TK = ss.kron_tensor_all(T)
    Tc = TK[:, idx][:, :, idx]
    leak = 1 - Tc.sum(-1)
    Tc = Tc / np.maximum(Tc.sum(-1, keepdims=True), 1e-300)
    return Tc, idx, float(leak.max())


def tuple_decoded(tt, ct, ctx):
    """Calibration table P(cell | argmax tuple) applied to held-out tuples (unseen tuples: zero vector)."""
    table = {}
    for tup, p in zip(map(tuple, np.concatenate(ct)), np.concatenate(ctx["cpos"])):
        table.setdefault(tup, np.zeros(ctx["n_cells"]))[p] += 1
    q = [np.stack([table[t] / table[t].sum() if t in table else np.zeros(ctx["n_cells"]) for t in map(tuple, x)]) for x in tt]
    return q, dyn.position_scores(np.concatenate(q), ctx["pos_test"], ctx["positions"])["position_accuracy"]


def eval_product_extra(m, ctx, out, exact):
    T = [e.log_T().exp().detach().numpy() for e in m.experts]
    tf = [m.expert_filter(w["x"], w["a"]) for w in ctx["test"]]; cf = [m.expert_filter(w["x"], w["a"]) for w in ctx["cal"]]
    tb = [ss.product_beliefs(r["expert_beliefs"]) for r in tf]; cb = [ss.product_beliefs(r["expert_beliefs"]) for r in cf]
    empirical(soft_decoded(tb, cb, ctx), ctx, "product_unrestricted", out)
    q, loc = tuple_decoded([np.stack([r["expert_beliefs"][e].argmax(1) for e in range(4)], 1) for r in tf],
                           [np.stack([r["expert_beliefs"][e].argmax(1) for e in range(4)], 1) for r in cf], ctx)
    empirical(q, ctx, "expert_tuple", out); out["expert_tuple_localisation"] = loc
    if exact is not None:
        Tc, idx, leak = consistent_operator(T, exact, len(ctx["rows"]), len(ctx["cols"]))
        out["product_consistent_operator_leak_max"] = leak
        def cond(bs):
            b = bs[:, idx]; z = b.sum(1, keepdims=True)
            return np.divide(b, z, out=np.full_like(b, 1 / b.shape[1]), where=z > 0)
        tbc = [cond(b) for b in tb]; cbc = [cond(b) for b in cb]
        mtr, _ = dyn.cell_metrics(Tc, tbc, [b.argmax(1) for b in tbc], cbc, [b.argmax(1) for b in cbc], ctx["test"], ctx["cal"],
                                  ctx["gt"], ctx["protocol"], ctx["T_cell"], ctx["n_cells"], "product_consistent_explicit_")
        out.update({k: v for k, v in mtr.items() if not isinstance(v, (list, dict))})
        empirical(soft_decoded(tbc, cbc, ctx), ctx, "product_consistent", out)


def eval_composer_extra(m, ctx, out):
    tw = [cp.composer_walk(m, w["x"], w["a"]) for w in ctx["test"]]; cw = [cp.composer_walk(m, w["x"], w["a"]) for w in ctx["cal"]]
    tb = [r["filtered"] for r in tw]; cb = [r["filtered"] for r in cw]
    empirical(soft_decoded(tb, cb, ctx), ctx, "composer", out)
    def tuples(ws, composer=True):
        return [np.stack([r["expert_filtered"][e].argmax(1) for e in range(4)] + ([r["filtered"].argmax(1)] if composer else []), 1) for r in ws]
    q, out["fullstack_localisation"] = tuple_decoded(tuples(tw), tuples(cw), ctx)
    empirical(q, ctx, "fullstack", out)
    q, out["expert_tuple_localisation"] = tuple_decoded(tuples(tw, False), tuples(cw, False), ctx)
    empirical(q, ctx, "expert_tuple", out)
    it = [ss.product_beliefs(r["expert_filtered"]) for r in tw]; ic = [ss.product_beliefs(r["expert_filtered"]) for r in cw]
    empirical(soft_decoded(it, ic, ctx), ctx, "input_product", out)


def expert_trajectory(m, snaps, ctx, product_every):
    """Per snapshot of the expert tensors (random end-to-end arms): each expert's abstract TV / no-self TV against its
    axis abstraction, coordinate information, and the explicit canonical TV / localisation of their product."""
    rows = []
    sub = dict(ctx);
    for rec in snaps:
        with torch.no_grad():
            for e, T in zip(m.experts, rec["expert_T"]):
                e.W.copy_(torch.as_tensor(np.log(np.clip(np.asarray(T), 1e-300, None))))
        tf = [m.expert_filter(w["x"], w["a"]) for w in ctx["test"]]; cf = [m.expert_filter(w["x"], w["a"]) for w in ctx["cal"]]
        o = dict(epoch=rec["epoch"])
        for e, s in enumerate(SENSORS):
            name = se.AXIS_NAME[ss.AXIS[s]]; lab = ctx["labels"][name]
            T = np.asarray(rec["expert_T"][e])
            sc, _ = da.evaluate_against(T, lab, ctx["refs"][name]["uniform"]["P"], [r["expert_beliefs"][e].argmax(1) for r in cf],
                                        ctx["cpos"], ctx["cinc"], [r["expert_beliefs"][e].argmax(1) for r in tf], ctx["tpos"], ctx["tinc"])
            b = np.concatenate([r["expert_beliefs"][e] for r in tf]); lt = lab[ctx["pos_test"]]; sens = ctx["smaps"][e][ctx["x_test"]]
            o[f"{s}_tv"], o[f"{s}_nonself_tv"] = sc["tv"], sc["nonself_tv"]
            o[f"{s}_info_given_sensor"] = runner.fraction(runner.conditional_mi(b, lt, sens), runner.conditional_entropy(lt, sens))
            o[f"{s}_sensor_nll_bits"] = float(-np.concatenate([r["sensor_log_p"][e] for r in tf]).mean() / LN2)
        if rec["epoch"] % product_every == 0 or rec["epoch"] == 1:
            T = [np.asarray(t) for t in rec["expert_T"]]
            tb = [ss.product_beliefs(r["expert_beliefs"]) for r in tf]; cb = [ss.product_beliefs(r["expert_beliefs"]) for r in cf]
            can = runner.canonical(ss.kron_tensor_all(T), [b.argmax(1) for b in tb], ctx["tpos"], ctx["tinc"], ctx["gt"], ctx["protocol"])
            o["product_tv"], o["product_nonself_tv"] = can["action_tv"], can["nonself_tv"]
            o["product_localisation"] = dyn.position_scores(np.concatenate(soft_decoded(tb, cb, ctx)), ctx["pos_test"], ctx["positions"])["position_accuracy"]
        rows.append(o)
    return rows


def task(args):
    kind, src, dest, seed, ctx, extra = args
    if dest.exists():
        return json.loads(dest.read_text())
    try:
        torch.set_num_threads(1)
        t0 = time.perf_counter(); out = dict(kind=kind, seed=seed)
        if kind == "monolith":
            t = np.load(src / "tensors.npz"); clones = t["mono_clones"].tolist() if "mono_clones" in t.files else extra["clones"]
            out.update(eval_monolith(t["output"], clones, ctx))
            row = json.loads((src / "row.json").read_text())
            out.update(parameters=int(row.get("parameters", t["output"].size)), train_seconds=row.get("train_seconds"),
                       adam_steps=row.get("adam_steps"), epochs=row.get("epochs", extra.get("epochs")))
        elif kind == "product":
            if extra["first"] == "pretrain":
                P = np.load(src / "pretrained.npz"); W = [P[f"{s}_W"] for s in SENSORS]; exact = None
            else:
                W = [ss.oracle_logits(T) for T in ctx["oracle"]]; exact = ctx["oracle_coords"]
            eval_product_extra(se.build(seed, ctx, W), ctx, out, exact)
        elif kind == "composer":
            row = json.loads((src / "row.json").read_text()); t = np.load(src / "tensors.npz")
            m = se.build(seed, ctx, [t[f"{s}_W"] for s in SENSORS], row["composer_kwargs"], row.get("fixed_experts", False))
            m.composer.load_state_dict(torch.load(src / "composer.pt"))
            eval_composer_extra(m, ctx, out)
        elif kind == "trajectory":
            row = json.loads((src / "row.json").read_text())
            hist = json.loads((src / "history.json").read_text())
            m = se.build(seed, ctx, None, row["composer_kwargs"])
            out["trajectory"] = expert_trajectory(m, [h for h in hist if "expert_T" in h], ctx, extra["product_every"])
        out["seconds"] = time.perf_counter() - t0
        dest.parent.mkdir(parents=True, exist_ok=True); dest.write_text(json.dumps(out, indent=1, default=float))
        print(f"done {kind} {src.name} seed={seed} ({out['seconds']:.0f}s)", flush=True)
        return out
    except Exception as error:
        print(f"FAILED {kind} {src} seed={seed}: {error!r}\n{traceback.format_exc()}", flush=True)
        return None


# =========================================================================== collection
def load_json(p):
    return json.loads(p.read_text()) if p.exists() else None


def collect(args, seeds):
    run, l4, p12 = args.run.resolve(), args.long480.resolve(), args.phase12.resolve()
    E, X = {}, {}
    for s in seeds:
        b = f"level=23/seed={s}/steps=5000"
        for arm in ["pretrain", "oracle", "nll_mono_prod", "nll_mono_k23", "nll_mono_k40", "nll_srnd2_k23", "nll_srnd2_k40", *COMPOSER_ARMS]:
            E[(arm, 120, s)] = load_json(run / "eval" / b / arm / "case.json")
            X[(arm, 120, s)] = load_json(run / "dynamics" / b / f"{arm}.json")
        for arm in COMPOSER_ARMS:
            E[(arm, 480, s)] = load_json(l4 / "eval" / b / arm / "case.json")
            X[(arm, 480, s)] = load_json(l4 / "dynamics" / b / f"{arm}.json")
        for arm in ("hist_mono_gt", "hist_jepa_mono"):
            X[(arm, 120, s)] = load_json(run / "dynamics" / b / f"{arm}.json")
        for arm in ("pretrain", "oracle"):
            E[(f"two_{arm}", 120, s)] = load_json(p12 / "deep_cscg_underalloc_l23_v1" / "eval" / b / arm / "case.json")
        for arm in ("nll_srnd_k23", "nll_srnd_k40"):
            X[(f"traj_{arm}", 480, s)] = load_json(l4 / "dynamics" / b / f"traj_{arm}.json")
    D = load_json(run / "eval" / "pretrain_diagnostic.json") or []
    pre_rows = {s: load_json(run / f"level=23/seed={s}/steps=5000/pretrain/row.json") for s in seeds}
    two_pre = {s: load_json(p12 / "deep_cscg_factor_l23_v1" / f"level=23/seed={s}/steps=5000/pretrain/row.json") for s in seeds}
    bench = load_json(run / "benchmark.json") or []
    return E, X, D, pre_rows, two_pre, bench


# =========================================================================== report
def fmt(v, p=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return f"{v:,}"
    return f"{v:.{p}f}" if isinstance(v, (float, np.floating)) else str(v)


def ms(vals, p=3):
    """'mean (s0 / s1 / s2)'."""
    v = [x for x in vals if x is not None]
    if not v:
        return "–"
    return f"{np.mean(v):.{p}f} ({' / '.join(fmt(x, p) for x in vals)})"


def mean(vals):
    v = [x for x in vals if x is not None]
    return float(np.mean(v)) if v else None


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]


def pareto(points):
    """Non-dominated set (lower x, lower y)."""
    out = []
    for i, (n, x, y) in enumerate(points):
        if not any((x2 <= x and y2 <= y and (x2 < x or y2 < y)) for j, (_, x2, y2) in enumerate(points) if j != i):
            out.append(n)
    return out


def report(args, seeds):
    run = args.run.resolve(); out_dir = run / "report_N5000"; out_dir.mkdir(parents=True, exist_ok=True)
    E, X, D, pre_rows, two_pre, bench = collect(args, seeds)
    B = {b["config"]: b for b in bench}

    def ge(arm, ep, key):
        return [(E.get((arm, ep, s)) or {}).get(key) for s in seeds]

    def gx(arm, ep, key):
        return [(X.get((arm, ep, s)) or {}).get(key) for s in seeds]

    L = ["# Phase 13: transition fidelity and convergence", "",
         "Evaluation only: no model was trained for this analysis. Level 23, N = 5000, seeds 0–2. Values: mean (seed 0 / 1 / 2).",
         "Physical TV is the established canonical metric (argmax alignment to cells on the held-out walks, occupancy-weighted "
         "action-conditioned TV of the model's own transition tensor); no-self TV its no-self-loop variant. Localisation: "
         "calibration-fitted soft decoder (seed-20000 walks) applied to held-out walks. 8-step accuracy: open-loop position "
         "accuracy through the model's own operator and the calibration hard map (composers: full stack, experts propagated "
         "by their own T; observation-only composers: composer only).", "",
         "The 120-epoch composer runs are bit-identical to epoch 120 of the 480-epoch runs (same seed, initialisation, data "
         "and optimiser; verified on the training NLL record), so 120 and 480 are two checkpoints of one trajectory.", ""]

    # ------------------------------------------------------------------ 1. joint comparison
    rows, F = [], []      # F: frontier records

    def add(name, params, epochs, nll, tv, ns, loc, o8, steps=None, secs=None, family=""):
        rows.append([name, fmt(params), epochs, ms(nll, 4), ms(tv), ms(ns), ms(loc), ms(o8)])
        F.append(dict(name=name, family=family, params=params, epochs=epochs, nll=mean(nll), tv=mean(tv), ns=mean(ns),
                      loc=mean(loc), o8=mean(o8), steps=steps, secs=secs))

    two_pre_steps = 2 * 1560; two_pre_secs = mean([(r or {}).get("row_train_seconds", 0) + (r or {}).get("col_train_seconds", 0) for r in two_pre.values()])
    add("Two-expert oracle product", 356, "–", ge("two_oracle", 120, "joint_nll_bits"), ge("two_oracle", 120, "joint_analytical_canonical_action_tv"),
        ge("two_oracle", 120, "joint_analytical_canonical_nonself_tv"), ge("two_oracle", 120, "joint_caldecoded_position_accuracy"),
        ge("two_oracle", 120, "open8_joint_position_accuracy"), 0, 0, "2-expert product")
    add("Two-expert pretrained product", 356, "120 (pretraining)", ge("two_pretrain", 120, "joint_nll_bits"),
        ge("two_pretrain", 120, "joint_analytical_canonical_action_tv"), ge("two_pretrain", 120, "joint_analytical_canonical_nonself_tv"),
        ge("two_pretrain", 120, "joint_caldecoded_position_accuracy"), ge("two_pretrain", 120, "open8_joint_position_accuracy"),
        two_pre_steps, two_pre_secs, "2-expert product")
    pre_steps = 4 * 1560
    pre_secs = (B.get("expert pretraining (one sensor)", {}).get("seconds_per_window") or 0) * pre_steps
    for arm, nm, key, steps, secs in (("oracle", "Four-expert oracle product (C)", "product_unrestricted_nll_bits", 0, 0),
                                      ("pretrain", "Four-expert pretrained product (A)", "product_unrestricted_nll_bits", pre_steps, pre_secs),
                                      ("pretrain", "Four-expert compatible product (B)", "product_compatible_nll_bits", pre_steps, pre_secs)):
        add(nm, 712, "–" if arm == "oracle" else "120 (pretraining)", ge(arm, 120, key), ge(arm, 120, "product_explicit_canonical_action_tv"),
            ge(arm, 120, "product_explicit_canonical_nonself_tv"), ge(arm, 120, "product_caldecoded_position_accuracy"),
            ge(arm, 120, "open8_product_position_accuracy"), steps, secs, "4-expert product")
    add("Four-expert oracle product, compatible (D)", 712, "–", ge("oracle", 120, "product_compatible_nll_bits"),
        ge("oracle", 120, "product_explicit_canonical_action_tv"), ge("oracle", 120, "product_explicit_canonical_nonself_tv"),
        ge("oracle", 120, "product_caldecoded_position_accuracy"), ge("oracle", 120, "open8_product_position_accuracy"), 0, 0, "4-expert product")
    labels = dict(nll_sora="Oracle composer", nll_spre="Pretrained composer", nll_srnd="Random E2E", nll_sobs="Observation-only composer")
    for arm in COMPOSER_ARMS:
        base, K = arm.rsplit("_k", 1)
        for ep in (120, 480):
            o8 = ge(arm, ep, "open8_composer_fullstack_position_accuracy")
            if all(v is None for v in o8):
                o8 = ge(arm, ep, "open8_composer_position_accuracy")
            cfg = {"nll_sora": "frozen", "nll_spre": "frozen", "nll_srnd": "random E2E", "nll_sobs": "observation-only"}[base]
            spw = (B.get(f"composer {cfg} K={K}", {}).get("seconds_per_window") or 0)
            steps = ep * STEPS_PER_EPOCH + (pre_steps if base == "nll_spre" else 0)
            secs = spw * ep * STEPS_PER_EPOCH + (pre_secs if base == "nll_spre" else 0)
            add(f"{labels[base]} K={K}", mean(ge(arm, ep, "parameters")) and int(mean(ge(arm, ep, "parameters"))), ep,
                ge(arm, ep, "composer_nll_bits"), ge(arm, ep, "composer_analytical_canonical_action_tv"),
                ge(arm, ep, "composer_analytical_canonical_nonself_tv"), ge(arm, ep, "composer_caldecoded_position_accuracy"), o8,
                steps, secs, f"{labels[base]}")
    for arm, K in (("nll_srnd2_k23", 23), ("nll_srnd2_k40", 40)):
        spw = B.get(f"composer random E2E K={K}", {}).get("seconds_per_window") or 0
        add(f"Random E2E K={K} (2× epochs control)", int(mean(ge(arm, 120, "parameters"))), 240, ge(arm, 120, "composer_nll_bits"),
            ge(arm, 120, "composer_analytical_canonical_action_tv"), ge(arm, 120, "composer_analytical_canonical_nonself_tv"),
            ge(arm, 120, "composer_caldecoded_position_accuracy"), ge(arm, 120, "open8_composer_fullstack_position_accuracy"),
            240 * STEPS_PER_EPOCH, spw * 240 * STEPS_PER_EPOCH, "Random E2E")
    for arm, nm in (("hist_mono_gt", "GT-sized NLL monolith (40 clones)"), ("hist_jepa_mono", "GT-sized JEPA monolith (40 clones)")):
        add(nm, 6400, 120, gx(arm, 120, "nll_bits"), gx(arm, 120, "mono_analytical_canonical_action_tv"),
            gx(arm, 120, "mono_analytical_canonical_nonself_tv"), gx(arm, 120, "mono_caldecoded_position_accuracy"),
            gx(arm, 120, "open8_mono_position_accuracy"), 1560, mean(gx(arm, 120, "train_seconds")), "monolith")
    for arm, nm, cfg in (("nll_mono_prod", "Monolith matched to the product (13 clones)", "mono nll_mono_prod"),
                         ("nll_mono_k23", "Monolith matched to the K=23 stack (28 clones)", "mono nll_mono_k23"),
                         ("nll_mono_k40", "Monolith matched to the K=40 stack (43 clones)", "mono nll_mono_k40")):
        add(nm, int(mean(ge(arm, 120, "parameters"))), 120, ge(arm, 120, "nll_bits"), ge(arm, 120, "mono_analytical_canonical_action_tv"),
            ge(arm, 120, "mono_analytical_canonical_nonself_tv"), ge(arm, 120, "mono_caldecoded_position_accuracy"),
            ge(arm, 120, "open8_mono_position_accuracy"), 1560, (B.get(cfg, {}).get("seconds_per_window") or 0) * 1560, "monolith")
    L += ["## 1. Joint model comparison", "",
          "Composer rows: TV / no-self TV of the composer's own transition matrix; localisation of the composer's filtered "
          "belief. Products: the explicit Cartesian-product operator. Pretrained composers count their pretraining in steps "
          "and time (frontier plots), not in the epoch column.", ""]
    L += table(["model", "parameters", "epochs", "NLL", "physical TV", "no-self TV", "localisation", "8-step accuracy"], rows)

    # ------------------------------------------------------------------ 2. individual experts
    L += ["## 2. Individual expert transition fidelity", "",
          "TV / no-self TV against the expert's axis abstraction (rows for N/S, columns for E/W; canonical alignment on "
          "calibration walks). Info: fraction of H(coordinate | own sensor) in the filtered belief. 120 epochs = the study's "
          "checkpoints; 240 / 480 / 960 = the first-layer diagnostic (same seeds, data and initialisation; more epochs only). "
          "Oracle for reference.", ""]
    diag = {(r["seed"], r["epochs"]): r for r in D if r["kind"] == "opt"}
    for s_name in SENSORS:
        rows = []
        for ep in (120, 240, 480, 960):
            rr = [diag.get((s, ep), {}) for s in seeds]
            rows.append([ep] + [ms([r.get(f"{s_name}_{k}") for r in rr], p) for k, p in
                                (("sensor_nll_bits", 4), ("tv", 3), ("nonself_tv", 3), ("purity", 3), ("concentration", 3),
                                 ("info_given_sensor", 3))] + [" / ".join(str(r.get(f"{s_name}_best")) for r in rr)])
        oo = [E.get(("oracle", 120, s)) or {} for s in seeds]
        rows.append(["oracle"] + [fmt(mean([o.get(f"{s_name}_{k}") for o in oo]), p) for k, p in
                                  (("sensor_nll_bits", 4), ("tv", 3), ("nonself_tv", 3), ("purity", 3), ("concentration", 3),
                                   ("info_given_sensor", 3))] + [str(oo[0].get(f"{s_name}_best"))])
        L += [f"### {s_name}", ""] + table(["epochs", "sensor NLL", "abstract TV", "no-self TV", "purity", "concentration",
                                              "coord info given sensor", "identified"], rows)
    # optimisation vs experience, and NLL-vs-TV decoupling
    chg = []
    for s in seeds:
        for s_name in SENSORS:
            a, b = diag.get((s, 120), {}), diag.get((s, 960), {})
            if a and b:
                chg.append((s, s_name, a[f"{s_name}_sensor_nll_bits"], b[f"{s_name}_sensor_nll_bits"], a[f"{s_name}_tv"], b[f"{s_name}_tv"]))
    rows = [[s, n, fmt(n0, 4), fmt(n1, 4), fmt(n1 - n0, 4), fmt(t0), fmt(t1), fmt(t1 - t0)] for s, n, n0, n1, t0, t1 in chg]
    L += ["Change from 120 to 960 pretraining epochs (per expert):", ""] + table(
        ["seed", "expert", "NLL 120", "NLL 960", "Δ NLL", "TV 120", "TV 960", "Δ TV"], rows)
    rows = [[f"{r['seed']} {r['kind']} N={r['steps']} ep={r['epochs']}", fmt(r["product_unrestricted_nll_bits"], 4)] for r in D]
    L += ["Product NLL of the diagnostic first layers (explicit product TV not available: the diagnostic did not save "
          "weights, and recovering them would require retraining):", ""] + table(["setting", "4-expert product NLL"], rows)

    # ------------------------------------------------------------------ 3. distributed vs composer dynamics
    L += ["## 3. Distributed versus composer dynamics", "",
          "Explicit = a model's own transition tensor. Empirical = calibration-decoded cell posteriors, transitions of "
          "consecutive decoded posteriors on held-out walks (no model operator). Privileged = conditioned on consistent "
          "configurations with coordinate maps (evaluation only).", ""]
    rows = []
    for arm, nm in (("oracle", "oracle first layer"), ("pretrain", "pretrained first layer")):
        rows.append([nm, "experts (mean of N/S/E/W abstract TV)",
                     ms([mean([(E.get((arm, 120, s)) or {}).get(f"{x}_tv") for x in SENSORS]) for s in seeds]), "explicit (abstract)"])
        rows.append([nm, "independent product, explicit", ms(ge(arm, 120, "product_explicit_canonical_action_tv")) + " / no-self " +
                     ms(ge(arm, 120, "product_explicit_canonical_nonself_tv")), "explicit"])
        rows.append([nm, "expert argmax tuple, empirical (calibration table)", ms(gx(arm, 120, "expert_tuple_empirical_tv")) +
                     " / no-self " + ms(gx(arm, 120, "expert_tuple_empirical_nonself_tv")) + f"; localisation {ms(gx(arm, 120, 'expert_tuple_localisation'))}", "empirical"])
        rows.append([nm, "independent product, empirical decoded", ms(gx(arm, 120, "product_unrestricted_empirical_tv")) + " / no-self " +
                     ms(gx(arm, 120, "product_unrestricted_empirical_nonself_tv")), "empirical"])
        if arm == "oracle":
            rows.append([nm, "consistency-conditioned product, explicit", ms(gx(arm, 120, "product_consistent_explicit_canonical_action_tv")) +
                         " / no-self " + ms(gx(arm, 120, "product_consistent_explicit_canonical_nonself_tv")), "privileged"])
            rows.append([nm, "consistency-conditioned product, empirical", ms(gx(arm, 120, "product_consistent_empirical_tv")) +
                         " / no-self " + ms(gx(arm, 120, "product_consistent_empirical_nonself_tv")), "privileged"])
    for arm, nm in (("hist_mono_gt", "GT-sized NLL monolith"), ("hist_jepa_mono", "GT-sized JEPA monolith"),
                    ("nll_mono_k40", "monolith matched to K=40 stack")):
        src = gx if arm.startswith("hist") else (lambda a, e, k: gx(a, e, k))
        rows.append([nm, "own T, explicit", ms(src(arm, 120, "mono_analytical_canonical_action_tv")), "explicit"])
        rows.append([nm, "decoded beliefs, empirical", ms(src(arm, 120, "mono_empirical_tv")) + " / no-self " +
                     ms(src(arm, 120, "mono_empirical_nonself_tv")), "empirical"])
    L += table(["first layer", "representation", "physical TV / no-self TV", "family"], rows)
    rows = []
    for arm in COMPOSER_ARMS:
        for ep in (120, 480):
            rows.append([arm, ep, ms(ge(arm, ep, "composer_analytical_canonical_action_tv")),
                         ms(ge(arm, ep, "composer_analytical_canonical_nonself_tv")),
                         ms(gx(arm, ep, "composer_empirical_tv")), ms(gx(arm, ep, "input_product_empirical_tv")),
                         ms(gx(arm, ep, "fullstack_empirical_tv")), ms(gx(arm, ep, "expert_tuple_empirical_tv")),
                         ms(gx(arm, ep, "fullstack_localisation")), ms(gx(arm, ep, "expert_tuple_localisation"))])
    L += ["Composer arms:", ""] + table(["arm", "epochs", "composer explicit TV", "composer explicit no-self TV",
                                         "composer empirical TV", "input product empirical TV", "full-stack tuple empirical TV",
                                         "experts-only tuple empirical TV", "full-stack tuple localisation",
                                         "experts-only tuple localisation"], rows)

    # ------------------------------------------------------------------ 4. convergence
    L += ["## 4. Convergence", "", "Resolution available: training NLL every epoch; held-out monitor NLL (2 walks × 120 steps) "
          "every 10 epochs; expert tensors every 10 epochs (only the random E2E experts change); composer tensors at epochs "
          "120 and 480 only (no composer snapshots were saved); pretraining: sensor NLL every epoch to 120, expert metrics "
          "at 120 / 240 / 480 / 960 (diagnostic).", ""]
    rows = []
    for arm in COMPOSER_ARMS:
        d = lambda k: [(b - a) if a is not None and b is not None else None for a, b in zip(ge(arm, 120, k), ge(arm, 480, k))]  # noqa: E731
        o8k = "open8_composer_fullstack_position_accuracy" if "sobs" not in arm else "open8_composer_position_accuracy"
        rows.append([arm, ms(d("composer_nll_bits"), 4), ms(d("composer_analytical_canonical_action_tv")),
                     ms(d("composer_analytical_canonical_nonself_tv")), ms(d("composer_caldecoded_position_accuracy")),
                     ms([(b - a) if a is not None and b is not None else None for a, b in zip(gx(arm, 120, "fullstack_empirical_tv"), gx(arm, 480, "fullstack_empirical_tv"))]),
                     ms(d(o8k)), ms(d("prototype_effective_count"), 2), ms(d("composer_cell_info_frac"))])
    L += ["Change from epoch 120 to 480 (480 − 120; NLL and TV: negative = better):", ""] + table(
        ["arm", "Δ NLL", "Δ composer TV", "Δ no-self TV", "Δ localisation", "Δ full-stack empirical TV", "Δ 8-step acc",
         "Δ effective prototypes", "Δ composer cell info"], rows)
    rows = []
    for arm in COMPOSER_ARMS:
        for h in HORIZONS:
            k = f"open{h}_composer_fullstack_position_accuracy" if "sobs" not in arm else f"open{h}_composer_position_accuracy"
            rows.append([arm, h, ms(ge(arm, 120, k)), ms(ge(arm, 480, k))])
    L += ["Open-loop position accuracy:", ""] + table(["arm", "h", "120 epochs", "480 epochs"], rows)
    rows = []
    for arm in COMPOSER_ARMS[:6]:
        for les in ("north_south", "east_west", "all"):
            k = f"lesion_{les}_delta_nll_bits"
            rows.append([arm, les.replace("_", "+"), ms(ge(arm, 120, k), 4), ms(ge(arm, 480, k), 4)])
    L += ["Expert lesions (ΔNLL when the listed experts' beliefs are replaced by uniform; larger = more reliance):", ""] + table(
        ["arm", "lesion", "120 epochs", "480 epochs"], rows)
    rows = []
    for arm in COMPOSER_ARMS:
        sl = []
        for s in seeds:
            h = load_json(args.long480.resolve() / f"level=23/seed={s}/steps=5000/{arm}/history.json") or []
            mon = {r["epoch"]: r["monitor_heldout_nll_bits"] for r in h if "monitor_heldout_nll_bits" in r}
            tr = {r["epoch"]: r["train_nll_bits"] for r in h}
            sl.append((tr.get(120, np.nan) - tr.get(220, np.nan), tr.get(380, np.nan) - tr.get(480, np.nan),
                       mon.get(120, np.nan) - mon.get(220, np.nan), mon.get(380, np.nan) - mon.get(480, np.nan)))
        rows.append([arm] + [ms([x[i] for x in sl], 4) for i in range(4)])
    L += ["NLL decrease per 100 epochs, early (120→220) vs final (380→480) window (positive = still decreasing):", ""] + table(
        ["arm", "train 120→220", "train 380→480", "held-out monitor 120→220", "held-out monitor 380→480"], rows)
    rows = []
    for arm in ("nll_srnd_k23", "nll_srnd_k40"):
        for s in seeds:
            tr = (X.get((f"traj_{arm}", 480, s)) or {}).get("trajectory") or []
            pick = {r["epoch"]: r for r in tr}
            for ep in (1, 120, 240, 480):
                r = pick.get(ep, {})
                rows.append([arm, s, ep] + [fmt(r.get(f"{x}_tv")) for x in SENSORS] + [fmt(r.get("product_tv")), fmt(r.get("product_localisation"))])
    L += ["Random end-to-end experts during composer training (480-epoch runs):", ""] + table(
        ["arm", "seed", "epoch", "N TV", "S TV", "E TV", "W TV", "product TV", "product localisation"], rows)
    convergence_plots(E, X, D, pre_rows, seeds, out_dir, args)

    # ------------------------------------------------------------------ 5. frontier
    L += ["## 5. Parameter-efficiency frontier", "", "Plots: `frontier_dyn_*.png`. Pareto sets (non-dominated, lower is better "
          "on both axes; means over seeds):", ""]
    pts = [f for f in F if f["tv"] is not None and f["nll"] is not None]
    groups = (("all models", lambda f: True),
              ("learned models only (no oracle first layer)", lambda f: "oracle" not in f["name"].lower()),
              ("Phase 13 learned models and monoliths (no oracle, no two-expert reference)",
               lambda f: "oracle" not in f["name"].lower() and "two-expert" not in f["name"].lower()))
    for gname, gsel in groups:
      L += ["", f"*{gname}*", ""]
      for title, xk, yk in (("NLL vs parameters", "params", "nll"), ("physical TV vs parameters", "params", "tv"),
                          ("no-self TV vs parameters", "params", "ns"), ("NLL vs physical TV", "tv", "nll"),
                          ("physical TV vs optimisation steps", "steps", "tv"), ("physical TV vs training time", "secs", "tv")):
        cand = [(f"{f['name']} ({f['epochs']})", f[xk], f[yk]) for f in pts if f[xk] is not None and f[yk] is not None
                and gsel(f) and not (xk in ("steps", "secs") and "oracle" in f["name"].lower())]
        L += [f"- **{title}:** " + "; ".join(pareto(cand))]
    L += ["", "Oracle models are excluded from the steps/time frontiers (their first layer is constructed, not learned). "
          "Training time: benchmark seconds per window × Adam steps (single thread); historical monoliths and the two-expert "
          "pretraining use their recorded wall-clock time.", ""]
    frontier_plots(F, out_dir)
    (out_dir / "dynamics.md").write_text("\n".join(L))
    (out_dir / "dynamics_frontier.json").write_text(json.dumps(F, indent=1, default=float))
    print(f"wrote {out_dir / 'dynamics.md'}")


def frontier_plots(F, out_dir):
    fams = sorted({f["family"] for f in F})
    colours = {fam: plt.cm.tab10(i % 10) for i, fam in enumerate(fams)}
    for fname, xk, yk, xl, yl, logx in (("nll_params", "params", "nll", "total parameters", "NLL (bits)", True),
                                        ("tv_params", "params", "tv", "total parameters", "physical TV", True),
                                        ("nonself_params", "params", "ns", "total parameters", "no-self TV", True),
                                        ("tv_steps", "steps", "tv", "optimisation steps (Adam)", "physical TV", True),
                                        ("tv_time", "secs", "tv", "training time (s)", "physical TV", True),
                                        ("nll_tv", "tv", "nll", "physical TV", "NLL (bits)", False)):
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        for fam in fams:
            pts = [f for f in F if f["family"] == fam and f[xk] is not None and f[yk] is not None and (not logx or f[xk] > 0)]
            if not pts:
                continue
            ax.scatter([f[xk] for f in pts], [f[yk] for f in pts], color=colours[fam], label=fam, s=26,
                       marker="s" if "product" in fam else "o")
            for f in pts:
                if f["epochs"] == 480:
                    ax.annotate("480", (f[xk], f[yk]), fontsize=6, xytext=(3, 2), textcoords="offset points")
            for nm in sorted({f["name"] for f in pts}):
                seq = sorted([f for f in pts if f["name"] == nm and isinstance(f["epochs"], int)], key=lambda f: f["epochs"])
                if len(seq) > 1:
                    ax.plot([f[xk] for f in seq], [f[yk] for f in seq], color=colours[fam], lw=.8, alpha=.6)
        if logx:
            ax.set_xscale("log")
        if yk == "nll":
            ax.set_yscale("log")
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid(alpha=.3); ax.legend(fontsize=6, loc="best")
        fig.tight_layout(); fig.savefig(out_dir / f"frontier_dyn_{fname}.png", dpi=140); plt.close(fig)


def convergence_plots(E, X, D, pre_rows, seeds, out_dir, args):
    l4 = args.long480.resolve()
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5)); axes = axes.ravel()
    colours = {a: plt.cm.tab10(i) for i, a in enumerate(COMPOSER_ARMS)}
    for arm in COMPOSER_ARMS:
        for s in seeds:
            h = load_json(l4 / f"level=23/seed={s}/steps=5000/{arm}/history.json") or []
            if h:
                axes[0].plot([r["epoch"] for r in h], [r["train_nll_bits"] for r in h], color=colours[arm], lw=.7, label=arm if s == seeds[0] else None)
                mon = [(r["epoch"], r["monitor_heldout_nll_bits"]) for r in h if "monitor_heldout_nll_bits" in r]
                axes[1].plot(*zip(*mon), color=colours[arm], lw=.7)
        for ax, key in ((axes[2], "composer_analytical_canonical_action_tv"), (axes[3], "composer_analytical_canonical_nonself_tv"),
                        (axes[5], "composer_caldecoded_position_accuracy")):
            for s in seeds:
                v = [(E.get((arm, ep, s)) or {}).get(key) for ep in (120, 480)]
                if None not in v:
                    ax.plot([120, 480], v, "o-", color=colours[arm], lw=.8, ms=3)
        o8k = "open{h}_composer_fullstack_position_accuracy" if "sobs" not in arm else "open{h}_composer_position_accuracy"
        for h_, ls in zip(HORIZONS, (":", "-.", "--", "-")):
            v = [mean([(E.get((arm, ep, s)) or {}).get(o8k.format(h=h_)) for s in seeds]) for ep in (120, 480)]
            if None not in v:
                axes[6].plot([120, 480], v, ls, color=colours[arm], lw=.8)
    for arm, ls in (("nll_srnd_k23", "-"), ("nll_srnd_k40", "--")):
        for s in seeds:
            tr = (X.get((f"traj_{arm}", 480, s)) or {}).get("trajectory") or []
            for i, x in enumerate(SENSORS):
                axes[4].plot([r["epoch"] for r in tr], [r[f"{x}_tv"] for r in tr], ls, color=plt.cm.Set1(i), lw=.6,
                             label=f"{x} (random E2E)" if s == seeds[0] and arm == "nll_srnd_k23" else None)
    for s in seeds:
        rr = sorted([r for r in D if r["seed"] == s and r["kind"] == "opt"], key=lambda r: r["epochs"])
        for i, x in enumerate(SENSORS):
            axes[4].plot([r["epochs"] for r in rr], [r[f"{x}_tv"] for r in rr], "o-", color=plt.cm.Set1(i), lw=1.4, ms=3,
                         label=f"{x} (pretraining)" if s == seeds[0] else None)
    for s in seeds:
        r = pre_rows.get(s) or {}
        for i, x in enumerate(SENSORS):
            c = r.get(f"{x}_nll_curve")
            if c:
                axes[7].plot(range(1, len(c) + 1), c, color=plt.cm.Set1(i), lw=.7, label=x if s == seeds[0] else None)
    titles = ["composer training NLL", "held-out monitor NLL", "composer physical TV (120, 480)", "composer no-self TV (120, 480)",
              "expert abstraction TV", "composer localisation (120, 480)", "open-loop accuracy h=1,2,4,8 (mean)", "pretraining sensor NLL"]
    for ax, t in zip(axes, titles):
        ax.set_title(t, fontsize=9); ax.set_xlabel("epoch", fontsize=8); ax.grid(alpha=.3)
    axes[0].set_yscale("log"); axes[1].set_yscale("log"); axes[7].set_yscale("log")
    axes[0].legend(fontsize=6); axes[4].legend(fontsize=5, ncol=2); axes[7].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out_dir / "convergence_dynamics.png", dpi=130); plt.close(fig)


# =========================================================================== main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True); p.add_argument("--long480", type=Path, required=True)
    p.add_argument("--phase12", type=Path, required=True); p.add_argument("--workers", type=int, default=6)
    p.add_argument("--product-every", type=int, default=40); p.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    run, l4, p12 = args.run.resolve(), args.long480.resolve(), args.phase12.resolve()
    manifest = json.loads((run / "experiment.json").read_text()); seeds = manifest["seeds"]
    if not args.report_only:
        ctx = se.context(run, 23, manifest, run / "eval")
        tasks = []
        for s in seeds:
            b = f"level=23/seed={s}/steps=5000"
            for arm in ("pretrain", "oracle"):
                tasks.append(("product", run / b / "pretrain", run / "dynamics" / b / f"{arm}.json", s, ctx, dict(first=arm)))
            for arm in ("nll_mono_prod", "nll_mono_k23", "nll_mono_k40"):
                tasks.append(("monolith", run / b / arm, run / "dynamics" / b / f"{arm}.json", s, ctx, {}))
            tasks.append(("monolith", p12 / "deep_cscg_l23_v1" / b / "mono_gt", run / "dynamics" / b / "hist_mono_gt.json", s, ctx,
                          dict(clones=ctx["capacity"]["gt_clones"], epochs=120)))
            tasks.append(("monolith", p12 / "deep_cscg_jepa_l23_v1" / b / "jepa_mono", run / "dynamics" / b / "hist_jepa_mono.json", s, ctx,
                          dict(clones=ctx["capacity"]["gt_clones"], epochs=120)))
            for arm in COMPOSER_ARMS + ("nll_srnd2_k23", "nll_srnd2_k40"):
                tasks.append(("composer", run / b / arm, run / "dynamics" / b / f"{arm}.json", s, ctx, {}))
            for arm in COMPOSER_ARMS:
                tasks.append(("composer", l4 / b / arm, l4 / "dynamics" / b / f"{arm}.json", s, ctx, {}))
            for arm in ("nll_srnd_k23", "nll_srnd_k40"):
                tasks.append(("trajectory", l4 / b / arm, l4 / "dynamics" / b / f"traj_{arm}.json", s, ctx,
                              dict(product_every=args.product_every)))
        tasks.sort(key=lambda t: t[0] != "trajectory")
        with ProcessPoolExecutor(args.workers) as ex:
            res = [f.result() for f in as_completed([ex.submit(task, t) for t in tasks])]
        print(f"{sum(r is not None for r in res)}/{len(res)} evaluation tasks done", flush=True)
    report(args, seeds)


if __name__ == "__main__":
    main()
