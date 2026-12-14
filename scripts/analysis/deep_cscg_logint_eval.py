"""Evaluate multiplicative log-space composition (jepa_logint_*, jepa_temp_*) against the product JEPA baselines.

Per case, on the established test walks (seed 10000) and calibration walks (seed 20000):
  expert1, expert2        each expert's own analytical tensor (canonical metrics, 17-abstraction identification)
  joint_cond              T1 (x) T2 conditioned on observation compatibility, beliefs b1 (x) b2   (independent operator)
  coupled                 F_{lambda,tau}(b1, b2) on compatible pairs; no fixed Markov operator exists for it, so its
                          transition metrics use the soft empirical tensor of the coupled beliefs (calibration walks)
  native open loop        experts propagated separately through T_k, composed with F at the horizon
  interaction statistics  on the student one-step predictions F(p1, p2): MI, within-observation MI, marginal
                          distortion, entropies (expert / joint / coupled marginal / teacher - student / within x)
  lesions                 expert k beliefs and predictions -> observation-compatible within-class uniform
  coupling                within-observation contextual dependence of the arm's own loss on test transitions
  trajectory              expert snapshots recorded during training: identification and joint TV

Baselines A (jepa_unrestricted) and B (jepa_compatible) are read from --baseline-run; their coupled
representation is the lambda = 0 product.

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_logint_eval.py --run results/diagnostics/deep_cscg_logint_l23_v1 \
    --baseline-run results/diagnostics/deep_cscg_jepa_l23_v1 --seeds 0 1 2 --workers 8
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
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_composition as cc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_dynamics as dd  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_jepa as dj  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_logint as li  # noqa: E402
from mercury_runs.algorithms.cscg.torch_gradient import NEG_INF  # noqa: E402

LN2 = np.log(2.)
HORIZONS = (1, 2, 4, 8)
BASELINES = ("jepa_unrestricted", "jepa_compatible")
STAT_KEYS = ("joint_entropy", "coupled_marginal_entropy_1", "coupled_marginal_entropy_2", "mutual_information",
             "max_joint_probability", "expert_entropy_1", "expert_entropy_2", "marginal_distortion_1",
             "marginal_distortion_2", "within_observation_mutual_information", "within_observation_conditional_entropy")


def lt(p):
    return torch.log(torch.as_tensor(np.asarray(p, dtype=np.float64))).clamp_min(NEG_INF)


def model_from(case, capacity, n_obs, seed):
    t = np.load(case / "tensors.npz")
    return dyn.build_model("readout_product", t, capacity, n_obs, seed), t


def walk_data(model, walks, lam, tau, pairs, lesion=()):
    """Expert filtered beliefs / predictions, coupled filtered beliefs on compatible pairs and coupled predictions."""
    out = []
    Ts = [e.log_T().exp().detach().numpy() for e in model.experts]
    obs = [e.clone_obs for e in model.experts]
    for w in walks:
        f = dc.filter_walk(model, w["x"], w["a"])
        b = [f["expert_beliefs"][k] for k in range(2)]
        p = [np.einsum("tk,tkl->tl", b[k][:-1], Ts[k][w["a"]]) for k in range(2)]
        for k in lesion:
            b[k] = cc._within_class_uniform(torch.as_tensor(b[k]), obs[k]).numpy()
            p[k] = cc._within_class_uniform(torch.as_tensor(p[k]), obs[k]).numpy()
        with torch.no_grad():
            fq = li.log_compose(lt(b[0]), lt(b[1]), lam, tau).exp().numpy().reshape(len(b[0]), -1)
            pq = li.log_compose(lt(p[0]), lt(p[1]), lam, tau)
        out.append(dict(b=b, p=p, coupled=fq[:, pairs], coupled_full=fq, pred_log=pq))
    return out


def coupled_nll(data, walks, M):
    v = []
    for d, w in zip(data, walks):
        _, cond = li.coupled_obs_prob(d["pred_log"], *M)
        v.append(-np.log(cond.numpy()[np.arange(len(w["a"])), w["x"][1:]]))
    return float(np.concatenate(v).mean() / LN2)


def native_open_loop(model, data, walks, lam, tau, pairs, hard, M, positions, out, tag):
    Ts = [e.log_T().exp().detach().numpy() for e in model.experts]
    for h in HORIZONS:
        idx = dyn.starts(walks, h)
        acts = np.stack([walks[i]["a"][t:t + h] for i, t in idx])
        ph = [dyn.open_loop(np.stack([data[i]["b"][k][t] for i, t in idx]), acts, Ts[k], h) for k in range(2)]
        with torch.no_grad():
            lq = li.log_compose(lt(ph[0]), lt(ph[1]), lam, tau)
            _, cond = li.coupled_obs_prob(lq, *M)
        q = lq.exp().numpy().reshape(len(idx), -1)[:, pairs]
        mass = q.sum(1, keepdims=True)
        q = q / np.where(mass > 0, mass, 1)
        true_pos = np.array([walks[i]["pos"][t + h] for i, t in idx]); true_x = np.array([walks[i]["x"][t + h] for i, t in idx])
        sc = dyn.position_scores(q @ hard, true_pos, positions)
        out.update({f"open{h}_{tag}_native_{k}": v for k, v in sc.items()})
        out[f"open{h}_{tag}_native_obs_nll_bits"] = float(-np.log(np.clip(cond.numpy()[np.arange(len(idx)), true_x], 1e-300, None)).mean() / LN2)
        out[f"open{h}_{tag}_native_compatible_mass"] = float(mass.mean())


def interaction_statistics(model, data, walks, lam, tau, M):
    lp1 = torch.cat([lt(d["p"][0]) for d in data]); lp2 = torch.cat([lt(d["p"][1]) for d in data])
    x = torch.as_tensor(np.concatenate([w["x"][1:] for w in walks]))
    with torch.no_grad():
        st = li.joint_statistics(li.log_compose(lp1, lp2, lam, tau), lp1, lp2, x, *M)
        # teacher: exact long-context smoothing of each walk with the trained transitions, composed with F
        ls = dj.layers(model); logs_T = [l.log_T() for l in ls]
        lq = [[], []]
        for w in walks:
            X = torch.as_tensor(w["x"])[None]; A = torch.as_tensor(w["a"])[None]
            lf = dj.init_beliefs(model, X[:, 0])
            for k, l in enumerate(ls):
                lq[k].append(dj.teacher_smooth(l, logs_T[k], lf[k], X, A)[0][1:, 0])
        lq = [torch.cat(v) for v in lq]
        tt = li.joint_statistics(li.log_compose(lq[0], lq[1], lam, tau))
    out = {f"pred_{k}": float(st[k].mean()) for k in STAT_KEYS if k in st}
    out["teacher_joint_entropy"] = float(tt["joint_entropy"].mean())
    out["teacher_mutual_information"] = float(tt["mutual_information"].mean())
    out["teacher_student_entropy_difference"] = out["teacher_joint_entropy"] - out["pred_joint_entropy"]
    return out, (lp1, lp2, lq[0], lq[1], x)


def evaluate_case(args):
    run, base_run, out_root, level, seed, steps, arm, ctx = args
    src = (base_run if arm in BASELINES else run) / f"level={level}" / f"seed={seed}" / f"steps={steps}" / arm
    dest = out_root / f"level={level}" / f"seed={seed}" / f"steps={steps}" / arm
    if (dest / "case.json").exists():
        return json.loads((dest / "case.json").read_text())
    dest.mkdir(parents=True, exist_ok=True)
    try:
        torch.set_num_threads(1)
        started = time.perf_counter()
        row = json.loads((src / "row.json").read_text())
        lam, tau = float(row.get("interaction") or 0.), float(row.get("temperature") or 1.)
        model, tensors = model_from(src, ctx["capacity"], ctx["n_obs"], seed)
        obs1, obs2 = (e.clone_obs.numpy() for e in model.experts)
        T1, T2 = tensors["expert1"], tensors["expert2"]
        T_cond, pairs = dd.conditioned_joint(T1, T2, obs1, obs2)
        M = [li.obs_matrix(e.clone_obs, ctx["n_obs"]) for e in model.experts]
        out = dict(level=level, seed=seed, steps=steps, arm=arm, interaction=lam, temperature=tau,
                   model_nll_bits=row["nll_bits"], train_seconds=row.get("train_seconds"), parameters=row.get("parameters"),
                   transition_parameters=int(sum(np.asarray(T).size for T in (T1, T2))),
                   joint_readout_dimension=int(len(obs1) * len(obs2)), compatible_pairs=int(len(pairs)),
                   cross_gradient_dependence=row.get("cross_gradient_dependence"))
        abstractions = {}
        t0 = time.perf_counter()
        test = walk_data(model, ctx["test"], lam, tau, pairs)
        out["coupled_inference_ms_per_step"] = 1e3 * (time.perf_counter() - t0) / sum(len(w["x"]) for w in ctx["test"])
        t0 = time.perf_counter()
        for w in ctx["test"]:
            dc.filter_walk(model, w["x"], w["a"])
        out["expert_filter_ms_per_step"] = 1e3 * (time.perf_counter() - t0) / sum(len(w["x"]) for w in ctx["test"])
        cal = walk_data(model, ctx["cal"], lam, tau, pairs)
        # experts
        for k, T in enumerate((T1, T2)):
            tb = [d["b"][k] for d in test]; cb = [d["b"][k] for d in cal]
            entry = fe.identification(T, tb, cb, ctx)
            abstractions[f"expert{k + 1}"] = entry
            b = np.concatenate(tb)
            out[f"expert{k + 1}_cell_info_frac"] = runner.fraction(runner.conditional_mi(b, ctx["pos_test"], ctx["x_test"]), ctx["h_cell"])
            out[f"expert{k + 1}_within_class_utilisation"] = cc.output_utilisation(obs1 if k == 0 else obs2, b.sum(0))
            can = runner.canonical(T, [x.argmax(1) for x in tb], ctx["tpos"], ctx["tinc"], ctx["gt"], ctx["protocol"])
            out[f"expert{k + 1}_canonical_action_tv"] = can.get("action_tv")
        # joint_cond (independent operator) and coupled (empirical operator of the coupled beliefs)
        prod = [(d["b"][0][:, :, None] * d["b"][1][:, None, :]).reshape(len(d["b"][0]), -1)[:, pairs] for d in test]
        prod_c = [(d["b"][0][:, :, None] * d["b"][1][:, None, :]).reshape(len(d["b"][0]), -1)[:, pairs] for d in cal]
        hard_cond = fe.rep_metrics("joint_cond", T_cond, prod, prod_c, ctx, out, abstractions)
        tb = [d["coupled"] for d in test]; cb = [d["coupled"] for d in cal]
        _, soft = dyn.empirical_tensors(cb, [b.argmax(1) for b in cb], ctx["cal"], len(pairs))
        T_coupled = dyn.row_normalise(soft)
        hard = fe.rep_metrics("coupled", T_coupled, tb, cb, ctx, out, abstractions)
        out["coupled_independent_operator_belief_tv"] = float(np.concatenate([
            0.5 * np.abs(d["coupled"][1:] - np.einsum("tv,tvw->tw", d["coupled"][:-1], T_cond[w["a"]])).sum(1)
            for d, w in zip(test, ctx["test"])]).mean())
        out["coupled_vs_product_belief_tv"] = float(np.concatenate([0.5 * np.abs(a - b).sum(1) for a, b in zip(tb, prod)]).mean())
        out["coupled_nll_bits"] = coupled_nll(test, ctx["test"], M)
        native_open_loop(model, test, ctx["test"], lam, tau, pairs, hard, M, ctx["positions"], out, "coupled")
        native_open_loop(model, test, ctx["test"], 0., 1., pairs, hard_cond, M, ctx["positions"], out, "product")
        i1, i2, ij = out["expert1_cell_info_frac"], out["expert2_cell_info_frac"], out["joint_cond_cell_info_frac"]
        out["redundancy"] = (i1 + i2 - ij) / min(i1, i2) if min(i1, i2) > 1e-9 else None
        out["complementarity"] = ij - max(i1, i2)
        out["coupled_complementarity"] = out["coupled_cell_info_frac"] - max(i1, i2)
        stats, (lp1, lp2, lq1, lq2, x) = interaction_statistics(model, test, ctx["test"], lam, tau, M)
        out.update(stats)
        # within-observation contextual coupling of the trained model's own loss on test transitions
        if arm == "jepa_compatible":
            ls = dj.layers(model)
            fn = lambda a_, b_, c_, d_, x_: dj.transition_terms(ls, [a_, b_], [c_, d_], x_, "compatible")["loss"]
        else:
            fn = li.loss_function(lam, tau, *M)
        for side in ("student", "teacher"):
            out[f"contextual_{side}"] = cc.contextual_dependence(fn, lp1, lp2, lq1, lq2, model.experts[1].clone_obs, x, 0, side)
        # lesions
        b_int = np.concatenate(tb)
        for name, les in (("lesion1", (0,)), ("lesion2", (1,)), ("lesion_both", (0, 1))):
            ld = walk_data(model, ctx["test"], lam, tau, pairs, lesion=les)
            lb = np.concatenate([d["coupled"] for d in ld])
            out[f"{name}_coupled_nll_bits"] = coupled_nll(ld, ctx["test"], M)
            out[f"{name}_coupled_belief_tv"] = float(0.5 * np.abs(lb - b_int).sum(1).mean())
            out[f"{name}_coupled_cell_info_frac"] = runner.fraction(runner.conditional_mi(lb, ctx["pos_test"], ctx["x_test"]), ctx["h_cell"])
            sc = dyn.position_scores(lb @ hard, ctx["pos_test"], ctx["positions"])
            out[f"{name}_row_localisation"] = sc["row_accuracy"]; out[f"{name}_col_localisation"] = sc["col_accuracy"]
            out[f"{name}_position_localisation"] = sc["position_accuracy"]
            tmp = {}
            native_open_loop(model, ld, ctx["test"], lam, tau, pairs, hard, M, ctx["positions"], tmp, "x")
            out[f"{name}_open8_native_position_accuracy"] = tmp["open8_x_native_position_accuracy"]
        sc = dyn.position_scores(b_int @ hard, ctx["pos_test"], ctx["positions"])
        out["coupled_row_localisation"] = sc["row_accuracy"]; out["coupled_col_localisation"] = sc["col_accuracy"]
        # expert snapshots during training (logint / temp arms)
        hist_path = src / "history.json"
        traj = []
        if hist_path.exists():
            hist = json.loads(hist_path.read_text())
            for rec in hist:
                for key in ("probe_initial", "probe"):
                    pr = rec.get(key)
                    if not pr or "expert_T" not in pr:
                        continue
                    epoch = 0 if key == "probe_initial" else rec["epoch"]
                    snap = dc.DeepCSCG("readout_product", ctx["n_obs"], 4, seed, expert_clones=[ctx["capacity"]["expert_clones"]] * 2)
                    Ts = [np.asarray(T) for T in pr["expert_T"]]
                    with torch.no_grad():
                        for e, T in zip(snap.experts, Ts):
                            e.W.copy_(torch.log(torch.as_tensor(T)))
                    sd = walk_data(snap, ctx["test"], lam, tau, pairs); scd = walk_data(snap, ctx["cal"], lam, tau, pairs)
                    o = dict(epoch=epoch, contextual_student=pr.get("contextual_student"), contextual_teacher=pr.get("contextual_teacher"),
                             cross_gradient_dependence=pr.get("cross_gradient_dependence"))
                    for k in range(2):
                        e = fe.identification(Ts[k], [d["b"][k] for d in sd], [d["b"][k] for d in scd], ctx)
                        o[f"expert{k + 1}_best"] = e["best"]
                        o[f"expert{k + 1}_tv"] = {n: e["scores"][n]["tv"] for n in ("row", "col", "physical", "corner_identity", "boundary_identity") if n in e["scores"]}
                        o[f"expert{k + 1}_info"] = {n: e["info"][n] for n in ("row", "col", "physical") if n in e["info"]}
                    Tc, _ = dd.conditioned_joint(Ts[0], Ts[1], obs1, obs2)
                    pj = [(d["b"][0][:, :, None] * d["b"][1][:, None, :]).reshape(len(d["b"][0]), -1)[:, pairs] for d in sd]
                    can = runner.canonical(Tc, [b.argmax(1) for b in pj], ctx["tpos"], ctx["tinc"], ctx["gt"], ctx["protocol"])
                    o["joint_cond_tv"] = can.get("action_tv"); o["joint_cond_nonself_tv"] = can.get("nonself_tv")
                    i = [runner.fraction(runner.conditional_mi(np.concatenate([d["b"][k] for d in sd]), ctx["pos_test"], ctx["x_test"]), ctx["h_cell"]) for k in range(2)]
                    ijs = runner.fraction(runner.conditional_mi(np.concatenate(pj), ctx["pos_test"], ctx["x_test"]), ctx["h_cell"])
                    o.update(expert1_cell_info=i[0], expert2_cell_info=i[1], joint_cell_info=ijs,
                             redundancy=(i[0] + i[1] - ijs) / min(i) if min(i) > 1e-9 else None)
                    traj.append(o)
            out["training"] = [{k: v for k, v in r.items() if k.startswith(("train_", "grad_")) or k in ("epoch", "train_seconds")}
                               for r in hist]
        out["trajectory"] = traj
        out["abstractions"] = {k: v["best"] for k, v in abstractions.items()}
        out["abstraction_detail"] = {k: dict(info=v["info"], tv={a: s["tv"] for a, s in v["scores"].items()},
                                             nonself_tv={a: s.get("nonself_tv") for a, s in v["scores"].items()})
                                     for k, v in abstractions.items()}
        out["eval_seconds"] = time.perf_counter() - started
        (dest / "case.json").write_text(json.dumps(out, indent=1, allow_nan=True, default=float))
        print(f"done seed={seed} {arm} ({out['eval_seconds']:.0f}s)", flush=True)
        return out
    except Exception as error:
        (dest / "failure.json").write_text(json.dumps(dict(error=repr(error), traceback=traceback.format_exc())))
        print(f"FAILED seed={seed} {arm}: {error!r}", flush=True)
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--baseline-run", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--arms", nargs="+")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    run = args.run.resolve(); base = args.baseline_run.resolve()
    out_root = (args.output or run / "eval").resolve(); out_root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((run / "experiment.json").read_text())
    arms = args.arms or list(BASELINES) + [f"jepa_logint_l{v}" for v in ("0", "0.1", "0.5", "1.0")] + [f"jepa_temp_l{v}" for v in ("0.1", "0.5", "1.0")]
    tasks = []
    for level in manifest["levels"]:
        ctx = fe.context(run, level, manifest, out_root)
        for seed in args.seeds:
            for arm in arms:
                src = (base if arm in BASELINES else run) / f"level={level}" / f"seed={seed}" / f"steps={args.steps}" / arm
                if not (src / "row.json").exists():
                    print(f"skip (not trained) seed={seed} {arm}", flush=True); continue
                tasks.append((run, base, out_root, level, seed, args.steps, arm, ctx))
    if args.workers == 1:
        res = [evaluate_case(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            res = [f.result() for f in as_completed([ex.submit(evaluate_case, t) for t in tasks])]
    print(f"{sum(r is not None for r in res)}/{len(res)} cases evaluated under {out_root}", flush=True)


if __name__ == "__main__":
    main()
