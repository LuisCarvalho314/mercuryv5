"""Export the JAX offline-protocol checkpoints into the historical snapshot formats and evaluate them with the
established Phase 13/14 evaluators (no training; held-out evaluation seed 10000, calibration seed 20000).

Every checkpoint (iterations 0, 10, 50, 100, 250, 500, 750, 1000) of every arm and seed is loaded into the PyTorch
model it was built from, then written as:
  test/nll/epoch=E/...            mono_gt, mono_matched, readout_product, nll_mono_prod, nll_mono_k23, nll_mono_k40
                                  (rc.snapshot_dc; dynamics + abstractions + extra evaluators)
  test/jepa/epoch=E/...           jepa_unrestricted (two full-observation JEPA experts), jepa_mono (40-clone
                                  JEPA monolith); + EMA teacher
  test/sensory/epoch=E/...        nll_s{ora,pre,rnd}_k{23,40}: four experts + output CSCG (sensory evaluator + extras)
  test/products/ew=E/.../pretrain        four single-sensor NLL experts (product evaluator; oracle at E = 1000)
  test/products_jepa/ew=E/.../pretrain   four single-sensor JEPA experts
  test/factor/epoch=E/.../pretrain       row / column factor experts (factor evaluator; oracle at E = 1000)
For the layer-wise composers with a pretrained first layer, E counts second-stage iterations; their adam_steps are
1,000 (first layer) + E.

PYTHONPATH=.:src .venv/bin/python scripts/evaluate_deep_cscg_jax.py --stage export|evaluate [--workers 8]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

import deep_cscg_convergence_eval as ce  # noqa: E402
import deep_cscg_dynamics_eval as dyn  # noqa: E402
import deep_cscg_factor_eval as fce  # noqa: E402
import run_deep_cscg_convergence as rc  # noqa: E402
import run_deep_cscg_jax as rj  # noqa: E402
import run_deep_cscg_sensory_experiment as sx  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_sensory as ss  # noqa: E402
import run_deep_cscg_experiment as runner  # noqa: E402

LEVEL, STEPS = 23, 5000
EPOCHS = (0,) + rj.CHECKPOINTS
FACTOR_SOURCE = ROOT.parent / "deep-cscg-plan" / "results" / "diagnostics" / "deep_cscg_factor_l23_v1" / "experiment.json"
NLL_ARMS = ("mono_gt", "mono_matched", "readout_product", "nll_mono_prod", "nll_mono_k23", "nll_mono_k40")
JEPA_ARMS = ("jepa_unrestricted", "jepa_mono")
COMPOSERS = tuple(f"nll_s{v}_k{K}" for K in (23, 40) for v in ("ora", "pre", "rnd"))
rc.MATCHED = ("nll_mono_prod", "nll_mono_k23", "nll_mono_k40")
dyn.ALIAS.update(nll_mono_prod="mono_matched", nll_mono_k23="mono_matched", nll_mono_k40="mono_matched")
ce.DC_ARMS["nll"] = NLL_ARMS


def jax_run(out, arm, seed):
    return out / "runs" / arm / f"seed={seed}"


def history_at(run, it, pretrain_steps=0):
    if it == 0:
        return dict(epoch=0, adam_steps=pretrain_steps, train_seconds=0.)
    for line in (run / "history.jsonl").read_text().splitlines():
        h = json.loads(line)
        if h["iteration"] == it:
            return dict(epoch=it, adam_steps=it + pretrain_steps, train_seconds=h["train_seconds"], train_loss=h["loss"],
                        train_nll_bits=h["nll_bits"], grad_norm=h["grad_norm"])
    raise KeyError(it)


def case_dir(out, family, E, seed, arm, key="epoch"):
    return out / "test" / family / f"{key}={E}" / f"level={LEVEL}" / f"seed={seed}" / f"steps={STEPS}" / arm


def manifest(root, family, E):
    root.mkdir(parents=True, exist_ok=True)
    if (root / "experiment.json").exists():
        return
    if family == "factor":
        m = json.loads(FACTOR_SOURCE.read_text())
        m.update(seeds=list(rj.SEEDS), steps=[STEPS], evaluation_seed=rc.TEST_SEED, epochs=E)
    else:
        m = rc.root_manifest({"products": "sensory", "products_jepa": "sensory"}.get(family, family), rc.TEST_SEED, E)
    m["offline_protocol"] = dict(trainer="scripts/jax_deep_cscg.py (JAX CPU float64)", iterations=E, full_sequence=True,
                                 learning_rate=rj.LR, note="checkpoint of a full-sequence full-dataset Adam trajectory")
    runner.write_json(root / "experiment.json", m)


# =========================================================================== export
def export_dc(arm, seed, E, out, ctx):
    case = case_dir(out, "nll" if arm in NLL_ARMS else "jepa", E, seed, arm)
    if (case / "row.json").exists():
        return "skip"
    walks, gt, protocol = ctx["roots"]["test"]
    teacher = None
    if arm == "jepa_unrestricted":
        runs = [jax_run(out, f"jepa_full_e{k}", seed) for k in (1, 2)]
        ck = [np.load(r / f"iteration={E}.npz") for r in runs]
        if not all((r / "done.json").exists() for r in runs):
            return "missing"
        model = rc.build("jepa_unrestricted", seed, ctx)
        with torch.no_grad():
            for e, c in zip(model.experts, ck):
                e.W.copy_(torch.as_tensor(c["W"]))
        teacher = [c["teacher"] for c in ck]
        hist = history_at(runs[0], E)
        h2 = history_at(runs[1], E)
        hist.update(train_seconds=hist["train_seconds"] + h2["train_seconds"],
                    **({"train_loss": hist["train_loss"] + h2["train_loss"]} if E else {}))
    else:
        run = jax_run(out, arm, seed)
        if not (run / "done.json").exists():
            return "missing"
        c = np.load(run / f"iteration={E}.npz")
        if arm == "jepa_mono":
            model = rc.build("jepa_mono", seed, ctx)
            with torch.no_grad():
                model.output.W.copy_(torch.as_tensor(c["W"]))
            teacher = [c["teacher"]]
        elif arm == "readout_product":
            model = rc.build("readout_product", seed, ctx)
            with torch.no_grad():
                for k, e in enumerate(model.experts):
                    e.W.copy_(torch.as_tensor(c[f"W_{k}"]))
        else:
            model = dc.DeepCSCG("monolithic", len(ctx["vocabulary"]), 4, seed, mono_clones=rj.mono_clones(arm, ctx))
            with torch.no_grad():
                model.output.W.copy_(torch.as_tensor(c["W"]))
        hist = history_at(run, E)
    manifest(case.parents[3], "nll" if arm in NLL_ARMS else "jepa", E)
    rc.snapshot_dc(model, arm, seed, E, [hist], case, walks, gt, protocol, ctx, teacher)
    return "ok"


def export_composer(arm, seed, E, out, ctx):
    v, K = sx.parse(arm)
    case = case_dir(out, "sensory", E, seed, arm)
    if (case / "row.json").exists():
        return "skip"
    run = jax_run(out, f"comp_{v}_k{K}", seed)
    if not (run / "done.json").exists():
        return "missing"
    c = np.load(run / f"iteration={E}.npz")
    experts = [c[f"We_{k}"] for k in range(4)]
    m = ss.SensoryModel(ctx["vocabulary"], 4, seed, ctx["counts"], sx.composer_kwargs(K), expert_logits=experts)
    with torch.no_grad():
        m.composer.W.copy_(torch.as_tensor(c["Wc"])); m.composer.theta.copy_(torch.as_tensor(c["theta"]))
    if v in ("pre", "ora"):
        m.set_frozen(True)
    pre = 1000 if v == "pre" else 0
    hist = history_at(run, E, pre)
    counts = m.parameter_counts(); comp = m.composer
    row = dict(level=LEVEL, seed=seed, steps=STEPS, arm=arm, variant=v, composer_clones=int(comp.K), prototype_count=int(comp.P),
               composer_kwargs=sx.composer_kwargs(K), parameters=counts["total"], trainable_parameters=counts["trainable"],
               frozen_parameters=counts["frozen"], **{f"parameters_{k}": val for k, val in counts.items()},
               environment_samples=STEPS, pretrain_adam_steps=pre, composer_adam_steps=E, adam_steps=hist["adam_steps"],
               train_seconds=hist["train_seconds"], epochs=E, learning_rate=rj.LR, window=STEPS - 1, fixed_experts=False,
               frozen=v in ("pre", "ora"), train_nll_bits=hist.get("train_nll_bits"), offline_protocol=True)
    case.mkdir(parents=True, exist_ok=True)
    manifest(case.parents[3], "sensory", E)
    torch.save(comp.state_dict(), case / "composer.pt")
    np.savez_compressed(case / "tensors.npz", composer=comp.log_T().exp().detach().numpy(),
                        **{f"{s}_W": W for s, W in zip(ss.SENSORS, experts)})
    runner.write_json(case / "history.json", [hist])
    runner.write_json(case / "row.json", row)
    return "ok"


def export_pretrain(family, seed, E, out, ctx):
    key = "ew" if family.startswith("products") else "epoch"
    case = case_dir(out, family, E, seed, "pretrain", key)
    if (case / "row.json").exists():
        return "skip"
    if family == "factor":
        names = {"row": "factor_row", "col": "factor_col"}
    else:
        names = {s: (f"sensor_jepa_{s}" if family == "products_jepa" else f"sensor_{s}") for s in ss.SENSORS}
    runs = {k: jax_run(out, a, seed) for k, a in names.items()}
    if not all((r / "done.json").exists() for r in runs.values()):
        return "missing"
    hs = {k: history_at(r, E) for k, r in runs.items()}
    case.mkdir(parents=True, exist_ok=True)
    manifest(case.parents[3], family, E)
    np.savez_compressed(case / "pretrained.npz", **{f"{k}_W": np.load(r / f"iteration={E}.npz")["W"] for k, r in runs.items()})
    row = dict(seed=seed, steps=STEPS, environment_samples=STEPS, epochs=E, offline_protocol=True,
               **{f"{k}_adam_steps": E for k in names}, **{f"{k}_train_seconds": hs[k]["train_seconds"] for k in names},
               **{f"{k}_train_nll_bits": hs[k].get("train_nll_bits") for k in names})
    if family != "factor":
        row.update({f"{s}_clones": list(map(int, ctx["counts"][i])) for i, s in enumerate(ss.SENSORS)})
    row["adam_steps"] = sum(row[f"{k}_adam_steps"] for k in names)
    row["train_seconds"] = sum(row[f"{k}_train_seconds"] for k in names)
    runner.write_json(case / "row.json", row)
    return "ok"


def export_job(job):
    kind, arm, seed, E, out = job
    try:
        torch.set_num_threads(1)
        ctx = CTX
        if kind == "dc":
            return job, export_dc(arm, seed, E, out, ctx)
        if kind == "composer":
            return job, export_composer(arm, seed, E, out, ctx)
        return job, export_pretrain(arm, seed, E, out, ctx)
    except Exception as error:
        return job, f"FAILED {error!r}\n{traceback.format_exc()}"


CTX = None


def init_worker(out):
    global CTX
    CTX = rc.context(out / "ctx")


# =========================================================================== evaluate
def factor_tasks(out):
    jobs = []
    for d in ce.epoch_dirs(out / "test" / "factor"):
        m = json.loads((d / "experiment.json").read_text())
        ctx = fce.context(d, LEVEL, m, d / "eval")
        for seed in m["seeds"]:
            if not (d / f"level={LEVEL}/seed={seed}/steps={STEPS}/pretrain/row.json").exists():
                continue
            for arm in ("pretrain", "oracle") if d.name == "epoch=1000" else ("pretrain",):
                if not (d / "eval" / f"level={LEVEL}/seed={seed}/steps={STEPS}/{arm}/case.json").exists():
                    jobs.append((fce.evaluate_case, (d, d / "eval", LEVEL, seed, STEPS, arm, ctx)))
    return jobs


def evaluate(out, workers):
    jobs = ce.dc_tasks(out / "test" / "nll", NLL_ARMS) + ce.dc_tasks(out / "test" / "jepa", JEPA_ARMS)
    jobs += ce.sensory_tasks(out / "test" / "sensory", COMPOSERS, extras=True)
    for fam in ("products", "products_jepa"):
        base = out / "test" / fam
        for d in ce.epoch_dirs(base, "ew"):
            pass
        tasks = ce.sensory_tasks(base, ["pretrain", "oracle"] if fam == "products" else ["pretrain"], case_name="pretrain")
        jobs += [t for t in tasks if t[1][5] != "oracle" or t[1][0].name == "ew=1000"]
    jobs += factor_tasks(out)
    jobs.sort(key=lambda j: -int(j[1][0].name.split("=")[1]))            # final checkpoints first
    print(f"{len(jobs)} evaluation jobs", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        res = [f.result() for f in as_completed([ex.submit(ce.call, j) for j in jobs])]
    print(f"{sum(r is not None for r in res)}/{len(res)} evaluation jobs done", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, default=ROOT / "results/diagnostics/deep_cscg_offline_l23/jax")
    p.add_argument("--stage", choices=["export", "evaluate"], required=True)
    p.add_argument("--epochs", nargs="+", type=int, default=list(EPOCHS))
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    out = args.output.resolve()
    torch.set_num_threads(1)
    if args.stage == "export":
        jobs = ([("dc", a, s, E, out) for a in NLL_ARMS + JEPA_ARMS for s in rj.SEEDS for E in args.epochs] +
                [("composer", a, s, E, out) for a in COMPOSERS for s in rj.SEEDS for E in args.epochs] +
                [("pretrain", f, s, E, out) for f in ("products", "products_jepa", "factor") for s in rj.SEEDS for E in args.epochs])
        rc.context(out / "ctx")                                             # build the walk caches once
        with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(out,)) as ex:
            for f in as_completed([ex.submit(export_job, j) for j in jobs]):
                job, status = f.result()
                if status not in ("ok", "skip"):
                    print(job[:4], status, flush=True)
        print("export done", flush=True)
    else:
        evaluate(out, args.workers)


if __name__ == "__main__":
    main()
