"""Deep-CSCG Phase 14: extended optimisation of existing architectures (no new architecture, data or objective).

Historical runs saved weights only (no optimiser / teacher state), so exact continuation from their checkpoints is
impossible. Training is a deterministic function of the initialisation and the fixed data (no RNG during training,
no learning-rate schedule; `epochs` only bounds the loop), so every configuration is REPLAYED from its original
initialisation with its original runner settings and extended to the target budget in one trajectory. Bit-identity
with the historical checkpoints (weights and per-epoch training loss) is verified at epoch 120 (and 480 for the
Phase 13 composers) and recorded in verification/.

Every SAVE_EVERY epochs: a resumable checkpoint (model, Adam state, EMA teachers, step count, elapsed time; history in
an append-only history.jsonl) and snapshot cases in the historical on-disk format, written into
  val/<family>/epoch=E/    every saved epoch, evaluation_seed = 30000 (validation trajectories, monitoring only)
  test/<family>/epoch=E/   major budgets only, evaluation_seed = 10000 (the established held-out walks)
so the established evaluators (deep_cscg_sensory_eval, deep_cscg_dynamics_eval, deep_cscg_abstraction_eval) run on
them unchanged. Calibration walks stay at seed 20000. Sensory experts store their logits per saved epoch; products
of them are assembled by --assemble-products.

Configurations (seeds 0-2, level 23, N = 5000, lr 0.01, window 40, segments of 500):
  nll_s{ora,pre,rnd,obs}_k40   Phase 13 output CSCG, K = 40 (frozen oracle / frozen Phase 13 pretrained experts,
                               random end to end, observation-only)               -> 3,840 epochs
  sensor_{east,west}           Phase 13 single-sensor pretraining                  -> 3,840 epochs
  sensor_{north,south}         idem, check of the convergence assessment           ->   960 epochs
  readout_product, mono_gt     Phase 8 NLL two full-observation experts / GT-sized monolith  -> 3,840
  jepa_unrestricted, jepa_mono Phase 9 JEPA unrestricted product / GT-sized monolith          -> 3,840

PYTHONPATH=.:src .venv/bin/python scripts/run_deep_cscg_convergence.py --output results/diagnostics/deep_cscg_convergence_l23 --workers 8
"""
from __future__ import annotations

import argparse
import copy
import json
import resource
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_deep_cscg_experiment as runner  # noqa: E402
import run_deep_cscg_jepa_experiment as jx  # noqa: E402
import run_deep_cscg_sensory_experiment as sx  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_composer as cp  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_jepa as dj  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_sensory as ss  # noqa: E402

LN2 = np.log(2.)
LEVEL, STEPS, SEEDS = 23, 5000, (0, 1, 2)
TARGET, SAVE_EVERY = 3840, 120
MAJOR = (120, 480, 960, 1920, 3840)
VAL_SEED, TEST_SEED = 30000, 10000
TRAIN = dict(window=40, segment_length=500, learning_rate=0.01)
MONITOR_EVERY, MONITOR_WALKS, MONITOR_STEPS = 10, 2, 120

HIST = ROOT / "results" / "diagnostics"
PLAN = ROOT.parent / "deep-cscg-plan" / "results" / "diagnostics"
SOURCES = dict(sensory=HIST / "deep_cscg_sensory_l23_v1", sensory480=HIST / "deep_cscg_sensory_long480_l23",
               nll=PLAN / "deep_cscg_l23_v1", jepa=PLAN / "deep_cscg_jepa_l23_v1")
CONFIGS = {**{f"nll_s{v}_k40": ("composer", TARGET) for v in ("ora", "pre", "rnd", "obs")},
           **{f"sensor_{s}": ("sensor", TARGET if s in ("east", "west") else 960) for s in ss.SENSORS},
           "readout_product": ("nll", TARGET), "mono_gt": ("nll", TARGET),
           "jepa_unrestricted": ("jepa", TARGET), "jepa_mono": ("jepa", TARGET),
           # Phase 13 parameter-matched NLL monoliths (product: 13 clones / 676 params; K = 40 stack: 43 clones / 7,396)
           "nll_mono_prod": ("nll", TARGET), "nll_mono_k40": ("nll", TARGET)}
MATCHED = ("nll_mono_prod", "nll_mono_k40")
ROOT_FAMILY = dict(composer="sensory", nll="nll", jepa="jepa")


# =========================================================================== shared context
def walks_for(seed_eval, output):
    args = SimpleNamespace(rand_prob=0.8, evaluation_seed=seed_eval, walks=10, walk_length=500)
    ctx, walks, gt, protocol = sx.level_context(LEVEL, args, output)
    return ctx, walks, gt, protocol


def context(output):
    ctx, test, gt_t, prot_t = walks_for(TEST_SEED, output / "test")
    _, val, gt_v, prot_v = walks_for(VAL_SEED, output / "val")
    ctx["roots"] = {"test": (test, gt_t, prot_t), "val": (val, gt_v, prot_v)}
    return ctx


def stream(seed, ctx):
    sx_, sa_, _ = runner.training_stream(LEVEL, seed, 0.8, 20000, ctx["vocabulary"])
    return sx_[:STEPS], sa_[:STEPS - 1]


def root_manifest(family, eval_seed, epoch):
    src = {"sensory": SOURCES["sensory480"], "nll": SOURCES["nll"], "jepa": SOURCES["jepa"]}[family]
    m = json.loads((src / "experiment.json").read_text())
    m.update(seeds=list(SEEDS), steps=[STEPS], evaluation_seed=eval_seed, epochs=epoch,
             phase14=dict(replayed_from=str(src), note="snapshot of a Phase 14 extended trajectory"))
    return m


def write_manifest(root, family, eval_seed, epoch):
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "experiment.json").exists():
        runner.write_json(root / "experiment.json", root_manifest(family, eval_seed, epoch))


# =========================================================================== model construction (historical)
def build(name, seed, ctx):
    family = CONFIGS[name][0]
    cap = ctx["capacity"]; n_obs = len(ctx["vocabulary"])
    if family == "composer":
        variant, K = sx.parse(name)
        logits, _ = sx.expert_logits(variant, SOURCES["sensory"] / f"level={LEVEL}/seed={seed}/steps={STEPS}/pretrain", ctx)
        m = ss.SensoryModel(ctx["vocabulary"], 4, seed, ctx["counts"], sx.composer_kwargs(K), fixed_experts=variant == "obs",
                            expert_logits=logits)
        if variant in ("pre", "ora"):
            m.set_frozen(True)
        return m
    if family == "sensor":
        e = ss.SENSORS.index(name.split("_")[1])
        m = dc.DeepCSCG("monolithic", 2, 4, seed, mono_clones=ctx["counts"][e])
        with torch.no_grad():
            m.output.W.copy_(torch.as_tensor(dc.initial_logits([seed, e + 1], 4, int(sum(ctx["counts"][e])))))
        return m
    if name in MATCHED:
        return dc.DeepCSCG("monolithic", n_obs, 4, seed, mono_clones=ctx["monos"][name][0])
    if family == "nll":
        arm, mono = runner.ARM_CONFIGS[name]
        return dc.DeepCSCG(arm, n_obs, 4, seed, mono_clones=cap["gt_clones"] if mono == "gt" else cap["mono_matched_clones"],
                           expert_clones=[cap["expert_clones"]] * 2, concat_multiplicity=cap["concat_multiplicity"])
    arm, _ = jx.JEPA_ARMS[name]
    return dc.DeepCSCG(arm, n_obs, 4, seed, mono_clones=cap["gt_clones"], expert_clones=[cap["expert_clones"]] * 2)


def sensor_x(name, x, ctx):
    e = ss.SENSORS.index(name.split("_")[1])
    return ss.sensor_maps(ctx["vocabulary"])[e][x], e


# =========================================================================== monitors (validation walks only)
def dc_monitor(model, val, name, ctx):
    sub = [(w[0][:MONITOR_STEPS + 1], w[1][:MONITOR_STEPS]) for w in val[:MONITOR_WALKS]]
    if CONFIGS[name][0] == "sensor":
        sub = [(sensor_x(name, x, ctx)[0], a) for x, a in sub]

    def callback(record):
        if record["epoch"] % MONITOR_EVERY and record["epoch"] != 1:
            return
        rs = [dc.filter_walk(model, x, a) for x, a in sub]
        record["monitor_val_nll_bits"] = float(-np.concatenate([r["log_p"] for r in rs]).mean() / LN2)
    return callback


def composer_monitor(model, val):
    inner = sx.monitor(model, val)            # held-out NLL + evidence diagnostics, here on VALIDATION walks

    def callback(record):
        inner(record)
        if "monitor_heldout_nll_bits" in record:
            record["monitor_val_nll_bits"] = record.pop("monitor_heldout_nll_bits")
    return callback


# =========================================================================== snapshots (historical formats)
def snapshot_composer(model, name, seed, epoch, history, case, walks):
    variant, K = sx.parse(name)
    comp = model.composer
    started = time.perf_counter()
    rs = [cp.composer_walk(model, w[0], w[1]) for w in walks]
    infer = (time.perf_counter() - started) / sum(len(w[0]) for w in walks)
    ef = [r["expert_walk"] for r in rs]
    counts_p = model.parameter_counts()
    pre = (json.loads((SOURCES["sensory"] / f"level={LEVEL}/seed={seed}/steps={STEPS}/pretrain/row.json").read_text())
           if variant == "pre" else None)
    last = history[-1]
    nll = float(-np.concatenate([r["log_p"] for r in rs]).mean() / LN2)
    row = dict(level=LEVEL, seed=seed, steps=STEPS, arm=name, variant=variant, composer_clones=int(comp.K),
               prototype_count=int(comp.P), composer_kwargs=sx.composer_kwargs(K), nll_bits=nll, composer_nll_bits=nll,
               product_unrestricted_nll_bits=float(-np.concatenate([f["unrestricted_log_p"] for f in ef]).mean() / LN2),
               product_compatible_nll_bits=float(-np.concatenate([f["compatible_log_p"] for f in ef]).mean() / LN2),
               parameters=counts_p["total"], trainable_parameters=counts_p["trainable"], frozen_parameters=counts_p["frozen"],
               **{f"parameters_{k}": v for k, v in counts_p.items()}, environment_samples=STEPS,
               pretrain_adam_steps=pre["adam_steps"] if pre else 0, pretrain_seconds=pre["train_seconds"] if pre else 0.,
               composer_adam_steps=last["adam_steps"], adam_steps=last["adam_steps"], train_seconds=last["train_seconds"],
               total_seconds=last["train_seconds"] + (pre["train_seconds"] if pre else 0.), epochs=epoch,
               learning_rate=TRAIN["learning_rate"], window=TRAIN["window"], fixed_experts=variant == "obs",
               frozen=variant in ("pre", "ora"), inference_ms_per_step=1e3 * infer,
               final_composer_utilisation=last["composer_utilisation"],
               **{k: v for k, v in last.items() if (k.startswith("train_") and k != "train_seconds") or k.startswith("grad_")
                  or k.startswith("prototype_")})
    case.mkdir(parents=True, exist_ok=True)
    torch.save(comp.state_dict(), case / "composer.pt")
    np.savez_compressed(case / "tensors.npz", composer=comp.log_T().exp().detach().numpy(),
                        **{f"{s}_W": e.W.detach().numpy() for s, e in zip(ss.SENSORS, model.experts)})
    runner.write_json(case / "row.json", row)


def snapshot_dc(model, name, seed, epoch, history, case, walks, gt, protocol, ctx, teacher=None):
    row, tensors, spatial = runner.evaluate(model, walks, gt, protocol, ctx["positions"])
    groups = model.parameter_groups(); last = history[-1]
    row.update(level=LEVEL, seed=seed, steps=STEPS, arm=name, architecture=model.kind if hasattr(model, "kind") else None,
               parameters=model.parameter_count(), **{f"parameters_{g}": int(sum(p.numel() for p in ps)) for g, ps in groups.items()},
               train_seconds=last["train_seconds"], adam_steps=last["adam_steps"], learning_rate=TRAIN["learning_rate"],
               epochs=epoch, **{k: v for k, v in last.items() if (k.startswith("train_") and k != "train_seconds") or k.startswith("grad_")})
    case.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(case / "tensors.npz", **{f"expert{k + 1}": T for k, T in enumerate(tensors["experts"])},
                        **{k: v for k, v in tensors.items() if k in ("output", "pair")},
                        **({"mono_clones": np.asarray(ctx["monos"][name][0])} if name in MATCHED else {}))
    if name in MATCHED:
        row.update(architecture="monolithic", mono_clones=ctx["monos"][name][0], factor_matched_target=ctx["monos"][name][1])
    np.savez_compressed(case / "spatial.npz", positions=ctx["positions"], **spatial)
    if teacher is not None:
        np.savez_compressed(case / "teacher.npz", **{f"layer{k}": np.asarray(t) for k, t in enumerate(teacher)})
    runner.write_json(case / "row.json", row)


def write_snapshots(name, seed, epoch, model, history, out, ctx, teacher=None):
    family = CONFIGS[name][0]
    if family == "sensor":
        d = out / "sensors" / f"seed={seed}"; d.mkdir(parents=True, exist_ok=True)
        np.save(d / f"{name.split('_')[1]}_epoch={epoch}.npy", model.output.W.detach().numpy())
        return
    rf = ROOT_FAMILY[family]
    for root_name, eval_seed in (("val", VAL_SEED), ("test", TEST_SEED)):
        if root_name == "test" and epoch not in MAJOR:
            continue
        root = out / root_name / rf / f"epoch={epoch}"
        write_manifest(root, rf, eval_seed, epoch)
        case = root / f"level={LEVEL}" / f"seed={seed}" / f"steps={STEPS}" / name
        if (case / "row.json").exists():
            continue
        walks, gt, protocol = ctx["roots"][root_name]
        hist = [h for h in history if h["epoch"] <= epoch]
        if family == "composer":
            snapshot_composer(model, name, seed, epoch, hist, case, walks)
        else:
            snapshot_dc(model, name, seed, epoch, hist, case, walks, gt, protocol, ctx, teacher)
        runner.write_json(case / "history.json", [{k: v for k, v in h.items() if k != "expert_T"} for h in hist])


# =========================================================================== verification against history
def verify(name, seed, epoch, model, history, out):
    family = CONFIGS[name][0]
    base = f"level={LEVEL}/seed={seed}/steps={STEPS}"
    rec = dict(arm=name, seed=seed, epoch=epoch, checks={})

    def cmp(label, a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        same = a.shape == b.shape and bool(np.array_equal(a, b))
        rec["checks"][label] = dict(identical=same, max_abs_diff=float(np.abs(a - b).max()) if a.shape == b.shape else None)

    ours = [h for h in history if h["epoch"] <= epoch]
    if family == "composer":
        src = (SOURCES["sensory"] if epoch == 120 else SOURCES["sensory480"]) / base / name
        if not (src / "composer.pt").exists():
            return None
        H = json.loads((src / "history.json").read_text())
        hist_state = torch.load(src / "composer.pt")
        for k, v in model.composer.state_dict().items():
            cmp(f"composer.{k}", v.numpy(), hist_state[k].numpy())
        t = np.load(src / "tensors.npz")
        for s, e in zip(ss.SENSORS, model.experts):
            cmp(f"{s}_W", e.W.detach().numpy(), t[f"{s}_W"])
        cmp("train_nll_bits_curve", [h["train_nll_bits"] for h in ours], [h["train_nll_bits"] for h in H[:epoch]])
    elif family == "sensor":
        if epoch != 120:
            return None
        s = name.split("_")[1]
        src = SOURCES["sensory"] / base / "pretrain"
        cmp(f"{s}_W", model.output.W.detach().numpy(), np.load(src / "pretrained.npz")[f"{s}_W"])
        H = json.loads((src / f"history_{s}.json").read_text())
        cmp("train_nll_bits_curve", [h["train_nll_bits"] for h in ours], [h["train_nll_bits"] for h in H])
    else:
        if epoch != 120:
            return None
        src = (SOURCES["sensory"] if name in MATCHED else SOURCES[family]) / base / name
        t = np.load(src / "tensors.npz")
        mine = np.load(out / "test" / ROOT_FAMILY[family] / "epoch=120" / base / name / "tensors.npz")
        for k in t.files:
            cmp(k, mine[k], t[k])
        H = json.loads((src / "history.json").read_text())
        key = "train_nll_bits" if family == "nll" else "train_loss"
        cmp(f"{key}_curve", [h[key] for h in ours], [h[key] for h in H])
    rec["all_identical"] = all(c["identical"] for c in rec["checks"].values())
    d = out / "verification"; d.mkdir(parents=True, exist_ok=True)
    runner.write_json(d / f"{name}_seed={seed}_epoch={epoch}.json", rec)
    print(f"verify {name} seed={seed} epoch={epoch}: {'IDENTICAL' if rec['all_identical'] else 'MISMATCH'}", flush=True)
    return rec


# =========================================================================== one trajectory (resumable)
def run(name, seed, out, ctx, target=None, save_every=SAVE_EVERY, snapshots=True):
    target = target or CONFIGS[name][1]
    family = CONFIGS[name][0]
    d = out / "ckpt" / name / f"seed={seed}"; d.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    x, a = stream(seed, ctx)
    model = build(name, seed, ctx)
    saved = sorted(int(p.stem.split("=")[1]) for p in d.glob("epoch=*.pt"))
    saved = [e for e in saved if e <= target]
    resume = None
    hpath = d / "history.jsonl"
    history = [json.loads(l) for l in hpath.read_text().splitlines()] if hpath.exists() else []
    if saved:
        ck = torch.load(d / f"epoch={saved[-1]}.pt", weights_only=False)
        model.load_state_dict(ck["model"])
        resume = {k: v for k, v in ck.items() if k != "model"}
        history = [h for h in history if h["epoch"] <= saved[-1]]
        hpath.write_text("".join(json.dumps(h) + "\n" for h in history))
        if saved[-1] >= target:
            return dict(name=name, seed=seed, epoch=saved[-1], resumed=True)
    else:
        hpath.write_text("")
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    sub_callback = None

    def callback(record):
        if sub_callback:
            sub_callback(record)
        history.append(record)
        with hpath.open("a") as f:
            f.write(json.dumps(record, default=float) + "\n")

    def checkpoint(state):
        e = state["epoch"]
        if e % save_every and e != target:
            return
        torch.save(dict(state, model=copy.deepcopy(model.state_dict()),
                        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 if sys.platform == "darwin" else 1024) / 2 ** 20),
                   d / f"epoch={e}.pt")
        if snapshots:
            teacher = [t.numpy() for t in state["teacher"]] if family == "jepa" else None
            write_snapshots(name, seed, e, model, history, out, ctx, teacher)
            if e == 120 or (family == "composer" and e == 480):
                verify(name, seed, e, model, history, out)

    val = ctx["roots"]["val"][0]
    if family == "composer":
        sub_callback = composer_monitor(model, val)
        config = dj.JepaConfig(window=TRAIN["window"], segment_length=TRAIN["segment_length"], epochs=target,
                               learning_rate=TRAIN["learning_rate"])
        cp.train_composer(model, x, a, config, objective="nll", snapshot_every=MONITOR_EVERY, alignment=model.experts_trainable,
                          callback=callback, resume=resume, checkpoint=checkpoint)
    elif family in ("sensor", "nll"):
        sub_callback = dc_monitor(model, val, name, ctx)
        xs = sensor_x(name, x, ctx)[0] if family == "sensor" else x
        dc.train(model, xs, a, dc.TrainConfig(**TRAIN, epochs=target), callback=callback, resume=resume, checkpoint=checkpoint)
    else:
        sub_callback = dc_monitor(model, val, name, ctx)
        config = dj.JepaConfig(objective=jx.JEPA_ARMS[name][1], **TRAIN, epochs=target, teacher_half_life=40.0, teacher_lookahead=39)
        dj.train_jepa(model, x, a, config, callback=callback, resume=resume, checkpoint=checkpoint)
    print(f"done {name} seed={seed} epoch={target} train={history[-1]['train_seconds']:.0f}s", flush=True)
    return dict(name=name, seed=seed, epoch=target, rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss0)


def run_task(args):
    name, seed, out, ctx = args
    try:
        return run(name, seed, out, ctx)
    except Exception as error:
        (out / "failures").mkdir(parents=True, exist_ok=True)
        runner.write_json(out / "failures" / f"{name}_seed={seed}.json", dict(error=repr(error), traceback=traceback.format_exc()))
        print(f"FAILED {name} seed={seed}: {error!r}\n{traceback.format_exc()}", flush=True)
        return None


# =========================================================================== controlled resume check on real configs
def resume_check(out, ctx, arms):
    """Per family: 3 epochs uninterrupted vs. 2 epochs, process-level checkpoint to disk, fresh model, resume to 3."""
    res = {}
    for name in arms:
        a_dir, b_dir = out / "resume_check" / "uninterrupted", out / "resume_check" / "resumed"
        for d in (a_dir, b_dir):
            shutil.rmtree(d / "ckpt" / name, ignore_errors=True)
        run(name, 0, a_dir, ctx, target=3, save_every=1, snapshots=False)
        run(name, 0, b_dir, ctx, target=2, save_every=1, snapshots=False)
        run(name, 0, b_dir, ctx, target=3, save_every=1, snapshots=False)
        A = torch.load(a_dir / "ckpt" / name / "seed=0" / "epoch=3.pt", weights_only=False)
        B = torch.load(b_dir / "ckpt" / name / "seed=0" / "epoch=3.pt", weights_only=False)
        same_model = all(torch.equal(A["model"][k], B["model"][k]) for k in A["model"])
        sa, sb = A["optimiser"]["state"], B["optimiser"]["state"]
        same_opt = all(torch.equal(sa[i][k], sb[i][k]) for i in sa for k in sa[i])
        ha = [json.loads(l) for l in (a_dir / "ckpt" / name / "seed=0" / "history.jsonl").read_text().splitlines()]
        hb = [json.loads(l) for l in (b_dir / "ckpt" / name / "seed=0" / "history.jsonl").read_text().splitlines()]
        key = "train_loss"
        same_hist = [h[key] for h in ha] == [h[key] for h in hb]
        same_teacher = True
        if "teacher" in A:
            ta, tb = A["teacher"], B["teacher"]
            if isinstance(ta, dict):
                same_teacher = all(torch.equal(u, v) for u, v in zip(ta["experts"], tb["experts"])) and \
                    all(torch.equal(ta["composer"][k], tb["composer"][k]) for k in ta["composer"])
            else:
                same_teacher = all(torch.equal(u, v) for u, v in zip(ta, tb))
        res[name] = dict(model=same_model, optimiser=same_opt, history=same_hist, teacher=same_teacher, steps=(A["steps"], B["steps"]))
        print(f"resume check {name}: {res[name]}", flush=True)
    runner.write_json(out / "resume_check.json", res)
    return res


# =========================================================================== products of sensory experts
def assemble_products(out, ns_epoch=480):
    """Four-expert product cases in the sensory-eval 'pretrain' format.
      products/ew=E       N, S at their converged budget (ns_epoch); E, W at E (every saved budget)   -- Section 11
      products_same/ew=E  all four experts at E (E <= 960; per-expert convergence incl. N, S)          -- Section 10"""
    ew_epochs = sorted({int(p.stem.split("=")[1]) for p in (out / "sensors").glob("seed=*/east_epoch=*.npy")})
    pre_rows = {s: json.loads((SOURCES["sensory"] / f"level={LEVEL}/seed={s}/steps={STEPS}/pretrain/row.json").read_text())
                for s in SEEDS}
    n = 0
    for fam in ("products", "products_same"):
        for root_name, eval_seed in (("val", VAL_SEED), ("test", TEST_SEED)):
            for E in ew_epochs:
                if (root_name == "test" and E not in MAJOR) or (fam == "products_same" and E > 960):
                    continue
                root = out / root_name / fam / f"ew={E}"
                write_manifest(root, "sensory", eval_seed, E)
                for seed in SEEDS:
                    per_epoch = {s: (ns_epoch if fam == "products" and s in ("north", "south") else E) for s in ss.SENSORS}
                    need = {s: out / "sensors" / f"seed={seed}" / f"{s}_epoch={per_epoch[s]}.npy" for s in ss.SENSORS}
                    if not all(q.exists() for q in need.values()):
                        continue
                    case = root / f"level={LEVEL}" / f"seed={seed}" / f"steps={STEPS}" / "pretrain"
                    if (case / "row.json").exists():
                        continue
                    case.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(case / "pretrained.npz", **{f"{s}_W": np.load(q) for s, q in need.items()})
                    row = dict(seed=seed, steps=STEPS, environment_samples=STEPS, epochs=per_epoch,
                               **{f"{s}_adam_steps": per_epoch[s] * 13 for s in ss.SENSORS},
                               **{f"{s}_clones": pre_rows[seed][f"{s}_clones"] for s in ss.SENSORS})
                    row["adam_steps"] = sum(row[f"{s}_adam_steps"] for s in ss.SENSORS)
                    runner.write_json(case / "row.json", row)
                    n += 1
    print(f"assembled {n} product cases (products: N/S at {ns_epoch}; products_same: all four at E <= 960)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arms", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--resume-check", action="store_true", help="only run the controlled resume check (one arm per family)")
    p.add_argument("--assemble-products", action="store_true")
    p.add_argument("--benchmark", action="store_true", help="single-process cost benchmark (run alone, after training)")
    args = p.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    if args.assemble_products:
        assemble_products(out)
        return
    ctx = context(out)
    if args.benchmark:
        benchmark(out, ctx, args.arms)
        return
    if args.resume_check:
        resume_check(out, ctx, ["nll_srnd_k40", "nll_sora_k40", "sensor_east", "readout_product", "jepa_unrestricted", "jepa_mono"])
        return
    manifest_path = out / "experiment.json"
    previous = json.loads(manifest_path.read_text())["arms"] if manifest_path.exists() else []
    runner.write_json(manifest_path, dict(
        level=LEVEL, steps=STEPS, seeds=args.seeds, arms=sorted(set(previous) | set(args.arms)), configs=CONFIGS, save_every=SAVE_EVERY, major=MAJOR,
        validation_seed=VAL_SEED, test_seed=TEST_SEED, calibration_seed=20000, train=TRAIN, sources={k: str(v) for k, v in SOURCES.items()},
        note="replayed from the original initialisations; historical runs saved no optimiser state"))
    order = {"jepa": 0, "composer": 1, "nll": 2, "sensor": 3}
    tasks = sorted([(n, s, out, ctx) for n in args.arms for s in args.seeds], key=lambda t: (order[CONFIGS[t[0]][0]], t[0], t[1]))
    with ProcessPoolExecutor(args.workers) as ex:
        res = [f.result() for f in as_completed([ex.submit(run_task, t) for t in tasks])]
    print(f"{sum(r is not None for r in res)}/{len(res)} trajectories complete", flush=True)


if __name__ == "__main__":
    main()
