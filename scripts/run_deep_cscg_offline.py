"""Deep-CSCG under the corrected offline protocol: full-sequence, full-dataset Adam iterations.

Protocol (replaces the TBPTT protocol of Phases 9-14; it is a configuration of the existing trainers, not a new
algorithm): the N = 5000 training prefix is ONE sequence (segment_length = N) and ONE window (window = N - 1), so each
'epoch' of deep_cscg.train / deep_cscg_jepa.train_jepa / deep_cscg_composer.train_composer is exactly one iteration:
filter the whole trajectory causally from the clone prior under the current parameters, score every transition,
back-propagate through all N - 1 transitions (no detachment anywhere), take ONE Adam step. Same objectives, same
parameterisation (softmax logits), same initialisations, learning rate 0.01, Keras-default Adam, no new data.

Checkpoints at iterations 10, 50, 100, 250, 500, 750, 1000 are snapshotted in the established formats (held-out walks,
evaluation seed 10000; calibration seed 20000 inside the evaluators), always as CPU float64 models, so the existing
evaluators run unchanged whatever backend trained the model.

PYTHONPATH=.:src .venv/bin/python scripts/run_deep_cscg_offline.py --output results/diagnostics/deep_cscg_offline_l23 \
    --backend cpu64 --arms mono_gt readout_product
PYTHONPATH=.:src .venv/bin/python scripts/run_deep_cscg_offline.py --output ... --validate-precision
"""
from __future__ import annotations

import argparse
import copy
import json
import resource
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_deep_cscg_convergence as rc  # noqa: E402  (historical construction, contexts and snapshot writers)
import run_deep_cscg_experiment as runner  # noqa: E402
import run_deep_cscg_jepa_experiment as jx  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_jepa as dj  # noqa: E402

LEVEL, STEPS, SEEDS = rc.LEVEL, rc.STEPS, rc.SEEDS
ITERATIONS = 1000
CHECKPOINTS = (10, 50, 100, 250, 500, 750, 1000)
LEARNING_RATE = 0.01
TEST_SEED = rc.TEST_SEED
BACKENDS = {"cpu64": ("cpu", torch.float64), "cpu32": ("cpu", torch.float32), "mps32": ("mps", torch.float32)}
FAMILY_ROOT = dict(nll="nll", jepa="jepa")


def offline_config(family, epochs=ITERATIONS, learning_rate=LEARNING_RATE):
    common = dict(window=STEPS - 1, segment_length=STEPS, epochs=epochs, learning_rate=learning_rate)
    if family == "jepa":
        return dj.JepaConfig(**common)          # teacher semantics unchanged (half-life in Adam steps; see docs)
    return dc.TrainConfig(**common)


def to_backend(model, backend):
    dev, dt = BACKENDS[backend]
    return model.to(dtype=dt).to(device=dev)          # dtype first: MPS cannot hold float64 tensors


def reference_copy(model):
    """CPU float64 copy for snapshots and evaluation."""
    return copy.deepcopy(model).to(device="cpu", dtype=torch.float64)


def sync(backend):
    if BACKENDS[backend][0] == "mps":
        torch.mps.synchronize()


def manifest(root, family, epoch, backend):
    root.mkdir(parents=True, exist_ok=True)
    if (root / "experiment.json").exists():
        return
    m = rc.root_manifest(family, TEST_SEED, epoch)
    m.pop("phase14", None)
    m.update(epochs=epoch, offline=dict(protocol="full-sequence full-dataset Adam iterations (window = N - 1, segment = N)",
                                       iterations=epoch, backend=backend, learning_rate=LEARNING_RATE))
    runner.write_json(root / "experiment.json", m)


# =========================================================================== one trajectory
def run_dc(name, seed, backend, out, ctx):
    family = rc.CONFIGS[name][0]
    base = out / backend
    d = base / "ckpt" / name / f"seed={seed}"; d.mkdir(parents=True, exist_ok=True)
    if (d / "done.json").exists():
        return f"skip {name} seed={seed} {backend}"
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = to_backend(rc.build(name, seed, ctx), backend)
    x, a = rc.stream(seed, ctx)
    cfg = offline_config(family)
    history, teacher_ref = [], {}
    walks, gt, protocol = ctx["roots"]["test"]
    log = (d / "history.jsonl").open("w")

    def callback(record):
        sync(backend)
        record = {k: v for k, v in record.items() if not isinstance(v, (list, dict, np.ndarray))}
        record.update(iterations=record["epoch"], peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)
        history.append(record); log.write(json.dumps(record) + "\n"); log.flush()
        if record["epoch"] in CHECKPOINTS:
            E = record["epoch"]
            ref = reference_copy(model)
            torch.save(ref.state_dict(), d / f"iteration={E}.pt")
            root = base / "test" / FAMILY_ROOT[family] / f"epoch={E}"
            manifest(root, FAMILY_ROOT[family], E, backend)
            case = root / f"level={LEVEL}" / f"seed={seed}" / f"steps={STEPS}" / name
            teacher = None
            if teacher_ref.get("t") is not None:
                teacher = [t.detach().cpu().double().numpy() for t in teacher_ref["t"]]
            rc.snapshot_dc(ref, name, seed, E, history, case, walks, gt, protocol, ctx, teacher)
            runner.write_json(case / "history.json", history)
            print(f"  {backend} {name} seed={seed} it={E} loss={record['train_loss']:.5f} "
                  f"({record['train_seconds']:.0f}s)", flush=True)

    started = time.perf_counter()
    if family == "jepa":
        # the teacher is internal to train_jepa; snapshot it through the checkpoint hook (called after the callback,
        # so the snapshot at iteration E records the teacher from E - 1: rerun snapshot_dc after the hook instead)
        pending = {}

        def cb(record):
            pending["record"] = record

        def ck(state):
            teacher_ref["t"] = state["teacher"]
            callback(pending.pop("record"))
        dj.train_jepa(model, x, a, cfg, callback=cb, checkpoint=ck)
    else:
        dc.train(model, x, a, cfg, callback=callback)
    sync(backend)
    log.close()
    runner.write_json(d / "done.json", dict(arm=name, seed=seed, backend=backend, iterations=ITERATIONS,
                                            adam_steps=history[-1]["adam_steps"], seconds=time.perf_counter() - started,
                                            seconds_per_iteration=(time.perf_counter() - started) / ITERATIONS))
    return f"done {name} seed={seed} {backend} ({time.perf_counter() - started:.0f}s; {history[-1]['adam_steps']} Adam steps)"


def run_task(args):
    name, seed, backend, out = args
    try:
        return run_dc(name, seed, backend, out, rc.context(out / backend))
    except Exception:
        d = out / backend / "failures"; d.mkdir(parents=True, exist_ok=True)
        (d / f"{name}_seed={seed}.txt").write_text(traceback.format_exc())
        return f"FAILED {name} seed={seed} {backend}"


# =========================================================================== precision validation
def full_batch(model, x, a, family):
    """Objective value and gradients at the current parameters (one forward/backward, learning rate 0: no change)."""
    before = [p.detach().clone() for p in model.parameters()]
    h = (dc.train(model, x, a, offline_config(family, epochs=1, learning_rate=0.)) if family != "jepa" else
         dj.train_jepa(model, x, a, offline_config(family, epochs=1, learning_rate=0.)))
    assert all(torch.equal(b, p.detach()) for b, p in zip(before, model.parameters()))
    grads = [p.grad.detach().cpu().double().numpy().ravel() for p in model.parameters() if p.grad is not None]
    return h[-1]["train_loss"], np.concatenate(grads)


def filtering(model, walks):
    """Causal filtering on CPU (log P(x_{t+1} | past) and beliefs) for every held-out walk."""
    rs = [dc.filter_walk(model, w[0], w[1]) for w in walks]
    lp = np.concatenate([r["log_p"] for r in rs])
    beliefs = [np.concatenate([b for b in r["expert_beliefs"]] + ([r["top_beliefs"]] if r["top_beliefs"] is not None else []),
                              axis=-1) for r in rs]
    return lp, beliefs


def support_leak(model, walks, beliefs):
    """Belief mass outside C(x_t) (structural zeros of the deterministic emissions) for every layer."""
    worst = 0.
    for w, b in zip(walks, beliefs):
        masks = [e.clone_obs.numpy()[None, :] == np.asarray(w[0])[:, None] for e in model.experts]
        if model.output is not None:
            masks.append(model.output.clone_obs.numpy()[None, :] == np.asarray(w[0])[:, None])
        m = np.concatenate(masks, axis=-1)
        worst = max(worst, float((b * ~m).sum(-1).max()))
    return worst


def validate_precision(out, arms=("mono_gt", "readout_product"), seed=0):
    ctx = rc.context(out / "cpu64")
    x, a = rc.stream(seed, ctx)
    walks = ctx["roots"]["test"][0]
    records = []
    for name in arms:
        family = rc.CONFIGS[name][0]
        for E in (0,) + CHECKPOINTS:
            m64 = rc.build(name, seed, ctx)
            if E:
                p = out / "cpu64" / "ckpt" / name / f"seed={seed}" / f"iteration={E}.pt"
                if not p.exists():
                    continue
                m64.load_state_dict(torch.load(p))
            torch.set_num_threads(1)
            l64, g64 = full_batch(m64, x, a, family)
            lp64, b64 = filtering(m64, walks)
            rec = dict(arm=name, seed=seed, iteration=E, loss_f64=l64)
            for backend in ("cpu32", "mps32"):
                mb = to_backend(copy.deepcopy(m64), backend)
                lb, gb = full_batch(mb, x, a, family)
                rec[f"{backend}_loss_rel_err"] = abs(lb - l64) / abs(l64)
                rec[f"{backend}_grad_rel_err"] = float(np.linalg.norm(gb - g64) / np.linalg.norm(g64))
                rec[f"{backend}_grad_cosine"] = float(gb @ g64 / np.linalg.norm(gb) / np.linalg.norm(g64))
                rec[f"{backend}_grad_finite"] = bool(np.isfinite(gb).all())
            m32 = copy.deepcopy(m64).to(dtype=torch.float32)
            lp32, b32 = filtering(m32, walks)
            rec.update(filter_logp_max_abs_diff=float(np.abs(lp32 - lp64).max()),
                       filter_nll_bits_diff=float((lp64.mean() - lp32.mean()) / np.log(2)),
                       filter_belief_l1_max=float(max(np.abs(p - q).sum(-1).max() for p, q in zip(b32, b64))),
                       filter_finite_f32=bool(np.isfinite(lp32).all() and all(np.isfinite(b).all() for b in b32)),
                       support_leak_f64=support_leak(m64, walks, b64), support_leak_f32=support_leak(m32, walks, b32),
                       min_transition_prob_f64=float(min(e.log_T().exp().min() for e in list(m64.experts) +
                                                         ([m64.output] if m64.output is not None else []))),
                       min_transition_prob_f32=float(min(e.log_T().exp().min() for e in list(m32.experts) +
                                                         ([m32.output] if m32.output is not None else []))))
            records.append(rec)
            print(json.dumps({k: (round(v, 8) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
    runner.write_json(out / "precision_validation.json", records)


# =========================================================================== backend timing
def time_backends(out, arms=("mono_gt", "readout_product"), seed=0, iterations=5):
    ctx = rc.context(out / "cpu64")
    x, a = rc.stream(seed, ctx)
    rows = []
    for name in arms:
        family = rc.CONFIGS[name][0]
        for backend in BACKENDS:
            torch.set_num_threads(1)
            m = to_backend(rc.build(name, seed, ctx), backend)
            dc.train(m, x, a, offline_config(family, epochs=1)) if family != "jepa" else dj.train_jepa(m, x, a, offline_config(family, epochs=1))
            sync(backend)
            t = time.perf_counter()
            h = (dc.train(m, x, a, offline_config(family, epochs=iterations)) if family != "jepa" else
                 dj.train_jepa(m, x, a, offline_config(family, epochs=iterations)))
            sync(backend)
            per = (time.perf_counter() - t) / iterations
            rows.append(dict(arm=name, backend=backend, seconds_per_iteration=per, adam_steps_per_iteration=h[-1]["adam_steps"] / iterations,
                             iterations_timed=iterations, warmup_iterations=1))
            print(rows[-1], flush=True)
    runner.write_json(out / "backend_timing.json", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--backend", default="cpu64", choices=list(BACKENDS))
    p.add_argument("--arms", nargs="+", default=["mono_gt", "readout_product"])
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--validate-precision", action="store_true")
    p.add_argument("--time-backends", action="store_true")
    args = p.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    if args.validate_precision:
        return validate_precision(out)
    if args.time_backends:
        return time_backends(out)
    rc.context(out / args.backend)                          # build walk caches once before forking
    tasks = [(n, s, args.backend, out) for n in args.arms for s in args.seeds]
    with ProcessPoolExecutor(args.workers, max_tasks_per_child=1) as ex:
        for msg in ex.map(run_task, tasks):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
