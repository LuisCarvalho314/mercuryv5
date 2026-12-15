"""Model-quality landscapes: the established evaluators on parameter points of the fixed joint PCA plane.

Points come from scripts/jax_landscape_guidance.py --stage points (grid points on the plane, PCA projections of every
checkpoint and the actual checkpoints). Each point is exported exactly as the mechanism study exports a checkpoint
(rc.snapshot_dc -> row.json: canonical top_* metrics, held-out NLL, position information) and evaluated with the
canonical dynamics evaluator (deep_cscg_dynamics_eval.evaluate_case: canonical / held-out / soft action TV with and
without self-transitions, edge F1, purity, node recall, open-loop prediction at horizons 1, 2, 4, 8), on the same
held-out walks (evaluation seed of the mechanism study) and calibration walks. The only change: runner.canonical also
reports the action edge precision and recall that the canonical evaluation already computes next to edge F1.

PYTHONPATH=.:src .venv/bin/python scripts/landscape_metric_grid.py --name coarse --workers 6
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

import deep_cscg_convergence_eval as ce  # noqa: E402
import deep_cscg_dynamics_eval as dyn  # noqa: E402
import run_deep_cscg_convergence as rc  # noqa: E402
import run_deep_cscg_experiment as runner  # noqa: E402
import run_jepa_mechanism as rjm  # noqa: E402,F401  (registers the mechanism-study arm aliases)
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.infrastructure.paper_precision import (  # noqa: E402
    compute_fixed_map_precision_details, compute_purity_from_cooccurrence, compute_transition_statistics,
    evaluate_transition_structure_canonical)

GD = ROOT / "results/diagnostics/jepa_landscape_l23/evolution/guidance"
ARM, SEED, LEVEL, STEPS = "nll_student", 0, 23, 5000


def canonical(T_hat, decoded, truths, gt_actions, gt, protocol):
    """runner.canonical + edge precision / recall (same evaluation object)."""
    C, H, N = compute_transition_statistics(decoded_walks=decoded, true_walks=truths, action_walks=gt_actions,
                                            n_learned=T_hat.shape[1], n_true=gt["n_true"], n_actions=T_hat.shape[0])
    result = evaluate_transition_structure_canonical(T_hat=T_hat, T_true=gt["T_GT"], cooccurrence=C, action_source_cooccurrence=H,
                                                     source_action_counts=N, edge_thresholds=protocol.edge_thresholds)
    used = C.sum(axis=1) > 0; pm = result.primary_metrics()
    details = compute_fixed_map_precision_details(
        inferred_states=np.concatenate(decoded), ground_truth_states=np.concatenate(truths), metric_name="latent_precision",
        inferred_state_count=T_hat.shape[1], ground_truth_state_count=gt["n_true"])
    return dict(action_tv=result.tv_occupancy, nonself_tv=result.tv_non_self_loop_occupancy, edge_f1=pm["action_probability_edge_f1"],
                edge_precision=pm["action_probability_edge_precision"], edge_recall=pm["action_probability_edge_recall"],
                purity=compute_purity_from_cooccurrence(C) / 100, node_recall=details["latent_recall"],
                state_coverage=len(np.unique(result.alignment[used])) / gt["n_true"], clone_utilisation=float(used.mean()))


runner.canonical = canonical
CTX = None


def _init(out):
    global CTX
    torch.set_num_threads(1); CTX = rc.context(rjm.OUT / "ctx")


def export_one(job):
    root, E, W = job
    case = root / f"epoch={E}" / f"level={LEVEL}" / f"seed={SEED}" / f"steps={STEPS}" / ARM
    if (case / "row.json").exists():
        return "skip"
    try:
        rc.write_manifest(root / f"epoch={E}", "nll", rc.TEST_SEED, E)
        model = dc.DeepCSCG("monolithic", len(CTX["vocabulary"]), 4, SEED, mono_clones=CTX["capacity"]["gt_clones"])
        with torch.no_grad():
            model.output.W.copy_(torch.as_tensor(W))
        walks, gt, protocol = CTX["roots"]["test"]
        rc.snapshot_dc(model, ARM, SEED, E, [dict(epoch=E, adam_steps=0, train_seconds=0.)], case, walks, gt, protocol, CTX)
        return "ok"
    except Exception as error:
        import traceback
        return f"FAILED {E} {error!r}\n{traceback.format_exc()}"


def main():
    p = argparse.ArgumentParser(); p.add_argument("--name", default="coarse"); p.add_argument("--workers", type=int, default=6)
    args = p.parse_args(); torch.set_num_threads(1)
    Z = np.load(GD / f"points_{args.name}.npz"); Ws, labels = Z["W"], [str(s) for s in Z["labels"]]
    root = GD / "metric_grid" / args.name / "mech"; root.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(None,)) as ex:
        res = [f.result() for f in as_completed([ex.submit(export_one, (root, E, Ws[E])) for E in range(len(Ws))])]
    bad = [r for r in res if r not in ("ok", "skip")]; print(f"export {len(res)} ({len(bad)} failed)", flush=True)
    for b in bad[:3]:
        print(b)
    jobs = [j for j in ce.dc_tasks(root, (ARM,)) if j[0] is dyn.evaluate_case]
    print(f"{len(jobs)} dynamics jobs", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        done = [f.result() for f in as_completed([ex.submit(ce.call, j) for j in jobs])]
    print(f"{sum(d is not None for d in done)}/{len(done)} evaluated", flush=True)
    rows = []
    for E, lab in enumerate(labels):
        base = root / f"epoch={E}"
        r = {"label": lab, "a": float(Z["coords"][E, 0]), "b": float(Z["coords"][E, 1])}
        f1 = base / f"level={LEVEL}" / f"seed={SEED}" / f"steps={STEPS}" / ARM / "row.json"
        f2 = base / "dynamics" / f"level={LEVEL}" / f"seed={SEED}" / f"steps={STEPS}" / ARM / "case.json"
        for f in (f1, f2):
            if f.exists():
                r.update({k: v for k, v in json.loads(f.read_text()).items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
        rows.append(r)
    (GD / f"metrics_{args.name}.json").write_text(json.dumps(rows))
    print("wrote", GD / f"metrics_{args.name}.json", len(rows))


if __name__ == "__main__":
    main()
