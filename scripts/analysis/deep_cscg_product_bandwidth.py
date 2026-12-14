"""Initialisation statistics of the continuous composer's evidence: concatenated versus Cartesian-product input.

Measured before training, on the level-23 training stream (first N observations), with the untrained experts,
composer and prototypes of each seed. Used only to decide whether a bandwidth-matched product arm is needed and
to set its sigma^2 (log-evidence contrasts scale exactly as 1/sigma^2 at fixed beliefs and prototypes).

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_product_bandwidth.py --seeds 0 1 2 --steps 5000 \
    --output results/diagnostics/deep_cscg_pcomposer_bandwidth
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import run_deep_cscg_experiment as runner  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_composer as cp  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_jepa as dj  # noqa: E402
from mercury_runs.algorithms.cscg.prepare import to_indices  # noqa: E402

SIGMA2 = 0.5


def statistics(model, x, a, seed, n_pairs=20000):
    comp = model.composer
    walk = dict(x=x, a=a)
    with torch.no_grad():
        r = cp.composer_walk(model, x, a)
        H = [torch.log(torch.as_tensor(h)).clamp_min(-1e10) for h in r["expert_filtered"]]
        h = comp.features(H[0], H[1]).numpy()
        mu = comp.mu().numpy()
    out = dict(input_dim=int(h.shape[1]), input_norm=float(np.linalg.norm(h, axis=1).mean()),
               prototype_norm=float(np.linalg.norm(mu, axis=1).mean()))
    rng = np.random.default_rng(seed)
    counts = np.bincount(comp.clone_obs.numpy(), minlength=comp.n_obs)
    d2 = []
    for o in np.nonzero(counts > 1)[0]:
        idx = np.nonzero(x == o)[0]
        if len(idx) < 2:
            continue
        i, j = rng.choice(idx, n_pairs), rng.choice(idx, n_pairs)
        d2.append(((h[i] - h[j]) ** 2).sum(1))
    out["within_obs_sq_distance"] = float(np.concatenate(d2).mean())
    # distance from beliefs to their own class prototypes (what the evidence measures)
    pobs = comp.proto_obs.numpy()
    keep = counts[x] > 1
    dd = ((h[keep][:, None] - mu[None]) ** 2).sum(-1)
    own = pobs[None] == x[keep][:, None]
    out["belief_prototype_sq_distance"] = float(dd[own].mean())
    out.update({f"init_{k}": v for k, v in cp.evidence_diagnostics(model, [walk]).items()})
    # gradient magnitudes of the NLL objective on the first TBPTT window of every 500-step segment
    spans = dc.segments(len(x), 500)
    X = torch.as_tensor(np.stack([x[s:e] for s, e in spans])); A = torch.as_tensor(np.stack([a[s:e - 1] for s, e in spans]))
    model.zero_grad()
    log_f = dj.init_beliefs(model.experts_model, X[:, 0])
    log_c = comp.init(log_f[0], log_f[1], X[:, 0], comp.params())
    cp.nll_window_loss(model, log_f, log_c, X, A, 0, 40)[0].backward()
    for g, ps in model.parameter_groups().items():
        out[f"init_nll_grad_{g}"] = float(torch.sqrt(sum((p.grad ** 2).sum() for p in ps)))
    model.zero_grad()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--level", type=int, default=23)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--rand-prob", type=float, default=0.8)
    p.add_argument("--source-steps", type=int, default=20000)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    positions, raw = runner.cell_observations(args.level)
    cell_obs, vocabulary = to_indices(raw)
    capacity = dc.capacity_table(cell_obs, positions, len(vocabulary), 4)
    gt = np.asarray(capacity["gt_clones"]); half = np.ceil(gt / 2).astype(int)
    kw = dict(clone_counts=gt.tolist(), proto_counts=half.tolist(), sigma2=SIGMA2)
    rows = []
    for seed in args.seeds:
        sx, sa, _ = runner.training_stream(args.level, seed, args.rand_prob, args.source_steps, vocabulary)
        x, a = np.asarray(sx[:args.steps]), np.asarray(sa[:args.steps - 1])
        for kind in ("gaussian_obs", "gaussian_obs_prod"):
            m = cp.ComposerModel(len(vocabulary), 4, seed, capacity["expert_clones"], kind, **kw)
            rows.append(dict(seed=seed, kind=kind, sigma2=SIGMA2, **statistics(m, x, a, seed)))
            print(rows[-1], flush=True)
    keys = [k for k in rows[0] if k not in ("seed", "kind", "sigma2")]
    mean = {kind: {k: float(np.mean([r[k] for r in rows if r["kind"] == kind])) for k in keys}
            for kind in ("gaussian_obs", "gaussian_obs_prod")}
    ratio = mean["gaussian_obs_prod"]["init_llr_range_nats"] / mean["gaussian_obs"]["init_llr_range_nats"]
    matched = SIGMA2 * ratio
    summary = dict(rows=rows, mean=mean, llr_ratio_product_over_concat=ratio, matched_sigma2=matched,
                   rule="sigma2_product = 0.5 x mean initial within-class prototype LLR range (product, sigma2 0.5) / "
                        "the same for the concatenation composer; LLR scales exactly as 1/sigma2 at initialisation")
    (args.output / "bandwidth.json").write_text(json.dumps(summary, indent=2))
    L = ["# Initial evidence statistics: concatenated vs Cartesian-product composer input\n",
         f"Level {args.level}, training stream (first {args.steps} observations), seeds {args.seeds}, untrained models, "
         f"sigma^2 = {SIGMA2}. Mean over seeds.\n", "| statistic | concatenation | product | product / concat |", "| --- | --- | --- | --- |"]
    for k in keys:
        c, q = mean["gaussian_obs"][k], mean["gaussian_obs_prod"][k]
        L.append(f"| {k} | {c:.4g} | {q:.4g} | {q / c if c else float('nan'):.3g} |")
    L.append(f"\nMatched product bandwidth (same initial within-class LLR range): sigma^2 = 0.5 x {ratio:.4f} = **{matched:.4g}**")
    (args.output / "bandwidth.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
