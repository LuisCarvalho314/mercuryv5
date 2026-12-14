"""Training-only temperature matching for the factorisable control of the log-space interaction arms.

For each trained jepa_logint_l<L> model: filter its own training trajectory (the N training steps), form the student
one-step predictions p_k = f_k T_k[a], and compute H_L = mean entropy of F_L(p1, p2) and H_0 = mean entropy of
p1 (x) p2. tau is the temperature at which the factorisable tempered product of the same predictions has mean entropy
H_L. No held-out data and no transition-fidelity measure is used.

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_logint_temperature.py --run results/diagnostics/deep_cscg_logint_l23_v1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
import deep_cscg_dynamics_eval as dyn  # noqa: E402
import run_deep_cscg_experiment as runner  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg as dc  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_logint as li  # noqa: E402
from mercury_runs.algorithms.cscg.prepare import to_indices  # noqa: E402
from mercury_runs.algorithms.cscg.torch_gradient import NEG_INF  # noqa: E402


def main():
    p = argparse.ArgumentParser(); p.add_argument("--run", type=Path, required=True); p.add_argument("--steps", type=int, default=5000)
    args = p.parse_args(); run = args.run.resolve()
    m = json.loads((run / "experiment.json").read_text())
    match, stats = {}, []
    for level in m["levels"]:
        positions, raw = runner.cell_observations(level); cell_obs, vocabulary = to_indices(raw)
        capacity = dc.capacity_table(cell_obs, positions, len(vocabulary), 4)
        for seed in m["seeds"]:
            x, a, _ = runner.training_stream(level, seed, m["rand_prob"], m["source_steps"] or max(2000, args.steps), vocabulary)
            x, a = x[:args.steps], a[:args.steps - 1]
            for lam in ("0.1", "0.5", "1.0"):
                case = run / f"level={level}" / f"seed={seed}" / f"steps={args.steps}" / f"jepa_logint_l{lam}"
                if not (case / "row.json").exists():
                    continue
                model = dyn.build_model("readout_product", np.load(case / "tensors.npz"), capacity, len(vocabulary), seed)
                f = dc.filter_walk(model, x, a)
                lp = [torch.log(torch.as_tensor(np.einsum("tk,tkl->tl", f["expert_beliefs"][k][:-1],
                                                          model.experts[k].log_T().exp().detach().numpy()[a]))).clamp_min(NEG_INF)
                      for k in range(2)]
                with torch.no_grad():
                    H_lam = float(li.entropy(li.log_compose(lp[0], lp[1], float(lam)), (-2, -1)).mean())
                    H_0 = float(li.entropy(li.log_compose(lp[0], lp[1], 0.), (-2, -1)).mean())
                tau = li.temperature_for_entropy(lp[0], lp[1], H_lam)
                match.setdefault(str(level), {}).setdefault(str(seed), {})[f"jepa_temp_l{lam}"] = tau
                stats.append(dict(level=level, seed=seed, interaction=float(lam), coupled_entropy_bits=H_lam / np.log(2),
                                  product_entropy_bits=H_0 / np.log(2), entropy_ratio=H_lam / H_0, tau=tau))
                print(stats[-1], flush=True)
    (run / "temperature_match.json").write_text(json.dumps(match, indent=1))
    (run / "temperature_match_stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
