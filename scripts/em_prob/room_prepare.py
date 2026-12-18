"""Training problem of one (N x N empty room, seed), shared by every arm -> <out>/N{N}/seed={s}/problem.{npz,json}

Data: src/maze_environment/generate_data (the existing dataset generator) at level empty_room_level(N), random start,
policy rand_prob 0.8 (as the level-23 study), collisions kept, 1,000 transitions per open cell (num_steps = 1000 N^2 + 1
observations), both the cardinal-distance range-1 sensor (training observations) and the cartesian sensor (true cells,
oracle only); the two parquet files must carry identical actions and collisions.
Symbols: the evaluator's vocabulary order (run_deep_cscg_experiment.cell_observations + prepare.to_indices, as the
canonical evaluation maps walks). Ground-truth clone allocation: clones per symbol = open cells with that observation,
contiguous per symbol (deep_cscg monolithic layout). Initial tensor: deep_cscg.initial_logits(seed, 4, K) (the
mechanism-study recipe; for level 23 seed 0 it reproduces the stored W0), T0 = softmax(W0).
T_true: deep_cscg_dynamics.cell_transitions with displacements inferred from the empirical counts, checked against
every observed transition; pi: clone -> cell within each symbol in position order (oracle teacher only).
Coverage: visits per (action, cell) of the training transitions, to separate exploration from optimisation.

PYTHONPATH=.:src .venv/bin/python scripts/em_prob/room_prepare.py --N 6 --seed 0
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]
from maze_environment.LEVEL import empty_room_level  # noqa: E402
from mercury_runs.algorithms.cscg import deep_cscg_dynamics as dd  # noqa: E402
from mercury_runs.algorithms.cscg.deep_cscg import initial_logits  # noqa: E402
from mercury_runs.algorithms.cscg.prepare import map_to_indices, to_indices  # noqa: E402
from run_deep_cscg_experiment import cell_observations  # noqa: E402
from src.maze_environment.generate_data import generate_data  # noqa: E402

OUT = ROOT / "results/diagnostics/em_rooms"
RAND_PROB, PER_STATE, KAPPA = 0.8, 1000, 0.002
SENSORS = [{"sensor": "cardinal distance", "range": 1}, {"sensor": "cartesian"}]


def problem_dir(N, seed, out=OUT):
    return Path(out) / f"N{N}" / f"seed={seed}"


def prepare(N, seed, out=OUT):
    return prepare_level(empty_room_level(N), seed, PER_STATE * N * N + 1, problem_dir(N, seed, out), out, dict(N=N))


def prepare_level(level, seed, steps, d, out=OUT, label=None):
    """Problem of any empty-room level with `steps` observations into directory d (prepare() = the N x N case)."""
    d = Path(d); d.mkdir(parents=True, exist_ok=True)
    if (d / "problem.npz").exists():
        return d
    label = dict(label or {})
    generate_data(level=level, seed=seed, rand_prob=RAND_PROB, num_steps=steps, valid_trajectories_only=False,
                  random_start=True, output_root=str(Path(out) / "datasets"), reuse_existing=True, agent_sensors_list=SENSORS)
    files = {}
    for key, sub in (("cardinal", "sensor=cardinal distance/range=1"), ("cartesian", "sensor=cartesian")):
        f = sorted(glob.glob(str(Path(out) / "datasets" / f"level={level}" / sub /
                                 f"*_seed{seed}_p{RAND_PROB}_steps{steps}_allsteps_randomstart_*.parquet")))
        assert len(f) >= 1, (key, f); files[key] = Path(f[-1])
    frames = {k: pl.read_parquet(f) for k, f in files.items()}
    acts = {k: fr.select([c for c in fr.columns if c.startswith("action_")]).to_numpy() for k, fr in frames.items()}
    assert np.array_equal(acts["cardinal"], acts["cartesian"]), "sensor datasets differ in actions"
    assert np.array_equal(frames["cardinal"]["collision"].to_numpy(), frames["cartesian"]["collision"].to_numpy())
    act = acts["cardinal"]; assert np.all(act.sum(1) == 1)
    a = act.argmax(1)[1:]                                                  # source aligned: a[t] causes x[t + 1]
    obs = frames["cardinal"].select([c for c in frames["cardinal"].columns if c.startswith("observation_")]).to_numpy()
    car = frames["cartesian"].select([c for c in frames["cartesian"].columns if c.startswith("observation_")]).to_numpy()
    positions, raw = cell_observations(level); cell_sym, vocabulary = to_indices(raw); n_cells = len(positions)
    x = map_to_indices(vocabulary, obs).astype(np.int64)
    pidx = {tuple(int(v) for v in p): i for i, p in enumerate(np.asarray(positions))}
    pos = np.array([pidx[tuple(int(v) for v in c)] for c in car])
    assert np.array_equal(np.asarray(cell_sym)[pos], x), "observations disagree with the true cells' symbols"
    T_emp = np.zeros((4, n_cells, n_cells)); np.add.at(T_emp, (a, pos[:-1], pos[1:]), 1.)
    T_true = dd.cell_transitions(np.asarray(positions), dd.infer_displacements(T_emp, np.asarray(positions)))
    seen = T_emp.sum(-1) > 0
    assert np.allclose(T_emp[seen] / T_emp[seen].sum(-1, keepdims=True), T_true[seen]), "non-geometric transitions"
    n_sym = len(vocabulary); counts = np.bincount(cell_sym, minlength=n_sym); clone_obs = np.repeat(np.arange(n_sym), counts)
    pi = np.concatenate([np.flatnonzero(np.asarray(cell_sym) == s) for s in range(n_sym)])
    K = len(clone_obs); W0 = initial_logits(seed, 4, K, KAPPA); T0 = np.exp(W0 - W0.max(-1, keepdims=True)); T0 /= T0.sum(-1, keepdims=True)
    N_sa = np.zeros((4, n_cells), int); np.add.at(N_sa, (a, pos[:-1]), 1)
    interior = int(np.argmax(counts))
    np.savez(d / "problem.npz", x=x, a=a, clone_obs=clone_obs, n_sym=n_sym, T0=T0, W0=W0, pos=pos, T_true=T_true,
             sym_of_pos=np.asarray(cell_sym), pi=pi, obs_uniques=np.asarray(vocabulary), positions=np.asarray(positions),
             level=level, seed=seed, N_sa=N_sa, **{k: v for k, v in label.items() if k == "N"})
    meta = dict(**label, seed=seed, level=level, rand_prob=RAND_PROB, observations=len(x), transitions=len(a), cells=n_cells,
                clones=K, clones_per_symbol=counts.tolist(), interior_symbol=interior, interior_cells=int(counts[interior]),
                sources={k: dict(file=str(f.relative_to(ROOT)), sha256=hashlib.sha256(f.read_bytes()).hexdigest())
                         for k, f in files.items()},
                collisions=int(frames["cardinal"]["collision"].sum()), action_counts=np.bincount(a, minlength=4).tolist(),
                coverage=dict(state_action_pairs_visited=int((N_sa > 0).sum()), state_action_pairs=int(N_sa.size),
                              fraction_visited=float((N_sa > 0).mean()), min_visits=int(N_sa.min()),
                              median_visits=float(np.median(N_sa)), cells_visited=int((N_sa.sum(0) > 0).sum()),
                              distinct_symbol_triples=int(len(np.unique(a * n_sym * n_sym + x[:-1] * n_sym + x[1:])))),
                initial_student="deep_cscg.initial_logits(seed, 4, K, 0.002), T0 = softmax(W0)")
    (d / "problem.json").write_text(json.dumps(meta, indent=1))
    return d


def main():
    p = argparse.ArgumentParser(); p.add_argument("--N", type=int, required=True); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(OUT)); args = p.parse_args()
    d = prepare(args.N, args.seed, args.out); print(json.dumps(json.loads((d / "problem.json").read_text())["coverage"]))


if __name__ == "__main__":
    main()
