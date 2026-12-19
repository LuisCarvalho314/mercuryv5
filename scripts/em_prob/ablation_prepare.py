"""Dataset-size conditions as nested prefixes of one 36,000-transition training trajectory per (environment, seed).

Sources (one trajectory each, rand_prob 0.8, both sensors, generate_data, 36,001 observations):
  level 23  em_rooms/datasets level=23 steps36001. For seed 0 its first 20,000 rows equal the existing level-23
            training file (steps20000) bit for bit, so the existing 19,999-transition problem
            (em_prob_space_l23/problem_seed=0.npz) and its runs are a prefix (kept as condition L23_n19999, a
            reproducibility check). Symbols, T_true, pi are the existing problem's; T0 = softmax(initial_logits(seed,
            4, 40)) (for seed 0 identical to the existing problem's W0).
  6 x 6     em_rooms/N6/seed={s}/problem.npz (room_prepare.py, 36,000 transitions). The seed-0 36,000 condition is the
            existing smoke-test run (identical data, T0 and implementation): its retained checkpoints, histories and
            evaluations are copied into N6_n36000/seed=0.
  7 x 7, 9 x 5  (--envs N7 R9x5) em_rooms/src36k/{N7|R9x5}/seed={s}/problem.npz: room_prepare.prepare_level at
            level 27 (7 x 7) / 33 (9 x 5, LEVEL.rect_room_level), 36,001 observations, same recipe as 6 x 6
            (vocabulary, ground-truth clones, T0 = softmax(initial_logits(seed, 4, K)), T_true, pi).
A condition of n transitions keeps x[:n+1], a[:n], pos[:n+1]; clones, T0, T_true and pi are unchanged, so the
initial tensor is identical across sizes and arms. Coverage is recomputed for each prefix.
Coverage: per-(action, cell) visit counts N_sa saved in problem.npz; summary and the visitation distributions
(per-cell and per-(action, cell) counts, quantiles) in problem.json.
Output: em_rooms/{L23|N6|N7|R9x5}_n{n}/seed={s}/problem.{npz,json}; copies only, existing results are untouched.

PYTHONPATH=.:src .venv/bin/python scripts/em_prob/ablation_prepare.py --seeds 0 1 2

Clone allocations (--allocations GT2 GT5 U50 U100 --sizes ... --out DIR): DIR/{env}_{allocation}_n{n}/seed={s}/problem.npz is
the existing ground-truth problem of that condition (same sequence, vocabulary, coverage) with GTk = k x the ground-truth
clones of every symbol or Ub = b clones for every symbol, and T0 = softmax(initial_logits(seed, 4, K)) (float32). The
ground-truth-shaped T_true, pi and W0 are left out (no oracle arm).
"""
from __future__ import annotations

import glob
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts"), str(HERE)]
from mercury_runs.algorithms.cscg.prepare import map_to_indices  # noqa: E402
from mercury_runs.infrastructure import paper_precision as pp  # noqa: E402

OUT = ROOT / "results/diagnostics/em_rooms"
L23 = ROOT / "results/diagnostics/em_prob_space_l23"
L23_VOCAB = OUT / "_validation_l23/L23/seed=0/problem.npz"           # obs_uniques built by matched_eval.vocabulary
RETAIN = (0, 50, 100, 250, 500, 1000, 2000, 5000, 10000, 20000)
SIZES = (5000, 10000, 20000, 36000)
ARMS = ("nll", "hl040", "hl080", "hl160", "oracle")


def coverage(P):
    a, pos, x = P["a"], P["pos"], P["x"]; n_cells = len(P["sym_of_pos"]); n_sym = int(np.max(P["clone_obs"])) + 1
    N_sa = np.zeros((4, n_cells), int); np.add.at(N_sa, (a, pos[:-1]), 1)
    cell = N_sa.sum(0); q = [0, .05, .25, .5, .75, .95, 1]
    vis = dict(per_cell=cell.tolist(), per_action_cell=N_sa.tolist(), cell_quantiles=dict(zip(map(str, q), np.quantile(cell, q).tolist())),
               action_cell_quantiles=dict(zip(map(str, q), np.quantile(N_sa, q).tolist())),
               cell_cv=float(cell.std() / cell.mean()), action_cell_cv=float(N_sa.std() / N_sa.mean()))
    return N_sa, vis, dict(state_action_pairs_visited=int((N_sa > 0).sum()), state_action_pairs=int(N_sa.size),
                      fraction_visited=float((N_sa > 0).mean()), min_visits=int(N_sa.min()), median_visits=float(np.median(N_sa)),
                      cells_visited=int((N_sa.sum(0) > 0).sum()), cells=n_cells,
                      distinct_symbol_triples=int(len(np.unique(a * n_sym * n_sym + x[:-1] * n_sym + x[1:]))))


def l23_source(seed):
    from src.maze_environment.generate_data import generate_data
    from mercury_runs.algorithms.cscg.deep_cscg import initial_logits
    generate_data(level=23, seed=seed, rand_prob=0.8, num_steps=36001, valid_trajectories_only=False, random_start=True,
                  output_root=str(OUT / "datasets"), reuse_existing=True,
                  agent_sensors_list=[{"sensor": "cardinal distance", "range": 1}, {"sensor": "cartesian"}])
    P = dict(np.load(L23 / "problem_seed=0.npz")); V = np.load(L23_VOCAB); vocab = V["obs_uniques"]
    W0 = initial_logits(seed, 4, len(P["clone_obs"]), 0.002)
    if seed == 0:
        assert np.array_equal(W0, P["W0"])
    T0 = np.exp(W0 - W0.max(-1, keepdims=True)); T0 /= T0.sum(-1, keepdims=True)
    positions = np.asarray(pp.exact_cartesian_reference_positions(23)); pidx = {tuple(int(v) for v in p): i for i, p in enumerate(positions)}
    files = {k: sorted(glob.glob(str(OUT / f"datasets/level=23/{sub}/*_seed{seed}_p0.8_steps36001_*.parquet")))[-1]
             for k, sub in (("cardinal", "sensor=cardinal distance/range=1"), ("cartesian", "sensor=cartesian"))}
    fr = {k: pl.read_parquet(f) for k, f in files.items()}
    act = fr["cardinal"].select([c for c in fr["cardinal"].columns if c.startswith("action_")]).to_numpy()
    assert np.array_equal(act, fr["cartesian"].select([c for c in fr["cartesian"].columns if c.startswith("action_")]).to_numpy())
    obs = fr["cardinal"].select([c for c in fr["cardinal"].columns if c.startswith("observation_")]).to_numpy()
    car = fr["cartesian"].select([c for c in fr["cartesian"].columns if c.startswith("observation_")]).to_numpy()
    x = map_to_indices(vocab, obs).astype(np.int64); a = act.argmax(1)[1:]
    pos = np.array([pidx[tuple(int(v) for v in c)] for c in car])
    n0 = len(P["x"])
    if seed == 0:
        assert np.array_equal(x[:n0], P["x"]) and np.array_equal(a[:n0 - 1], P["a"]) and np.array_equal(pos[:n0], P["pos"]), \
            "existing level-23 problem is not a prefix of the 36,001-step stream"
    assert np.all(P["sym_of_pos"][pos] == x)
    src = dict(P, x=x, a=a, pos=pos, obs_uniques=vocab, positions=positions, level=23, W0=W0, T0=T0, seed=seed)
    meta = dict(environment="level 23 (8x5 empty room)", sources={k: dict(file=str(Path(f).relative_to(ROOT)),
                sha256=hashlib.sha256(Path(f).read_bytes()).hexdigest()) for k, f in files.items()},
                initial_student=f"softmax(initial_logits({seed}, 4, 40, 0.002))")
    if seed == 0:
        meta["prefix_of_existing_problem"] = dict(existing=str((L23 / "problem_seed=0.npz").relative_to(ROOT)), observations=n0)
    return src, meta


def room_source(N, seed=0):
    d = OUT / f"N{N}/seed={seed}"
    if not (d / "problem.npz").exists():
        from room_prepare import prepare
        prepare(N, seed)
    P = dict(np.load(d / "problem.npz")); meta = json.loads((d / "problem.json").read_text())
    return P, dict(environment=f"{N}x{N} empty room", sources=meta["sources"], full_problem=str((d / "problem.npz").relative_to(ROOT)))


ROOM_LEVELS = {"N7": (27, "7x7 empty room"), "R9x5": (33, "9x5 empty room")}


def level_source(tag, seed):
    from room_prepare import prepare_level
    level, name = ROOM_LEVELS[tag]
    from maze_environment.LEVEL import levels
    assert len(levels[level]) - 2 == int(name.split("x")[1].split()[0]) and len(levels[level][0]) - 2 == int(name.split("x")[0])
    d = prepare_level(level, seed, 36001, OUT / "src36k" / tag / f"seed={seed}", OUT, dict(environment=name))
    P = dict(np.load(d / "problem.npz")); meta = json.loads((d / "problem.json").read_text())
    return P, dict(environment=name, level=level, sources=meta["sources"], full_problem=str((d / "problem.npz").relative_to(ROOT)))


def write_prefix(tag, P, meta, n, seed):
    d = OUT / f"{tag}_n{n}/seed={seed}"; d.mkdir(parents=True, exist_ok=True)
    if (d / "problem.npz").exists():
        return d
    assert len(P["a"]) >= n, (tag, n, len(P["a"]))
    Q = dict(P, x=P["x"][:n + 1], a=P["a"][:n], pos=P["pos"][:n + 1]); N_sa, vis, cov = coverage(Q); Q["N_sa"] = N_sa
    np.savez(d / "problem.npz", **Q)
    co = np.asarray(Q["clone_obs"])
    (d / "problem.json").write_text(json.dumps(dict(meta, transitions=n, observations=n + 1, prefix_of_trajectory=True,
                                                    clones=len(co), clones_per_symbol=np.bincount(co).tolist(),
                                                    action_counts=np.bincount(Q["a"], minlength=4).tolist(), coverage=cov,
                                                    visitation=vis), indent=1))
    return d


def write_allocation(tag, allocation, n, seed, out):
    from mercury_runs.algorithms.cscg.deep_cscg import initial_logits
    src = OUT / f"{tag}_n{n}/seed={seed}"; d = out / f"{tag}_{allocation}_n{n}/seed={seed}"
    if (d / "problem.npz").exists():
        return d
    P = dict(np.load(src / "problem.npz")); gt = np.bincount(P["clone_obs"]); b = int(allocation.strip("GTU"))
    per = np.full(len(gt), b) if allocation[0] == "U" else gt * b; assert (per >= gt).all(), (tag, allocation)
    W = initial_logits(seed, 4, int(per.sum()), 0.002); T0 = np.exp(W - W.max(-1, keepdims=True)); T0 /= T0.sum(-1, keepdims=True)
    for k in ("T_true", "pi", "W0"):
        P.pop(k, None)
    d.mkdir(parents=True, exist_ok=True); P.update(clone_obs=np.repeat(np.arange(len(gt)), per), T0=T0.astype(np.float32))
    np.savez(d / ".problem.tmp.npz", **P); (d / ".problem.tmp.npz").replace(d / "problem.npz")
    (d / "problem.json").write_text(json.dumps(dict(json.loads((src / "problem.json").read_text()), allocation=allocation, clones=int(per.sum()),
                                                    clones_per_symbol=per.tolist(), ground_truth_problem=str((src / "problem.npz").relative_to(ROOT))), indent=1))
    return d


def import_l23_runs(d):
    """19,999-transition level-23 condition = the existing runs: copy the retained checkpoints (originals untouched)."""
    for arm in ARMS:
        src, dst = L23 / "runs" / arm, d / "runs" / arm; dst.mkdir(parents=True, exist_ok=True)
        if (dst / "done.json").exists():
            continue
        for k in RETAIN:
            z = np.load(src / f"iteration={k}.npz"); np.savez(dst / f"iteration={k}.npz", T=z["T"], R=z["R"], iteration=k)
        shutil.copy(src / "history.jsonl", dst / "history.jsonl")
        (dst / "done.json").write_text(json.dumps(dict(iterations=20000, imported_from=str(src.relative_to(ROOT)),
                                                       implementation="em_core.EM (equivalent to EMPacked to 1e-13)"), indent=1))


def import_n6_seed0(d):
    """6x6 seed 0, 36,000 transitions = the existing smoke-test run: copy runs and evaluations (originals untouched)."""
    src = OUT / "N6/seed=0"
    for sub in ("runs", "eval"):
        for arm in ARMS:
            s, t = src / sub / arm, d / sub / arm
            if t.exists():
                continue
            t.mkdir(parents=True)
            for f in s.iterdir():
                if f.name != "latest.npz":
                    shutil.copy(f, t / f.name)


def main():
    import argparse
    p = argparse.ArgumentParser(); p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--envs", nargs="+", default=["L23", "N6"], choices=["L23", "N6", *ROOM_LEVELS])
    p.add_argument("--allocations", nargs="+"); p.add_argument("--sizes", type=int, nargs="+", default=list(SIZES)); p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.allocations:
        for al in args.allocations:
            for seed in args.seeds:
                for n in args.sizes:
                    for tag in args.envs:
                        write_allocation(tag, al, n, seed, args.out.resolve())
        return
    made = []
    for seed in args.seeds:
        for tag in (t for t in args.envs if t in ROOM_LEVELS):
            P, m = level_source(tag, seed)
            for n in SIZES:
                made.append(write_prefix(tag, P, m, n, seed))
        if "L23" not in args.envs and "N6" not in args.envs:
            continue
        src, meta = l23_source(seed)
        for n in SIZES + ((19999,) if seed == 0 else ()):
            made.append(write_prefix("L23", src, meta, n, seed))
        if seed == 0:
            import_l23_runs(OUT / "L23_n19999/seed=0")
        P6, m6 = room_source(6, seed)
        for n in SIZES:
            made.append(write_prefix("N6", P6, m6, n, seed))
        if seed == 0:
            P0 = np.load(OUT / "N6_n36000/seed=0/problem.npz"); F = np.load(OUT / "N6/seed=0/problem.npz")
            assert all(np.array_equal(P0[k], F[k]) for k in ("x", "a", "T0", "clone_obs")), "36,000 prefix differs from the smoke-test problem"
            import_n6_seed0(OUT / "N6_n36000/seed=0")
    for d in made:
        c = json.loads((d / "problem.json").read_text())["coverage"]
        print(d.relative_to(OUT), json.dumps({k: c[k] for k in ("fraction_visited", "min_visits", "median_visits", "cells_visited")}))


if __name__ == "__main__":
    main()
