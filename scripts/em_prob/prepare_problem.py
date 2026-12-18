"""Build the 20k-step level-23 offline EM problem by extending the existing 5,000-observation mechanism problem.

The mechanism problem (results/diagnostics/jepa_mechanism_l23/problems/nll_seed=0.npz) is the 5,000-observation
prefix of the seed-0 p0.8 20,000-step training stream. Here the whole stream (20,000 observations, 19,999
transitions) is indexed in the SAME symbol vocabulary, its prefix is checked against the problem bit for bit, the
physical cell path is recovered by rolling the exact ground-truth dynamics (jax_oracle_teacher.true_cells) forward
from the known first cell, and every observation is checked against the cell's symbol (oracle data validity).

Output: <out>/problem_seed=0.npz with x, a, clone_obs, n_sym, T0 (= softmax(W0), the Adam arms' initial student),
pos (cell path), T_true [A, cells, cells], sym_of_pos, pi (fixed clone -> cell map of the oracle teacher).

.venv/bin/python scripts/em_prob/prepare_problem.py --out results/diagnostics/em_prob_space_l23
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
MECH = ROOT / "results/diagnostics/jepa_mechanism_l23/problems"
POS = ROOT / "results/diagnostics/jepa_landscape_l23/evolution/train_positions.npz"
DELTAS = ((-1, 0), (0, 1), (1, 0), (0, -1))          # as scripts/jax_oracle_teacher.py


def main():
    p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    P = dict(np.load(MECH / f"nll_seed={args.seed}.npz"))
    f = sorted(glob.glob(str(ROOT / f"datasets/level=23/sensor=cartesian/*_seed{args.seed}_p0.8_steps20000_*.parquet")))
    assert len(f) == 1, f
    fr = pl.read_parquet(f[0])
    obs = fr.select([c for c in fr.columns if c.startswith("observation_")]).to_numpy()
    act = fr.select([c for c in fr.columns if c.startswith("action_")]).to_numpy()
    assert np.all(act.sum(1) == 1)
    a_in = act.argmax(1)                                 # incoming action of row t (row 0's is ignored)
    a = a_in[1:]                                         # source aligned: a[t] causes x[t + 1]
    raw = [tuple(int(v) for v in o) for o in obs]      # cartesian sensor: one raw value per cell, many-to-one onto symbols
    n5 = len(P["x"])
    sym = {}
    for t in range(n5):                                  # vocabulary from the prefix: raw symbol -> problem index
        assert sym.setdefault(raw[t], int(P["x"][t])) == int(P["x"][t]), "inconsistent symbol mapping"
    assert len(set(sym.values())) == int(P["n_sym"]), "prefix does not cover the symbol vocabulary"
    assert set(raw) <= set(sym), "the extension visits a raw observation (cell) unseen in the prefix"
    x = np.array([sym[r] for r in raw])
    prefix_x, prefix_a = bool(np.array_equal(x[:n5], P["x"])), bool(np.array_equal(a[:n5 - 1], P["a"]))
    assert prefix_x and prefix_a, "the 5k problem is not a prefix of this stream"
    D = np.load(POS); C = D["positions"]; sym_of_pos = D["sym_of_pos"]; idx = {tuple(c): i for i, c in enumerate(C)}
    T_true = np.zeros((4, len(C), len(C)))
    for k, (dr, dc) in enumerate(DELTAS):
        for i, (r, c) in enumerate(C):
            T_true[k, i, idx.get((r + dr, c + dc), i)] = 1.
    pos = np.empty(len(x), int); pos[0] = D["pos"][0]
    for t in range(len(a)):
        pos[t + 1] = int(T_true[a[t], pos[t]].argmax())
    assert np.array_equal(pos[:n5], D["pos"]), "rolled cell path disagrees with the stored 5k path"
    valid = bool(np.all(sym_of_pos[pos] == x))
    assert valid, "observations disagree with the ground-truth cell symbols"
    clone_obs = np.asarray(P["clone_obs"])
    pi = np.full(len(clone_obs), -1)
    for s in np.unique(clone_obs):
        cs, ps = np.flatnonzero(clone_obs == s), np.flatnonzero(sym_of_pos == s); assert len(cs) == len(ps); pi[cs] = ps
    W0 = P["W0"]; T0 = np.exp(W0 - W0.max(-1, keepdims=True)); T0 /= T0.sum(-1, keepdims=True)
    np.savez(out / f"problem_seed={args.seed}.npz", x=x, a=a, clone_obs=clone_obs, n_sym=int(P["n_sym"]), T0=T0, W0=W0,
             pos=pos, T_true=T_true, sym_of_pos=sym_of_pos, pi=pi)
    meta = dict(source=str(Path(f[0]).relative_to(ROOT)), sha256=hashlib.sha256(Path(f[0]).read_bytes()).hexdigest(),
                observations=len(x), transitions=len(a), prefix_matches_mechanism_problem=prefix_x and prefix_a,
                prefix_length=n5, observations_match_true_cells=valid, cells=len(C), clones=len(clone_obs),
                clones_per_symbol=np.bincount(clone_obs).tolist(), action_counts=np.bincount(a, minlength=4).tolist(),
                collisions=int(fr["collision"].sum()), initial_student="softmax(W0) of the mechanism problem (Adam arms' init)")
    (out / f"problem_seed={args.seed}.json").write_text(json.dumps(meta, indent=1)); print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
