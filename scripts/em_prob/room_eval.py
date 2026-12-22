"""Training-matched canonical evaluation-v5 of one (room, seed, arm) run -> <problem dir>/eval/<arm>/

Unchanged existing evaluators (as matched_eval.py / heldout_loo.py on level 23, parameterised by the room level):
  walks + truth   cscg_distillation_matched_eval.level_context, 100 walks x 10,000 steps, rand_prob 0.8, seed 0
                  (cache shared by every run of a room: <out>/evaluation)
  decoder         the arm's training-matched decoder:
                    nll                     evaluate_v5.evaluate_frozen_cscg_snapshot, batch = training transitions
                                            (the training sequence length; walks longer than it are split)
                    hlXXX, oracle           cscg_distillation_matched_eval.fixed_lag_decode, lag 1 (predictive student)
  metrics         evaluate_v5._evaluate_metrics + cscg_distillation_canonical_report.canonical_metrics:
                  canonical S_TV^A, non-self and macro similarity (1 - tv_macro), held-out NLL (bits/symbol),
                  clone purity (latent_precision), clone utilisation; interior purity = the same
                  compute_fixed_map_precision_details restricted to timesteps in interior cells
  held-out        (final checkpoint) leave-one-walk-in: deep_cscg_dynamics_eval.cell_metrics' heldout_hard on the
                  other 99 walks for each calibration walk (heldout_loo.py, unchanged definition), decodes reused
  consolidation   (matched decoder, every checkpoint -> consolidation.json, beside the unchanged canonical.json) how many clones
                  stand for a cell, and the similarity corrected for duplicated clones: see consolidation()
Every retained checkpoint of the run is evaluated (canonical); the decoded walks of the final checkpoint are cached.
Cross-inference (frozen parameters, same walks and metrics): every run is also decoded with the other family's
existing decoder -- 'full' = the conventional full-walk posterior marginal (evaluate_frozen_cscg_snapshot), 'lag1' =
the asymmetric carried-filter fixed-lag-1 marginal -- written to eval/<arm>/cross_decoder=<d>/ (same files). The
matched result stays in eval/<arm>/.
Several runs (--problem d1 d2 ... --arm a1 a2 ...) of one room and clone layout are evaluated in one process: every
retained checkpoint is an independent model; checkpoints of any seed, size and arm are decoded together in bounded
batches (--model-batch, --walk-batch; JAX backend), then scored one by one by the unchanged code and written to their own
run's files. A failing run is reported and does not affect the others. Unfinished runs: available checkpoints only.

PYTHONPATH=.:src .venv/bin/python scripts/em_prob/room_eval.py --problem <dir> --arm nll
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]
from mercury_runs.algorithms.cscg import deep_cscg_dynamics as dd  # noqa: E402
from mercury_runs.algorithms.cscg.prepare import import_cscg_module, map_to_indices  # noqa: E402
from mercury_runs.infrastructure import paper_precision as pp  # noqa: E402
from scripts.analysis import cscg_distillation_matched_eval as dm  # noqa: E402
from scripts.analysis import evaluate_v5 as v5  # noqa: E402
from scripts.analysis.cscg_distillation_canonical_report import canonical_metrics  # noqa: E402
from scripts.analysis.deep_cscg_dynamics_eval import hard_source_weights, row_normalise, soft_cooccurrence  # noqa: E402

BUDGET = (100, 10_000, 0.8, 10_000)          # walks, steps, rand_prob, evaluation seed (training streams use seeds 0-9)
CHMM = import_cscg_module(ROOT if (ROOT / "external/naturecomm_cscg").exists() else ROOT.parents[2])   # clone: <repo>/external; worktree: main checkout


def walk_context(level, out):
    walks, gt, source = dm.level_context(level, Path(out) / "evaluation", None, BUDGET)
    return walks, gt, source


MATCHED = {"nll": "full"}                                  # every other arm (hlXXX, oracle): lag1


BACKEND, _DECODERS, BATCH = "numba", {}, dict(model_batch=1, walk_batch=25, dtype="float64")
DEVICE = "cpu"                                                              # --backend jax: same decoders through WalkDecoder (float64)


def walk_decoder(n_clones):
    """JAX decoder of one clone layout (compiled once per layout and sequence length)."""
    key = tuple(n_clones)
    if key not in _DECODERS:
        if DEVICE == "gpu":                                  # Apple GPU through the jax-mps plugin (float32 only)
            assert BATCH["dtype"] == "float32", "the GPU backend has no float64"
            os.environ["JAX_PLATFORMS"] = "mps"
        import importlib.util
        if importlib.util.find_spec("jax") is None:          # legacy layout: JAX lives in .venv-jax / .venv-jaxmps (unified uv env: installed)
            site = str(next((ROOT / (".venv-jax" if DEVICE == "cpu" else ".venv-jaxmps") / "lib").glob("python3.*")) / "site-packages")
            if site not in sys.path:
                sys.path.append(site)                        # every other package stays the project's
        sys.path.insert(0, str(HERE)); import em_core  # noqa: F401  (sets the CPU / threading flags before JAX starts)
        from jax_landscape_projection import WalkDecoder
        _DECODERS[key] = WalkDecoder(n_clones, **BATCH, cache_dir=ROOT / "results/diagnostics/em_rooms/jax_cache")
    return _DECODERS[key]


_INDEXED = {}


def indexed_walks(P, walks):
    """(x, incoming) index sequences of the walks; built once per vocabulary and shared by every model."""
    key = (id(walks), np.asarray(P["obs_uniques"]).tobytes())
    if key not in _INDEXED:
        _INDEXED[key] = [(map_to_indices(P["obs_uniques"], np.asarray(x)).astype(np.int64), map_to_indices(np.eye(4), np.asarray(a)).astype(np.int64))
                         for x, a in zip(walks["filtered_obs_per_walk"], walks["filtered_actions_per_walk"])]
    return _INDEXED[key]


def decode_models(Ts, decoder, P, walks, n_train):
    """Raw decodes of several models in the form decode(pre=...) consumes (full: the decoder's training-length batches)."""
    seqs = indexed_walks(P, walks)
    if decoder == "full":
        seqs = [(b.observations, b.actions) for x, a in seqs for b in v5.iter_training_matched_batches(x, a, batch_size=n_train)]
    return walk_decoder(np.bincount(P["clone_obs"]).astype(np.int64)).models(Ts, seqs, None if decoder == "full" else 1)


def matched_decoder(arm):
    return MATCHED.get(arm, "lag1")


def decode(T, decoder, P, walks, n_train, pre=None):
    n_clones = np.bincount(P["clone_obs"]).astype(np.int64); obs_u, act_u = P["obs_uniques"], np.eye(4)
    assert decoder in ("full", "lag1"), decoder
    if decoder == "full":
        snap = dict(T=T, n_clones=n_clones, obs_uniques=obs_u, action_uniques=act_u, meta=dict(observed_samples=n_train))
        dec, fit, inference = v5.evaluate_frozen_cscg_snapshot(snapshot=snap, walk_data=walks, batch_size=n_train,
                                                               pseudocount=2e-3, seed=0, chmm_mod=CHMM,
                                                               sequence_decoder=(lambda *_: pre) if pre is not None else walk_decoder(n_clones) if BACKEND == "jax" else None)
        assert not dec["failures"], dec["failures"][:3]
        inference.update(decoder_role="training_matched", effective_batch_size=n_train)
        return dec["decoded_walks"], fit, inference, v5.EvaluationV5Protocol(**{
            k: getattr(dm.protocol_for(int(P["level"]), 1, *BUDGET), k) for k in v5.EvaluationV5Protocol.__dataclass_fields__
            if k not in ("schema_version", "protocol_name", "decoder", "decoder_configuration_source", "online_inference_mode",
                         "inference_state_initialisation", "inference_state_reset_policy", "batch_size_source",
                         "batch_overlap_samples", "batch_construction", "posterior_inference", "overlap_metric_policy")})
    starts = np.r_[0, np.cumsum(n_clones)[:-1]].astype(np.int64); sizes = n_clones.astype(np.int64)
    seqs = indexed_walks(P, walks)
    decoded, nlls = zip(*(pre if pre is not None else walk_decoder(n_clones)(T, seqs, 1) if BACKEND == "jax" else
                          [dm.fixed_lag_decode(np.ascontiguousarray(T), starts, sizes, x, a, 1) for x, a in seqs]))
    if not all(np.isfinite(v).all() for v in nlls):
        raise ValueError("zero predictive probability")
    total = float(np.concatenate(nlls).sum()); count = int(sum(len(v) for v in nlls))
    fit = dict(bits_per_symbol=total / count, scored_symbols=count, initial_observation_included=True,
               negative_log2_likelihood_sum=total, parameter_updates=False)
    inference = dict(decoder="carried_filter_fixed_lag_marginal_argmax", lag=1, decoder_role="training_matched",
                     carried_belief=True, parameter_updates=False)
    return decoded, fit, inference, dm.protocol_for(int(P["level"]), 1, *BUDGET)


def canonical(T, arm, P, walks, gt, source, step, n_train, decoder=None, pre=None):
    t0 = time.perf_counter(); decoder = decoder or matched_decoder(arm)
    decoded, fit, inference, protocol = decode(T, decoder, P, walks, n_train, pre)
    inference = dict(inference, decoder_role="training_matched" if decoder == matched_decoder(arm) else "cross_inference")
    truth = [np.asarray(w, np.int64) for w in walks["gt_exact_per_walk"]]
    record = v5._evaluate_metrics(protocol=protocol, level=int(P["level"]), method=arm, step=step, observed_samples=n_train,
                                  walk_cache_id=protocol.walk_cache_key(), gt=gt,
                                  decoded=dict(decoded_walks=decoded, gt_exact_walks=truth,
                                               gt_action_walks=[np.asarray(w, np.int64) for w in walks["gt_action_per_walk"]]),
                                  transition=T, n_learned=len(P["clone_obs"]), inference=dict(inference, walk_cache=source),
                                  model_fit=fit)
    record["protocol_id"] = protocol.protocol_id(); record["evaluation_seconds"] = time.perf_counter() - t0
    s = canonical_metrics(record)
    interior = np.flatnonzero(np.asarray(P["sym_of_pos"]) == int(np.argmax(np.bincount(P["sym_of_pos"]))))
    zt = np.concatenate(truth); zh = np.concatenate(decoded); m = np.isin(zt, interior)
    ip = pp.compute_fixed_map_precision_details(inferred_states=zh[m], ground_truth_states=zt[m], metric_name="latent_precision",
                                                inferred_state_count=len(P["clone_obs"]), ground_truth_state_count=len(P["positions"]))
    a = record["action_conditioned"]
    row = dict(step=step, S_TV_A=1 - a["tv_occupancy"], nonself_similarity=1 - a["tv_non_self_loop_occupancy"],
               macro_similarity=1 - a["tv_macro"], heldout_nll_bits=record["model_fit"]["bits_per_symbol"],
               purity=s["latent_precision"], recall=s["latent_recall"], clone_utilisation=s["clone_utilisation"],
               state_coverage=s["state_coverage"], unmatched_mass=s["unmatched_mass"],
               interior_purity=float(ip["latent_precision"]), interior_recall=float(ip["latent_recall"]),
               interior_clones_used=int(len(np.unique(zh[m]))), evaluation_seconds=record["evaluation_seconds"])
    return row, record, decoded


def leave_one_walk_in(T, P, walks, gt, decoded):
    """heldout_loo.py on the room: calibration = one walk, test = the other 99 (existing heldout_hard metric)."""
    K = len(P["clone_obs"]); positions = np.asarray(pp.exact_cartesian_reference_positions(int(P["level"]))); n = len(positions)
    T_cell = dd.cell_transitions(positions, dd.infer_displacements(np.asarray(gt["T_GT"]), positions))
    obs_rows = np.asarray(gt["T_GT"]).sum(-1) > 0
    assert np.allclose(row_normalise(np.asarray(gt["T_GT"], float))[obs_rows], T_cell[obs_rows])
    W = []
    for inc_raw, truth, ga in zip(walks["filtered_actions_per_walk"], walks["gt_exact_per_walk"], walks["gt_action_per_walk"]):
        inc = np.argmax(np.asarray(inc_raw), axis=1); assert np.array_equal(inc, np.asarray(ga))
        W.append(dict(a=inc[1:], pos=np.asarray(truth, np.int64), inc=inc))
    N_w = np.zeros((len(W), 4, n))
    for i, w in enumerate(W):
        np.add.at(N_w[i], (w["a"], w["pos"][:-1]), 1)
    Cw = np.stack([soft_cooccurrence(np.eye(K)[d], w["pos"], n) for d, w in zip(decoded, W)])
    Hw = np.stack([hard_source_weights([d], [w], K, n) for d, w in zip(decoded, W)]); Ht, Nt = Hw.sum(0), N_w.sum(0)
    rows = []
    for c in range(len(W)):
        C_cal = Cw[c]; seen = C_cal.sum(1) > 0
        hard_map = np.zeros((K, n)); hard_map[np.flatnonzero(seen), C_cal[seen].argmax(1)] = 1
        Wh, N_ai = Ht - Hw[c], Nt - N_w[c]; valid = N_ai > 0
        Pj = dd.soft_projection(row_normalise(T), hard_map, Wh); src = Wh.sum((0, 2))
        rows.append(dict(heldout_similarity=1 - dd.action_tv(Pj, T_cell, valid, N_ai)[0],
                         heldout_nonself_similarity=1 - dd.non_self_tv(Pj, T_cell, valid, N_ai),
                         heldout_unmatched_mass=float((Pj[..., -1] * N_ai).sum() / N_ai.sum()),
                         clones_mapped=int(seen.sum()), clones_decoded_test=int((src > 0).sum()),
                         test_source_mass_mapped=float(src[seen].sum() / src.sum()),
                         cells_covered=int(len(np.unique(C_cal[seen].argmax(1))))))
    v = {k: np.array([r[k] for r in rows], float) for k in rows[0]}
    return dict(stats={k: dict(mean=float(a.mean()), sd=float(a.std(ddof=1)), min=float(a.min()), max=float(a.max()))
                       for k, a in v.items()}, per_calibration_walk=rows)


def consolidation(T, P, walks, gt, decoded):
    """Clone duplication of one checkpoint, and its transition similarity with and without the penalty for it.

    A clone is mapped to the cell it is most often decoded in. The canonical similarity counts transitions into clones that
    are never decoded on the walks as errors, also when such a clone duplicates a decoded one. `S_corrected` maps each of
    them to the cell the ground truth assigns to the largest part of its inflow from decoded clones (inflow that belongs to
    other cells stays an error); `S_hard` is the same score without this step (its counterpart of S_TV_A). Decoded clones
    are treated identically in both, so a wrong map is not repaired."""
    K = len(P["clone_obs"]); positions = np.asarray(pp.exact_cartesian_reference_positions(int(P["level"]))); n = len(positions)
    T_cell = dd.cell_transitions(positions, dd.infer_displacements(np.asarray(gt["T_GT"]), positions)); Tn = row_normalise(T)
    W = [dict(a=np.argmax(np.asarray(a), axis=1)[1:], pos=np.asarray(t, np.int64)) for a, t in zip(walks["filtered_actions_per_walk"], walks["gt_exact_per_walk"])]
    C = np.zeros((K, n)); [np.add.at(C, (d, w["pos"]), 1) for d, w in zip(decoded, W)]
    H = hard_source_weights(decoded, W, K, n); N_ai = H.sum(1); used = C.sum(1) > 0; cell = C.argmax(1)
    flow = np.einsum("akc,akl,acj->lj", H, Tn, T_cell, optimize=True); spare = ~used & (flow.sum(1) > 0)

    def similarity(mapped, cells):
        M = np.zeros((K, n)); M[np.flatnonzero(mapped), cells[mapped]] = 1
        return 1 - dd.action_tv(dd.soft_projection(Tn, M, H), T_cell, N_ai > 0, N_ai)[0]
    full = np.where(used, cell, flow.argmax(1)); mass = flow[spare].sum()
    per_cell = np.bincount(cell[used], minlength=n)
    return dict(S_hard=similarity(used, cell), S_corrected=similarity(used | spare, full), clones_decoded=int(used.sum()),
                cells_covered=int((per_cell > 0).sum()), clones_per_cell=float(used.sum() / max((per_cell > 0).sum(), 1)),
                duplicated_cells=int((per_cell > 1).sum()), spare_inflow=float(mass / flow.sum()),
                spare_agreement=float(flow[spare].max(1).sum() / mass) if mass > 0 else None)


class RunEval:
    """Evaluation files of one (run, decoder): canonical.json grows checkpoint by checkpoint, then the final records."""

    def __init__(self, pd, P, arm, decoder, walks, gt, source):
        self.pd, self.P, self.arm, self.decoder, self.ctx = pd, P, arm, decoder, (walks, gt, source); self.run = pd / "runs" / arm
        self.out = pd / "eval" / arm if decoder == matched_decoder(arm) else pd / "eval" / arm / f"cross_decoder={decoder}"
        self.out.mkdir(parents=True, exist_ok=True); self.n_train = len(P["a"]); done = self.run / "done.json"
        steps = sorted(int(f.stem.split("=")[1]) for f in self.run.glob("iteration=*.npz"))
        self.final = int(json.loads(done.read_text())["iterations"]) if done.exists() else None; assert self.final is None or self.final in steps
        self.rows = json.loads((self.out / "canonical.json").read_text())["rows"] if (self.out / "canonical.json").exists() else []
        have = {r["step"] for r in self.rows}; self.matched = decoder == matched_decoder(arm)
        f = self.out / "consolidation.json"; self.extra = json.loads(f.read_text())["rows"] if f.exists() else []
        self.have = have; self.extra_have = {r["step"] for r in self.extra}
        self.todo = [k for k in steps if k not in have or self.matched and k not in self.extra_have]

    def tensor(self, k):
        return np.load(self.run / f"iteration={k}.npz")["T"].astype(np.float64)

    def score(self, k, T, pre=None):
        walks, gt, source = self.ctx; out, decoder = self.out, self.decoder
        if k in self.have:                                       # evaluated before consolidation.json existed: add only that
            return self.consolidate(k, T, decode(T, decoder, self.P, walks, self.n_train, pre)[0])
        row, record, decoded = canonical(T, self.arm, self.P, walks, gt, source, k, self.n_train, decoder, pre); self.rows.append(dict(row, decoder=decoder))
        if k == self.final:
            (out / "record_final.json").write_text(json.dumps(record))
            np.savez_compressed(out / "decoded_final.npz", n=len(decoded), **{f"w{i}": d for i, d in enumerate(decoded)})
        (out / "canonical.json").write_text(json.dumps(dict(walk_cache=source, budget=BUDGET, decoder=decoder, decoder_backend=BACKEND, decoder_device=DEVICE,
                                                            decoder_precision=BATCH["dtype"] if BACKEND == "jax" else "float32 (full) / float64 (lag1)",
                                                            decoder_role="training_matched" if decoder == matched_decoder(self.arm) else "cross_inference",
                                                            ground_truth_checksum=gt["checksum"], rows=sorted(self.rows, key=lambda r: r["step"])), indent=1))
        if self.matched:
            self.consolidate(k, T, decoded)

    def consolidate(self, k, T, decoded):
        walks, gt, _ = self.ctx; self.extra.append(dict(step=k, **consolidation(T, self.P, walks, gt, decoded))); f = self.out / "consolidation.json"
        f.with_suffix(".tmp").write_text(json.dumps(dict(decoder=self.decoder, rows=sorted(self.extra, key=lambda r: r["step"])), indent=1))
        os.replace(f.with_suffix(".tmp"), f)

    def finish(self):
        """Leave-one-walk-in score of the final checkpoint and the run's summary (None while the run is unfinished)."""
        if self.final is None:
            return None
        walks, gt, _ = self.ctx; out = self.out
        if not (out / "heldout_loo.json").exists():
            z = np.load(out / "decoded_final.npz"); decoded = [z[f"w{i}"] for i in range(int(z["n"]))]
            (out / "heldout_loo.json").write_text(json.dumps(dict(step=self.final, decoder=self.decoder,
                                                                  **leave_one_walk_in(self.tensor(self.final), self.P, walks, gt, decoded))))
        f = [r for r in self.rows if r["step"] == self.final][0]; h = json.loads((out / "heldout_loo.json").read_text())["stats"]
        return dict(decoder=self.decoder, S_TV_A=round(f["S_TV_A"], 4), heldout=round(h["heldout_similarity"]["mean"], 4),
                    purity=round(f["purity"], 4), interior_purity=round(f["interior_purity"], 4))


def evaluate_runs(runs, which):
    """runs: [(problem dir, problem, arm)] of one room and clone layout -> {(problem dir, arm): summary or exception}."""
    P0 = runs[0][1]; walks, gt, source = walk_context(int(P0["level"]), runs[0][0].parents[1]); failed, summary = {}, {(d, a): {} for d, _, a in runs}
    for d, P, _ in runs:
        assert int(P["level"]) == int(P0["level"]) and np.array_equal(P["clone_obs"], P0["clone_obs"]), "runs of one call must share room and clone layout"
    length = len(walks["gt_exact_per_walk"][0])
    for decoder in ("lag1", "full"):
        jobs = [RunEval(d, P, a, decoder, walks, gt, source) for d, P, a in runs if which == "both" or (which == "matched") == (decoder == matched_decoder(a))]
        groups = {}                                              # models that share the decoder's sequences: any size for lag1 ...
        for j in jobs:                                           # ... and any size covering a whole walk for the full decoder
            groups.setdefault(min(j.n_train, length) if decoder == "full" else 0, []).extend((j, k) for k in j.todo)
        for group in groups.values():
            for i in range(0, len(group), BATCH["model_batch"]):
                part = [(j, k) for j, k in group[i:i + BATCH["model_batch"]] if (j.pd, j.arm) not in failed]; Ts = []
                for j, k in list(part):
                    try:
                        Ts.append(j.tensor(k))
                    except Exception as e:
                        failed[j.pd, j.arm] = e; part.remove((j, k))
                pre = decode_models(Ts, decoder, P0, walks, part[0][0].n_train) if BACKEND == "jax" and part else [None] * len(part)
                for (j, k), T, r in zip(part, Ts, pre):
                    if (j.pd, j.arm) not in failed:
                        try:
                            j.score(k, T, r)
                        except Exception as e:
                            failed[j.pd, j.arm] = e
        for j in jobs:
            if (j.pd, j.arm) not in failed:
                try:
                    if (f := j.finish()) is not None:
                        summary[j.pd, j.arm]["matched" if decoder == matched_decoder(j.arm) else "cross"] = dict(f, step=j.final)
                except Exception as e:
                    failed[j.pd, j.arm] = e
    return {**summary, **failed}


def release(lock):
    (lock / "pid").unlink(missing_ok=True); lock.rmdir()


def acquire(lock):
    """Take the run's lock directory; one left behind by an evaluator that no longer exists is taken over."""
    try:
        lock.mkdir(); (lock / "pid").write_text(str(os.getpid())); return True
    except FileExistsError:
        try:
            os.kill(int((lock / "pid").read_text()), 0)
        except ProcessLookupError:
            release(lock)
        except (FileNotFoundError, ValueError, PermissionError):
            pass
        return False


def main():
    p = argparse.ArgumentParser(); p.add_argument("--problem", required=True, nargs="+"); p.add_argument("--arm", required=True, nargs="+", help="one arm, or one per problem")
    p.add_argument("--which", choices=("both", "matched", "cross"), default="both")
    p.add_argument("--backend", choices=("numba", "jax"), default=BACKEND)
    p.add_argument("--model-batch", type=int, default=BATCH["model_batch"]); p.add_argument("--walk-batch", type=int, default=BATCH["walk_batch"])
    p.add_argument("--precision", choices=("float64", "float32"), default=BATCH["dtype"], help="decoder precision (JAX backend)")
    p.add_argument("--device", choices=("cpu", "gpu"), default=DEVICE)
    args = p.parse_args(); globals().update(BACKEND=args.backend, DEVICE=args.device)
    BATCH.update(model_batch=args.model_batch, walk_batch=args.walk_batch, dtype=args.precision)
    arms = args.arm * len(args.problem) if len(args.arm) == 1 else args.arm; assert len(arms) == len(args.problem)
    runs, locks = [], []
    try:
        for d, arm in sorted((Path(d).resolve(), a) for d, a in zip(args.problem, arms)):
            lock = d / "eval" / arm / ".eval_lock"; lock.parent.mkdir(parents=True, exist_ok=True)
            while not acquire(lock):                             # one evaluator per run; a later one finds the work done
                time.sleep(10)
            locks.append(lock); runs.append((d, dict(np.load(d / "problem.npz")), arm))
        res = evaluate_runs(runs, args.which)
    finally:
        for lock in locks:
            release(lock)
    bad = False
    for (d, arm), r in res.items():
        if isinstance(r, Exception):
            bad = True; print(json.dumps(dict(problem=f"{d.parent.name}/{d.name}", arm=arm, error=f"{type(r).__name__}: {r}")), flush=True); continue
        out = dict(problem=f"{d.parent.name}/{d.name}", arm=arm, **{k: r[k] for k in ("matched", "cross") if k in r})
        out.update({k: v for k, v in r.get("matched", {}).items() if k != "decoder"})      # flat matched fields for existing log readers
        print(json.dumps(out), flush=True)
    sys.exit(int(bad))


if __name__ == "__main__":
    main()
