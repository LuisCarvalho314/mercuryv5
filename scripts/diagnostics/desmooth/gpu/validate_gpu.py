"""GPU-batched vs reference CPU evaluator (evalcore: numba CHMM full decoder + backfill open-loop), same tensors."""
import json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
import gpu_eval as ge, evalcore as ev, reconstruct as rc  # noqa: E401,E402
dev = sys.argv[1] if len(sys.argv) > 1 else "mps"; rows = []
for prob, seed, cases in (("L23_GT2_n10000", 3, [("hl080", 500), ("hl080", 20000), ("nll", 500), ("nll", 20000)]),
                          ("L23_GT2_n5000", 4, [("hl080", 1000), ("nll", 20000)])):
    pd = ev.CAP / prob / f"seed={seed}"; g = ge.GPUGroup(pd, dev); mask = rc.zero_count_mask(g.pr.P)
    Ts, arms, steps, labels = [], [], [], []
    for arm, k in cases:
        Ts_ = np.load(pd / f"runs/{arm}/iteration={k}.npz")["T"]; R, rep = rc.reconstruct(Ts_, mask)
        for lab, T in (("smoothed", Ts_.astype(np.float64)), ("unsmoothed", R)):
            Ts.append(T); arms.append(arm); steps.append(k); labels.append((prob, seed, arm, k, lab))
    tm = {}; t0 = time.perf_counter(); got = g.evaluate(Ts, arms, steps, timing=tm); tg = time.perf_counter() - t0
    print(prob, "GPU batch of", len(Ts), f"{tg:.1f}s", {q: round(v, 1) for q, v in tm.items()}, flush=True)
    # decoded walks: reference decoder vs GPU-decoded (both through canonical's decode())
    for T, arm, k, lab, gres in zip(Ts, arms, steps, labels, got):
        t1 = time.perf_counter(); f, ff = g.pr.full(T, arm, k); o, fo = g.pr.openloop(T); tr = time.perf_counter() - t1
        dref = ev.re_.decode(T, "full", g.pr.P, g.pr.walks, g.pr.n_train)[0]
        pre = None
        r = dict(case=lab, ref_seconds=tr, ref_failures=ff + fo, gpu_failures=gres["failures"])
        for q in ("heldout_similarity", "heldout_nll_bits", "interior_purity", "purity", "S_TV_A", "clones_decoded"):
            r[q] = [f.get(q), gres.get(q)]
        r["recovered"] = [f.get("heldout_similarity", 0) >= .95, gres.get("heldout_similarity", 0) >= .95]
        r["openloop_maxdiff"] = max(abs(o["openloop"][h] - gres["openloop"][h]) for h in ev.HORIZONS)
        r["openloop"] = {h: [o["openloop"][h], gres["openloop"][h]] for h in ("0", "8", "64")}
        rows.append(r)
        print(lab, {q: "%.6f/%.6f" % tuple(r[q]) for q in ("heldout_similarity", "heldout_nll_bits", "interior_purity")}, "OL maxdiff %.1e" % r["openloop_maxdiff"],
              "rec", r["recovered"], "fail", r["ref_failures"], r["gpu_failures"], f"ref {tr:.1f}s", flush=True)
(HERE / f"validate_{dev}.json").write_text(json.dumps(rows, indent=1, default=str))
