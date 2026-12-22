"""Recompute stored sweep evaluations from saved checkpoints with the sweep's own code (room_eval.canonical, matched and
cross decoder), in memory only; compare with eval/<arm>[/cross_decoder=d]/canonical.json. Nothing is written to results."""
import json, sys, time; from pathlib import Path
ROOT = Path(sys.argv[1]); sys.path[:0] = [str(ROOT / "results/diagnostics/desmooth")]
import importlib.util
if importlib.util.find_spec("jax") is None:                               # legacy layout, as room_eval does (CPU: .venv-jax)
    sys.path.append(str(next((ROOT / ".venv-jax" / "lib").glob("python3.*")) / "site-packages"))
import numpy as np, evalcore as ev
import jax
re_ = ev.re_; C = ev.CAP
SCAN = ("S_TV_A", "nonself_similarity", "heldout_nll_bits", "purity", "recall", "clone_utilisation", "unmatched_mass", "interior_purity", "interior_recall")
cases = [("L23_n10000", 0, "nll", 20000, None), ("N6_GT2_n20000", 3, "hl040", 20000, None), ("N7_n40000", 5, "hl080", 5000, None),
         ("R9x5_GT2_n5000", 7, "nll", 1000, None), ("L23_GT2_n5000", 2, "hl160", 20000, "full"), ("N7_GT2_n10000", 8, "nll", 2000, "lag1")]
out = []
for prob, seed, arm, k, cross in cases:
    pd = C / prob / f"seed={seed}"; pr = ev.Problem(pd)
    have = sorted(int(f.stem.split("=")[1]) for f in (pd / "runs" / arm).glob("iteration=*.npz")); k = min(have, key=lambda q: abs(q - k))   # nearest retained
    T = np.load(pd / f"runs/{arm}/iteration={k}.npz")["T"]
    dec = cross or re_.matched_decoder(arm); t0 = time.time()
    row = re_.canonical(np.asarray(T, np.float64), arm, pr.P, pr.walks, pr.gt, pr.source, k, pr.n_train, dec)[0]
    ef = pd / "eval" / arm / (f"cross_decoder={cross}/canonical.json" if cross else "canonical.json")
    stored = {r["step"]: r for r in json.loads(ef.read_text())["rows"]}[k]
    diff = {q: abs(row[q] - stored[q]) for q in SCAN}; w = max(diff, key=diff.get)
    out.append(dict(problem=prob, seed=seed, arm=arm, step=k, decoder=dec, max_abs_diff=diff[w], worst_field=w, S_TV_A=(row["S_TV_A"], stored["S_TV_A"]), seconds=round(time.time() - t0, 1)))
    print(f"{prob} s{seed} {arm} step {k} decoder {dec}: max |diff| {diff[w]:.1e} ({w}); S_TV_A recomputed {row['S_TV_A']:.6f} stored {stored['S_TV_A']:.6f}", flush=True)
Path(sys.argv[2]).write_text(json.dumps(dict(jax=jax.__version__, python=sys.executable, jax_file=jax.__file__, cases=out), indent=1))
