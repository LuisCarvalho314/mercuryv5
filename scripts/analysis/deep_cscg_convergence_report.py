"""Phase 14 report: extended optimisation and dynamical convergence (reads the evaluated snapshots; trains nothing).

Fixed-budget results (Tables A-F, research questions) use the held-out test snapshots at 120 / 480 / 960 / 1,920 /
3,840 cumulative epochs. Convergence curves use the validation snapshots (every 120 epochs; evaluation seed 30000).
No checkpoint is selected on any metric.

PYTHONPATH=.:src .venv/bin/python scripts/analysis/deep_cscg_convergence_report.py --output results/diagnostics/deep_cscg_convergence_l23
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LEVEL, STEPS, SEEDS = 23, 5000, (0, 1, 2)
MAJOR = (120, 480, 960, 1920, 3840)
SENSORS = ("north", "south", "east", "west")
HORIZONS = (1, 2, 4, 8)
STEPS_PER_EPOCH = 13
PRETRAIN_STEPS = 4 * 120 * STEPS_PER_EPOCH            # Phase 13 first layer: four experts x 120 epochs
P13 = ROOT / "results" / "diagnostics" / "deep_cscg_sensory_l23_v1"
P12 = ROOT.parent / "deep-cscg-plan" / "results" / "diagnostics" / "deep_cscg_underalloc_l23_v1"

# key, label, root family, arm, kind
ARCHS = [
    ("ora", "Oracle composer K=40", "sensory", "nll_sora_k40", "composer"),
    ("pre", "Pretrained composer K=40", "sensory", "nll_spre_k40", "composer"),
    ("rnd", "Random E2E composer K=40", "sensory", "nll_srnd_k40", "composer"),
    ("obs", "Observation-only composer K=40", "sensory", "nll_sobs_k40", "composer"),
    ("nllprod", "Two full-obs experts, product NLL", "nll", "readout_product", "joint"),
    ("jepaprod", "Two full-obs experts, unrestricted JEPA", "jepa", "jepa_unrestricted", "joint"),
    ("nllmono", "GT-sized NLL monolith (40)", "nll", "mono_gt", "mono"),
    ("jepamono", "GT-sized JEPA monolith (40)", "jepa", "jepa_mono", "mono"),
    ("mprod", "Matched NLL monolith (13; product size)", "nll", "nll_mono_prod", "mono"),
    ("mk40", "Matched NLL monolith (43; K=40 stack size)", "nll", "nll_mono_k40", "mono"),
    ("sprod", "Four-expert product (N,S 480; E,W extended)", "products", "pretrain", "product"),
]
LABEL = {k: l for k, l, *_ in ARCHS}


# =========================================================================== loading
def jload(p):
    return json.loads(p.read_text()) if p.exists() else None


def flat(d):
    return {k: v for k, v in (d or {}).items() if not isinstance(v, (list, dict))}


class Store:
    def __init__(self, out):
        self.out = out
        self.cache = {}

    def case(self, root, fam, arm, epoch, seed):
        key = (root, fam, arm, epoch, seed)
        if key in self.cache:
            return self.cache[key]
        ed = self.out / root / fam / (f"ew={epoch}" if fam.startswith("products") else f"epoch={epoch}")
        base = f"level={LEVEL}/seed={seed}/steps={STEPS}"
        case_name = "pretrain" if fam.startswith("products") else arm
        row = jload(ed / base / case_name / "row.json")
        if row is None:
            self.cache[key] = None
            return None
        d = flat(row)
        d.update(flat(jload(ed / "eval" / base / arm / "case.json")))
        d.update(flat(jload(ed / "extra" / base / f"{arm}.json")))
        d.update(flat(jload(ed / "dynamics" / base / arm / "case.json")))
        ab = jload(ed / "abstractions" / base / arm / "case.json")
        d["_abs"] = ab["representations"] if ab else {}
        self.cache[key] = d
        return d

    def epochs(self, root, fam):
        base = self.out / root / fam
        if not base.exists():
            return []
        key = "ew" if fam.startswith("products") else "epoch"
        return sorted(int(p.name.split("=")[1]) for p in base.glob(f"{key}=*"))

    def history(self, arm, seed):
        p = self.out / "ckpt" / arm / f"seed={seed}" / "history.jsonl"
        return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


# =========================================================================== metric extraction
def composer_o(d, arm, h):
    k = f"open{h}_composer_position_accuracy" if arm == "nll_sobs_k40" else f"open{h}_composer_fullstack_position_accuracy"
    return d.get(k)


def metrics(kind, arm, d):
    """Standardised metrics (canonical keys of the established evaluators)."""
    if d is None:
        return {}
    if kind == "composer":
        m = dict(nll=d.get("composer_nll_bits"), tv=d.get("composer_analytical_canonical_action_tv"),
                 ns=d.get("composer_analytical_canonical_nonself_tv"), loc=d.get("composer_caldecoded_position_accuracy"),
                 info=d.get("composer_cell_info_frac"), coverage=d.get("composer_analytical_canonical_state_coverage"),
                 util=d.get("composer_analytical_canonical_clone_utilisation"), purity=d.get("composer_analytical_canonical_purity"),
                 stack_tv=d.get("fullstack_empirical_tv"), stack_ns=d.get("fullstack_empirical_nonself_tv"),
                 tuple_tv=d.get("expert_tuple_empirical_tv"), stack_loc=d.get("fullstack_localisation"),
                 tuple_loc=d.get("expert_tuple_localisation"), comp_emp_tv=d.get("composer_empirical_tv"),
                 input_emp_tv=d.get("input_product_empirical_tv"),
                 e2e_prod_tv=d.get("e2e_product_explicit_canonical_action_tv"), e2e_prod_ns=d.get("e2e_product_explicit_canonical_nonself_tv"),
                 e2e_prod_loc=d.get("e2e_product_caldecoded_position_accuracy"),
                 proto_eff=d.get("prototype_effective_count"), proto_sep=d.get("prototype_within_class_min_distance"),
                 proto_sep_mean=d.get("prototype_within_class_mean_distance"), proto_util=d.get("prototype_within_class_utilisation"),
                 llr=d.get("composer_llr_range_nats"), prior_shift=d.get("composer_prior_shift_tv"),
                 evidence_shift=d.get("composer_evidence_shift_tv"),
                 lesion_all=d.get("lesion_all_delta_nll_bits"), lesion_ns=d.get("lesion_north_south_delta_nll_bits"),
                 lesion_ew=d.get("lesion_east_west_delta_nll_bits"), params=d.get("parameters"))
        for h in HORIZONS:
            m[f"o{h}"] = composer_o(d, arm, h)
            m[f"co{h}"] = d.get(f"open{h}_composer_position_accuracy")          # composer-only propagation
        for s in SENSORS:
            m[f"e2e_{s}_tv"] = d.get(f"e2e_{s}_tv")
        return m
    if kind == "joint":
        m = dict(nll=d.get("nll_bits"), tv=d.get("joint_raw_analytical_canonical_action_tv"),
                 ns=d.get("joint_raw_analytical_canonical_nonself_tv"), cond_tv=d.get("joint_cond_analytical_canonical_action_tv"),
                 cond_ns=d.get("joint_cond_analytical_canonical_nonself_tv"), loc=d.get("joint_caldecoded_position_accuracy"),
                 info=d.get("joint_cell_info_frac"), coverage=d.get("joint_raw_analytical_canonical_state_coverage"),
                 util=d.get("joint_raw_analytical_canonical_clone_utilisation"), emp_tv=d.get("joint_empirical_tv"),
                 incompat=d.get("joint_raw_mass_soft_incompatible"), redundancy=d.get("redundancy_frac"),
                 pair_info=d.get("pair_pos_info_frac"), params=d.get("parameters"))
        e = [d.get(f"expert{k}_pos_info_frac") for k in (1, 2)]
        if m["pair_info"] is not None and None not in e:
            m["complementarity"] = m["pair_info"] - max(e)
        for h in HORIZONS:
            m[f"o{h}"] = d.get(f"open{h}_joint_position_accuracy")
        ab = d.get("_abs", {})
        for k in (1, 2):
            r = ab.get(f"expert{k}", {})
            sc = r.get("scores", {}).get("uniform", {})
            m[f"e{k}_best"] = r.get("best")
            for a in ("row", "col", "corner_region", "corner_distance", "horizontal_boundary_distance", "vertical_boundary_distance"):
                m[f"e{k}_{a}_tv"] = sc.get(a, {}).get("tv")
            for a in ("row", "col"):
                m[f"e{k}_{a}_info"] = r.get("info", {}).get(a)
                m[f"e{k}_{a}_ns"] = sc.get(a, {}).get("nonself_tv")
            m[f"e{k}_tv"] = d.get(f"expert{k}_analytical_canonical_action_tv")
            m[f"e{k}_info"] = d.get(f"expert{k}_pos_info_frac")
        m["joint_best"] = ab.get("joint_raw", {}).get("best")
        m["abs_incompat"] = ab.get("joint_raw", {}).get("incompatible_mass")
        return m
    if kind == "mono":
        m = dict(nll=d.get("nll_bits"), tv=d.get("mono_analytical_canonical_action_tv"), ns=d.get("mono_analytical_canonical_nonself_tv"),
                 loc=d.get("mono_caldecoded_position_accuracy"), info=d.get("mono_cell_info_frac"),
                 coverage=d.get("mono_analytical_canonical_state_coverage"), util=d.get("mono_analytical_canonical_clone_utilisation"),
                 emp_tv=d.get("mono_empirical_tv"), params=d.get("parameters"),
                 best=d.get("_abs", {}).get("mono", {}).get("best"))
        for h in HORIZONS:
            m[f"o{h}"] = d.get(f"open{h}_mono_position_accuracy")
        return m
    # product of sensory experts ('pretrain' case)
    m = dict(nll=d.get("product_unrestricted_nll_bits"), nll_c=d.get("product_compatible_nll_bits"),
             tv=d.get("product_explicit_canonical_action_tv"), ns=d.get("product_explicit_canonical_nonself_tv"),
             loc=d.get("product_caldecoded_position_accuracy"), info=d.get("product_cell_info_frac"),
             o8=d.get("open8_product_position_accuracy"), emp_tv=d.get("product_empirical_tv"),
             inconsistent=d.get("product_inconsistent_calibrated_filtered_any"),
             incompat=d.get("product_incompatible_mass_mean"), redundancy=d.get("product_redundancy"),
             complementarity=d.get("product_complementarity"),
             ns_red=d.get("north_south_axis_redundancy"), ns_comp=d.get("north_south_axis_complementarity"),
             ew_red=d.get("east_west_axis_redundancy"), ew_comp=d.get("east_west_axis_complementarity"), params=712)
    for s in SENSORS:
        for k in ("tv", "nonself_tv", "purity", "concentration", "coverage", "utilisation", "info_given_sensor",
                  "sensor_nll_bits", "best", "cell_info_frac", "open1_accuracy", "open2_accuracy", "open4_accuracy", "open8_accuracy"):
            m[f"{s}_{k}"] = d.get(f"{s}_{k}")
    return m


def logscale(ax, axis):
    """Log scale only where the axis holds positive data (partial results leave some panels empty)."""
    vals = [v for line in ax.get_lines() for v in (line.get_xdata() if axis == "x" else line.get_ydata())]
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if vals and min(vals) > 0:
        (ax.set_xscale if axis == "x" else ax.set_yscale)("log")


# =========================================================================== formatting
def fmt(v, p=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    if isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return f"{v:,}"
    return f"{v:.{p}f}"


def mean(v):
    v = [x for x in v if isinstance(x, (int, float)) and x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else None


def ms(vals, p=3):
    if all(v is None for v in vals):
        return "–"
    if any(isinstance(v, str) for v in vals):
        return " / ".join(fmt(v) for v in vals)
    return f"{fmt(mean(vals), p)} ({' / '.join(fmt(v, p) for v in vals)})"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]


def diff(a, b):
    return [None if x is None or y is None else x - y for x, y in zip(a, b)]


# =========================================================================== report
class Report:
    def __init__(self, out):
        self.out = out
        self.S = Store(out)
        self.bench = {b["config"]: b for b in (jload(out / "benchmark.json") or [])}
        self.verif = sorted((out / "verification").glob("*.json")) if (out / "verification").exists() else []

    def M(self, key, epoch, root="test"):
        """Per-seed metric dicts for an architecture key at an epoch."""
        _, _, fam, arm, kind = next(a for a in ARCHS if a[0] == key)
        return [metrics(kind, arm, self.S.case(root, fam, arm, epoch, s)) for s in SEEDS]

    def g(self, key, epoch, metric, root="test"):
        return [m.get(metric) for m in self.M(key, epoch, root)]

    def refs(self):
        """Fixed references: two-expert (Phase 12 eval), four-expert oracle product, Phase 13 original four-expert product."""
        two = {a: [flat(jload(P12 / "eval" / f"level={LEVEL}/seed={s}/steps={STEPS}" / a / "case.json")) for s in SEEDS]
               for a in ("pretrain", "oracle")}
        R = {}
        for a, nm in (("oracle", "Two-expert oracle product"), ("pretrain", "Two-expert pretrained product")):
            R[nm] = dict(params=356, nll=[d.get("joint_nll_bits") for d in two[a]], tv=[d.get("joint_analytical_canonical_action_tv") for d in two[a]],
                         ns=[d.get("joint_analytical_canonical_nonself_tv") for d in two[a]],
                         loc=[d.get("joint_caldecoded_position_accuracy") for d in two[a]], o8=[d.get("open8_joint_position_accuracy") for d in two[a]])
        orc = [metrics("product", "oracle", self.S.case("test", "products", "oracle", 120, s)) for s in SEEDS]
        R["Four-expert oracle product"] = dict(params=712, **{k: [m.get(k) for m in orc] for k in ("nll", "tv", "ns", "loc", "o8")})
        p13 = [metrics("product", "pretrain", flat(jload(P13 / "eval" / f"level={LEVEL}/seed={s}/steps={STEPS}/pretrain/case.json"))) for s in SEEDS]
        R["Four-expert pretrained product (Phase 13; all experts 120 epochs)"] = dict(
            params=712, **{k: [m.get(k) for m in p13] for k in ("nll", "tv", "ns", "loc", "o8")})
        self.p13_product = p13
        self.oracle_product = orc
        return R

    # ---------------------------------------------------------------- cost model
    def steps(self, key, epoch):
        if key == "sprod":
            return 2 * 480 * STEPS_PER_EPOCH + 2 * epoch * STEPS_PER_EPOCH
        base = epoch * STEPS_PER_EPOCH
        return base + (PRETRAIN_STEPS if key == "pre" else 0)

    def seconds(self, key, epoch):
        """Single-process benchmark estimate: seconds per window x windows (incl. pretraining for pre / products)."""
        arm = next(a for a in ARCHS if a[0] == key)[3]
        b = lambda n: (self.bench.get(n) or {}).get("seconds_per_window")  # noqa: E731
        if key == "sprod":
            parts = [b(f"sensor_{s}") for s in SENSORS]
            if None in parts:
                return None
            return sum(p * (480 if s in ("north", "south") else epoch) * STEPS_PER_EPOCH for p, s in zip(parts, SENSORS))
        w = b(arm)
        if w is None:
            return None
        t = w * epoch * STEPS_PER_EPOCH
        if key == "pre":
            parts = [b(f"sensor_{s}") for s in SENSORS]
            t += sum(parts) * 120 * STEPS_PER_EPOCH if None not in parts else 0
        return t

    def measured_seconds(self, key, epoch):
        arm = next(a for a in ARCHS if a[0] == key)[3]
        if key == "sprod":
            return None
        vals = []
        for s in SEEDS:
            h = [r for r in self.S.history(arm, s) if r["epoch"] == epoch]
            vals.append(h[0]["train_seconds"] if h else None)
        return mean(vals)

    # ---------------------------------------------------------------- sections
    def build(self):
        L = ["# Phase 14: extended optimisation and dynamical convergence", "",
             "Level 23, N = 5000 (fixed training prefix, no new data), seeds 0–2. Every trajectory was replayed from its "
             "original initialisation with its original settings and extended in one run (historical runs saved weights "
             "only; see Verification). Fixed-budget results use the held-out walks (seed 10000) at 120 / 480 / 960 / "
             "1,920 / 3,840 cumulative epochs; convergence curves use separate validation walks (seed 30000) every 120 "
             "epochs; calibration walks (seed 20000) fit decoders and abstraction alignments only. No checkpoint is "
             "selected on any metric. Values: mean (seed 0 / 1 / 2). TV = established canonical physical action TV.", ""]
        L += self.verification()
        R = self.refs()
        L += self.table_a()
        L += self.table_b(R)
        L += self.table_c()
        L += self.table_d()
        L += self.table_e()
        L += self.table_f()
        L += self.oracle_gap()
        L += self.pretrained_vs_product()
        L += self.composer_diagnostics()
        L += self.random_experts()
        L += self.products_section(R)
        L += self.doubling()
        L += self.classification()
        L += self.nll_vs_tv_convergence()
        L += self.per_seed_appendix()
        (self.out / "report").mkdir(exist_ok=True)
        (self.out / "report" / "results.md").write_text("\n".join(L))
        print(f"wrote {self.out / 'report' / 'results.md'}")
        self.plots()

    def verification(self):
        L = ["## Verification", ""]
        rc = jload(self.out / "resume_check.json") or {}
        rows = [[k, all(v[x] for x in ("model", "optimiser", "history", "teacher"))] for k, v in rc.items()]
        L += ["Controlled resume check (3 epochs uninterrupted vs 2 epochs + checkpoint to disk + fresh process + 1 epoch; "
              "model, Adam state, EMA teacher, step count and per-epoch loss compared exactly):", ""]
        L += table(["configuration", "bit-identical"], rows)
        rows = []
        for f in self.verif:
            r = json.loads(f.read_text())
            worst = max((c["max_abs_diff"] or 0.) for c in r["checks"].values())
            rows.append([r["arm"], r["seed"], r["epoch"], "yes" if r["all_identical"] else "NO", f"{worst:.1e}"])
        L += ["Replay against the historical checkpoints (weights and the full per-epoch training-loss record):", ""]
        L += table(["configuration", "seed", "epoch", "bit-identical", "max |difference|"], rows)
        return L

    def table_a(self):
        L = ["## Table A. Architecture convergence (held-out TV at each cumulative budget)", "",
             "Composer rows: the composer's own transition matrix. Two-expert rows: the unrestricted product operator "
             "T₁⊗T₂. Product row: the four-sensor Cartesian-product operator (N, S fixed at 480 epochs). Training time: "
             "single-process benchmark (seconds per window × windows; includes first-layer pretraining where applicable); "
             "measured wall-clock under 8-way parallel load in parentheses.", ""]
        rows = []
        for key, label, *_ in ARCHS:
            p = mean(self.g(key, 3840, "params")) or mean(self.g(key, 120, "params"))
            tvs = [fmt(mean(self.g(key, E, "tv"))) for E in MAJOR]
            t = self.seconds(key, 3840); tm = self.measured_seconds(key, 3840)
            rows.append([label, fmt(int(p)) if p else "–", *tvs, fmt(mean(self.g(key, 3840, "nll")), 4),
                         (f"{t:.0f} s" if t else "–") + (f" ({tm:.0f} s)" if tm else "")])
        for s in ("east", "west"):
            tvs = [fmt(mean(self.g("sprod", E, f"{s}_tv"))) for E in MAJOR]
            rows.append([f"{s.title()} expert (abstract column TV)", 256, *tvs, fmt(mean(self.g("sprod", 3840, f"{s}_sensor_nll_bits")), 4),
                         f"{(self.bench.get(f'sensor_{s}') or {}).get('seconds_per_window', 0) * 3840 * 13:.0f} s"])
        L += table(["architecture", "parameters", *[f"TV {E}" for E in MAJOR], "final NLL", "training time"], rows)
        return L

    def table_b(self, R):
        L = ["## Table B. Final dynamical comparison (3,840 cumulative epochs; references as labelled)", ""]
        rows = []
        for nm, r in R.items():
            rows.append([nm, fmt(r["params"]), ms(r["nll"], 4), ms(r["tv"]), ms(r["ns"]), ms(r["loc"]), ms(r["o8"])])
        for key, label, *_ in ARCHS:
            M = self.M(key, 3840)
            o8 = [m.get("o8") for m in M]
            rows.append([label + " @3840", fmt(int(mean(self.g(key, 3840, "params")) or 0)), ms([m.get("nll") for m in M], 4),
                         ms([m.get("tv") for m in M]), ms([m.get("ns") for m in M]), ms([m.get("loc") for m in M]), ms(o8)])
        L += table(["architecture", "parameters", "NLL", "physical TV", "no-self TV", "localisation", "8-step accuracy"], rows)
        L += ["Two-expert NLL/JEPA rows: unrestricted product operator; the observation-conditioned operator (joint_cond) "
              "is in the per-seed appendix.", ""]
        return L

    def table_c(self):
        L = ["## Table C. Individual expert convergence (abstract TV against the expert's axis; single-sensor NLL objective)", "",
             "East / west from the extended runs (all budgets); north / south to 960 epochs (convergence check). Each "
             "expert's metrics are independent of the other experts.", ""]
        rows = []
        for s in SENSORS:
            for seed in SEEDS:
                vals = []
                for E in MAJOR:
                    fam = "products_same" if s in ("north", "south") else "products"
                    d = self.S.case("test", fam, "pretrain", E, seed) if E <= 960 or s in ("east", "west") else None
                    vals.append(metrics("product", "pretrain", d).get(f"{s}_tv") if d else None)
                last = max([E for E in MAJOR if (s in ("east", "west") or E <= 960)])
                fam = "products_same" if s in ("north", "south") else "products"
                dl = metrics("product", "pretrain", self.S.case("test", fam, "pretrain", last, seed))
                rows.append([s, seed, *[fmt(v) for v in vals], f"{dl.get(f'{s}_best')} ({last})"])
        L += table(["expert", "seed", *[f"TV {E}" for E in MAJOR], "final identified abstraction"], rows)
        rows = []
        for s in ("east", "west"):
            for E in MAJOR:
                M = self.M("sprod", E)
                rows.append([s, E] + [ms([m.get(f"{s}_{k}") for m in M], p) for k, p in
                                      (("tv", 3), ("nonself_tv", 3), ("info_given_sensor", 3), ("purity", 3), ("concentration", 3),
                                       ("coverage", 3), ("utilisation", 3), ("sensor_nll_bits", 4), ("open8_accuracy", 3))])
        L += ["East / west expert metrics (column abstraction):", ""]
        L += table(["expert", "epochs", "column TV", "no-self column TV", "column info | sensor", "purity", "concentration",
                    "coverage", "clone utilisation", "sensor NLL", "open-loop h=8 (column)"], rows)
        return L

    def table_d(self):
        L = ["## Table D. Original full-observation product: abstraction discovery", "",
             "Expert abstractions identified against the established 17 references (identification thresholds unchanged). "
             "Complementarity = pair cell information − best single expert; joint TV = unrestricted product operator.", ""]
        rows = []
        for key, obj in (("nllprod", "NLL"), ("jepaprod", "JEPA")):
            for seed in SEEDS:
                for E in MAJOR:
                    m = metrics("joint", None, self.S.case("test", "nll" if key == "nllprod" else "jepa",
                                                           "readout_product" if key == "nllprod" else "jepa_unrestricted", E, seed))
                    rows.append([obj, seed, E, m.get("e1_best"), m.get("e2_best"), fmt(m.get("complementarity")), fmt(m.get("tv")),
                                 fmt(m.get("e1_row_tv")), fmt(m.get("e1_col_tv")), fmt(m.get("e2_row_tv")), fmt(m.get("e2_col_tv")),
                                 fmt(m.get("e1_col_info")), fmt(m.get("e2_col_info"))])
        L += table(["objective", "seed", "epoch", "expert 1", "expert 2", "complementarity", "joint TV", "E1 row TV", "E1 col TV",
                    "E2 row TV", "E2 col TV", "E1 col info", "E2 col info"], rows)
        rows = []
        for key, obj in (("nllprod", "NLL"), ("jepaprod", "JEPA")):
            for E in MAJOR:
                M = self.M(key, E)
                rows.append([obj, E] + [ms([m.get(k) for m in M]) for k in
                                        ("redundancy", "complementarity", "pair_info", "tv", "ns", "cond_tv", "incompat", "o8", "loc")])
        L += ["Joint representation:", ""]
        L += table(["objective", "epoch", "redundancy", "complementarity", "joint cell info", "joint TV", "joint no-self TV",
                    "obs-conditioned TV", "incompatible mass", "joint 8-step", "joint localisation"], rows)
        rows = []
        for key, obj in (("nllprod", "NLL"), ("jepaprod", "JEPA")):
            for E in MAJOR:
                M = self.M(key, E)
                rows.append([obj, E] + [ms([m.get(f"e{k}_{a}_tv") for m in M]) for k in (1, 2) for a in
                                        ("corner_region", "corner_distance", "horizontal_boundary_distance", "vertical_boundary_distance")])
        L += ["Corner and boundary abstraction TV per expert:", ""]
        L += table(["objective", "epoch"] + [f"E{k} {a}" for k in (1, 2) for a in ("corner region", "corner distance", "h-boundary dist",
                                                                                   "v-boundary dist")], rows)
        return L

    def table_e(self):
        L = ["## Table E. Composer versus its constituent product", "",
             "Product TV: the explicit four-sensor product of the composer's own first layer (frozen arms: the Phase 13 "
             "checkpoint, constant; random E2E: its jointly trained experts at that epoch). Decoded stack TV: empirical TV of "
             "the (N, S, E, W, composer) argmax-tuple calibration decoding (decoder-dependent; experts-only tuple in "
             "brackets). TV difference = composer − product; NLL difference = composer − product (unrestricted).", ""]
        rows = []
        for key in ("ora", "pre", "rnd"):
            for E in MAJOR:
                M = self.M(key, E)
                if key == "ora":
                    ptv, pnll = [m.get("tv") for m in self.oracle_product], [m.get("nll") for m in self.oracle_product]
                elif key == "pre":
                    ptv, pnll = [m.get("tv") for m in self.p13_product], [m.get("nll") for m in self.p13_product]
                else:
                    ptv = [m.get("e2e_prod_tv") for m in M]
                    pnll = [self.S.case("test", "sensory", "nll_srnd_k40", E, s).get("product_unrestricted_nll_bits")
                            if self.S.case("test", "sensory", "nll_srnd_k40", E, s) else None for s in SEEDS]
                ctv = [m.get("tv") for m in M]; cn = [m.get("nll") for m in M]
                rows.append([LABEL[key], E, ms(ctv), ms(ptv), ms([m.get("stack_tv") for m in M]) + f" [{fmt(mean([m.get('tuple_tv') for m in M]))}]",
                             ms(diff(ctv, ptv)), ms(diff(cn, pnll), 4)])
        L += table(["composer", "epoch", "composer TV", "product TV", "decoded stack TV [experts only]", "TV difference", "NLL difference"], rows)
        return L

    def table_f(self):
        L = ["## Table F. Optimisation-matched comparison", "",
             "Cumulative Adam steps (13 windows per epoch; pretrained composer includes 6,240 first-layer steps; the "
             "four-sensor product counts all four experts). Training time from the single-process benchmark. Matched "
             "rows: for each step budget, the largest predetermined checkpoint of each architecture within it.", ""]
        rows = []
        for key, label, *_ in ARCHS:
            for E in MAJOR:
                st = self.steps(key, E); t = self.seconds(key, E)
                rows.append([label, E, fmt(st), fmt(t, 0) + " s" if t else "–", fmt(int(mean(self.g(key, E, "params")) or 0)),
                             ms(self.g(key, E, "tv")), ms(self.g(key, E, "ns")), ms(self.g(key, E, "nll"), 4)])
        L += table(["architecture", "epochs", "training steps", "wall-clock (benchmark)", "parameters", "physical TV", "no-self TV", "NLL"], rows)
        rows = []
        for budget in (6240, 12480, 24960, 49920):
            for key, label, *_ in ARCHS:
                ok = [E for E in MAJOR if self.steps(key, E) <= budget]
                if not ok:
                    rows.append([fmt(budget), label, "–", "–", "–", "–"]); continue
                E = max(ok)
                rows.append([fmt(budget), label, E, fmt(self.steps(key, E)), fmt(mean(self.g(key, E, "tv"))), fmt(mean(self.g(key, E, "nll")), 4)])
        L += ["Step-matched view:", ""] + table(["step budget", "architecture", "checkpoint (epochs)", "steps used", "TV", "NLL"], rows)
        L += ["Unique environmental observations: 5,000 for every architecture (the same training prefix); total "
              "observation exposures = epochs × 4,990 transitions. No sample-efficiency claim is made: this study varies "
              "optimisation at a fixed sample count.", ""]
        rows = [[b["config"], f"{b['seconds_per_window'] * 1e3:.1f}", f"{b['inference_ms_per_step']:.3f}", f"{b['peak_rss_mb']:.0f}",
                 fmt(b["total_parameters"]), fmt(b["trainable_parameters"])] for b in self.bench.values()]
        L += ["Single-process cost benchmark (seed 0, 3 epochs, one thread, fresh process per configuration):", ""]
        L += table(["configuration", "ms / training window", "inference ms / step", "peak RSS (MB)", "total parameters", "trainable"], rows)
        return L

    def oracle_gap(self):
        L = ["## Oracle composer: gap to the four-expert oracle product", "",
             "G(E) = (TV₄₈₀ − TV_E) / (TV₄₈₀ − TV_oracle product), per seed (held-out). Same for no-self TV.", ""]
        rows = []
        for metric, okey in (("tv", "tv"), ("ns", "ns")):
            ref = [m.get(okey) for m in self.oracle_product]
            t480 = self.g("ora", 480, metric)
            for E in (960, 1920, 3840):
                tE = self.g("ora", E, metric)
                G = [None if None in (a, b, r) or a == r else (a - b) / (a - r) for a, b, r in zip(t480, tE, ref)]
                rows.append([metric.replace("ns", "no-self TV").replace("tv", "TV") if metric == "ns" else "TV", E, ms(tE), ms(ref), ms(G)])
        L += table(["metric", "epoch", "oracle composer", "oracle product", "G(E)"], rows)
        return L

    def pretrained_vs_product(self):
        L = ["## Pretrained composer versus its exact constituent product (paired, per seed; composer − product)", "",
             "Product: the Phase 13 pretrained four-sensor product (the composer's frozen first layer). Negative TV / "
             "positive accuracy differences favour the composer.", ""]
        rows = []
        for E in MAJOR:
            M = self.M("pre", E)
            for k, nm, p in (("tv", "physical TV", 3), ("ns", "no-self TV", 3), ("loc", "localisation", 3), ("o8", "8-step accuracy", 3),
                             ("nll", "NLL", 4)):
                rows.append([E, nm, ms([m.get(k) for m in M], p), ms([m.get(k) for m in self.p13_product], p),
                             ms(diff([m.get(k) for m in M], [m.get(k) for m in self.p13_product]), p)])
        L += table(["epoch", "metric", "composer", "product", "difference"], rows)
        return L

    def composer_diagnostics(self):
        L = ["## Composer diagnostics (held-out)", "",
             "Evidence strength: composer log-likelihood-ratio range (nats); prior strength: TV shift of the composer "
             "belief caused by the transition prior; context benefit = observation-only composer NLL − composer NLL at "
             "the same epoch (paired by seed).", ""]
        rows = []
        for key in ("ora", "pre", "rnd", "obs"):
            for E in MAJOR:
                M = self.M(key, E); Mo = self.M("obs", E)
                ctx_b = diff([m.get("nll") for m in Mo], [m.get("nll") for m in M]) if key != "obs" else [None] * 3
                rows.append([LABEL[key], E] + [ms([m.get(k) for m in M], p) for k, p in
                                              (("proto_eff", 2), ("proto_sep", 2), ("util", 3), ("llr", 2), ("prior_shift", 3),
                                               ("lesion_all", 4), ("lesion_ns", 4), ("lesion_ew", 4))] + [ms(ctx_b, 4)])
        L += table(["composer", "epoch", "effective prototypes", "within-class min separation", "clone utilisation",
                    "evidence LLR range", "prior shift TV", "lesion all ΔNLL", "lesion N+S ΔNLL", "lesion E+W ΔNLL",
                    "context benefit"], rows)
        rows = []
        for key in ("ora", "pre", "rnd", "obs"):
            for E in MAJOR:
                M = self.M(key, E)
                rows.append([LABEL[key], E] + [ms([m.get(f"co{h}") for m in M]) for h in HORIZONS] +
                            [ms([m.get(f"o{h}") for m in M]) for h in HORIZONS])
        L += ["Open-loop position accuracy: composer-only propagation vs native full-stack propagation "
              "(observation-only: composer only):", ""]
        L += table(["composer", "epoch", *[f"composer-only h={h}" for h in HORIZONS], *[f"full stack h={h}" for h in HORIZONS]], rows)
        rows = []
        for key in ("ora", "pre", "rnd", "obs"):
            for E in MAJOR:
                M = self.M(key, E)
                rows.append([LABEL[key], E] + [ms([m.get(k) for m in M]) for k in ("comp_emp_tv", "input_emp_tv", "stack_tv", "tuple_tv",
                                                                                     "stack_loc", "tuple_loc", "loc", "info")])
        L += ["Explicit vs empirically decoded dynamics (empirical values depend on the calibration decoder):", ""]
        L += table(["composer", "epoch", "composer empirical TV", "input product empirical TV", "full-stack tuple TV",
                    "experts-only tuple TV", "full-stack tuple localisation", "experts-only tuple localisation",
                    "composer localisation", "composer cell info"], rows)
        rows = []
        for seed in SEEDS:
            h = self.S.history("nll_srnd_k40", seed)
            for E in MAJOR:
                r = [x for x in h if x["epoch"] == E]
                if r:
                    r = r[0]
                    rows.append([seed, E] + [fmt(r.get(f"grad_expert{k}") or r.get(f"composer_grad_norm_expert{k}"), 4) for k in range(1, 5)] +
                                [fmt(r.get(f"alignment_expert{k}")) for k in range(1, 5)])
        L += ["Random E2E: expert gradient norms (epoch mean) and composer/own-NLL gradient alignment:", ""]
        L += table(["seed", "epoch", *[f"grad {s}" for s in SENSORS], *[f"alignment {s}" for s in SENSORS]], rows)
        return L

    def random_experts(self):
        L = ["## Random end-to-end experts: do they acquire dynamics?", ""]
        rows = []
        for E in MAJOR:
            M = self.M("rnd", E)
            rows.append([E] + [ms([m.get(f"e2e_{s}_tv") for m in M]) for s in SENSORS] +
                        [ms([m.get("e2e_prod_tv") for m in M]), ms([m.get("e2e_prod_ns") for m in M]), ms([m.get("e2e_prod_loc") for m in M])])
        L += table(["epoch", *[f"{s} abstract TV" for s in SENSORS], "product TV", "product no-self TV", "product localisation"], rows)
        return L

    def products_section(self, R):
        L = ["## Four-expert products reconstructed from longer-trained experts (no composer)", "",
             "North / south at 480 epochs (converged on every seed); east / west at the stated budget. Cost: all four "
             "experts' training steps.", ""]
        rows = []
        for E in MAJOR:
            M = self.M("sprod", E)
            rows.append([E, fmt(self.steps("sprod", E))] + [ms([m.get(k) for m in M], p) for k, p in
                                                           (("nll", 4), ("tv", 3), ("ns", 3), ("loc", 3), ("info", 3), ("o8", 3),
                                                            ("inconsistent", 3), ("ew_red", 3), ("ew_comp", 3), ("redundancy", 3),
                                                            ("complementarity", 3))])
        L += table(["E/W epochs", "total steps", "NLL", "TV", "no-self TV", "localisation", "cell info", "8-step", "inconsistency",
                    "E/W redundancy", "E/W complementarity", "redundancy", "complementarity"], rows)
        rows = [[nm, ms(r["nll"], 4), ms(r["tv"]), ms(r["ns"]), ms(r["loc"]), ms(r["o8"])] for nm, r in R.items()]
        for key in ("nllmono", "jepamono"):
            for E in (120, 3840):
                rows.append([f"{LABEL[key]} @{E}", ms(self.g(key, E, "nll"), 4), ms(self.g(key, E, "tv")), ms(self.g(key, E, "ns")),
                             ms(self.g(key, E, "loc")), ms(self.g(key, E, "o8"))])
        L += ["References:", ""] + table(["model", "NLL", "TV", "no-self TV", "localisation", "8-step"], rows)
        return L

    def doubling(self):
        L = ["## Change across doubling intervals (held-out; later − earlier; TV/NLL negative = improvement)", ""]
        rows = []
        pairs = ((120, 480), (480, 960), (960, 1920), (1920, 3840))
        for key, label, *_ in ARCHS:
            for metric, p in (("tv", 3), ("ns", 3), ("nll", 4), ("loc", 3)):
                ds = [mean(diff(self.g(key, b, metric), self.g(key, a, metric))) for a, b in pairs]
                rate = (ds[3] / ds[2]) if ds[2] not in (None, 0) and ds[3] is not None else None
                rows.append([label, metric, *[fmt(d, p) for d in ds], fmt(rate, 2)])
        L += table(["architecture", "metric", "120→480", "480→960", "960→1920", "1920→3840", "ratio last / previous"], rows)
        rows = []
        for s in ("east", "west"):
            for metric in ("tv", "sensor_nll_bits"):
                ds = [mean(diff(self.g("sprod", b, f"{s}_{metric}"), self.g("sprod", a, f"{s}_{metric}"))) for a, b in pairs]
                rows.append([s, metric, *[fmt(d, 4) for d in ds]])
        L += ["Sensory experts:", ""] + table(["expert", "metric", "120→480", "480→960", "960→1920", "1920→3840"], rows)
        return L

    def val_curve(self, key, metric, seed):
        _, _, fam, arm, kind = next(a for a in ARCHS if a[0] == key)
        es = self.S.epochs("val", fam)
        return [(E, metrics(kind, arm, self.S.case("val", fam, arm, E, seed)).get(metric)) for E in es]

    def classification(self):
        L = ["## Convergence classification (validation curves, every 120 epochs)", "",
             "Rule (fixed before reading the results): over the final doubling interval 1,920 → 3,840, predictive "
             "learning continues if validation NLL falls by more than 0.005 bits; dynamical learning continues if "
             "validation TV falls by more than 0.02. Oscillatory: ≥ 3 sign reversals of 120-epoch TV changes larger than "
             "0.02 after epoch 1,920. Overfitting: training NLL falls while validation NLL rises by more than 0.005 bits "
             "over the final doubling. Persistent poor solution: final TV > 0.30 with no continuing dynamical learning.", ""]
        rows = []
        for key, label, fam, arm, kind in ARCHS:
            if key == "sprod":
                continue
            for seed in SEEDS:
                tv = dict(self.val_curve(key, "tv", seed)); nl = dict(self.val_curve(key, "nll", seed))
                if 1920 not in tv or 3840 not in tv or tv[1920] is None or tv[3840] is None:
                    rows.append([label, seed] + ["–"] * 5); continue
                dtv, dnll = tv[3840] - tv[1920], nl[3840] - nl[1920]
                h = self.S.history(arm, seed)
                trk = "train_nll_bits" if any("train_nll_bits" in r for r in h) else "train_loss"
                tr = {r["epoch"]: r.get(trk) for r in h}
                dtr = (tr.get(3840) - tr.get(1920)) if tr.get(3840) is not None and tr.get(1920) is not None else None
                es = sorted(e for e in tv if e >= 1920 and tv[e] is not None)
                steps_ = [tv[b] - tv[a] for a, b in zip(es, es[1:])]
                big = [d for d in steps_ if abs(d) > 0.02]
                reversals = sum(1 for a, b in zip(big, big[1:]) if np.sign(a) != np.sign(b))
                pred, dyn_ = dnll < -0.005, dtv < -0.02
                labels = []
                if reversals >= 3:
                    labels.append("oscillatory")
                if dtr is not None and dtr < 0 and dnll > 0.005:
                    labels.append("overfitting")
                labels.append({(True, True): "continued predictive and dynamical learning",
                               (True, False): "dynamical convergence with ongoing predictive learning",
                               (False, True): "predictive convergence with ongoing dynamical learning",
                               (False, False): "apparent convergence of both"}[(pred, dyn_)])
                if tv[3840] > 0.30 and not dyn_:
                    labels.append("persistent poor solution")
                rows.append([label, seed, fmt(dnll, 4), fmt(dtv), fmt(dtr, 4), reversals, "; ".join(labels)])
        L += table(["architecture", "seed", "Δ val NLL", "Δ val TV", "Δ train objective", "TV reversals", "classification"], rows)
        rows = []
        for s in ("east", "west"):
            for seed in SEEDS:
                c = {E: metrics("product", "pretrain", self.S.case("val", "products", "pretrain", E, seed)) for E in self.S.epochs("val", "products")}
                if 1920 in c and 3840 in c:
                    dtv = (c[3840].get(f"{s}_tv") or 0) - (c[1920].get(f"{s}_tv") or 0)
                    dn = (c[3840].get(f"{s}_sensor_nll_bits") or 0) - (c[1920].get(f"{s}_sensor_nll_bits") or 0)
                    rows.append([s, seed, fmt(dn, 4), fmt(dtv), fmt(c[3840].get(f"{s}_tv")), c[3840].get(f"{s}_best")])
        L += ["Sensory experts (same rule on abstract column TV and validation sensor NLL):", ""]
        L += table(["expert", "seed", "Δ val sensor NLL", "Δ val TV", "final val TV", "final identified"], rows)
        return L

    def nll_vs_tv_convergence(self):
        L = ["## Does NLL converge before the dynamics? (validation curves)", "",
             "Convergence epoch = first epoch after which the metric stays within a tolerance of its final (3,840) "
             "value: 0.005 bits for NLL, 0.02 for TV.", ""]
        rows, first = [], []
        for key, label, fam, arm, kind in ARCHS:
            if key == "sprod":
                continue
            for seed in SEEDS:
                c = {}
                for metric, tol in (("nll", 0.005), ("tv", 0.02)):
                    curve = [(E, v) for E, v in self.val_curve(key, metric, seed) if v is not None]
                    if not curve:
                        c[metric] = None; continue
                    final = curve[-1][1]
                    ep = curve[-1][0]
                    for E, _ in reversed(curve):
                        if all(abs(v - final) <= tol for E2, v in curve if E2 >= E):
                            ep = E
                    c[metric] = ep
                if None not in c.values():
                    first.append(np.sign(c["tv"] - c["nll"]))
                rows.append([label, seed, c.get("nll"), c.get("tv"),
                             "NLL first" if c.get("nll") and c.get("tv") and c["nll"] < c["tv"] else
                             ("TV first" if c.get("nll") and c.get("tv") and c["tv"] < c["nll"] else "same")])
        L += table(["architecture", "seed", "NLL convergence epoch", "TV convergence epoch", "order"], rows)
        if first:
            L += [f"NLL converged before TV in {sum(1 for f in first if f > 0)} of {len(first)} trajectories; TV first in "
                  f"{sum(1 for f in first if f < 0)}; same checkpoint in {sum(1 for f in first if f == 0)}.", ""]
        return L

    def per_seed_appendix(self):
        L = ["## Appendix: per-seed held-out metrics at every predetermined budget", ""]
        for key, label, *_ in ARCHS:
            rows = []
            for E in MAJOR:
                M = self.M(key, E)
                rows.append([E] + [ms([m.get(k) for m in M], p) for k, p in
                                   (("nll", 4), ("tv", 3), ("ns", 3), ("loc", 3), ("o1", 3), ("o2", 3), ("o4", 3), ("o8", 3),
                                    ("info", 3), ("coverage", 3), ("util", 3))])
            L += [f"### {label}", ""] + table(["epochs", "NLL", "TV", "no-self TV", "localisation", "open h=1", "h=2", "h=4", "h=8",
                                               "cell info", "state coverage", "clone utilisation"], rows)
            if key in ("nllprod", "jepaprod"):
                rows = [[E, ms(self.g(key, E, "cond_tv")), ms(self.g(key, E, "cond_ns")), ms(self.g(key, E, "emp_tv"))] for E in MAJOR]
                L += table(["epochs", "obs-conditioned joint TV", "obs-conditioned no-self TV", "empirical TV (soft decoder)"], rows)
        return L

    # ---------------------------------------------------------------- plots
    def plots(self):
        rep = self.out / "report"; rep.mkdir(exist_ok=True)
        colours = {k: plt.cm.tab20(i) for i, (k, *_) in enumerate(ARCHS)}
        panels = [("train", "training objective"), ("vnll", "validation NLL (bits)"), ("tv", "physical TV"), ("ns", "no-self TV"),
                  ("info", "conditional cell information"), ("loc", "localisation"), ("o1", "open-loop h=1"), ("o8", "open-loop h=8")]
        fig, axes = plt.subplots(2, 4, figsize=(20, 9)); axes = axes.ravel()
        for key, label, fam, arm, kind in ARCHS:
            if key == "sprod":
                continue
            for seed in SEEDS:
                h = self.S.history(arm, seed)
                if h:
                    trk = "train_nll_bits" if "train_nll_bits" in h[0] else "train_loss"
                    axes[0].plot([r["adam_steps"] for r in h], [r[trk] for r in h], color=colours[key], lw=.5,
                                 label=label if seed == 0 else None)
                for ax, metric in zip(axes[1:], ("nll", "tv", "ns", "info", "loc", "o1", "o8")):
                    c = [(E * STEPS_PER_EPOCH, v) for E, v in self.val_curve(key, metric, seed) if v is not None]
                    if c:
                        ax.plot(*zip(*c), color=colours[key], lw=.8, alpha=.8)
        for ax, (_, t) in zip(axes, panels):
            logscale(ax, "x"); ax.set_title(t, fontsize=9); ax.set_xlabel("Adam steps (composer / own)", fontsize=8); ax.grid(alpha=.3)
        logscale(axes[0], "y"); logscale(axes[1], "y"); axes[0].legend(fontsize=6)
        fig.tight_layout(); fig.savefig(rep / "convergence_validation.png", dpi=130); plt.close(fig)

        fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
        es = self.S.epochs("val", "products")
        for i, s in enumerate(("east", "west")):
            for seed in SEEDS:
                c = [(E, metrics("product", "pretrain", self.S.case("val", "products", "pretrain", E, seed))) for E in es]
                axes[0].plot([E for E, _ in c], [m.get(f"{s}_tv") for _, m in c], color=plt.cm.Set1(i + 2), lw=.8, label=f"{s}" if seed == 0 else None)
                axes[1].plot([E for E, _ in c], [m.get(f"{s}_sensor_nll_bits") for _, m in c], color=plt.cm.Set1(i + 2), lw=.8)
                axes[2].plot([E for E, _ in c], [m.get(f"{s}_info_given_sensor") for _, m in c], color=plt.cm.Set1(i + 2), lw=.8)
        for seed in SEEDS:
            c = [(E, metrics("product", "pretrain", self.S.case("val", "products", "pretrain", E, seed))) for E in es]
            axes[3].plot([E for E, _ in c], [m.get("tv") for _, m in c], color="k", lw=.8)
        for ax, t in zip(axes, ("E/W abstract column TV", "E/W sensor NLL (bits)", "column information | sensor", "four-sensor product TV")):
            logscale(ax, "x"); ax.set_title(t, fontsize=9); ax.set_xlabel("epochs (E/W)"); ax.grid(alpha=.3)
        logscale(axes[1], "y"); axes[0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(rep / "convergence_sensory_experts.png", dpi=130); plt.close(fig)

        fig, axes = plt.subplots(2, 3, figsize=(17, 9)); axes = axes.ravel()
        for key, label, *_ in ARCHS:
            pts = [(self.steps(key, E), self.seconds(key, E), mean(self.g(key, E, "params")) or (712 if key == "sprod" else None),
                    mean(self.g(key, E, "tv")), mean(self.g(key, E, "ns")), mean(self.g(key, E, "nll")), E) for E in MAJOR]
            pts = [p for p in pts if p[3] is not None]
            if not pts:
                continue
            c = colours[key]
            axes[0].plot([p[2] for p in pts], [p[5] for p in pts], "o-", color=c, ms=3, lw=.6, label=label)
            axes[1].plot([p[2] for p in pts], [p[3] for p in pts], "o-", color=c, ms=3, lw=.6)
            axes[2].plot([p[2] for p in pts], [p[4] for p in pts], "o-", color=c, ms=3, lw=.6)
            axes[3].plot([p[0] for p in pts], [p[3] for p in pts], "o-", color=c, ms=3, lw=.6)
            if all(p[1] for p in pts):
                axes[4].plot([p[1] for p in pts], [p[3] for p in pts], "o-", color=c, ms=3, lw=.6)
            axes[5].plot([p[3] for p in pts], [p[5] for p in pts], "o-", color=c, ms=3, lw=.6)
        titles = [("parameters", "NLL"), ("parameters", "physical TV"), ("parameters", "no-self TV"), ("training steps", "physical TV"),
                  ("training time (s, benchmark)", "physical TV"), ("physical TV", "NLL")]
        for ax, (xl, yl) in zip(axes, titles):
            ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid(alpha=.3)
            if xl != "physical TV":
                logscale(ax, "x")
            if yl == "NLL":
                logscale(ax, "y")
        axes[0].legend(fontsize=6)
        fig.suptitle("Held-out, means over seeds; points = 120 / 480 / 960 / 1,920 / 3,840 epochs (each line ends at 3,840)", fontsize=9)
        fig.tight_layout(); fig.savefig(rep / "frontier.png", dpi=130); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    Report(args.output.resolve()).build()


if __name__ == "__main__":
    main()
