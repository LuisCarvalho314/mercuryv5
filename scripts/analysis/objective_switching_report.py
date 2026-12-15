"""Figures and report for the JEPA <-> NLL objective-switching study (scripts/run_objective_switching.py).

Iterations are cumulative: 0-5,000 = the original mechanism-study training (grey, context), 5,000-10,000 = after the
switch. Colour = condition family (validated categorical palette, fixed order), line style = Adam state
(solid retained, dashed reset); thin lines = seeds, thick = mean of seeds.

PYTHONPATH=.:src .venv/bin/python scripts/analysis/objective_switching_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "results/diagnostics/jepa_objective_switching_l23"
MECH = ROOT / "results/diagnostics/jepa_mechanism_l23"
SEEDS = (0, 1, 2)
SW = 5000
LN2 = np.log(2)
BASE = "level=23/seed={s}/steps=5000/{arm}"
MODES = ("filter", "smoothed", "viterbi")
FAM = {"nll_cont": ("#257de0", "NLL → NLL"), "jepa_cont": ("#f47230", "JEPA → JEPA"), "n2j_ema": ("#00b894", "NLL → JEPA (EMA teacher)"),
       "n2j_student": ("#f2a600", "NLL → JEPA (student teacher)"), "j2n": ("#ee7fac", "JEPA → NLL")}
CONDS = [c for f in FAM for c in (f, f + "_reset")]
ORIG = {"nll": "#8c8c8c", "jepa": "#4d4d4d"}
INK, INK2 = "#191919", "#666666"
SPARSE = (0, 100, 500, 1000, 2500, 5000)
START = {c: ("nll" if c.startswith(("nll", "n2j")) else "jepa") for c in CONDS}
CONTROL = {c: ("nll_cont" if START[c] == "nll" else "jepa_cont") for c in CONDS}

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 9, "axes.titlecolor": INK, "legend.fontsize": 7, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e6e6e6", "grid.linewidth": .6})


def fam(c):
    return c[:-6] if c.endswith("_reset") else c


def style(c):
    return dict(color=FAM[fam(c)][0], ls="--" if c.endswith("_reset") else "-")


def label(c):
    return FAM[fam(c)][1] + (", Adam reset" if c.endswith("_reset") else "")


def jl(p):
    out = []
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def load():
    H, G, E = {}, {}, {}
    for c in CONDS:
        for s in SEEDS:
            r = D / "runs" / c / f"seed={s}"
            H[c, s] = jl(r / "history.jsonl"); G[c, s] = jl(r / "diagnostics.jsonl")
    for o in ("nll", "jepa"):
        for s in SEEDS:
            r = MECH / "runs" / o / f"seed={s}"
            H["orig_" + o, s] = jl(r / "history.jsonl"); G["orig_" + o, s] = jl(r / "diagnostics.jsonl")
    for root, tag, shift in ((D / "test" / "switch", None, SW), (MECH / "test" / "mech", "orig", 0)):
        for ep in sorted(root.glob("epoch=*"), key=lambda p: int(p.name.split("=")[1])):
            it = int(ep.name.split("=")[1])
            arms = [(c, r, f"{c}_{r}") for c in CONDS for r in ("student", "teacher")] if tag is None else \
                   [(f"orig_{o}", r, f"{o}_{r}") for o in ("nll", "jepa") for r in ("student", "teacher")]
            for key, role, arm in arms:
                for s in SEEDS:
                    rec = {}
                    for mode in MODES:
                        sfx = "" if mode == "filter" else f"_{mode}"; pre = "" if mode == "filter" else f"{mode}:"
                        for f in ((ep / BASE.format(s=s, arm=arm) / "row.json") if mode == "filter" else None,
                                  ep / f"dynamics{sfx}" / BASE.format(s=s, arm=arm) / "case.json",
                                  ep / f"extra{sfx}" / (BASE.format(s=s, arm=arm) + ".json")):
                            if f is not None and f.exists():
                                rec.update({pre + k: v for k, v in json.loads(f.read_text()).items() if isinstance(v, (int, float))})
                    if rec:
                        E.setdefault((key, role, s), {})[it + shift] = rec
    return H, G, E


def hseries(rows, key, shift, scale=1.):
    x = np.array([r["iteration"] + shift for r in rows if key in r], float)
    return x, np.array([r[key] for r in rows if key in r], float) * scale


def eseries(E, key, role, s, k):
    d = E.get((key, role, s), {})
    its = sorted(i for i in d if k in d[i])
    return np.array(its, float), np.array([d[i][k] for i in its], float)


def draw(ax, getter, conds, orig=True, mean_only=False):
    """getter(cond_or_orig, seed) -> (x, y). Original trajectories (pre-switch) in grey."""
    keys = (["orig_nll", "orig_jepa"] if orig else []) + list(conds)
    for k in keys:
        xs, ys = [], []
        for s in SEEDS:
            x, y = getter(k, s)
            if len(x):
                xs.append(x); ys.append(y)
                if not mean_only:
                    st = dict(color=ORIG[k[5:]], ls="-") if k.startswith("orig") else style(k)
                    ax.plot(x, y, lw=.5, alpha=.35, **st)
        if not ys:
            continue
        n = min(map(len, ys)); x0 = xs[int(np.argmin([len(x) for x in xs]))][:n]
        m = np.mean([y[:n] for y in ys], 0)
        st = dict(color=ORIG[k[5:]], ls="-") if k.startswith("orig") else style(k)
        ax.plot(x0, m, lw=1.6, label=("original " + k[5:].upper() + " training") if k.startswith("orig") else label(k), **st)
    ax.axvline(SW, color=INK, lw=.8, ls=":")
    ax.grid(True)


def mark_switch(ax):
    ax.annotate("switch", xy=(SW, 1), xycoords=("data", "axes fraction"), xytext=(3, -10), textcoords="offset points",
                fontsize=7, color=INK2)


def H_get(H, key, scale=1.):
    def g(k, s):
        return hseries(H.get((k, s), []), key, 0 if k.startswith("orig") else SW, scale)
    return g


def E_get(E, key, role="student"):
    def g(k, s):
        return eseries(E, k, role, s, key)
    return g


def save(fig, name):
    fig.savefig(D / f"{name}.png", dpi=180, bbox_inches="tight"); plt.close(fig)


def figures(H, G, E):
    groups = {"NLL start": [c for c in CONDS if START[c] == "nll"], "JEPA start": [c for c in CONDS if START[c] == "jepa"]}
    # 1 NLL
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for j, (g, cs) in enumerate(groups.items()):
        draw(ax[0, j], H_get(H, "nll", 1 / LN2), cs); ax[0, j].set_yscale("log"); ax[0, j].set_title(f"{g}: training observation NLL (bits)")
        draw(ax[1, j], E_get(E, "nll_bits"), cs); ax[1, j].set_yscale("log"); ax[1, j].set_title(f"{g}: held-out observation NLL (bits)")
        ax[1, j].set_xlabel("cumulative Adam iteration"); ax[0, j].set_ylim(top=.5); ax[1, j].set_ylim(top=1.)
        mark_switch(ax[0, j])
    ax[0, 0].legend(loc="upper right"); ax[0, 1].legend(loc="upper right")
    save(fig, "fig1_nll")
    # 2 structure
    keys = [("mono_analytical_canonical_action_tv", "physical TV (held-out, filtering)"), ("mono_caldecoded_position_accuracy", "localisation accuracy"),
            ("mono_analytical_canonical_purity", "canonical purity"), ("open8_mono_position_accuracy", "open-loop h = 8 position accuracy")]
    fig, ax = plt.subplots(4, 2, figsize=(11, 13), sharex=True)
    for i, (k, t) in enumerate(keys):
        for j, (g, cs) in enumerate(groups.items()):
            draw(ax[i, j], E_get(E, k), cs); ax[i, j].set_title(f"{g}: {t}")
    for j in range(2):
        ax[-1, j].set_xlabel("cumulative Adam iteration"); ax[0, j].legend(loc="upper right")
    save(fig, "fig2_structure")
    # 3 clones: effective clones + occupancy heatmaps (seed 0)
    fig = plt.figure(figsize=(12, 9))
    gs = fig.add_gridspec(3, 4)
    a0 = fig.add_subplot(gs[0, :2]); a1 = fig.add_subplot(gs[0, 2:])
    for a, (g, cs) in zip((a0, a1), groups.items()):
        def g_eff(k, s):
            return hseries(G.get((k, s), []), "student_filtered_effective_clones", 0 if k.startswith("orig") else SW)
        draw(a, g_eff, cs); a.set_title(f"{g}: effective clones (student filtered, marginal)"); a.legend(loc="lower right")
    order = None
    for idx, c in enumerate(("nll_cont", "n2j_ema", "n2j_student", "jepa_cont", "j2n", "j2n_reset")):
        a = fig.add_subplot(gs[1 + idx // 3, idx % 3 + (1 if idx // 3 else 0) - (1 if idx // 3 and idx % 3 == 2 else 0)]) if False else \
            fig.add_subplot(gs[1 + idx // 3, idx % 3])
        pre = [r for r in G.get(("orig_" + START[c], 0), []) if "occ_student_filtered" in r]
        post = [r for r in G.get((c, 0), []) if "occ_student_filtered" in r]
        if not post:
            a.set_visible(False); continue
        M = np.array([r["occ_student_filtered"] for r in pre + post]).T
        x = np.array([r["iteration"] for r in pre] + [r["iteration"] + SW for r in post])
        if order is None:
            order = np.argsort(-M[:, len(pre) - 1]) if len(pre) else np.arange(M.shape[0])
        im = a.imshow(np.log10(M[order] + 1e-5), aspect="auto", cmap="Blues", vmin=-4, vmax=np.log10(.2),
                      extent=(x[0], x[-1], M.shape[0], 0), interpolation="nearest")
        a.axvline(SW, color=INK, lw=.8, ls=":"); a.set_title(f"seed 0, {label(c)}", fontsize=8)
        a.set_ylabel("clone (sorted by NLL occupancy at switch)", fontsize=6); a.set_xlabel("cumulative iteration", fontsize=7)
    cax = fig.add_subplot(gs[1:, 3]); cax.set_visible(False)
    fig.colorbar(im, ax=cax, fraction=.5, label="log10 occupancy (mean posterior mass)")
    fig.tight_layout(); save(fig, "fig3_clones")
    # 4 gradients
    fig, ax = plt.subplots(2, 4, figsize=(16, 7), sharex=True)
    for j, (g, cs) in enumerate(groups.items()):
        for i, (k, t, logy) in enumerate((("grad_nll_norm", "‖g_NLL‖", True), ("grad_latent_norm", "‖g_latent‖", True),
                                          ("grad_latent_over_nll", "‖g_latent‖ / ‖g_NLL‖", True), ("cos_nll_latent", "cos(g_NLL, g_latent)", False))):
            def gg(kk, s, k=k):
                return hseries(G.get((kk, s), []), k, 0 if kk.startswith("orig") else SW)
            draw(ax[j, i], gg, cs, mean_only=True); ax[j, i].set_title(f"{g}: {t}")
            if logy:
                ax[j, i].set_yscale("log")
        ax[j, 0].legend(loc="lower left", fontsize=6)
    for a in ax[-1]:
        a.set_xlabel("cumulative Adam iteration")
    save(fig, "fig4_gradients")
    # 5 objective-structure space
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for a, (g, cs) in zip(ax, groups.items()):
        for k in ["orig_nll", "orig_jepa"] + cs:
            xs, ys = [], []
            for s in SEEDS:
                d = E.get((k, "student", s), {})
                its = sorted(i for i in d if "nll_bits" in d[i] and "mono_analytical_canonical_action_tv" in d[i])
                if its:
                    xs.append([d[i]["nll_bits"] for i in its]); ys.append([d[i]["mono_analytical_canonical_action_tv"] for i in its])
            if not xs:
                continue
            n = min(map(len, xs))
            st = dict(color=ORIG[k[5:]], ls="-") if k.startswith("orig") else style(k)
            a.plot(np.mean([x[:n] for x in xs], 0), np.mean([y[:n] for y in ys], 0), marker="o", ms=3, lw=1.4,
                   label=("original " + k[5:].upper()) if k.startswith("orig") else label(k), **st)
        a.set_xscale("log"); a.invert_xaxis(); a.grid(True); a.set_xlabel("held-out NLL (bits, log; training proceeds →)")
        a.set_title(f"{g}: trajectories in objective–structure space (mean of seeds)"); a.legend(fontsize=6)
    ax[0].set_ylabel("physical TV (held-out)"); ax[0].set_xlim(right=.08); ax[1].set_xlim(right=.08)
    for a in ax:
        a.set_xlim(left=.4)
    save(fig, "fig5_tv_vs_nll")
    # 6 reactivation (NLL -> JEPA): mass on clones inactive at the switch
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for c in [x for x in CONDS if START[x] == "nll"]:
        for s in SEEDS:
            post = [r for r in G.get((c, s), []) if "occ_student_filtered" in r]
            if not post:
                continue
            M = np.array([r["occ_student_filtered"] for r in post]); x = np.array([r["iteration"] for r in post])
            inactive = M[0] < 0.1 / M.shape[1]
            ax[0].plot(x, M[:, inactive].sum(1), lw=1.2 if s == 0 else .6, alpha=1 if s == 0 else .5, label=label(c) if s == 0 else None, **style(c))
            ax[1].plot(x, (M[:, inactive] > 0.5 / M.shape[1]).sum(1), lw=1.2 if s == 0 else .6, alpha=1 if s == 0 else .5, **style(c))
    ax[0].set_title("occupancy mass on clones inactive at the switch (< 0.1/N)"); ax[0].set_xlabel("iterations after switch"); ax[0].legend(fontsize=6)
    ax[1].set_title("number of those clones reactivated (> 0.5/N)"); ax[1].set_xlabel("iterations after switch")
    for a in ax:
        a.grid(True); a.set_xscale("symlog", linthresh=10)
    save(fig, "fig6_reactivation")
    # 7 retention (JEPA -> NLL)
    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    cs = [c for c in CONDS if START[c] == "jepa"]
    draw(ax[0], E_get(E, "mono_analytical_canonical_action_tv"), cs, orig=False); ax[0].set_title("physical TV")
    def g_eff(k, s):
        return hseries(G.get((k, s), []), "student_filtered_effective_clones", SW)
    def g_lat(k, s):
        return hseries(H.get((k, s), []), "latent", SW)
    draw(ax[1], g_eff, cs, orig=False); ax[1].set_title("effective clones")
    draw(ax[2], g_lat, cs, orig=False); ax[2].set_title("latent KL vs own EMA teacher (nats)")
    draw(ax[3], E_get(E, "nll_bits"), cs, orig=False); ax[3].set_title("held-out NLL (bits)")
    ax[0].legend(fontsize=6)
    for a in ax:
        a.set_xlabel("cumulative Adam iteration")
    save(fig, "fig7_retention")
    # 8 Adam retained vs reset
    fig, ax = plt.subplots(2, 5, figsize=(19, 7))
    for j, f in enumerate(FAM):
        draw(ax[0, j], H_get(H, "nll", 1 / LN2), [f, f + "_reset"], orig=False); ax[0, j].set_yscale("log")
        ax[0, j].set_title(f"{FAM[f][1]}: training NLL (bits)")
        draw(ax[1, j], E_get(E, "mono_analytical_canonical_action_tv"), [f, f + "_reset"], orig=False)
        ax[1, j].set_title(f"{FAM[f][1]}: physical TV"); ax[1, j].set_xlabel("cumulative Adam iteration")
        ax[0, j].legend(fontsize=6)
    save(fig, "fig8_adam_reset")


# =========================================================================== tables
def f3(v):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.3f}" if abs(v) >= 1e-3 else f"{v:.1e}")


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]


def ev(E, k, role, s, it, key):
    return E.get((k, role, s), {}).get(it, {}).get(key, np.nan)


def gv(G, k, s, it, key):
    for r in G.get((k, s), []):
        if r["iteration"] == it and key in r:
            return r[key]
    return np.nan


def hv(H, k, s, it, key):
    rows = H.get((k, s), [])
    return rows[it - 1][key] if 0 < it <= len(rows) and key in rows[it - 1] else np.nan


def displacement(c, s, it):
    a = D / "runs" / c / f"seed={s}" / f"iteration={it}.npz"; z = D / "runs" / c / f"seed={s}" / "iteration=0.npz"
    b = D / "runs" / CONTROL[c] / f"seed={s}" / f"iteration={it}.npz"
    if not (a.exists() and z.exists()):
        return np.nan, np.nan, np.nan
    A, Z = np.load(a)["W"], np.load(z)["W"]
    def T(W):
        e = np.exp(W - W.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)
    from_switch = float(np.linalg.norm(A - Z))
    if b.exists() and c != CONTROL[c]:
        B = np.load(b)["W"]
        return from_switch, float(np.linalg.norm(A - B)), float(0.5 * np.abs(T(A) - T(B)).sum(-1).mean())
    return from_switch, np.nan, np.nan


def report(H, G, E):
    L = ["# JEPA ↔ NLL objective switching (40-clone monolith, level 23, N = 5000, JAX CPU float64)", "",
         "All conditions start from the iteration-5,000 checkpoints of the mechanism study and run 5,000 further "
         "full-sequence Adam iterations (total budget 10,000 everywhere). Iterations below count from the switch "
         "unless marked cumulative. Means over seeds 0–2 unless stated. Held-out metrics use the evaluation walks "
         "(seed 10000) and calibration walks (seed 20000) of all previous studies.", "",
         "Figures: fig1_nll, fig2_structure, fig3_clones, fig4_gradients, fig5_tv_vs_nll, fig6_reactivation, fig7_retention, "
         "fig8_adam_reset (.png in this directory).", ""]
    v = json.loads((D / "validation.json").read_text()) if (D / "validation.json").exists() else {}
    if v:
        L += ["## Validation: continuation reproduces uninterrupted optimisation", "",
              "Restarting from the iteration-4,750 checkpoint with its saved W, teacher and Adam state and training 250 "
              "iterations reproduces the original iteration-5,000 checkpoint:", ""]
        L += table(["run", "W", "teacher", "Adam μ", "Adam ν", "Adam count"],
                   [[k] + [("bitwise" if r[x]["bitwise_identical"] else f"diff {r[x]['max_abs_diff']:.1e}") for x in ("W", "teacher", "adam_mu", "adam_nu", "adam_count")]
                    for k, r in v.items()])
    its = (0, 1, 10, 100, 500, 1000, 2500, 5000)
    keys = (("hist", "nll", "train NLL (bits)", 1 / LN2), ("eval", "nll_bits", "held-out NLL", 1), ("eval", "mono_analytical_canonical_action_tv", "physical TV", 1),
            ("eval", "mono_analytical_canonical_nonself_tv", "no-self TV", 1), ("eval", "mono_caldecoded_position_accuracy", "localisation", 1),
            ("eval", "mono_analytical_canonical_purity", "purity", 1), ("eval", "open8_mono_position_accuracy", "open-loop h=8", 1),
            ("diag", "student_filtered_effective_clones", "effective clones", 1), ("hist", "latent", "latent KL", 1))
    for c in CONDS:
        rows = []
        for it in its:
            row = [it]
            for src, k, _, sc in keys:
                if src == "hist":
                    vals = [hv(H, c, s, it, k) * sc if it else gv(G, c, s, 0, {"nll": "loss_nll", "latent": "loss_latent"}[k]) * sc for s in SEEDS]
                elif src == "diag":
                    vals = [gv(G, c, s, it, k) for s in SEEDS]
                else:
                    vals = [ev(E, c, "student", s, it + SW, k) for s in SEEDS]
                row.append(f3(np.nanmean(vals)) if not np.all(np.isnan(vals)) else "–")
            rows.append(row)
        L += [f"## {label(c)}", ""] + table(["iterations after switch"] + [t for _, _, t, _ in keys], rows)
    # final per seed
    rows = []
    for s in SEEDS:
        for c in CONDS:
            vals = [ev(E, c, "student", s, 2 * SW, k) for _, k, _, _ in keys[1:7]]
            rows.append([s, label(c)] + [f3(x) for x in vals] + [f3(gv(G, c, s, SW, "student_filtered_effective_clones"))])
    L += ["## Individual seeds, 5,000 iterations after the switch (students)", ""]
    L += table(["seed", "condition"] + [t for _, _, t, _ in keys[1:7]] + ["effective clones"], rows)
    # readouts at sparse checkpoints
    for k, t in (("mono_analytical_canonical_action_tv", "physical TV"), ("mono_caldecoded_position_accuracy", "localisation")):
        rows = []
        for c in CONDS:
            for it in (0, 1000, 5000):
                row = [label(c), it]
                for mode in MODES:
                    key = k if mode == "filter" else f"{mode}:{k}"
                    for role in ("student", "teacher"):
                        vals = [ev(E, c, role, s, it + SW, key) for s in SEEDS]
                        row.append(f3(np.nanmean(vals)) if not np.all(np.isnan(vals)) else "–")
                rows.append(row)
        L += [f"## {t}: filtering / smoothed / Viterbi readouts, students (S) and EMA teachers (T)", ""]
        L += table(["condition", "after switch"] + [f"{m} {r}" for m in MODES for r in ("S", "T")], rows)
    # reactivation
    rows = []
    for c in [x for x in CONDS if START[x] == "nll"]:
        for s in SEEDS:
            post = [r for r in G.get((c, s), []) if "occ_student_filtered" in r]
            if not post:
                continue
            M = np.array([r["occ_student_filtered"] for r in post]); x = [r["iteration"] for r in post]
            inactive = M[0] < 0.1 / M.shape[1]
            last = M[-1]
            react = int((last[inactive] > 0.5 / M.shape[1]).sum())
            active0 = ~inactive
            redistribution = float(0.5 * np.abs(last[active0] / last[active0].sum() - M[0][active0] / M[0][active0].sum()).sum())
            rows.append([label(c), s, int(inactive.sum()), f3(float(M[0][inactive].sum())), f3(float(last[inactive].sum())), react,
                         f3(redistribution), x[-1]])
    L += ["## Clone reactivation after NLL → JEPA (student filtered occupancy on the training sequence)", "",
          "Inactive at the switch: occupancy < 0.1/N; reactivated: > 0.5/N at the last diagnostic. Redistribution = TV "
          "between the (renormalised) occupancy profiles of the clones that were already active, at the switch vs at the "
          "end: large values mean mass moved among active clones rather than into inactive ones.", ""]
    L += table(["condition", "seed", "inactive at switch", "their mass at switch", "their mass at end", "reactivated",
                "redistribution among active", "last iteration"], rows)
    # displacement
    rows = []
    for c in CONDS:
        for it in (100, 1000, 5000):
            d = [displacement(c, s, it) for s in SEEDS]
            rows.append([label(c), it] + [f3(np.nanmean([x[i] for x in d])) for i in range(3)])
    L += ["## Displacement", "", "‖W − W_switch‖; distance to the matched continuation control (same start, same seed, "
          "same iteration): ‖W − W_control‖ and mean row TV between their transition matrices.", ""]
    L += table(["condition", "after switch", "‖W − W_switch‖", "‖W − W_control‖", "row TV to control"], rows)
    # gradients
    rows = []
    for c in CONDS:
        for it in (0, 10, 100, 1000, 4990):
            rows.append([label(c), it] + [f3(np.nanmean([gv(G, c, s, it, k) for s in SEEDS])) for k in
                                         ("grad_nll_norm", "grad_latent_norm", "grad_latent_over_nll", "cos_nll_latent", "adam_cos_nll_total",
                                          "kl_smoothed_teacher_filtered", "target_drift_tv")])
    L += ["## Gradients and teacher targets", ""]
    L += table(["condition", "after switch", "‖g_NLL‖", "‖g_latent‖", "ratio", "cos(g_NLL, g_lat)", "Adam cos(u_NLL, u_JEPA)",
                "future info KL", "target drift (TV / 10 its)"], rows)
    rows = []
    for c in CONDS:
        for s in SEEDS:
            f = D / "runs" / c / f"seed={s}" / "done.json"
            if f.exists():
                dd = json.loads(f.read_text())
                rows.append([label(c), s, f"{dd['optimisation_seconds']:.0f}", f"{dd['diagnostic_seconds']:.0f}"])
    L += ["## Wall-clock (single thread per run, 7 concurrent; diagnostics separated)", ""]
    L += table(["condition", "seed", "optimisation s", "diagnostics s"], rows)
    (D / "report.md").write_text("\n".join(L))
    return L


def main():
    H, G, E = load()
    figures(H, G, E)
    print("\n".join(report(H, G, E)))


if __name__ == "__main__":
    main()
