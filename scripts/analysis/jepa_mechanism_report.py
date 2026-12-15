"""Report for the offline JEPA vs NLL mechanism study (scripts/run_jepa_mechanism.py).

PYTHONPATH=.:src .venv/bin/python scripts/analysis/jepa_mechanism_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "results/diagnostics/jepa_mechanism_l23"
SEEDS = (0, 1, 2)
OBJ = ("nll", "jepa")
COL = {"nll": "#3b6fb6", "jepa": "#d9822b"}
LAB = {"nll": "NLL-trained", "jepa": "JEPA-trained"}
LN2 = np.log(2)
BASE = "level=23/seed={s}/steps=5000/{arm}"
MODES = ("filter", "smoothed", "viterbi")


def jl(p):
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def load():
    H, G, E = {}, {}, {}
    for o in OBJ:
        for s in SEEDS:
            r = D / "runs" / o / f"seed={s}"
            H[o, s] = jl(r / "history.jsonl"); G[o, s] = jl(r / "diagnostics.jsonl")
    for ep in sorted((D / "test" / "mech").glob("epoch=*"), key=lambda p: int(p.name.split("=")[1])):
        it = int(ep.name.split("=")[1])
        for o in OBJ:
            for role in ("student", "teacher"):
                arm = f"{o}_{role}"
                for s in SEEDS:
                    rec = {}
                    for mode in MODES:
                        sfx = "" if mode == "filter" else f"_{mode}"
                        pre = "" if mode == "filter" else f"{mode}:"
                        row = ep / BASE.format(s=s, arm=arm) / ("row.json" if mode == "filter" else f"row_{mode}.json")
                        for f in (row, ep / f"dynamics{sfx}" / BASE.format(s=s, arm=arm) / "case.json",
                                  ep / f"extra{sfx}" / (BASE.format(s=s, arm=arm) + ".json")):
                            if f.exists():
                                rec.update({pre + k: v for k, v in json.loads(f.read_text()).items() if isinstance(v, (int, float))})
                    if rec:
                        E.setdefault((o, role, s), {})[it] = rec
    return H, G, E


def series(rows, key, scale=1.):
    x = np.array([r["iteration"] for r in rows if key in r]); y = np.array([r[key] for r in rows if key in r]) * scale
    return x, y


def plot_pair(ax, data, key, title, scale=1., logy=False, objs=OBJ, ls="-", label_suffix=""):
    for o in objs:
        ys, xs = [], None
        for s in SEEDS:
            x, y = series(data.get((o, s), []), key, scale)
            if len(x):
                ax.plot(x, y, color=COL[o], lw=.6, alpha=.35, ls=ls)
                ys.append(y); xs = x if xs is None or len(x) < len(xs) else xs
        if ys:
            n = min(map(len, ys))
            ax.plot(xs[:n], np.mean([y[:n] for y in ys], 0), color=COL[o], lw=1.8, ls=ls, label=LAB[o] + label_suffix)
    ax.set_title(title, fontsize=8); ax.grid(alpha=.3); ax.tick_params(labelsize=7)
    if logy:
        ax.set_yscale("log")


def eval_series(E, o, role, s, key):
    d = E.get((o, role, s), {})
    its = sorted(i for i in d if key in d[i])
    return np.array(its), np.array([d[i][key] for i in its])


def plot_eval(ax, E, key, title, roles=("student", "teacher")):
    for o in OBJ:
        for role in roles:
            ls = "-" if role == "student" else "--"
            ys = []
            for s in SEEDS:
                x, y = eval_series(E, o, role, s, key)
                if len(x):
                    ax.plot(x, y, color=COL[o], lw=.6, alpha=.35, ls=ls, marker=".", ms=2); ys.append((x, y))
            if ys:
                n = min(len(y) for _, y in ys)
                ax.plot(ys[0][0][:n], np.mean([y[:n] for _, y in ys], 0), color=COL[o], lw=1.8, ls=ls, label=f"{LAB[o]} {role}")
    ax.set_title(title, fontsize=8); ax.grid(alpha=.3); ax.tick_params(labelsize=7); ax.set_xscale("symlog", linthresh=100)


def figures(H, G, E):
    # 1. losses and gradients
    fig, ax = plt.subplots(3, 4, figsize=(18, 11))
    plot_pair(ax[0, 0], H, "nll", "training observation NLL (bits)", 1 / LN2, logy=True)
    plot_pair(ax[0, 1], H, "latent", "within-class latent KL (nats)  [NLL model: diagnostic teacher]", logy=True)
    plot_pair(ax[0, 2], H, "total", "JEPA total = NLL + latent (nats)", logy=True)
    plot_pair(ax[0, 3], H, "latent_over_nll", "latent KL / observation NLL")
    plot_pair(ax[1, 0], G, "grad_nll_norm", "||g_NLL||", logy=True)
    plot_pair(ax[1, 1], G, "grad_latent_norm", "||g_latent||", logy=True)
    plot_pair(ax[1, 2], G, "grad_latent_over_nll", "||g_latent|| / ||g_NLL||", logy=True)
    plot_pair(ax[1, 3], G, "cos_nll_latent", "cos(g_NLL, g_latent)")
    plot_pair(ax[2, 0], G, "cos_nll_total", "cos(g_NLL, g_JEPA)")
    plot_pair(ax[2, 1], G, "adam_cos_nll_total", "Adam (same state): cos(u_NLL, u_JEPA)")
    plot_pair(ax[2, 2], G, "adam_cos_nll_latent", "Adam (same state): cos(u_NLL, u_latent)")
    plot_pair(ax[2, 3], G, "adam_latent_norm", "Adam (same state): ||u_latent|| (dashed: ||u_NLL||)", logy=True)
    plot_pair(ax[2, 3], G, "adam_nll_norm", "Adam (same state): ||u_latent|| (dashed: ||u_NLL||)", logy=True, ls="--", label_suffix=" (u_NLL)")
    for a in ax.flat:
        a.set_xlabel("Adam iteration", fontsize=7)
    ax[0, 0].legend(fontsize=7)
    fig.suptitle("Objective and gradient decomposition (thin: seeds; thick: mean). Both models measured with their own EMA teacher.", fontsize=10)
    fig.tight_layout(); fig.savefig(D / "fig_objective_gradients.png", dpi=120); plt.close(fig)
    # 2. teacher / latent diagnostics
    fig, ax = plt.subplots(3, 4, figsize=(18, 11))
    plot_pair(ax[0, 0], G, "teacher_smoothed_entropy", "teacher smoothed posterior entropy (nats)")
    plot_pair(ax[0, 1], G, "teacher_filtered_entropy", "teacher filtered posterior entropy (nats)")
    plot_pair(ax[0, 2], G, "student_filtered_entropy", "student filtered posterior entropy (nats)")
    plot_pair(ax[0, 3], G, "kl_smoothed_teacher_filtered", "information from future obs: KL(teacher smoothed || teacher filtered)")
    plot_pair(ax[1, 0], G, "kl_smoothed_student_filtered", "KL(teacher smoothed || student filtered)")
    plot_pair(ax[1, 1], G, "kl_teacher_filtered_student_filtered", "KL(teacher filtered || student filtered)")
    plot_pair(ax[1, 2], G, "transition_kl_weighted", "teacher-student transition KL (occupancy-weighted)", logy=True)
    plot_pair(ax[1, 3], G, "teacher_train_nll_bits", "teacher training NLL (bits)", logy=True)
    plot_pair(ax[2, 0], G, "student_filtered_effective_clones", "student filtered: effective clones (marginal)")
    plot_pair(ax[2, 1], G, "student_filtered_mi_time_within_class", "student filtered: I(clone; t | class) (nats)")
    plot_pair(ax[2, 2], G, "heldout_student_filtered_clone_purity", "held-out student filtered: clone purity")
    plot_pair(ax[2, 3], G, "heldout_teacher_smoothed_clone_purity", "held-out teacher smoothed: clone purity")
    for a in ax.flat:
        a.set_xlabel("Adam iteration", fontsize=7)
    ax[0, 0].legend(fontsize=7)
    fig.suptitle("Teacher targets and latent representation (training sequence; purity on held-out walks with true cells)", fontsize=10)
    fig.tight_layout(); fig.savefig(D / "fig_teacher_latent.png", dpi=120); plt.close(fig)
    # 3. structural / predictive evaluation (students solid, teachers dashed)
    keys = [("nll_bits", "held-out NLL (bits)"), ("mono_analytical_canonical_action_tv", "physical TV (canonical)"),
            ("mono_analytical_canonical_nonself_tv", "no-self TV (canonical)"), ("mono_analytical_canonical_purity", "canonical purity"),
            ("top_pos_info_frac", "position information captured (fraction)"), ("mono_caldecoded_position_accuracy", "localisation accuracy (calibrated decoder)"),
            ("open1_mono_position_accuracy", "open-loop h=1 position accuracy"), ("open8_mono_position_accuracy", "open-loop h=8 position accuracy"),
            ("mono_analytical_canonical_clone_utilisation", "clone utilisation (canonical)"), ("mono_analytical_canonical_edge_f1", "edge F1"),
            ("top_effective_clone_frac", "effective clone fraction"), ("open4_mono_position_accuracy", "open-loop h=4 position accuracy")]
    fig, ax = plt.subplots(3, 4, figsize=(18, 11))
    for a, (k, t) in zip(ax.flat, keys):
        plot_eval(a, E, k, t)
        a.set_xlabel("Adam iteration (symlog)", fontsize=7)
    ax[0, 0].legend(fontsize=6); ax[0, 0].set_yscale("log")
    fig.suptitle("Held-out evaluation of students (solid) and their EMA teachers (dashed)", fontsize=10)
    fig.tight_layout(); fig.savefig(D / "fig_structure.png", dpi=120); plt.close(fig)
    # 4. structure vs held-out NLL
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for a, k, t in zip(ax, ("mono_analytical_canonical_action_tv", "mono_analytical_canonical_nonself_tv", "mono_caldecoded_position_accuracy"),
                       ("physical TV", "no-self TV", "localisation accuracy")):
        for o in OBJ:
            for s in SEEDS:
                d = E.get((o, "student", s), {})
                its = sorted(i for i in d if k in d[i] and "nll_bits" in d[i])
                a.plot([d[i]["nll_bits"] for i in its], [d[i][k] for i in its], color=COL[o], marker=".", lw=.9, alpha=.8,
                       label=LAB[o] if s == 0 else None)
        a.set_xscale("log"); a.invert_xaxis(); a.set_xlabel("held-out NLL (bits)  (training proceeds →)"); a.set_ylabel(t); a.grid(alpha=.3)
    ax[0].legend()
    fig.suptitle("Structural recovery against held-out observation likelihood (students, each seed)", fontsize=10)
    fig.tight_layout(); fig.savefig(D / "fig_structure_vs_nll.png", dpi=120); plt.close(fig)


def at(rows, it, key):
    for r in rows:
        if r["iteration"] == it and key in r:
            return r[key]
    return np.nan


def onset(x, y, frac):
    """First x at which y has completed `frac` of its total change from y[0] to its final value."""
    if len(y) < 2 or y[-1] == y[0]:
        return np.nan
    p = (y - y[0]) / (y[-1] - y[0])
    i = np.argmax(p >= frac)
    return float(x[i]) if p[i] >= frac else np.nan


def param_divergence(s, its):
    out = []
    for it in its:
        a = D / "runs" / "nll" / f"seed={s}" / f"iteration={it}.npz"; b = D / "runs" / "jepa" / f"seed={s}" / f"iteration={it}.npz"
        z = D / "runs" / "nll" / f"seed={s}" / "iteration=0.npz"
        if a.exists() and b.exists():
            A, B, Z = np.load(a)["W"], np.load(b)["W"], np.load(z)["W"]
            out.append((it, float(np.linalg.norm(B - A) / max(np.linalg.norm(A - Z), 1e-300))))
    return out


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]


def f3(v):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.3f}" if abs(v) >= 1e-3 else f"{v:.1e}")


def report(H, G, E):
    L = ["# Offline JEPA vs NLL: mechanism study (40-clone monolith, level 23, N = 5000, JAX CPU float64)", "",
         "Both objectives from identical initial logits, data and evaluation walks; one full-sequence Adam step per iteration "
         "(lr 0.01); JEPA teacher = EMA of the student's T, half-life 40 steps; the NLL model carries a diagnostic EMA teacher "
         "with the same rule that never influences training. Figures: fig_objective_gradients.png, fig_teacher_latent.png, "
         "fig_structure.png, fig_structure_vs_nll.png.", ""]
    v = json.loads((D / "validation.json").read_text()) if (D / "validation.json").exists() else {}
    if v:
        L += ["## Validation", ""]
        L += table(["objective", "W bitwise = diagnostics-free run (250 its)", "loss trajectory identical", "max |L_JEPA − L_NLL − L_latent|",
                    "max ‖g_JEPA − g_NLL − g_latent‖ / ‖g_JEPA‖"],
                   [[o, r["W_bitwise_identical"], r["loss_trajectory_identical"], f"{r['max_loss_decomposition_abs_err']:.1e}",
                     f"{r['max_grad_decomposition_rel_err']:.1e}"] for o, r in v.items()])
    its = (0, 10, 50, 100, 200, 500, 1000, 2000, 3000, 5000)
    for o in OBJ:
        rows = []
        for it in its:
            vals = [[at(G[o, s], it, k) for s in SEEDS] for k in ("loss_nll", "loss_latent", "grad_latent_over_nll", "cos_nll_latent",
                                                                  "cos_nll_total", "adam_cos_nll_total", "kl_smoothed_teacher_filtered",
                                                                  "kl_smoothed_student_filtered", "transition_kl_weighted")]
            rows.append([it] + [f3(np.nanmean(x)) for x in vals])
        L += [f"## {LAB[o]} model: objective, gradients and teacher (mean of 3 seeds)", ""]
        L += table(["iteration", "NLL (nats)", "latent KL", "‖g_lat‖/‖g_NLL‖", "cos(g_NLL, g_lat)", "cos(g_NLL, g_JEPA)",
                    "Adam cos(u_NLL, u_JEPA)", "KL(smoothed‖teacher filt.)", "KL(smoothed‖student filt.)", "transition KL"], rows)
    keys = (("nll_bits", "held-out NLL"), ("mono_analytical_canonical_action_tv", "physical TV"),
            ("mono_analytical_canonical_nonself_tv", "no-self TV"), ("mono_caldecoded_position_accuracy", "localisation"),
            ("open8_mono_position_accuracy", "open-loop h=8"), ("mono_analytical_canonical_purity", "purity"))
    for role in ("student", "teacher"):
        rows = []
        for it in sorted({i for (o, r, s), d in E.items() if r == role for i in d}):
            row = [it]
            for k, _ in keys:
                for o in OBJ:
                    vals = [E.get((o, role, s), {}).get(it, {}).get(k, np.nan) for s in SEEDS]
                    row.append(f3(np.nanmean(vals)) if not np.all(np.isnan(vals)) else "–")
            rows.append(row)
        L += [f"## Held-out evaluation: {role}s (mean of 3 seeds; NLL-trained / JEPA-trained)", ""]
        L += table(["iteration"] + [f"{t} {o}" for _, t in keys for o in ("N", "J")], rows)
    # structural metrics under the three belief readouts, students vs teachers
    rkeys = (("mono_analytical_canonical_action_tv", "physical TV"), ("mono_analytical_canonical_nonself_tv", "no-self TV"),
             ("top_action_tv", "top-state TV"), ("mono_caldecoded_position_accuracy", "localisation"),
             ("mono_analytical_canonical_purity", "purity"))
    for k, title in rkeys:
        rows = []
        for it in sorted({i for d in E.values() for i in d}):
            row = [it]
            for mode in MODES:
                key = k if mode == "filter" else f"{mode}:{k}"
                for o in OBJ:
                    for role in ("student", "teacher"):
                        vals = [E.get((o, role, s), {}).get(it, {}).get(key, np.nan) for s in SEEDS]
                        row.append(f3(np.nanmean(vals)) if not np.all(np.isnan(vals)) else "–")
            rows.append(row)
        L += [f"## {title} under filtering / smoothed / Viterbi readouts (mean of 3 seeds)", "",
              "NS / NT = NLL-trained student / its diagnostic EMA teacher; JS / JT = JEPA-trained student / its training teacher.", ""]
        L += table(["iteration"] + [f"{m[:4]} {c}" for m in MODES for c in ("NS", "NT", "JS", "JT")], rows)
    # seeds individually at the final iteration
    rows = []
    for s in SEEDS:
        for o in OBJ:
            d = E.get((o, "student", s), {}); last = max(d) if d else None
            if last is None:
                continue
            rows.append([s, LAB[o], last] + [f3(d[last].get(k, np.nan)) for k, _ in keys])
    L += ["## Individual seeds, final iteration (students)", ""] + table(["seed", "objective", "iteration"] + [t for _, t in keys], rows)
    # mechanism timing
    rows = []
    for s in SEEDS:
        x, tv_n = eval_series(E, "nll", "student", s, "mono_analytical_canonical_action_tv")
        x2, tv_j = eval_series(E, "jepa", "student", s, "mono_analytical_canonical_action_tv")
        n = min(len(tv_n), len(tv_j))
        gap = tv_n[:n] - tv_j[:n]
        div_tv = next((int(x[i]) for i in range(n) if gap[i] > 0.02), None)
        xn, kn = series(H["nll", s], "nll"); xj, kj = series(H["jepa", s], "nll")
        m = min(len(kn), len(kj))
        rel = np.abs(kj[:m] - kn[:m]) / kn[:m]
        div_nll = next((int(xn[i]) + 1 for i in range(m) if rel[i] > 0.01), None)
        xg, cg = series(G["jepa", s], "adam_cos_nll_total")
        redirect = next((int(xg[i]) for i in range(len(cg)) if cg[i] < 0.95), None)
        xf, fut = series(G["jepa", s], "kl_smoothed_teacher_filtered")
        fut_peak = int(xf[np.argmax(fut)]) if len(fut) else None
        xr, rat = series(G["jepa", s], "grad_latent_over_nll")
        lat_eq = next((int(xr[i]) for i in range(len(rat)) if rat[i] >= 1.), None)
        o50_fut = onset(xf, fut, .5) if len(fut) else np.nan
        o50_tv = onset(x2, tv_j, .5) if len(tv_j) else np.nan
        pdv = param_divergence(s, [100, 250, 500, 1000, 5000])
        rows.append([s, div_nll, div_tv, redirect, lat_eq, fut_peak, f3(o50_fut), f3(o50_tv),
                     ", ".join(f"{i}:{v:.2f}" for i, v in pdv)])
    L += ["## Timing of the divergence (per seed; JEPA run unless stated)", "",
          "Columns: first iteration where the training NLLs differ by > 1 %; first evaluation iteration where the NLL model's "
          "canonical physical TV exceeds JEPA's by > 0.02; first iteration where Adam cos(u_NLL, u_JEPA) < 0.95 (latent "
          "term redirects the step); first iteration where ‖g_latent‖ ≥ ‖g_NLL‖; iteration of peak future information "
          "KL(teacher smoothed ‖ teacher filtered); iterations at which that future information and JEPA's physical TV have "
          "completed half of their total change; parameter divergence ‖W_JEPA − W_NLL‖ / ‖W_NLL − W_0‖ at iterations "
          "100/250/500/1000/5000.", ""]
    L += table(["seed", "NLL differ > 1 %", "TV gap > 0.02", "Adam cos < 0.95", "‖g_lat‖ ≥ ‖g_NLL‖", "future-info peak",
                "future info 50 %", "JEPA TV 50 %", "parameter divergence"], rows)
    # timing
    rows = []
    for o in OBJ:
        for s in SEEDS:
            f = D / "runs" / o / f"seed={s}" / "done.json"
            if f.exists():
                d = json.loads(f.read_text())
                rows.append([LAB[o], s, d["iterations"], f"{d['optimisation_seconds']:.0f}", f"{d['diagnostic_seconds']:.0f}",
                             f"{1e3 * d['optimisation_seconds'] / d['iterations']:.1f}"])
    L += ["## Wall-clock (single thread per run, 6 runs concurrently)", ""]
    L += table(["objective", "seed", "iterations", "optimisation s", "diagnostics s", "optimisation ms / iteration"], rows)
    (D / "report.md").write_text("\n".join(L))
    print("\n".join(L))


def main():
    H, G, E = load()
    figures(H, G, E)
    report(H, G, E)


if __name__ == "__main__":
    main()
