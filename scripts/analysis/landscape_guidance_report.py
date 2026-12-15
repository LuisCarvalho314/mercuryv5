"""Teacher guidance on the joint PCA plane: fixed reference landscapes (frozen teachers at 250 / 5000, oracle),
moving in-plane minima, gradient / curvature comparisons at every actual checkpoint, oracle mapping sensitivity.
Reads results/diagnostics/jepa_landscape_l23/evolution/{pcaplane/equal_joint_pc1-2, guidance/} (scripts/jax_landscape_guidance.py).

Figures -> results/diagnostics/jepa_landscape_l23/figures/guidance/
PYTHONPATH=.:src .venv/bin/python scripts/analysis/landscape_guidance_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LAND = ROOT / "results/diagnostics/jepa_landscape_l23"
EVO = LAND / "evolution"; GD = EVO / "guidance"; FIG = LAND / "figures" / "guidance"
RUNC = {"nll": "#257de0", "jepa": "#00b894"}
REFC = {"nll_teacher@250": "#9ec5f0", "jepa_teacher@250": "#8fe0c8", "nll_teacher@5000": "#1c4f91", "jepa_teacher@5000": "#00664f",
        "oracle:jepa5000:hard": "#d03b3b"}
INK, INK2, GRID = "#191919", "#666666", "#eeeeee"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 9, "legend.fontsize": 7, "legend.frameon": False, "axes.grid": True, "grid.color": GRID})
MARK = (0, 100, 250, 500, 1000, 2500, 5000)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / f"{name}.png", dpi=120); plt.close(fig); print("wrote", name)


def data():
    Z = dict(np.load(EVO / "pca.npz")); pl = {r: dict(np.load(EVO / "pcaplane" / "equal_joint_pc1-2" / f"{r}.npz")) for r in ("nll", "jepa")}
    gp = {r: dict(np.load(GD / f"plane_{r}.npz")) for r in ("nll", "jepa") if (GD / f"plane_{r}.npz").exists()}
    S = {}
    for r in ("nll", "jepa"):
        its = [int(i) for i in pl[r]["its"]]
        for k, i in enumerate(its):
            S[f"{r}:ema@{i}"] = pl[r]["lat"][k]
        if r in gp:
            for k, n in enumerate(gp[r]["names"]):
                S[f"{r}:{n}" if str(n).startswith("self@") else str(n)] = gp[r]["lat"][k]
    for r in ("nll", "jepa"):
        its = [int(i) for i in pl[r]["its"]]
        for i in (250, 5000):
            S[f"{r}_teacher@{i}"] = pl[r]["lat"][its.index(i)]
    M = {}
    for r in ("nll", "jepa"):
        f = GD / f"minima_{r}.npz"
        if f.exists():
            m = np.load(f); cols = [str(c) for c in m["cols"]]
            M[r] = {str(k): dict(zip(cols, v)) for k, v in zip(m["keys"], m["vals"])}
    CK = {r: json.load(open(GD / f"checkpoints_{r}.json")) for r in ("nll", "jepa") if (GD / f"checkpoints_{r}.json").exists()}
    return Z, pl, S, M, CK


def paths(ax, Z, upto=None, labels=True):
    for r in ("nll", "jepa"):
        xy = Z[f"equal_joint_proj_{r}"][:, :2]; its = Z[f"its_{r}"]; n = len(its) if upto is None else int(np.searchsorted(its, upto, "right"))
        ax.plot(xy[:, 0], xy[:, 1], "-", color="white", lw=2.4, alpha=.3)
        ax.plot(xy[:n, 0], xy[:n, 1], "-o", color=RUNC[r], ms=2.3, lw=1.5, mec="white", mew=.3, label=f"{r.upper()} run (projected)")
        ax.plot(*xy[n - 1], "o", color=RUNC[r], ms=8, mec="white", mew=1.1)
        if labels:
            for (x_, y_), i in zip(xy[:n], its[:n]):
                if int(i) in MARK:
                    ax.annotate(str(int(i)), (x_, y_), xytext=(3, -8), textcoords="offset points", fontsize=5.5, color="white")


def levels(F, q=97):
    lo, hi = np.nanmin(F), np.nanpercentile(F, q); return np.unique(lo + (hi - lo) * np.linspace(0, 1, 22) ** 2)


def refmin(M, key, obj, run="nll"):
    m = M.get(run, {}).get(f"{key}|{obj}")
    return None if m is None else (m["a"], m["b"])


def mark_refs(ax, M, obj, legend=False):
    for key, col in REFC.items():
        p = refmin(M, key, obj)
        if p is not None:
            ax.plot(*p, marker="*" if key.startswith("oracle") else "P", color=col, ms=12, mec="white", mew=.8, ls="none",
                    label=f"min: {key.replace('oracle:jepa5000:hard', 'oracle')}" if legend else None)


# --------------------------------------------------------------------------- g1 reference landscapes
def fig_refs(Z, pl, S, M):
    a, b = pl["nll"]["a"], pl["nll"]["b"]; N = pl["nll"]["nll"]
    refs = ["nll_teacher@250", "jepa_teacher@250", "nll_teacher@5000", "jepa_teacher@5000", "oracle:jepa5000:hard"]
    refs = [r for r in refs if r in S]
    fig, axs = plt.subplots(len(refs), 2, figsize=(13, 4.6 * len(refs)), layout="constrained", squeeze=False)
    for col, obj in enumerate(("lat", "jepa")):
        F = {r: S[r] + (N if obj == "jepa" else 0) for r in refs}; L = levels(np.stack(list(F.values())))
        for row, r in enumerate(refs):
            ax = axs[row, col]; cs = ax.contourf(a, b, F[r].T, levels=L, cmap="viridis_r", extend="both")
            ax.contour(a, b, F[r].T, levels=L, colors=INK, linewidths=.25); paths(ax, Z); mark_refs(ax, M, obj, legend=row == 0 and col == 0)
            ax.set_aspect("equal"); ax.grid(False)
            nm = r.replace("oracle:jepa5000:hard", "oracle (true cells, mapping from the JEPA-run student @5000)")
            ax.set_title(("latent KL" if obj == "lat" else "NLL + latent KL") + f" — target: {nm}", fontsize=8)
            if row == len(refs) - 1:
                fig.colorbar(cs, ax=axs[:, col], location="bottom", shrink=.8, aspect=40, label="nats (shared scale within the column)")
    axs[0, 0].legend(loc="lower left", fontsize=6)
    fig.suptitle("Fixed reference landscapes on the joint PC1×PC2 plane (same plane, grid and paths in every panel)\n"
                 "P = refined in-plane minimum of each frozen teacher, ★ = oracle minimum; paths are projections of the actual checkpoints", fontsize=10)
    save(fig, "g1_reference_landscapes")


# --------------------------------------------------------------------------- g2 losses at actual checkpoints
def fig_actual(CK):
    refs = ["nll_teacher@250", "jepa_teacher@250", "nll_teacher@5000", "jepa_teacher@5000", "oracle_hard", "evolving", "self"]
    fig, axs = plt.subplots(1, 3, figsize=(19, 5), layout="constrained")
    for r, rows in CK.items():
        its = [x["iteration"] for x in rows]
        for k, ref in enumerate(refs):
            y = [x["values"][ref] for x in rows]
            axs[0 if r == "nll" else 1].plot(its, y, "-o", ms=2, lw=1.3, color=REFC.get(ref, {"oracle_hard": "#d03b3b", "evolving": "#f47230", "self": "#8e5cc4"}.get(ref)),
                                            label=ref.replace("oracle_hard", "oracle (fixed mapping)"))
        axs[2].plot(its, [x["values"]["nll"] for x in rows], "-o", ms=2, color=RUNC[r], label=f"{r.upper()} run: train NLL")
    for ax, r in zip(axs[:2], ("nll", "jepa")):
        ax.set_xscale("symlog", linthresh=10); ax.set_yscale("log"); ax.set_xlabel("iteration"); ax.set_ylabel("latent KL at the ACTUAL checkpoint (nats)")
        ax.set_title(f"{r.upper()}-run checkpoints scored against every reference target"); ax.legend(fontsize=6)
    axs[2].set_xscale("symlog", linthresh=10); axs[2].set_yscale("log"); axs[2].legend(); axs[2].set_title("train NLL (for reference)")
    save(fig, "g2_losses_at_actual_checkpoints")


# --------------------------------------------------------------------------- g3 oracle mapping sensitivity and posterior quality
def fig_oracle(CK):
    O = json.load(open(GD / "oracle.json"))
    fig, axs = plt.subplots(1, 3, figsize=(19, 5), layout="constrained")
    for r, rows in CK.items():
        its = [x["iteration"] for x in rows]; om = [x["oracle_mappings"] for x in rows]
        rnd = np.array([[v for k, v in o.items() if k.startswith("random")] for o in om])
        ax = axs[0 if r == "nll" else 1]
        ax.fill_between(its, rnd.min(1), rnd.max(1), color=INK2, alpha=.2, label="10 random within-symbol mappings (range)")
        for k, ls in (("jepa5000:hard", "-"), ("nll5000:hard", "--"), ("init:hard", ":"), ("best_own_mapping:hard", "-.")):
            ax.plot(its, [o[k] for o in om], ls, color=RUNC[r], lw=1.5, label={"jepa5000:hard": "mapping from JEPA-run student @5000 (main)",
                    "nll5000:hard": "mapping from NLL-run student @5000", "init:hard": "mapping from the initial parameters",
                    "best_own_mapping:hard": "best mapping for this checkpoint (lower bound)"}[k])
        ax.set_xscale("symlog", linthresh=10); ax.set_yscale("log"); ax.set_xlabel("iteration"); ax.set_ylabel("oracle latent KL (nats)")
        ax.set_title(f"{r.upper()} run: oracle loss vs choice of clone↔cell mapping"); ax.legend(fontsize=6)
        for kind, ls in (("student_filter", "-"), ("student_smooth", "--"), ("teacher", ":")):
            axs[2].plot(its, [x["quality"][kind][1] for x in rows], ls, color=RUNC[r], label=f"{r.upper()} run: {kind.replace('_', ' ')}")
    axs[2].axhline(np.log2(40), color=INK2, lw=.7, ls=":"); axs[2].set_xscale("symlog", linthresh=10); axs[2].set_xlabel("iteration")
    axs[2].set_ylabel("I(clone; true cell) in bits (mapping-invariant; max log2 40 = 5.32)"); axs[2].legend(fontsize=6)
    axs[2].set_title("How much the posteriors know about the true cell")
    fig.suptitle(f"Oracle objective. True model: NLL {O['true_model']['nll']:.1e} nats, oracle floors 0 (the true filter identifies the cell from the "
                 f"first transition: full-state and best-causal oracle coincide). Mapping agreement JEPA@5000 vs NLL@5000: "
                 f"{O['mapping_agreement']['jepa5000']['nll5000']:.0%}", fontsize=9)
    save(fig, "g3_oracle_mapping_and_quality")


# --------------------------------------------------------------------------- g4/g5 moving minima
def minima_series(M, run, kind, obj, its):
    return np.array([[M[run][f"{kind}@{i}|{obj}"][c] for c in ("a", "b", "grid_a", "grid_b", "grid_edge", "at_bound", "f")] for i in its])


def fig_minima(Z, pl, S, M):
    a, b = pl["nll"]["a"], pl["nll"]["b"]; N = pl["nll"]["nll"]
    fig, axs = plt.subplots(2, 2, figsize=(15, 13), layout="constrained")
    for col, r in enumerate(("nll", "jepa")):
        its = [int(i) for i in pl[r]["its"]]
        for row, obj in enumerate(("lat", "jepa")):
            ax = axs[row, col]; ax.contourf(a, b, N.T, levels=levels(N), cmap="Greys", alpha=.55); ax.grid(False)
            paths(ax, Z, labels=False)
            for kind, col_, lab in (("ema", "#f47230", "EMA teacher (the one JEPA trains on)"), ("self", "#8e5cc4", "student's own smoothed posterior")):
                if f"{kind}@{its[0]}|{obj}" not in M.get(r, {}):
                    continue
                X = minima_series(M, r, kind, obj, its)
                ax.plot(X[:, 0], X[:, 1], "-o", color=col_, ms=3, lw=1.3, label=f"moving minimum: {lab}")
                bad = (X[:, 4] > 0) | (X[:, 5] > 0); ax.plot(X[bad, 0], X[bad, 1], "x", color="#c0392b", ms=6, label="at plane boundary" if kind == "ema" else None)
                for (x_, y_), i in zip(X[:, :2], its):
                    if i in MARK:
                        ax.annotate(str(i), (x_, y_), xytext=(3, 3), textcoords="offset points", fontsize=6, color=col_)
            mark_refs(ax, M, obj, legend=True); ax.set_aspect("equal")
            ax.set_title(f"{r.upper()} run — minima of {'latent KL' if obj == 'lat' else 'NLL + latent KL'} for each checkpoint's target", fontsize=8)
            ax.legend(fontsize=6, loc="lower left")
    fig.suptitle("Moving in-plane minima (continuous refinement on the plane; grey background = teacher-free NLL)", fontsize=11)
    save(fig, "g4_moving_minima")
    # quantification
    fig, axs = plt.subplots(2, 3, figsize=(19, 9), layout="constrained")
    for r in ("nll", "jepa"):
        its = [int(i) for i in pl[r]["its"]]; P = Z[f"equal_joint_proj_{r}"][:, :2]
        for kind, ls in (("ema", "-"), ("self", "--")):
            for obj, row in (("lat", 0), ("jepa", 1)):
                if f"{kind}@{its[0]}|{obj}" not in M.get(r, {}):
                    continue
                X = minima_series(M, r, kind, obj, its); lead = X[:, :2] - P
                nxt = np.vstack([P[1:] - P[:-1], [np.nan, np.nan]]); prv = np.vstack([[np.nan, np.nan], P[1:] - P[:-1]])
                cosf = lambda u, v: np.sum(u * v, 1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-300)  # noqa: E731
                lab = f"{r.upper()} run, {'EMA teacher' if kind == 'ema' else 'self-smoothing'}"
                axs[row, 0].plot(its, np.linalg.norm(lead, axis=1), ls, color=RUNC[r], label=lab)
                axs[row, 1].plot(its, cosf(lead, nxt), ls, color=RUNC[r], label=f"{lab}: vs NEXT step")
                axs[row, 1].plot(its, cosf(lead, prv), ls, color=RUNC[r], alpha=.35, lw=.9, label=f"{lab}: vs PREVIOUS step")
                for ref, c_ in (("jepa_teacher@5000", "#00664f"), ("nll_teacher@5000", "#1c4f91"), ("oracle:jepa5000:hard", "#d03b3b")):
                    p = refmin(M, ref, obj)
                    if p is not None and kind == "ema":
                        axs[row, 2].plot(its, np.linalg.norm(X[:, :2] - np.array(p), axis=1), ls, color=c_, alpha=1 if r == "jepa" else .45,
                                         label=f"{r.upper()} run EMA minimum → {ref.replace('oracle:jepa5000:hard', 'oracle')} minimum")
                if kind == "ema":
                    axs[row, 0].plot(its, np.linalg.norm(X[:, :2] - X[:, 2:4], axis=1), ":", color=RUNC[r], lw=.8, label=f"{r.upper()} run: refined − grid minimum")
    for row, obj in enumerate(("latent KL", "NLL + latent KL")):
        axs[row, 0].set_title(f"{obj}: distance from projected student to its target's in-plane minimum"); axs[row, 0].set_yscale("log")
        axs[row, 1].set_title(f"{obj}: does the minimum point where the student goes next?"); axs[row, 1].set_ylim(-1.05, 1.05); axs[row, 1].axhline(0, color=INK, lw=.6)
        axs[row, 2].set_title(f"{obj}: distance from the moving minimum to reference minima"); axs[row, 2].set_yscale("log")
        for ax in axs[row]:
            ax.set_xscale("symlog", linthresh=10); ax.set_xlabel("iteration"); ax.legend(fontsize=5)
    fig.suptitle("Moving-basin quantification (in-plane, PC units; projected student positions — the actual students are off-plane, see p5)", fontsize=11)
    save(fig, "g5_minima_quantified")


# --------------------------------------------------------------------------- g6 gradients and descent
def fig_grad(CK):
    fig, axs = plt.subplots(2, 3, figsize=(19, 9), layout="constrained")
    pairs = [("evolving|oracle_hard", "cos(∇ latent evolving, ∇ oracle)"), ("evolving|jepa_teacher@5000", "cos(∇ latent evolving, ∇ latent JEPA teacher@5000)"),
             ("nll|oracle_hard", "cos(∇ NLL, ∇ oracle)"), ("next_teacher|evolving", "cos(∇ latent evolving, ∇ latent next teacher)"),
             ("evolving|self", "cos(∇ latent EMA teacher, ∇ latent self-smoothing)"), ("jepa_evolving|jepa_oracle_hard", "cos(∇ JEPA evolving, ∇ (NLL + oracle))")]
    for r, rows in CK.items():
        its = [x["iteration"] for x in rows]
        for ax, (key, ttl) in zip(axs.ravel(), pairs):
            a_, b_ = key.split("|"); k1, k2 = f"{a_}|{b_}", f"{b_}|{a_}"
            y = [x["cos"].get(k1, x["cos"].get(k2, np.nan)) for x in rows]
            ax.plot(its, y, "-o", ms=2, color=RUNC[r], label=f"{r.upper()} run"); ax.set_title(ttl, fontsize=8)
    for ax in axs.ravel():
        ax.set_xscale("symlog", linthresh=10); ax.set_ylim(-1.05, 1.05); ax.axhline(0, color=INK, lw=.6); ax.set_xlabel("iteration"); ax.legend()
    fig.suptitle("Gradient alignment at every actual checkpoint (full parameter space, not projected)", fontsize=11)
    save(fig, "g6_gradient_alignment")
    fig, axs = plt.subplots(1, 3, figsize=(19, 5), layout="constrained")
    for r, rows in CK.items():
        its = [x["iteration"] for x in rows]
        for v, ls in (("adam", "-"), ("step_next", "--"), ("-g_evolving", ":"), ("-g_nll", "-.")):
            for ax, ref in zip(axs[:2], ("oracle_hard", "jepa_teacher@5000")):
                ax.plot(its, [x["descent"].get(v, {}).get(ref, np.nan) for x in rows], ls, color=RUNC[r], label=f"{r.upper()} run along {v}")
        ks = [x for x in rows if x["dloss"]]
        axs[2].plot([x["iteration"] for x in ks], [-x["dloss"]["oracle_hard"] for x in ks], "-o", ms=2, color=RUNC[r], label=f"{r.upper()} run: oracle")
        axs[2].plot([x["iteration"] for x in ks], [-x["dloss"]["evolving"] for x in ks], ":", color=RUNC[r], label=f"{r.upper()} run: evolving teacher at t")
    axs[0].set_title("oracle descent rate along each direction (−∂L_oracle per unit step)"); axs[1].set_title("JEPA-teacher@5000 descent rate along each direction")
    axs[2].set_title("actual decrease of the loss between consecutive checkpoints (exact)")
    for ax in axs:
        ax.set_xscale("symlog", linthresh=10); ax.set_yscale("symlog", linthresh=1e-4); ax.axhline(0, color=INK, lw=.6); ax.set_xlabel("iteration"); ax.legend(fontsize=5)
    save(fig, "g7_descent_rates")


def fig_curv(CK):
    dirs = ["pc1", "pc2", "jepa_top1", "jepa_neg1", "nll_neg1"]
    fig, axs = plt.subplots(2, len(dirs), figsize=(22, 8), layout="constrained")
    for row, r in enumerate(("nll", "jepa")):
        if r not in CK:
            continue
        rows = CK[r]; its = [x["iteration"] for x in rows]
        for ax, d in zip(axs[row], dirs):
            for obj, c_ in (("nll", INK2), ("evolving", "#f47230"), ("self", "#8e5cc4"), ("jepa_teacher@5000", "#00664f"), ("oracle_hard", "#d03b3b")):
                ax.plot(its, [x["curvature"][d][obj] for x in rows], color=c_, lw=1.2, label=obj)
            ax.set_xscale("symlog", linthresh=10); ax.set_yscale("symlog", linthresh=1e-7); ax.axhline(0, color=INK, lw=.6)
            ax.set_title(f"{r.upper()} run: curvature along {d}", fontsize=8); ax.set_xlabel("iteration")
        axs[row, 0].legend(fontsize=6)
    fig.suptitle("Curvature (exact HVP) of NLL and of the latent term under different targets along joint PCs and Lanczos edge vectors", fontsize=11)
    save(fig, "g8_curvature_by_target")


# --------------------------------------------------------------------------- animation
def movie(Z, pl, S, M):
    a, b = pl["nll"]["a"], pl["nll"]["b"]; N = pl["nll"]["nll"]; its = [int(i) for i in pl["nll"]["its"]]
    if not M or "oracle:jepa5000:hard" not in S:
        return
    lat_all = np.stack([S[f"{r}:ema@{i}"] for r in ("nll", "jepa") for i in its]); Ll = levels(lat_all); Lj = levels(lat_all + N[None])
    Lo = levels(np.stack([S["oracle:jepa5000:hard"], S["oracle:jepa5000:hard"] + N]))
    out = FIG / "frames"; out.mkdir(parents=True, exist_ok=True); fr = []
    for k, it in enumerate(its):
        fig, axs = plt.subplots(2, 3, figsize=(19, 11.5), layout="constrained")
        for row, r in enumerate(("nll", "jepa")):
            L = S[f"{r}:ema@{it}"]
            for col, (F, lv, ttl, obj) in enumerate(((L, Ll, f"latent KL — {r.upper()}-run teacher frozen at {it}", "lat"),
                                                    (L + N, Lj, f"NLL + latent KL — {r.upper()}-run teacher at {it}", "jepa"),
                                                    (S["oracle:jepa5000:hard"] + N, Lo, "NLL + oracle latent (static reference)", "jepa"))):
                ax = axs[row, col]; ax.contourf(a, b, F.T, levels=lv, cmap="viridis_r", extend="both"); ax.contour(a, b, F.T, levels=lv, colors=INK, linewidths=.2)
                ax.grid(False); paths(ax, Z, upto=it, labels=False); mark_refs(ax, M, obj, legend=(row == 0 and col == 0))
                if col < 2 and r in M:
                    X = minima_series(M, r, "ema", obj, its)
                    ax.plot(X[:k + 1, 0], X[:k + 1, 1], "-", color="#f47230", lw=1.4, label="moving minimum (history)" if row == 0 and col == 0 else None)
                    ax.plot(*X[k, :2], "o", color="#f47230", ms=10, mec="white", mew=1.4, label="current minimum" if row == 0 and col == 0 else None)
                    p = Z[f"equal_joint_proj_{r}"][k, :2]
                    ax.annotate("", xy=X[k, :2], xytext=p, arrowprops=dict(arrowstyle="-|>", color="white", lw=1.4))
                ax.set_aspect("equal"); ax.set_title(ttl, fontsize=8)
        axs[0, 0].legend(fontsize=6, loc="lower left")
        fig.suptitle(f"iteration {it} — fixed joint PC1×PC2 plane, fixed colour scales; arrow = projected student → in-plane minimum of its "
                     "current teacher's objective. Reference minima (P frozen teachers @250/@5000, ★ oracle) are fixed throughout", fontsize=10)
        p = out / f"it={it:05d}.png"; fig.savefig(p, dpi=70); plt.close(fig); fr.append(p)
    frames = [Image.open(p).convert("P", palette=Image.Palette.ADAPTIVE, colors=255) for p in fr]; dur = [1000] * len(frames); dur[-1] = 3000
    frames[0].save(FIG / "moving_basin.gif", save_all=True, append_images=frames[1:], duration=dur, loop=0, optimize=True); print("wrote moving_basin.gif")


def main():
    Z, pl, S, M, CK = data()
    fig_refs(Z, pl, S, M)
    if CK:
        fig_actual(CK); fig_oracle(CK); fig_grad(CK); fig_curv(CK)
    if M:
        fig_minima(Z, pl, S, M); movie(Z, pl, S, M)


if __name__ == "__main__":
    main()
