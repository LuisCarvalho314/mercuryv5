"""PCA view of the seed-0 NLL and JEPA optimisation trajectories (all 28 checkpoints) and the exact loss surfaces on
fixed joint-PCA planes. Reads results/diagnostics/jepa_landscape_l23/evolution/{pca.npz,pca.json,pcaplane/,steps_*.json,
pcacurv/} (scripts/jax_landscape_evolution.py). PCA-only figures (p1-p6) never use Hessian information; the Hessian
relationship is in p7-p9.

Figures -> results/diagnostics/jepa_landscape_l23/figures/pca/
PYTHONPATH=.:src .venv/bin/python scripts/analysis/landscape_pca_report.py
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
EVO, FIG = LAND / "evolution", LAND / "figures" / "pca"
RUNC = {"nll": "#257de0", "jepa": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#eeeeee"
OBJ = (("nll", "observation NLL"), ("lat", "latent KL"), ("jepa", "JEPA = NLL + latent"))
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 9, "legend.fontsize": 7, "legend.frameon": False, "axes.grid": True, "grid.color": GRID})
MARK = (0, 50, 100, 250, 500, 1000, 2500, 5000)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / f"{name}.png", dpi=130); plt.close(fig); print("wrote", name)


def label_its(ax, xy, its, col):
    for (x, y), i in zip(xy, its):
        if int(i) in MARK:
            ax.annotate(str(int(i)), (x, y), xytext=(3, 3), textcoords="offset points", fontsize=6, color=col)


def path(ax, xy, its, r, lw=1.6, ms=3, lab=True):
    ax.plot(xy[:, 0], xy[:, 1], "-o", color=RUNC[r], lw=lw, ms=ms, label=f"{r.upper()} run")
    if lab:
        label_its(ax, xy, its, RUNC[r])


# --------------------------------------------------------------------------- p1 explained variance & variants
def fig_variance(Z, R):
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.8), layout="constrained")
    groups = [("position PCA", ["equal_joint", "iter_joint", "disp_joint", "equal_nll", "equal_jepa"]),
              ("phase-specific joint PCA", ["phase_initial", "phase_divergence", "phase_late"]),
              ("movement PCA (uncentred)", ["steps_raw_joint", "steps_unit_joint", "steps_raw_nll", "steps_raw_jepa", "divergence"])]
    names = {"equal_joint": "joint, checkpoint-equal", "iter_joint": "joint, iteration-weighted", "disp_joint": "joint, path-length-weighted",
             "equal_nll": "NLL run only", "equal_jepa": "JEPA run only", "phase_initial": "initial (0-250)", "phase_divergence": "divergence (250-1000)",
             "phase_late": "late (1000-5000)", "steps_raw_joint": "successive steps, raw", "steps_unit_joint": "successive steps, unit-normalised",
             "steps_raw_nll": "NLL-run steps", "steps_raw_jepa": "JEPA-run steps", "divergence": "JEPA − NLL at matched iterations"}
    for ax, (ttl, keys) in zip(axs, groups):
        for k in keys:
            ax.plot(range(1, len(R[k]["cumulative"]) + 1), R[k]["cumulative"], "-o", ms=3, label=names[k])
        ax.set_ylim(0, 1.01); ax.set_xlabel("number of components"); ax.set_ylabel("cumulative explained variance"); ax.set_title(ttl); ax.legend()
    fig.suptitle("How low-dimensional are the trajectories? (gauge-reduced logits, 6,240 dims, 28 checkpoints per run)", fontsize=11)
    save(fig, "p1_explained_variance")
    # variant overlap heatmap
    for kk in (2, 5):
        V = R[f"variant_overlap_k{kk}"]; keys = V["keys"]; M = np.array(V["matrix"])
        fig, ax = plt.subplots(figsize=(11, 9.5), layout="constrained")
        im = ax.imshow(M, cmap="Greys", vmin=0, vmax=1); ax.grid(False)
        ax.set_xticks(range(len(keys)), keys, rotation=70, fontsize=6); ax.set_yticks(range(len(keys)), keys, fontsize=6)
        for i in range(len(keys)):
            for j in range(len(keys)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5, color="white" if M[i, j] > .5 else INK)
        fig.colorbar(im, ax=ax, shrink=.6, label=f"subspace overlap of the top-{kk} PCs (1 = same span; chance ≈ {kk}/6240)")
        ax.set_title(f"Do the PCA variants agree? top-{kk} subspace overlap between every PCA variant")
        save(fig, f"p1b_variant_overlap_k{kk}")


# --------------------------------------------------------------------------- p2 reconstruction error / out-of-plane
def fig_recon(Z):
    fig, axs = plt.subplots(2, 3, figsize=(17, 8.5), layout="constrained")
    for row, metric, yl in ((0, "recerr", "fraction of ‖z − mean‖² NOT captured"), (1, "dispcap", "fraction of ‖z(t) − z(0)‖² captured")):
        for col, key in enumerate(("equal_joint", "iter_joint", "disp_joint")):
            ax = axs[row, col]
            for r in ("nll", "jepa"):
                its = Z[f"its_{r}"]; E = Z[f"{key}_{metric}_{r}"]
                for k, ls in ((1, ":"), (2, "-"), (3, "--"), (5, "-.")):
                    ax.plot(its, E[:, k - 1], ls, color=RUNC[r], lw=1.3, label=f"{r.upper()} run, k={k}")
            ax.set_xscale("symlog", linthresh=10); ax.set_xlabel("iteration"); ax.set_ylabel(yl); ax.set_ylim(-.02, 1.02)
            ax.set_title(f"{key.replace('_', ' ')} PCA — " + ("reconstruction error" if row == 0 else "displacement from init captured"))
            if row == 0 and col == 0:
                ax.legend(ncol=2, fontsize=6)
    fig.suptitle("Reconstruction quality per checkpoint: how much of each actual parameter vector lies in the PC plane", fontsize=11)
    save(fig, "p2_reconstruction_error")
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for r in ("nll", "jepa"):
        its = Z[f"its_{r}"]; tot = np.linalg.norm(Z[f"Z_{r}"] - Z[f"Z_{r}"][0], axis=1)
        ax.plot(its, Z[f"equal_joint_offplane2_{r}"], "-o", ms=3, color=RUNC[r], label=f"{r.upper()} run: distance from the joint PC1-2 plane")
        ax.plot(its, tot, ":", color=RUNC[r], label=f"{r.upper()} run: distance travelled from init (straight line)")
    ax.set_xscale("symlog", linthresh=10); ax.set_xlabel("iteration"); ax.set_ylabel("logit units (gauge-reduced, Euclidean)"); ax.legend()
    ax.set_title("Out-of-plane displacement: projected positions are not the actual parameters")
    save(fig, "p2b_out_of_plane")


# --------------------------------------------------------------------------- p3 trajectories in PC planes
def fig_paths(Z, R):
    fig, axs = plt.subplots(2, 3, figsize=(17, 10.5), layout="constrained")
    for ax, key, (i, j) in zip(axs[0], ("equal_joint", "equal_joint", "iter_joint"), ((0, 1), (0, 2), (0, 1))):
        for r in ("nll", "jepa"):
            path(ax, Z[f"{key}_proj_{r}"][:, [i, j]], Z[f"its_{r}"], r)
        ev = Z[f"{key}_ev"]; ax.set_xlabel(f"PC{i + 1} ({ev[i]:.1%})"); ax.set_ylabel(f"PC{j + 1} ({ev[j]:.1%})"); ax.set_aspect("equal", "datalim")
        ax.set_title(f"{key.replace('_', ' ')} PCA, PC{i + 1} × PC{j + 1}"); ax.legend()
    for ax, ph in zip(axs[1], ("phase_initial", "phase_divergence", "phase_late")):
        for r in ("nll", "jepa"):
            its = Z[f"its_{r}"]; lo, hi = {"phase_initial": (0, 250), "phase_divergence": (250, 1000), "phase_late": (1000, 5000)}[ph]
            m = (its >= lo) & (its <= hi); path(ax, Z[f"{ph}_proj_{r}"][:, :2], its[m], r)
        ev = Z[f"{ph}_ev"]; ax.set_xlabel(f"PC1 ({ev[0]:.1%})"); ax.set_ylabel(f"PC2 ({ev[1]:.1%})"); ax.set_aspect("equal", "datalim")
        ax.set_title(f"{ph.replace('_', ' ')} joint PCA (fitted only to that phase)"); ax.legend()
    fig.suptitle("Where the optimisation travels: projected checkpoint positions (labels = iteration; projections, not actual parameters)", fontsize=11)
    save(fig, "p3_trajectories")
    # per-run PCA and movement / divergence PCA
    fig, axs = plt.subplots(1, 4, figsize=(21, 5.2), layout="constrained")
    for ax, key in zip(axs[:2], ("equal_nll", "equal_jepa")):
        for r in ("nll", "jepa"):
            path(ax, Z[f"{key}_proj_{r}"][:, :2], Z[f"its_{r}"], r, lab=r == key.split("_")[1])
        ev = Z[f"{key}_ev"]; ax.set_xlabel(f"PC1 ({ev[0]:.1%})"); ax.set_ylabel(f"PC2 ({ev[1]:.1%})"); ax.set_aspect("equal", "datalim")
        ax.set_title(f"PCA fitted to the {key.split('_')[1].upper()} run only\n(other run projected onto it)"); ax.legend()
    ax = axs[2]
    for r in ("nll", "jepa"):
        its = Z[f"its_{r}"]; ax.plot(its[1:], Z[f"steps_raw_joint_stepcap2_{r}"], "-o", ms=3, color=RUNC[r], label=f"{r.upper()} run, raw-step PCs")
        ax.plot(its[1:], Z[f"steps_unit_joint_stepcap2_{r}"], ":o", ms=2, color=RUNC[r], label=f"{r.upper()} run, unit-step PCs")
        ax.plot(its[1:], Z[f"equal_joint_dispcap_{r}"][:, 1][1:] * np.nan, alpha=0)
        Pp = Z["equal_joint_P"][:, :2]; st = np.diff(Z[f"Z_{r}"], axis=0)
        ax.plot(its[1:], ((st @ Pp) ** 2).sum(1) / (st ** 2).sum(1), "--", color=RUNC[r], lw=1, label=f"{r.upper()} run, position PC1-2")
    ax.set_xscale("symlog", linthresh=10); ax.set_ylim(-.02, 1.02); ax.set_xlabel("iteration (end of step)")
    ax.set_ylabel("fraction of the step ‖Δz‖² in the 2-D subspace"); ax.legend(fontsize=6)
    ax.set_title("Direction of movement: how much of each\ncheckpoint-to-checkpoint step lies in a 2-D PC subspace")
    ax = axs[3]; di = Z["divergence_its"]; nrm = np.array(R["divergence"]["norm"])
    ax.plot(di, nrm, "-o", ms=3, color=INK, label="‖JEPA − NLL‖"); ax.set_yscale("log"); ax.set_xscale("symlog", linthresh=10)
    ax2 = ax.twinx(); ax2.grid(False)
    ax2.plot(di, Z["divergence_cap2"], "--", color="#8e5cc4", label="fraction in divergence PC1-2"); ax2.set_ylim(0, 1.02)
    ax.set_xlabel("iteration"); ax.set_ylabel("‖z_JEPA − z_NLL‖ (logit units)")
    ax2.set_ylabel("fraction of the divergence in its top-2 PCs", color="#8e5cc4")
    ax.set_title("Trajectory divergence JEPA − NLL at matched iterations")
    ax.legend(loc="upper left"); ax2.legend(loc="lower right")
    save(fig, "p3b_per_run_and_movement")


# --------------------------------------------------------------------------- p4 exact surfaces on fixed PCA planes
def lvl(F):
    lo = np.nanmin(F); hi = np.nanpercentile(F, 97)
    return lo, np.unique(lo + (hi - lo) * np.linspace(0, 1, 24) ** 2)


def load_plane(name):
    d = EVO / "pcaplane" / name
    return {r: dict(np.load(d / f"{r}.npz")) for r in ("nll", "jepa") if (d / f"{r}.npz").exists()}


def surf_panel(ax, a, b, F, levels, Z, plane_key, pcs, upto=None, cur=None):
    cs = ax.contourf(a, b, F.T, levels=levels, cmap="viridis_r", extend="both")
    ax.contour(a, b, F.T, levels=levels, colors=INK, linewidths=.25)
    for r in ("nll", "jepa"):
        xy = Z[f"{plane_key}_proj_{r}"][:, pcs]; its = Z[f"its_{r}"]
        n = len(its) if upto is None else int(np.searchsorted(its, upto, "right"))
        ax.plot(xy[:, 0], xy[:, 1], "-", color="white", lw=2.6, alpha=.25)
        ax.plot(xy[:n, 0], xy[:n, 1], "-o", color=RUNC[r], ms=2.5, lw=1.6, mec="white", mew=.4)
        ax.plot(*xy[n - 1], "o", color=RUNC[r], ms=9 if cur in (None, r) else 6, mec="white", mew=1.2)
    im = np.unravel_index(np.nanargmin(F), F.shape); ax.plot(a[im[0]], b[im[1]], "x", color="white", ms=9, mew=2)
    ax.set_aspect("equal"); ax.grid(False)
    return cs


def fig_planes(Z):
    for name in sorted(p.name for p in (EVO / "pcaplane").glob("*")):
        M = load_plane(name)
        if len(M) < 2:
            continue
        key, pcs = name.rsplit("_pc", 1)[0], [int(x) - 1 for x in name.rsplit("_pc", 1)[1].split("-")]
        ev = Z[f"{key}_ev"]; a, b = M["nll"]["a"], M["nll"]["b"]
        surfaces = {}
        for r in ("nll", "jepa"):
            for it_show in (int(M[r]["its"][8]), int(M[r]["its"][-1])):        # iteration 250 and 5000 teachers
                k = list(M[r]["its"]).index(it_show)
                surfaces[(r, it_show)] = {"nll": M[r]["nll"], "lat": M[r]["lat"][k], "jepa": M[r]["nll"] + M[r]["lat"][k]}
        L = {o: lvl(np.stack([s[o] for s in surfaces.values()])) for o, _ in OBJ}
        fig, axs = plt.subplots(4, 3, figsize=(16, 20), layout="constrained")
        for row, ((r, it_show), S) in enumerate(surfaces.items()):
            for col, (o, ttl) in enumerate(OBJ):
                cs = surf_panel(axs[row, col], a, b, S[o], L[o][1], Z, key, pcs)
                axs[row, col].set_title(f"{ttl}" + ("" if o == "nll" else f" — {r.upper()}-run teacher frozen at it {it_show}"), fontsize=8)
                if row == 3:
                    fig.colorbar(cs, ax=axs[:, col], location="bottom", shrink=.8, aspect=40, label=f"{ttl} (nats)")
                axs[row, col].set_xlabel(f"PC{pcs[0] + 1} ({ev[pcs[0]]:.1%})"); axs[row, col].set_ylabel(f"PC{pcs[1] + 1} ({ev[pcs[1]]:.1%})")
        axs[0, 0].legend(["", "NLL run", "", "", "JEPA run"], loc="lower left")
        fig.suptitle(f"Exact loss surfaces on the fixed {key.replace('_', ' ')} PCA plane PC{pcs[0] + 1}×PC{pcs[1] + 1} (affine plane through the PCA mean)\n"
                     "NLL is teacher-free (rows identical); latent / JEPA use the stated frozen teacher. Paths are projected checkpoints; "
                     "white × = in-plane minimum", fontsize=10)
        save(fig, f"p4_surfaces_{name}")
        # 3-D surfaces: NLL and JEPA (final teachers)
        fig = plt.figure(figsize=(18, 11), layout="constrained")
        AA, BB = np.meshgrid(a, b, indexing="ij")
        for i, (r, o, ttl) in enumerate((("nll", "nll", "observation NLL (teacher-free)"), ("nll", "lat", "latent KL, NLL-run teacher @5000"),
                                         ("jepa", "lat", "latent KL, JEPA-run teacher @5000"), ("nll", "jepa", "JEPA objective, NLL-run teacher @5000"),
                                         ("jepa", "jepa", "JEPA objective, JEPA-run teacher @5000"), ("jepa", "nll", "observation NLL with both paths"))):
            ax = fig.add_subplot(2, 3, i + 1, projection="3d"); S = surfaces[(r, int(M[r]["its"][-1]))][o]
            top = np.nanpercentile(S, 90); Sc = np.minimum(S, top)
            ax.plot_surface(AA, BB, Sc, cmap="viridis_r", lw=0, antialiased=True, alpha=.85, rstride=1, cstride=1)
            ax.contour(AA, BB, Sc, levels=12, offset=np.nanmin(S), cmap="viridis_r", linewidths=.6)
            for rr in ("nll", "jepa"):
                xy = Z[f"{key}_proj_{rr}"][:, pcs]; Mr = M[rr]
                on = Mr["on_plane"]; val = on[:, 0] if o == "nll" else (on[:, 1] if o == "lat" else on.sum(1))
                if rr == r or o == "nll":
                    ax.plot(xy[:, 0], xy[:, 1], np.minimum(val, top) + 1e-3, "-o", color=RUNC[rr], ms=2, lw=1.8)
            ax.set_title(ttl + "\n(clipped at the 90th percentile; path = loss at the PROJECTED points)", fontsize=8)
            ax.set_xlabel(f"PC{pcs[0] + 1}"); ax.set_ylabel(f"PC{pcs[1] + 1}"); ax.view_init(32, -125)
        fig.suptitle(f"3-D view of the {name} plane", fontsize=11)
        save(fig, f"p4b_surface3d_{name}")
        fig_projected_vs_actual(M, name)


def fig_projected_vs_actual(M, name):
    fig, axs = plt.subplots(1, 4, figsize=(20, 4.6), layout="constrained")
    for r in ("nll", "jepa"):
        its = M[r]["its"]; A, P = M[r]["actual"], M[r]["on_plane"]
        for ax, j, ttl in ((axs[0], 0, "train NLL"), (axs[1], 1, "latent KL (own teacher at that checkpoint)")):
            ax.plot(its, A[:, j], "-o", ms=3, color=RUNC[r], label=f"{r.upper()} run — actual checkpoint")
            ax.plot(its, P[:, j], "--", color=RUNC[r], label=f"{r.upper()} run — its projection onto the plane")
            ax.set_xscale("symlog", linthresh=10); ax.set_yscale("log"); ax.set_title(ttl); ax.set_xlabel("iteration"); ax.legend(fontsize=6)
        axs[2].plot(its, P.sum(1) - A.sum(1), "-o", ms=3, color=RUNC[r], label=f"{r.upper()} run")
        axs[3].plot(its, M[r][f"offplane_{r}"], "-o", ms=3, color=RUNC[r], label=f"{r.upper()} run")
    axs[2].set_xscale("symlog", linthresh=10); axs[2].set_yscale("symlog", linthresh=1e-3); axs[2].axhline(0, color=INK2, lw=.6)
    axs[2].set_title("JEPA objective: projected − actual (nats)"); axs[2].set_xlabel("iteration"); axs[2].legend()
    axs[3].set_xscale("symlog", linthresh=10); axs[3].set_title("distance from the actual checkpoint to the plane"); axs[3].set_xlabel("iteration")
    axs[3].set_ylabel("logit units"); axs[3].legend()
    fig.suptitle(f"{name}: losses at the projected points versus at the actual checkpoints", fontsize=11)
    save(fig, f"p5_projected_vs_actual_{name}")


def movie_plane(Z, name="equal_joint_pc1-2"):
    M = load_plane(name)
    if len(M) < 2:
        return
    key, pcs = name.rsplit("_pc", 1)[0], [int(x) - 1 for x in name.rsplit("_pc", 1)[1].split("-")]
    a, b = M["nll"]["a"], M["nll"]["b"]; its = [int(i) for i in M["nll"]["its"]]; ev = Z[f"{key}_ev"]
    allS = {o: np.stack([M[r]["nll"] if o == "nll" else (M[r]["lat"] if o == "lat" else M[r]["nll"][None] + M[r]["lat"]) for r in M]) for o, _ in OBJ}
    L = {o: lvl(allS[o])[1] for o in allS}
    out = FIG / "frames" / name; out.mkdir(parents=True, exist_ok=True); paths = []
    for k, it in enumerate(its):
        fig = plt.figure(figsize=(20, 11), layout="constrained"); gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, .9])
        for row, r in enumerate(("nll", "jepa")):
            S = {"nll": M[r]["nll"], "lat": M[r]["lat"][k], "jepa": M[r]["nll"] + M[r]["lat"][k]}
            for col, (o, ttl) in enumerate(OBJ):
                ax = fig.add_subplot(gs[row, col]); cs = surf_panel(ax, a, b, S[o], L[o], Z, key, pcs, upto=it, cur=r)
                ax.set_title(ttl + ("  (teacher-free; static)" if o == "nll" else f"\n{r.upper()}-run teacher frozen at iteration {it}"), fontsize=8)
                ax.set_xlabel(f"PC{pcs[0] + 1} ({ev[pcs[0]]:.1%})"); ax.set_ylabel(f"PC{pcs[1] + 1} ({ev[pcs[1]]:.1%})")
                if row == 1:
                    fig.colorbar(cs, ax=ax, location="bottom", shrink=.8, aspect=30, label="nats")
        ax = fig.add_subplot(gs[0, 3])
        for r in ("nll", "jepa"):
            A, P = M[r]["actual"], M[r]["on_plane"]
            ax.plot(its, A.sum(1) if r == "jepa" else A[:, 0], "-", color=RUNC[r], label=f"{r.upper()} run: own objective at actual checkpoint")
            ax.plot(its, P.sum(1) if r == "jepa" else P[:, 0], "--", color=RUNC[r], label=f"{r.upper()} run: same, at projected point")
            ax.plot(it, (A.sum(1) if r == "jepa" else A[:, 0])[k], "o", color=RUNC[r], mec=INK)
        ax.set_xscale("symlog", linthresh=10); ax.set_yscale("log"); ax.axvline(it, color=INK2, lw=.8); ax.legend(fontsize=6); ax.set_xlabel("iteration")
        ax.set_title("projected vs actual loss (nats)")
        ax = fig.add_subplot(gs[1, 3])
        for r in ("nll", "jepa"):
            ax.plot(its, M[r][f"offplane_{r}"], "-", color=RUNC[r], label=f"{r.upper()} run"); ax.plot(it, M[r][f"offplane_{r}"][k], "o", color=RUNC[r], mec=INK)
        ax.set_xscale("symlog", linthresh=10); ax.axvline(it, color=INK2, lw=.8); ax.legend(); ax.set_xlabel("iteration")
        ax.set_title("distance of the actual checkpoint from the plane (logit units)")
        fig.suptitle(f"iteration {it} — fixed joint PCA plane PC{pcs[0] + 1}×PC{pcs[1] + 1}; both paths drawn up to this iteration. "
                     "Latent / JEPA surfaces change only because the teacher changes (the plane and the student grid are fixed)", fontsize=11)
        p = out / f"it={it:05d}.png"; fig.savefig(p, dpi=75); plt.close(fig); paths.append(p)
    gif(paths, FIG / f"{name}.gif")


def gif(paths, dest):
    frames = [Image.open(p).convert("P", palette=Image.Palette.ADAPTIVE, colors=255) for p in paths]
    dur = [900] * len(frames); dur[-1] = 3000
    frames[0].save(dest, save_all=True, append_images=frames[1:], duration=dur, loop=0, optimize=True); print("wrote", dest)


# --------------------------------------------------------------------------- p6 student vs teacher
def fig_steps():
    fig, axs = plt.subplots(1, 2, figsize=(16, 5), layout="constrained")
    for ax, r in zip(axs, ("nll", "jepa")):
        f = EVO / f"steps_{r}.json"
        if not f.exists():
            continue
        S = json.load(open(f)); x = np.arange(len(S)); w = .27
        ax.bar(x - w, [s["d_lat_student"] for s in S], w, color="#257de0", label="student moves, teacher fixed at the earlier checkpoint")
        ax.bar(x, [s["d_lat_teacher"] for s in S], w, color="#f47230", label="teacher moves, student fixed at the later checkpoint")
        ax.bar(x + w, [s["d_nll"] for s in S], w, color=INK2, label="Δ observation NLL (teacher-free)")
        ax.set_yscale("symlog", linthresh=1e-4); ax.axhline(0, color=INK, lw=.6)
        ax.set_xticks(x, [f"{s['frm']}→{s['to']}" for s in S], rotation=80, fontsize=6)
        ax.set_ylabel("change in loss (nats)"); ax.set_title(f"{r.upper()} run: change in latent KL split into student and teacher parts"); ax.legend(fontsize=6)
    save(fig, "p6_student_vs_teacher")


# --------------------------------------------------------------------------- p7-p9 PCA × Hessian (exact HVPs)
def load_curv():
    D = {}
    for f in sorted((EVO / "pcacurv").glob("*.json")):
        j = json.load(open(f)); D[(j["run"], j["iteration"])] = j
    return D


def fig_curv(D):
    if not D:
        return
    sets = [("equal_joint", 5), ("divergence", 3), ("steps_raw_joint", 3)]
    fig, axs = plt.subplots(len(sets), 3, figsize=(18, 4.2 * len(sets)), layout="constrained")
    for row, (key, k) in enumerate(sets):
        for col, (h, ttl) in enumerate(OBJ):
            ax = axs[row, col]
            for r in ("nll", "jepa"):
                its = sorted(i for rr, i in D if rr == r)
                if not its:
                    continue
                nm = D[(r, its[0])]["names"]
                for j in range(k):
                    idx = nm.index(f"{key}:{j + 1}")
                    ax.plot(its, [D[(r, i)]["rayleigh"][h][idx] for i in its], ls=["-", "--", ":", "-.", (0, (1, 3))][j], color=RUNC[r], lw=1.2,
                            label=f"{r.upper()} run, PC{j + 1}")
            ax.set_xscale("symlog", linthresh=10); ax.set_yscale("symlog", linthresh=1e-7); ax.axhline(0, color=INK, lw=.6)
            ax.set_title(f"{ttl} curvature along {key.replace('_', ' ')} PCs (own frozen teacher)", fontsize=8); ax.set_xlabel("iteration")
            if col == 0:
                ax.set_ylabel("vᵀHv (nats per logit², exact HVP)"); ax.legend(ncol=2, fontsize=5)
    fig.suptitle("Curvature the trajectories encounter along fixed principal directions, evaluated at every checkpoint of each run", fontsize=11)
    save(fig, "p7_pc_curvature")
    # eigenvalues of the PC-block Hessians (k x k)
    fig, axs = plt.subplots(1, 3, figsize=(18, 4.6), layout="constrained")
    for ax, (h, ttl) in zip(axs, OBJ):
        for r in ("nll", "jepa"):
            its = sorted(i for rr, i in D if rr == r)
            E = np.array([np.linalg.eigvalsh(np.array(D[(r, i)]["blocks"][h]["equal_joint"])) for i in its])
            for j in range(E.shape[1]):
                ax.plot(its, E[:, j], color=RUNC[r], lw=1, alpha=.4 + .12 * j, label=f"{r.upper()} run" if j == 0 else None)
        ax.set_xscale("symlog", linthresh=10); ax.set_yscale("symlog", linthresh=1e-7); ax.axhline(0, color=INK, lw=.6)
        ax.set_title(f"{ttl}: eigenvalues of Pᵀ H P in the joint PC1-5 subspace"); ax.set_xlabel("iteration"); ax.legend()
    save(fig, "p7b_pc_block_eigenvalues")
    # alignment with exact Hessian subspaces at the six exact checkpoints
    ex = {k: v for k, v in D.items() if "exact_alignment" in v}
    if ex:
        cats = ["dominant", "weak_positive", "near_null", "negative", "weak5", "top10"]
        fig, axs = plt.subplots(len(ex), 3, figsize=(18, 3.3 * len(ex)), layout="constrained", squeeze=False)
        for row, ((r, i), j) in enumerate(sorted(ex.items(), key=lambda t: (t[0][0], t[0][1]))):
            nm = j["names"]; cols = [c for c in nm if c.split(":")[0] in ("equal_joint", "divergence", "steps_raw_joint") and int(c.split(":")[-1]) <= 3] + (["step_next"] if "step_next" in nm else [])
            for col, (h, ttl) in enumerate(OBJ):
                A = j["exact_alignment"][h]; M = np.array([[A[c][nm.index(n)] for n in cols] for c in cats])
                ax = axs[row, col]; im = ax.imshow(M, cmap="Greys", vmin=0, vmax=1, aspect="auto"); ax.grid(False)
                ax.set_yticks(range(len(cats)), [f"{c} ({A['uniform'].get(c, 10 / 6240):.3f})" for c in cats], fontsize=6)
                ax.set_xticks(range(len(cols)), cols, rotation=60, fontsize=6)
                for a_ in range(M.shape[0]):
                    for b_ in range(M.shape[1]):
                        ax.text(b_, a_, f"{M[a_, b_]:.2f}", ha="center", va="center", fontsize=5, color="white" if M[a_, b_] > .5 else INK)
                ax.set_title(f"{r.upper()} run @ {i}: PC energy in exact {ttl} eigen-classes", fontsize=8)
        fig.suptitle("Where principal directions sit in the exact Hessian eigenbasis (value in brackets = fraction for a random direction)", fontsize=11)
        save(fig, "p8_pc_in_exact_subspaces")


def main():
    Z = dict(np.load(EVO / "pca.npz")); R = json.load(open(EVO / "pca.json"))
    fig_variance(Z, R); fig_recon(Z); fig_paths(Z, R); fig_planes(Z); fig_steps(); fig_curv(load_curv()); movie_plane(Z)


if __name__ == "__main__":
    main()
