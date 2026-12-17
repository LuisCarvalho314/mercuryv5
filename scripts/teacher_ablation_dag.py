"""Dependency-graph schedule for the teacher-formulation ablation (scripts/jax_teacher_ablation.py), on the resumable
runner of scripts/ema_sweep_dag.py (nodes start when dependency nodes are done and required files exist; per-node
logs; failures block only descendants; progressive report).

  /path/.venv/bin/python scripts/teacher_ablation_dag.py [--slots 10]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablation_arms as AA  # noqa: E402
import ema_sweep_dag as R  # noqa: E402

AB = R.TI / "ablation"; SW = AB / "sched"
EXISTING = ("nll", "full", "hl080", "ofull", "ema000", "ema010", "ema025", "ema050", "ema090", "hl010", "hl020", "hl030")
JAC_ITS = (0, 100, 250, 500, 1000, 2500, 5000)


def joint_cmd(arms, out, align, okl=True):
    groups = [f"{a}={AA.FAMILY[a]}".replace(" ", "_") for a in arms if a in AA.FAMILY]
    return ["bash", "-c", " ".join(R.js("jax_pair_pca.py", "--arms", *arms, *(["--okl"] if okl else []), *(["--align"] if align else []),
                                        "--groups", *groups, "--resid-arm", "ofull", "--out", out)) + " && " + " ".join(R.js("jax_canonical_grid.py", out))]


def build():
    N = {}

    def node(name, cmd, deps=(), files=(), out=None, prio=5, lock=None):
        N[name] = dict(cmd=cmd, deps=list(deps), files=[Path(f) for f in files], out=Path(out) if out else SW / "dag" / f"{name}.done", prio=prio, lock=lock, external=None)
    for B in EXISTING:                                                     # clone alignment of existing checkpoints: first
        node(f"align:{B}", R.js("jax_clone_alignment.py", "arm", "--arm", B), out=AB / f"align_{B}.json", prio=200)
    for B in ("nll", "full", "hl080", "hl160", "ofull"):
        node(f"target:{B}", R.js("jax_teacher_ablation.py", "target", "--arm", B), out=AB / f"target_{B}.json", prio=150)
    for k, A in enumerate(AA.PRIORITY):
        run = R.TI / "runs" / A / "seed=0"; base = 120 - k
        node(f"train:{A}", R.js("jax_teacher_ablation.py", "train", "--arm", A), files=[AB / "tables.json"], out=run / "done.json", prio=base)
        node(f"align:{A}", R.js("jax_clone_alignment.py", "arm", "--arm", A), deps=[f"train:{A}"], out=AB / f"align_{A}.json", prio=190)
        node(f"target:{A}", R.js("jax_teacher_ablation.py", "target", "--arm", A), deps=[f"train:{A}"], out=AB / f"target_{A}.json", prio=180)
        node(f"eval:{A}", R.js("jax_transverse_eval.py", "--stage", "ckpt", "--seeds", 0, "--arms", A), deps=[f"train:{A}"], prio=170, lock="evaljson")
        node(f"okl:{A}", R.js("jax_oracle_teacher.py", "align", "--arms", A), deps=[f"eval:{A}"], prio=169, lock="evaljson")
        node(f"soft:{A}", R.js("jax_soft_assignment.py", "arms", "--arms", A), deps=[f"eval:{A}"], out=R.TI / "soft_assign" / "arms" / f"{A}.json", prio=160)
        node(f"straight:{A}", R.js("jax_straight_path.py", "--arms", A), deps=[f"okl:{A}"], prio=60, lock="straightjson")
        node(f"jacobian:{A}", R.js("jax_jacobian.py", "--stage", "evolve", "--run", A, "--its", *JAC_ITS), deps=[f"train:{A}"],
             out=R.LAND / "jacobian" / f"evolve_{A}.json", prio=20)
    early = ["nll", "full", "hl080", "hl160", "ofull", *AA.FROZEN, *AA.ENTMATCH]
    node("joint:early_raw", joint_cmd(early, AB / "joint_early_raw.npz", False), deps=[f"train:{a}" for a in early if a in AA.FAMILY], out=AB / "joint_early_raw.npz", prio=90)
    allarms = ["nll", "full", "hl080", "hl160", "ofull", *AA.PRIORITY]
    for tag, al in (("raw", False), ("aligned", True)):
        node(f"joint:all_{tag}", joint_cmd(allarms, AB / f"joint_all_{tag}.npz", al),
             deps=[f"train:{a}" for a in AA.PRIORITY] + ([f"align:{a}" for a in allarms if a != "hl160"] if al else []), out=AB / f"joint_all_{tag}.npz", prio=95)
    return N


if __name__ == "__main__":
    R.DAG, R.LOGS, R.SW = SW / "dag", SW / "logs", SW
    R.build = build
    R.REPORT_CMD = f"{R.JAXPY} -W ignore scripts/jax_soft_assignment.py merge; {R.PLOTPY} -W ignore scripts/analysis/teacher_ablation_report.py"
    R.main()
