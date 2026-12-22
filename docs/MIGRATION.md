# Migration to the CUDA workstation

Target: Windows PC, RTX 4070 Ti Super (16 GB VRAM). State as of 2026-12-22 (capacity sweep gracefully stopped).
Run everything inside **WSL2 (Ubuntu)**: JAX's CUDA wheels are Linux-only. Keep the repository and data on the WSL
file system (`~/mercuryv5`), not under `/mnt/c` (much slower I/O).

## 1. Code

| Branch | Contents |
|---|---|
| `em-prob-space` | self-supervised EM / capacity study (`scripts/em_prob/`), diagnostics (`scripts/diagnostics/`), this guide |
| `wip/main-checkout-2026-12-22` | MERCURY–CSCG hybrid, CSCG distillation / offline JEPA, evaluation v5, analysis notebooks |

```bash
git clone https://github.com/LuisCarvalho314/mercuryv5.git ~/mercuryv5 && cd ~/mercuryv5
git switch em-prob-space
# third-party CSCG reference (git-ignored, MIT licence; room_eval imports chmm_actions from it)
git clone https://github.com/vicariousinc/naturecomm_cscg external/naturecomm_cscg
git -C external/naturecomm_cscg checkout 3168ccb263d1afd62e4a4b844698aaf630e88ce2
```

**Copy `src/maze_environment/LEVEL.py` from the Mac working copy by hand** (it is deliberately never committed). The
local version adds the empty-room levels (`empty_room`, `EMPTY_ROOM_FIRST_LEVEL = 26`, +34 lines) that the N6, N7 and
R9x5 rooms use; with the committed version those rooms fail (`IndexError` in `level_sensor`). L23 works either way.

## 2. Environment (one uv project)

All dependencies are in `pyproject.toml` / `uv.lock`; JAX is an extra chosen per machine:

| Extra | JAX | Use |
|---|---|---|
| `cpu` | jax 0.12.1 | exactly what the capacity sweep used (training and evaluation) |
| `cuda` | jax[cuda12] 0.12.1 (Linux) | the workstation |
| `mps` | jax 0.11.2 + jax-mps 0.11.1 (Apple silicon) | desmoothing evaluator's GPU open-loop on the Mac |

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh        # uv >= 0.8
uv sync --extra cuda                                    # or --extra cpu; Python 3.13 is fetched by uv if needed
PYTHONPATH=.:src .venv/bin/python -c "import jax; print(jax.__version__, jax.devices())"   # expect CudaDevice(id=0)
```

`cpu` / `cuda` conflict with `mps` (different JAX versions), so one environment holds one backend. The scripts use the
JAX installed in `.venv`; the older layout (`.venv-jax`, `.venv-jaxmps` beside a project `.venv` in the main checkout)
is still recognised as a fallback on the Mac. Exact package lists of the three Mac environments:
`docs/env/*.freeze.txt` (`.venv-jax` trained the sweep with numpy 2.5.5 / scipy 1.18.1; the unified lock has numpy
2.3.3 / scipy 1.16.2: evaluations reproduce identically, see §5).

## 3. Data (not in git: `results/` is ignored)

Required for the next phase and for checking the existing results (paths under `results/diagnostics/`):

| Path | Size | What |
|---|---|---|
| `capacity_fp32/` | 12 GB | problems, checkpoints, sweep evaluations, reports (GT 1.7 GB, GT2 3.7 GB, GT5 0.5 GB, U100 6.0 GB, U50 0.6 GB) |
| `em_rooms/evaluation/` | 42 MB | evaluation walks (`capacity_fp32/evaluation` is a relative symlink to it) |
| 320 files `em_rooms/<room>_n<size>/seed=*/problem.{npz,json}` | 100 MB | GT problems (`capacity_fp32/<room>_n<size>/seed=*/problem.*` are relative symlinks to them) |
| `desmooth/results/` | 0.2 GB | desmoothing evaluation cache (still being backfilled at the time of writing) |
| `datasets/` (repo root) | 32 MB | maze datasets (partly ignored) |

Optional: the rest of `em_rooms/` (3.8 GB, earlier room studies), `em_prob_space_l23/` (0.5 GB), `logs/` (0.9 GB);
the main checkout's `results/current` (37 GB) and `results/diagnostics` (6.7 GB) belong to the MERCURY / CSCG studies.
U50 (Uniform50) folders hold problem data only (no runs) and are kept.

Copy with symlinks preserved (tar or rsync -a; never `cp -L`), e.g. from the Mac to an external drive:

```bash
cd <mac repo>/results/diagnostics
tar -cf /Volumes/<drive>/capacity.tar capacity_fp32 em_rooms/evaluation desmooth/results \
    $(sed -n 's|^em_rooms/|em_rooms/|p' ../../docs/migration/sweep_stop_2026-12-22/linked_targets.txt | grep -v '/evaluation$')
# on the workstation (WSL)
mkdir -p ~/mercuryv5/results/diagnostics && tar -xf /mnt/<drive>/capacity.tar -C ~/mercuryv5/results/diagnostics
```

Verify the copy (sha256 lists made after the stop; the capacity list excludes symlinks and `sweep_stop_2026-12-22/`):

```bash
cd ~/mercuryv5/results/diagnostics/capacity_fp32 && gunzip -c ~/mercuryv5/docs/migration/sweep_stop_2026-12-22/capacity_fp32.sha256.gz | sha256sum -c --quiet
cd ../em_rooms && sha256sum -c --quiet ~/mercuryv5/docs/migration/sweep_stop_2026-12-22/em_rooms_evaluation.sha256
cd .. && sha256sum -c --quiet ~/mercuryv5/docs/migration/sweep_stop_2026-12-22/em_rooms_linked_problems.sha256
```

Absolute symlinks (10, listed in `symlinks.txt`) point into other Mac worktrees (`deep-cscg-phase13`) and to the old
worktree path (`ssl_then_em/*/evaluation`); recreate them only if those studies move too.

## 4. Diagnostics code

`scripts/diagnostics/` is a tracked copy of code that runs from `results/diagnostics/<name>/` (caches are written next
to it). After the data copy, put the code back in place: `rsync -a scripts/diagnostics/ results/diagnostics/`.
Repository paths are found from the file location (no machine paths), except three one-off helpers that read the old
job folder (`filter_benchmark/cpushare.py`, `filter_benchmark/drive.sh`, `planning_smoke/extract.py`).

## 5. Checking that results are accessible and reproducible

```bash
S=scripts/diagnostics/capacity_fp32/sweep_stop_2026-12-22
PYTHONPATH=.:src .venv/bin/python $S/verify_integrity.py $PWD /tmp/integrity.json        # every checkpoint / json opens
PYTHONPATH=.:src .venv/bin/python $S/verify_reproduction.py $PWD /tmp/repro.json        # 6 stored evaluations recomputed
```

On the Mac (2026-12-22): integrity 0 problems over 18,336 checkpoints, 800 problems, 1,753 done records, 12,264
evaluation files, 15,777 desmoothing files; reproduction: S_TV_A identical to 6 decimals in all 6 cases (GT and GT2,
full and lag-1 decoders, steps 1,000–20,000, 5k–40k transitions), largest field difference 7.6e-6 — with the old
environments, with the unified `uv sync --extra cpu` environment (`verify_reproduction*.json`), and from a fresh clone
of this branch (upstream CSCG at the pinned commit, Mac `LEVEL.py` copied, data linked read-only) — all identical. Expect float32
argmax ties to differ occasionally on another backend (GPU, other JAX version): each cache records its JAX version.

## 6. Sweep state at the stop (details: `docs/migration/SWEEP_STATE_2026-12-22.md`)

2,240 scheduled runs: 1,753 completed, 5 partial (resumable from `latest.npz`), 482 not started (GT allocation hl005 /
hl010 / hl020: 480; GT2 R9x5_n40000 seed 9 hl080 / hl160: 2). The sweep resumes where it stopped with
`results/diagnostics/capacity_fp32/run_sweep.sh` (finished runs are skipped, partial ones resume) — not to be restarted
for the next phase, which uses a new configuration.

## 7. Next phase (not implemented)

- Allocations GT1 (= `GT`, exact clone counts, `room_prepare.py`), GT1.5 and GT2 (`ablation_prepare.py`:
  `per = gt * b`). **GT1.5 is undefined**: `1.5 * gt` is fractional for odd counts — choose a rounding rule (e.g.
  ceil per symbol) and a problem-folder name before preparing data.
- Batched CUDA backend: the JAX trainer (`room_train.py`, `em_core.EMBatch`) and decoders already batch over runs;
  the CUDA work is device placement, float32/float64 policy and batch sizing for 16 GB, plus the scheduler's slots.
- Keep `capacity_fp32` read-only and write the new phase to a new results folder.
