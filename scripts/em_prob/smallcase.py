"""Shared small validation CSCG (3 symbols with 2, 3, 1 clones, 4 actions) and numpy loaders of the reference modules."""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def rand_T(rng, K, conc=1.0):
    return rng.dirichlet(np.full(K, conc), size=(4, K))


def small_problem(seed=0, n=9):
    rng = np.random.default_rng(seed); co = np.repeat(np.arange(3), [2, 3, 1])
    x = rng.integers(0, 3, n); a = rng.integers(0, 4, n - 1)
    return rng, co, x, a


def reference_modules():
    """offline_jepa and distillation loaded from their files (no mercury_runs package import: avoids polars)."""
    pkg = "cscg_reference"
    if pkg not in sys.modules:
        sys.modules[pkg] = types.ModuleType(pkg); sys.modules[pkg].__path__ = []
    mods = {}
    for name in ("distillation", "offline_jepa"):
        spec = importlib.util.spec_from_file_location(f"{pkg}.{name}", ROOT / "src/mercury_runs/algorithms/cscg" / f"{name}.py")
        m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m); mods[name] = m
    return mods["offline_jepa"], mods["distillation"]
