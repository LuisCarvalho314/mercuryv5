"""Torch side (.venv): GradCSCG (src/mercury_runs/algorithms/cscg/torch_gradient.py) gradients and Adam steps vs
train_grad.py's JAX implementation (validation/grad_dump.npz) -> validation_grad.json."""
import importlib.util, json, sys, types
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; OUT = ROOT / "results/diagnostics/em_prob_space_l23"
pkg = "cscg_reference"; sys.modules[pkg] = types.ModuleType(pkg); sys.modules[pkg].__path__ = []
for name in ("distillation", "torch_gradient"):
    spec = importlib.util.spec_from_file_location(f"{pkg}.{name}", ROOT / "src/mercury_runs/algorithms/cscg" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
TG = sys.modules[f"{pkg}.torch_gradient"]
torch.set_default_dtype(torch.float64)
P = np.load(OUT / "problem_seed=0.npz"); D = np.load(OUT / "validation/grad_dump.npz")
x, a, co = P["x"].astype(int), P["a"].astype(int), P["clone_obs"]; n_clones = np.bincount(co); n = len(x) - 1; K = len(co)
kappa = 0.002; hist = np.full((4, K, K), kappa); init = np.ones(K)


def term(model, arm, f, q):
    if arm == "nll":
        return model.window_term(x, a[:n], init)
    return model.jepa_term(1.0, None, 0, 0, f, a[:n], q)    # q_{t+1} dense, zero outside C(x_{t+1})


def grad(W, arm, f, q):
    model = TG.GradCSCG(np.exp(W), n_clones, 0.01)
    with torch.no_grad():
        model.W.copy_(torch.as_tensor(W))
    model.evaluate(hist, n, n, term(model, arm, f, q)); return model.W.grad.numpy().copy()


res = dict(gradients={}, adam={})
for nm in ("T0", "nll50", "hl500", "hl1500"):
    for arm in ("nll", "hl080"):
        gt = grad(D[f"W_{nm}"], arm, D[f"f_{nm}"], D[f"q_{nm}"]); gj = D[f"g_{nm}_{arm}"]
        res["gradients"][f"{nm}/{arm}"] = dict(max_abs=float(np.abs(gt - gj).max()), rel=float(np.linalg.norm(gt - gj) / np.linalg.norm(gt)),
                                               norm=float(np.linalg.norm(gt)))
        print(nm, arm, res["gradients"][f"{nm}/{arm}"], flush=True)
for arm in ("nll", "hl080"):
    model = TG.GradCSCG(P["T0"], n_clones, 0.01); errs = []
    for k in range(5):
        model.evaluate(hist, n, n, term(model, arm, D[f"traj_{arm}_f"][k], D[f"traj_{arm}_q"][k])); T = model.step()
        errs.append(float(np.abs(T - D[f"traj_{arm}_T"][k]).max()))
    res["adam"][arm] = dict(max_abs_T_per_step=errs); print(arm, errs, flush=True)
res["pass"] = bool(max(v["rel"] for v in res["gradients"].values()) < 1e-8 and max(max(v["max_abs_T_per_step"]) for v in res["adam"].values()) < 1e-10)
(OUT / "validation_grad.json").write_text(json.dumps(res, indent=1)); print("pass", res["pass"])
