"""Variational free-energy analysis of one existing CSCG teacher-dynamics run (no training changes, no new arms).

The run is replayed deterministically from its iteration-0 state with room_train.build (the compiled training iteration,
same flags) and checked bit for bit against every retained checkpoint; nothing is written back to the run.

Correspondence with the implemented objective (em_core.EMPacked.kl_terms; per transition t, nats)
    context c_t = (x_{<=t}, a_{<=t}), observation x = x_{t+1}, latent z = z_{t+1} (clone of x_{t+1})
    joint      p_T(x_{t+1}, z_{t+1} = j | c_t) = sum_i f_t(i) T[a_t, i, j] 1[j in C(x_{t+1})] = p_{t+1}(j)   (unnormalised)
    surprisal  S_t = -log sum_j p_{t+1}(j) = -log c_t                       (sum_t S_t = -log p_T(x_{1:n} | x_0))
    posterior  p_T(z_{t+1} | x_{t+1}, c_t) = p_{t+1} / c_t = student causal filter f_{t+1}            (q_{s,C})
    recognition q_tau = q^R_{t+1}, the teacher's full-sequence smoothed marginal                     (q_{tau,L})
    F_t = E_q[log q - log p_T(x, z | c)] = S_t + KL(q || f_{t+1}) = S_t + G_t  == the logged 'total' term
Contexts: C = causal filter (x_{<=t+1}), L = full-sequence smoother (x_{0:n}); four recognition distributions
q_{s,C}, q_{s,L}, q_{tau,C}, q_{tau,L} with G_ij = KL(q_ij || q_{s,C}); G_info = G_{s,L}, G_lag = G_{tau,C},
G_int = G_{tau,L} - G_info - G_lag (signed). Conventional EM (nll) and kappa_rel >= 1 runs: recognition = the student's
own smoother (teacher := student), so G_lag = G_int = 0.
Not part of F: the pseudocount prior -(kappa / n) sum log T (reported separately). Accuracy / complexity: emissions are
deterministic, so E_q[-log p(x | z)] = 0 and the complexity KL(q || p_T(z_{t+1} | c_t)) equals F_t exactly (degenerate).
Sequence level (with q = the teacher's Markov path posterior over z_{0:n}):
    F_seq = E_q[log q(z_{0:n}) - log p_T(x_{1:n}, z_{0:n} | x_0)] = S_seq + KL(q(z_{0:n}) || p_T(z_{0:n} | x)),
    S_seq = sum_t S_t; G_seq != sum_t G_t in general (for nll, q = p_T(z | x) and G_seq = 0).
Order of operations (room_train): T_{k+1} = Mstep(T_k; R_k), then R_{k+1} = teacher(R_k, T_{k+1}):
    F00 = F(R_k, T_k), F01 = F(R_k, T_{k+1}), F11 = F(R_{k+1}, T_{k+1}); dF_student = F01 - F00, dF_teacher = F11 - F01.
Geometry: parameter movement M = D_FR (fisher_rao.distance: RMS over A x K rows of 2 x row angle); recognition movement
= mean over transitions of 2 x arccos BC between successive posterior marginals (same per-distribution convention).

Per-iteration records (iterations 0 .. dense-until - 1, then every sparse-every) -> <out>/<seed>/<arm>_iter.npz;
schedule records (retained checkpoints, every 250 to 5,000, every 1,000 after; training and held-out streams,
sequence level, independent numpy verification at verify points) -> <out>/<seed>/<arm>_sched.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import em_core as ec  # noqa: E402
import fisher_rao as fr  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from room_train import RETAIN, build, run_config  # noqa: E402
from train_em import KAPPA  # noqa: E402

OUT = ROOT / "results/diagnostics/em_rooms/free_energy"
IMMEDIATE = ("nll", "fr_relative_k1", "fr_relative_k2")


def xlogy_ratio(q, p):
    """sum q log(q / p) over q > 0 (p > 0 wherever q > 0 is asserted by the caller)."""
    return jnp.sum(jnp.where(q > 0, q * (jnp.log(jnp.where(q > 0, q, 1.)) - jnp.log(jnp.where(p > 0, p, 1.))), 0.), -1)


def entropy(q):
    return -jnp.sum(jnp.where(q > 0, q * jnp.log(jnp.where(q > 0, q, 1.)), 0.), -1)


def dfr(p, q):
    return 2 * fr.row_angle(p, q)


def make_terms(E, seg):
    seg = jnp.asarray(seg)

    @jax.jit
    def cond(Is, Ir):
        """Per-transition conditional quantities (means over t) for student inference Is, teacher inference Ir."""
        cs = jnp.exp(Is["logc"]); cr = jnp.exp(Ir["logc"])
        qsC = Is["p"] / cs[:, None]; qsL = Is["q_next"]; qtC = Ir["p"] / cr[:, None]; qtL = Ir["q_next"]
        S = -Is["logc"]
        kl_impl, _ = E.kl_terms(Is, qtL)                                    # implemented objective term
        F_joint = -entropy(qtL) - jnp.sum(jnp.where(qtL > 0, qtL * jnp.log(jnp.where(Is["p"] > 0, Is["p"], 1.)), 0.), -1)
        G = {k: xlogy_ratio(q, qsC) for k, q in dict(sL=qsL, tC=qtC, tL=qtL).items()}
        H = {k: entropy(q) for k, q in dict(sC=qsC, sL=qsL, tC=qtC, tL=qtL).items()}
        m = lambda v: jnp.mean(v)
        return dict(F=m(kl_impl), F_joint=m(F_joint), S=m(S), G=m(G["tL"]), G_info=m(G["sL"]), G_lag=m(G["tC"]),
                    G_int=m(G["tL"] - G["sL"] - G["tC"]), H_sC=m(H["sC"]), H_sL=m(H["sL"]), H_tC=m(H["tC"]),
                    H_tL=m(H["tL"]), CE_t_s=m(H["tL"] + G["tL"]), neglogjoint=m(F_joint + H["tL"]),
                    post_sep_tL_sC=m(dfr(qtL, qsC)), post_sep_tL_sL=m(dfr(qtL, qsL)),
                    support_violation=jnp.sum((qtL > 0) & (Is["p"] <= 0)))

    @jax.jit
    def kl_only(Is, Ir):
        kl, nl = E.kl_terms(Is, Ir["q_next"]); return jnp.mean(kl), jnp.mean(nl)

    @jax.jit
    def displacement(I0, I1):
        c0 = jnp.exp(I0["logc"]); c1 = jnp.exp(I1["logc"])
        return dict(L=jnp.mean(dfr(I0["q_next"], I1["q_next"])), C=jnp.mean(dfr(I0["p"] / c0[:, None], I1["p"] / c1[:, None])))

    @jax.jit
    def sequence(Is, Ir):
        """Sequence-level F with q = the teacher's Markov path posterior (pair marginals xi^R_t, start marginal q^R_0)."""
        Br, Bs = Ir["G"][seg], Is["G"][seg]                                 # [n, M, M]
        ratio = jnp.where(Ir["q_next"] > 0, Ir["q_next"] / jnp.where(Ir["p"] > 0, Ir["p"], 1.), 0.)
        xi = Ir["f"][:, :, None] * Br * ratio[:, None, :]                   # pair posterior of the teacher
        gam = xi.sum(-1)
        lx = jnp.log(jnp.where(xi > 0, xi, 1.)); lg = jnp.log(jnp.where(gam > 0, gam, 1.))
        cond_ent = -jnp.sum(jnp.where(xi > 0, xi * (lx - lg[:, :, None]), 0.))
        q0 = Ir["q0"]; init = E_init
        H_path = entropy(q0) + cond_ent
        e_logp = jnp.sum(jnp.where(q0 > 0, q0 * jnp.log(jnp.where(init > 0, init, 1.)), 0.)) + \
            jnp.sum(jnp.where(xi > 0, xi * jnp.log(jnp.where(Bs > 0, Bs, 1.)), 0.))
        bad = jnp.sum((xi > 0) & (Bs <= 0)) + jnp.sum((q0 > 0) & (init <= 0))
        F_seq = -H_path - e_logp; S_seq = -jnp.sum(Is["logc"])
        return dict(F_seq=F_seq, S_seq=S_seq, G_seq=F_seq - S_seq, H_path=H_path, seq_support_violation=bad,
                    q0_marg_err=jnp.max(jnp.abs(gam[0] - q0)))

    E_init = jnp.asarray(E.L.init)
    return cond, kl_only, displacement, sequence


def numpy_verify(L, T, R):
    """Independent float64 numpy forward-backward on the same layout; returns per-transition means of S, G, F_joint."""
    K = L.n_states; co = L.clone_obs; x = L.x; a = L.a; n = len(a)
    idx = [np.flatnonzero(co == s) for s in range(co.max() + 1)]

    def fb(Tm):
        f = np.zeros(K); f[idx[x[0]]] = 1. / len(idx[x[0]]); fs, ps, cs = [], [], []
        for t in range(n):
            p = np.zeros(K); p[idx[x[t + 1]]] = f[idx[x[t]]] @ Tm[a[t]][np.ix_(idx[x[t]], idx[x[t + 1]])]
            c = p.sum(); fs.append(f); ps.append(p); cs.append(c); f = p / c
        b = np.zeros(K); b[idx[x[n]]] = 1.; qn = [None] * n
        for t in range(n - 1, -1, -1):
            g = ps[t] / cs[t] * b; qn[t] = g / g.sum()
            nb = np.zeros(K); nb[idx[x[t]]] = Tm[a[t]][np.ix_(idx[x[t]], idx[x[t + 1]])] @ b[idx[x[t + 1]]]
            b = nb / nb.sum()
        return np.array(ps), np.array(cs), np.array(qn)
    ps, cs, _ = fb(T); _, _, qr = fb(R)
    with np.errstate(divide="ignore", invalid="ignore"):
        qs = ps / cs[:, None]
        S = -np.log(cs)
        G = np.where(qr > 0, qr * (np.log(np.where(qr > 0, qr, 1)) - np.log(np.where(qs > 0, qs, 1))), 0).sum(1)
        Fj = np.where(qr > 0, qr * (np.log(np.where(qr > 0, qr, 1)) - np.log(np.where(ps > 0, ps, 1))), 0).sum(1)
    return dict(S=S.mean(), G=G.mean(), F_joint=Fj.mean())


def f64(d):
    return {k: float(v) for k, v in d.items()}


def main():
    p = argparse.ArgumentParser(); p.add_argument("--problem", required=True); p.add_argument("--arm", required=True)
    p.add_argument("--dense-until", type=int, default=5000); p.add_argument("--sparse-every", type=int, default=50)
    p.add_argument("--until", type=int, default=None); p.add_argument("--verify", default="0,1000,final")
    p.add_argument("--heldout", default=str(OUT / "heldout_stream_L23.npz"))
    args = p.parse_args()
    pd = Path(args.problem).resolve(); P = dict(np.load(pd / "problem.npz")); arm = args.arm; cfg = run_config(arm)
    run = pd / "runs" / arm; done = json.loads((run / "done.json").read_text()); final = int(done["iterations"])
    until = min(args.until or final, final)
    L = ec.layout(P["x"], P["a"], P["clone_obs"]); E = ec.EMPacked(L, kappa=KAPPA, stats=json.loads((run / "config.json").read_text()).get("stats", "gemm"))
    H = np.load(args.heldout); Lh = ec.layout(H["x"], H["a"], P["clone_obs"]); Eh = ec.EMPacked(Lh, kappa=KAPPA)
    T, R, iterate = build(E, P, cfg)
    z = np.load(run / "iteration=0.npz"); assert np.array_equal(z["T"], np.asarray(T)) and np.array_equal(z["R"], np.asarray(R))
    immediate = arm in IMMEDIATE
    cond, kl_only, disp, seqf = make_terms(E, L.seg); cond_h, _, _, seqf_h = make_terms(Eh, Lh.seg)
    hist = [json.loads(l) for l in (run / "history.jsonl").open()]
    seed = int(P["seed"]); out = OUT / f"seed={seed}"; out.mkdir(parents=True, exist_ok=True)
    retained = sorted(int(f.stem.split("=")[1]) for f in run.glob("iteration=*.npz"))
    sched = sorted(set(retained) | set(range(0, 5001, 250)) | set(range(5000, final + 1, 1000)))
    verify = {int(v) if v != "final" else final for v in args.verify.split(",")}
    fs = (out / f"{arm}_sched.jsonl").open("w"); rows = []; checks = []
    rec = lambda T_, R_: R_ if not immediate else T_                     # recognition parameters
    IT = E.infer(T); IR = E.infer(rec(T, R)); t0 = time.time()
    for k in range(until + 1):
        if k in retained:                                                  # bit-for-bit replay check
            zk = np.load(run / f"iteration={k}.npz")
            checks.append(dict(iteration=k, dT=float(np.abs(zk["T"] - np.asarray(T)).max()), dR=float(np.abs(zk["R"] - np.asarray(R)).max())))
            assert checks[-1]["dT"] == 0 and checks[-1]["dR"] == 0, checks[-1]
        if k in sched:
            c = f64(cond(IT, IR)); sq = f64(seqf(IT, IR))
            Ih_T = Eh.infer(T); Ih_R = Eh.infer(rec(T, R)); ch = f64(cond_h(Ih_T, Ih_R)); sqh = f64(seqf_h(Ih_T, Ih_R))
            r = dict(iteration=k, train=c, train_seq=sq, heldout=ch, heldout_seq=sqh, n_train=E.n, n_heldout=Eh.n,
                     prior=float(-KAPPA * jnp.sum(jnp.log(T)) / E.n), param_sep=float(fr.distance(rec(T, R), T)))
            if k < len(hist) and "total" in hist[k]:
                r["logged"] = dict(total=hist[k]["total"], nll=hist[k]["nll"], latent=hist[k]["latent"])
            if k in verify:
                r["numpy"] = numpy_verify(L, np.asarray(T), np.asarray(rec(T, R)))
            fs.write(json.dumps(r) + "\n"); fs.flush()
        if k == until:
            break
        Tn, Rn, s = iterate(T, R)
        if k < args.dense_until or k % args.sparse_every == 0:
            ITn = E.infer(Tn); IRn = E.infer(rec(Tn, Rn))
            F00, S00 = (float(v) for v in kl_only(IT, IR)); F01, S01 = (float(v) for v in kl_only(ITn, IR))
            F11, S11 = (float(v) for v in kl_only(ITn, IRn))
            c = cond(IT, IR); dT = disp(IT, ITn); dR = disp(IR, IRn)
            row = dict(iteration=k, F00=F00, S00=S00, F01=F01, S01=S01, F11=F11, S11=S11,
                       prior00=float(-KAPPA * jnp.sum(jnp.log(T)) / E.n), prior01=float(-KAPPA * jnp.sum(jnp.log(Tn)) / E.n),
                       G_info=float(c["G_info"]), G_lag=float(c["G_lag"]), G_int=float(c["G_int"]),
                       H_sC=float(c["H_sC"]), H_sL=float(c["H_sL"]), H_tC=float(c["H_tC"]), H_tL=float(c["H_tL"]),
                       post_sep=float(c["post_sep_tL_sC"]),
                       M_s=float(fr.distance(T, Tn)), M_t=float(fr.distance(rec(T, R), rec(Tn, Rn))),
                       Rec_s_C=float(dT["C"]), Rec_s_L=float(dT["L"]), Rec_t_L=float(dR["L"]), Rec_t_C=float(dR["C"]),
                       param_sep=float(fr.distance(rec(T, R), T)))
            if k < len(hist) and "total" in hist[k]:
                row["logged_total_err"] = abs(hist[k]["total"] - F00) if not immediate else float("nan")
            rows.append(row)
            IT, IR = ITn, IRn
        else:
            IT, IR = None, None
        T, R = Tn, Rn
        if IT is None:
            IT = E.infer(T); IR = E.infer(rec(T, R))
        if k % 1000 == 0:
            print(f"{arm} iter {k} {time.time() - t0:.0f}s", flush=True)
    keys = list(rows[0])
    np.savez_compressed(out / f"{arm}_iter.npz", **{k_: np.array([r_.get(k_, np.nan) for r_ in rows], float) for k_ in keys})
    (out / f"{arm}_meta.json").write_text(json.dumps(dict(arm=arm, seed=seed, problem=str(pd), final=final, until=until,
        immediate_recognition=immediate, replay_checks=checks, dense_until=args.dense_until, sparse_every=args.sparse_every,
        seconds=time.time() - t0), indent=1))
    print(json.dumps(dict(arm=arm, seed=seed, replay_ok=all(c_["dT"] == 0 and c_["dR"] == 0 for c_ in checks), n_iter_rows=len(rows))))


if __name__ == "__main__":
    main()
