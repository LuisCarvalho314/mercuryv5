"""Arm registry for the teacher-formulation ablation (scripts/jax_teacher_ablation.py). No imports: shared by the
trainer, the analysis tools and the scheduler. Everything except the latent target is identical to the existing runs.

Families
  frozen   fz040 / fz080 / fz160: the converged EMA teacher (final checkpoint teacher of the half-life 40 / 80 / 160 run)
           held fixed; target = its forward-backward smoothed posterior (original inference, same information asymmetry)
  soft     qs{eps}: q = (1 - eps) q_oracle + eps u_x (u_x uniform over clones of the observed symbol)
  noisy    qnf{s} / qnr{s}: q = softmax_x(log q_eps0 + sigma xi), eps0 = NOISE_EPS; f: xi sampled once (fixed),
           r: xi resampled every iteration; noise seed separate from the (shared) initialisation
  matched  qnm{s}: deterministic softened oracle with eps chosen so that mean target entropy = E_xi[mean entropy] of
           the noisy target with the same sigma
  anneal   qal{T}: eps_t = 0.5 (1 - t / T)_+ (linear);  qax{tau}: eps_t = 0.5 exp(-t / tau)
  entmatch qeg{h} / qet{h}: eps per observation group (g) or per timestep (t) chosen so the softened-oracle target
           entropy matches the EMA half-life-h teacher's smoothed-posterior entropy at every checkpoint (linear in
           iteration between checkpoints)
All q* arms keep the fixed oracle clone allocation (k-th clone of symbol s <-> k-th cell of s).
"""
FROZEN = {"fz040": "jepa", "fz080": "hl080", "fz160": "hl160"}          # arm -> mechanism run supplying the teacher
SOFT = {"qs001": .01, "qs005": .05, "qs010": .1, "qs025": .25, "qs050": .5}
NOISE_EPS = 0.05
SIGMAS = {"010": .1, "025": .25, "050": .5, "100": 1., "200": 2.}
NOISY = {f"qn{m}{k}": dict(sigma=v, mode=m) for m in ("f", "r") for k, v in SIGMAS.items()}
MATCHED = {f"qnm{k}": v for k, v in SIGMAS.items()}                      # sigma whose expected entropy is matched
ANNEAL_EPS0 = 0.5
ANNEAL = {"qal1000": ("lin", 1000), "qal2000": ("lin", 2000), "qax250": ("exp", 250), "qax500": ("exp", 500)}
ENTSRC = {"040": "jepa", "080": "hl080", "160": "hl160"}
ENTMATCH = {f"qe{lv}{h}": dict(level=lv, src=src) for h, src in ENTSRC.items() for lv in ("g", "t")}
NOISE_SEED = 1000                                                       # target-noise RNG (init is the shared W0)

# training priority (user order: frozen, entropy-matched, softened, noisy, annealed)
PRIORITY = [*FROZEN, *ENTMATCH, *SOFT, *NOISY, *MATCHED, *ANNEAL]
ORACLE_TARGET = tuple(a for a in PRIORITY if a.startswith("q"))
FAMILY = {**{a: "frozen" for a in FROZEN}, **{a: "soft" for a in SOFT}, **{a: "noisy fixed" for a in NOISY if a[2] == "f"},
          **{a: "noisy resampled" for a in NOISY if a[2] == "r"}, **{a: "matched deterministic" for a in MATCHED},
          **{a: "anneal" for a in ANNEAL}, **{a: "entropy-matched group" for a in ENTMATCH if a[2] == "g"},
          **{a: "entropy-matched timestep" for a in ENTMATCH if a[2] == "t"}}
BASELINES = ("nll", "full", "hl080", "hl160", "ofull")                  # full = EMA half-life 40
