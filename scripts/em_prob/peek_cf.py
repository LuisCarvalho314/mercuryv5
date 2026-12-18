"""Print a compact view of one counterfactual/directional result file."""
import json, sys
import numpy as np
r = json.load(open(sys.argv[1]))
print('base', {k: round(v, 4) for k, v in r['base'].items() if isinstance(v, float)})
if 'oracle_alignment' in r:
    print('oracle align conf', round(r['oracle_alignment']['confidence'], 4), 'identity frac', r['oracle_alignment']['identity_fraction'])
print('imm identity', r['imm_identity_max_abs'], 'corr_imm norm', r['corr_imm_fisher_norm'])
D = r['directions']
ks = ['M_per_transition', 'Mmarg', 'Mpair', 'Iobs_louis', 'Cc', 'slope_train_nll', 'slope_heldout_nll_bits', 'slope_soft_tv', 'slope_canonical_tv', 'raw_fisher_norm', 'fisher_norm_occ']
print('dir'.ljust(12), *[k[:12].rjust(12) for k in ks])
for k in [k for k in D if not k.startswith('rand')]:
    print(k.ljust(12), *['%12.3g' % D[k][q] for q in ks])
for fam in ['rand_iso', 'rand_occ']:
    v = np.array([[D[k][q] for q in ks] for k in D if k.startswith(fam)])
    print((fam + ' med').ljust(12), *['%12.3g' % x for x in np.median(v, 0)])
    print((fam + ' max').ljust(12), *['%12.3g' % x for x in v.max(0)])
for k, v in r.get('finite', {}).items():
    print('finite', k, 'exact', round(v['exact_M'], 4), [(s['eps'], round(s.get('symmetric', s.get('plus', np.nan)), 4)) for s in v['sweep']])
for k, u in r['updates'].items():
    print('update', k, {q: round(x, 4) for q, x in u.get('metric_change', {}).items() if q in ('canonical_tv', 'heldout_tv', 'soft_tv', 'heldout_nll_bits', 'I_norm')},
          'pc-dominated rows', u['rows_pseudocount_dominated'])
for k, u in r['matched'].items():
    if k != 'd_star':
        print('matched', k, 's', round(u['scale'], 4), 'KL/tr %.3g marg %.3g pair %.3g' % (u['traj_kl_ab_per_transition'], u['marginal_kl_ab'], u['pairwise_kl_ab']),
              {q: round(x, 5) for q, x in u.get('metric_change', {}).items() if q in ('canonical_tv', 'soft_tv', 'heldout_nll_bits')})
print({k: round(v, 3) for k, v in r['fisher_cosines'].items()})
