import json, numpy as np, sys
sys.path.insert(0,'results/diagnostics/calibration_methods_smoke'); import calib_study as cs
D='/Users/lcarv/.claude/jobs/0f72fa63/tmp/plan/'; R=json.load(open(D+'results.json')); P=json.load(open(D+'per_problem.json'))
walks,gt,_=cs.re_.walk_context(23,str(cs.CAP)); nxt=np.asarray(gt['T_GT']).argmax(-1)
ceil={h:[] for h in range(1,7)}
for r in P['true model']:
    S={r['start']}
    for h in range(1,7):
        S={int(nxt[a,s]) for s in S for a in range(nxt.shape[0])}; ceil[h].append(r['goal'] in S and r['opt']>0)
print('opt dist', np.bincount([r['opt'] for r in P['true model']]).tolist())
print('ceiling exact-H reachable (feasible)', [round(sum(ceil[h])/29,3) for h in range(1,7)])
out={'ceiling':{h:sum(ceil[h])/29 for h in ceil}}
for k,s in R['models'].items():
    f=s['feasible']; a=f['auto']; e=f['evaluator_shortest_success']; q=s['start_equals_goal']
    rows=[r for r in P[k] if r['opt'] and r['opt']>0]
    Jsucc=[r[str(h)]['J'] for r in rows for h in range(1,7) if r[str(h)]['success']]; Jfail=[r[str(h)]['J'] for r in rows for h in range(1,7) if not r[str(h)]['success']]
    # AUROC of J for success within problem-horizon pairs
    Js=np.array(Jsucc); Jf=np.array(Jfail); au=np.mean([(js>Jf).mean()+0.5*(js==Jf).mean() for js in Js]) if len(Js) and len(Jf) else None
    pf=[r[str(h)]['p_goal'] for r in rows for h in range(1,7) if not r[str(h)]['success']]
    print(f"{k:22s} auto succ {a['success']:.3f} pgoal {a['p_goal']:.3f} nll {a['nll_bits']:.3f} zero {a['zero']} imp {a['imp_fallback']:.3f} ratio {a['ratio_sp']:.3f} optlen {a['chose_optimal_length']:.3f} | shortest found {e['found']:.3f} ratio {e['ratio_sp']:.3f} | H6 succ {f['6']['success']:.3f} p {f['6']['p_goal']:.3f} nll {f['6']['nll_bits']:.3f} | unreach {[f[str(h)]['model_unreachable_plans'] for h in range(1,7)]} | J succ med {np.median(Js):.3g} fail med {np.median(Jf):.3g} AUROC {au:.3f} | p_goal on failed plans max {max(pf):.3f} | same-goal: auto succ {q['auto']['success']:.2f} H {q['auto']['H_chosen']} p {q['auto']['p_goal']:.3f}")
    out[k]=dict(auroc=au)
json.dump(out,open(D+'extra.json','w'))
