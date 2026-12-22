import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=json.load(open("results.json"))["models"]; P=json.load(open("per_problem.json")); X=json.load(open("extra.json")); H=range(1,7)
RULES=[("nll","Conv. EM","#eb6834"),("hl005","HL 5","#84b9f3"),("hl010","HL 10","#519ced"),("hl020","HL 20","#2370cd"),("hl040","HL 40","#1757ac"),("hl080","HL 80","#0e3d7e")]
plt.rcParams.update({"font.family":"sans-serif","font.size":9.5,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#9a9993","axes.labelcolor":"#52514e","xtick.color":"#52514e","ytick.color":"#52514e"})
sub="8×5 room, 10k transitions, seed 0; 29 tasks with optimal route 1–6 steps (3 start = goal tasks excluded)"
f,ax=plt.subplots(2,2,figsize=(12,8),sharex=True,constrained_layout=True)
for c,al in enumerate(("GT","GT2")):
    for r,(met,lab) in enumerate((("success","Physical goal success"),("p_goal","Predicted probability on the goal cell (soft map)"))):
        a=ax[r,c]
        if met=="success": a.plot(list(H),[X["ceiling"][str(h)] for h in H],color="#9a9993",lw=6,alpha=.35,solid_capstyle="round",label="Best achievable in exactly H steps")
        for arm,l,col in RULES:
            k=f"{al} {arm}"
            if k in R: a.plot(list(H),[R[k]["feasible"][str(h)][met] for h in H],"--" if arm=="nll" else "-",color=col,lw=2,marker="o",ms=5,mec="white",mew=1,label=l,zorder=5 if arm=="nll" else 3)
        a.set_ylim(0,1.03); a.grid(axis="y",color="#e1e0d9",lw=.8); a.set_axisbelow(True)
        a.set_title(f"{'Exact clones (GT)' if al=='GT' else 'Doubled clones (GT2)'}: {lab.lower()}",loc="left",fontsize=9.5,color="#0b0b0b")
        if r==1: a.set_xlabel("Fixed planning horizon H")
        if c==0: a.set_ylabel(lab.split(" (")[0])
        if r==0: a.legend(frameon=False,fontsize=8.5,loc="upper left")
f.suptitle("Native sum-product planning: fixed-horizon results\n"+sub+". GT2 curves overlap.",x=.01,ha="left",fontsize=11,color="#0b0b0b"); f.savefig("plan_horizon.png",dpi=140)
# J vs physical success
keys=[f"{al} {a}" for al in ("GT","GT2") for a,_,_ in RULES if f"{al} {a}" in R]
f,a=plt.subplots(figsize=(12,5.2),constrained_layout=True); rng=np.random.default_rng(0)
for i,k in enumerate(keys):
    rows=[r for r in P[k] if r["opt"]]
    for ok,col,dx in ((True,"#2370cd",-0.17),(False,"#eb6834",0.17)):
        J=[r[str(h)]["J"] for r in rows for h in H if r[str(h)]["success"]==ok]
        a.scatter(i+dx+rng.uniform(-.09,.09,len(J)),np.maximum(J,1e-8),s=12,color=col,alpha=.55,lw=0,label=("Plan reaches goal" if ok else "Plan misses goal") if i==0 else None)
    a.text(i,2.2,f"AUROC {X[k]['auroc']:.2f}",ha="center",fontsize=8.5,color="#52514e")
lab={"nll":"Conv. EM"}; a.set_xticks(range(len(keys)),[k.split()[0]+"\n"+(lab.get(k.split()[1]) or "HL "+str(int(k.split()[1][2:]))) for k in keys])
a.set_yscale("log"); a.set_ylim(1e-8,5); a.set_ylabel("Terminal goal-evidence score J = b_H · L_g")
a.grid(axis="y",color="#e1e0d9",lw=.8); a.set_axisbelow(True); a.legend(frameon=False,fontsize=8.5,loc="lower left")
a.set_title("Goal-evidence score against actual physical success, all fixed-horizon plans (29 tasks × 6 horizons per checkpoint); J floored at 1e-8 for display",loc="left",fontsize=9.5,color="#0b0b0b")
f.savefig("plan_score_vs_success.png",dpi=140)
