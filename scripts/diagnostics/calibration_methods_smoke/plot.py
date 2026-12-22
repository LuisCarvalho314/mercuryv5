import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
R=json.load(open("results.json"))["models"]; H=[0,1,2,4,8,16,32,64]; x=np.arange(len(H))
RULES=[("nll","Conv. EM","#eb6834"),("hl005","HL 5","#84b9f3"),("hl010","HL 10","#519ced"),("hl020","HL 20","#2370cd"),("hl040","HL 40","#1757ac"),("hl080","HL 80","#0e3d7e")]
MN={"A":"A: argmax occupancy, hard","B":"B: posterior occupancy, hard","C":"C: posterior occupancy, soft"}
plt.rcParams.update({"font.family":"sans-serif","font.size":9.5,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#9a9993","axes.labelcolor":"#52514e","xtick.color":"#52514e","ytick.color":"#52514e"})
def curves(metric,fn,ylab,ylim,title):
    f,ax=plt.subplots(2,3,figsize=(14,7.6),sharex=True,sharey=True,constrained_layout=True)
    for r,al in enumerate(("GT","GT2")):
        for c,m in enumerate("ABC"):
            a=ax[r,c]
            for arm,lab,col in RULES:
                k=f"{al} {arm}"
                if k in R: a.plot(x,[R[k]["openloop"][m][str(h)][metric] for h in H],"--" if arm=="nll" else "-",color=col,lw=2,marker="o",ms=4.5,mec="white",mew=1,label=lab,zorder=5 if arm=="nll" else 3)
            a.set_title(f"{'Exact clones (GT)' if al=='GT' else 'Doubled clones (GT2)'} · {MN[m]}",loc="left",fontsize=9.5,color="#0b0b0b")
            a.set_xticks(x,[str(h) for h in H]); a.set_ylim(*ylim); a.grid(axis="y",color="#e1e0d9",lw=.8); a.set_axisbelow(True)
            if r==1: a.set_xlabel("Rollout horizon (steps)")
            if c==0: a.set_ylabel(ylab)
            if c==0: a.legend(frameon=False,fontsize=8.5,loc="lower left" if metric=="p_correct" else "upper left")
    f.suptitle(title,x=.01,ha="left",fontsize=11,color="#0b0b0b"); f.savefig(fn,dpi=140)
sub="8×5 room, 10k transitions, seed 0; causal-filter start; calibration walk 0, 99 test walks (GT half-lives 5–20 not yet trained)"
curves("p_correct","calib_openloop_p_correct.png","Probability on the correct cell",(0.55,1.005),"Open-loop correct-cell probability by calibration method\n"+sub)
curves("drop_from_h0","calib_openloop_drop.png","Decline from horizon 0",(0,0.13),"Decline in correct-cell probability relative to horizon 0\n"+sub)
# calibration comparison
f,ax=plt.subplots(2,2,figsize=(13,7.4),constrained_layout=True)
mc={"A":"#84b9f3","B":"#2370cd","C":"#0e3d7e"}
for r,al in enumerate(("GT","GT2")):
    arms=[(a,l) for a,l,_ in RULES if f"{al} {a}" in R]; xi=np.arange(len(arms))
    a=ax[r,0]
    for j,m in enumerate("ABC"):
        a.bar(xi+(j-1)*0.26,[R[f"{al} {k}"]["heldout"][m]["similarity"] for k,_ in arms],0.24,color=mc[m],label=MN[m])
    a.set_xticks(xi,[l for _,l in arms]); a.set_ylim(0.7,1.04); a.grid(axis="y",color="#e1e0d9",lw=.8); a.set_axisbelow(True)
    a.set_title(f"{'Exact clones (GT)' if al=='GT' else 'Doubled clones (GT2)'}: held-out transition similarity",loc="left",fontsize=9.5,color="#0b0b0b")
    if r==0: a.legend(frameon=False,fontsize=8.5,loc="upper center",ncol=3,bbox_to_anchor=(0.5,1.0))
    a=ax[r,1]; bins=["< 1 step","1–10","10–100","≥ 100"]; bc=["#d9d8d2","#b0aea6","#7a7970","#3d3c38"]
    bottom=np.zeros(len(arms))
    for bi in range(3):
        v=np.array([R[f"{al} {k}"]["calibration"]["clones"]["occupancy_bins"][bi]["test_mass"] for k,_ in arms]); a.bar(xi,v,0.5,bottom=bottom,color=bc[bi],label=f"occupancy {bins[bi]}{"" if "step" in bins[bi] else " steps"}"); bottom+=v
    a.plot(xi,[R[f"{al} {k}"]["calibration"]["clones"]["test_mass_never_argmax"] for k,_ in arms],"D",color="#eb6834",ms=7,mec="white",label="mass on clones that never win the argmax (= unmatched under A)")
    a.set_xticks(xi,[l for _,l in arms]); a.set_ylim(0,0.11); a.grid(axis="y",color="#e1e0d9",lw=.8); a.set_axisbelow(True)
    a.set_title("Test filter mass on low-occupancy clones (stacked) and on never-argmax clones",loc="left",fontsize=9.5,color="#0b0b0b")
    if r==0: a.legend(frameon=False,fontsize=8.5,loc="upper left")
f.suptitle("Calibration methods: held-out similarity and where the unmatched mass sits\n"+sub,x=.01,ha="left",fontsize=11,color="#0b0b0b"); f.savefig("calib_comparison.png",dpi=140)
