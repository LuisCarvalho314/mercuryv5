import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=json.load(open("results.json")); H=[0,1,2,4,8,16,32,64]; x=range(len(H))
L=[("GT nll","Conv. EM, exact clones (GT)","#eb6834","-"),("GT2 nll","Conv. EM, doubled clones (GT2)","#eb6834","--"),
   ("GT hl080","HL 80, exact clones (GT)","#2370cd","-"),("GT2 hl080","HL 80, doubled clones (GT2)","#2370cd","--")]
P=[("p_correct","Probability on the correct state",(0.5,1.01)),("accuracy","Argmax accuracy",(0.5,1.01)),("nll_bits","Predictive NLL (bits, lower is better)",(0,1.05))]
plt.rcParams.update({"font.family":"sans-serif","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#9a9993","axes.labelcolor":"#52514e","xtick.color":"#52514e","ytick.color":"#52514e"})
f,ax=plt.subplots(1,3,figsize=(13.5,4.4),constrained_layout=True)
for a,(m,t,yl) in zip(ax,P):
    for k,lab,c,ls in L:
        a.plot(x,[R[k]["horizons"][str(h)][m] for h in H],ls,color=c,lw=2,marker="o",ms=5,mec="white",mew=1.2,label=lab)
    a.set_title(t,loc="left",fontsize=11,color="#0b0b0b"); a.set_xticks(list(x),[str(h) for h in H]); a.set_xlabel("Rollout horizon (steps)")
    a.set_ylim(*yl); a.grid(axis="y",color="#e1e0d9",lw=.8); a.set_axisbelow(True)
ax[0].legend(frameon=False,fontsize=9,loc="lower left")
f.suptitle("Oracle-initialised open-loop prediction, 8×5 room, 10k transitions, seed 0, 20,000 iterations (student T)",x=.01,ha="left",fontsize=11.5,color="#0b0b0b")
f.savefig("openloop_horizon.png",dpi=150)
