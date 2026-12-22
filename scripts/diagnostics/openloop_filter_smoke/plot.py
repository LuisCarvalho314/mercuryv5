import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=json.load(open("results.json"))["models"]; H=[0,1,2,4,8,16,32,64]; x=range(len(H))
L=[("GT nll","Conv. EM, exact clones (GT)","#eb6834","-"),("GT2 nll","Conv. EM, doubled clones (GT2)","#eb6834","--"),
   ("GT hl080","HL 80, exact clones (GT)","#2370cd","-"),("GT2 hl080","HL 80, doubled clones (GT2)","#2370cd","--")]
plt.rcParams.update({"font.family":"sans-serif","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#9a9993","axes.labelcolor":"#52514e","xtick.color":"#52514e","ytick.color":"#52514e"})
for m,title,fn in (("p_correct","Probability on the correct cell","filter_openloop_p_correct.png"),("accuracy","Argmax accuracy","filter_openloop_accuracy.png")):
    f,a=plt.subplots(figsize=(7.2,4.6),constrained_layout=True)
    for k,lab,c,ls in L:
        a.plot(x,[R[k]["results"]["matched"][str(h)][m] for h in H],ls,color=c,lw=2,marker="o",ms=5,mec="white",mew=1.2,label=lab)
    a.set_xticks(list(x),[str(h) for h in H]); a.set_xlabel("Rollout horizon (steps)"); a.set_ylim(0.6,1.01)
    a.grid(axis="y",color="#e1e0d9",lw=.8); a.set_axisbelow(True); a.legend(frameon=False,fontsize=9,loc="lower left")
    a.set_title(f"{title}: causal-filter start, open-loop rollout\n8×5 room, 10k transitions, seed 0, 99 test walks, calibration walk 0",loc="left",fontsize=10.5,color="#0b0b0b")
    f.savefig(fn,dpi=150)
