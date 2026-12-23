import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, sys
# (name, parameters, INT8 mean, sd, group) — all 15sp, 5-seed, all-GPU (RESULTS.md 2026-12-10/11)
# Parameters (not .tflite bytes) on x: WrenNet has no deployable .tflite (GRU), so bytes would not be like-for-like.
M=[("MynaNet 1o",120887,92.59,0.67,"o"),("MynaNet 1q (16-mel)",120887,92.38,0.73,"q"),
   ("1r ×0.4",24095,91.66,0.53,"r"),("1r ×0.6",57511,92.24,0.70,"r"),("1r ×0.75",68655,92.17,0.75,"r"),
   ("MatchBoxNet",93711,83.83,2.60,"p"),("DS-CNN-L",342255,83.81,0.80,"p"),("BC-ResNet-8",469135,88.64,1.29,"p"),
   ("TC-ResNet-14",307371,85.73,1.45,"p"),("WrenNet",53906,85.80,0.57,"p"),("MobileNetV2 ×0.75",1401279,87.81,1.18,"p")]
RED, GREY = "#c0392b", "#34495e"
fig,ax=plt.subplots(figsize=(6.4,4.2))
r=sorted([(x,y) for n,x,y,s,g in M if g=="r"])+[(120887,92.59)]
for n,x,y,s,g in M:
    c = GREY if g=="p" else RED
    mk = {"o":"*","q":"^","r":"D","p":"s"}[g]
    ax.errorbar(x,y,yerr=s,fmt=mk,color=c,ms={"o":12,"q":8,"r":5,"p":6}[g],capsize=3,
                mfc=c if g!="r" else "white")
    off={"MynaNet 1o":(8,6),"MynaNet 1q (16-mel)":(8,-12),"1r ×0.4":(-14,10),
         "1r ×0.6":(-30,8),"1r ×0.75":(6,-13)}.get(n,(7,-3))
    ax.annotate(n,(x,y),xytext=off,textcoords="offset points",fontsize=8,color=c)
pts=sorted([(x,y) for _,x,y,_,_ in M],key=lambda p:(p[0],-p[1])); fr=[]; best=-1
for x,y in pts:
    if y>best: fr.append((x,y)); best=y
ax.plot([p[0] for p in fr],[p[1] for p in fr],ls="--",color=RED,alpha=.7,lw=1.5,label="Pareto front")
ax.set_xscale("log"); ax.set_xlabel("Parameters (log scale)"); ax.set_ylabel("INT8 test accuracy (%), 5 seeds")
ax.set_ylim(80,95); ax.grid(alpha=.3,which="both"); ax.legend(loc="lower right",fontsize=8)
fig.tight_layout(); [fig.savefig(f"{sys.argv[1]}.{e}",dpi=200) for e in ("pdf","png")]
