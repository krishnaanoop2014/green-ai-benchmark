import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker
plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif","Times New Roman"],"font.size":8,"axes.labelsize":8,"legend.fontsize":6.5,"xtick.labelsize":7,"ytick.labelsize":7})
g=pd.read_csv("config_table.csv")
fig,axs=plt.subplots(1,2,figsize=(7.0,2.6))
ax=axs[0]
for t,m,c,l in (("tabular","x","#999999","Tabular (CPU)"),("vision","o","#D55E00","Vision (GPU)"),("text","s","#0072B2","Text (GPU)")):
    d=g[g.task==t]; ax.scatter(d.wall_s,d.wh,marker=m,s=14,color=c,label=l,linewidths=.8 if m=="x" else 0.3)
x=np.logspace(-0.7,2.6,10)
for w,ls in ((88,"-"),(55,"--")):
    ax.plot(x,w*x/3600,color="k",lw=.7,ls=ls,alpha=.7); 
ax.text(3.0e0,88*3.0e0/3600*2.2,"88 W",fontsize=7); ax.text(1.0e1,55*1.0e1/3600*.55,"55 W",fontsize=7)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Training wall-clock time (s)"); ax.set_ylabel("Training energy (Wh)"); ax.set_title("(a) Energy follows time",fontsize=8)
ax.legend(frameon=False,loc="upper left"); ax.grid(alpha=.3,lw=.4)
ax=axs[1]
pts={"Vision":[(3.994, 2.362), (15.929, 4.119), (15.929, 4.214), (15.929, 4.227)],"Text":[(9.8, 8.228), (9.8, 8.365), (9.8, 8.329), (9.8, 8.376), (9.8, 8.404), (9.8, 8.386)]}
for (k,v),m,c in zip(pts.items(),("o","s"),("#D55E00","#0072B2")):
    v=np.array(v); ax.scatter(v[:,0],v[:,1],marker=m,s=16,color=c,label=k)
ax.plot([2,20],[2,20],"k--",lw=.7); ax.text(8.2,10.8,"energy = parameters (linear)",fontsize=7,rotation=33)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(2.5,22); ax.set_ylim(2,22)
ax.set_xlabel("Parameter ratio (large / small model)"); ax.set_ylabel("Energy ratio at equal budget"); ax.set_title("(b) Energy against parameters, equal budget",fontsize=8)
for a in (ax,): a.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter()); a.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter()); a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xticks([3,5,10,20]); ax.set_yticks([2,3,5,10,20])
ax.legend(frameon=False,loc="lower right"); ax.grid(alpha=.3,lw=.4)
plt.tight_layout(pad=.4); plt.savefig("fig3_power_and_scaling.png",dpi=300)
