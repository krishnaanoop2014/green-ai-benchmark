import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker
plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif","Times New Roman","DejaVu Serif"],"font.size":8,"axes.labelsize":8,"legend.fontsize":6.5,"xtick.labelsize":7,"ytick.labelsize":7})
g=pd.read_csv("config_table.csv")
col=["#0072B2","#D55E00","#009E73","#CC79A7","#E69F00","#56B4E9"]; mk=["o","s","^","D","v","P"]; ls=["-","--","-.",":","-","--"]
titles={"tabular":"(a) Tabular, CoverType","vision":"(b) Vision, CIFAR-10","text":"(c) Text, AG News"}
def panel(ax,tg,norm):
    ac="val"; A=tg[ac].max(); E=tg.loc[tg[ac].idxmax(),"wh"]
    for k,(fam,fg) in enumerate(tg.groupby("family")):
        fg=fg.sort_values("wh")
        x=100*fg.wh/E if norm else fg.wh; y=100*fg.val/A if norm else fg.val
        ax.errorbar(x,y,yerr=(100*fg.val_sd/A if norm else fg.val_sd),marker=mk[k],ms=3.5,lw=1,ls=ls[k],capsize=1.5,color=col[k],label=fam.replace("ResNet18-","RN18 "))
    ax.set_xscale("log"); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.grid(alpha=.3,lw=.4)
    if norm:
        ax.axhline(95,color="gray",ls=":",lw=.8); ax.axhline(90,color="gray",ls=":",lw=.8)
        ax.set_xlabel("Energy, % of best configuration (log)"); ax.set_ylim(60,101.5)
    else:
        ax.set_xlabel("Training energy, Wh (log)")
for norm,name in ((False,"fig1_accuracy_vs_energy"),(True,"fig2_normalised_returns")):
    fig,axs=plt.subplots(1,3,figsize=(7.0,2.35))
    for ax,t in zip(axs,("tabular","vision","text")):
        panel(ax,g[g.task==t],norm); ax.set_title(titles[t],fontsize=8)
        if t=="tabular": ax.set_ylabel("Validation accuracy, % of best" if norm else "Validation accuracy (%)")
        ax.legend(loc="lower right",frameon=False,handlelength=2.2)
    if not norm:
        axs[0].set_ylim(65,95)
    plt.tight_layout(pad=.4); plt.savefig(name+".png",dpi=300); plt.close()
print("ok")
