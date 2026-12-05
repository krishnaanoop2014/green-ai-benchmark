import pandas as pd, numpy as np
from scipy import stats
r=pd.read_csv("RAW_RUNS_CSV.csv"); g=pd.read_csv("config_table.csv")
def v(t,f,b): return r[(r.task==t)&(r.family==f)&(r.budget==b)].sort_values("seed").val_acc.values*100
def cmp(name,A,B):
    a,b=v(*A),v(*B); d=b.mean()-a.mean(); va,vb=a.var(ddof=1)/5,b.var(ddof=1)/5; se=np.sqrt(va+vb)
    df=se**4/(va**2/4+vb**2/4); tc=stats.t.ppf(.975,df); t,p=stats.ttest_ind(b,a,equal_var=False)
    sp=np.sqrt((a.var(ddof=1)+b.var(ddof=1))/2)
    return dict(name=name,mA=a.mean(),mB=b.mean(),diff=d,lo=d-tc*se,hi=d+tc*se,p=p,dz=d/sp)
rows=[]
fams=[("tabular","RandomForest",[1,3,30,100]),("tabular","HistGB",[5,10,100,200]),("tabular","LogReg",[5,20,20,100]),
("vision","ResNet18-w1.0",[1,2,8,16]),("vision","ResNet18-w0.5",[2,4,8,16]),("vision","ResNet18-w0.25",[4,8,8,16]),
("text","BERT-mini",[.1,.25,2,4]),("text","DistilBERT",[.1,.25,2,4]),("text","BERT-base",[.1,.25,2,4])]
for t,f,b in fams:
    rows.append(cmp(f"{f} first {b[0]}->{b[1]}",(t,f,b[0]),(t,f,b[1])))
    rows.append(cmp(f"{f} last {b[2]}->{b[3]}",(t,f,b[2]),(t,f,b[3])))
rows.append(cmp("HistGB 50->200",("tabular","HistGB",50),("tabular","HistGB",200)))
rows.append(cmp("RF 3->10 ",("tabular","RandomForest",3),("tabular","RandomForest",10)))
rows.append(cmp("RN w1.0/4 -> w0.25/16",("vision","ResNet18-w1.0",4),("vision","ResNet18-w0.25",16)))
rows.append(cmp("w0.5/16 -> w1.0/16",("vision","ResNet18-w0.5",16),("vision","ResNet18-w1.0",16)))
rows.append(cmp("BERT-mini/2 -> BERT-base/2",("text","BERT-mini",2),("text","BERT-base",2)))
d=pd.DataFrame(rows)
# Holm
o=d.p.argsort().values; m=len(d); adj=np.zeros(m); run=0
for i,k in enumerate(o):
    run=max(run,(m-i)*d.p.iloc[k]); adj[k]=min(1,run)
d["p_holm"]=adj; d.to_csv("holm_comparisons.csv",index=False)
pd.set_option("display.width",250); print(d.round(4).to_string()); print(m)
# marginal cost on validation
def wh(t,f,b): return g[(g.task==t)&(g.family==f)&(g.budget==b)].wh.iloc[0]
for t,f,b in fams[:2]+fams[3:4]+fams[6:]:
    pass
for t,f,b in [fams[0],fams[3],fams[6],fams[7],fams[8]]:
    for (a,c,lab) in ((b[0],b[1],"first"),(b[2],b[3],"last")):
        dw=wh(t,f,c)-wh(t,f,a); dv=v(t,f,c).mean()-v(t,f,a).mean(); print(f,lab,"dWh %.4f dval %.3f WhPerPt %.4f"%(dw,dv,dw/dv))
# test-time table for selected configs
sel=[("tabular","RandomForest",100),("tabular","RandomForest",10),("vision","ResNet18-w1.0",16),("vision","ResNet18-w0.5",8),("text","BERT-base",2),("text","BERT-mini",.5)]
for t,f,b in sel:
    x=g[(g.task==t)&(g.family==f)&(g.budget==b)].iloc[0]; print(f,b,"val %.2f test %.2f ±%.2f wh %.4f net %.4f co2 %.4f"%(x.val,x.acc,x.acc_sd,x.wh,x.net_wh,x.wh*0.475))
