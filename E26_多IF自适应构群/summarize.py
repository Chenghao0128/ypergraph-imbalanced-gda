"""Independent probability and confusion-matrix verification, plots and Chinese report."""
from pathlib import Path
import json,hashlib
import numpy as np
import torch,pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
rows=[];classes=[];audits=[];protocol=[]
for factor in (10,20,50):
    d=R/f"if{factor}"
    data=torch.load(d/"prepared.pt",weights_only=False)
    y=data["target_y"].numpy()
    sy=data["g"]["source_y"].numpy()
    counts=np.bincount(sy,minlength=5);tail=counts<counts.mean()
    proto=json.loads((d/"protocol.json").read_text());protocol.append(proto)
    starts=[]
    for method in ("baseline","fixed","adaptive"):
        z=np.load(d/(method+".npz"));p=z["p"];pred=p.argmax(1)
        assert np.array_equal(z["source_indices"],data["idx"])
        assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-6)
        cm=np.bincount(y*5+pred,minlength=25).reshape(5,5)
        tp=cm.diagonal();rec=tp/cm.sum(1);precision=np.divide(tp,cm.sum(0),out=np.zeros(5),where=cm.sum(0)>0);f=2*tp/(cm.sum(0)+cm.sum(1))
        rows.append(dict(IF=factor,method=method,accuracy=tp.sum()/len(y),macro=f.mean(),tail=rec[tail].mean(),worst_recall=rec.min(),zero_recall=int(sum(rec==0)),max_prediction=cm.sum(0).max()/len(y)))
        for k in range(5):
            classes.append(dict(IF=factor,method=method,c=k,source_count=counts[k],tail=bool(tail[k]),precision=precision[k],recall=rec[k],f1=f[k],support=cm.sum(1)[k],predicted=cm.sum(0)[k]))
        a=json.loads((d/(method+"_audit.json")).read_text());starts.append(a["initial"])
        for item in a["groups"]:audits.append(dict(IF=factor,method=method,**item))
        if factor==20:
            old=(next(R.parent.glob("E24_*/baseline_CE_CB.npz")) if method=="baseline" else next(R.parent.glob("E25_*"))/f"dynamic_{method}_CE_CB.npz")
            assert np.array_equal(p,np.load(old)["p"]),"IF20 predictions changed"
    assert len(set(starts))==1
df=pd.DataFrame(rows);pc=pd.DataFrame(classes);au=pd.DataFrame(audits)
df.to_csv(R/"metrics.csv",index=False);pc.to_csv(R/"classes.csv",index=False);au.to_csv(R/"groups.csv",index=False)
fig,axs=plt.subplots(1,3,figsize=(16,5),layout="constrained")
for ax,key in zip(axs,["macro","tail","worst_recall"]):
    (df.pivot(index="IF",columns="method",values=key)*100).plot.bar(ax=ax,title=key,rot=0)
fig.savefig(R/"comparison.png",dpi=150);plt.close(fig)
fig,axs=plt.subplots(2,3,figsize=(16,10),layout="constrained")
for j,factor in enumerate((10,20,50)):
    for i,key in enumerate(["recall","predicted"]):
        pc[pc.IF==factor].pivot(index="c",columns="method",values=key).plot.bar(ax=axs[i,j],title=f"IF {factor} {key}",rot=0)
fig.savefig(R/"classes.png",dpi=150);plt.close(fig)
last=au[au.epoch==55].copy()
fig,axs=plt.subplots(1,3,figsize=(15,5),layout="constrained")
for ax,factor in zip(axs,(10,20,50)):
    last[(last.IF==factor)&(last.method=="adaptive")].set_index("c")[["k3","k4","k5"]].plot.bar(stacked=True,ax=ax,title=f"IF {factor} neighbor counts",rot=0)
fig.savefig(R/"groups.png",dpi=150);plt.close(fig)
text=["# E26 多IF配对小试","2026-11-20。单种子ACM→Citation，源CE50轮后，从每个IF共同检查点续训5轮CE+CB。源域动态重排Top6候选，固定5或落差截断3/4/5。","## 成绩","|IF|方法|Accuracy %|Macro-F1 %|尾类召回 %|","|---|---|---:|---:|---:|"]
for r in df.itertuples():text.append(f"|{r.IF}|{r.method}|{r.accuracy*100:.2f}|{r.macro*100:.2f}|{r.tail*100:.2f}|")
text.append("## 构群与失败分析")
for factor in (10,20,50):
    s=df[df.IF==factor].set_index("method");v=last[(last.IF==factor)&(last.method=="adaptive")]
    text.append(f"IF{factor}自适应相对固定Macro-F1 {(s.loc['adaptive','macro']-s.loc['fixed','macro'])*100:+.2f}个百分点，相对无超图 {(s.loc['adaptive','macro']-s.loc['baseline','macro'])*100:+.2f}。选3/4/5人数 {int(v.k3.sum())}/{int(v.k4.sum())}/{int(v.k5.sum())}，平均K {np.average(v.mean_k,weights=v.centers):.3f}。")
    for method in ("baseline","fixed","adaptive"):
        c=pc[(pc.IF==factor)&(pc.method==method)]
        text.append(f"{method}逐类召回为 "+"/".join(f"{x*100:.2f}" for x in c.recall)+f"%，零召回类别{int(s.loc[method,'zero_recall'])}。")
text.extend(["## 核验与局限","每个IF三组起始参数哈希一致，目标概率归一化及混淆矩阵复算通过。IF20三条件概率与E24/E25逐元素一致。尾类按本IF源计数低于均值定义，跨IF应同时查看固定类别的召回。","IF同时改变节点总量、度和连接、每节点补偿参数数量；不能唯一归因类别比例。50轮温启动和5轮续训是短程协议。尚需多种子、全程训练与K分布随机置换对照。目标真值仅固定结束后用于评价，无目标标签选参，未提交Git。"])
(R/"实验结论.md").write_text(chr(10).join(text),encoding="utf8")
(R/"verification.json").write_text(json.dumps(dict(completed=9,IF20_exact_replay=True,paired_start=True,probabilities_and_metrics=True,source_protocols=protocol,run_sha256=hashlib.sha256((R/"run.py").read_bytes()).hexdigest()),indent=2))
print(df.to_string(index=False))
