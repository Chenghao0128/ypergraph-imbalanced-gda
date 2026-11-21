"""Summarize all tasks, independently recomputing confusion matrices."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
tasks=[("airport_europe","airport_usa"),("airport_usa","airport_europe"),("twitch_es","twitch_de"),("twitch_engb","twitch_de")]
rows,classes,protocols=[],[],[]
for source,target in tasks:
    task=source+"_to_"+target
    dest=ROOT/task
    data=np.load(dest/"logits.npz")
    protocol=json.loads((dest/"protocol.json").read_text())
    protocols.append(protocol)
    y=data["target_y"]
    nclass=data["global_logits"].shape[1]
    assert np.array_equal(np.unique(y),np.arange(nclass))
    counts=data["source_counts"]
    tail=counts<counts.mean()
    conditions=[("baseline",0.)]+[(kind,a) for kind in ("top5","binary","random10") for a in (.1,.25)]
    for kind,alpha in conditions:
        scores=data["global_logits"].astype("float64")
        if alpha:
            scores=(1-alpha)*scores+alpha*data[kind].astype("float64")
        assert np.isfinite(scores).all()
        scores-=scores.max(1,keepdims=True)
        prob=np.exp(scores)
        prob/=prob.sum(1,keepdims=True)
        assert np.allclose(prob.sum(1),1)
        cm=np.bincount(y*nclass+prob.argmax(1),minlength=nclass*nclass).reshape(nclass,nclass)
        tp=cm.diagonal()
        recall=tp/cm.sum(1)
        precision=np.divide(tp,cm.sum(0),out=np.zeros(nclass),where=cm.sum(0)>0)
        f1=2*tp/(cm.sum(0)+cm.sum(1))
        rows.append(dict(task=task,method=kind,alpha=alpha,accuracy=tp.sum()/len(y),macro=f1.mean(),tail=recall[tail].mean(),target_tail=recall[cm.sum(1)<len(y)/nclass].mean(),worst=recall.min(),max_prediction=cm.sum(0).max()/len(y)))
        for c in range(nclass):
            classes.append(dict(task=task,method=kind,alpha=alpha,c=c,source_count=counts[c],tail=bool(tail[c]),target_tail=bool(cm.sum(1)[c]<len(y)/nclass),precision=precision[c],recall=recall[c],f1=f1[c],support=cm.sum(1)[c],predicted=cm.sum(0)[c]))
df,pc=pd.DataFrame(rows),pd.DataFrame(classes)
df.to_csv(ROOT/"metrics.csv",index=False)
pc.to_csv(ROOT/"classes.csv",index=False)
effects=[]
for task in df.task.unique():
    part=df[df.task==task]
    baseline=part[part.method=="baseline"].iloc[0]
    for row in part.itertuples():
        effects.append(dict(task=task,method=row.method,alpha=row.alpha,macro_delta_pp=(row.macro-baseline["macro"])*100,tail_delta_pp=(row.tail-baseline["tail"])*100))
ef=pd.DataFrame(effects)
ef.to_csv(ROOT/"effects.csv",index=False)
df["condition"]=df.method+"_"+df.alpha.astype(str)
pc["condition"]=pc.method+"_"+pc.alpha.astype(str)
fig,axes=plt.subplots(2,2,figsize=(16,10),layout="constrained")
for ax,task in zip(axes.flat,df.task.unique()):
    (df[df.task==task].set_index("condition")[["macro","tail"]]*100).plot.bar(ax=ax,title=task,rot=35)
fig.savefig(ROOT/"comparison.png",dpi=150)
plt.close(fig)
fig,axes=plt.subplots(2,4,figsize=(22,10),layout="constrained")
for j,task in enumerate(df.task.unique()):
    part=pc[pc.task==task]
    for i,key in enumerate(("recall","predicted")):
        part.pivot(index="c",columns="condition",values=key).plot.bar(ax=axes[i,j],title=task+" "+key,rot=0)
fig.savefig(ROOT/"classes.png",dpi=150)
plt.close(fig)
lines=["# E33 跨数据类型与更大图验证","2026-11-20。按用户澄清扩大数据类型、迁移方向和实际图规模。本批四方向，每方向独立训练200轮无超图ImGDA风格骨干，全图特征/结构可见，目标标签仅末轮评价。源IF10、seed0，CE+CB+CD，沿用公开full-source类别计数。固定目标权重0.1/0.25，不细扫、不按目标分数改参。三结构为原边+Top5、仅原边、原边+Top10池随机选5。","## 数据范围","|方向|源采样节点|目标完整节点|目标无向边|维度|类别|","|---|---:|---:|---:|---:|---:|"]
for p in protocols:
    lines.append(f"|{p['source']}→{p['target']}|{p['source_nodes']}|{p['target_nodes']}|{p['target_edges']}|{p['features']}|{p['classes']}|")
lines.extend(["## 成绩","|方向|结构|权重|Accuracy %|Macro-F1 %|源尾类在目标召回 %|","|---|---|---:|---:|---:|---:|"])
for row in df.itertuples():
    lines.append(f"|{row.task}|{row.method}|{row.alpha:g}|{row.accuracy*100:.2f}|{row.macro*100:.2f}|{row.tail*100:.2f}|")
lines.append("## 逐类失败分析")
for task in df.task.unique():
    for method,alpha in (("baseline",0.),("top5",.1),("top5",.25)):
        part=pc[(pc.task==task)&(pc.method==method)&(pc.alpha==alpha)]
        lines.append(task+f" {method} {alpha:g} 逐类召回 "+"/".join(f"{v*100:.2f}" for v in part.recall)+"%。")
lines.extend(["## 实现修正及局限","本批机场源子图的公开signed-PMI归一化出现非有限值，训练前发现。所有新数据统一使用PPMI=max(PMI,0)、移除零项再归一化，数据和算子单独保存。这是相对E22等旧批的协议差异。编码器、逐源节点补偿及公开损失沿用，不能称原论文官方复现。","源IF采样同时改变节点、结构和补偿参数量。机场特征为共享度one-hot；Twitch为共享3170列，目标标签mature，原始new_id对齐。德国特征文件在发布压缩包中名为musae_DE.json，已按实际格式读取。","超图仅固定模型的目标预测路径增强，训练期间无H，不代表端到端超图训练结果。每个目标图和随机成员固定一次，目标DE被两个任务复用，不能计为两个独立数据集。不同任务源尾类对应类别可能不同，需查看逐类表。单种子，尚无显著性结论。","数据出处为既有struc2vec机场发布与SNAP Twitch原始压缩包，未覆盖旧证据。目标标签不构群、不选轮次或参数。未提交Git。"])
probe=json.loads((ROOT/"feature_probe.json").read_text())
lines.extend(["## 特征分类器诊断","固定L2逻辑回归，源类别均衡权重、源标签训练，输入行归一化，共享特征，C=1、最多1000步，无目标标签选参。此项是输入信息及骨干适配诊断。"])
for row in probe:
    lines.append(row["task"]+f" 特征分类器目标Macro-F1 {row['macro']*100:.2f}%。")
lines.extend(["Twitch西班牙源尾类为mature=True，英语源尾类为mature=False；德国目标较少类别为mature=False。源尾类与目标较少类分别报告于metrics.csv的tail/target_tail及逐类表，不能跨任务合并解释。"])
(ROOT/"实验结论.md").write_text("\n".join(lines),encoding="utf8")
(ROOT/"verification.json").write_text(json.dumps(dict(tasks=4,baseline_training_runs=4,evaluation_paths=28,epochs=200,seed=0,probability_and_confusion_checks=True,run_sha256=hashlib.sha256((ROOT/"run.py").read_bytes()).hexdigest(),ppmi_sha256=hashlib.sha256((ROOT/"nonnegative_ppmi.py").read_bytes()).hexdigest()),indent=2))
print(df[["task","method","alpha","macro","tail"]].to_string(index=False))
print(ef.to_string(index=False))
