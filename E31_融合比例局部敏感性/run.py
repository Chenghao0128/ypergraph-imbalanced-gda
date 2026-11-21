from pathlib import Path
import json,numpy as np,pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
r=Path("实验")
old=next(r.glob("E30_*"))
out=r/"E31_融合比例局部敏感性";out.mkdir()
src=np.load(next(r.glob("E22_*/results/baseline_full/predictions.npz")))
y=src["target_labels"]; sy=src["source_labels"]
p0=np.load(old/"fixed_alpha_0.npz")["p"].astype("float64")
p25=np.load(old/"fixed_alpha_0.25.npz")["p"].astype("float64")
assert (p0>0).all() and (p25>0).all()
def probability(a):
    l=(1-a/.25)*np.log(p0)+(a/.25)*np.log(p25)
    l-=l.max(1,keepdims=True)
    p=np.exp(l);return p/p.sum(1,keepdims=True)
checks=[]
for a in [0,.1,.25,.5,1.]:
    direct=np.load(old/f"fixed_alpha_{a:g}.npz")["p"]
    p=probability(a)
    error=float(abs(p-direct).max())
    equal=np.array_equal(p.argmax(1),direct.argmax(1))
    assert error<3e-6 and equal,(a,error,equal)
    checks.append(dict(alpha=a,max_probability_error=error,predictions_identical=equal))
tail=np.bincount(sy)<len(sy)/5
rows=[];classes=[];probs=[]
for i in range(20,31):
    a=i/100
    p=probability(a); pred=p.argmax(1)
    assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
    cm=np.bincount(y*5+pred,minlength=25).reshape(5,5)
    tp=cm.diagonal();rc=tp/cm.sum(1);f=2*tp/(cm.sum(0)+cm.sum(1))
    precision=np.divide(tp,cm.sum(0),out=np.zeros(5),where=cm.sum(0)>0)
    rows.append(dict(alpha=a,accuracy=tp.sum()/len(y),macro=f.mean(),tail=rc[tail].mean(),changed_vs_025=int(sum(pred!=p25.argmax(1)))))
    for c in range(5):classes.append(dict(alpha=a,c=c,precision=precision[c],recall=rc[c],f1=f[c],support=cm.sum(1)[c],predicted=cm.sum(0)[c]))
    probs.append(p.astype("float32"))
np.savez_compressed(out/"predictions.npz",alpha=np.arange(20,31)/100,p=np.stack(probs),labels=y)
df=pd.DataFrame(rows);pc=pd.DataFrame(classes)
df.to_csv(out/"metrics.csv",index=False);pc.to_csv(out/"classes.csv",index=False)
fig,ax=plt.subplots(1,3,figsize=(15,4),layout="constrained")
for a,k in zip(ax,["macro","tail","changed_vs_025"]):
    a.plot(df.alpha,df[k]*(1 if k=="changed_vs_025" else 100),"o-")
    a.set_title(k);a.set_xlabel("Hypergraph weight");a.axvline(.25,color="gray",linestyle="--")
fig.savefig(out/"comparison.png",dpi=150);plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(13,5),layout="constrained")
for c in range(5):
    d=pc[pc.c==c];ax[0].plot(d.alpha,d.recall,label=str(c))
    ax[1].plot(d.alpha,d.predicted,label=str(c))
ax[0].set_title("Recall by class");ax[1].set_title("Prediction counts")
for a in ax:a.legend();a.set_xlabel("Hypergraph weight")
fig.savefig(out/"classes.png",dpi=150)
(out/"verification.json").write_text(json.dumps(dict(model="E30 alpha0 fixed205",linear_classifier_log_probability_interpolation=True,checks=checks,target_labels_used="evaluation only; descriptive local sensitivity",new_training=False),indent=2))
text=["# E31 固定模型融合比例局部敏感性","2026-11-20。ACM→Citation，IF20，seed0，固定E30无超图205轮模型，目标超图原Top5，预设0.20—0.30间隔0.01。线性分类器下log概率线性组合等价于融合表示后分类，使用已有0及0.25概率重建，不新增训练。与E30五个原有比例直接结果核对通过，最大误差<3e-6，分类预测完全一致。","|比例|Accuracy %|Macro-F1 %|尾类召回 %|相对0.25改判节点|","|---|---:|---:|---:|---:|"]
for x in df.itertuples():text.append(f"|{x.alpha:.2f}|{x.accuracy*100:.4f}|{x.macro*100:.4f}|{x.tail*100:.4f}|{x.changed_vs_025}|")
text.extend(["局部曲线用于事后敏感性描述，最高目标点不作为正式默认参数。单种子固定权重，无独立泛化验证，不能用细网格的小差异宣称稳定算法增益。后续如确定参数，需源验证规则和多种子/多方向验证。逐类precision/recall/F1、支持和预测数见classes.csv。未提交Git。"])
(out/"实验结论.md").write_text(chr(10).join(text),encoding="utf8")
print(df.to_string(index=False));print(checks)
