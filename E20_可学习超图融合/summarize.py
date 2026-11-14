from pathlib import Path
import json,csv,hashlib
import numpy as np
from sklearn.metrics import accuracy_score,f1_score,precision_recall_fscore_support,confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;O=R/'summary';O.mkdir(exist_ok=True)
plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
names=dict(baseline='不使用超图',null='超图权重为0',fixed025='固定25%',learned='可学习融合')
rows=[];classes=[];rs=[];checks=[]
fig,axs=plt.subplots(2,2,figsize=(11,8))
for mode,name in names.items():
 d=json.loads((R/'results'/f'{mode}.json').read_text());z=np.load(R/'results'/f'{mode}_predictions.npz');y=z['target_labels'];p=z['target_probabilities'];pred=p.argmax(1);k=p.shape[1];tail=np.array(d['tail_classes'])
 acc=accuracy_score(y,pred);f=f1_score(y,pred,labels=range(k),average='macro',zero_division=0);pr,re,fs,sup=precision_recall_fscore_support(y,pred,labels=range(k),zero_division=0)
 assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5)
 assert abs(f-d['metrics']['macro_f1'])<1e-12 and abs(acc-d['metrics']['accuracy'])<1e-12
 ih=hashlib.sha256(z['source_indices'].tobytes()).hexdigest();assert ih==d['source_indices_sha256']
 row=dict(method=name,accuracy=acc,macro_f1=f,tail_recall=re[tail].mean(),source_fit_macro_f1=d['source_training_fit']['macro_f1'],eta_mean=d['eta']['mean'],eta_std=d['eta']['std'],largest_predicted_fraction=np.bincount(pred,minlength=k).max()/len(y));rows.append(row);rs.append(d);checks.append(dict(mode=mode,probability_metrics_pass=True,source_hash=ih))
 for i in range(k):classes.append(dict(method=name,class_id=i,precision=pr[i],recall=re[i],f1=fs[i],support=int(sup[i]),predicted_count=int((pred==i).sum()),source_count=d['source_counts'][i],source_tail=bool(i in tail),source_eta=d['eta']['per_source_class'][i]))
 ax=axs.flat[0];ax.plot([v['epoch'] for v in d['history']],[v['source_ce'] for v in d['history']],label=name)
 axs.flat[1].plot(range(k),re,marker='o',label=name)
 axs.flat[2].plot(range(k),np.bincount(pred,minlength=k)/len(y),marker='o',label=name)
 if mode=='learned':axs.flat[3].hist(z['source_eta'],bins=25,color='teal');axs.flat[3].axvline(.25,color='black',linestyle='--')
 f2,aa=plt.subplots(1,2,figsize=(10,4));aa[0].imshow(confusion_matrix(y,pred,labels=range(k)),cmap='Blues');aa[0].set(title=name+'：混淆矩阵',xlabel='预测类',ylabel='真实类');aa[1].bar(np.arange(k)-.2,re,width=.4,label='Recall');aa[1].bar(np.arange(k)+.2,fs,width=.4,label='F1');aa[1].set(ylim=(0,1),xlabel='类别');aa[1].legend();f2.tight_layout();f2.savefig(O/f'{mode}_classes.png',dpi=160);plt.close(f2)
for ax,title in zip(axs.flat,['源分类训练损失','目标逐类召回','目标预测类别占比','可学习权重分布（源节点）']):ax.set_title(title);ax.grid(alpha=.2)
for ax in axs.flat[:3]:ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(O/'diagnostics.png',dpi=160);plt.close(fig)
fig,ax=plt.subplots(figsize=(9,4));xx=np.arange(4)
for j,(key,label) in enumerate([('accuracy','Accuracy'),('macro_f1','Macro-F1'),('tail_recall','尾类召回')]):ax.bar(xx+(j-1)*.23,[r[key]*100 for r in rows],width=.23,label=label)
ax.set_xticks(xx,list(names.values()));ax.set_ylabel('%');ax.legend();fig.tight_layout();fig.savefig(O/'comparison.png',dpi=160);plt.close(fig)
for filename,data in [('metrics.csv',rows),('per_class.csv',classes)]:
 with (O/filename).open('w',encoding='utf-8-sig',newline='') as f:wr=csv.DictWriter(f,fieldnames=data[0].keys());wr.writeheader();wr.writerows(data)
assert len(set(d['initial_parameter_sha256'] for d in rs))==1
assert len(set(d['source_indices_sha256'] for d in rs))==1
# No target forward during training: baseline/null must match exactly despite H consuming dropout RNG.
checks.append(dict(initialization_equal=True,source_sampling_equal=True))
(O/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf8')
lines=['# E20 可学习融合短实验','', 'ACMv9→Citationv1，IF20，seed0，固定30轮；只用源分类交叉熵。所有方案共用采样和含门控模块的初始化。目标只走原图分支。', '', '|方法|Accuracy %|Macro-F1 %|尾类召回 %|源训练 Macro-F1 %|平均超图权重|', '|---|---:|---:|---:|---:|---:|']
for r in rows:lines.append('|'+r['method']+'|'+ '|'.join(f"{r[key]*100:.2f}" for key in ['accuracy','macro_f1','tail_recall','source_fit_macro_f1','eta_mean'])+'%|')
b,n,fx,lr=rows
lines+=['','## 事实与失败分析',f"可学习相对固定25%：Macro-F1差{(lr['macro_f1']-fx['macro_f1'])*100:+.2f}个百分点；尾类召回差{(lr['tail_recall']-fx['tail_recall'])*100:+.2f}个百分点。",f"源节点融合权重均值{rs[-1]['eta']['mean']:.5f}、标准差{rs[-1]['eta']['std']:.5f}、范围[{rs[-1]['eta']['min']:.5f},{rs[-1]['eta']['max']:.5f}]。这只是源监督学到的融合强度，不能解释成已经校准的超边可靠性。",'源域尾类定义为源样本数低于类别均值的类；逐类源数量、目标支持、召回、F1及源权重均值见per_class.csv。源训练拟合不是验证集成绩。',f"可学习方案最大单类预测占比{lr['largest_predicted_fraction']*100:.2f}%；需结合逐类召回判断少数类失效，不能仅看总体Accuracy。",'baseline跳过超图，null仍计算超图而权重为0；训练时额外分支消耗Dropout随机数，所以不能要求最终训练结果相同。参数初始化和输入相同。', '', '## 方法与局限', '本批只更新固定融合为逐节点门控，构群、共享GCN参数不变。门控输入为归一化原图和超图嵌入拼接（停止该输入的梯度），MLP32→8→1，eta=0.5 sigmoid，末层零初始化使起点等于25%。源分类损失训练门控。', '这是现代UDAGCN风格自实现，不是UDAGCN作者官方复现。复用E18作者释放数据和全局算子；全局缓存节点身份尚未得到独立完全证明，所以结论限本批内部对照。', '这批未训练域适应损失；不等于完成GDA方法比较。一个方向、一个种子、30轮不能证明改进稳定；不能和论文充分训练的主表直接排名。未用目标真值选轮次、参数或种子；未提交或推送Git。', '下一步应先排查全局算子/原图分支的跨域表示和输入归一化，再决定是否扩大门控实验；如继续门控，需要源验证或预先固定协议和多种子，不按目标结果调门控范围。']
(O/'小试结论.md').write_text('\n'.join(lines),encoding='utf8')
print(json.dumps(rows,ensure_ascii=False,indent=2))
