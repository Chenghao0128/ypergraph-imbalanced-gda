"""Post-training audit; never selects configurations using target labels."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
from sklearn.metrics import f1_score,recall_score,precision_recall_fscore_support
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
O=R/'summary';O.mkdir(exist_ok=True)
variants=['baseline','null','source_static','both_static','both_reliable','both_dynamic']
files=sorted(R.glob('results_seed*/*.json'))
assert len(files)==144, f'Incomplete batch: {len(files)}/144'
rows=[];classes=[];manifest=[];matched={}
for p in files:
 d=json.loads(p.read_text(encoding='utf8'));z=np.load(p.with_name(p.stem+'_predictions.npz'))
 y=np.load(R.parent/'多数据集验证/prepared'/f"{d['target']}_y.npy")
 pred=z['target_predictions'];prob=z['target_probabilities'];c=len(d['source_counts'])
 assert d['epochs']==200 and d['history'][-1]['epoch']==200
 assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1,atol=1e-6)
 assert np.array_equal(pred,prob.argmax(1))
 assert abs(f1_score(y,pred,labels=range(c),average='macro',zero_division=0)-d['metrics']['macro_f1'])<1e-12
 rec=recall_score(y,pred,labels=range(c),average=None,zero_division=0)
 assert np.allclose(rec,d['metrics']['per_class_recall'])
 assert hashlib.sha256(z['source_original_indices'].tobytes()).hexdigest()==d['source_index_sha256']
 key=(d['source'],d['target'],d['seed']);matched.setdefault(key,set()).add((d['initial_parameter_sha256'],d['source_index_sha256']))
 assert p.with_suffix('.png').exists()
 if d['variant']=='both_dynamic':assert [v['epoch'] for v in d['hypergraph_updates']]==[51,76,101,126,151,176]
 row=dict(source=d['source'],target=d['target'],seed=d['seed'],loss=d['recipe'],variant=d['variant'],f1=d['metrics']['macro_f1']*100,tail_recall=d['metrics']['source_tail_recall']*100,max_prediction_share=max(d['metrics']['predicted_counts'])/len(y)*100,source_fit=d['all_metrics']['source_train']['macro_f1']*100)
 rows.append(row)
 precision,recall,f1,support=precision_recall_fscore_support(y,pred,labels=range(c),zero_division=0)
 for i in range(c):classes.append(dict(**{k:row[k] for k in ['source','target','seed','loss','variant']},class_id=i,precision=precision[i],recall=recall[i],f1=f1[i],support=int(support[i]),predicted_count=int((pred==i).sum())))
 manifest.append(dict(file=str(p.relative_to(R.parent)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
assert all(len(v)==1 for v in matched.values())
for name,data in [('metrics',rows),('per_class',classes)]:
 with (O/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
(O/'verification.json').write_text(json.dumps(dict(trainings=len(rows),target_metrics_recomputed=True,matched_initialization_and_sampling=True,files=manifest),indent=2),encoding='utf8')
fig,axs=plt.subplots(4,2,figsize=(16,18))
lines=['# E15 ASN四方向分项比较','','144次训练完成，ASN五类共同特征数据，四个新增方向；固定末轮，三种子，固定源采样。均值±样本标准差；不按目标成绩挑配置。','','|方向|损失|方案|Macro-F1|源尾类召回|','|---|---|---|---:|---:|']
for i,(s,t) in enumerate([('acm','citation'),('citation','acm'),('dblp','citation'),('citation','dblp')]):
 for j,loss in enumerate(['source','full']):
  ax=axs[i,j]
  for v in variants:
   rr=[r for r in rows if r['source']==s and r['target']==t and r['loss']==loss and r['variant']==v];assert len(rr)==3
   a=np.array([r['f1'] for r in rr]);b=np.array([r['tail_recall'] for r in rr]);x=variants.index(v)
   ax.bar(x,a.mean(),yerr=a.std(ddof=1),capsize=4);ax.scatter([x]*3,a,color='black',s=15)
   lines.append(f'|{s}→{t}|{loss}|{v}|{a.mean():.2f}±{a.std(ddof=1):.2f}|{b.mean():.2f}±{b.std(ddof=1):.2f}|')
  ax.set(title=s+' to '+t+' / '+loss,ylabel='Target Macro-F1 (%)',xticks=range(6),xticklabels=variants,ylim=(0,100));ax.tick_params(axis='x',rotation=25)
fig.tight_layout();fig.savefig(O/'comparison.png',dpi=150);plt.close(fig)
lines+=['','![批次比较](comparison.png)','','## 失败与局限','','下列记录满足至少一个尾类召回为零，或预测最大类占比超过95%；全部保留，不因失败排除：','']
for r in rows:
 cr=[x for x in classes if all(x[k]==r[k] for k in ['source','target','seed','loss','variant'])]
 folder=R
 d=json.loads((folder/f"results_seed{r['seed']}"/f"{r['source']}_to_{r['target']}_{r['loss']}_{r['variant']}.json").read_text(encoding='utf8'))
 zero=[x['class_id'] for x in cr if x['class_id'] in d['tail_classes_from_source'] and x['recall']==0]
 if zero or r['max_prediction_share']>95:lines.append(f"- {r['source']} seed{r['seed']} {r['loss']} {r['variant']}：零召回尾类{zero}，最大预测占比{r['max_prediction_share']:.1f}%。")
lines+=['','这是ASN五类数据配现代UDAGCN骨干的分项诊断，不是UDAGCN原始六类数据或官方复现，固定源样本下考察训练及PPMI随机性。源指标只是训练拟合。动态方案不等于DHGNN复现。移除零相似成员不等于语义可靠；普通加边与随机更新对照尚缺，不能声称高阶独有收益或动态语义更新已获证明。完整逐类精确率/召回/F1及预测数量见per_class.csv。各模型目录保留预测分布和损失曲线。']
(O/'结果与失败分析.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('VERIFIED 144; summary saved',flush=True)

labels={'baseline':'原始基线（无超图前向）','null':'超图权重为0的对照','source_static':'仅源静态超图','both_static':'双域静态超图','both_reliable':'双域超图去零相似成员','both_dynamic':'双域动态超图'}
lines=['# 全部方法成绩明细','','目标Macro-F1（%），固定200轮；三个种子200/201/202；源采样固定200。±为样本标准差，不是置信区间。','','|方向|训练损失|方法|seed200|seed201|seed202|平均|标准差|平均尾类召回|','|---|---|---|---:|---:|---:|---:|---:|---:|']
for source,target in [('acm','citation'),('citation','acm'),('dblp','citation'),('citation','dblp')]:
 for loss in ['source','full']:
  for v in variants:
   rr=sorted([x for x in rows if x['source']==source and x['target']==target and x['loss']==loss and x['variant']==v],key=lambda x:x['seed'])
   vals=np.array([x['f1'] for x in rr]);tail=np.mean([x['tail_recall'] for x in rr])
   lines.append('|'+(source+'→'+target+' IF20')+'|'+('仅源监督' if loss=='source' else '完整域适应')+'|'+labels[v]+'|'+'|'.join(f'{a:.2f}' for a in vals)+f'|{vals.mean():.2f}|{vals.std(ddof=1):.2f}|{tail:.2f}|')
lines+=['','普通加边、随机增边、随机更新对照尚未运行；旧enhanced/enhanced_fixed/shuffled/尾类门控属于不同批次，不能混作本表同协议比较。','![批次图](comparison.png)']
(O/'全部方法成绩明细.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
