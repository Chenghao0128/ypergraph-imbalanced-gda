from pathlib import Path
import json,csv,hashlib,itertools
import numpy as np,scipy.sparse as sp
from sklearn.metrics import accuracy_score,f1_score,recall_score,precision_recall_fscore_support
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;O=R/'summary';O.mkdir(exist_ok=True)
D=R.parent/'跨图类型验证';plan=json.loads((R/'protocol.json').read_text(encoding='utf8'))
V=plan['variants'];PAIRS=plan['pairs'];rows=[];classes=[];files=[];lookup={};matched={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def truth(name):return np.load(D/('prepared_aligned' if name.startswith('webkb_') else 'prepared')/f'{name}_y.npy')
def savecsv(name,data):
 with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
for s,t in PAIRS:
 for seed in plan['seeds']:
  for loss in plan['losses']:
   for v in V:
    p=R/f'results_seed{seed}'/f'{s}_to_{t}_{loss}_{v}.json';d=json.loads(p.read_text(encoding='utf8'));z=np.load(p.with_name(p.stem+'_predictions.npz'))
    assert d['epochs']==200 and d['history'][-1]['epoch']==200
    assert d['training_code_sha256']==sha(R/'train.py') and d['protocol_sha256']==sha(R/'protocol.json')
    idx=z['source_original_indices'];sy=truth(s)[idx];y=truth(t);c=len(d['source_counts']);tail=d['tail_classes_from_source']
    assert sha(R.parent/'UDAGCN_超图实验/run_experiment.py')==d['core_sha256']
    assert hashlib.sha256(idx.tobytes()).hexdigest()==d['source_index_sha256']
    matched.setdefault((s,t,seed),set()).add((d['source_index_sha256'],d['initial_parameter_sha256']))
    for path,m in d['all_metrics'].items():
     labels=sy if path.startswith('source') else y;pred=z[path+'_predictions'];prob=z[path+'_probabilities']
     assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1,atol=1e-6) and np.array_equal(pred,prob.argmax(1))
     assert abs(f1_score(labels,pred,labels=range(c),average='macro',zero_division=0)-m['macro_f1'])<1e-12
     assert abs(accuracy_score(labels,pred)-m['accuracy'])<1e-12
     rec=recall_score(labels,pred,labels=range(c),average=None,zero_division=0)
     assert np.allclose(rec,m['per_class_recall']) and abs(rec[tail].mean()-m['source_tail_recall'])<1e-12
    assert p.with_suffix('.png').exists() and p.with_name(p.stem+'_target_h.png').exists()
    m=d['metrics'];row=dict(source=s,target=t,seed=seed,loss=loss,variant=v,accuracy=m['accuracy']*100,f1=m['macro_f1']*100,tail_recall=m['source_tail_recall']*100,max_prediction_share=max(m['predicted_counts'])/len(y)*100,source_fit=d['all_metrics']['source_train']['macro_f1']*100)
    rows.append(row);lookup[s,t,seed,loss,v]=row
    pr,re,ff,su=precision_recall_fscore_support(y,z['target_predictions'],labels=range(c),zero_division=0)
    for i in range(c):classes.append(dict(source=s,target=t,seed=seed,loss=loss,variant=v,class_id=i,precision=pr[i],recall=re[i],f1=ff[i],support=int(su[i]),source_tail=i in tail,predicted_count=m['predicted_counts'][i]))
    files.append(dict(path=str(p.relative_to(R)),sha256=sha(p)))
assert len(rows)==432 and all(len(v)==1 for v in matched.values())
savecsv('metrics.csv',rows);savecsv('per_class.csv',classes)
(O/'verification.json').write_text(json.dumps(dict(trainings=432,paths_verified=sum(len(json.loads((R/f['path']).read_text(encoding='utf8'))['all_metrics']) for f in files),matching_indices_and_initial_weights=True,files=files),indent=2),encoding='utf8')
summary=[];paired=[]
for s,t in PAIRS:
 for loss in plan['losses']:
  for v in V:
   rr=[lookup[s,t,seed,loss,v] for seed in plan['seeds']];out=dict(source=s,target=t,loss=loss,variant=v)
   for m in ['f1','accuracy','tail_recall']:
    a=np.array([d[m] for d in rr]);out[m+'_mean']=a.mean();out[m+'_sd']=a.std(ddof=1)
   summary.append(out)
   for seed in plan['seeds']:
    a=lookup[s,t,seed,loss,v];b=lookup[s,t,seed,loss,'null'];c=lookup[s,t,seed,loss,'source_static']
    paired.append(dict(source=s,target=t,loss=loss,seed=seed,variant=v,vs_eta0_f1=a['f1']-b['f1'],vs_top5_f1=a['f1']-c['f1'],vs_top5_tail=a['tail_recall']-c['tail_recall']))
savecsv('mean_sd.csv',summary);savecsv('paired_effects.csv',paired)
labels={'baseline':'UDAGCN-style baseline','null':'eta=0 control','source_static':'Top5','source_mutual':'Mutual Top5','source_coherent':'Pairwise cosine>=0.5','source_weighted':'Similarity weighted'}
for family in ['airport','webkb']:
 pairs=[(s,t) for s,t in PAIRS if s.startswith(family)];fig,axs=plt.subplots(6,2,figsize=(16,22))
 for i,(s,t) in enumerate(pairs):
  for j,loss in enumerate(['source','full']):
   ax=axs[i,j]
   for k,v in enumerate(V):
    a=np.array([lookup[s,t,seed,loss,v]['f1'] for seed in plan['seeds']]);ax.bar(k,a.mean(),yerr=a.std(ddof=1),capsize=3);ax.scatter([k]*3,a,s=10,color='black')
   ax.set(title=s+' -> '+t+' / '+loss,ylabel='Target Macro-F1 (%)',xticks=range(6),xticklabels=[labels[v] for v in V],ylim=(0,100));ax.tick_params(axis='x',rotation=20,labelsize=8)
 fig.tight_layout();fig.savefig(O/(family+'_comparison.png'),dpi=130);plt.close(fig)
lines=['# E16 全部方法成绩','','432次固定200轮训练，三种子均值±样本标准差。source=只用源分类损失；full=加域对抗及目标熵。我们使用现代UDAGCN风格实现，不是作者官方模型严格复现。','','|方向|损失|方法|Macro-F1|Accuracy|源尾类召回|','|---|---|---|---:|---:|---:|']
for r in summary:lines.append('|'+r['source']+'→'+r['target']+'|'+r['loss']+'|'+labels[r['variant']]+'|'+'|'.join(f"{r[m+'_mean']:.2f}±{r[m+'_sd']:.2f}" for m in ['f1','accuracy','tail_recall'])+'|')
lines+=['','![Airport](airport_comparison.png)','','![WebKB](webkb_comparison.png)','','逐种子数字见metrics.csv，逐类精确率/召回/F1及预测数见per_class.csv，配对差值见paired_effects.csv。','论文报告UDAGCN及RSGDA的Accuracy另见../论文原文参考.md；本批有额外IF采样及标签/特征处理差异，不作同协议排名。']
(O/'全部成绩.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('VERIFIED',len(rows),'training results')
for family in ['airport','webkb']:
 for loss in ['source','full']:
  for v in V:
   rr=[r for r in rows if r['source'].startswith(family) and r['loss']==loss and r['variant']==v]
   pp=[r for r in paired if r['source'].startswith(family) and r['loss']==loss and r['variant']==v]
   print(family,loss,v,'f1',round(np.mean([r['f1'] for r in rr]),2),'tail',round(np.mean([r['tail_recall'] for r in rr]),2),'vsTop5',round(np.mean([r['vs_top5_f1'] for r in pp]),2),'wins',sum(r['vs_top5_f1']>1e-9 for r in pp))
