from pathlib import Path
import json
import numpy as np,pandas as pd,torch
from sklearn.metrics import precision_recall_fscore_support,f1_score,accuracy_score
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent;P=ROOT.parent;E41=next(P.glob('E41_*'));E40=next(P.glob('E40_*'))
rows=[];classes=[]
def add(batch,task,seed,variant,path,methods):
 d=np.load(path);y=d['target_y'];k=d['global_logits'].shape[1]
 for m in methods:
  z=d[m].astype('float64');p=torch.softmax(torch.from_numpy(z),1).numpy();pred=p.argmax(1);cm=np.bincount(y*k+pred,minlength=k*k).reshape(k,k);pr,re,f1,_=precision_recall_fscore_support(y,pred,labels=np.arange(k),zero_division=0);assert abs(f1.mean()-f1_score(y,pred,average='macro',zero_division=0))<1e-12 and abs(cm.trace()/len(y)-accuracy_score(y,pred))<1e-12;rows.append(dict(batch=batch,task=task,seed=seed,variant=variant,method=m,accuracy=cm.trace()/len(y),macro=f1.mean(),max_prediction=cm.sum(0).max()/len(y)))
  for c in range(k):classes.append(dict(batch=batch,task=task,seed=seed,variant=variant,method=m,c=c,precision=pr[c],recall=re[c],f1=f1[c],support=cm.sum(1)[c],predicted=cm.sum(0)[c]))
for task in ['twitch_es_to_twitch_de','airport_usa_to_airport_europe']:
 for s in range(3):
  add('E41',task,s,'continue_baseline',E41/task/f'continue_baseline_seed{s}'/'outputs.npz',['global_logits','binary','top5'])
  add('E41',task,s,'joint_residual',E41/task/f'joint_residual_seed{s}'/'outputs.npz',['global_logits','binary','top5','residual'])
for s in range(3):
 for v in ['joint_binary','joint_top5']:add('E42','airport_usa_to_airport_europe',s,v,ROOT/'airport_usa_to_airport_europe'/f'{v}_seed{s}'/'outputs.npz',['global_logits','binary','top5'])
df=pd.DataFrame(rows);pc=pd.DataFrame(classes);df.to_csv(ROOT/'metrics_seedwise.csv',index=False);pc.to_csv(ROOT/'classes_seedwise.csv',index=False)
agg=df.groupby(['batch','task','variant','method'],as_index=False).agg(accuracy_mean=('accuracy','mean'),accuracy_std=('accuracy','std'),macro_mean=('macro','mean'),macro_std=('macro','std'),max_prediction_mean=('max_prediction','mean'));agg.to_csv(ROOT/'metrics_three_seed.csv',index=False)
# Primary paired effects.
effects=[]
for s in range(3):
 def val(batch,variant,method):return df[(df.batch==batch)&(df.task=='airport_usa_to_airport_europe')&(df.seed==s)&(df.variant==variant)&(df.method==method)].iloc[0].macro
 effects.append(dict(seed=s,joint_residual_vs_continue_global_pp=100*(val('E41','joint_residual','residual')-val('E41','continue_baseline','global_logits')),joint_residual_vs_own_binary_pp=100*(val('E41','joint_residual','residual')-val('E41','joint_residual','binary')),joint_top5_vs_joint_binary_primary_pp=100*(val('E42','joint_top5','top5')-val('E42','joint_binary','binary')),joint_top5_vs_own_binary_pp=100*(val('E42','joint_top5','top5')-val('E42','joint_top5','binary'))))
pd.DataFrame(effects).to_csv(ROOT/'paired_effects.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(15,5),layout='constrained')
for ax,task in zip(axes,['twitch_es_to_twitch_de','airport_usa_to_airport_europe']):
 q=agg[agg.task==task].copy();q['condition']=q.variant+' / '+q.method;ax.bar(q.condition,100*q.macro_mean,yerr=100*q.macro_std,capsize=3);ax.tick_params(axis='x',rotation=55);ax.set_title(task);ax.set_ylabel('Macro-F1 mean ± SD %')
fig.savefig(ROOT/'joint_training_comparison.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
for ax,task in zip(axes,['twitch_es_to_twitch_de','airport_usa_to_airport_europe']):
 q=pc[(pc.task==task)&(((pc.variant=='continue_baseline')&(pc.method=='global_logits'))|((pc.variant=='joint_residual')&(pc.method=='residual'))|((pc.variant=='joint_binary')&(pc.method=='binary'))|((pc.variant=='joint_top5')&(pc.method=='top5')))].groupby(['variant','method','c'],as_index=False).recall.mean();labels=sorted(q.c.unique());x=np.arange(len(labels));conds=list(q[['variant','method']].drop_duplicates().itertuples(index=False,name=None));w=.8/max(1,len(conds))
 for j,(v,m) in enumerate(conds):r=q[(q.variant==v)&(q.method==m)].set_index('c').reindex(labels);ax.bar(x+(j-(len(conds)-1)/2)*w,r.recall,w,label=v+'/'+m)
 ax.set_xticks(x,labels);ax.set_ylim(0,1.05);ax.set_title(task+' class recall');ax.legend(fontsize=7)
fig.savefig(ROOT/'class_recall.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(13,4),layout='constrained')
for ax,task in zip(axes,['twitch_es_to_twitch_de','airport_usa_to_airport_europe']):
 for s in range(3):
  for v,style in [('continue_baseline','--'),('joint_residual','-')]:h=json.loads((E41/task/f'{v}_seed{s}'/'history.json').read_text());ax.plot([x['epoch'] for x in h],[x['loss'] for x in h],style,label=f'{v} s{s}')
 ax.set_title(task+' training loss');ax.set_xlabel('continued epoch');ax.legend(fontsize=7)
fig.savefig(ROOT/'training_curves.png',dpi=160);plt.close(fig)
verification=dict(evaluation_paths=len(df),per_class_rows=len(pc),probability_and_sklearn_checks=True,fixed_epoch=50,target_labels_usage='final evaluation only');(ROOT/'verification.json').write_text(json.dumps(verification,indent=2))
def fmt(r):return f"{100*r.macro_mean:.2f} ± {100*r.macro_std:.2f}"
lines=['# E41/E42 联合训练与归因结果','固定50轮末轮，目标标签仅最终评价。','## 三种子Macro-F1（%）','|任务|训练变体|评价路径|结果|','|---|---|---|---:|']
for r in agg.itertuples():lines.append(f'|{r.task}|{r.variant}|{r.method}|{fmt(r)}|')
lines+=['## Airport核心配对差值（百分点）','|seed|E41残差 vs 普通续训全局|E41残差 vs 自身二元边|E42 Top5训练主路径 vs 二元训练主路径|E42 Top5 vs 自身二元边|','|---:|---:|---:|---:|---:|']
for r in effects:lines.append(f"|{r['seed']}|{r['joint_residual_vs_continue_global_pp']:+.2f}|{r['joint_residual_vs_own_binary_pp']:+.2f}|{r['joint_top5_vs_joint_binary_primary_pp']:+.2f}|{r['joint_top5_vs_own_binary_pp']:+.2f}|")
(ROOT/'实验结果.md').write_text('\n'.join(lines),encoding='utf-8');print(agg.to_string(index=False));print(pd.DataFrame(effects).to_string(index=False))
