"""Independent replay and multi-task summary for E40 residual aggregation."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.metrics import accuracy_score,f1_score,precision_recall_fscore_support

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import run as study

RUNS=[('twitch_es_to_twitch_de',0),('twitch_es_to_twitch_de',1),('twitch_es_to_twitch_de',2),('airport_usa_to_airport_europe',0),('airport_usa_to_airport_europe',1),('airport_usa_to_airport_europe',2),('twitch_engb_to_twitch_de',0),('airport_europe_to_airport_usa',0)]
METHODS=['baseline','binary','top5','node_gate','shuffle_gate','uniform_gate','scalar_gate']
rows=[];classes=[];checks=[];audits=[]


def metric(y,z,k):
    assert z.shape==(len(y),k) and np.isfinite(z).all();p=torch.softmax(torch.from_numpy(z.astype('float64')),1).numpy();assert np.allclose(p.sum(1),1)
    pred=p.argmax(1);cm=np.bincount(y*k+pred,minlength=k*k).reshape(k,k);precision,recall,f1,_=precision_recall_fscore_support(y,pred,labels=np.arange(k),zero_division=0);assert abs(f1.mean()-f1_score(y,pred,average='macro',zero_division=0))<1e-12 and abs(cm.trace()/len(y)-accuracy_score(y,pred))<1e-12
    return cm,precision,recall,f1


for task,seed in RUNS:
    dest=ROOT/task/f'seed{seed}';data=np.load(dest/'predictions.npz');audit=json.loads((dest/'audit.json').read_text(encoding='utf-8'));audits.append(audit)
    p,s,t,g,enc,clf,initial=study.load(task,seed);assert initial==audit['initial_hash'] and audit['run_sha256']==study.sha(study.__file__)
    sb=study.rp.base.m.core.sparse_tensor(sp.load_npz(dest/'source_binary_B.npz'));sh=study.rp.base.m.core.sparse_tensor(sp.load_npz(dest/'source_top5_B.npz'));tb=study.rp.base.m.core.sparse_tensor(sp.load_npz(dest/'target_binary_B.npz'));th=study.rp.base.m.core.sparse_tensor(sp.load_npz(dest/'target_top5_B.npz'))
    with torch.no_grad():sbz=study.representation(enc,sb,'source');shz=study.representation(enc,sh,'source');tbz=study.representation(enc,tb,'target');thz=study.representation(enc,th,'target');glob=clf(enc(g['target_x'],g['target_edges'],'target',False,'cpu')).numpy()
    sf,_,_=study.node_features(sbz,shz,clf,s['edges']);tf,tbl,thl=study.node_features(tbz,thz,clf,t['edges']);ck=torch.load(dest/'gates.pt',weights_only=False);sf=(sf-ck['mean'])/ck['std'];tf=(tf-ck['mean'])/ck['std'];gate=study.NodeGate(sf.shape[1]);gate.load_state_dict(ck['gate']);gate.eval()
    with torch.no_grad():tg=gate(tf);scalar=torch.sigmoid(ck['scalar']);node=clf(tbz+tg[:,None]*(thz-tbz)).numpy();scalar_z=clf(tbz+scalar*(thz-tbz)).numpy();uniform=clf(tbz+tg.mean()*(thz-tbz)).numpy();shuffle=torch.from_numpy(data['shuffle_values']);shuffled=clf(tbz+shuffle[:,None]*(thz-tbz)).numpy()
    exact=dict(global_logits=bool(np.array_equal(glob,data['global_logits'])),binary=bool(np.array_equal(tbl.numpy(),data['binary'])),top5=bool(np.array_equal(thl.numpy(),data['top5'])),node_gate=bool(np.array_equal(node,data['node_gate'])),scalar_gate=bool(np.array_equal(scalar_z,data['scalar_gate'])),uniform_gate=bool(np.array_equal(uniform,data['uniform_gate'])),shuffle_gate=bool(np.array_equal(shuffled,data['shuffle_gate'])),target_gate=bool(np.array_equal(tg.numpy(),data['target_gate'])));assert all(exact.values());checks.append(dict(task=task,seed=seed,**exact))
    y=data['target_y'];k=data['global_logits'].shape[1];source_counts=data['source_counts']
    for method in METHODS:
        alphas=[0.] if method=='baseline' else [.1,.25]
        for alpha in alphas:
            z=data['global_logits'].astype('float64');z=z if not alpha else (1-alpha)*z+alpha*data[method].astype('float64');cm,precision,recall,f1=metric(y,z,k);rows.append(dict(task=task,seed=seed,method=method,alpha=alpha,accuracy=cm.trace()/cm.sum(),macro=f1.mean(),target_tail_recall=recall[cm.sum(1)<len(y)/k].mean(),max_prediction=cm.sum(0).max()/len(y)))
            for c in range(k):classes.append(dict(task=task,seed=seed,method=method,alpha=alpha,c=c,precision=precision[c],recall=recall[c],f1=f1[c],support=cm.sum(1)[c],predicted=cm.sum(0)[c],source_count=source_counts[c],target_tail=bool(cm.sum(1)[c]<len(y)/k)))

df=pd.DataFrame(rows);pc=pd.DataFrame(classes);assert len(df)==104 and len(checks)==8
df.to_csv(ROOT/'metrics_seedwise.csv',index=False);pc.to_csv(ROOT/'classes_seedwise.csv',index=False)
agg=df.groupby(['task','method','alpha'],as_index=False).agg(n=('seed','count'),accuracy_mean=('accuracy','mean'),accuracy_std=('accuracy','std'),macro_mean=('macro','mean'),macro_std=('macro','std'),tail_mean=('target_tail_recall','mean'),tail_std=('target_tail_recall','std'),max_prediction_mean=('max_prediction','mean'));agg.to_csv(ROOT/'metrics_by_task.csv',index=False)
effects=[]
for task,seed in RUNS:
    base=df[(df.task==task)&(df.seed==seed)&(df.method=='baseline')].iloc[0]
    for alpha in [.1,.25]:
        refs={m:df[(df.task==task)&(df.seed==seed)&(df.method==m)&(df.alpha==alpha)].iloc[0] for m in ['binary','top5','shuffle_gate','uniform_gate','scalar_gate']}
        for method in METHODS[1:]:
            row=df[(df.task==task)&(df.seed==seed)&(df.method==method)&(df.alpha==alpha)].iloc[0];effects.append(dict(task=task,seed=seed,method=method,alpha=alpha,vs_no_structure_pp=100*(row.macro-base.macro),vs_binary_pp=100*(row.macro-refs['binary'].macro),vs_top5_pp=100*(row.macro-refs['top5'].macro),vs_shuffle_pp=100*(row.macro-refs['shuffle_gate'].macro),vs_uniform_pp=100*(row.macro-refs['uniform_gate'].macro),vs_scalar_pp=100*(row.macro-refs['scalar_gate'].macro)))
ef=pd.DataFrame(effects);ef.to_csv(ROOT/'paired_effects.csv',index=False)
ad=pd.DataFrame([dict(task=a['task'],seed=a['seed'],source=a['source'],target=a['target'],target_gate_mean=a['target_gate_mean'],target_gate_std=a['target_gate_std'],scalar_gate=a['scalar_gate'],node_final_cal=a['history'][-1]['node_cal_accuracy'],scalar_final_cal=a['history'][-1]['scalar_cal_accuracy']) for a in audits]);ad.to_csv(ROOT/'gate_audit.csv',index=False)

order=METHODS
fig,axes=plt.subplots(2,2,figsize=(15,10),layout='constrained')
for ax,task in zip(axes.flat,[x for x,_ in RUNS if x not in []]):
    pass
unique_tasks=list(dict.fromkeys(t for t,_ in RUNS))
for ax,task in zip(axes.flat,unique_tasks):
    part=agg[(agg.task==task)&((agg.alpha==.25)|(agg.method=='baseline'))].copy();part['method']=pd.Categorical(part.method,order);part=part.sort_values('method');err=100*part.macro_std.fillna(0);ax.bar(part.method.astype(str),100*part.macro_mean,yerr=err,capsize=3);ax.tick_params(axis='x',rotation=35);ax.set_title(task);ax.set_ylabel('Macro-F1 %')
fig.savefig(ROOT/'comparison_by_task.png',dpi=160);plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
for ax,task in zip(axes,['twitch_es_to_twitch_de','airport_usa_to_airport_europe']):
    part=agg[(agg.task==task)&((agg.alpha==.25)|(agg.method=='baseline'))].copy();part['method']=pd.Categorical(part.method,order);part=part.sort_values('method');ax.bar(part.method.astype(str),100*part.macro_mean,yerr=100*part.macro_std.fillna(0),capsize=4);ax.tick_params(axis='x',rotation=35);ax.set_title(task+' (3 seeds)');ax.set_ylabel('Macro-F1 mean ± sample SD %')
fig.savefig(ROOT/'three_seed_comparison.png',dpi=160);plt.close(fig)

fig,axes=plt.subplots(2,2,figsize=(15,9),layout='constrained')
for ax,task in zip(axes.flat,unique_tasks):
    part=pc[(pc.task==task)&(((pc.method=='baseline')&(pc.alpha==0))|((pc.method.isin(['binary','top5','node_gate']))&(pc.alpha==.25)))].groupby(['method','alpha','c'],as_index=False).recall.mean();labels=sorted(part.c.unique());x=np.arange(len(labels));width=.2
    for j,(m,a) in enumerate([('baseline',0),('binary',.25),('top5',.25),('node_gate',.25)]):
        q=part[(part.method==m)&(part.alpha==a)].set_index('c').reindex(labels);ax.bar(x+(j-1.5)*width,q.recall,width,label=m)
    ax.set_xticks(x,labels);ax.set_ylim(0,1.05);ax.set_title(task+' class recall');ax.legend(fontsize=8)
fig.savefig(ROOT/'class_recall.png',dpi=160);plt.close(fig)

fig,ax=plt.subplots(figsize=(12,5),layout='constrained')
for task,seed in RUNS:
    data=np.load(ROOT/task/f'seed{seed}'/'predictions.npz');ax.hist(data['target_gate'],bins=30,histtype='step',density=True,label=f'{task} s{seed}')
ax.set_xlabel('node residual gate');ax.set_title('target gate distributions');ax.legend(fontsize=7);fig.savefig(ROOT/'gate_distribution.png',dpi=160);plt.close(fig)

verification=dict(runs=[dict(task=t,seed=s) for t,s in RUNS],evaluation_paths=len(df),per_class_rows=len(pc),probability_and_sklearn_checks=True,exact_replay=checks,run_sha256=study.sha(study.__file__));(ROOT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')

def pct(m,s):return f'{100*m:.2f} ± {100*s:.2f}' if not np.isnan(s) else f'{100*m:.2f}'
lines=['# E40 多数据残差聚合结果','固定8个骨干运行；目标标签只用于最终评价。三种子方向报告均值±样本标准差，反向方向为seed0单次结果。','## 权重0.25目标Macro-F1（%）','|方向|无结构|仅原始边|固定Top5|节点残差门控|打乱节点门控|均匀门控|源全局标量|','|---|---:|---:|---:|---:|---:|---:|---:|']
for task in unique_tasks:
    q=agg[agg.task==task];get=lambda m,a:q[(q.method==m)&(q.alpha==a)].iloc[0];vals=[get('baseline',0)]+[get(m,.25) for m in ['binary','top5','node_gate','shuffle_gate','uniform_gate','scalar_gate']];lines.append('|'+task+'|'+'|'.join(pct(v.macro_mean,v.macro_std) for v in vals)+'|')
lines.extend(['## 节点门控相对对照（百分点）','|方向|权重|相对仅原始边|相对Top5|相对打乱|相对均匀|相对全局标量|','|---|---:|---:|---:|---:|---:|---:|'])
for task in unique_tasks:
    for alpha in [.1,.25]:
        q=ef[(ef.task==task)&(ef.method=='node_gate')&(ef.alpha==alpha)];lines.append(f'|{task}|{alpha:g}|{q.vs_binary_pp.mean():+.3f}|{q.vs_top5_pp.mean():+.3f}|{q.vs_shuffle_pp.mean():+.3f}|{q.vs_uniform_pp.mean():+.3f}|{q.vs_scalar_pp.mean():+.3f}|')
lines.extend(['## 说明','只有节点门控同时超过仅原始边、打乱门控和源全局标量，才能归因于节点级残差学习。反向方向只有seed0，不与三种子稳定性等价。详细解释见实验分析.md。'])
(ROOT/'实验结果.md').write_text('\n'.join(lines),encoding='utf-8');print(agg.to_string(index=False));print(ef[ef.method=='node_gate'].to_string(index=False));print(ad.to_string(index=False))
