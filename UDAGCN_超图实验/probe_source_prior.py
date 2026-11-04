"""Exploratory fixed source-prior correction, no target-prior oracle/search.

At inference: log(p_model)-log(n_source/sum(n_source)). This assumes a uniform
desired class prior; not guaranteed for target. Alpha fixed at 1, never selected
with target labels. Conventional compensation control, not a novel method.
"""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score,recall_score

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'gain_audit_results'
y=np.load(ROOT/'cache/dblp_y.npy')
rows=[]
for setting in ['baseline','generator','null','adjacency','shuffled','tail025','tail050']:
    for seed in [200,201,202]:
        stem=f'acm_to_dblp_if10_seed{seed}_{setting}'
        result=json.loads((OUT/(stem+'.json')).read_text(encoding='utf8'))
        saved=np.load(OUT/(stem+'_predictions.npz'))
        counts=np.array(result['source_counts'],dtype=float)
        # Only source counts determine the correction. Target labels below are evaluation only.
        scores=np.log(np.clip(saved['target_probabilities'],1e-30,1))-np.log(counts/counts.sum())[None,:]
        pred=scores.argmax(1)
        old=result['metrics']['macro_f1']*100
        new=f1_score(y,pred,average='macro')*100
        rows.append(dict(setting=setting,seed=seed,original_macro_f1=old,corrected_macro_f1=new,delta_pp=new-old,
                         per_class_recall=(recall_score(y,pred,labels=range(6),average=None,zero_division=0)*100).tolist(),
                         predicted_counts=np.bincount(pred,minlength=6).tolist()))
        np.savez_compressed(OUT/(stem+'_prior_predictions.npz'),target_predictions=pred)
(OUT/'source_prior_probe.json').write_text(json.dumps(dict(alpha=1.,target_prior_used=False,
    rule='log(model_probability)-log(source_class_frequency); uniform desired prior assumption',
    status='exploratory conventional compensation, not a new method; target labels evaluation only',runs=rows),indent=2),encoding='utf8')
with (OUT/'source_prior_summary.csv').open('w',newline='',encoding='utf-8-sig') as stream:
    writer=csv.DictWriter(stream,fieldnames=['setting','seed','original_macro_f1','corrected_macro_f1','delta_pp']);writer.writeheader()
    writer.writerows({k:r[k] for k in writer.fieldnames} for r in rows)
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
settings=['baseline','generator','shuffled','tail025','tail050']
labels=['基线','相似群组','打乱群组','尾类0.25','尾类0.50']
fig,axs=plt.subplots(1,2,figsize=(11,4.5))
for i,setting in enumerate(settings):
    selected=[r for r in rows if r['setting']==setting]
    a=np.array([r['original_macro_f1'] for r in selected]);b=np.array([r['corrected_macro_f1'] for r in selected])
    axs[0].bar(i-.18,a.mean(),.36,color='#999',label='未补偿' if i==0 else None)
    axs[0].bar(i+.18,b.mean(),.36,color='#268b9b',label='源先验补偿' if i==0 else None)
    for seed,color in zip([200,201,202],['#268b9b','#cf663b','#6655a2']):
        r=next(r for r in selected if r['seed']==seed)
        axs[1].scatter(i+(seed-201)*.1,r['delta_pp'],color=color,label=f'seed{seed}' if i==0 else None)
for ax in axs:ax.set_xticks(range(len(settings)),labels);ax.grid(axis='y',alpha=.15)
axs[0].set(title='均值对照',ylabel='Macro-F1（%）',ylim=(0,100));axs[0].legend()
axs[1].set(title='逐种子配对变化',ylabel='Macro-F1差（百分点）');axs[1].axhline(0,color='#333',linewidth=.8);axs[1].legend()
fig.suptitle('低成本参照：仅用源域比例的先验补偿（固定强度1）')
fig.tight_layout(rect=(0,0,1,.92));fig.savefig(OUT/'source_prior_probe.png',dpi=160);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11,10))
for ax,key,title in [(axs[0],'per_class_recall','补偿后逐类召回（%）'),(axs[1],'predicted_counts','补偿后预测类别占比（%）')]:
    values=np.array([r[key] for r in rows],dtype=float)
    if key=='predicted_counts':values=values/len(y)*100
    im=ax.imshow(values,vmin=0,vmax=100,cmap='Blues',aspect='auto')
    for i in range(len(rows)):
        for j in range(6):ax.text(j,i,f'{values[i,j]:.1f}',ha='center',va='center',fontsize=6,color='white' if values[i,j]>60 else '#222')
    ax.set(title=title,xticks=range(6),xlabel='类别编号',yticks=range(len(rows)),yticklabels=[r['setting']+' '+str(r['seed']) for r in rows])
    ax.tick_params(axis='y',labelsize=7);fig.colorbar(im,ax=ax,fraction=.035)
fig.suptitle('源先验补偿诊断：同时检查逐类效果与类别塌缩')
fig.tight_layout(rect=(0,0,1,.95));fig.savefig(OUT/'prior_class_distribution.png',dpi=160);plt.close(fig)
for setting in settings:
    selected=[r for r in rows if r['setting']==setting]
    print(setting,'before',np.mean([r['original_macro_f1'] for r in selected]),'after',np.mean([r['corrected_macro_f1'] for r in selected]),'delta',np.mean([r['delta_pp'] for r in selected]))
