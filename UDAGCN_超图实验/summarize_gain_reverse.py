"""Verify reverse-task outcomes and fixed source-prior compensation."""
import json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score,recall_score,accuracy_score,balanced_accuracy_score

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'gain_reverse_results';y=np.load(ROOT/'cache/acm_y.npy')
rows=[];source_hashes=set();parameter_counts=set()
for variant in ['baseline','generator','shuffled']:
    stem=f'dblp_to_acm_if20_seed200_{variant}'
    d=json.loads((OUT/(stem+'.json')).read_text(encoding='utf8'))
    saved=np.load(OUT/(stem+'_predictions.npz'))
    source_hashes.add(d['source_index_sha256']);parameter_counts.add(d['parameter_count'])
    assert hashlib.sha256(saved['source_original_indices'].tobytes()).hexdigest()==d['source_index_sha256']
    assert not d['config']['legacy_mean_penalty'] and d['config']['epochs']==200
    old=json.loads((ROOT/'pilot_results'/(stem.replace('shuffled','generator')+'.json')).read_text(encoding='utf8'))
    assert old['source_index_sha256']==d['source_index_sha256']
    probabilities=saved['target_probabilities'];counts=np.array(d['source_counts'])
    corrected=(np.log(np.clip(probabilities,1e-30,1))-np.log(counts/counts.sum())[None,:]).argmax(1)
    np.savez_compressed(OUT/(stem+'_prior_predictions.npz'),target_predictions=corrected)
    assert abs(f1_score(y,saved['target_predictions'],average='macro')-d['metrics']['macro_f1'])<1e-12
    for name,pred in [('raw',saved['target_predictions']),('source_prior',corrected)]:
        rows.append(dict(variant=variant,mode=name,macro_f1=f1_score(y,pred,average='macro')*100,
                         balanced_accuracy=balanced_accuracy_score(y,pred)*100,
                         accuracy=accuracy_score(y,pred)*100,
                         per_class_recall=(recall_score(y,pred,labels=range(6),average=None,zero_division=0)*100).tolist(),
                         predicted_counts=np.bincount(pred,minlength=6).tolist()))
assert len(source_hashes)==1 and len(parameter_counts)==1
(OUT/'prior_results.json').write_text(json.dumps(dict(source_prior_alpha=1.,target_prior_used=False,
    status='single reverse-task seed, fixed rules, not a broad validation',runs=rows),indent=2),encoding='utf8')
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
labels=['基线','相似群组','打乱群组']
fig,ax=plt.subplots(figsize=(7,4.2))
for i,mode in enumerate(['raw','source_prior']):
    values=[next(r['macro_f1'] for r in rows if r['variant']==v and r['mode']==mode) for v in ['baseline','generator','shuffled']]
    bars=ax.bar(np.arange(3)+(i-.5)*.34,values,.34,label='未补偿' if i==0 else '源先验补偿')
    ax.bar_label(bars,fmt='%.2f',padding=3)
ax.set(title='反向复核：DBLP→ACM，IF20，seed200',xticks=range(3),xticklabels=labels,ylabel='Macro-F1（%）',ylim=(0,100));ax.legend();ax.grid(axis='y',alpha=.15)
fig.text(.5,.01,'固定200轮；补偿强度1；仅一新方向的单种子复核，不能作稳定性结论。',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.05,1,1));fig.savefig(OUT/'reverse_macro.png',dpi=160);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10,4.5))
for ax,key,title in [(axs[0],'per_class_recall','逐类召回（%）'),(axs[1],'predicted_counts','预测类别占比（%）')]:
    a=np.array([r[key] for r in rows],dtype=float)
    if key=='predicted_counts':a=a/len(y)*100
    im=ax.imshow(a,vmin=0,vmax=100,cmap='Blues',aspect='auto')
    for i in range(6):
        for j in range(6):ax.text(j,i,f'{a[i,j]:.1f}',ha='center',va='center',fontsize=7,color='white' if a[i,j]>60 else '#222')
    ax.set(title=title,xticks=range(6),yticks=range(6),yticklabels=[r['variant']+(' 原始' if r['mode']=='raw' else ' 补偿') for r in rows],xlabel='类别编号');ax.tick_params(axis='y',labelsize=8);fig.colorbar(im,ax=ax,fraction=.04)
fig.tight_layout();fig.savefig(OUT/'reverse_classes.png',dpi=160);plt.close(fig)
lines=['# E08补充：反向迁移复核','','固定从正向探索得到的规则，DBLP→ACM、IF20、seed200、200轮，未在此方向重新选择构群规则或补偿强度。', '',
       '|版本|模式|Macro-F1|BAcc|最大预测类占比|','|---|---|---:|---:|---:|']
for r in rows:lines.append(f"|{r['variant']}|{r['mode']}|{r['macro_f1']:.2f}|{r['balanced_accuracy']:.2f}|{max(r['predicted_counts'])/len(y)*100:.2f}|")
lines+=['','![总体](reverse_macro.png)','','![逐类及分布](reverse_classes.png)','','只用源域类别比例进行固定强度1的推理补偿，目标类别值仅用于评价。当前只有一个种子，不能用来声称反向或跨数据集稳定有效。', '']
(OUT/'反向复核.md').write_text('\n'.join(lines),encoding='utf8')
print('\n'.join(lines[:11]))
