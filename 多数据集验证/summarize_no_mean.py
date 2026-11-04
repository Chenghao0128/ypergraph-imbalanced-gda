"""Verify four final runs and generate paired before/after charts."""
import csv
import json
import hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_multidataset import ROOT,load_prepared,exp

plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']
plt.rcParams['axes.unicode_minus']=False
out=ROOT/'no_mean_v1_results'
pairs=[('acm','citation'),('dblp','acm')]
rows=[];data={}
for source,target in pairs:
    labels=load_prepared(target)[2]
    for variant in ['baseline','generator']:
        stem=f'{source}_to_{target}_if20_seed200_{variant}'
        old=json.loads((ROOT/'pilot20_results'/(stem+'.json')).read_text(encoding='utf8'))
        new=json.loads((out/(stem+'.json')).read_text(encoding='utf8'))
        saved=np.load(out/(stem+'_predictions.npz'))
        assert new['source_index_sha256']==old['source_index_sha256']==hashlib.sha256(saved['source_original_indices'].tobytes()).hexdigest()
        assert not new['config']['legacy_mean_penalty'] and new['config']['epochs']==200
        assert new['parameter_count']==old['parameter_count']
        assert (out/(stem+'.png')).exists()
        computed=exp.metrics(saved['target_predictions'],labels,5,np.array(new['tail_classes_from_source']))
        for key in ['macro_f1','balanced_accuracy','accuracy','source_tail_recall']:
            assert abs(computed[key]-new['metrics'][key])<1e-12
        assert computed['predicted_counts']==new['metrics']['predicted_counts']
        if variant=='baseline':
            prior=ROOT/'baseline_diagnosis'/f'{source}_to_{target}_if20_seed200_no_mean_full_predictions.npz'
            assert np.array_equal(np.load(prior)['epoch_200'],saved['target_predictions'])
        data[source,target,variant]=old,new
        rows.append(dict(direction=source+'->'+target,variant=variant,old_macro_f1=old['metrics']['macro_f1']*100,
                         new_macro_f1=new['metrics']['macro_f1']*100,
                         delta_pp=(new['metrics']['macro_f1']-old['metrics']['macro_f1'])*100,
                         new_bacc=new['metrics']['balanced_accuracy']*100,
                         new_tail_recall=new['metrics']['source_tail_recall']*100,
                         new_max_prediction_share=max(computed['predicted_counts'])/len(labels)*100))
with (out/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
fig,axs=plt.subplots(1,2,figsize=(10,4.5),sharey=True)
for ax,(source,target) in zip(axs,pairs):
    values=[];names=[]
    for variant,cn in [('baseline','基线'),('generator','超图生成器')]:
        old,new=data[source,target,variant]
        values.extend([old['metrics']['macro_f1']*100,new['metrics']['macro_f1']*100]);names.extend([cn+'\n保留均值项',cn+'\n移除均值项'])
    bars=ax.bar(np.arange(4),values,color=['#aaa','#268b9b','#aaa','#cf663b'])
    ax.bar_label(bars,fmt='%.2f',padding=3);ax.set_xticks(np.arange(4),names,fontsize=9)
    ax.set_title(source.upper()+' → '+target.upper());ax.set_ylim(0,60);ax.grid(axis='y',alpha=.15)
axs[0].set_ylabel('目标 Macro-F1（%）')
fig.suptitle('只移除均值惩罚：完整GDA与源域超图对照')
fig.text(.5,.01,'ASN单标签子集；IF20；seed200；固定200轮；单次探索性对照，尚未修复全部适应问题。',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.05,1,.94));fig.savefig(out/'comparison.png',dpi=170);fig.savefig(out/'comparison.svg');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10,4))
for ax,(source,target) in zip(axs,pairs):
    matrix=[]
    for variant in ['baseline','generator']:
        old,new=data[source,target,variant]
        matrix.extend([old['metrics']['per_class_recall'],new['metrics']['per_class_recall']])
    matrix=np.array(matrix)*100
    im=ax.imshow(matrix,vmin=0,vmax=100,cmap='Blues',aspect='auto')
    for i in range(4):
        for j in range(5):ax.text(j,i,f'{matrix[i,j]:.1f}',ha='center',va='center',fontsize=8,color='white' if matrix[i,j]>60 else '#222')
    ax.set(title=source.upper()+' → '+target.upper(),xticks=range(5),xlabel='类别编号',yticks=range(4),yticklabels=['旧基线','去均值基线','旧生成器','去均值生成器'])
    fig.colorbar(im,ax=ax,fraction=.04,label='目标召回（%）')
fig.suptitle('逐类召回：整体增益是否覆盖少数类？');fig.tight_layout(rect=(0,0,1,.93));fig.savefig(out/'class_recall.png',dpi=170);plt.close(fig)
lines=['# E07：正式训练移除均值项', '', '2026-11-04。只移除均值项，不增加权重衰减、不归一化特征、不改变对抗与熵系数。四次均固定IF20、seed200、200轮末轮。', '',
       '|方向|版本|旧Macro-F1|去均值Macro-F1|变化（百分点）|去均值BAcc|去均值源尾类召回|最大预测类占比|',
       '|---|---|---:|---:|---:|---:|---:|---:|']
for r in rows:
    lines.append(f"|{r['direction']}|{r['variant']}|{r['old_macro_f1']:.2f}|{r['new_macro_f1']:.2f}|{r['delta_pp']:+.2f}|{r['new_bacc']:.2f}|{r['new_tail_recall']:.2f}|{r['new_max_prediction_share']:.2f}|")
lines+=['','![整体对照](comparison.png)','','![逐类召回](class_recall.png)','','每次运行另有同名PNG，包含混淆矩阵、逐类召回、真实与预测分布及训练损失。', '',
        '验证：同方向源索引、参数量与旧实验一致；新基线预测与前次诊断no_mean_full逐节点完全一致；四次最终指标均独立复算。', '',
        '结论边界：这是单种子两个方向；移除错误项不意味着完整GDA稳定。若最大预测类占比仍接近100%，任何超图差值都应结合类别塌缩解读。尚无跨方向、多种子的稳定方法结论。', '']
(out/'结果与图表.md').write_text('\n'.join(lines),encoding='utf8')
print('\n'.join(lines[:10]))
