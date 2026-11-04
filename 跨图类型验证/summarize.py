"""Verify primary E09 trials; exclude unaligned WebKB; chart every outcome."""
import copy,csv,hashlib,json,sys,warnings
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,recall_score,roc_auc_score,confusion_matrix
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from run_batch import ROOT,PAIRS
sys.path.insert(0,str(ROOT.parent/'UDAGCN_超图实验'))
from visualize_run import plot_run

OUT=ROOT/'summary';OUT.mkdir(exist_ok=True)
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
variants=['baseline','null','generator','shuffled']
names={'baseline':'基线','null':'零融合','generator':'相似群组','shuffled':'打乱群组'}
short={'airport_brazil':'BR','airport_europe':'EU','airport_usa':'US','webkb_cornell':'CO','webkb_texas':'TX','webkb_wisconsin':'WI','twitch_pt':'PT','twitch_es':'ES'}
def load(name):
    x=sp.load_npz(ROOT/'prepared'/f'{name}_x.npz')
    folder='prepared_aligned' if name.startswith('webkb_') else 'prepared'
    return x,np.load(ROOT/folder/f'{name}_y.npy')
def evaluate(pred,y,c,tail,score):
    rec=recall_score(y,pred,labels=range(c),average=None,zero_division=0)
    return dict(accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,labels=range(c),average='macro',zero_division=0),
        balanced_accuracy=balanced_accuracy_score(y,pred),per_class_recall=rec.tolist(),
        source_tail_recall=float(rec[tail].mean()),predicted_counts=np.bincount(pred,minlength=c).tolist(),
        auc=float(roc_auc_score(y,score[:,1]-score[:,0])) if c==2 else None)
rows=[];records={};preds={};raw_files=[];probe={}
for source,target in PAIRS:
    family=source.split('_')[0];imb=0 if family=='webkb' else 10
    folder=ROOT/('results_webkb_aligned' if family=='webkb' else 'results')
    tx,y=load(target);hashes=set();parameters=set();source_ids=None
    for variant in variants:
        stem=f'{source}_to_{target}_if{imb}_seed200_{variant}'
        path=folder/(stem+'.json');d=json.loads(path.read_text(encoding='utf8'));raw_files.append(path)
        saved=np.load(folder/(stem+'_predictions.npz'));p=saved['target_probabilities'];pred=saved['target_predictions']
        assert d['config']['epochs']==200 and not d['config']['legacy_mean_penalty'] and d['seed']==200
        assert path.with_suffix('.png').exists() and d['history'][-1]['epoch']==200
        assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-6) and np.array_equal(p.argmax(1),pred)
        assert hashlib.sha256(saved['source_original_indices'].tobytes()).hexdigest()==d['source_index_sha256']
        hashes.add(d['source_index_sha256']);parameters.add(d['parameter_count']);source_ids=saved['source_original_indices']
        n=np.array(d['source_counts']);c=len(n);tail=np.array(d['tail_classes_from_source']);logp=np.log(np.clip(p,1e-30,1))
        metrics=evaluate(pred,y,c,tail,logp)
        assert abs(metrics['macro_f1']-d['metrics']['macro_f1'])<1e-12
        assert abs(metrics['balanced_accuracy']-d['metrics']['balanced_accuracy'])<1e-12
        assert metrics['predicted_counts']==d['metrics']['predicted_counts']
        corrected_score=logp-np.log(n/n.sum())[None,:];corrected=corrected_score.argmax(1)
        np.savez_compressed(folder/(stem+'_prior_predictions.npz'),target_predictions=corrected)
        for mode,m,pp in [('raw',metrics,pred),('prior',evaluate(corrected,y,c,tail,corrected_score),corrected)]:
            records[source,target,variant,mode]=m
            rows.append(dict(family=family,source=source,target=target,setting=variant,mode=mode,seed=200,
                requested_if=imb,actual_if=d['actual_source_if'],source_nodes=int(n.sum()),macro_f1=m['macro_f1']*100,
                balanced_accuracy=m['balanced_accuracy']*100,tail_recall=m['source_tail_recall']*100,
                max_prediction_share=max(m['predicted_counts'])/len(y)*100,auc=m['auc']))
        adjusted=copy.deepcopy(d);adjusted['variant']=variant+' / 源先验补偿';adjusted['metrics']=records[source,target,variant,'prior']
        adjusted['loss_recipe']='no_mean_v1 / 推理补偿α=1'
        plot_run(adjusted,corrected,y,folder/(stem+'_prior.png'))
    assert len(hashes)==len(parameters)==1
    # Fixed source-only reference, no target fit or tuning; not parameter matched.
    sx,sy=load(source);sx=sx[source_ids];sy=sy[source_ids]
    with threadpool_limits(limits=1),warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        clf=LogisticRegression(C=1,solver='lbfgs',max_iter=500,random_state=200).fit(sx,sy)
        prob=clf.predict_proba(tx);pred=prob.argmax(1)
    assert np.array_equal(clf.classes_,np.arange(c))
    probe_metrics=evaluate(pred,y,c,tail,np.log(np.clip(prob,1e-30,1)))
    probe[source,target]=dict(macro_f1=f1_score(y,pred,average='macro')*100,
        warnings=[str(w.message) for w in caught],iterations=clf.n_iter_.tolist(),metrics=probe_metrics)
    np.savez_compressed(OUT/f'{source}_to_{target}_linear_predictions.npz',target_predictions=pred,source_original_indices=source_ids)
    fig,axs=plt.subplots(1,3,figsize=(10,3.4))
    cm=confusion_matrix(y,pred,labels=range(c),normalize='true')
    axs[0].imshow(cm,vmin=0,vmax=1,cmap='Blues')
    for i in range(c):
        for j in range(c):axs[0].text(j,i,f'{cm[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if cm[i,j]>.6 else '#222')
    axs[0].set(title='真实类归一化混淆矩阵',xlabel='预测类别',ylabel='真实类别',xticks=range(c),yticks=range(c))
    axs[1].bar(range(c),np.array(probe_metrics['per_class_recall'])*100);axs[1].set(title='逐类召回',ylim=(0,100),xticks=range(c),ylabel='%')
    axs[2].bar(np.arange(c)-.18,np.bincount(y,minlength=c)/len(y)*100,.36,label='真实')
    axs[2].bar(np.arange(c)+.18,np.bincount(pred,minlength=c)/len(y)*100,.36,label='预测')
    axs[2].set(title='类别分布',ylim=(0,100),xticks=range(c),ylabel='%');axs[2].legend(fontsize=8)
    fig.suptitle(source+' → '+target+f" | 仅源特征LR | Macro-F1 {probe[source,target]['macro_f1']:.2f}%",fontsize=10)
    fig.tight_layout(rect=(0,0,1,.91));fig.savefig(OUT/f'{source}_to_{target}_linear.png',dpi=140);plt.close(fig)
assert len(raw_files)==56 and len(rows)==112
(OUT/'metrics.json').write_text(json.dumps(dict(protocol='56 valid training runs; 112 raw/prior evaluations; single seed; 18 unaligned WebKB trials excluded',
    source_prior_alpha=1,target_true_prior_used=False,rows=rows,
    per_class={f'{s}->{t}:{v}:{m}':r for (s,t,v,m),r in records.items()},
    linear_probe={s+'->'+t:r for (s,t),r in probe.items()}),ensure_ascii=False,indent=2),encoding='utf8')
with (OUT/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
pair_labels=[s.split('_')[0]+' '+short[s]+'→'+short[t] for s,t in PAIRS]
values=np.array([[records[s,t,v,m]['macro_f1']*100 for m in ['raw','prior'] for v in ['baseline','generator','shuffled']] for s,t in PAIRS])
fig,ax=plt.subplots(figsize=(10,8));im=ax.imshow(values,vmin=0,vmax=100,cmap='YlGnBu',aspect='auto')
for i in range(14):
    for j in range(6):ax.text(j,i,f'{values[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if values[i,j]>60 else '#222')
ax.set(xticks=range(6),xticklabels=['基线','相似','打乱','基线+补偿','相似+补偿','打乱+补偿'],yticks=range(14),yticklabels=pair_labels)
for yline in [5.5,11.5]:ax.axhline(yline,color='#555',linewidth=1.5)
ax.set_title('跨图类型试跑：目标 Macro-F1（%），单种子200')
fig.colorbar(im,ax=ax,fraction=.04);fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)

delta=np.array([[(records[s,t,v,m]['macro_f1']-records[s,t,'null',m]['macro_f1'])*100 for m in ['raw','prior'] for v in ['generator','shuffled']] for s,t in PAIRS])
limit=max(15,float(np.abs(delta).max()))
fig,ax=plt.subplots(figsize=(9,8));im=ax.imshow(delta,vmin=-limit,vmax=limit,cmap='RdBu',aspect='auto')
for i in range(14):
    for j in range(4):ax.text(j,i,f'{delta[i,j]:+.2f}',ha='center',va='center',fontsize=8,color='white' if abs(delta[i,j])>.6*limit else '#222')
ax.set(xticks=range(4),xticklabels=['相似−零融合','打乱−零融合','补偿后相似−零融合','补偿后打乱−零融合'],yticks=range(14),yticklabels=pair_labels,title='匹配额外分支随机流后的融合效应（百分点）')
ax.tick_params(axis='x',labelrotation=15,labelsize=8);fig.colorbar(im,ax=ax,fraction=.04);fig.tight_layout();fig.savefig(OUT/'matched_effects.png',dpi=160);plt.close(fig)

lines=['# E09：近期GDA论文数据的跨图类型验证','','2026-11-05。8张图、3种类型、14个迁移方向，4个设置共56次有效完整训练。seed200、200轮末轮，去均值、相似K5、融合0.25；零融合eta0。',
    'Airport/Twitch请求IF10；WebKB保留自然分布，类别已按原始名称统一。目标真值仅用于评价；固定源先验补偿强度1，不使用目标真实先验。', '',
    '|方向|实际源IF|基线|零融合|相似群组|打乱群组|基线+补偿|相似+补偿|打乱+补偿|仅特征LR|',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for s,t in PAIRS:
    row=next(r for r in rows if r['source']==s and r['target']==t)
    scores=[records[s,t,v,m]['macro_f1']*100 for m,vs in [('raw',variants),('prior',['baseline','generator','shuffled'])] for v in vs]
    lines.append('|'+s+'→'+t+f"|{row['actual_if']:.2f}|"+'|'.join(f'{x:.2f}' for x in scores)+f"|{probe[s,t]['macro_f1']:.2f}|")
lines+=['','## 按类型汇总（方向均值，不是独立种子重复）','','|类型|方向数|模式|基线|零融合|相似|打乱|相似胜基线|打乱胜基线|','|---|---:|---|---:|---:|---:|---:|---:|---:|']
for family in ['airport','webkb','twitch']:
    pairs=[(s,t) for s,t in PAIRS if s.startswith(family+'_')]
    for mode in ['raw','prior']:
        means=[np.mean([records[s,t,v,mode]['macro_f1']*100 for s,t in pairs]) for v in variants]
        wins=[sum(records[s,t,v,mode]['macro_f1']>records[s,t,'baseline',mode]['macro_f1'] for s,t in pairs) for v in ['generator','shuffled']]
        lines.append(f'|{family}|{len(pairs)}|{mode}|'+'|'.join(f'{x:.2f}' for x in means)+'|'+ '|'.join(f'{x}/{len(pairs)}' for x in wins)+'|')
lines+=['','![总体](comparison.png)','','![匹配随机流](matched_effects.png)','','## 解释边界','',
    '本轮复用我们已有的UDAGCN现代稀疏实现，在文献数据上构造研究协议，不是TASSC/RSGDA/PyGDA官方性能复现，未按目标标签调参，也不能与论文分数直接比较。',
    'WebKB类别规范化依据原始LINQS具名类别与全部617行特征的精确对应，不是根据目标成绩寻找标签排列。results/中的18次原始数字编码WebKB试跑不满足共同类别语义，全部排除，保留供审计。正式结果仅使用results_webkb_aligned/。',
    'Airport使用完整、去自环、对称图的节点度one-hot，三张Airport共享239维。源域诱导采样后保留预先生成的原始度特征；因此数量与结构变化仍未独立分离。',
    'Texas自然仅1个staff节点；不额外制造IF10诱导子图。其他小图的尾类也很少，单种子方差未知。三类图的类别、特征和不平衡设置不同，分开报告，不作跨类型平均先进性结论。',
    'LR是固定C1、500轮的源监督诊断参照，不与GDA模型匹配参数量。Twitch另报告基于log-odds的AUC，源先验补偿是阈值/分数偏移，不能据Macro-F1提高就声称排序能力提高。',
    '每次训练和补偿都有同名四面板PNG：混淆矩阵、逐类召回、类别分布、训练损失。补偿不重新训练，损失曲线沿用对应模型。', '']
(OUT/'结果与图表.md').write_text('\n'.join(lines),encoding='utf8')
print('\n'.join(lines[lines.index('## 按类型汇总（方向均值，不是独立种子重复）'):]))
