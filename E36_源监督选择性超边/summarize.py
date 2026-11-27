"""Independent E36 metric recomputation, replay and three-seed report."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.metrics import accuracy_score,f1_score,precision_recall_fscore_support
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import run as study

METHODS=['baseline','binary','top5','random10','learned','matched_random']
rows=[];classes=[];checks=[];audits=[]

def metric(y,z,k):
    assert z.shape==(len(y),k) and np.isfinite(z).all()
    probability=torch.softmax(torch.from_numpy(z.astype('float64')),dim=1).numpy()
    assert np.allclose(probability.sum(1),1) and (probability>=0).all()
    pred=probability.argmax(1)
    cm=np.bincount(y*k+pred,minlength=k*k).reshape(k,k)
    precision,recall,f1,_=precision_recall_fscore_support(y,pred,labels=np.arange(k),zero_division=0)
    assert abs(f1.mean()-f1_score(y,pred,average='macro',zero_division=0))<1e-12
    assert abs(cm.trace()/len(y)-accuracy_score(y,pred))<1e-12
    return cm,precision,recall,f1

for seed in [0,1,2]:
    dest=ROOT/f'seed{seed}'
    data=np.load(dest/'selector_predictions.npz')
    audit=json.loads((dest/'audit.json').read_text())
    audits.append(audit)
    p,s,t,g,rebuilt=study.rp.base.data(study.TASK)
    enc,clf,initial,old=study.load(seed,g,rebuilt)
    assert audit['initial_hash']==initial and audit['run_sha256']==study.sha(study.__file__)
    learned_b=study.rp.base.m.core.sparse_tensor(sp.load_npz(dest/'learned_B.npz'))
    matched_b=study.rp.base.m.core.sparse_tensor(sp.load_npz(dest/'matched_random_B.npz'))
    with torch.no_grad():
        target=clf(enc(g['target_x'],g['target_edges'],'target',False,'cpu')).numpy()
        assert np.array_equal(target,data['global_logits'])
        assert np.array_equal(study.rp.base.hyper_logits(enc,clf,learned_b),data['learned'])
        assert np.array_equal(study.rp.base.hyper_logits(enc,clf,matched_b),data['matched_random'])
    members=np.load(dest/'members.npz',allow_pickle=True)
    assert np.array_equal(members['counts'],data['member_counts'])
    checks.append(dict(seed=seed,checkpoint_global_logits_exact=True,learned_logits_exact=True,matched_random_logits_exact=True,membership_count_match=True))
    y=data['target_y'];k=data['global_logits'].shape[1];source_counts=data['source_counts']
    for method in METHODS:
        alphas=[0.] if method=='baseline' else [.1,.25]
        for alpha in alphas:
            logits=data['global_logits'].astype('float64')
            if alpha:
                logits=(1-alpha)*logits+alpha*data[method].astype('float64')
            cm,precision,recall,f1=metric(y,logits,k)
            rows.append(dict(seed=seed,method=method,alpha=alpha,accuracy=cm.trace()/cm.sum(),macro=f1.mean(),source_tail_recall=recall[source_counts<source_counts.mean()].mean(),target_tail_recall=recall[cm.sum(1)<len(y)/k].mean(),max_prediction=cm.sum(0).max()/len(y)))
            for c in range(k):
                classes.append(dict(seed=seed,method=method,alpha=alpha,c=c,precision=precision[c],recall=recall[c],f1=f1[c],support=cm.sum(1)[c],predicted=cm.sum(0)[c],source_count=source_counts[c],source_tail=bool(source_counts[c]<source_counts.mean()),target_tail=bool(cm.sum(1)[c]<len(y)/k)))

df=pd.DataFrame(rows);pc=pd.DataFrame(classes)
assert len(df)==33 and len(pc)==66 and len(checks)==3
df.to_csv(ROOT/'metrics_seedwise.csv',index=False);pc.to_csv(ROOT/'classes_seedwise.csv',index=False)
agg=df.groupby(['method','alpha'],as_index=False).agg(accuracy_mean=('accuracy','mean'),accuracy_std=('accuracy','std'),macro_mean=('macro','mean'),macro_std=('macro','std'),source_tail_mean=('source_tail_recall','mean'),source_tail_std=('source_tail_recall','std'),target_tail_mean=('target_tail_recall','mean'),target_tail_std=('target_tail_recall','std'))
agg.to_csv(ROOT/'metrics_three_seed.csv',index=False)
effects=[]
for seed in [0,1,2]:
    baseline=df[(df.seed==seed)&(df.method=='baseline')].iloc[0]
    for alpha in [.1,.25]:
        binary=df[(df.seed==seed)&(df.method=='binary')&(df.alpha==alpha)].iloc[0]
        matched=df[(df.seed==seed)&(df.method=='matched_random')&(df.alpha==alpha)].iloc[0]
        for method in METHODS[1:]:
            row=df[(df.seed==seed)&(df.method==method)&(df.alpha==alpha)].iloc[0]
            effects.append(dict(seed=seed,method=method,alpha=alpha,vs_no_structure_macro_delta_pp=100*(row.macro-baseline.macro),vs_binary_macro_delta_pp=100*(row.macro-binary.macro),vs_matched_random_macro_delta_pp=100*(row.macro-matched.macro)))
ef=pd.DataFrame(effects);ef.to_csv(ROOT/'paired_effects.csv',index=False)
pd.DataFrame([{k:v for k,v in a.items() if k not in ('threshold_grid','feature_names')} for a in audits]).to_json(ROOT/'selector_audit_summary.json',orient='records',indent=2)

fig,ax=plt.subplots(figsize=(12,5),layout='constrained')
part=agg.copy();part['condition']=part.method+' '+part.alpha.astype(str)
ax.bar(part.condition,100*part.macro_mean,yerr=100*part.macro_std,capsize=4)
ax.set_ylabel('Target Macro-F1 mean ± sample SD (%)');ax.tick_params(axis='x',rotation=40);ax.set_title('Twitch ES→DE selective hyperedges')
fig.savefig(ROOT/'comparison.png',dpi=150);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
for ax,c in zip(axes,[0,1]):
    part=pc[pc.c==c].groupby(['method','alpha'],as_index=False).agg(mean=('recall','mean'),std=('recall','std'))
    part['condition']=part.method+' '+part.alpha.astype(str)
    ax.bar(part.condition,part['mean'],yerr=part['std'],capsize=4);ax.set_ylim(0,1.05);ax.tick_params(axis='x',rotation=40);ax.set_title(f'class {c} recall');ax.set_ylabel('mean ± sample SD')
fig.savefig(ROOT/'class_recall.png',dpi=150);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
for seed in [0,1,2]:
    data=np.load(ROOT/f'seed{seed}'/'selector_predictions.npz')
    axes[0].hist(data['target_scores'].ravel(),bins=40,histtype='step',density=True,label=f'seed {seed}')
    values,counts=np.unique(data['member_counts'],return_counts=True)
    axes[1].plot(values,counts/len(data['member_counts']),marker='o',label=f'seed {seed}')
axes[0].set_title('target relation score');axes[0].set_xlabel('source-trained probability');axes[0].legend()
axes[1].set_title('members per center');axes[1].set_xlabel('accepted members');axes[1].set_ylabel('center fraction');axes[1].set_xticks(range(6));axes[1].legend()
fig.savefig(ROOT/'selector_distribution.png',dpi=150);plt.close(fig)

verification=dict(seeds=[0,1,2],fixed_backbone_checkpoints=True,evaluation_paths=33,probability_and_sklearn_checks=True,exact_replay=checks,run_sha256=study.sha(study.__file__))
(ROOT/'verification.json').write_text(json.dumps(verification,indent=2))

def pct(mean,std):return f'{100*mean:.2f} ± {100*std:.2f}'
lines=['# E36 源监督选择性超边结果','固定E35补偿0.1的三个200轮检查点，仅训练源域关系选择器。目标标签只用于最终评价及事后同类率审计。均值±标准差为三个seed的平均及样本标准差。','## 目标分类','|结构|权重|Accuracy %|Macro-F1 %|相对无结构（百分点）|相对仅原边（百分点）|相对匹配随机（百分点）|','|---|---:|---:|---:|---:|---:|---:|']
for row in agg.itertuples():
    e=ef[(ef.method==row.method)&(ef.alpha==row.alpha)]
    lines.append(f"|{row.method}|{row.alpha:g}|{pct(row.accuracy_mean,row.accuracy_std)}|{pct(row.macro_mean,row.macro_std)}|{e.vs_no_structure_macro_delta_pp.mean() if len(e) else 0:+.3f}|{e.vs_binary_macro_delta_pp.mean() if len(e) else 0:+.3f}|{e.vs_matched_random_macro_delta_pp.mean() if len(e) else 0:+.3f}|")
lines.extend(['## 选择器审计','|seed|源校准AUC|源校准AP|阈值|源阈值精确率|源阈值召回|目标接受中心|目标事后同类率|匹配随机同类率|','|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
for a in audits:
    lines.append(f"|{a['seed']}|{a['source_calibration_auc']:.4f}|{a['source_calibration_ap']:.4f}|{a['threshold_choice']['threshold']:.2f}|{a['threshold_choice']['precision']:.4f}|{a['threshold_choice']['recall']:.4f}|{100*a['accepted_center_fraction']:.2f}%|{100*a['posthoc_learned_same_label_fraction']:.2f}%|{100*a['posthoc_matched_random_same_label_fraction']:.2f}%|")
lines.extend(['## 说明','主结论以学习选择器相对仅原边和匹配成员数随机对照的三种子配对差值为准。固定Top5与random10沿用E35算子。成员数量匹配随机逐中心复用学习选择器的0/2–5个成员数，控制拒绝率和规模。详细解释见实验分析.md。'])
(ROOT/'实验结果.md').write_text('\n'.join(lines),encoding='utf8')
print(agg.to_string(index=False));print(ef.to_string(index=False))
