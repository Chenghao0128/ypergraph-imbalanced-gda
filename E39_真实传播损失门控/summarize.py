"""Independent E39 replay, metrics, plots and report."""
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

METHODS=['baseline','binary','top5','e37_rank','soft_gate','soft_shuffle','soft_uniform','hard_gate','hard_matched']
REPLAY=['soft_gate','soft_shuffle','soft_uniform','hard_gate','hard_matched']
rows=[];classes=[];checks=[];audits=[]


def metric(y,z,k):
    assert z.shape==(len(y),k) and np.isfinite(z).all()
    probability=torch.softmax(torch.from_numpy(z.astype('float64')),dim=1).numpy();assert np.allclose(probability.sum(1),1) and (probability>=0).all()
    pred=probability.argmax(1);cm=np.bincount(y*k+pred,minlength=k*k).reshape(k,k);precision,recall,f1,_=precision_recall_fscore_support(y,pred,labels=np.arange(k),zero_division=0)
    assert abs(f1.mean()-f1_score(y,pred,average='macro',zero_division=0))<1e-12 and abs(cm.trace()/len(y)-accuracy_score(y,pred))<1e-12
    return cm,precision,recall,f1


for seed in [0,1,2]:
    dest=ROOT/f'seed{seed}';data=np.load(dest/'predictions.npz');audit=json.loads((dest/'audit.json').read_text(encoding='utf-8'));audits.append(audit)
    p,s,t,g,rebuilt=study.rp.base.data(study.TASK);enc,clf,initial,old=study.e36.load(seed,g,rebuilt);assert audit['initial_hash']==initial and audit['run_sha256']==study.sha(study.__file__)
    with torch.no_grad():target=clf(enc(g['target_x'],g['target_edges'],'target',False,'cpu')).numpy()
    assert np.array_equal(target,data['global_logits'])
    exact={}
    for method in REPLAY:
        b=study.rp.base.m.core.sparse_tensor(sp.load_npz(dest/f'{method}_B.npz'))
        with torch.no_grad():replay=study.hyper_forward(enc,clf,b,'target').numpy()
        exact[method]=bool(np.array_equal(replay,data[method]));assert exact[method]
    members=np.load(dest/'members.npz',allow_pickle=True);assert int(members['counts'].sum())==audit['hard_selected_members']
    checks.append(dict(seed=seed,checkpoint_global_logits_exact=True,all_structure_logits_exact=True,membership_counts_exact=True,**exact))
    y=data['target_y'];k=data['global_logits'].shape[1];source_counts=data['source_counts']
    for method in METHODS:
        alphas=[0.] if method=='baseline' else [.1,.25]
        for alpha in alphas:
            logits=data['global_logits'].astype('float64')
            if alpha:logits=(1-alpha)*logits+alpha*data[method].astype('float64')
            cm,precision,recall,f1=metric(y,logits,k)
            rows.append(dict(seed=seed,method=method,alpha=alpha,accuracy=cm.trace()/cm.sum(),macro=f1.mean(),source_tail_recall=recall[source_counts<source_counts.mean()].mean(),target_tail_recall=recall[cm.sum(1)<len(y)/k].mean(),max_prediction=cm.sum(0).max()/len(y)))
            for c in range(k):classes.append(dict(seed=seed,method=method,alpha=alpha,c=c,precision=precision[c],recall=recall[c],f1=f1[c],support=cm.sum(1)[c],predicted=cm.sum(0)[c],source_count=source_counts[c],source_tail=bool(source_counts[c]<source_counts.mean()),target_tail=bool(cm.sum(1)[c]<len(y)/k)))

df=pd.DataFrame(rows);pc=pd.DataFrame(classes);assert len(df)==51 and len(pc)==102
df.to_csv(ROOT/'metrics_seedwise.csv',index=False);pc.to_csv(ROOT/'classes_seedwise.csv',index=False)
agg=df.groupby(['method','alpha'],as_index=False).agg(accuracy_mean=('accuracy','mean'),accuracy_std=('accuracy','std'),macro_mean=('macro','mean'),macro_std=('macro','std'),target_tail_mean=('target_tail_recall','mean'),target_tail_std=('target_tail_recall','std'),max_prediction_mean=('max_prediction','mean'));agg.to_csv(ROOT/'metrics_three_seed.csv',index=False)
effects=[]
for seed in [0,1,2]:
    base=df[(df.seed==seed)&(df.method=='baseline')].iloc[0]
    for alpha in [.1,.25]:
        refs={m:df[(df.seed==seed)&(df.method==m)&(df.alpha==alpha)].iloc[0] for m in ['binary','soft_shuffle','soft_uniform','hard_matched']}
        for method in METHODS[1:]:
            row=df[(df.seed==seed)&(df.method==method)&(df.alpha==alpha)].iloc[0]
            effects.append(dict(seed=seed,method=method,alpha=alpha,vs_no_structure_macro_delta_pp=100*(row.macro-base.macro),vs_binary_macro_delta_pp=100*(row.macro-refs['binary'].macro),vs_soft_shuffle_macro_delta_pp=100*(row.macro-refs['soft_shuffle'].macro),vs_soft_uniform_macro_delta_pp=100*(row.macro-refs['soft_uniform'].macro),vs_hard_matched_macro_delta_pp=100*(row.macro-refs['hard_matched'].macro)))
ef=pd.DataFrame(effects);ef.to_csv(ROOT/'paired_effects.csv',index=False)

audit_rows=[]
for a in audits:audit_rows.append(dict(seed=a['seed'],target_gate_mean=a['target_gate_mean'],hard_accepted_fraction=a['hard_accepted_fraction'],hard_selected_members=a['hard_selected_members'],posthoc_member_same=a['posthoc_member_same'],posthoc_random_member_same=a['posthoc_random_member_same'],final_source_ce=a['history'][-1]['ce'],final_source_cal_accuracy=a['history'][-1]['cal_accuracy'],final_source_gate_mean=a['history'][-1]['gate_mean']))
ad=pd.DataFrame(audit_rows);ad.to_csv(ROOT/'gate_audit.csv',index=False)

fig,ax=plt.subplots(figsize=(14,5),layout='constrained');part=agg.copy();part['condition']=part.method+' '+part.alpha.astype(str);ax.bar(part.condition,100*part.macro_mean,yerr=100*part.macro_std,capsize=3);ax.set_ylabel('Target Macro-F1 mean ± sample SD (%)');ax.tick_params(axis='x',rotation=50);ax.set_title('E39 exact-propagation soft gate — Twitch ES→DE');fig.savefig(ROOT/'comparison.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
for ax,c in zip(axes,[0,1]):
    part=pc[pc.c==c].groupby(['method','alpha'],as_index=False).agg(mean=('recall','mean'),std=('recall','std'));part['condition']=part.method+' '+part.alpha.astype(str);ax.bar(part.condition,part['mean'],yerr=part['std'],capsize=3);ax.set_ylim(0,1.05);ax.tick_params(axis='x',rotation=50);ax.set_title(f'class {c} recall')
fig.savefig(ROOT/'class_recall.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
for seed in [0,1,2]:
    data=np.load(ROOT/f'seed{seed}'/'predictions.npz');axes[0].hist(data['target_gate'].ravel(),bins=40,histtype='step',density=True,label=f'seed {seed}');a=audits[seed];h=pd.DataFrame(a['history']);axes[1].plot(h.epoch,h.gate_mean,label=f'gate seed {seed}')
axes[0].set_title('target soft-gate distribution');axes[0].set_xlabel('gate');axes[0].legend();axes[1].set_title('source mean gate during training');axes[1].set_xlabel('epoch');axes[1].legend();fig.savefig(ROOT/'gate_diagnostics.png',dpi=160);plt.close(fig)
fig,ax=plt.subplots(figsize=(13,4),layout='constrained');plot_part=agg.copy();ax.bar(plot_part.method+' '+plot_part.alpha.astype(str),100*plot_part.max_prediction_mean);ax.set_ylabel('largest predicted class fraction (%)');ax.tick_params(axis='x',rotation=50);ax.set_title('prediction concentration');fig.savefig(ROOT/'prediction_distribution.png',dpi=160);plt.close(fig)

verification=dict(seeds=[0,1,2],fixed_backbone_checkpoints=True,evaluation_paths=51,per_class_rows=102,probability_and_sklearn_checks=True,exact_replay=checks,run_sha256=study.sha(study.__file__));(ROOT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
def pct(mean,std):return f'{100*mean:.2f} ± {100*std:.2f}'
lines=['# E39 真实传播损失门控结果','固定三种子骨干，仅在源域通过真实归一化超图传播训练软门控。目标标签只用于最终评价和事后审计。','## 目标分类','|结构|权重|Accuracy %|Macro-F1 %|相对无结构|相对仅原始边|相对打乱门控|相对均匀门控|','|---|---:|---:|---:|---:|---:|---:|---:|']
for row in agg.itertuples():
    e=ef[(ef.method==row.method)&(ef.alpha==row.alpha)];vals=[0,0,0,0] if not len(e) else [e.vs_no_structure_macro_delta_pp.mean(),e.vs_binary_macro_delta_pp.mean(),e.vs_soft_shuffle_macro_delta_pp.mean(),e.vs_soft_uniform_macro_delta_pp.mean()]
    lines.append(f'|{row.method}|{row.alpha:g}|{pct(row.accuracy_mean,row.accuracy_std)}|{pct(row.macro_mean,row.macro_std)}|{vals[0]:+.3f}|{vals[1]:+.3f}|{vals[2]:+.3f}|{vals[3]:+.3f}|')
lines.extend(['## 门控审计','|seed|目标平均门控|硬化接受中心|硬化成员同类率|匹配随机同类率|源校准准确率|','|---:|---:|---:|---:|---:|---:|'])
for a in audit_rows:
    same='—' if a['posthoc_member_same'] is None else f"{100*a['posthoc_member_same']:.2f}%"
    random_same='—' if a['posthoc_random_member_same'] is None else f"{100*a['posthoc_random_member_same']:.2f}%"
    lines.append(f"|{a['seed']}|{a['target_gate_mean']:.4f}|{100*a['hard_accepted_fraction']:.2f}%|{same}|{random_same}|{100*a['final_source_cal_accuracy']:.2f}%|")
lines.extend(['## 说明','soft_shuffle在每个中心内打乱学习门控，soft_uniform保留每中心总门控质量但令10名候选等权。主结论以soft_gate相对仅原始边、打乱和均匀门控的三种子配对差为准。硬阈值固定0.5，不根据目标结果修改。'])
(ROOT/'实验结果.md').write_text('\n'.join(lines),encoding='utf-8');print(agg.to_string(index=False));print(ef.to_string(index=False));print(ad.to_string(index=False))
