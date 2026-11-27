"""Independent E38 replay, metrics, plots, and report."""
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
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import run as study

METHODS = ['baseline','binary','top5','e36_learned','e37_rank','utility_binary','utility_binary_matched',
           'utility_regression','utility_regression_matched','group_utility_count','group_utility_count_matched']
VARIANTS = ['utility_binary','utility_regression','group_utility_count']
rows, classes, checks, audits = [], [], [], []


def metric(y, logits, k):
    assert logits.shape == (len(y), k) and np.isfinite(logits).all()
    probability = torch.softmax(torch.from_numpy(logits.astype('float64')), dim=1).numpy()
    assert np.allclose(probability.sum(1), 1) and (probability >= 0).all()
    pred = probability.argmax(1)
    cm = np.bincount(y*k+pred, minlength=k*k).reshape(k,k)
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, labels=np.arange(k), zero_division=0)
    assert abs(f1.mean()-f1_score(y,pred,average='macro',zero_division=0)) < 1e-12
    assert abs(cm.trace()/len(y)-accuracy_score(y,pred)) < 1e-12
    return cm, precision, recall, f1


for seed in [0,1,2]:
    dest = ROOT/f'seed{seed}'
    data = np.load(dest/'predictions.npz')
    audit = json.loads((dest/'audit.json').read_text(encoding='utf-8'))
    audits.append(audit)
    p,s,t,g,rebuilt = study.rp.base.data(study.TASK)
    enc,clf,initial,old = study.e36.load(seed,g,rebuilt)
    assert audit['initial_hash'] == initial and audit['run_sha256'] == study.sha(study.__file__)
    with torch.no_grad():
        target = clf(enc(g['target_x'],g['target_edges'],'target',False,'cpu')).numpy()
    assert np.array_equal(target, data['global_logits'])
    exact = {}
    members = np.load(dest/'members.npz', allow_pickle=True)
    for variant in VARIANTS:
        for suffix in ['', '_matched']:
            key = variant+suffix
            b = study.rp.base.m.core.sparse_tensor(sp.load_npz(dest/f'{key}_B.npz'))
            with torch.no_grad():
                replay = study.rp.base.hyper_logits(enc,clf,b)
            exact[key] = bool(np.array_equal(replay,data[key]))
        assert int(members[variant+'_counts'].sum()) == audit['variants'][variant]['selected_members']
    assert all(exact.values())
    checks.append(dict(seed=seed,checkpoint_global_logits_exact=True,all_structure_logits_exact=True,membership_counts_exact=True,**exact))
    y = data['target_y']; k = data['global_logits'].shape[1]
    source_counts = torch.bincount(s['y']).numpy()
    for method in METHODS:
        alphas = [0.] if method == 'baseline' else [.1,.25]
        for alpha in alphas:
            logits = data['global_logits'].astype('float64')
            if alpha:
                logits = (1-alpha)*logits + alpha*data[method].astype('float64')
            cm,precision,recall,f1 = metric(y,logits,k)
            rows.append(dict(seed=seed,method=method,alpha=alpha,accuracy=cm.trace()/cm.sum(),macro=f1.mean(),source_tail_recall=recall[source_counts<source_counts.mean()].mean(),target_tail_recall=recall[cm.sum(1)<len(y)/k].mean(),max_prediction=cm.sum(0).max()/len(y)))
            for c in range(k):
                classes.append(dict(seed=seed,method=method,alpha=alpha,c=c,precision=precision[c],recall=recall[c],f1=f1[c],support=cm.sum(1)[c],predicted=cm.sum(0)[c],source_count=source_counts[c],source_tail=bool(source_counts[c]<source_counts.mean()),target_tail=bool(cm.sum(1)[c]<len(y)/k)))

df = pd.DataFrame(rows); pc = pd.DataFrame(classes)
assert len(df) == 63 and len(pc) == 126 and len(checks) == 3
df.to_csv(ROOT/'metrics_seedwise.csv',index=False)
pc.to_csv(ROOT/'classes_seedwise.csv',index=False)
agg = df.groupby(['method','alpha'],as_index=False).agg(accuracy_mean=('accuracy','mean'),accuracy_std=('accuracy','std'),macro_mean=('macro','mean'),macro_std=('macro','std'),source_tail_mean=('source_tail_recall','mean'),source_tail_std=('source_tail_recall','std'),target_tail_mean=('target_tail_recall','mean'),target_tail_std=('target_tail_recall','std'),max_prediction_mean=('max_prediction','mean'))
agg.to_csv(ROOT/'metrics_three_seed.csv',index=False)

effects = []
for seed in [0,1,2]:
    baseline = df[(df.seed==seed)&(df.method=='baseline')].iloc[0]
    for alpha in [.1,.25]:
        binary = df[(df.seed==seed)&(df.method=='binary')&(df.alpha==alpha)].iloc[0]
        for method in METHODS[1:]:
            row = df[(df.seed==seed)&(df.method==method)&(df.alpha==alpha)].iloc[0]
            matched_name = method+'_matched' if method in VARIANTS else None
            delta_matched = np.nan
            if matched_name:
                matched = df[(df.seed==seed)&(df.method==matched_name)&(df.alpha==alpha)].iloc[0]
                delta_matched = 100*(row.macro-matched.macro)
            effects.append(dict(seed=seed,method=method,alpha=alpha,vs_no_structure_macro_delta_pp=100*(row.macro-baseline.macro),vs_binary_macro_delta_pp=100*(row.macro-binary.macro),vs_own_matched_macro_delta_pp=delta_matched))
ef = pd.DataFrame(effects)
ef.to_csv(ROOT/'paired_effects.csv',index=False)

audit_rows=[]
for audit in audits:
    for variant in VARIANTS:
        v=audit['variants'][variant]
        audit_rows.append(dict(seed=audit['seed'],variant=variant,accepted_fraction=v['accepted_fraction'],selected_members=v['selected_members'],posthoc_member_same=v['posthoc_member_same'],posthoc_matched_same=v['posthoc_random_member_same'],posthoc_group_all_same=v['posthoc_group_all_same'],posthoc_matched_group_all_same=v['posthoc_random_group_all_same']))
ad=pd.DataFrame(audit_rows);ad.to_csv(ROOT/'selector_audit.csv',index=False)

fig,ax=plt.subplots(figsize=(15,6),layout='constrained')
part=agg.copy();part['condition']=part.method+' '+part.alpha.astype(str)
ax.bar(part.condition,100*part.macro_mean,yerr=100*part.macro_std,capsize=3)
ax.set_ylabel('Target Macro-F1 mean ± sample SD (%)');ax.tick_params(axis='x',rotation=55);ax.set_title('E38 source counterfactual utility — Twitch ES→DE')
fig.savefig(ROOT/'comparison.png',dpi=160);plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(15,5),layout='constrained')
for ax,c in zip(axes,[0,1]):
    part=pc[pc.c==c].groupby(['method','alpha'],as_index=False).agg(mean=('recall','mean'),std=('recall','std'))
    part['condition']=part.method+' '+part.alpha.astype(str)
    ax.bar(part.condition,part['mean'],yerr=part['std'],capsize=3);ax.set_ylim(0,1.05);ax.tick_params(axis='x',rotation=55);ax.set_title(f'class {c} recall');ax.set_ylabel('mean ± sample SD')
fig.savefig(ROOT/'class_recall.png',dpi=160);plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
for variant in VARIANTS:
    part=ad[ad.variant==variant].groupby('variant').agg(accept=('accepted_fraction','mean'),same=('posthoc_member_same','mean'),matched=('posthoc_matched_same','mean')).iloc[0]
    axes[0].bar(variant,part['accept']);axes[1].bar(variant,part['same'],label='selected')
axes[0].set_ylim(0,1);axes[0].set_title('target center acceptance');axes[0].tick_params(axis='x',rotation=25)
x=np.arange(len(VARIANTS));selected=[ad[ad.variant==v].posthoc_member_same.mean() for v in VARIANTS];matched=[ad[ad.variant==v].posthoc_matched_same.mean() for v in VARIANTS]
axes[1].cla();axes[1].bar(x-.18,selected,.36,label='selected');axes[1].bar(x+.18,matched,.36,label='count-matched random');axes[1].set_xticks(x,VARIANTS,rotation=25);axes[1].set_ylim(0,1);axes[1].set_title('posthoc target member same-label rate');axes[1].legend()
fig.savefig(ROOT/'selector_audit.png',dpi=160);plt.close(fig)

fig,ax=plt.subplots(figsize=(14,5),layout='constrained')
part=agg.copy();ax.bar(part.method+' '+part.alpha.astype(str),100*part.max_prediction_mean);ax.set_ylabel('largest predicted class fraction (%)');ax.tick_params(axis='x',rotation=55);ax.set_title('prediction concentration')
fig.savefig(ROOT/'prediction_distribution.png',dpi=160);plt.close(fig)

verification=dict(seeds=[0,1,2],fixed_backbone_checkpoints=True,evaluation_paths=63,per_class_rows=126,probability_and_sklearn_checks=True,exact_replay=checks,run_sha256=study.sha(study.__file__))
(ROOT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')

def pct(mean,std): return f'{100*mean:.2f} ± {100*std:.2f}'
lines=['# E38 源反事实分类效用结果','固定E35的三个补偿0.1检查点，不重训骨干。源候选监督为加入后真实类别分类间隔变化；目标标签只用于末轮评价和事后成员审计。均值±样本标准差来自三个seed。','## 目标分类','|任务/结构|权重|Accuracy %|Macro-F1 %|相对无结构（百分点）|相对仅原边（百分点）|相对本任务匹配随机（百分点）|','|---|---:|---:|---:|---:|---:|---:|']
for row in agg.itertuples():
    e=ef[(ef.method==row.method)&(ef.alpha==row.alpha)]
    no=0 if not len(e) else e.vs_no_structure_macro_delta_pp.mean();bi=0 if not len(e) else e.vs_binary_macro_delta_pp.mean();ma=np.nan if not len(e) else e.vs_own_matched_macro_delta_pp.mean()
    mas='—' if np.isnan(ma) else f'{ma:+.3f}'
    lines.append(f'|{row.method}|{row.alpha:g}|{pct(row.accuracy_mean,row.accuracy_std)}|{pct(row.macro_mean,row.macro_std)}|{no:+.3f}|{bi:+.3f}|{mas}|')
lines.extend(['## 目标成员事后审计','|任务|接受中心比例|成员同类率|匹配随机同类率|整组全同类率|','|---|---:|---:|---:|---:|'])
for v in VARIANTS:
    q=ad[ad.variant==v]
    lines.append(f'|{v}|{100*q.accepted_fraction.mean():.2f}%|{100*q.posthoc_member_same.mean():.2f}%|{100*q.posthoc_matched_same.mean():.2f}%|{100*q.posthoc_group_all_same.mean():.2f}%|')
lines.extend(['## 说明','主结论以每个效用任务相对仅原边及其逐中心成员数匹配随机对照的三种子配对差值为准。反事实效用只由源标签产生；目标事后同类率不得用于反向选择任务。'])
(ROOT/'实验结果.md').write_text('\n'.join(lines),encoding='utf-8')
print(agg.to_string(index=False));print(ef.to_string(index=False));print(ad.to_string(index=False))
