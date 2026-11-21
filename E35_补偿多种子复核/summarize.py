"""Three-seed E34/E35 aggregation with exact replay for all new checkpoints."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parent
E34=next(R.parent.glob('E34_*'))
sys.path.insert(0,str(R))
import replicate as rp

METHODS=['baseline']+rp.KINDS
ALPHAS={'baseline':[0.0],**{x:[0.1,0.25] for x in rp.KINDS}}
rows=[];classes=[];checks=[];source=[]

def calc(y,z,k):
    assert z.shape==(len(y),k) and np.isfinite(z).all()
    p=torch.softmax(torch.from_numpy(z.astype('float64')),dim=1).numpy()
    assert np.allclose(p.sum(1),1) and (p>=0).all()
    pred=p.argmax(1)
    cm=np.bincount(y*k+pred,minlength=k*k).reshape(k,k)
    prec,rec,f,_=precision_recall_fscore_support(y,pred,labels=np.arange(k),zero_division=0)
    assert abs(f.mean()-f1_score(y,pred,average='macro',zero_division=0))<1e-12
    assert abs(cm.trace()/len(y)-accuracy_score(y,pred))<1e-12
    return cm,prec,rec,f

for task in rp.TASKS:
    p,s,t,g,rebuilt=rp.base.data(task)
    for variant,scale in rp.SCALES.items():
        for seed in [0,1,2]:
            if seed==0:
                dest=E34/task/variant
                d=np.load(dest/'outputs.npz')
                assert json.loads((E34/'verification.json').read_text())['original_first_training_loss_exact_replay']
                checks.append(dict(task=task,variant=variant,seed=seed,source='E34 verified output',exact_replay=True))
            else:
                dest=R/task/(variant+f'_seed{seed}')
                d=np.load(dest/'outputs.npz')
                ident=json.loads((dest/'protocol.json').read_text())
                assert ident['seed']==seed and ident['scale']==scale and ident['run_sha256']==rp.file_hash(rp.__file__)
                assert ident['source_indices_sha256']==rp.base.m.tensor_hash(s['indices'])
                enc,clf,initial=rp.new_model(g,rebuilt,scale,seed)
                assert initial==ident['initial_parameters_sha256']
                ck=torch.load(dest/'checkpoint_0200.pt',weights_only=False)
                assert ck['identity']==ident and ck['epoch']==200 and len(ck['history'])==200
                assert {int(v['step']) for v in ck['optimizer']['state'].values()}=={200}
                enc.load_state_dict(ck['encoder']);clf.load_state_dict(ck['classifier']);enc.eval();clf.eval()
                ops=rp.base.operators(p,t)
                with torch.no_grad():
                    z=clf(enc(g['target_x'],g['target_edges'],'target',False,'cpu')).numpy()
                    assert np.array_equal(z,d['global_logits'])
                    assert np.array_equal(clf(enc(g['source_x'],g['source_edges'],'source',True,'cpu')).numpy(),d['source_logits'])
                    for kind,b in ops.items():
                        assert np.array_equal(rp.base.hyper_logits(enc,clf,b),d[kind])
                checks.append(dict(task=task,variant=variant,seed=seed,source='E35 checkpoint',exact_replay=True))
            y=d['target_y'];k=d['global_logits'].shape[1];counts=d['source_counts']
            assert np.array_equal(y,t['y'].numpy()) and np.array_equal(d['source_y'],s['y'].numpy())
            scm,_,srec,sf=calc(d['source_y'],d['source_logits'] if seed else np.load(E34/task/variant/'outputs.npz')['source_True'],k)
            source.append(dict(task=task,variant=variant,seed=seed,accuracy=scm.trace()/scm.sum(),macro=sf.mean(),recalls=srec.tolist()))
            for method in METHODS:
                for alpha in ALPHAS[method]:
                    z=d['global_logits'].astype('float64')
                    if alpha:
                        z=(1-alpha)*z+alpha*d[method].astype('float64')
                    cm,prec,rec,f=calc(y,z,k)
                    rows.append(dict(task=task,variant=variant,seed=seed,method=method,alpha=alpha,accuracy=cm.trace()/cm.sum(),macro=f.mean(),source_tail_recall=rec[counts<counts.mean()].mean(),target_tail_recall=rec[cm.sum(1)<len(y)/k].mean(),max_prediction=cm.sum(0).max()/len(y)))
                    for c in range(k):
                        classes.append(dict(task=task,variant=variant,seed=seed,method=method,alpha=alpha,c=c,precision=prec[c],recall=rec[c],f1=f[c],support=cm.sum(1)[c],predicted=cm.sum(0)[c],source_count=counts[c],source_tail=bool(counts[c]<counts.mean()),target_tail=bool(cm.sum(1)[c]<len(y)/k)))

df=pd.DataFrame(rows);pc=pd.DataFrame(classes);sf=pd.DataFrame(source)
assert len(df)==108 and len(checks)==12
df.to_csv(R/'metrics_seedwise.csv',index=False);pc.to_csv(R/'classes_seedwise.csv',index=False);sf.to_csv(R/'source_fit_seedwise.csv',index=False)
agg=df.groupby(['task','variant','method','alpha'],as_index=False).agg(accuracy_mean=('accuracy','mean'),accuracy_std=('accuracy','std'),macro_mean=('macro','mean'),macro_std=('macro','std'),source_tail_mean=('source_tail_recall','mean'),source_tail_std=('source_tail_recall','std'),target_tail_mean=('target_tail_recall','mean'),target_tail_std=('target_tail_recall','std'))
agg.to_csv(R/'metrics_three_seed.csv',index=False)
paired=[]
for task in rp.TASKS:
    for seed in [0,1,2]:
        for method in METHODS:
            for alpha in ALPHAS[method]:
                a=df[(df.task==task)&(df.seed==seed)&(df.variant=='original')&(df.method==method)&(df.alpha==alpha)].iloc[0]
                b=df[(df.task==task)&(df.seed==seed)&(df.variant=='reduced')&(df.method==method)&(df.alpha==alpha)].iloc[0]
                base=df[(df.task==task)&(df.seed==seed)&(df.variant==b.variant)&(df.method=='baseline')].iloc[0]
                binary=df[(df.task==task)&(df.seed==seed)&(df.variant==b.variant)&(df.method=='binary')&(df.alpha==alpha)].iloc[0] if alpha else base
                paired.append(dict(task=task,seed=seed,method=method,alpha=alpha,reduced_vs_original_macro_delta_pp=100*(b.macro-a.macro),structure_vs_nohyper_reduced_delta_pp=100*(b.macro-base.macro),structure_vs_binary_reduced_delta_pp=100*(b.macro-binary.macro)))
pd.DataFrame(paired).to_csv(R/'paired_effects.csv',index=False)

fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
for ax,task in zip(axes,rp.TASKS):
    part=df[(df.task==task)&(df.method=='baseline')]
    for variant in rp.SCALES:
        x=part[part.variant==variant].sort_values('seed')
        ax.plot(x.seed,100*x.macro,marker='o',label=variant)
    ax.set_title(task);ax.set_xlabel('seed');ax.set_ylabel('Target Macro-F1 (%)');ax.set_xticks([0,1,2]);ax.legend()
fig.savefig(R/'compensation_seedwise.png',dpi=150);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(16,5),layout='constrained')
for ax,task in zip(axes,rp.TASKS):
    part=agg[(agg.task==task)&(agg.variant=='reduced')].copy()
    part['condition']=part.method+' '+part.alpha.astype(str)
    ax.bar(part.condition,100*part.macro_mean,yerr=100*part.macro_std,capsize=4)
    ax.set_title(task+' reduced compensation');ax.set_ylabel('Macro-F1 mean ± sample SD (%)');ax.tick_params(axis='x',rotation=45)
fig.savefig(R/'structure_three_seed.png',dpi=150);plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
for j,task in enumerate(rp.TASKS):
    for i,variant in enumerate(rp.SCALES):
        part=pc[(pc.task==task)&(pc.variant==variant)&(pc.method=='baseline')]
        means=part.groupby('c').recall.mean();stds=part.groupby('c').recall.std()
        axes[i,j].bar(means.index,means.values,yerr=stds.values,capsize=4)
        axes[i,j].set_ylim(0,1.05);axes[i,j].set_title(task+' '+variant);axes[i,j].set_ylabel('Recall mean ± SD')
fig.savefig(R/'class_recall_three_seed.png',dpi=150);plt.close(fig)
(R/'verification.json').write_text(json.dumps(dict(new_training_runs=8,reused_seed0_models=4,total_models=12,evaluation_paths=108,seeds=[0,1,2],epochs=200,all_checkpoint_or_prior_E34_replays=True,independent_sklearn_metric_checks=True,checks=checks,replicate_sha256=rp.file_hash(rp.__file__)),indent=2))

def pct(mean,std): return f'{100*mean:.2f} ± {100*std:.2f}'
lines=['# E35 三种子复核结果','“均值 ± 标准差”表示seed 0/1/2三次独立初始化的平均值及样本标准差，不是置信区间。seed0复用E34已核验模型，seed1/2为本批从头训练。目标标签只在固定200轮后评价。','## 无超图补偿对照：目标Macro-F1（%）','|方向|原补偿系数1|补偿系数0.1|配对差值均值（百分点）|','|---|---:|---:|---:|']
for task in rp.TASKS:
    a=agg[(agg.task==task)&(agg.variant=='original')&(agg.method=='baseline')].iloc[0];b=agg[(agg.task==task)&(agg.variant=='reduced')&(agg.method=='baseline')].iloc[0]
    delta=pd.DataFrame(paired);delta=delta[(delta.task==task)&(delta.method=='baseline')].reduced_vs_original_macro_delta_pp
    lines.append(f"|{task}|{pct(a.macro_mean,a.macro_std)}|{pct(b.macro_mean,b.macro_std)}|{delta.mean():+.2f} ± {delta.std():.2f}|")
lines.extend(['## 补偿0.1下的结构对照：目标Macro-F1（%）','|方向|结构|权重|均值 ± 标准差|相对无超图均值|相对仅原边均值|','|---|---|---:|---:|---:|---:|'])
pe=pd.DataFrame(paired)
for task in rp.TASKS:
    for method in METHODS:
        for alpha in ALPHAS[method]:
            a=agg[(agg.task==task)&(agg.variant=='reduced')&(agg.method==method)&(agg.alpha==alpha)].iloc[0]
            e=pe[(pe.task==task)&(pe.method==method)&(pe.alpha==alpha)]
            lines.append(f"|{task}|{method}|{alpha:g}|{pct(a.macro_mean,a.macro_std)}|{e.structure_vs_nohyper_reduced_delta_pp.mean():+.2f}|{e.structure_vs_binary_reduced_delta_pp.mean():+.2f}|")
lines.extend(['## 限制','三种子中的seed0及方向/系数来自E34观察，仍不是全新盲测。只覆盖两个有意选择的方向。不能用目标分数选择补偿或融合权重。多成员超边必须超过仅原边才可归因于成员构群。完整逐seed、逐类和配对表见CSV；中文解释见实验分析.md。未提交或推送Git。'])
(R/'实验结果.md').write_text('\n'.join(lines),encoding='utf8')
print(agg.to_string(index=False));print(pd.DataFrame(paired).to_string(index=False))
