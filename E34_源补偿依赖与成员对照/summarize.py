"""Verify completed E34 checkpoints, independent metrics and post-hoc audit."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.preprocessing import normalize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import study as st

R=st.ROOT
rows=[];classes=[];source_rows=[];checks=[];norms=[];audit=[];training=[];branch_audit=[]

def metrics(y,z,k):
    assert np.isfinite(z).all()
    p=torch.softmax(torch.from_numpy(z.astype('float64')),dim=1).numpy()
    assert np.allclose(p.sum(1),1.) and (p>=0).all()
    pred=p.argmax(1)
    cm=np.bincount(y*k+pred,minlength=k*k).reshape(k,k)
    tp=np.diag(cm)
    rec=np.divide(tp,cm.sum(1),out=np.zeros(k),where=cm.sum(1)>0)
    prec=np.divide(tp,cm.sum(0),out=np.zeros(k),where=cm.sum(0)>0)
    f=np.divide(2*tp,cm.sum(0)+cm.sum(1),out=np.zeros(k),where=(cm.sum(0)+cm.sum(1))>0)
    sk=precision_recall_fscore_support(y,pred,labels=np.arange(k),zero_division=0)
    assert np.allclose(prec,sk[0]) and np.allclose(rec,sk[1]) and np.allclose(f,sk[2])
    assert abs(f.mean()-f1_score(y,pred,average='macro',labels=np.arange(k),zero_division=0))<1e-12
    assert abs(cm.trace()/len(y)-accuracy_score(y,pred))<1e-12
    return cm,prec,rec,f

for task in st.TASKS:
    p,s,t,g,rebuilt=st.data(task)
    identities=[]
    operators=st.operators(p,t)
    for variant,scale in st.SCALES.items():
        dest=R/task/variant
        d=np.load(dest/'outputs.npz')
        identity=json.loads((dest/'protocol.json').read_text())
        identities.append(identity)
        enc,clf,initial=st.model(g,rebuilt,scale)
        ckpath=st.OLD/task/'checkpoint_0200.pt' if variant=='original' else dest/'checkpoint_0200.pt'
        ck=torch.load(ckpath,weights_only=False)
        assert ck['epoch']==200 and len(ck['history'])==200
        training.extend(dict(task=task,variant=variant,**v) for v in ck['history'])
        assert {int(v['step']) for v in ck['optimizer']['state'].values()}=={200}
        assert identity['run_sha256']==st.sha(st.__file__)
        assert initial==identity['initial_parameters_sha256']
        assert identity['source_indices_sha256']==st.m.tensor_hash(s['indices'])
        if variant!='original':
            assert ck['identity']==identity
        enc.load_state_dict(ck['encoder']);clf.load_state_dict(ck['classifier'])
        enc.eval();clf.eval()
        with torch.no_grad():
            z=clf(enc(g['target_x'],g['target_edges'],'target',False,'cpu')).numpy()
            assert np.array_equal(z,d['global_logits'])
            for kind,b in operators.items():
                assert np.array_equal(st.hyper_logits(enc,clf,b),d[kind])
            for comp in [True,False]:
                sg=enc(g['source_x'],g['source_edges'],'source',comp,'cpu')
                sl=enc(g['source_x'],g['source_edges'],'source',comp,'cpu',use_ppmi=False)
                z=clf(sg).numpy()
                assert np.array_equal(z,d['source_'+str(comp)])
                branch_audit.append(dict(task=task,variant=variant,domain='source',compensation_enabled=comp,mean_local_global_cosine=float(torch.nn.functional.cosine_similarity(sl,sg,dim=1).mean())))
            tg=enc(g['target_x'],g['target_edges'],'target',False,'cpu')
            tl=enc(g['target_x'],g['target_edges'],'target',False,'cpu',use_ppmi=False)
            branch_audit.append(dict(task=task,variant=variant,domain='target',compensation_enabled=False,mean_local_global_cosine=float(torch.nn.functional.cosine_similarity(tl,tg,dim=1).mean())))
            projected=torch.sparse.mm(enc.features['source'],enc.conv_layers[0].weight)
            signal=torch.sparse.mm(enc.ops[('source',True)],projected)+enc.conv_layers[0].bias
            norms.append(dict(task=task,variant=variant,first_signal_norm=float(signal.norm(dim=1).mean()),first_effective_compensation_norm=float((scale*enc.compensation_layers[0].compensation).norm(dim=1).mean())))
        checks.append(dict(task=task,variant=variant,epoch=200,source_indices_match=True,initial_hash_match=True,target_and_hyper_logits_exact_replay=True))
        k=len(s['full_counts']);y=d['target_y'];counts=d['source_counts']
        assert np.array_equal(y,t['y'].numpy())
        for comp in [True,False]:
            cm,prec,rec,f=metrics(s['y'].numpy(),d['source_'+str(comp)],k)
            source_rows.append(dict(task=task,variant=variant,compensation_enabled=comp,accuracy=cm.trace()/cm.sum(),macro=f.mean(),recalls=rec.tolist()))
        for kind,a in [('baseline',0.)]+[(kind,a) for kind in st.KINDS for a in [.1,.25]]:
            logits=d['global_logits'].astype('float64')
            if a:
                logits=(1-a)*logits+a*d[kind].astype('float64')
            cm,prec,rec,f=metrics(y,logits,k)
            rows.append(dict(task=task,variant=variant,scale=scale,method=kind,alpha=a,accuracy=cm.trace()/cm.sum(),macro=f.mean(),source_tail_recall=rec[counts<counts.mean()].mean(),target_tail_recall=rec[cm.sum(1)<len(y)/k].mean(),max_prediction=cm.sum(0).max()/len(y)))
            for c in range(k):
                classes.append(dict(task=task,variant=variant,method=kind,alpha=a,c=c,source_count=counts[c],source_tail=bool(counts[c]<counts.mean()),target_tail=bool(cm.sum(1)[c]<len(y)/k),precision=prec[c],recall=rec[c],f1=f[c],support=cm.sum(1)[c],predicted=cm.sum(0)[c]))
    assert len({v['initial_parameters_sha256'] for v in identities})==1
    assert len({v['source_indices_sha256'] for v in identities})==1
    assert len({tuple(v['anchor_hashes']) for v in identities})==1
    # Labels only used here for an after-training diagnostic, never member selection.
    coo=t['x'].coalesce()
    x=normalize(sp.csr_matrix((coo.values().numpy(),coo.indices().numpy()),shape=coo.shape))
    pool=np.load(st.OLD/'prepared'/(p['target']+'_pool.npz'))['pool']
    selections=dict(top5=pool[:,:5],random10=np.take_along_axis(pool,np.argsort(np.random.default_rng(819).random(pool.shape),axis=1)[:,:5],axis=1),coherent10=np.load(R/'prepared'/(p['target']+'_coherent10_members.npz'))['members'][:,1:])
    y=t['y'].numpy()
    for kind,chosen in selections.items():
        center_cos=[];pair_cos=[]
        for i,row in enumerate(chosen):
            idx=np.r_[i,row];cos=(x[idx]@x[idx].T).toarray()
            center_cos.append(cos[0,1:].mean())
            pair_cos.append(cos[np.triu_indices(6,1)].mean())
        same=(y[chosen]==y[:,None]).mean(1)
        overlap=np.asarray([len(set(row)&set(pool[i,:5]))/5 for i,row in enumerate(chosen)])
        audit.append(dict(task=task,method=kind,n_centers=len(chosen),unique_added_groups=len({tuple(sorted((i,*map(int,row)))) for i,row in enumerate(chosen)}),unique_nodes_in_added_groups=len(set(np.r_[np.arange(len(chosen)),chosen.flatten()].tolist())),mean_member_overlap_with_top5=float(overlap.mean()),same_member_set_fraction=float((overlap==1).mean()),mean_center_cosine=float(np.mean(center_cos)),mean_pairwise_cosine=float(np.mean(pair_cos)),posthoc_same_label_fraction=float(same.mean()),posthoc_by_center_class={str(c):float(same[y==c].mean()) for c in np.unique(y)}))

df=pd.DataFrame(rows);pc=pd.DataFrame(classes);sf=pd.DataFrame(source_rows);nf=pd.DataFrame(norms)
assert len(df)==54 and len(checks)==6
df.to_csv(R/'metrics.csv',index=False);pc.to_csv(R/'classes.csv',index=False)
sf.to_csv(R/'source_fit.csv',index=False);nf.to_csv(R/'component_norms.csv',index=False)
pd.DataFrame(branch_audit).to_csv(R/'branch_alignment.csv',index=False)
training_df=pd.DataFrame(training)
training_df.to_csv(R/'training_history.csv',index=False)
(R/'member_audit.json').write_text(json.dumps(audit,indent=2))
ef=[]
for row in df.itertuples():
    base=df[(df.task==row.task)&(df.variant==row.variant)&(df.method=='baseline')].iloc[0]
    orig=df[(df.task==row.task)&(df.variant=='original')&(df.method=='baseline')].iloc[0]
    ef.append(dict(task=row.task,variant=row.variant,method=row.method,alpha=row.alpha,within_variant_macro_delta_pp=100*(row.macro-base['macro']),vs_original_macro_delta_pp=100*(row.macro-orig['macro'])))
pd.DataFrame(ef).to_csv(R/'effects.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(15,5),layout='constrained')
for ax,task in zip(axes,st.TASKS):
    part=df[df.task==task].copy();part['condition']=part.method+' '+part.alpha.astype(str)
    (part.pivot(index='condition',columns='variant',values='macro')*100).plot.bar(ax=ax,rot=45,title=task)
    ax.set_ylabel('Target Macro-F1 (%)')
fig.savefig(R/'comparison.png',dpi=150);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(14,4),layout='constrained')
for ax,task in zip(axes,st.TASKS):
    training_df[training_df.task==task].pivot(index='epoch',columns='variant',values='loss').plot(ax=ax,title=task)
    ax.set_ylabel('CE+CB+CD training loss')
fig.savefig(R/'training_loss.png',dpi=150);plt.close(fig)
fig,axes=plt.subplots(2,3,figsize=(16,9),layout='constrained')
for j,variant in enumerate(st.SCALES):
    for i,task in enumerate(st.TASKS):
        part=pc[(pc.task==task)&(pc.variant==variant)].copy();part['condition']=part.method+' '+part.alpha.astype(str)
        part.pivot(index='c',columns='condition',values='recall').plot.bar(ax=axes[i,j],title=task+' '+variant,legend=(i==0 and j==0),rot=0)
        axes[i,j].set_ylim(0,1.05)
fig.savefig(R/'class_recall.png',dpi=150);plt.close(fig)
fig,axes=plt.subplots(2,3,figsize=(16,9),layout='constrained')
for j,variant in enumerate(st.SCALES):
    for i,task in enumerate(st.TASKS):
        part=pc[(pc.task==task)&(pc.variant==variant)].copy();part['condition']=part.method+' '+part.alpha.astype(str)
        part.pivot(index='c',columns='condition',values='predicted').plot.bar(ax=axes[i,j],title=task+' '+variant,legend=(i==0 and j==0),rot=0)
fig.savefig(R/'prediction_distribution.png',dpi=150);plt.close(fig)
verification=dict(new_training_runs=4,reused_training_runs=2,evaluation_paths=54,seed=0,epochs=200,independent_sklearn_checks=True,paired_initial_source_and_anchors=True,checkpoints=checks,study_sha256=st.sha(st.__file__))
pairing=json.loads((R/'pairing_verification.json').read_text())
assert len(pairing)==2 and all(v['first_loss_exact'] for v in pairing)
verification['original_first_training_loss_exact_replay']=True
(R/'verification.json').write_text(json.dumps(verification,indent=2))
names={'original':'原补偿1','reduced':'补偿0.1','disabled':'关闭补偿'}
methods={'baseline':'无超图','binary':'仅原边','top5':'Top5','random10':'池内随机5','coherent10':'组内相似贪心5'}
lines=['# E34 固定预算实验结果','2026-11-20，4次新训练及2次E33检查点重放，源IF10，seed0，每次200轮。以下完整报告全部预设配置，未使用目标标签挑选参数/轮次/种子。补偿系数作用于两层源节点专属向量；超图只作用于末轮目标预测路径。','## 补偿重训：无超图结果','|方向|补偿方案|目标Accuracy %|目标Macro-F1 %|源尾类目标召回 %|','|---|---|---:|---:|---:|']
for row in df[df.method=='baseline'].itertuples():
    lines.append(f'|{row.task}|{names[row.variant]}|{100*row.accuracy:.2f}|{100*row.macro:.2f}|{100*row.source_tail_recall:.2f}|')
lines.extend(['## 全部成员选择对照','|方向|补偿|结构|目标超图权重|Accuracy %|Macro-F1 %|源尾类目标召回 %|','|---|---|---|---:|---:|---:|---:|'])
for row in df.itertuples():
    lines.append(f'|{row.task}|{names[row.variant]}|{methods[row.method]}|{row.alpha:g}|{100*row.accuracy:.2f}|{100*row.macro:.2f}|{100*row.source_tail_recall:.2f}|')
lines.extend(['## 源训练集拟合辅助诊断','这里不是验证集成绩。“临时移除”作用于同一训练后模型，仅诊断依赖；不能替代重新训练。','|方向|训练补偿方案|源推理是否含补偿|源训练Accuracy %|源训练Macro-F1 %|','|---|---|---|---:|---:|'])
for row in sf.itertuples():
    lines.append(f'|{row.task}|{names[row.variant]}|{row.compensation_enabled}|{100*row.accuracy:.2f}|{100*row.macro:.2f}|')
lines.extend(['## 无超图逐类召回','|方向|方案|类别顺序召回 %|','|---|---|---|'])
for task in st.TASKS:
    for variant in st.SCALES:
        part=pc[(pc.task==task)&(pc.variant==variant)&(pc.method=='baseline')].sort_values('c')
        lines.append('|'+task+'|'+names[variant]+'|'+'/'.join(f'{100*x:.2f}' for x in part.recall)+'|')
lines.extend(['## 成员构建审计（标签只作事后报告）','Airport的度数独热编码产生大量相似度并列，贪心与Top5实际成员及算子完全相同，此方向不能检验两种选法的差别。Twitch上两者成员重合约64%，实际算子不同。','|方向|成员规则|平均中心余弦|平均组内两两余弦|成员与中心同类比例|与Top5平均成员重合|','|---|---|---:|---:|---:|---:|'])
for row in audit:
    lines.append(f"|{row['task']}|{methods[row['method']]}|{row['mean_center_cosine']:.4f}|{row['mean_pairwise_cosine']:.4f}|{row['posthoc_same_label_fraction']:.4f}|{row['mean_member_overlap_with_top5']:.4f}|")
lines.extend(['## 证据和限制','源索引、初始化、锚点哈希配对一致；原补偿首步损失与E33完全一致；200轮模型恢复后目标及全部超图logits逐元素一致；概率/混淆矩阵/逐类P/R/F1独立复算并与sklearn一致。','本批复用E33非负PPMI及完整源计数协议，是ImGDA风格修订实现，不能与论文数字直接排名。单种子、两个有意选取的代表方向，不证明普遍性或显著性。补偿缩放同时影响有效初始化、梯度和正则，不能唯一归因。成员规则仍是输入相似度启发式，尚未学习成员。没有端到端超图训练。Airport目标近似均衡，源尾类按源IF10采样计数定义；Twitch源尾类True是德国目标多数类，另见classes.csv中的target_tail字段。','中文分析另见实验分析.md；逐类P/R/F1/支持和预测数量见classes.csv；配对效应见effects.csv；全套核验见verification.json与pairing_verification.json。未提交或推送Git。'])
(R/'实验结果.md').write_text('\n'.join(lines),encoding='utf8')
print(df.to_string(index=False));print(sf.to_string(index=False));print(nf.to_string(index=False))
