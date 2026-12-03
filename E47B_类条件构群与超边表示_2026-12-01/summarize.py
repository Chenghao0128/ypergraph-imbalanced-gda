"""Posthoc evaluation only after all predeclared E47B runs are sealed."""
from pathlib import Path
import csv,datetime,hashlib,json,sys,importlib.util
import numpy as np
import torch
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix,f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent;REPO=ROOT.parent;S=ROOT/'summary'
TASKS=['airport_usa_to_airport_europe','twitch_es_to_twitch_de'];LABELS=['Airport US→EU','Twitch ES→DE']
V=['baseline','binary','top5_linear','rule_linear','top5_edge','rule_edge','random5_linear','matched_linear','matched_edge','top5_node']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):
    assert not p.exists(),str(p);p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def csvwrite(p,rs):
    assert not p.exists(),str(p)
    with open(p,'w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def select(rs,**kw):return [r for r in rs if all(str(r[k])==str(v) for k,v in kw.items())]
def avg(rs,k):return float(np.mean([float(r[k]) for r in rs]))
def stat(rs,k,scale=100):
    values=np.array([float(r[k])*scale for r in rs]);return f'{values.mean():.2f}±{values.std(ddof=1):.2f}'
def table(rs):
    ks=list(rs[0]);return '|'+ '|'.join(ks)+'|\n|'+'|'.join(['---']*len(ks))+'|\n'+''.join('|'+ '|'.join(str(r[k]) for k in ks)+'|\n' for r in rs)

def evaluate():
    train=read(ROOT/'training_manifest.json');assert train['units']==60 and train['target_labels_read'] is False
    for fn,h in train['files'].items():assert sha(ROOT/fn)==h,fn
    S.mkdir(exist_ok=True);assert not (S/'verification.json').exists()
    metrics=[];classes=[];distributions=[];verify=[];pure=[];histories=[];identities=[];message=[]
    prep=read(ROOT/'preparation_manifest.json');assert prep['code_sha256']==sha(ROOT/'run.py')
    sourcecounts=read(ROOT/'source_counts.json')
    spec=importlib.util.spec_from_file_location('e47b_execution',ROOT/'run.py');execution=importlib.util.module_from_spec(spec);spec.loader.exec_module(execution)
    e40,m=execution.modules()
    source_state={}
    for task,label in zip(TASKS,LABELS):
        target='airport_europe' if task.startswith('airport') else 'twitch_de'
        original=next(REPO.glob('E33_*'))/'prepared'/f'{target}_full.pt'
        exports=read(REPO/'E47A_封账复核_2026-11-30'/'export_manifest.json')
        expected=exports['inputs'][str(Path('inputs')/f'{task}.pt')]['target_original_sha256'];assert sha(original)==expected
        y=torch.load(original,weights_only=False)['y'].numpy();C=int(y.max())+1
        for seed in range(3):
            prepared=ROOT/'prepared'/task/f'seed{seed}';meta=read(prepared/'manifest.json')
            members={d:np.load(prepared/f'{d}_members.npz') for d in ['source','target']}
            indices=[];basehash=[];extra_hash=[];anchorhash=[]
            s_y=None
            for variant in V:
                d=ROOT/task/f'{variant}_seed{seed}';pr=read(d/'protocol.json');complete=read(d/'complete.json');o=np.load(d/'predictions_no_target.npz');sy=o['source_y'];s_y=sy
                assert pr['source_indices_sha256']==hashlib.sha256(o['source_indices'].tobytes()).hexdigest()
                indices.append(pr['source_indices_sha256']);basehash.append(pr['base_parameter_hash']);extra_hash.append(pr['extra_initial_hash']);anchorhash.append(pr['anchors_sha256'])
                logits=o['target_logits'];assert len(logits)==len(y);prob=torch.softmax(torch.from_numpy(logits),1).numpy();pred=prob.argmax(1)
                # Replay every final checkpoint independently of saved prediction files.
                ss,tt,gg,encoder,classifier,extra,BB,anchors,mode=execution.setup(task,seed,variant,e40,m)
                checkpoint=torch.load(d/'checkpoint_0050.pt',weights_only=False);assert checkpoint['epoch']==50
                encoder.load_state_dict(checkpoint['encoder']);classifier.load_state_dict(checkpoint['classifier']);extra.load_state_dict(checkpoint['extra'])
                encoder.eval();classifier.eval();extra.eval()
                with torch.no_grad():
                    zz=encoder(gg['target_x'],gg['target_edges'],'target',False,'cpu') if variant=='baseline' else execution.representation(encoder,BB['target'],'target',extra,mode)
                    replay=classifier(zz).numpy()
                replay_error=float(np.abs(replay-logits).max());assert replay_error<1e-6
                assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1,atol=1e-6)
                p,r,f,support=precision_recall_fscore_support(y,pred,labels=range(C),zero_division=0);cm=confusion_matrix(y,pred,labels=range(C))
                tp=cm.diagonal();mp=np.divide(tp,cm.sum(0),out=np.zeros(C,dtype=float),where=cm.sum(0)>0);mr=tp/cm.sum(1);mf=np.divide(2*mp*mr,mp+mr,out=np.zeros(C),where=mp+mr>0)
                assert np.allclose(p,mp) and np.allclose(r,mr) and np.allclose(f,mf)
                assert abs(mf.mean()-f1_score(y,pred,average='macro'))<1e-12
                source_pred=o['source_logits'].argmax(1);source_mf=f1_score(sy,source_pred,average='macro');tail=int(np.bincount(sy).argmin())
                metrics.append(dict(task=task,seed=seed,variant=variant,accuracy=accuracy_score(y,pred),macro_f1=float(f.mean()),tail_class=tail,tail_recall=float(r[tail]),worst_class_recall=float(r.min()),zero_recall_classes=int((r==0).sum()),max_prediction_fraction=float(np.bincount(pred,minlength=C).max()/len(y)),source_macro_f1=source_mf))
                for c in range(C):
                    classes.append(dict(task=task,seed=seed,variant=variant,cls=c,precision=float(p[c]),recall=float(r[c]),f1=float(f[c]),support=int(support[c])))
                    distributions.append(dict(task=task,seed=seed,variant=variant,cls=c,true_fraction=float((y==c).mean()),predicted_fraction=float((pred==c).mean())))
                verify.append(dict(task=task,seed=seed,variant=variant,softmax_max_sum_error=float(np.abs(prob.sum(1)-1).max()),manual_sklearn_match=True,checkpoint_replay_max_error=replay_error,confusion_matrix=cm.tolist(),checkpoint_sha256=complete['checkpoint_sha256']))
                print('EVALUATED_AND_REPLAYED',task,seed,variant,flush=True)
                histories.extend(dict(task=task,seed=seed,variant=variant,**row) for row in read(d/'history.json'))
                for dom,items in read(d/'message_statistics.json').items():
                    if dom not in ['source','target']:continue
                    for layer,values in items.items():message.append(dict(task=task,seed=seed,variant=variant,domain=dom,layer=layer,**values))
            assert len(set(indices))==len(set(basehash))==len(set(extra_hash))==1
            assert all(a==anchorhash[0] for a in anchorhash)
            assert read(ROOT/task/f'top5_edge_seed{seed}'/'protocol.json')['extra_trainable_parameters']==read(ROOT/task/f'top5_node_seed{seed}'/'protocol.json')['extra_trainable_parameters']
            identities.append(dict(task=task,seed=seed,base_parameter_hash=basehash[0],source_indices_sha256=indices[0],initial_modules_equal=True,anchors_equal=True,parameter_count_edge_node_equal=True))
            for domain,yy in [('source',s_y),('target',y)]:
                arrays=members[domain];assert np.array_equal((arrays['rule']>=0).sum(1),(arrays['matched']>=0).sum(1))
                for kind in arrays.files:
                    mm=arrays[kind];n=len(mm);assert n==len(yy)
                    for i,row in enumerate(mm):
                        valid=row[row>=0];assert len(valid)==len(set(valid)) and i not in valid and ((valid>=0)&(valid<n)).all()
                    for c in list(range(C))+[-1]:
                        centers=np.arange(n) if c==-1 else np.flatnonzero(yy==c)
                        counts=(mm[centers]>=0).sum(1);accepted=centers[counts>0]
                        pairs=[(i,int(j)) for i in accepted for j in mm[i] if j>=0]
                        same=np.array([yy[i]==yy[j] for i,j in pairs],dtype=float)
                        groups=[all(yy[i]==yy[j] for j in mm[i] if j>=0) for i in accepted]
                        pure.append(dict(task=task,seed=seed,domain=domain,kind=kind,cls=c,centers=len(centers),accepted_centers=len(accepted),acceptance_rate=len(accepted)/len(centers),pairs=len(pairs),same_class_rate=float(same.mean()) if len(same) else '',pure_group_rate=float(np.mean(groups)) if groups else '',zero_member_centers=int((counts==0).sum()),mean_members=float(counts.mean())))
            # Validate source/target H group counts and all prepared hashes against frozen preparation manifest.
            for name,h in prep['units'][f'{task}_seed{seed}']['files'].items():assert sha(prepared/name)==h
            for domain in ['source','target']:
                a=meta['matrices'][domain+'_rule'];b=meta['matrices'][domain+'_matched']
                assert a['added_groups']==b['added_groups'] and a['total_groups']==b['total_groups']
    assert len(metrics)==60 and len(identities)==6
    paired=[]
    comparisons=[('member_linear','rule_linear','top5_linear'),('member_edge','rule_edge','top5_edge'),('operator_top5','top5_edge','top5_linear'),('operator_rule','rule_edge','rule_linear'),('reliability_linear','rule_linear','matched_linear'),('reliability_edge','rule_edge','matched_edge'),('edge_vs_node','top5_edge','top5_node'),('top5_vs_random','top5_linear','random5_linear'),('rule_edge_vs_baseline','rule_edge','baseline'),('rule_linear_vs_baseline','rule_linear','baseline')]
    for task in TASKS:
        for seed in range(3):
            rs=select(metrics,task=task,seed=seed);by={r['variant']:r for r in rs}
            for name,a,b in comparisons:
                paired.append(dict(task=task,seed=seed,comparison=name,variant_a=a,variant_b=b,macro_f1_difference_pp=100*(by[a]['macro_f1']-by[b]['macro_f1']),tail_recall_difference_pp=100*(by[a]['tail_recall']-by[b]['tail_recall']),max_prediction_fraction_difference_pp=100*(by[a]['max_prediction_fraction']-by[b]['max_prediction_fraction'])))
            paired.append(dict(task=task,seed=seed,comparison='factorial_interaction',variant_a='(rule_edge-rule_linear)',variant_b='(top5_edge-top5_linear)',macro_f1_difference_pp=100*((by['rule_edge']['macro_f1']-by['rule_linear']['macro_f1'])-(by['top5_edge']['macro_f1']-by['top5_linear']['macro_f1'])),tail_recall_difference_pp=100*((by['rule_edge']['tail_recall']-by['rule_linear']['tail_recall'])-(by['top5_edge']['tail_recall']-by['top5_linear']['tail_recall'])),max_prediction_fraction_difference_pp=100*((by['rule_edge']['max_prediction_fraction']-by['rule_linear']['max_prediction_fraction'])-(by['top5_edge']['max_prediction_fraction']-by['top5_linear']['max_prediction_fraction']))))
    means=[]
    for task in TASKS:
        for variant in V:
            rs=select(metrics,task=task,variant=variant);row=dict(task=task,variant=variant,n=3)
            for key in ['accuracy','macro_f1','tail_recall','worst_class_recall','max_prediction_fraction','source_macro_f1']:
                values=np.array([r[key] for r in rs]);row[key+'_mean']=float(values.mean());row[key+'_sd']=float(values.std(ddof=1))
            means.append(row)
    for name,rs in [('metrics_seedwise.csv',metrics),('metrics_three_seed.csv',means),('classes_seedwise.csv',classes),('prediction_distribution.csv',distributions),('paired_effects.csv',paired),('posthoc_target_truth_and_source_support.csv',pure),('training_history.csv',histories),('identity_checks.csv',identities),('message_statistics.csv',message)]:csvwrite(S/name,rs)
    figures(metrics,classes,distributions,paired,pure,histories)
    write(S/'verification.json',dict(status='complete',completed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
      trained_units=60,expected_units=60,epochs_per_unit=50,all_probabilities_finite_and_normalized=True,manual_sklearn_metrics_agree=True,
      trained_predictions_sealed_before_target_truth=True,training_manifest_sha256=sha(ROOT/'training_manifest.json'),training_completed_at=train['completed_at'],
      target_truth_used_for_selection=False,member_counts_and_accepted_centers_matched=True,actual_H_group_counts_matched=True,
      all_members_legal_unique_nonself=True,prepared_artifacts_sha_unchanged=True,shared_backbone_source_indices_anchors_and_initial_extra_modules_match=True,
      edge_node_parameter_counts_match=True,checks=verify,source_calibration_is_postfit_not_independent=True,
      different_from_legacy='center-identified added groups are not deduplicated; new RNG protocol; no historical results used as paired controls',
      caveats=['2 tasks/3 seeds; no statistical significance claim','backbone saw all source labels before calibration split','no parameter-matched rule_node arm','no strict general ordinary-graph expressivity comparison'],code_sha256=sha(__file__)))
    reports(metrics,classes,paired,pure,means)
    write(S/'delivery_manifest.json',dict(created_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),files={p.name:sha(p) for p in S.iterdir() if p.is_file()},run_sha256=sha(ROOT/'run.py'),plan_sha256=sha(ROOT/'实验方案.md')))
    print('E47B_EVALUATION_COMPLETE',flush=True)
    for t in TASKS:
        print('TASK',t)
        for v in V:print(v,stat(select(metrics,task=t,variant=v),'macro_f1'), 'tail',stat(select(metrics,task=t,variant=v),'tail_recall'))

def figures(metrics,classes,dist,paired,pure,history):
    fig,axes=plt.subplots(1,2,figsize=(17,5))
    for ax,t,label in zip(axes,TASKS,LABELS):
        for i,v in enumerate(V):
            xs=[r['macro_f1']*100 for r in select(metrics,task=t,variant=v)]
            ax.bar(i,np.mean(xs),yerr=np.std(xs,ddof=1),color='#267e95' if v.startswith('rule') else '#b4bdc7');ax.scatter([i]*3,xs,c='black',s=13)
        ax.set_xticks(range(len(V)),V,rotation=45,ha='right');ax.set_title(label);ax.set_ylabel('Target Macro-F1 (%)');ax.grid(axis='y',alpha=.2)
    fig.suptitle('E47B: fixed epoch 50, paired initial backbone and view RNG');fig.tight_layout();fig.savefig(S/'main_comparison.png',dpi=160);plt.close(fig)
    for kind,key,rs,filename in [('Recall','recall',classes,'class_recall.png'),('Predicted fraction','predicted_fraction',dist,'prediction_distribution.png')]:
        fig,axes=plt.subplots(1,2,figsize=(12,7))
        for ax,t,label in zip(axes,TASKS,LABELS):
            C=4 if t.startswith('airport') else 2;matrix=np.array([[avg(select(rs,task=t,variant=v,cls=c),key) for c in range(C)] for v in V])
            im=ax.imshow(matrix,vmin=0,vmax=1,cmap='YlGnBu',aspect='auto')
            for i in range(len(V)):
                for j in range(C):ax.text(j,i,f'{100*matrix[i,j]:.1f}',ha='center',va='center',color='white' if matrix[i,j]>.55 else 'black',fontsize=9)
            ax.set_xticks(range(C),[f'Class {c}' for c in range(C)]);ax.set_yticks(range(len(V)),V);ax.set_title(label+' — '+kind);fig.colorbar(im,ax=ax,fraction=.04)
        fig.suptitle('Three-seed mean (%) — POSTHOC, not for selection');fig.tight_layout();fig.savefig(S/filename,dpi=160);plt.close(fig)
    names=['member_linear','member_edge','operator_top5','operator_rule','reliability_linear','reliability_edge','edge_vs_node','factorial_interaction']
    fig,axes=plt.subplots(1,2,figsize=(16,5))
    for ax,t,label in zip(axes,TASKS,LABELS):
        for i,name in enumerate(names):
            rs=select(paired,task=t,comparison=name);xs=[r['macro_f1_difference_pp'] for r in rs];ax.bar(i,np.mean(xs),yerr=np.std(xs,ddof=1));ax.scatter([i]*3,xs,c='black',s=12)
        ax.set_xticks(range(len(names)),names,rotation=45,ha='right');ax.axhline(0,c='black',lw=.7);ax.set_title(label);ax.set_ylabel('Paired Macro-F1 difference (pp)')
    fig.suptitle('Predeclared contrasts — three seeds, no significance claim');fig.tight_layout();fig.savefig(S/'paired_factorial_effects.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    for column,(t,label) in enumerate(zip(TASKS,LABELS)):
        C=4 if t.startswith('airport') else 2
        for ax,key,title in [(axes[0,column],'acceptance_rate','Source coverage'),(axes[1,column],'same_class_rate','Source purity among accepted pairs')]:
            for j,kind in enumerate(['top5','rule','matched']):
                vals=[]
                for c in range(C):
                    rs=select(pure,task=t,domain='source',kind=kind,cls=c);valid=[r for r in rs if r[key]!=''];vals.append(avg(valid,key) if valid else np.nan)
                ax.bar(np.arange(C)+(j-1)*.25,vals,.25,label=kind)
            ax.set_xticks(range(C));ax.set_ylim(0,1.04);ax.set_title(label+' — '+title);ax.legend(fontsize=8)
    fig.suptitle('Missing purity bar means no accepted pair; coverage must be read together');fig.tight_layout();fig.savefig(S/'source_class_support.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,4.5))
    for ax,t,label in zip(axes,TASKS,LABELS):
        for kind in ['top5','rule','matched','random5']:
            rs=select(pure,task=t,domain='target',kind=kind,cls=-1);valid=[r for r in rs if r['same_class_rate']!=''];ax.scatter([avg(rs,'acceptance_rate')],[avg(valid,'same_class_rate')] if valid else [np.nan],s=60,label=kind)
        ax.set_xlim(0,1.04);ax.set_ylim(0,1.04);ax.set_xlabel('Accepted-center fraction');ax.set_ylabel('Same-class rate among accepted pairs');ax.set_title(label);ax.legend()
    fig.suptitle('POSTHOC target truth — purity and coverage, NOT FOR SELECTION');fig.tight_layout();fig.savefig(S/'posthoc_target_truth_support.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,4.5))
    for ax,t,label in zip(axes,TASKS,LABELS):
        for v in V:
            ax.plot(range(1,51),[avg(select(history,task=t,variant=v,epoch=e),'loss') for e in range(1,51)],label=v)
        ax.set_title(label);ax.set_xlabel('Epoch');ax.set_ylabel('CE+CB+CD');ax.legend(fontsize=6,ncol=2)
    fig.tight_layout();fig.savefig(S/'training_curves.png',dpi=160);plt.close(fig)

def reports(metrics,classes,paired,pure,means):
    rows=[]
    for t,label in zip(TASKS,LABELS):
        for v in V:
            rs=select(metrics,task=t,variant=v);rows.append(dict(任务=label,配置=v,Accuracy=stat(rs,'accuracy'),MacroF1=stat(rs,'macro_f1'),尾类召回=stat(rs,'tail_recall'),最大预测类占比=stat(rs,'max_prediction_fraction')))
    effects=[]
    for t,label in zip(TASKS,LABELS):
        for name in sorted({r['comparison'] for r in paired}):
            rs=select(paired,task=t,comparison=name);effects.append(dict(任务=label,对照=name,差值pp=stat(rs,'macro_f1_difference_pp',1),逐种子='/'.join(f"{r['macro_f1_difference_pp']:+.2f}" for r in rs),正号数=sum(r['macro_f1_difference_pp']>0 for r in rs)))
    text='# E47B 实验结果\n\n日期：2026-12-01。60/60配置完成，每次固定50轮。全部目标预测先封存，再统一事后评价。三种子均值±样本标准差，百分数/百分点，不作显著性声明。\n\n'+table(rows)+'\n## 预注册配对效应\n\n'+table(effects)+'''
## 文件和协议

metrics_seedwise/three_seed、classes_seedwise、prediction_distribution、paired_effects、source_class_support（上级目录）与posthoc_target_truth_and_source_support、training_history、message_statistics、identity_checks提供对应CSV。图含主要指标、逐类召回、预测分布、因子/匹配对照、源逐类支持、目标事后支持及训练曲线。verification.json记录概率、独立手工/sklearn指标、混淆矩阵、哈希和配对核验。固定末轮Accuracy/Macro-F1、逐类Precision/Recall/F1全部复算。

源选择器使用冻结共同起点的共享无补偿局部预测、支持集原型与源校准阈值；全源预训练使校准不独立于骨干训练。没有目标阈值选择。所有新增组保留中心身份，同成员不同中心组不去重，与旧E43构图有所不同，不混合历史成绩作配对结论。

样本有限；缺rule_node独立参数对照，非线性组件属于已有思想，不宣称首创或普通图不可表达。Git未提交/推送，不自动扩展到反向任务。
'''
    (S/'实验结果.md').write_text(text,encoding='utf-8')
    paragraphs=['# E47B 实验分析\n\n本批检验成员规则与显式超边表示，未更改骨干/损失/训练预算；目标真值只在60次预测封存后用于评价。事实与解释分开。\n\n## 事实\n']
    for t,label in zip(TASKS,LABELS):
        def val(v,key='macro_f1'):return avg(select(metrics,task=t,variant=v),key)*100
        paragraphs.append(f"\n### {label}\n\n普通续训{val('baseline'):.2f}，二元边{val('binary'):.2f}，固定Top5线性{val('top5_linear'):.2f}，可拒绝线性{val('rule_linear'):.2f}，固定Top5显式超边{val('top5_edge'):.2f}，可拒绝显式超边{val('rule_edge'):.2f} Macro-F1。可拒绝显式超边尾类召回{val('rule_edge','tail_recall'):.2f}%，最大预测类占比{val('rule_edge','max_prediction_fraction'):.2f}%。\n")
        for name in ['member_linear','member_edge','operator_top5','operator_rule','reliability_linear','reliability_edge','edge_vs_node','factorial_interaction']:
            rs=select(paired,task=t,comparison=name);paragraphs.append(f"- {name}：{stat(rs,'macro_f1_difference_pp',1)}pp；逐种子"+'/'.join(f"{r['macro_f1_difference_pp']:+.2f}" for r in rs)+'。\n')
        C=4 if t.startswith('airport') else 2
        for c in range(C):
            rs=select(pure,task=t,domain='source',kind='rule',cls=c);vr=[r for r in rs if r['same_class_rate']!='']
            purity=f"{avg(vr,'same_class_rate')*100:.2f}%" if vr else '无有效成员对，不能记作100%纯度'
            paragraphs.append(f"\n源类{c}接纳中心比例{avg(rs,'acceptance_rate')*100:.2f}%，接纳对纯度{purity}。")
        tail=2 if t.startswith('airport') else 1
        tr=select(pure,task=t,domain='source',kind='rule',cls=tail)
        if avg(tr,'acceptance_rate')==0:paragraphs.append('\n\n最小源类完全失去新增群组支持，不能把整体纯度提高解释为尾类保护成功。')
        paragraphs.append('\n')
    paragraphs.append('''
## 解释与失败边界

上述配对效应是本批给定数据、共同起点和固定随机流下的干预比较；仅两任务、三种子，不作普适或显著性结论。成员规则若低于Top5，说明这套源校准和预测—原型筛选不足，不等于所有语义构群无效。规则若只与匹配随机相当，则支持“减少结构预算”的解释，不能宣称可靠成员筛选有独立贡献。超边非线性若不优于node对照，不能归因为群组特有信息；本批也未完成与一般普通图网络的表达能力比较。

成员接纳/纯度必须逐类与覆盖同时读；一个类别全部被拒绝时，纯度为空，不能补成高纯度。源校准门槛固定为经验类正确对比例0.8、>=3中心和>=10对，完全拒绝是预注册允许结果；本批没有看目标成绩降低门槛。源预训练骨干已见校准节点标签，校准不是严格独立泛化估计；中心—成员对相关，经验比例不是可信概率保证。共同错误的预测/原型、已形成的多数类偏置及关系在两域的变化均未被彻底排除。

新增群组保留中心身份，为rule与matched保证实际群组数量、每中心成员数和接纳中心完全相同；这一约定与旧set去重算子不同。源专属补偿仅在普通续训保留，结构路径无补偿，延续既有比较定义；因此普通续训与结构分支的差值也含训练路径差异，最严格的成员/算子归因应看四核心因子及匹配对照。

## 当前结论的边界

请依据前述全矩阵和逐种子效应判断是否支持假设，不以最高均值重新命名“最佳方法”。此批没有使用源先验JS自动开关，也没有额外引入类别平衡，因此无法归因为门控或平衡损失。显式群组MLP与残差是借鉴组件，单独不能当原创贡献。未自动启动反向Airport或新阈值扫描。

## 核验与交付

概率有限且行和1，手工与sklearn逐类/总体指标一致；各任务—种子骨干初始化、额外模块初始化、源索引与锚点一致，edge/node参数量相同，准备阶段成员和H数量匹配且冻结SHA不变。训练/准备进程读取限制禁止原始目标标签容器；目标y在全部训练封存后由独立评价读取。对应运行日志、checkpoint、成员、配置、CSV与图留在新目录。Git未提交/推送。
''')
    (S/'实验分析.md').write_text(''.join(paragraphs),encoding='utf-8')
    record='# 47B 类条件构群与显式超边表示\n\n2026-12-01。60次固定50轮训练完成，2任务×3种子×10配置。正式协议先冻结；无目标标签选择；成员/算子两个因素与必要归因对照，未自动扩展反向任务。\n\n'+table(rows)+'\n完整分析见[实验分析](../'+ROOT.name+'/summary/实验分析.md)，结果见[实验结果](../'+ROOT.name+'/summary/实验结果.md)，核验见[verification](../'+ROOT.name+'/summary/verification.json)。本批source校准为已预训练骨干的事后校准，非独立泛化估计；新增组保留中心身份，与历史set去重不同。Git未提交/推送。\n'
    recordpath=REPO/'实验记录'/'47B_类条件构群与超边表示.md';assert not recordpath.exists();recordpath.write_text(record,encoding='utf-8')
    p=REPO/'README.md';body=p.read_text(encoding='utf-8-sig');prefix='**E47B已完成（2026-12-01）：**2任务×3种子×10配置，共60次固定50轮。比较成员规则与显式超边表示，全部预测封存后统一评价；[结果]('+ROOT.name+'/summary/实验结果.md)、[中文分析]('+ROOT.name+'/summary/实验分析.md)、[核验]('+ROOT.name+'/summary/verification.json)。源校准不是独立骨干留出验证；未提交/推送Git，未自动扩展反向任务。\n\n'
    line,rest=body.split('\n',1);p.write_text(line+'\n\n'+prefix+rest,encoding='utf-8')

if __name__=='__main__':evaluate()
