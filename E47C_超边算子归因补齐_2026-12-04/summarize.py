"""Posthoc target-truth evaluation after all 24 E47C runs are sealed."""
from pathlib import Path
import csv,datetime,hashlib,importlib.util,json
import numpy as np
import torch
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix,f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent; REPO=ROOT.parent; PARENT=REPO/'E47B_类条件构群与超边表示_2026-12-01'; S=ROOT/'summary'
TASKS=['airport_usa_to_airport_europe','twitch_es_to_twitch_de']; LABELS=['Airport US→EU','Twitch ES→DE']
STRUCTURES=['binary','random5','top5']; MODES=['linear','node','edge']
VARIANTS=[f'{s}_{m}' for s in STRUCTURES for m in MODES]
OLD={'binary_linear':'binary','random5_linear':'random5_linear','top5_linear':'top5_linear','top5_node':'top5_node','top5_edge':'top5_edge'}
NEW=set(VARIANTS)-set(OLD)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):
    p=Path(p); assert not p.exists(),str(p); p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def csvwrite(p,rows):
    p=Path(p); assert not p.exists(),str(p)
    with open(p,'w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def select(rows,**kw): return [r for r in rows if all(str(r[k])==str(v) for k,v in kw.items())]
def mdtable(rows):
    keys=list(rows[0]); return '|'+ '|'.join(keys)+'|\n|'+'|'.join(['---']*len(keys))+'|\n'+''.join('|'+ '|'.join(str(r[k]) for k in keys)+'|\n' for r in rows)
def loadmod(name,path):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def evaluate():
    train=read(ROOT/'training_manifest.json'); assert train['units']==24 and train['target_labels_read'] is False
    for fn,h in train['files'].items(): assert sha(ROOT/fn)==h,fn
    oldverify=read(PARENT/'summary'/'verification.json'); assert oldverify['status']=='complete' and oldverify['trained_units']==60
    S.mkdir(exist_ok=True); assert not (S/'verification.json').exists()
    run=loadmod('e47c_run',ROOT/'run.py'); parent=loadmod('e47b_run',PARENT/'run.py'); e40,m=run.modules()
    exports=read(REPO/'E47A_封账复核_2026-11-30'/'export_manifest.json')
    metrics=[]; classes=[]; distributions=[]; histories=[]; replay=[]; identities=[]
    for task,label in zip(TASKS,LABELS):
        target='airport_europe' if task.startswith('airport') else 'twitch_de'
        truth=next(REPO.glob('E33_*'))/'prepared'/f'{target}_full.pt'
        expected=exports['inputs'][str(Path('inputs')/f'{task}.pt')]['target_original_sha256']; assert sha(truth)==expected
        y=torch.load(truth,weights_only=False)['y'].numpy(); C=int(y.max())+1
        for seed in range(3):
            ids=[]; bases=[]; anchors=[]; extra=[]
            for variant in VARIANTS:
                if variant in OLD:
                    name=OLD[variant]; d=PARENT/task/f'{name}_seed{seed}'
                else:
                    name=variant; d=ROOT/task/f'{name}_seed{seed}'
                protocol=read(d/'protocol.json'); complete=read(d/'complete.json'); predfile=d/'predictions_no_target.npz'
                assert sha(predfile)==complete['prediction_sha256']; o=np.load(predfile)
                sy=o['source_y']; logits=o['target_logits']; assert len(logits)==len(y)
                prob=torch.softmax(torch.from_numpy(logits),1).numpy(); pred=prob.argmax(1)
                assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1,atol=1e-6)
                p,r,f,support=precision_recall_fscore_support(y,pred,labels=range(C),zero_division=0)
                cm=confusion_matrix(y,pred,labels=range(C)); tp=cm.diagonal()
                mp=np.divide(tp,cm.sum(0),out=np.zeros(C,dtype=float),where=cm.sum(0)>0); mr=tp/cm.sum(1)
                mf=np.divide(2*mp*mr,mp+mr,out=np.zeros(C),where=mp+mr>0)
                assert np.allclose(p,mp) and np.allclose(r,mr) and np.allclose(f,mf)
                tail=int(np.bincount(sy).argmin()); source_pred=o['source_logits'].argmax(1)
                metrics.append(dict(task=task,seed=seed,variant=variant,structure=variant.rsplit('_',1)[0],mode=variant.rsplit('_',1)[1],
                    accuracy=accuracy_score(y,pred),macro_f1=float(f.mean()),tail_class=tail,tail_recall=float(r[tail]),
                    worst_class_recall=float(r.min()),zero_recall_classes=int((r==0).sum()),
                    max_prediction_fraction=float(np.bincount(pred,minlength=C).max()/len(y)),
                    source_macro_f1=f1_score(sy,source_pred,average='macro')))
                for c in range(C):
                    classes.append(dict(task=task,seed=seed,variant=variant,cls=c,precision=float(p[c]),recall=float(r[c]),f1=float(f[c]),support=int(support[c])))
                    distributions.append(dict(task=task,seed=seed,variant=variant,cls=c,true_fraction=float((y==c).mean()),predicted_fraction=float((pred==c).mean())))
                histories.extend(dict(task=task,seed=seed,variant=variant,**row) for row in read(d/'history.json'))
                ids.append(protocol['source_indices_sha256']); bases.append(protocol['base_parameter_hash']); anchors.append(protocol['anchors_sha256']); extra.append(protocol['extra_initial_hash'])
                if variant in NEW:
                    ss,tt,gg,enc,clf,ex,B,aa,mode=run.setup(task,seed,variant,e40,m,parent)
                    ck=torch.load(d/'checkpoint_0050.pt',weights_only=False); assert ck['epoch']==50 and ck['identity']==protocol
                    enc.load_state_dict(ck['encoder']); clf.load_state_dict(ck['classifier']); ex.load_state_dict(ck['extra']); enc.eval(); clf.eval(); ex.eval()
                    with torch.no_grad(): z=parent.representation(enc,B['target'],'target',ex,mode); replay_logits=clf(z).numpy()
                    err=float(np.abs(replay_logits-logits).max()); assert err<1e-6
                    replay.append(dict(task=task,seed=seed,variant=variant,max_logit_error=err,checkpoint_sha256=complete['checkpoint_sha256']))
                print('EVALUATED',task,seed,variant,flush=True)
            assert len(set(ids))==len(set(bases))==len(set(extra))==1 and all(a==anchors[0] for a in anchors)
            identities.append(dict(task=task,seed=seed,source_indices_equal=True,base_parameters_equal=True,extra_initialization_equal=True,anchors_equal=True))
    assert len(metrics)==54 and len(replay)==24 and len(identities)==6
    means=[]
    for task in TASKS:
        for variant in VARIANTS:
            rows=select(metrics,task=task,variant=variant); out=dict(task=task,variant=variant,n=3)
            for k in ['accuracy','macro_f1','tail_recall','worst_class_recall','max_prediction_fraction','source_macro_f1']:
                vals=np.array([r[k] for r in rows]); out[k+'_mean']=float(vals.mean()); out[k+'_sd']=float(vals.std(ddof=1))
            means.append(out)
    paired=[]
    for task in TASKS:
        for seed in range(3):
            by={r['variant']:r for r in select(metrics,task=task,seed=seed)}
            comps=[]
            for structure in STRUCTURES:
                comps.extend([(f'{structure}_edge_minus_linear',f'{structure}_edge',f'{structure}_linear'),
                              (f'{structure}_edge_minus_node',f'{structure}_edge',f'{structure}_node'),
                              (f'{structure}_node_minus_linear',f'{structure}_node',f'{structure}_linear')])
            for mode in MODES: comps.append((f'top5_minus_random5_{mode}',f'top5_{mode}',f'random5_{mode}'))
            for name,a,b in comps:
                paired.append(dict(task=task,seed=seed,comparison=name,variant_a=a,variant_b=b,
                    macro_f1_difference_pp=100*(by[a]['macro_f1']-by[b]['macro_f1']),
                    tail_recall_difference_pp=100*(by[a]['tail_recall']-by[b]['tail_recall']),
                    max_prediction_fraction_difference_pp=100*(by[a]['max_prediction_fraction']-by[b]['max_prediction_fraction'])))
            for basis in ['node','linear']:
                x=100*((by['top5_edge']['macro_f1']-by[f'top5_{basis}']['macro_f1'])-(by['random5_edge']['macro_f1']-by[f'random5_{basis}']['macro_f1']))
                xt=100*((by['top5_edge']['tail_recall']-by[f'top5_{basis}']['tail_recall'])-(by['random5_edge']['tail_recall']-by[f'random5_{basis}']['tail_recall']))
                paired.append(dict(task=task,seed=seed,comparison=f'top5_vs_random5_edge_{basis}_interaction',variant_a=f'(top5_edge-top5_{basis})',variant_b=f'(random5_edge-random5_{basis})',macro_f1_difference_pp=x,tail_recall_difference_pp=xt,max_prediction_fraction_difference_pp=''))
    for name,rows in [('metrics_seedwise.csv',metrics),('metrics_three_seed.csv',means),('classes_seedwise.csv',classes),
                      ('prediction_distribution.csv',distributions),('paired_effects.csv',paired),('training_history.csv',histories),
                      ('checkpoint_replay.csv',replay),('identity_checks.csv',identities)]: csvwrite(S/name,rows)
    figures(metrics,classes,distributions,paired,histories)
    reports(means,paired,classes,distributions)
    write(S/'verification.json',dict(status='complete',completed_at=now(),trained_units=24,expected_units=24,combined_evaluations=54,
        new_checkpoint_replays=24,max_replay_error=max(r['max_logit_error'] for r in replay),training_manifest_sha256=sha(ROOT/'training_manifest.json'),
        training_completed_at=train['completed_at'],trained_predictions_sealed_before_target_truth=True,target_truth_used_for_selection=False,
        all_probabilities_finite_and_normalized=True,manual_sklearn_metrics_agree=True,all_new_checkpoints_replayed=True,
        all_source_indices_base_parameters_anchors_and_extra_initializations_match=True,parent_e47b_verification_sha256=sha(PARENT/'summary'/'verification.json'),
        caveats=['2 tasks/3 seeds; no significance or universality claim','current tail class is source-minority class index','binary/random5/top5 groups all include original binary edges','no claim of general ordinary-graph inexpressibility'],code_sha256=sha(__file__)))
    write(S/'delivery_manifest.json',dict(created_at=now(),files={p.name:sha(p) for p in S.iterdir() if p.is_file()},
        run_sha256=sha(ROOT/'run.py'),plan_sha256=sha(ROOT/'实验方案.md'),training_manifest_sha256=sha(ROOT/'training_manifest.json')))
    print('E47C_EVALUATION_COMPLETE',flush=True)

def now(): return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()

def figures(metrics,classes,dist,paired,history):
    colors={'linear':'#9aa6b2','node':'#55a5a8','edge':'#d46a4c'}
    fig,axes=plt.subplots(1,2,figsize=(15,5))
    for ax,task,label in zip(axes,TASKS,LABELS):
        x=np.arange(3); width=.24
        for j,mode in enumerate(MODES):
            vals=[]; errs=[]
            for structure in STRUCTURES:
                z=[100*r['macro_f1'] for r in select(metrics,task=task,variant=f'{structure}_{mode}')]; vals.append(np.mean(z)); errs.append(np.std(z,ddof=1))
            ax.bar(x+(j-1)*width,vals,width,yerr=errs,label=mode,color=colors[mode],capsize=3)
        ax.set_xticks(x,STRUCTURES); ax.set_ylabel('Target Macro-F1 (%)'); ax.set_title(label); ax.grid(axis='y',alpha=.2); ax.legend()
    fig.suptitle('E47C structure × operator attribution'); fig.tight_layout(); fig.savefig(S/'main_structure_operator.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(16,6))
    for ax,task,label in zip(axes,TASKS,LABELS):
        C=max(r['cls'] for r in select(classes,task=task))+1; data=np.array([[100*np.mean([r['recall'] for r in select(classes,task=task,variant=v,cls=c)]) for c in range(C)] for v in VARIANTS])
        im=ax.imshow(data,aspect='auto',vmin=0,vmax=100,cmap='YlGnBu'); ax.set_yticks(range(len(VARIANTS)),VARIANTS); ax.set_xticks(range(C),[f'class {c}' for c in range(C)]); ax.set_title(label)
        for i in range(len(VARIANTS)):
            for c in range(C): ax.text(c,i,f'{data[i,c]:.1f}',ha='center',va='center',fontsize=7,color='white' if data[i,c]>60 else 'black')
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Recall (%)'); fig.suptitle('Classwise target recall'); fig.savefig(S/'class_recall.png',dpi=180,bbox_inches='tight'); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(16,6))
    for ax,task,label in zip(axes,TASKS,LABELS):
        C=max(r['cls'] for r in select(dist,task=task))+1; data=np.array([[100*np.mean([r['predicted_fraction'] for r in select(dist,task=task,variant=v,cls=c)]) for c in range(C)] for v in VARIANTS])
        im=ax.imshow(data,aspect='auto',vmin=0,vmax=100,cmap='OrRd'); ax.set_yticks(range(len(VARIANTS)),VARIANTS); ax.set_xticks(range(C),[f'class {c}' for c in range(C)]); ax.set_title(label)
        for i in range(len(VARIANTS)):
            for c in range(C): ax.text(c,i,f'{data[i,c]:.1f}',ha='center',va='center',fontsize=7,color='white' if data[i,c]>60 else 'black')
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Predicted fraction (%)'); fig.suptitle('Target prediction distribution'); fig.savefig(S/'prediction_distribution.png',dpi=180,bbox_inches='tight'); plt.close(fig)
    names=['binary_edge_minus_node','random5_edge_minus_node','top5_edge_minus_node','top5_vs_random5_edge_node_interaction']
    fig,axes=plt.subplots(1,2,figsize=(15,5))
    for ax,task,label in zip(axes,TASKS,LABELS):
        vals=[]; errs=[]
        for name in names:
            z=[r['macro_f1_difference_pp'] for r in select(paired,task=task,comparison=name)]; vals.append(np.mean(z)); errs.append(np.std(z,ddof=1))
        ax.bar(range(len(names)),vals,yerr=errs,color=['#7b8fa1','#aab85b','#d46a4c','#6b5ca5'],capsize=3); ax.axhline(0,color='black',lw=.8)
        ax.set_xticks(range(len(names)),['Binary\nE−N','Random5\nE−N','Top5\nE−N','Interaction']); ax.set_ylabel('Paired Macro-F1 difference (pp)'); ax.set_title(label); ax.grid(axis='y',alpha=.2)
    fig.suptitle('Edge-vs-node effects and Top5-specific interaction'); fig.tight_layout(); fig.savefig(S/'paired_interactions.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(16,6))
    for ax,task,label in zip(axes,TASKS,LABELS):
        for v in VARIANTS:
            rows=select(history,task=task,variant=v); epochs=sorted(set(r['epoch'] for r in rows)); vals=[np.mean([r['loss'] for r in rows if r['epoch']==e]) for e in epochs]; ax.plot(epochs,vals,label=v,lw=1)
        ax.set_title(label); ax.set_xlabel('Epoch'); ax.set_ylabel('Loss'); ax.grid(alpha=.2); ax.legend(fontsize=7,ncol=2)
    fig.suptitle('Training curves (mean of 3 seeds)'); fig.tight_layout(); fig.savefig(S/'training_curves.png',dpi=180); plt.close(fig)

def reports(means,paired,classes,dist):
    table=[]
    for task in TASKS:
        for v in VARIANTS:
            r=select(means,task=task,variant=v)[0]
            table.append(dict(task=task,variant=v,macro_f1=f"{100*r['macro_f1_mean']:.2f}±{100*r['macro_f1_sd']:.2f}",
                tail_recall=f"{100*r['tail_recall_mean']:.2f}±{100*r['tail_recall_sd']:.2f}",max_prediction=f"{100*r['max_prediction_fraction_mean']:.2f}±{100*r['max_prediction_fraction_sd']:.2f}"))
    effects=[]
    wanted=['binary_edge_minus_node','random5_edge_minus_node','top5_edge_minus_node','top5_vs_random5_edge_node_interaction','binary_edge_minus_linear','random5_edge_minus_linear','top5_edge_minus_linear']
    for task in TASKS:
        for name in wanted:
            z=[r['macro_f1_difference_pp'] for r in select(paired,task=task,comparison=name)]
            effects.append(dict(task=task,comparison=name,mean_pp=f'{np.mean(z):.3f}',seeds='/'.join(f'{x:.3f}' for x in z),positive=f'{sum(x>0 for x in z)}/3'))
    result='# E47C 实验结果\n\n## 完整结构×算子结果\n\n'+mdtable(table)+'\n## 预注册配对效应\n\n'+mdtable(effects)
    (S/'实验结果.md').write_text(result,encoding='utf-8')
    def effect(task,name):
        z=[r['macro_f1_difference_pp'] for r in select(paired,task=task,comparison=name)]; return np.mean(z),sum(x>0 for x in z),z
    lines=['# E47C 实验分析','','## 事实']
    for task in TASKS:
        bn=effect(task,'binary_edge_minus_node'); rn=effect(task,'random5_edge_minus_node'); tn=effect(task,'top5_edge_minus_node'); inter=effect(task,'top5_vs_random5_edge_node_interaction')
        lines.extend(['',f'### {task}',f'- binary edge−node：{bn[0]:+.3f}pp，{bn[1]}/3种子为正。',f'- random5 edge−node：{rn[0]:+.3f}pp，{rn[1]}/3种子为正。',f'- top5 edge−node：{tn[0]:+.3f}pp，{tn[1]}/3种子为正。',f'- Top5相对Random5的edge−node交互：{inter[0]:+.3f}pp，{inter[1]}/3种子为正。'])
    lines.extend(['','## 解释边界','- 正交互只说明本批相似群组条件下的超边级处理相对随机群组有额外信号，不证明普通图绝对不可表达。','- binary、random5、top5均包含原始二元边，因此本批分离的是新增成员结构与算子位置，不是删除原图边的反事实。','- 最优Macro-F1必须与源尾类对应的目标类别召回和预测分布一起解释。','- 仅两任务、三种子；同号是稳定方向证据，不是显著性或普适性证明。'])
    (S/'实验分析.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

if __name__=='__main__': evaluate()
