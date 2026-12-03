"""E47A append-only closeout. Separate export, label-free Stage 1, posthoc Stage 2 processes."""
from pathlib import Path
import sys, json, hashlib, csv, datetime, importlib.util, argparse
import numpy as np
import torch

REPO = Path(r'E:\知识图谱图的域迁移问题\实验')
OLD = REPO / 'E47A_结构收益条件审计'
ROOT = REPO / 'E47A_封账复核_2026-11-30'
SUMMARY = ROOT / 'summary'
TASKS = {'airport_usa_to_airport_europe': ('airport_usa','airport_europe'),
         'twitch_es_to_twitch_de': ('twitch_es','twitch_de'),
         'airport_europe_to_airport_usa': ('airport_europe','airport_usa')}
def now(): return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def th(x): return hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):
    assert not Path(p).exists(), str(p)
    Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def loc(n): return next(REPO.glob(f'E{n}_*'))
def cp(task,seed):
    if task.startswith('airport_europe'): return loc(45)/task/f'base_seed{seed}'/'checkpoint_0200.pt'
    return (loc(34)/task/'reduced' if seed==0 else loc(35)/task/f'reduced_seed{seed}')/'checkpoint_0200.pt'
def sd(task,seed): return loc(45 if task.startswith('airport_europe') else 44)/task/f'joint_random5_seed{seed}'
def topdir(task,seed): return loc(45 if task.startswith('airport_europe') else 43)/task/f'joint_top5_seed{seed}'
def csvread(p):
    with open(p,encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def csvwrite(p,rows):
    assert not p.exists(),str(p)
    with open(p,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def export():
    assert not (ROOT/'export_manifest.json').exists()
    (ROOT/'inputs').mkdir(parents=True,exist_ok=True); SUMMARY.mkdir(exist_ok=True)
    original={str(p.relative_to(OLD)):dict(sha256=sha(p),mtime_ns=p.stat().st_mtime_ns,size=p.stat().st_size)
              for p in OLD.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    write(ROOT/'legacy_snapshot.json',dict(captured_at=now(),files=original,
       target_labels_read=None,isolation_status='insufficient; loader deserializes target labels; no contemporaneous manifest',
       direct_target_truth_use_found_in_stage1=False))
    inputs={}; units={}
    for task,(sn,tn) in TASKS.items():
        sp=loc(33)/'prepared'/f'{sn}_if10.pt';tp=loc(33)/'prepared'/f'{tn}_full.pt'
        s=torch.load(sp,weights_only=False);t=torch.load(tp,weights_only=False)
        # Export is explicitly label-bearing preprocessing, outside Stage 1.
        safe_s={k:s[k] for k in ['x','y','edges','global_edges','global_norm','indices']}
        safe_t={k:t[k] for k in ['x','edges','global_edges','global_norm']}
        path=ROOT/'inputs'/f'{task}.pt'; assert not path.exists()
        torch.save(dict(source=safe_s,target=safe_t),path)
        inputs[str(path.relative_to(ROOT))]=dict(sha256=sha(path),source_original=str(sp),source_original_sha256=sha(sp),
            target_original=str(tp),target_original_sha256=sha(tp),target_fields=list(safe_t),
            target_node_count=int(t['x'].shape[0]),source_indices_sha256=th(s['indices']))
        for seed in range(3):
            checkpoint=cp(task,seed);ck=torch.load(checkpoint,weights_only=False)
            assert ck['epoch']==200
            protocols=[checkpoint.parent/'protocol.json',sd(task,seed)/'protocol.json',topdir(task,seed)/'protocol.json']
            for protocol in protocols:
                pr=read(protocol);assert pr['source_indices_sha256']==th(s['indices']),str(protocol)
                if 'base_checkpoint_sha256' in pr: assert pr['base_checkpoint_sha256']==sha(checkpoint)
            out=ROOT/'inputs'/f'{task}_seed{seed}_weights.pt';assert not out.exists()
            torch.save(dict(encoder=ck['encoder'],classifier=ck['classifier']),out)
            members={}
            for domain,d in [('source',s),('target',t)]:
                poolpath=sd(task,seed)/f'{domain}_pool_top10.npz';rndpath=sd(task,seed)/f'{domain}_random5_members.npz'
                pool=np.load(poolpath)['pool'];rnd=np.load(rndpath)['members'];n=d['x'].shape[0]
                assert pool.shape==(n,10) and rnd.shape==(n,5)
                for mm in [pool[:,:5],rnd]:
                    assert ((mm>=0)&(mm<n)).all() and not (mm==np.arange(n)[:,None]).any()
                    assert (np.diff(np.sort(mm,axis=1),axis=1)>0).all()
                other=topdir(task,seed)/poolpath.name
                assert np.array_equal(pool,np.load(other)['pool']),str(other)
                members[domain]=dict(pool_path=str(poolpath),pool_sha256=sha(poolpath),
                    top5_training_pool_path=str(other),top5_training_pool_sha256=sha(other),pool_arrays_equal=True,
                    random_path=str(rndpath),random_sha256=sha(rndpath),centers=n)
            units[f'{task}_seed{seed}']=dict(checkpoint_path=str(checkpoint),checkpoint_sha256=sha(checkpoint),epoch=ck['epoch'],
                exported_weights=str(out.relative_to(ROOT)),exported_weights_sha256=sha(out),
                source_indices_sha256=th(s['indices']),protocols={str(p):sha(p) for p in protocols},members=members,
                historical_checkpoint_hash_available=any('base_checkpoint_sha256' in read(p) for p in protocols),
                checkpoint_identity_evidence='exact protocol path and epoch; E45 additionally historical base SHA; E34/E35 no retrospective proof of historical file bytes')
            print('IDENTITY_OK',task,seed,flush=True)
    write(ROOT/'export_manifest.json',dict(completed_at=now(),target_labels_deserialized_during_export=True,
         export_is_not_stage1=True,source='existing frozen E33 tensors and specified checkpoints; no training',inputs=inputs,units=units))

def stage1():
    export_manifest=read(ROOT/'export_manifest.json')
    assert not (SUMMARY/'stage1_manifest.json').exists()
    for p,entry in export_manifest['inputs'].items(): assert sha(ROOT/p)==entry['sha256']
    # Runtime read boundary: original prepared data, historical prediction arrays and truth artifacts are denied.
    reads=[];blocked=[]
    def guard(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)): return
        path=Path(args[0]).resolve();mode=args[1] or '';flags=args[2]
        is_write=any(c in str(mode) for c in 'wax+') or (isinstance(flags,int) and flags & 3 != 0)
        if is_write and path.is_relative_to(REPO) and not path.is_relative_to(ROOT):
            raise PermissionError('E47A cannot write previous evidence: '+str(path))
        if is_write: return
        low=str(path).lower()
        deny=(path.is_relative_to(loc(33)/'prepared') or path.name in ['outputs.npz','predictions.npz']
              or 'posthoc_target' in low or (path.suffix=='.pt' and not path.is_relative_to(ROOT/'inputs')))
        if deny:
            blocked.append(str(path));raise PermissionError('Stage1 label isolation boundary: '+str(path))
        if path.is_relative_to(REPO): reads.append(str(path))
    # Resolve once before enabling the hook; avoid recursive glob inside hook.
    prepared_dir=loc(33)/'prepared'
    def guard2(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)): return
        path=Path(args[0]).resolve();mode=args[1] or '';flags=args[2]
        is_write=any(c in str(mode) for c in 'wax+') or (isinstance(flags,int) and flags & 3 != 0)
        if is_write:
            if path.is_relative_to(REPO) and not path.is_relative_to(ROOT): raise PermissionError(str(path))
            return
        low=str(path).lower()
        if (path.is_relative_to(prepared_dir) or path.name in ['outputs.npz','predictions.npz'] or 'posthoc_target' in low
            or (path.suffix=='.pt' and not path.is_relative_to(ROOT/'inputs'))):
            blocked.append(str(path)); raise PermissionError('Stage1 forbidden: '+str(path))
        if path.is_relative_to(REPO): reads.append(str(path))
    sys.addaudithook(guard2)
    spec=importlib.util.spec_from_file_location('audit_replay',ROOT/'audit.py')
    a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
    probs=[];model_checks=[]
    def load_unit(task,seed):
        data=torch.load(ROOT/'inputs'/f'{task}.pt',weights_only=False);s=data['source'];t=data['target']
        assert set(t)=={'x','edges','global_edges','global_norm'}
        g={}
        for side,d in [('source',s),('target',t)]:
            for k in ['x','edges','global_edges','global_norm']:g[side+'_'+k]=d[k]
            g[side+'_y']=s['y'] if side=='source' else torch.zeros(t['x'].shape[0],dtype=torch.long)
        rebuilt=dict(edges=s['global_edges'],norm=s['global_norm'])
        enc,clf,initial=a.e40.rp.new_model(g,rebuilt,.1,seed)
        weights=torch.load(ROOT/'inputs'/f'{task}_seed{seed}_weights.pt',weights_only=False)
        enc.load_state_dict(weights['encoder']);clf.load_state_dict(weights['classifier'])
        enc.eval();clf.eval()
        for m in [enc,clf]:
            for p in m.parameters():p.requires_grad_(False)
        model_checks.append(dict(task=task,seed=seed,before=a.m.parameter_hash(enc,clf),enc=enc,clf=clf))
        def checkprob(module,args,out):
            pr=torch.softmax(out.detach(),dim=1).numpy()
            probs.append(dict(task=task,seed=seed,n_rows=pr.shape[0],max_sum_error=float(np.abs(pr.sum(1)-1).max()),finite=bool(np.isfinite(pr).all())))
        clf.register_forward_hook(checkprob)
        return dict(source=TASKS[task][0],target=TASKS[task][1]),s,t,g,enc,clf,initial
    a.load_unit=load_unit
    a.checkpoint_path=lambda task,seed:ROOT/'inputs'/f'{task}_seed{seed}_weights.pt'
    a.run_stage1()
    manifest_path=SUMMARY/'stage1_manifest.json';manifest=read(manifest_path)
    # Append process evidence to freshly generated manifest, before any Stage 2 process starts.
    manifest.update(completed_at=now(),target_labels_read=False,legacy_stage1_isolation='insufficient; not repaired retroactively',
       export_manifest_sha256=sha(ROOT/'export_manifest.json'),export_target_labels_deserialized=True,
       target_fields_in_stage1=['x','edges','global_edges','global_norm'],runtime_read_boundary='Python open audit hook; fail closed on original .pt/prepared/outputs/predictions/posthoc files',
       prototype_definition='mean of unnormalized shared source embeddings per class, then L2 normalize; corrected legacy mean of normalized embeddings',
       source_and_checkpoint_identity=export_manifest['units'])
    unchanged=[]
    for item in model_checks:
        unchanged.append(dict(task=item['task'],seed=item['seed'],parameter_hash_before=item['before'],
            parameter_hash_after=a.m.parameter_hash(item['enc'],item['clf'])))
    assert all(r['parameter_hash_before']==r['parameter_hash_after'] for r in unchanged)
    assert all(r['finite'] and r['max_sum_error']<1e-6 for r in probs)
    write(SUMMARY/'stage1_runtime_evidence.json',dict(ended_at=now(),pid=__import__('os').getpid(),
       read_files=sorted(set(reads)),blocked_reads=blocked,softmax_checks=probs,model_parameters=unchanged,
       optimizer_constructed=False,training_steps=0))
    manifest['files']['stage1_runtime_evidence.json']=sha(SUMMARY/'stage1_runtime_evidence.json')
    manifest['code_files']={str(p.relative_to(REPO)):sha(p) for p in [ROOT/'audit.py',ROOT/'e47a_closeout.py',OLD/'audit.py']}
    for p in sorted(set(reads)):
        path=Path(p)
        if path.suffix=='.py':manifest['code_files'][str(path.relative_to(REPO))]=sha(path)
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('SEALED_STAGE1',sha(manifest_path),flush=True)

def stage2():
    mp=SUMMARY/'stage1_manifest.json';manifest=read(mp)
    assert manifest['target_labels_read'] is False
    for fn,h in manifest['files'].items():assert sha(SUMMARY/fn)==h,fn
    assert not (SUMMARY/'posthoc_target_truth_seedwise.csv').exists()
    from sklearn.metrics import precision_recall_fscore_support,confusion_matrix,accuracy_score,f1_score
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    truth=[];classes=[];performance=[];prclass=[];distributions=[];checks=[]
    started=now()
    for task,(sn,tn) in TASKS.items():
        targetfile=loc(33)/'prepared'/f'{tn}_full.pt'
        y=torch.load(targetfile,weights_only=False)['y'].numpy();C=int(y.max())+1
        for seed in range(3):
            audit=np.load(SUMMARY/f'center_audit_{task}_seed{seed}.npz')
            for structure in ['top5','random5']:
                mm=audit[f'target_{structure}_member_ids'];assert len(mm)==len(y)
                same=(y[mm]==y[:,None]);rates=same.mean(1);pure=same.all(1)
                truth.append(dict(task=task,seed=seed,structure=structure,n_centers=len(y),target_true_same_mean=float(rates.mean()),target_all_true_same_rate=float(pure.mean())))
                for c in range(C):
                    mask=y==c;classes.append(dict(task=task,seed=seed,structure=structure,cls=c,n_centers=int(mask.sum()),target_true_same_mean=float(rates[mask].mean()),target_all_true_same_rate=float(pure[mask].mean())))
            variants=[('no_structure',loc(45)/task/f'base_seed{seed}'/'outputs.npz','global_logits'),
                      ('top5',topdir(task,seed)/'outputs.npz','top5'),('random5',sd(task,seed)/'outputs.npz','random5')]
            if not task.startswith('airport_europe'):
                variants[0]=('no_structure',loc(43)/task/f'continue_baseline_seed{seed}'/'outputs.npz','global_logits')
            for method,path,key in variants:
                out=np.load(path);assert np.array_equal(y,out['target_y'])
                logits=out[key];prob=torch.softmax(torch.as_tensor(logits),1).numpy();pred=prob.argmax(1)
                p,r,f,support=precision_recall_fscore_support(y,pred,labels=np.arange(C),zero_division=0)
                cm=confusion_matrix(y,pred,labels=np.arange(C))
                tp=np.diag(cm);manual_p=np.divide(tp,cm.sum(0),out=np.zeros(C,dtype=float),where=cm.sum(0)>0)
                manual_r=tp/cm.sum(1);manual_f=np.divide(2*manual_p*manual_r,manual_p+manual_r,out=np.zeros(C),where=manual_p+manual_r>0)
                assert np.allclose(manual_f,f) and np.allclose(manual_p,p) and np.allclose(manual_r,r)
                assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1,atol=1e-6)
                row=dict(task=task,seed=seed,method=method,accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,average='macro'),max_prediction_fraction=float(np.bincount(pred,minlength=C).max()/len(pred)),endpoint='base200' if task.startswith('airport_europe') and method=='no_structure' else 'fixed50_continuation')
                performance.append(row)
                for c in range(C):
                    prclass.append(dict(task=task,seed=seed,method=method,cls=c,precision=float(p[c]),recall=float(r[c]),f1=float(f[c]),support=int(support[c])))
                    distributions.append(dict(task=task,seed=seed,method=method,cls=c,true_count=int((y==c).sum()),predicted_count=int((pred==c).sum()),true_fraction=float((y==c).mean()),predicted_fraction=float((pred==c).mean())))
                checks.append(dict(task=task,seed=seed,method=method,path=str(path),sha256=sha(path),softmax_max_error=float(np.abs(prob.sum(1)-1).max()),manual_sklearn_agree=True,confusion_matrix=cm.tolist()))
    csvwrite(SUMMARY/'posthoc_target_truth_seedwise.csv',truth)
    csvwrite(SUMMARY/'posthoc_target_truth_classwise.csv',classes)
    # Required historical filename, clearly separated in this posthoc process.
    csvwrite(SUMMARY/'posthoc_target_classwise.csv',classes)
    csvwrite(SUMMARY/'posthoc_target_truth_performance.csv',performance)
    csvwrite(SUMMARY/'posthoc_target_truth_performance_classwise.csv',prclass)
    csvwrite(SUMMARY/'posthoc_target_truth_prediction_distribution.csv',distributions)
    labels=['Airport US→EU','Twitch ES→DE','Airport EU→US'];colors=['#157f99','#e39337','#788795']
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for j,metric in enumerate(['target_true_same_mean','target_all_true_same_rate']):
        for k,method in enumerate(['top5','random5']):
            values=[[r[metric] for r in truth if r['task']==t and r['structure']==method] for t in TASKS]
            axes[j].bar(np.arange(3)+(k-.5)*.32,[np.mean(v) for v in values],.32,yerr=[np.std(v,ddof=1) for v in values],label=method)
        axes[j].set_xticks(range(3),labels);axes[j].set_ylim(0,1);axes[j].set_title(['Member same-class rate','Entire group purity'][j]);axes[j].legend()
    fig.suptitle('POSTHOC — NOT FOR SELECTION');fig.tight_layout();fig.savefig(SUMMARY/'posthoc_target_truth.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,t,label in zip(axes,TASKS,labels):
        for k,m in enumerate(['no_structure','random5','top5']):
            v=[100*r['macro_f1'] for r in performance if r['task']==t and r['method']==m]
            ax.bar(k,np.mean(v),yerr=np.std(v,ddof=1),color=colors[k]);ax.scatter([k]*3,v,c='black',s=12)
        ax.set_xticks(range(3),['No added','Random5','Top5']);ax.set_title(label);ax.set_ylabel('Macro-F1 (%)')
    fig.suptitle('Existing fixed endpoints — no training (reverse: base200 comparator)');fig.tight_layout();fig.savefig(SUMMARY/'posthoc_target_truth_main_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    fig2,axes2=plt.subplots(1,3,figsize=(13,4))
    for ax,ax2,t,label in zip(axes,axes2,TASKS,labels):
        C=2 if t.startswith('twitch') else 4;x=np.arange(C)
        for k,m in enumerate(['no_structure','random5','top5']):
            v=[[r['recall'] for r in prclass if r['task']==t and r['method']==m and r['cls']==c] for c in range(C)]
            ax.bar(x+(k-1)*.25,[np.mean(z) for z in v],.25,yerr=[np.std(z,ddof=1) for z in v],label=m,color=colors[k])
            ax2.bar(x+(k-1)*.25,[np.mean([r['predicted_fraction'] for r in distributions if r['task']==t and r['method']==m and r['cls']==c]) for c in range(C)],.25,label=m,color=colors[k])
        ax2.plot(x,[np.mean([r['true_fraction'] for r in distributions if r['task']==t and r['cls']==c]) for c in range(C)],'k--o',label='Target truth')
        for aa in [ax,ax2]:aa.set_xticks(x);aa.set_ylim(0,1.04);aa.set_title(label);aa.set_xlabel('Class');aa.legend(fontsize=7)
        ax.set_ylabel('Recall');ax2.set_ylabel('Prediction fraction')
    fig.suptitle('POSTHOC — class recall at fixed endpoints');fig.tight_layout();fig.savefig(SUMMARY/'posthoc_target_truth_class_recall.png',dpi=160);plt.close(fig)
    fig2.suptitle('POSTHOC — prediction distribution');fig2.tight_layout();fig2.savefig(SUMMARY/'posthoc_target_truth_prediction_distribution.png',dpi=160);plt.close(fig2)
    verify(manifest,started,checks,performance)
    print('STAGE2_AND_VERIFICATION_DONE',flush=True)

def verify(manifest,started,checks,performance):
    export_manifest=read(ROOT/'export_manifest.json');legacy=read(ROOT/'legacy_snapshot.json')
    rows=[]
    for task in TASKS:
        for seed in range(3):
            arr=np.load(SUMMARY/f'center_audit_{task}_seed{seed}.npz')
            for domain in ['source','target']:
                n=None
                for st in ['top5','random5']:
                    prefix=f'{domain}_{st}_';mm=arr[prefix+'member_ids'];N=len(mm)
                    assert mm.shape==(N,5) and ((mm>=0)&(mm<N)).all()
                    assert not (mm==np.arange(N)[:,None]).any() and (np.diff(np.sort(mm,axis=1),axis=1)>0).all()
                    if n is not None:assert N==n
                    n=N
                    unit=export_manifest['units'][f'{task}_seed{seed}'];entry=unit['members'][domain]
                    expected=np.load(entry['pool_path'])['pool'][:,:5] if st=='top5' else np.load(entry['random_path'])['members']
                    assert np.array_equal(mm,expected)
                    for k in arr.files:
                        if k.startswith(prefix):
                            assert np.isfinite(arr[k]).all(),k
                            if domain=='target':assert not any(s in k for s in ['true_class','true_same'])
                    rows.append(dict(task=task,seed=seed,domain=domain,structure=st,n_centers=N,member_valid=True,member_matches_historical_file=True))
    assert len(rows)==36
    csvwrite(SUMMARY/'verification_units.csv',rows)
    unchanged={fn:sha(SUMMARY/fn)==h for fn,h in manifest['files'].items()};assert all(unchanged.values())
    old_unchanged={fn:sha(OLD/fn)==v['sha256'] for fn,v in legacy['files'].items()};assert all(old_unchanged.values())
    identity=[]
    for key,u in export_manifest['units'].items():
        assert sha(u['checkpoint_path'])==u['checkpoint_sha256']
        for pr,h in u['protocols'].items():assert sha(pr)==h
        for d,e in u['members'].items():
            assert sha(e['pool_path'])==e['pool_sha256'] and sha(e['random_path'])==e['random_sha256']
        identity.append(dict(unit=key,checkpoint_sha256=u['checkpoint_sha256'],historical_checkpoint_hash_available=u['historical_checkpoint_hash_available'],source_indices_sha256=u['source_indices_sha256']))
    csvwrite(SUMMARY/'identity_checks.csv',identity)
    effect=csvread(SUMMARY/'effect_context.csv')
    for r in performance:
        e=next(e for e in effect if e['task']==r['task'] and int(e['seed'])==r['seed'])
        key={'no_structure':'no_structure_macro_f1','top5':'top5_macro_f1','random5':'random5_macro_f1'}[r['method']]
        assert abs(r['macro_f1']-float(e[key]))<1e-10,(r,e)
    write(SUMMARY/'verification.json',dict(status='completed_with_disclosed_protocol_deviations',verified_at=now(),
       coverage='3 tasks x 3 seeds x 2 structures x 2 domains = 36',legacy_stage1_isolation_proven=False,
       legacy_target_labels_deserialized_by_loader=True,legacy_target_truth_use_in_metric_calculation_found=False,
       legacy_manifest_missing=True,legacy_files_unchanged=old_unchanged,new_stage1_target_labels_read=False,
       export_read_target_label_containers=True,export_is_separate_process=True,
       stage1_manifest_sha256=sha(SUMMARY/'stage1_manifest.json'),stage2_started_at=started,
       stage1_manifest_earlier_than_stage2=manifest['completed_at']<started,stage1_sha_unchanged_after_stage2=unchanged,
       strict_five_unique_legal_nonself_members=True,center_counts_matched=True,member_files_exact_match=True,
       checkpoint_identity='specified paths, epoch200 and current SHA; historical base SHA available only E45; E34/E35 temporal provenance limited',
       source_indices_match_all_three_protocols=True,softmax_checks=checks,all_center_metrics_finite=True,
       new_training_steps=0,new_checkpoints=0,target_truth_used_for_selection=False,
       training_rng_paired={t:t.startswith('airport_europe') for t in TASKS},
       definitions_corrected=['source prototype: mean raw shared embedding, then normalize; legacy averaged normalized embeddings'],
       stage1_probability_evidence='stage1_runtime_evidence.json',n9_correlations='descriptive; tasks confounded; not significance or causality',
       historical_endpoint_metrics_independently_recomputed=True))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['export','stage1','stage2']);args=ap.parse_args()
    globals()[args.phase]()
