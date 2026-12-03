"""Supplement full node probabilities after closeout; no target label input.
This supplement is timestamped AFTER Stage 2 and never represented as pre-Stage-2 evidence.
"""
from pathlib import Path
import sys,json,hashlib,importlib.util,datetime
import torch,numpy as np
R=Path(r'E:\知识图谱图的域迁移问题\实验');N=R/'E47A_封账复核_2026-11-30';S=N/'summary'
assert not (S/'supplementary_no_target_probability_manifest.json').exists()
reads=[]
def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(args[0]).resolve();mode=args[1] or '';flags=args[2]
    writing=any(c in str(mode) for c in 'wax+') or (isinstance(flags,int) and flags&3!=0)
    if writing:
        if p.is_relative_to(R) and not p.is_relative_to(N):raise PermissionError(str(p))
        return
    if (p.suffix=='.pt' and not p.is_relative_to(N/'inputs')) or 'posthoc_target' in str(p).lower() or p.name in ['outputs.npz','predictions.npz']:
        raise PermissionError('No target-truth container reads: '+str(p))
    if p.is_relative_to(R):reads.append(str(p))
sys.addaudithook(guard)
spec=importlib.util.spec_from_file_location('a',N/'audit.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
results=[];files={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for task in a.TASKS:
    data=torch.load(N/'inputs'/f'{task}.pt',weights_only=False);s=data['source'];t=data['target']
    assert set(t)=={'x','edges','global_edges','global_norm'}
    g={}
    for side,d in [('source',s),('target',t)]:
        g.update({side+'_'+k:d[k] for k in ['x','edges','global_edges','global_norm']})
        g[side+'_y']=s['y'] if side=='source' else torch.zeros(t['x'].shape[0],dtype=torch.long)
    rebuilt=dict(edges=s['global_edges'],norm=s['global_norm'])
    for seed in range(3):
        enc,clf,initial=a.e40.rp.new_model(g,rebuilt,.1,seed)
        ck=torch.load(N/'inputs'/f'{task}_seed{seed}_weights.pt',weights_only=False)
        enc.load_state_dict(ck['encoder']);clf.load_state_dict(ck['classifier']);enc.eval();clf.eval()
        for module in [enc,clf]:
            for p in module.parameters():p.requires_grad_(False)
        before=a.m.parameter_hash(enc,clf);arrays={}
        audit=np.load(S/f'center_audit_{task}_seed{seed}.npz')
        with torch.no_grad():
            for domain in ['source','target']:
                z=a.global_repr(enc,g,domain);prob=torch.softmax(clf(z),1).numpy();pred=prob.argmax(1)
                assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1,atol=1e-6)
                assert np.array_equal(pred,audit[f'{domain}_top5_center_pred_class'])
                assert np.array_equal(prob.max(1),audit[f'{domain}_top5_center_conf'])
                arrays[domain+'_global_probabilities']=prob;arrays[domain+'_center_id']=np.arange(len(prob))
            arrays['source_shared_probabilities']=torch.softmax(clf(a.shared_repr(enc,g,'source')),1).numpy()
        after=a.m.parameter_hash(enc,clf);assert before==after
        path=S/f'supplementary_no_target_node_probabilities_{task}_seed{seed}.npz'
        assert not path.exists();np.savez_compressed(path,**arrays);files[path.name]=sha(path)
        results.append(dict(task=task,seed=seed,parameter_hash_before=before,parameter_hash_after=after,
           matches_sealed_stage1_predictions_and_confidence=True,max_softmax_sum_error=max(float(np.abs(v.sum(1)-1).max()) for k,v in arrays.items() if 'probabilities' in k)))
        print('FULL_PROBABILITIES_OK',task,seed,flush=True)
record=dict(completed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
   chronology='supplement generated after Stage 2; not part of pre-Stage-2 manifest',target_labels_read=False,
   optimizer_created=False,training_steps=0,original_stage1_manifest_unchanged=True,files=files,results=results,
   read_files=sorted(set(reads)),code_sha256=sha(Path(__file__)))
(S/'supplementary_no_target_probability_manifest.json').write_text(json.dumps(record,indent=2,ensure_ascii=False),encoding='utf-8')
