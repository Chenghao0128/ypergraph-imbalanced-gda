"""E47C predeclared operator-attribution completion. No target labels during freeze/smoke/train."""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json,sys,time
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parent
PARENT=REPO/'E47B_类条件构群与超边表示_2026-12-01'
SAFE=REPO/'E47A_封账复核_2026-11-30'
TASKS=['airport_usa_to_airport_europe','twitch_es_to_twitch_de']
SEEDS=[0,1,2]
VARIANTS=['binary_node','binary_edge','random5_node','random5_edge']
EPOCHS=50

def now(): return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def th(x): return hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,data):
    p=Path(p); assert not p.exists(),str(p); p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')

READS=set(); BLOCKED=[]
def guard(event,args):
    if event!='open' or not args or not isinstance(args[0],(str,bytes)): return
    p=Path(args[0]).resolve(); mode=args[1] if len(args)>1 else ''; flags=args[2] if len(args)>2 else 0
    wr=any(c in str(mode or '') for c in 'wax+') or (isinstance(flags,int) and flags&3!=0)
    if wr:
        if p.is_relative_to(REPO) and not p.is_relative_to(ROOT):
            raise PermissionError('Old evidence write forbidden '+str(p))
        return
    if ((p.suffix in ['.pt','.pth'] and not (p.is_relative_to(SAFE/'inputs') or p.is_relative_to(ROOT)))
            or p.name in ['outputs.npz','predictions.npz'] or 'posthoc_target' in str(p).lower()):
        BLOCKED.append(str(p)); raise PermissionError('Target-truth container forbidden '+str(p))
    if p.is_relative_to(REPO): READS.add(str(p))

def parent_module():
    spec=importlib.util.spec_from_file_location('e47b_run',PARENT/'run.py')
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

def modules():
    spec=importlib.util.spec_from_file_location('e40run',next(REPO.glob('E40_*'))/'run.py')
    e40=importlib.util.module_from_spec(spec); spec.loader.exec_module(e40)
    torch.set_num_threads(4)
    return e40,e40.rp.base.m

def graph(data):
    s=data['source']; t=data['target']; assert set(t)=={'x','edges','global_edges','global_norm'}
    g={}
    for side,d in [('source',s),('target',t)]:
        g.update({side+'_'+k:d[k] for k in ['x','edges','global_edges','global_norm']})
        g[side+'_y']=s['y'] if side=='source' else torch.zeros(t['x'].shape[0],dtype=torch.long)
    return s,t,g,dict(edges=s['global_edges'],norm=s['global_norm'])

def load_model(task,seed,e40):
    data=torch.load(SAFE/'inputs'/f'{task}.pt',weights_only=False)
    s,t,g,rebuilt=graph(data); enc,clf,_=e40.rp.new_model(g,rebuilt,.1,seed)
    ck=torch.load(SAFE/'inputs'/f'{task}_seed{seed}_weights.pt',weights_only=False)
    enc.load_state_dict(ck['encoder']); clf.load_state_dict(ck['classifier'])
    return s,t,g,rebuilt,enc,clf

def setup(task,seed,variant,e40,m,parent):
    s,t,g,rebuilt,enc,clf=load_model(task,seed,e40)
    for mod in [enc,clf]:
        for p in mod.parameters(): p.requires_grad_(True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4_720_000+seed); extra=parent.GroupModule()
    for p in extra.parameters(): p.requires_grad_(True)
    kind,mode=variant.split('_')
    B={d:m.core.sparse_tensor(sp.load_npz(PARENT/'prepared'/task/f'seed{seed}'/f'{d}_{kind}_B.npz')) for d in ['source','target']}
    anchors=[m.sampling_anchor_nodes(m.source_data(g,rebuilt),200,v) for v in [False,True]]
    return s,t,g,enc,clf,extra,B,anchors,mode

def view(call,seed,epoch,branch):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4_710_000+seed*10000+epoch*10+branch)
        return call()

def forward_loss(task,seed,variant,epoch,s,g,enc,clf,extra,B,anchors,mode,m,parent):
    ls=view(lambda:enc(g['source_x'],g['source_edges'],'source',False,'cpu',use_ppmi=False),seed,epoch,0)
    lt=view(lambda:enc(g['target_x'],g['target_edges'],'target',False,'cpu',use_ppmi=False),seed,epoch,1)
    zs=view(lambda:parent.representation(enc,B['source'],'source',extra,mode),seed,epoch,2)
    zt=view(lambda:parent.representation(enc,B['target'],'target',extra,mode),seed,epoch,3)
    ce=F.cross_entropy(clf(zs),s['y'])
    counts=torch.tensor(read(PARENT/'source_counts.json')[task]['full_counts'])
    cb=m.cross_branch_prototype_contrastive_loss(*anchors,ls,zs,s['y'],counts,.5)
    cd=m.cross_domain_contrastive_loss(*anchors,ls,zs,lt+zt,s['y'])
    return ce+cb+cd,(ce,cb,cd),zs,zt

def freeze():
    sys.addaudithook(guard)
    assert not (ROOT/'dependency_manifest.json').exists()
    read(PARENT/'preparation_manifest.json'); units={}
    for task in TASKS:
        for seed in SEEDS:
            base=PARENT/'prepared'/task/f'seed{seed}'; meta=read(base/'manifest.json'); files={}
            for domain in ['source','target']:
                for kind in ['binary','random5']:
                    p=base/f'{domain}_{kind}_B.npz'; files[str(p.relative_to(REPO))]=sha(p)
            units[f'{task}_seed{seed}']=dict(parent_manifest_sha256=sha(base/'manifest.json'),
                base_checkpoint_sha256=meta['checkpoint_sha256'],source_indices_sha256=meta['source_indices_sha256'],
                source_support_sha256=meta['source_support_sha256'],source_calibration_sha256=meta['source_calibration_sha256'],files=files)
    write(ROOT/'dependency_manifest.json',dict(completed_at=now(),target_labels_read=False,
        parent_run_sha256=sha(PARENT/'run.py'),parent_preparation_manifest_sha256=sha(PARENT/'preparation_manifest.json'),
        parent_source_counts_sha256=sha(PARENT/'source_counts.json'),plan_sha256=sha(ROOT/'实验方案.md'),
        code_sha256=sha(__file__),variants=VARIANTS,units=units,read_files=sorted(READS),blocked_reads=BLOCKED))
    print('DEPENDENCIES_FROZEN',flush=True)

def smoke():
    sys.addaudithook(guard); dep=read(ROOT/'dependency_manifest.json')
    assert dep['code_sha256']==sha(__file__) and dep['plan_sha256']==sha(ROOT/'实验方案.md')
    e40,m=modules(); parent=parent_module(); checks=[]
    for task in TASKS:
        for kind in ['binary','random5']:
            s,t,g,enc,clf,extra,B,anchors,_=setup(task,0,kind+'_edge',e40,m,parent)
            enc.eval(); clf.eval(); extra.eval()
            with torch.no_grad():
                for domain in ['source','target']:
                    ref=parent.representation(enc,B[domain],domain)
                    for mode in ['node','edge']:
                        z=parent.representation(enc,B[domain],domain,extra,mode)
                        err=float((z-ref).abs().max()); assert err<1e-6
                        checks.append(dict(task=task,kind=kind,domain=domain,mode=mode,initial_max_error=err))
            enc.train(); clf.train(); extra.train(); before=m.parameter_hash(enc,clf)
            loss,parts,_,_=forward_loss(task,0,kind+'_edge',1,s,g,enc,clf,extra,B,anchors,'edge',m,parent)
            assert torch.isfinite(loss); loss.backward()
            grads=[p.grad for p in list(enc.parameters())+list(clf.parameters())+list(extra.parameters()) if p.grad is not None]
            assert grads and all(torch.isfinite(x).all() for x in grads) and before==m.parameter_hash(enc,clf)
            checks.append(dict(task=task,kind=kind,finite_loss=float(loss.detach()),finite_gradients=True,optimizer_steps=0))
    write(ROOT/'smoke_verification.json',dict(completed_at=now(),target_labels_read=False,checks=checks,
        dependency_manifest_sha256=sha(ROOT/'dependency_manifest.json'),code_sha256=sha(__file__),read_files=sorted(READS),blocked_reads=BLOCKED))
    print('SMOKE_PASS',flush=True)

def train_one(task,seed,variant,e40,m,parent):
    out=ROOT/task/f'{variant}_seed{seed}'; out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():
        done=read(out/'complete.json'); assert sha(out/'predictions_no_target.npz')==done['prediction_sha256']
        print('SKIP_COMPLETE',task,seed,variant,flush=True); return
    pmeta=read(PARENT/'prepared'/task/f'seed{seed}'/'manifest.json')
    s,t,g,enc,clf,extra,B,anchors,mode=setup(task,seed,variant,e40,m,parent)
    params=[p for mod in [enc,clf,extra] for p in mod.parameters() if p.requires_grad]
    optimizer=torch.optim.Adam(params,lr=.001,weight_decay=.001)
    identity=dict(task=task,seed=seed,variant=variant,epochs=EPOCHS,lr=.001,weight_decay=.001,
        loss='CE+CB+CD; unweighted CE; legacy CB full counts',base_parameter_hash=m.parameter_hash(enc,clf),
        extra_initial_hash=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in extra.parameters())).hexdigest(),
        base_checkpoint_sha256=pmeta['checkpoint_sha256'],source_indices_sha256=pmeta['source_indices_sha256'],
        source_support_sha256=pmeta['source_support_sha256'],source_calibration_sha256=pmeta['source_calibration_sha256'],
        anchors_sha256=[th(torch.tensor(a)) for a in anchors],trainable_parameters=sum(p.numel() for p in params),
        extra_trainable_parameters=sum(p.numel() for p in extra.parameters()),
        rng_formula='4710000+seed*10000+epoch*10+branch; fork_rng per source-local,target-local,source-structure,target-structure',
        module_initialization_seed=4720000+seed,parent_preparation_manifest_sha256=sha(PARENT/'prepared'/task/f'seed{seed}'/'manifest.json'),
        dependency_manifest_sha256=sha(ROOT/'dependency_manifest.json'),run_sha256=sha(__file__),target_labels_read=False)
    if (out/'protocol.json').exists(): assert read(out/'protocol.json')==identity
    else: write(out/'protocol.json',identity)
    history=[]; start=0; mid=out/'checkpoint_0025.pt'
    if mid.exists():
        ck=torch.load(mid,weights_only=False); assert ck['identity']==identity
        enc.load_state_dict(ck['encoder']); clf.load_state_dict(ck['classifier']); extra.load_state_dict(ck['extra'])
        optimizer.load_state_dict(ck['optimizer']); history=ck['history']; start=25
    begin=time.time()
    for epoch in range(start+1,EPOCHS+1):
        enc.train(); clf.train(); extra.train(); optimizer.zero_grad()
        loss,parts,zs,zt=forward_loss(task,seed,variant,epoch,s,g,enc,clf,extra,B,anchors,mode,m,parent)
        assert torch.isfinite(loss); loss.backward(); assert all(p.grad is None or torch.isfinite(p.grad).all() for p in params)
        optimizer.step()
        with torch.no_grad():
            pred=clf(zt).argmax(1); maxfrac=float(torch.bincount(pred,minlength=len(torch.unique(s['y']))).max()/len(pred))
        history.append(dict(epoch=epoch,loss=float(loss.detach()),ce=float(parts[0].detach()),cb=float(parts[1].detach()),cd=float(parts[2].detach()),unlabeled_max_prediction_fraction=maxfrac))
        if epoch%10==0: print('TRAIN',task,seed,variant,epoch,'loss',round(float(loss.detach()),4),'seconds',round(time.time()-begin,1),flush=True)
        if epoch in [25,50]:
            path=out/f'checkpoint_{epoch:04d}.pt'; assert not path.exists()
            torch.save(dict(encoder=enc.state_dict(),classifier=clf.state_dict(),extra=extra.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,history=history,identity=identity),path)
    enc.eval(); clf.eval(); extra.eval()
    with torch.no_grad():
        zt=parent.representation(enc,B['target'],'target',extra,mode); target_stats=dict(getattr(extra,'last_stats',{}))
        zs=parent.representation(enc,B['source'],'source',extra,mode); source_stats=dict(getattr(extra,'last_stats',{}))
        logits=clf(zt).numpy(); sl=clf(zs).numpy(); prob=torch.softmax(torch.tensor(logits),1).numpy()
        assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1,atol=1e-6)
    np.savez_compressed(out/'predictions_no_target.npz',target_logits=logits,source_logits=sl,source_y=s['y'].numpy(),source_indices=s['indices'].numpy())
    write(out/'message_statistics.json',dict(source=source_stats,target=target_stats,unit_basis=mode,
        extra_operator='h+0.1 W2 ReLU(W1 h)',target_labels_read=False))
    write(out/'history.json',history)
    write(out/'complete.json',dict(completed_at=now(),prediction_sha256=sha(out/'predictions_no_target.npz'),
        checkpoint_sha256=sha(out/'checkpoint_0050.pt'),protocol_sha256=sha(out/'protocol.json'),target_labels_read=False,elapsed_seconds=time.time()-begin))
    print('COMPLETE',task,seed,variant,flush=True)

def batch():
    dep=read(ROOT/'dependency_manifest.json'); smoke_data=read(ROOT/'smoke_verification.json')
    assert dep['code_sha256']==sha(__file__) and dep['plan_sha256']==sha(ROOT/'实验方案.md')
    assert smoke_data['code_sha256']==sha(__file__) and smoke_data['dependency_manifest_sha256']==sha(ROOT/'dependency_manifest.json')
    sys.addaudithook(guard); e40,m=modules(); parent=parent_module()
    for task in TASKS:
        for seed in SEEDS:
            for variant in VARIANTS: train_one(task,seed,variant,e40,m,parent)
    files={str(p.relative_to(ROOT)):sha(p) for task in TASKS for seed in SEEDS for variant in VARIANTS
           for p in (ROOT/task/f'{variant}_seed{seed}').iterdir() if p.is_file()}
    write(ROOT/'training_manifest.json',dict(completed_at=now(),units=24,epochs_per_unit=50,target_labels_read=False,
        files=files,read_files=sorted(READS),blocked_reads=BLOCKED,code_sha256=sha(__file__),
        dependency_manifest_sha256=sha(ROOT/'dependency_manifest.json'),smoke_verification_sha256=sha(ROOT/'smoke_verification.json')))
    print('ALL_TRAINING_SEALED',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('phase',choices=['freeze','smoke','batch']); args=ap.parse_args()
    globals()[args.phase]()
