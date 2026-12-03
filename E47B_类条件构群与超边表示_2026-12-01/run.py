"""E47B predeclared paired factorial experiment. No target labels during prepare/train."""
from pathlib import Path
import argparse,csv,datetime,hashlib,importlib.util,json,os,random,sys,time
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent;REPO=ROOT.parent
SAFE=REPO/'E47A_封账复核_2026-11-30'
TASKS=['airport_usa_to_airport_europe','twitch_es_to_twitch_de']
VARIANTS=['baseline','binary','top5_linear','rule_linear','top5_edge','rule_edge',
          'random5_linear','matched_linear','matched_edge','top5_node']
SEEDS=[0,1,2];EPOCHS=50
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def th(x):return hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,data):
    assert not p.exists(),str(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
READS=set();BLOCKED=[]
def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(args[0]).resolve();mode=args[1] or '';flags=args[2]
    wr=any(c in str(mode) for c in 'wax+') or (isinstance(flags,int) and flags&3!=0)
    if wr:
        if p.is_relative_to(REPO) and not p.is_relative_to(ROOT):raise PermissionError('Old evidence write forbidden '+str(p))
        return
    if (p.suffix in ['.pt','.pth'] and not (p.is_relative_to(SAFE/'inputs') or p.is_relative_to(ROOT))) or p.name in ['outputs.npz','predictions.npz'] or 'posthoc_target' in str(p).lower():
        BLOCKED.append(str(p));raise PermissionError('Target-truth containers forbidden '+str(p))
    if p.is_relative_to(REPO):READS.add(str(p))

def modules():
    spec=importlib.util.spec_from_file_location('e40run',next(REPO.glob('E40_*'))/'run.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    torch.set_num_threads(4);return mod,mod.rp.base.m

def graph(data):
    s=data['source'];t=data['target'];assert set(t)=={'x','edges','global_edges','global_norm'}
    g={}
    for side,d in [('source',s),('target',t)]:
        g.update({side+'_'+k:d[k] for k in ['x','edges','global_edges','global_norm']})
        g[side+'_y']=s['y'] if side=='source' else torch.zeros(t['x'].shape[0],dtype=torch.long)
    return s,t,g,dict(edges=s['global_edges'],norm=s['global_norm'])

def load_model(task,seed,e40):
    data=torch.load(SAFE/'inputs'/f'{task}.pt',weights_only=False)
    s,t,g,rebuilt=graph(data);enc,clf,initial=e40.rp.new_model(g,rebuilt,.1,seed)
    ck=torch.load(SAFE/'inputs'/f'{task}_seed{seed}_weights.pt',weights_only=False)
    enc.load_state_dict(ck['encoder']);clf.load_state_dict(ck['classifier'])
    return s,t,g,rebuilt,enc,clf

def split(y,seed):
    rng=np.random.default_rng(47000+seed);support=[];cal=[]
    for c in np.unique(y):
        ids=np.flatnonzero(y==c);rng.shuffle(ids);n=max(1,round(.2*len(ids)))
        cal.extend(ids[:n]);support.extend(ids[n:])
    return np.asarray(sorted(support)),np.asarray(sorted(cal))

def stats(z,logits,proto):
    prob=torch.softmax(logits,1).numpy();pred=prob.argmax(1);sim=F.normalize(z,dim=1).numpy()@proto.T
    cls=sim.argmax(1);margin=np.sort(sim,axis=1)[:,-1]-np.sort(sim,axis=1)[:,-2]
    C=prob.shape[1];conf=(prob.max(1)-1/C)/(1-1/C)
    return dict(pred=pred,proto_class=cls,confidence=conf,prototype_margin=margin,probability=prob)

def eligible(a,pool,theta):
    n=len(pool);result=np.full((n,5),-1,dtype='int64')
    for i,row in enumerate(pool):
        c=int(a['pred'][i]);cut=theta[c]
        if a['proto_class'][i]!=c or a['confidence'][i]<cut:continue
        chosen=[int(j) for j in row if a['pred'][j]==c and a['proto_class'][j]==c and a['confidence'][j]>=cut][:5]
        # Fewer than two extra members does not create a new group.
        if len(chosen)>=2:result[i,:len(chosen)]=chosen
    return result

def matrix(edges,n,members):
    # Distinct original undirected edges; one added group per accepted center.
    # Added groups retain center identity even if memberships coincide.
    base=sorted({tuple(sorted((int(i),int(j)))) for i,j in edges.T if i!=j})
    added=[tuple([i]+[int(j) for j in row if j>=0]) for i,row in enumerate(members) if (row>=0).sum()>=2]
    groups=base+added;covered={i for g in groups for i in g};groups.extend((i,) for i in range(n) if i not in covered)
    rr=np.array([i for g in groups for i in g]);cc=np.repeat(np.arange(len(groups)),list(map(len,groups)))
    H=sp.csr_matrix((np.ones(len(rr),dtype='float32'),(rr,cc)),shape=(n,len(groups)))
    B=sp.diags(np.asarray(H.sum(1)).ravel()**-.5)@H@sp.diags(np.asarray(H.sum(0)).ravel()**-.5)
    return B.tocsr(),dict(binary_groups=len(base),added_groups=len(added),total_groups=len(groups),duplicate_added_membership_count=len(added)-len({tuple(sorted(g)) for g in added}))

def prepare():
    sys.addaudithook(guard);e40,m=modules();export=read(SAFE/'export_manifest.json')
    assert not (ROOT/'preparation_manifest.json').exists()
    classrows=[];units={}
    for task in TASKS:
        data_path=SAFE/'inputs'/f'{task}.pt';entry=export['inputs'][str(Path('inputs')/f'{task}.pt')]
        assert sha(data_path)==entry['sha256']
        for seed in SEEDS:
            out=ROOT/'prepared'/task/f'seed{seed}';out.mkdir(parents=True,exist_ok=True)
            assert not (out/'manifest.json').exists()
            unit=export['units'][f'{task}_seed{seed}'];weight=SAFE/unit['exported_weights'];assert sha(weight)==unit['exported_weights_sha256']
            s,t,g,rebuilt,enc,clf=load_model(task,seed,e40);enc.eval();clf.eval();y=s['y'].numpy();support,cal=split(y,seed)
            assert th(s['indices'])==unit['source_indices_sha256']
            with torch.no_grad():
                zs=enc(g['source_x'],g['source_edges'],'source',False,'cpu',use_ppmi=False)
                zt=enc(g['target_x'],g['target_edges'],'target',False,'cpu',use_ppmi=False)
                proto=np.stack([zs[support[y[support]==c]].mean(0).numpy() for c in np.unique(y)])
                proto=F.normalize(torch.from_numpy(proto),dim=1).numpy()
                # Shared, uncompensated source path is used on both domains for the selector.
                source=stats(zs,clf(zs),proto);target=stats(zt,clf(zt),proto)
            pools={}
            for domain in ['source','target']:
                item=unit['members'][domain];p=Path(item['pool_path']);assert sha(p)==item['pool_sha256']
                pools[domain]=np.load(p)['pool'];np.savez_compressed(out/f'{domain}_pool_top10.npz',pool=pools[domain])
            theta=[];calibration=[];grid=[round(x/10,1) for x in range(10)]
            for c in np.unique(y):
                accepted=[]
                for cut in grid:
                    candidates=eligible(source,pools['source'],[cut]*len(proto));centers=cal[source['pred'][cal]==c]
                    nonempty=[i for i in centers if (candidates[i]>=0).sum()>=2]
                    pairs=[(int(i),int(j)) for i in nonempty for j in candidates[i] if j>=0]
                    correct=[y[i]==c and y[j]==c for i,j in pairs]
                    precision=float(np.mean(correct)) if pairs else None
                    row=dict(cls=int(c),threshold=cut,calibration_centers=len(nonempty),pairs=len(pairs),class_correct_pair_precision=precision)
                    calibration.append(row)
                    if len(nonempty)>=3 and len(pairs)>=10 and precision>=.8:accepted.append(row)
                chosen=min(accepted,key=lambda r:r['threshold']) if accepted else None
                theta.append(chosen['threshold'] if chosen else 2.0)
            matrices={};member_stats={}
            for domain,d,a in [('source',s,source),('target',t,target)]:
                pool=pools[domain];n=len(pool);rule=eligible(a,pool,theta);top=pool[:,:5].copy()
                rng=np.random.default_rng(471000+seed+(0 if domain=='source' else 100))
                random5=np.empty_like(top);matched=np.full_like(rule,-1)
                for i in range(n):
                    draw=rng.choice(n-1,5,replace=False);draw=draw+(draw>=i);random5[i]=draw
                    k=int((rule[i]>=0).sum());matched[i,:k]=draw[:k]
                assert np.array_equal((rule>=0).sum(1),(matched>=0).sum(1))
                arrays=dict(top5=top,rule=rule,random5=random5,matched=matched,binary=np.full_like(rule,-1))
                np.savez_compressed(out/f'{domain}_selector.npz',**a,support=support if domain=='source' else np.array([],dtype=int),calibration=cal if domain=='source' else np.array([],dtype=int))
                np.savez_compressed(out/f'{domain}_members.npz',**arrays)
                for kind,mm in arrays.items():
                    for i,row in enumerate(mm):
                        valid=row[row>=0];assert len(set(valid))==len(valid) and i not in valid and ((valid>=0)&(valid<n)).all()
                    B,meta=matrix(d['edges'].numpy(),n,mm);sp.save_npz(out/f'{domain}_{kind}_B.npz',B);matrices[domain+'_'+kind]=meta
                    counts=(mm>=0).sum(1)
                    for c in range(len(proto)):
                        mask=(y==c) if domain=='source' else (a['pred']==c)
                        pairs=[(i,int(j)) for i in np.flatnonzero(mask) for j in mm[i] if j>=0]
                        same=float(np.mean([y[i]==y[j] for i,j in pairs])) if domain=='source' and pairs else None
                        classrows.append(dict(task=task,seed=seed,domain=domain,kind=kind,cls=c,class_basis='source_truth' if domain=='source' else 'frozen_pseudo_label',nodes=int(mask.sum()),accepted_centers=int((counts[mask]>0).sum()),mean_members=float(counts[mask].mean()) if mask.any() else 0,source_same_class=same))
                member_stats[domain]=dict(nodes=n,rule_accepted_centers=int(((rule>=0).sum(1)>0).sum()),rule_mean_members=float((rule>=0).sum(1).mean()),max_pseudo_class_fraction=float(np.bincount(a['pred'],minlength=len(proto)).max()/n))
            # full_counts only controls legacy class-temperature loss. Recover from checkpoint protocol's source metadata JSON, never target tensors.
            source_meta=next(REPO.glob('E33_*'))/'prepared'/(TASKS_NAME[task]+'_if10.json')
            # Filled below from permitted source-only export in inputs.json.
            fullcounts=read(ROOT/'source_counts.json')[task]['full_counts']
            meta=dict(task=task,seed=seed,target_labels_read=False,created_at=now(),thresholds=theta,threshold_reject_value=2.0,
                source_support_sha256=hashlib.sha256(support.tobytes()).hexdigest(),source_calibration_sha256=hashlib.sha256(cal.tobytes()).hexdigest(),
                source_indices_sha256=th(s['indices']),checkpoint_sha256=unit['checkpoint_sha256'],exported_weights_sha256=sha(weight),
                data_sha256=sha(data_path),full_counts=fullcounts,calibration=calibration,matrices=matrices,member_statistics=member_stats,
                calibration_caveat='backbone pretrained on all current source labels; source postfit calibration, not an independent generalization estimate',
                code_sha256=sha(__file__))
            write(out/'manifest.json',meta);units[f'{task}_seed{seed}']=dict(manifest_sha256=sha(out/'manifest.json'),files={p.name:sha(p) for p in out.iterdir() if p.is_file()})
            print('PREPARED',task,seed,'thresholds',theta,'coverage',member_stats,flush=True)
    with open(ROOT/'source_class_support.csv','w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(classrows[0]));w.writeheader();w.writerows(classrows)
    write(ROOT/'preparation_manifest.json',dict(completed_at=now(),target_labels_read=False,units=units,read_files=sorted(READS),blocked_reads=BLOCKED,
         code_sha256=sha(__file__),plan_sha256=sha(ROOT/'实验方案.md'),variant_order=VARIANTS))

TASKS_NAME={'airport_usa_to_airport_europe':'airport_usa','twitch_es_to_twitch_de':'twitch_es'}

class GroupModule(torch.nn.Module):
    def __init__(self):
        super().__init__();self.layers=torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(512,16),torch.nn.ReLU(),torch.nn.Linear(16,512)) for _ in range(2)])
        for layer in self.layers:torch.nn.init.zeros_(layer[-1].weight);torch.nn.init.zeros_(layer[-1].bias)
    def forward(self,x,i):
        delta=.1*self.layers[i](x)
        if not self.training:
            if not hasattr(self,'last_stats'):self.last_stats={}
            self.last_stats[str(i)]=dict(units=len(x),input_norm_mean=float(x.norm(dim=1).mean()),residual_norm_mean=float(delta.norm(dim=1).mean()),relative_residual_mean=float((delta.norm(dim=1)/x.norm(dim=1).clamp_min(1e-8)).mean()))
        return x+delta

def representation(enc,B,domain,extra=None,mode='linear'):
    x=enc.features[domain]
    for i,conv in enumerate(enc.conv_layers):
        x=torch.sparse.mm(x,conv.weight) if x.is_sparse else x@conv.weight
        if mode=='node':x=extra(x,i)
        edge=torch.sparse.mm(B.T,x)
        if mode=='edge':edge=extra(edge,i)
        x=torch.sparse.mm(B,edge)+conv.bias
        if i<len(enc.conv_layers)-1:x=enc.dropout_layers[i](F.relu(x))
    return x

def view(call,seed,epoch,branch):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4_710_000+seed*10000+epoch*10+branch)
        return call()

def setup(task,seed,variant,e40,m):
    s,t,g,rebuilt,enc,clf=load_model(task,seed,e40)
    for mod in [enc,clf]:
        for p in mod.parameters():p.requires_grad_(True)
    with torch.random.fork_rng(devices=[]):torch.manual_seed(4_720_000+seed);extra=GroupModule()
    for p in extra.parameters():p.requires_grad_(variant.endswith('_edge') or variant.endswith('_node'))
    kind=variant.split('_')[0] if '_' in variant else 'binary'
    mode=variant.split('_')[-1] if '_' in variant else 'linear'
    B={d:m.core.sparse_tensor(sp.load_npz(ROOT/'prepared'/task/f'seed{seed}'/f'{d}_{kind}_B.npz')) for d in ['source','target']}
    anchors=[m.sampling_anchor_nodes(m.source_data(g,rebuilt),200,v) for v in [False,True]]
    return s,t,g,enc,clf,extra,B,anchors,mode

def forward_loss(task,seed,variant,epoch,s,g,enc,clf,extra,B,anchors,mode,m):
    ls=view(lambda:enc(g['source_x'],g['source_edges'],'source',variant=='baseline','cpu',use_ppmi=False),seed,epoch,0)
    lt=view(lambda:enc(g['target_x'],g['target_edges'],'target',False,'cpu',use_ppmi=False),seed,epoch,1)
    if variant=='baseline':
        zs=view(lambda:enc(g['source_x'],g['source_edges'],'source',True,'cpu'),seed,epoch,2)
        zt=view(lambda:enc(g['target_x'],g['target_edges'],'target',False,'cpu'),seed,epoch,3)
    else:
        zs=view(lambda:representation(enc,B['source'],'source',extra,mode),seed,epoch,2)
        zt=view(lambda:representation(enc,B['target'],'target',extra,mode),seed,epoch,3)
    ce=F.cross_entropy(clf(zs),s['y']);counts=torch.tensor(read(ROOT/'source_counts.json')[task]['full_counts'])
    cb=m.cross_branch_prototype_contrastive_loss(*anchors,ls,zs,s['y'],counts,.5)
    cd=m.cross_domain_contrastive_loss(*anchors,ls,zs,lt+zt,s['y'])
    return ce+cb+cd,(ce,cb,cd),zs,zt

def smoke():
    sys.addaudithook(guard);e40,m=modules();checks=[]
    for task in TASKS:
        s,t,g,enc,clf,extra,B,anchors,mode=setup(task,0,'top5_edge',e40,m);enc.eval();clf.eval();extra.eval()
        with torch.no_grad():
            for d in ['source','target']:
                ref=representation(enc,B[d],d)
                for md in ['edge','node']:
                    z=representation(enc,B[d],d,extra,md);err=float((z-ref).abs().max());assert err<1e-6
                    checks.append(dict(task=task,domain=d,initial_mode=md,max_error=err))
            # independent BBT multiplication equivalence on a small probe
            b=B['source'];x=torch.randn(b.shape[0],3);err=float((torch.sparse.mm(b,torch.sparse.mm(b.T,x))-torch.sparse.mm(torch.sparse.mm(b,b.T),x)).abs().max());assert err<1e-5
        enc.train();clf.train();extra.train();before=m.parameter_hash(enc,clf)
        loss,parts,_,_=forward_loss(task,0,'top5_edge',1,s,g,enc,clf,extra,B,anchors,'edge',m)
        assert torch.isfinite(loss);loss.backward();grad=[p.grad for p in list(enc.parameters())+list(clf.parameters())+list(extra.parameters()) if p.grad is not None]
        assert grad and all(torch.isfinite(g).all() for g in grad)
        assert before==m.parameter_hash(enc,clf) # no optimizer update in smoke
        checks.append(dict(task=task,finite_loss=float(loss.detach()),finite_gradients=True,optimizer_steps=0))
    write(ROOT/'smoke_verification.json',dict(completed_at=now(),target_labels_read=False,checks=checks,code_sha256=sha(__file__),read_files=sorted(READS)))
    print('SMOKE_PASS',flush=True)

def train_one(task,seed,variant,e40,m):
    out=ROOT/task/f'{variant}_seed{seed}';out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():
        done=read(out/'complete.json');assert sha(out/'predictions_no_target.npz')==done['prediction_sha256'];print('SKIP_COMPLETE',task,seed,variant,flush=True);return
    prepared=ROOT/'prepared'/task/f'seed{seed}';meta=read(prepared/'manifest.json')
    s,t,g,enc,clf,extra,B,anchors,mode=setup(task,seed,variant,e40,m)
    params=[p for mod in [enc,clf,extra] for p in mod.parameters() if p.requires_grad]
    optimizer=torch.optim.Adam(params,lr=.001,weight_decay=.001)
    identity=dict(task=task,seed=seed,variant=variant,epochs=EPOCHS,lr=.001,weight_decay=.001,loss='CE+CB+CD; unweighted CE; legacy CB full counts',
       base_parameter_hash=m.parameter_hash(enc,clf),extra_initial_hash=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in extra.parameters())).hexdigest(),
       base_checkpoint_sha256=meta['checkpoint_sha256'],source_indices_sha256=meta['source_indices_sha256'],
       source_support_sha256=meta['source_support_sha256'],source_calibration_sha256=meta['source_calibration_sha256'],
       anchors_sha256=[th(torch.tensor(a)) for a in anchors],trainable_parameters=sum(p.numel() for p in params),extra_trainable_parameters=sum(p.numel() for p in extra.parameters() if p.requires_grad),
       rng_formula='4710000+seed*10000+epoch*10+branch; fork_rng per source-local,target-local,source-structure,target-structure',
       module_initialization_seed=4720000+seed,preparation_manifest_sha256=sha(prepared/'manifest.json'),run_sha256=sha(__file__),target_labels_read=False)
    if (out/'protocol.json').exists():assert read(out/'protocol.json')==identity
    else:write(out/'protocol.json',identity)
    history=[];start=0
    last=out/'checkpoint_0025.pt'
    if last.exists():
        ck=torch.load(last,weights_only=False);assert ck['identity']==identity
        enc.load_state_dict(ck['encoder']);clf.load_state_dict(ck['classifier']);extra.load_state_dict(ck['extra']);optimizer.load_state_dict(ck['optimizer']);history=ck['history'];start=25
    begin=time.time()
    for epoch in range(start+1,EPOCHS+1):
        enc.train();clf.train();extra.train();optimizer.zero_grad()
        loss,parts,zs,zt=forward_loss(task,seed,variant,epoch,s,g,enc,clf,extra,B,anchors,mode,m)
        assert torch.isfinite(loss),str(identity)
        loss.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in params)
        optimizer.step()
        with torch.no_grad():pred=clf(zt).argmax(1);maxfrac=float(torch.bincount(pred,minlength=len(torch.unique(s['y']))).max()/len(pred))
        history.append(dict(epoch=epoch,loss=float(loss.detach()),ce=float(parts[0].detach()),cb=float(parts[1].detach()),cd=float(parts[2].detach()),unlabeled_max_prediction_fraction=maxfrac))
        if epoch%10==0:print('TRAIN',task,seed,variant,epoch,'loss',round(float(loss.detach()),4),'seconds',round(time.time()-begin,1),flush=True)
        if epoch in [25,50]:
            path=out/f'checkpoint_{epoch:04d}.pt';assert not path.exists()
            torch.save(dict(encoder=enc.state_dict(),classifier=clf.state_dict(),extra=extra.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,history=history,identity=identity),path)
    enc.eval();clf.eval();extra.eval()
    with torch.no_grad():
        zt=enc(g['target_x'],g['target_edges'],'target',False,'cpu') if variant=='baseline' else representation(enc,B['target'],'target',extra,mode)
        target_message_stats=dict(getattr(extra,'last_stats',{}))
        zs=enc(g['source_x'],g['source_edges'],'source',True,'cpu') if variant=='baseline' else representation(enc,B['source'],'source',extra,mode)
        source_message_stats=dict(getattr(extra,'last_stats',{}))
        logits=clf(zt).numpy();sl=clf(zs).numpy();prob=torch.softmax(torch.tensor(logits),1).numpy()
        assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1,atol=1e-6)
    np.savez_compressed(out/'predictions_no_target.npz',target_logits=logits,source_logits=sl,source_y=s['y'].numpy(),source_indices=s['indices'].numpy())
    write(out/'message_statistics.json',dict(source=source_message_stats,target=target_message_stats,unit_basis=mode,extra_operator='h+0.1 W2 ReLU(W1 h)',target_labels_read=False))
    write(out/'history.json',history)
    write(out/'complete.json',dict(completed_at=now(),prediction_sha256=sha(out/'predictions_no_target.npz'),checkpoint_sha256=sha(out/'checkpoint_0050.pt'),protocol_sha256=sha(out/'protocol.json'),target_labels_read=False,elapsed_seconds=time.time()-begin))
    print('COMPLETE',task,seed,variant,flush=True)

def batch():
    assert read(ROOT/'smoke_verification.json')['code_sha256']==sha(__file__)
    prep=read(ROOT/'preparation_manifest.json');assert prep['code_sha256']==sha(__file__) and prep['plan_sha256']==sha(ROOT/'实验方案.md')
    sys.addaudithook(guard);e40,m=modules()
    for task in TASKS:
        for seed in SEEDS:
            for variant in VARIANTS:train_one(task,seed,variant,e40,m)
    files={str(p.relative_to(ROOT)):sha(p) for task in TASKS for seed in SEEDS for variant in VARIANTS for p in (ROOT/task/f'{variant}_seed{seed}').iterdir() if p.is_file()}
    write(ROOT/'training_manifest.json',dict(completed_at=now(),units=60,epochs_per_unit=50,target_labels_read=False,files=files,read_files=sorted(READS),blocked_reads=BLOCKED,code_sha256=sha(__file__),preparation_manifest_sha256=sha(ROOT/'preparation_manifest.json')))
    print('ALL_TRAINING_SEALED',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','smoke','batch']);args=ap.parse_args();globals()[args.phase]()
