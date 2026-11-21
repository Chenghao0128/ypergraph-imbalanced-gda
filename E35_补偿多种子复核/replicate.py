"""Paired seed 1/2 replication of E34 compensation and structure findings."""
from pathlib import Path
import argparse
import hashlib
import json
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
E34=next(ROOT.parent.glob('E34_*'))
sys.path.insert(0,str(E34))
import study as base

torch.set_num_threads(2)
TASKS=base.TASKS
SEEDS=[1,2]
SCALES={'original':1.0,'reduced':0.1}
KINDS=base.KINDS

def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def new_model(g,rebuilt,scale,seed):
    enc,clf=base.m.new_model(g,rebuilt,None,seed=seed)
    initial=base.m.parameter_hash(enc,clf)
    enc.compensation_layers=torch.nn.ModuleList([base.ScaledCompensation(c,scale) for c in enc.compensation_layers])
    return enc,clf,initial

def train(task,variant,seed):
    assert seed in SEEDS
    scale=SCALES[variant]
    dest=ROOT/task/(variant+f'_seed{seed}')
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'outputs.npz').exists():
        print('ALREADY_COMPLETE',task,variant,seed,flush=True)
        return
    p,s,t,g,rebuilt=base.data(task)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    enc,clf,initial=new_model(g,rebuilt,scale,seed)
    opt=torch.optim.Adam([v for module in (enc,clf) for v in module.parameters() if v.requires_grad],lr=.01,weight_decay=.001)
    source=base.m.source_data(g,rebuilt)
    anchors=[base.m.sampling_anchor_nodes(source,200,v) for v in (False,True)]
    identity=dict(task=task,variant=variant,scale=scale,seed=seed,epochs=200,IF=10,loss='CE+CB+CD; full original source class counts; E33 nonnegative PPMI',source_indices_sha256=base.m.tensor_hash(s['indices']),initial_parameters_sha256=initial,anchor_hashes=[base.m.tensor_hash(torch.as_tensor(v)) for v in anchors],run_sha256=file_hash(__file__),target_labels='final reporting only',target_structures=KINDS,target_alphas=[0.1,0.25])
    protocol=dest/'protocol.json'
    if protocol.exists():
        assert json.loads(protocol.read_text())==identity
    else:
        protocol.write_text(json.dumps(identity,indent=2))
    start=0;history=[]
    checkpoints=sorted(dest.glob('checkpoint_*.pt'))
    if checkpoints:
        ck=torch.load(checkpoints[-1],weights_only=False)
        assert ck['identity']==identity
        enc.load_state_dict(ck['encoder']);clf.load_state_dict(ck['classifier']);opt.load_state_dict(ck['optimizer'])
        torch.set_rng_state(ck['rng']);start=ck['epoch'];history=ck['history']
    begun=time.time()
    for epoch in range(start+1,201):
        enc.train();clf.train();opt.zero_grad()
        ls,lt,gs,gt=base.m.encode_views(enc,clf,g,epoch,'baseline')
        ce=F.cross_entropy(clf(gs),s['y'])
        cb=base.m.cross_branch_prototype_contrastive_loss(*anchors,ls,gs,s['y'],s['full_counts'],.5)
        cd=base.m.cross_domain_contrastive_loss(*anchors,ls,gs,lt+gt,s['y'])
        loss=ce+cb+cd
        assert torch.isfinite(loss)
        loss.backward();opt.step()
        history.append(dict(epoch=epoch,loss=float(loss.detach()),ce=float(ce.detach()),cb=float(cb.detach()),cd=float(cd.detach())))
        if epoch%25==0:
            print(task,variant,seed,epoch,round(float(loss.detach()),4),round(time.time()-begun,1),flush=True)
        if epoch%50==0:
            path=dest/f'checkpoint_{epoch:04d}.pt'
            assert not path.exists()
            torch.save(dict(encoder=enc.state_dict(),classifier=clf.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),epoch=epoch,history=history,identity=identity),path)
    enc.eval();clf.eval()
    operators=base.operators(p,t)
    with torch.no_grad():
        outputs=dict(target_y=t['y'].numpy(),source_y=s['y'].numpy(),source_counts=torch.bincount(s['y']).numpy())
        outputs['global_logits']=clf(enc(g['target_x'],g['target_edges'],'target',False,'cpu')).numpy()
        outputs['source_logits']=clf(enc(g['source_x'],g['source_edges'],'source',True,'cpu')).numpy()
        for kind,b in operators.items():
            outputs[kind]=base.hyper_logits(enc,clf,b)
    np.savez_compressed(dest/'outputs.npz',**outputs)
    (dest/'diagnostics.json').write_text(json.dumps(dict(history=history,wall_seconds=time.time()-begun),indent=2))
    print('COMPLETE',task,variant,seed,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--task',choices=TASKS,required=True)
    a.add_argument('--variant',choices=SCALES,required=True)
    a.add_argument('--seed',type=int,choices=SEEDS,required=True)
    x=a.parse_args();train(x.task,x.variant,x.seed)
