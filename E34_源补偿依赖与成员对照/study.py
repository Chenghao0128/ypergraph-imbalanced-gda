"""Predeclared paired retraining and target-only hyperedge selection study."""
from pathlib import Path
import argparse
import hashlib
import json
import random
import sys
import time

import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
OLD=next(ROOT.parent.glob('E33_*'))
sys.path.insert(0,str(next(ROOT.parent.glob('E22_*'))))
import common as m
torch.set_num_threads(2)
TASKS=['airport_usa_to_airport_europe','twitch_es_to_twitch_de']
SCALES={'original':1.,'reduced':.1,'disabled':0.}
KINDS=['binary','top5','random10','coherent10']

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def data(task):
    p=json.loads((OLD/task/'protocol.json').read_text())
    s=torch.load(OLD/'prepared'/(p['source']+'_if10.pt'),weights_only=False)
    t=torch.load(OLD/'prepared'/(p['target']+'_full.pt'),weights_only=False)
    g={}
    for side,d in [('source',s),('target',t)]:
        g.update({side+'_x':d['x'],side+'_y':d['y'] if side=='source' else torch.zeros(len(d['y']),dtype=torch.long),side+'_edges':d['edges'],side+'_global_edges':d['global_edges'],side+'_global_norm':d['global_norm']})
    return p,s,t,g,dict(edges=s['global_edges'],norm=s['global_norm'])

class ScaledCompensation(torch.nn.Module):
    def __init__(self,old,scale):
        super().__init__()
        self.compensation=old.compensation
        self.scale=scale
        self.compensation.requires_grad_(scale!=0)
    def forward(self,x):
        return x if self.scale==0 else x+self.scale*self.compensation

def model(g,rebuilt,scale):
    enc,clf=m.new_model(g,rebuilt,None,seed=0)
    initial=m.parameter_hash(enc,clf)
    enc.compensation_layers=torch.nn.ModuleList([ScaledCompensation(c,scale) for c in enc.compensation_layers])
    return enc,clf,initial

def save_new(path,obj):
    assert not path.exists(),str(path)
    torch.save(obj,path)

def hyper_logits(enc,clf,b):
    x=enc.features['target']
    for i,conv in enumerate(enc.conv_layers):
        x=torch.sparse.mm(x,conv.weight) if x.is_sparse else x@conv.weight
        x=torch.sparse.mm(b,torch.sparse.mm(b.transpose(0,1),x))+conv.bias
        if i<len(enc.conv_layers)-1:
            x=enc.dropout_layers[i](F.relu(x))
    return clf(x).detach().numpy()

def operators(p,t):
    prep=ROOT/'prepared'
    prep.mkdir(exist_ok=True)
    result={}
    for kind in KINDS:
        if kind!='coherent10':
            result[kind]=m.core.sparse_tensor(sp.load_npz(OLD/'prepared'/(p['target']+'_'+kind+'_B.npz')))
            continue
        path=prep/(p['target']+'_coherent10_B.npz')
        if not path.exists():
            coo=t['x'].coalesce()
            x=sp.csr_matrix((coo.values().numpy(),coo.indices().numpy()),shape=coo.shape)
            x=normalize(x)
            pool=np.load(OLD/'prepared'/(p['target']+'_pool.npz'))['pool']
            groups={tuple(sorted((int(a),int(b)))) for a,b in t['edges'].T if a!=b}
            chosen=[]
            for i,candidates in enumerate(pool):
                nodes=np.r_[i,candidates]
                cos=(x[nodes]@x[nodes].T).toarray()
                selected=[0]
                remaining=list(range(1,len(nodes)))
                for _ in range(5):
                    # Greedy gain to total within-group pairwise similarity.
                    score=cos[np.ix_(remaining,selected)].mean(1)
                    best=remaining[int(np.argmax(score))]
                    selected.append(best)
                    remaining.remove(best)
                members=nodes[selected]
                chosen.append(members)
                groups.add(tuple(sorted(map(int,members))))
            covered={v for group in groups for v in group}
            groups.update((i,) for i in range(len(t['y'])) if i not in covered)
            groups=sorted(groups)
            rr=[v for group in groups for v in group]
            cc=np.repeat(np.arange(len(groups)),list(map(len,groups)))
            h=sp.csr_matrix((np.ones(len(rr),dtype='float32'),(rr,cc)),shape=(len(t['y']),len(groups)))
            b=sp.diags(np.asarray(h.sum(1)).ravel()**-.5)@h@sp.diags(np.asarray(h.sum(0)).ravel()**-.5)
            sp.save_npz(path,b.tocsr())
            np.savez_compressed(prep/(p['target']+'_coherent10_members.npz'),members=np.asarray(chosen))
        result[kind]=m.core.sparse_tensor(sp.load_npz(path))
    return result

def train(task,variant):
    dest=ROOT/task/variant
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'outputs.npz').exists():
        print('ALREADY_COMPLETE',task,variant,flush=True)
        return
    p,s,t,g,rebuilt=data(task)
    random.seed(0)
    np.random.seed(0)
    scale=SCALES[variant]
    enc,clf,initial=model(g,rebuilt,scale)
    opt=torch.optim.Adam([v for module in (enc,clf) for v in module.parameters() if v.requires_grad],lr=.01,weight_decay=.001)
    source=m.source_data(g,rebuilt)
    anchors=[m.sampling_anchor_nodes(source,200,v) for v in (False,True)]
    identity=dict(task=task,variant=variant,scale=scale,source_indices_sha256=m.tensor_hash(s['indices']),initial_parameters_sha256=initial,anchor_hashes=[m.tensor_hash(torch.as_tensor(v)) for v in anchors],run_sha256=sha(__file__),seed=0,epochs=200,IF=10,loss='CE+CB+CD; full original source class counts; E33 nonnegative PPMI',target_labels='final reporting only',trainable_parameters=sum(v.numel() for module in (enc,clf) for v in module.parameters() if v.requires_grad))
    identity_path=dest/'protocol.json'
    if identity_path.exists():
        assert json.loads(identity_path.read_text())==identity
    else:
        identity_path.write_text(json.dumps(identity,indent=2))
    start=0
    history=[]
    if variant=='original':
        ck=torch.load(OLD/task/'checkpoint_0200.pt',weights_only=False)
        assert ck['code_hash']==sha(OLD/'run.py')
        enc.load_state_dict(ck['encoder'])
        clf.load_state_dict(ck['classifier'])
        history=ck['history']
        start=200
    else:
        checkpoints=sorted(dest.glob('checkpoint_*.pt'))
        if checkpoints:
            ck=torch.load(checkpoints[-1],weights_only=False)
            assert ck['identity']==identity
            enc.load_state_dict(ck['encoder'])
            clf.load_state_dict(ck['classifier'])
            opt.load_state_dict(ck['optimizer'])
            torch.set_rng_state(ck['rng'])
            start=ck['epoch']
            history=ck['history']
    begun=time.time()
    for epoch in range(start+1,201):
        enc.train();clf.train();opt.zero_grad()
        ls,lt,gs,gt=m.encode_views(enc,clf,g,epoch,'baseline')
        ce=F.cross_entropy(clf(gs),s['y'])
        cb=m.cross_branch_prototype_contrastive_loss(*anchors,ls,gs,s['y'],s['full_counts'],.5)
        cd=m.cross_domain_contrastive_loss(*anchors,ls,gs,lt+gt,s['y'])
        loss=ce+cb+cd
        assert torch.isfinite(loss)
        loss.backward();opt.step()
        history.append(dict(epoch=epoch,loss=float(loss.detach()),ce=float(ce.detach()),cb=float(cb.detach()),cd=float(cd.detach())))
        if epoch%25==0:
            print(task,variant,epoch,round(history[-1]['loss'],4),round(time.time()-begun,1),flush=True)
        if epoch%50==0:
            save_new(dest/f'checkpoint_{epoch:04d}.pt',dict(encoder=enc.state_dict(),classifier=clf.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),epoch=epoch,history=history,identity=identity))
    enc.eval();clf.eval()
    with torch.no_grad():
        target=clf(enc(g['target_x'],g['target_edges'],'target',False,'cpu')).numpy()
        if variant=='original':
            assert np.array_equal(target,np.load(OLD/task/'logits.npz')['global_logits'])
        outputs=dict(global_logits=target,target_y=t['y'].numpy(),source_y=s['y'].numpy(),source_counts=torch.bincount(s['y']).numpy())
        for use_comp in (True,False):
            outputs['source_'+str(use_comp)]=clf(enc(g['source_x'],g['source_edges'],'source',use_comp,'cpu')).numpy()
        for kind,b in operators(p,t).items():
            outputs[kind]=hyper_logits(enc,clf,b)
        norms=[]
        for i,c in enumerate(enc.compensation_layers):
            norms.append(dict(layer=i,raw_compensation_norm=float(c.compensation.norm(dim=1).mean()),effective_compensation_norm=float((c.compensation*scale).norm(dim=1).mean())))
    np.savez_compressed(dest/'outputs.npz',**outputs)
    (dest/'diagnostics.json').write_text(json.dumps(dict(norms=norms,history=history,original_reused=variant=='original',wall_seconds=time.time()-begun),indent=2))
    print('COMPLETE',task,variant,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--task',choices=TASKS,required=True)
    parser.add_argument('--variant',choices=SCALES,required=True)
    args=parser.parse_args()
    train(args.task,args.variant)
