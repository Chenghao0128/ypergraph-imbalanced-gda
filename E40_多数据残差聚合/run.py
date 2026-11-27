"""Multi-dataset node-wise residual gating between binary and Top5 propagation."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import random
import sys

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent;PARENT=ROOT.parent
E33=next(PARENT.glob('E33_*'));E34=next(PARENT.glob('E34_*'));E35=next(PARENT.glob('E35_*'));E36=next(PARENT.glob('E36_*'))
spec=importlib.util.spec_from_file_location('e36run',E36/'run.py');e36=importlib.util.module_from_spec(spec);spec.loader.exec_module(e36);rp=e36.rp
sys.path.insert(0,str(E33))
spec33=importlib.util.spec_from_file_location('e33run',E33/'run.py');e33=importlib.util.module_from_spec(spec33);spec33.loader.exec_module(e33)
torch.set_num_threads(4)

TASKS={
 'twitch_es_to_twitch_de':('reduced','twitch_es','twitch_de'),
 'airport_usa_to_airport_europe':('reduced','airport_usa','airport_europe'),
 'twitch_engb_to_twitch_de':('e33','twitch_engb','twitch_de'),
 'airport_europe_to_airport_usa':('e33','airport_europe','airport_usa'),
}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class NodeGate(torch.nn.Module):
    def __init__(self,d):super().__init__();self.net=torch.nn.Sequential(torch.nn.Linear(d,16),torch.nn.ReLU(),torch.nn.Linear(16,1))
    def forward(self,x):return torch.sigmoid(self.net(x)).squeeze(-1)


def split(y,seed):
    rng=np.random.default_rng(4000+seed);train=[];cal=[]
    for c in np.unique(y):
        idx=np.flatnonzero(y==c);rng.shuffle(idx);cut=max(1,int(round(.2*len(idx))));cal.extend(idx[:cut]);train.extend(idx[cut:])
    return np.asarray(sorted(train)),np.asarray(sorted(cal))


def make_graph(s,t):
    g={}
    for side,d in [('source',s),('target',t)]:g.update({side+'_x':d['x'],side+'_y':d['y'] if side=='source' else torch.zeros(len(d['y']),dtype=torch.long),side+'_edges':d['edges'],side+'_global_edges':d['global_edges'],side+'_global_norm':d['global_norm']})
    return g,dict(edges=s['global_edges'],norm=s['global_norm'])


def load(task,seed):
    mode,source,target=TASKS[task]
    if mode=='reduced':
        p,s,t,g,rebuilt=rp.base.data(task);enc,clf,initial=rp.new_model(g,rebuilt,.1,seed)
        path=(E34/task/'reduced/checkpoint_0200.pt') if seed==0 else (E35/task/f'reduced_seed{seed}/checkpoint_0200.pt')
        ck=torch.load(path,weights_only=False);enc.load_state_dict(ck['encoder']);clf.load_state_dict(ck['classifier'])
    else:
        assert seed==0;s=e33.prepare(source,True);t=e33.prepare(target,False);g,rebuilt=make_graph(s,t);enc,clf=e33.m.new_model(g,rebuilt,None);initial=e33.m.parameter_hash(enc,clf);ck=torch.load(E33/task/'checkpoint_0200.pt',weights_only=False);enc.load_state_dict(ck['encoder']);clf.load_state_dict(ck['classifier']);p=dict(source=source,target=target)
    enc.eval();clf.eval()
    for module in (enc,clf):
        for v in module.parameters():v.requires_grad_(False)
    return p,s,t,g,enc,clf,initial


def pool(x,path):return e36.source_pool(e36.csr(x),path)


def operator(edges,n,candidates,top5,path):
    if path.exists():return rp.base.m.core.sparse_tensor(sp.load_npz(path))
    groups={tuple(sorted((int(a),int(b)))) for a,b in edges.T if int(a)!=int(b)}
    if top5:groups.update(tuple(sorted((i,*map(int,row[:5])))) for i,row in enumerate(candidates))
    covered={v for group in groups for v in group};groups.update((i,) for i in range(n) if i not in covered);groups=sorted(groups);rr=[v for group in groups for v in group];cc=np.repeat(np.arange(len(groups)),list(map(len,groups)));h=sp.csr_matrix((np.ones(len(rr),dtype='float32'),(rr,cc)),shape=(n,len(groups)));b=sp.diags(np.asarray(h.sum(1)).ravel()**-.5)@h@sp.diags(np.asarray(h.sum(0)).ravel()**-.5);sp.save_npz(path,b.tocsr());return rp.base.m.core.sparse_tensor(b.tocsr())


def representation(enc,b,domain):
    x=enc.features[domain]
    for i,conv in enumerate(enc.conv_layers):
        x=torch.sparse.mm(x,conv.weight) if x.is_sparse else x@conv.weight;x=torch.sparse.mm(b,torch.sparse.mm(b.T,x))+conv.bias
        if i<len(enc.conv_layers)-1:x=enc.dropout_layers[i](F.relu(x))
    return x


def entropy(prob):return -(prob*torch.log(prob.clamp_min(1e-12))).sum(1)/np.log(prob.shape[1])


def node_features(zb,zh,clf,edges):
    with torch.no_grad():lb=clf(zb);lh=clf(zh);pb=F.softmax(lb,1);ph=F.softmax(lh,1);mb=torch.topk(pb,2,dim=1).values;mh=torch.topk(ph,2,dim=1).values;cos=F.cosine_similarity(zb,zh);diff=(zh-zb).norm(dim=1)/(zb.norm(dim=1)+1e-8);degree=torch.bincount(edges[0],minlength=len(zb)).float();degree=torch.log1p(degree);degree=degree/(degree.max()+1e-8);agree=(lb.argmax(1)==lh.argmax(1)).float();features=torch.stack([entropy(pb),entropy(ph),pb.max(1).values,ph.max(1).values,mb[:,0]-mb[:,1],mh[:,0]-mh[:,1],agree,cos,diff,degree],1)
    return features,lb,lh


def accuracy(logits,y,index):return float((logits[index].argmax(1)==y[index]).float().mean())


def run(task,seed):
    if TASKS[task][0]=='e33' and seed!=0:raise ValueError('E33 reverse directions only have seed0')
    out=ROOT/task/f'seed{seed}';out.mkdir(parents=True,exist_ok=True);final=out/'predictions.npz'
    if final.exists():print('ALREADY_COMPLETE',task,seed,flush=True);return
    random.seed(4000+seed);np.random.seed(4000+seed);torch.manual_seed(4000+seed)
    p,s,t,g,enc,clf,initial=load(task,seed);spool=pool(s['x'],out/'source_pool_top10.npz');tpool=pool(t['x'],out/'target_pool_top10.npz')
    sb=operator(s['edges'],len(s['y']),spool,False,out/'source_binary_B.npz');sh=operator(s['edges'],len(s['y']),spool,True,out/'source_top5_B.npz');tb=operator(t['edges'],len(t['y']),tpool,False,out/'target_binary_B.npz');th=operator(t['edges'],len(t['y']),tpool,True,out/'target_top5_B.npz')
    with torch.no_grad():
        sbz=representation(enc,sb,'source');shz=representation(enc,sh,'source');tbz=representation(enc,tb,'target');thz=representation(enc,th,'target');global_logits=clf(enc(g['target_x'],g['target_edges'],'target',False,'cpu')).numpy()
    sf,sbl,shl=node_features(sbz,shz,clf,s['edges']);tf,tbl,thl=node_features(tbz,thz,clf,t['edges']);train,cal=split(s['y'].numpy(),seed);mean=sf[train].mean(0);std=sf[train].std(0).clamp_min(1e-6);sf=(sf-mean)/std;tf=(tf-mean)/std
    counts=torch.bincount(s['y']);cw=(counts.sum()/(len(counts)*counts)).float();gate=NodeGate(sf.shape[1]);scalar=torch.nn.Parameter(torch.tensor(0.));opt=torch.optim.Adam(gate.parameters(),lr=.01,weight_decay=.001);sopt=torch.optim.Adam([scalar],lr=.01);history=[]
    for epoch in range(1,201):
        gate.train();opt.zero_grad();gv=gate(sf);z=sbz+gv[:,None]*(shz-sbz);logits=clf(z);loss=F.cross_entropy(logits[train],s['y'][train],weight=cw);loss.backward();opt.step()
        sopt.zero_grad();sg=torch.sigmoid(scalar);slogits=clf(sbz+sg*(shz-sbz));sloss=F.cross_entropy(slogits[train],s['y'][train],weight=cw);sloss.backward();sopt.step()
        if epoch==1 or epoch%20==0:history.append(dict(epoch=epoch,node_loss=float(loss.detach()),scalar_loss=float(sloss.detach()),source_gate_mean=float(gv.detach().mean()),source_gate_std=float(gv.detach().std()),scalar_gate=float(sg.detach()),node_cal_accuracy=accuracy(logits.detach(),s['y'],cal),scalar_cal_accuracy=accuracy(slogits.detach(),s['y'],cal)))
    gate.eval()
    with torch.no_grad():
        source_gate=gate(sf);target_gate=gate(tf);scalar_gate=torch.sigmoid(scalar);node_logits=clf(tbz+target_gate[:,None]*(thz-tbz));scalar_logits=clf(tbz+scalar_gate*(thz-tbz));uniform_logits=clf(tbz+target_gate.mean()*(thz-tbz));rng=np.random.default_rng(40000+seed);perm=torch.from_numpy(rng.permutation(len(target_gate)));shuffle_gate=target_gate[perm];shuffle_logits=clf(tbz+shuffle_gate[:,None]*(thz-tbz))
    np.savez_compressed(final,target_y=t['y'].numpy(),source_y=s['y'].numpy(),source_counts=counts.numpy(),global_logits=global_logits,binary=tbl.numpy(),top5=thl.numpy(),node_gate=node_logits.numpy(),scalar_gate=scalar_logits.numpy(),uniform_gate=uniform_logits.numpy(),shuffle_gate=shuffle_logits.numpy(),source_gate=source_gate.numpy(),target_gate=target_gate.numpy(),shuffle_values=shuffle_gate.numpy())
    audit=dict(task=task,seed=seed,mode=TASKS[task][0],source=p['source'],target=p['target'],initial_hash=initial,source_indices_sha256=rp.base.m.tensor_hash(s['indices']),gate_parameters=sum(v.numel() for v in gate.parameters()),target_gate_quantiles=np.quantile(target_gate.numpy(),[0,.1,.25,.5,.75,.9,1]).tolist(),target_gate_mean=float(target_gate.mean()),target_gate_std=float(target_gate.std()),scalar_gate=float(scalar_gate),history=history,epochs=200,loss='source class-balanced CE; fixed binary/top5 representations; no target labels',run_sha256=sha(__file__),target_labels_usage='final evaluation only')
    (out/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');torch.save(dict(gate=gate.state_dict(),scalar=scalar.detach(),mean=mean,std=std),out/'gates.pt');print('COMPLETE',task,seed,round(audit['target_gate_mean'],4),round(audit['scalar_gate'],4),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--task',choices=TASKS,required=True);a.add_argument('--seed',type=int,choices=[0,1,2],required=True);x=a.parse_args();run(x.task,x.seed)
