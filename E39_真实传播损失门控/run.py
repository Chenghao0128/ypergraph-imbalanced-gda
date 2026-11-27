"""Train a soft membership gate through the exact normalized hypergraph propagation path."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import random

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
E36=next(ROOT.parent.glob('E36_*'));E37=next(ROOT.parent.glob('E37_*'))
spec=importlib.util.spec_from_file_location('e37run',E37/'run.py');e37=importlib.util.module_from_spec(spec);spec.loader.exec_module(e37)
e36=e37.e36;rp=e37.rp;TASK=e37.TASK
torch.set_num_threads(2)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Gate(torch.nn.Module):
    def __init__(self,d):
        super().__init__();self.net=torch.nn.Sequential(torch.nn.Linear(d,32),torch.nn.ReLU(),torch.nn.Linear(32,1))
    def forward(self,x):return torch.sigmoid(self.net(x)).squeeze(-1)


def original_groups(edges):
    return sorted({tuple(sorted((int(a),int(b)))) for a,b in edges.T if int(a)!=int(b)})


def soft_operator(edges,n,pool,weights):
    """Differentiable normalized incidence; original edges plus one weighted hyperedge per center."""
    groups=original_groups(edges);m=len(groups);k=pool.shape[1]
    base_r=torch.tensor([v for g in groups for v in g],dtype=torch.long)
    base_c=torch.repeat_interleave(torch.arange(m,dtype=torch.long),torch.tensor([len(g) for g in groups]))
    center_r=torch.arange(n,dtype=torch.long);center_c=torch.arange(m,m+n,dtype=torch.long)
    cand_r=torch.as_tensor(pool.reshape(-1),dtype=torch.long);cand_c=torch.repeat_interleave(torch.arange(m,m+n,dtype=torch.long),k)
    row=torch.cat([base_r,center_r,cand_r]);col=torch.cat([base_c,center_c,cand_c])
    values=torch.cat([torch.ones(len(base_r)+n,dtype=weights.dtype),weights.reshape(-1)])
    dv=torch.zeros(n,dtype=values.dtype).scatter_add(0,row,values).clamp_min(1e-8)
    de=torch.zeros(m+n,dtype=values.dtype).scatter_add(0,col,values).clamp_min(1e-8)
    normalized=values*dv[row].rsqrt()*de[col].rsqrt()
    return torch.sparse_coo_tensor(torch.stack([row,col]),normalized,(n,m+n)).coalesce()


def hyper_forward(enc,clf,b,domain):
    x=enc.features[domain]
    for i,conv in enumerate(enc.conv_layers):
        x=torch.sparse.mm(x,conv.weight) if x.is_sparse else x@conv.weight
        x=torch.sparse.mm(b,torch.sparse.mm(b.transpose(0,1),x))+conv.bias
        if i<len(enc.conv_layers)-1:x=enc.dropout_layers[i](F.relu(x))
    return clf(x)


def save_operator(path,b):
    q=b.detach().coalesce();idx=q.indices().cpu().numpy();val=q.values().cpu().numpy();sp.save_npz(path,sp.csr_matrix((val,(idx[0],idx[1])),shape=q.shape))


def hard_members(scores,pool):
    order=np.argsort(-scores,axis=1,kind='stable');members=[];counts=[]
    for i,row in enumerate(order):
        selected=[int(pool[i,j]) for j in row if scores[i,j]>=.5][:5]
        if len(selected)<2:selected=[]
        members.append(selected);counts.append(len(selected))
    return members,np.asarray(counts,dtype='int64')


def target_audit(members,counts,y,random_members):
    same=[];random_same=[];groups=[];random_groups=[]
    for i in np.flatnonzero(counts>0):
        a=y[np.asarray(members[i])]==y[i];b=y[np.asarray(random_members[i])]==y[i]
        same.extend(a.tolist());random_same.extend(b.tolist());groups.append(bool(a.all()));random_groups.append(bool(b.all()))
    return dict(posthoc_member_same=float(np.mean(same)) if same else None,posthoc_random_member_same=float(np.mean(random_same)) if random_same else None,posthoc_group_all_same=float(np.mean(groups)) if groups else None,posthoc_random_group_all_same=float(np.mean(random_groups)) if random_groups else None)


def run(seed):
    out=ROOT/f'seed{seed}';out.mkdir(exist_ok=True);final=out/'predictions.npz'
    if final.exists():print('ALREADY_COMPLETE',seed,flush=True);return
    random.seed(3900+seed);np.random.seed(3900+seed);torch.manual_seed(3900+seed)
    p,s,t,g,rebuilt=rp.base.data(TASK);enc,clf,initial,old=e36.load(seed,g,rebuilt)
    for module in (enc,clf):
        module.eval()
        for parameter in module.parameters():parameter.requires_grad_(False)
    with torch.no_grad():
        sg=enc(g['source_x'],g['source_edges'],'source',False,'cpu').numpy();sl=enc(g['source_x'],g['source_edges'],'source',False,'cpu',use_ppmi=False).numpy();tg=enc(g['target_x'],g['target_edges'],'target',False,'cpu').numpy();tl=enc(g['target_x'],g['target_edges'],'target',False,'cpu',use_ppmi=False).numpy();source_logits=clf(torch.from_numpy(sg));target_logits=clf(torch.from_numpy(tg)).numpy()
    assert np.array_equal(target_logits,old['global_logits'])
    sx=e36.csr(s['x']);tx=e36.csr(t['x']);spool=e36.source_pool(sx,ROOT/'source_pool_top10.npz');tpool=np.load(rp.base.OLD/'prepared'/(p['target']+'_pool.npz'))['pool']
    sf=e36.pair_features(sx,sg,sl,source_logits.numpy(),s['edges'],spool);tf=e36.pair_features(tx,tg,tl,target_logits,t['edges'],tpool)
    train,cal=e36.split_centers(s['y'].numpy(),seed);flat=sf[train].reshape(-1,sf.shape[-1]);mean=flat.mean(0);std=flat.std(0);std[std<1e-6]=1
    source_features=torch.from_numpy(((sf-mean)/std).astype('float32'));target_features=torch.from_numpy(((tf-mean)/std).astype('float32'))
    gate=Gate(sf.shape[-1]);opt=torch.optim.Adam(gate.parameters(),lr=.01,weight_decay=.001)
    counts=torch.bincount(s['y']);class_weight=(counts.sum()/(len(counts)*counts)).float();history=[]
    for epoch in range(1,121):
        gate.train();opt.zero_grad();weights=gate(source_features);b=soft_operator(s['edges'],len(s['y']),spool,weights);hyper=hyper_forward(enc,clf,b,'source');mixed=.75*source_logits+.25*hyper;ce=F.cross_entropy(mixed[train],s['y'][train],weight=class_weight);sparse=.02*weights.mean();loss=ce+sparse
        assert torch.isfinite(loss);loss.backward();opt.step()
        with torch.no_grad():
            pred=mixed[cal].argmax(1);cal_acc=float((pred==s['y'][cal]).float().mean());history.append(dict(epoch=epoch,loss=float(loss),ce=float(ce),sparse=float(sparse),gate_mean=float(weights.mean()),gate_ge_05=float((weights>=.5).float().mean()),cal_accuracy=cal_acc))
        if epoch%30==0:print('TRAIN',seed,epoch,round(float(loss),5),round(float(weights.mean()),4),round(cal_acc,4),flush=True)
    gate.eval()
    with torch.no_grad():source_gate=gate(source_features).numpy();target_gate=gate(target_features).numpy()
    soft=soft_operator(t['edges'],len(t['y']),tpool,torch.from_numpy(target_gate.astype('float32')));save_operator(out/'soft_gate_B.npz',soft)
    rng=np.random.default_rng(39000+seed);shuffled=target_gate.copy()
    for row in shuffled:rng.shuffle(row)
    shuffle_b=soft_operator(t['edges'],len(t['y']),tpool,torch.from_numpy(shuffled.astype('float32')));save_operator(out/'soft_shuffle_B.npz',shuffle_b)
    uniform=np.repeat(target_gate.mean(1,keepdims=True),target_gate.shape[1],axis=1);uniform_b=soft_operator(t['edges'],len(t['y']),tpool,torch.from_numpy(uniform.astype('float32')));save_operator(out/'soft_uniform_B.npz',uniform_b)
    members,member_counts=hard_members(target_gate,tpool);random_members=e36.matched_random(tpool,member_counts,39000+seed);hard_b,hard_groups,binary_groups=e36.operator(t['edges'],len(t['y']),members,out/'hard_gate_B.npz');random_b,random_groups,_=e36.operator(t['edges'],len(t['y']),random_members,out/'hard_matched_B.npz')
    with torch.no_grad():
        logits=dict(global_logits=old['global_logits'],binary=old['binary'],top5=old['top5'],soft_gate=hyper_forward(enc,clf,soft,'target').numpy(),soft_shuffle=hyper_forward(enc,clf,shuffle_b,'target').numpy(),soft_uniform=hyper_forward(enc,clf,uniform_b,'target').numpy(),hard_gate=rp.base.hyper_logits(enc,clf,hard_b),hard_matched=rp.base.hyper_logits(enc,clf,random_b))
    e37data=np.load(E37/f'seed{seed}/predictions.npz');logits['e37_rank']=e37data['within_center_rank']
    np.savez_compressed(final,target_y=t['y'].numpy(),source_y=s['y'].numpy(),source_counts=counts.numpy(),source_gate=source_gate,target_gate=target_gate,**logits)
    np.savez_compressed(out/'members.npz',counts=member_counts,hard_gate=np.asarray([np.asarray(x,dtype='int64') for x in members],dtype=object),hard_matched=np.asarray([np.asarray(x,dtype='int64') for x in random_members],dtype=object))
    ty=t['y'].numpy();audit=dict(seed=seed,epochs=120,loss='source class-balanced CE through exact normalized propagation at alpha=0.25 + 0.02 mean gate',initial_hash=initial,source_indices_sha256=rp.base.m.tensor_hash(s['indices']),gate_parameters=sum(x.numel() for x in gate.parameters()),source_gate_quantiles=np.quantile(source_gate,[0,.1,.25,.5,.75,.9,1]).tolist(),target_gate_quantiles=np.quantile(target_gate,[0,.1,.25,.5,.75,.9,1]).tolist(),target_gate_mean=float(target_gate.mean()),hard_accepted_centers=int((member_counts>0).sum()),hard_accepted_fraction=float((member_counts>0).mean()),hard_selected_members=int(member_counts.sum()),hard_member_count_distribution={str(k):int((member_counts==k).sum()) for k in range(6)},hard_groups=hard_groups,random_groups=random_groups,binary_groups=binary_groups,**target_audit(members,member_counts,ty,random_members),history=history,target_labels_usage='final reporting audit only',run_sha256=sha(__file__))
    (out/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');torch.save(dict(gate=gate.state_dict(),mean=mean,std=std,seed=seed),out/'gate.pt');print('COMPLETE',seed,round(audit['target_gate_mean'],4),round(audit['hard_accepted_fraction'],4),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,choices=[0,1,2],required=True);run(parser.parse_args().seed)
