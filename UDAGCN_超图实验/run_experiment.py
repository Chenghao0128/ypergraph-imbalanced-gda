"""Auditable CPU/GPU pilot: repaired UDAGCN core, source-only HGNN channel.

Target labels are evaluated ONLY after the fixed final epoch. No target model
selection. Source labels are all visible after optional induced-subgraph sampling.
"""
import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.neighbors import NearestNeighbors
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent


def sparse_tensor(a, device='cpu'):
    a = a.tocoo()
    return torch.sparse_coo_tensor(np.stack([a.row, a.col]), a.data.astype('float32'),
                                   a.shape, device=device).coalesce()


def normalize(a):
    deg = np.asarray(a.sum(1)).ravel()
    inv = np.zeros_like(deg, dtype=float)
    np.power(deg, -0.5, out=inv, where=deg > 0)
    return (sp.diags(inv) @ a @ sp.diags(inv)).astype('float32').tocsr()


def load_domain(name):
    cache = ROOT/'cache'
    cache.mkdir(exist_ok=True)
    xf, af, yf = [cache/f'{name}_{s}' for s in ['x.npz', 'a.npz', 'y.npy']]
    if xf.exists():
        return sp.load_npz(xf), sp.load_npz(af), np.load(yf)
    raw = ROOT/'data_download'/'extracted'/'data'/name/'raw'
    print('Parsing raw features:', name, flush=True)
    x = sp.csr_matrix(np.loadtxt(raw/f'{name}_docs.txt', delimiter=',', dtype='float32'))
    e = np.loadtxt(raw/f'{name}_edgelist.txt', delimiter=',', dtype=int)
    y = np.loadtxt(raw/f'{name}_labels.txt', dtype=int)
    a = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(y), len(y)))
    a = a.maximum(a.T)
    a.data[:] = 1
    a.setdiag(0); a.eliminate_zeros()
    sp.save_npz(xf, x); sp.save_npz(af, a); np.save(yf, y)
    return x, a, y


def subsample_source(x, a, y, imbalance, seed):
    """Natural: retain graph. IF>=1: rank classes by natural count, exponential
    target counts with feasible head size; sample induced graph, all labels visible.
    """
    if imbalance == 0:
        idx = np.arange(len(y))
    else:
        counts = np.bincount(y)
        order = np.argsort(-counts, kind='stable')
        # Lower the head count if needed: otherwise natural ACM IF=14.66
        # prevents a requested IF=10 from being attained by capping tails alone.
        head = min(float(counts[c])*imbalance**(rank/(len(order)-1))
                   for rank,c in enumerate(order))
        rng = np.random.default_rng(seed)
        kept = []
        for rank, c in enumerate(order):
            n = min(counts[c], max(1, int(head*imbalance**(-rank/(len(order)-1)))))
            kept.extend(rng.choice(np.flatnonzero(y == c), n, replace=False))
        idx = np.sort(kept)
    return x[idx], a[idx][:, idx].tocsr(), y[idx], idx


def ppmi(a, seed, walks=40, path_len=10):
    """Match original random-walk probability recipe; clip negative PMI (paper).
    Cache by full source graph and seed. One fixed PPMI per domain used in both layers.
    """
    sig = hashlib.sha256(a.indptr.tobytes()+a.indices.tobytes()+str(seed).encode()).hexdigest()[:16]
    path = ROOT/'cache'/f'ppmi_{sig}_w{walks}_l{path_len}.npz'
    if path.exists():
        return sp.load_npz(path)
    rng = np.random.default_rng(seed)
    n = a.shape[0]
    neighbors = [a.indices[a.indptr[i]:a.indptr[i+1]] for i in range(n)]
    counters = [Counter() for _ in range(n)]
    for _ in range(walks):
        for start in range(n):
            cur = start
            for _ in range(rng.integers(1, path_len+1)):
                ns = neighbors[cur]
                if not len(ns): break
                cur = int(ns[rng.integers(len(ns))])
                counters[start][cur] += 1
    r, c, v = [], [], []
    for i, ct in enumerate(counters):
        total = sum(ct.values())
        for j, count in ct.items():
            r.append(i); c.append(j); v.append(count/total)
    r, c, v = np.asarray(r), np.asarray(c), np.asarray(v)
    marg = np.bincount(c, weights=v, minlength=n)
    v = np.maximum(np.log(v/marg[c]*np.count_nonzero(marg)/path_len), 0)
    p = sp.csr_matrix((v, (r, c)), shape=(n, n)); p.eliminate_zeros()
    p = normalize(p+sp.eye(n))
    sp.save_npz(path, p)
    return p


def top_rows(a, k):
    a = a.tocsr(); rr, cc, vv = [], [], []
    for i in range(a.shape[0]):
        lo, hi = a.indptr[i:i+2]
        ids = np.arange(lo, hi)
        if len(ids)>k:
            ids = ids[np.argpartition(a.data[ids], -k)[-k:]]
        rr.extend([i]*len(ids)); cc.extend(a.indices[ids]); vv.extend(a.data[ids])
    return sp.csr_matrix((vv, (rr, cc)), shape=a.shape, dtype='float32')


def diffusion(a, alpha=0.05, k=32, steps=100):
    """Row-stochastic PPR recurrence, top-k after each step (approximation).
    Row v represents influence/reachability from v; differs in orientation from
    printed AD^-1. Avoid dense N x N inverse on laptop.
    """
    n = a.shape[0]
    deg = np.asarray(a.sum(1)).ravel()
    trans = sp.diags(1/np.maximum(deg, 1)) @ a
    isolated = np.flatnonzero(deg == 0)
    trans = trans + sp.csr_matrix((np.ones(len(isolated)), (isolated, isolated)), shape=a.shape)
    eye = sp.eye(n, format='csr', dtype='float32')
    s = eye
    for _ in range(steps):
        s = top_rows(alpha*eye+(1-alpha)*(s@trans), k)
    return s


def select_supported_leader(s, a, y, cls):
    """Minimum structural support, NOT a guarantee of semantic reliability.
    Exclude zero-degree candidates and require positive nonself in-class reach.
    Remove diagonal mass from both the in-class and total score terms.
    No renormalization, changed weights, or target information.
    """
    members=np.flatnonzero(y==cls)
    degree=np.diff(a.indptr)
    diagonal=s.diagonal()
    total=np.asarray(s.sum(1)).ravel()
    inside=np.asarray(s[:,members].sum(1)).ravel()
    inside_other=np.maximum(inside-diagonal,0)
    outside=np.maximum(total-inside,0)
    eligible=members[(degree[members]>0)&(inside_other[members]>1e-12)]
    details={'members':len(members),'eligible_candidates':len(eligible),
             'isolated_candidates':int(np.count_nonzero(degree[members]==0)),
             'rule':'degree>0 and positive nonself in-class diffusion mass; diagonal excluded'}
    if not len(eligible):
        details['skip_reason']='no structurally supported candidate'
        return None,details
    score=.2*inside_other-.8*outside
    leader=int(eligible[np.argmax(score[eligible])])
    details.update({'selected_degree':int(degree[leader]),'nonself_inclass_mass':float(inside_other[leader]),
                    'outside_mass':float(outside[leader]),'excluded_self_mass':float(diagonal[leader]),
                    'score':float(score[leader])})
    return leader,details


def build_hypergraph(x, a, y, variant, k=5):
    n = len(y)
    edges = set()
    r,c = sp.triu(a, k=1).nonzero()
    edges.update(tuple(sorted((int(i),int(j)))) for i,j in zip(r,c))
    adj_n = len(edges)
    if variant in ['generator', 'enhanced', 'enhanced_fixed']:
        nbr = NearestNeighbors(n_neighbors=min(k+1,n), metric='cosine', algorithm='brute', n_jobs=1)
        nbr.fit(x)
        for lo in range(0,n,256):
            ids = nbr.kneighbors(x[lo:lo+256], return_distance=False)
            for off, row in enumerate(ids):
                i=lo+off
                members=[int(j) for j in row if j!=i][:k]
                edges.add(tuple(sorted(set([i]+members))))
    gen_n = len(edges)
    leaders = {}
    leader_diagnostics = {}
    if variant in ['enhanced','enhanced_fixed']:
        s=diffusion(a)
        total=np.asarray(s.sum(1)).ravel()
        counts=np.bincount(y)
        for cls in np.flatnonzero(counts < counts.mean()):
            members=np.flatnonzero(y==cls)
            if variant=='enhanced_fixed':
                leader,details=select_supported_leader(s,a,y,cls)
                leader_diagnostics[int(cls)]=details
                if leader is None: continue
            else:
                inside=np.asarray(s[:,members].sum(1)).ravel()
                score=0.2*inside-0.8*(total-inside)
                leader=int(members[np.argmax(score[members])])
            leaders[int(cls)]=leader
            for i in members:
                row=s.getrow(i)
                friends=row.indices[row.data>0.1]
                edges.add(tuple(sorted(set([int(i),leader]+friends.tolist()))))
    # Singleton only for uncovered nodes, ensuring well-defined propagation.
    covered=set(v for edge in edges for v in edge)
    edges.update((i,) for i in range(n) if i not in covered)
    edges=sorted(edges)
    rows=[];cols=[]
    for j,edge in enumerate(edges):rows.extend(edge);cols.extend([j]*len(edge))
    h=sp.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(n,len(edges)),dtype='float32')
    dv=np.asarray(h.sum(1)).ravel(); de=np.asarray(h.sum(0)).ravel()
    left=sp.diags(1/np.sqrt(dv))@h@sp.diags(1/np.sqrt(de))
    stats={'adj_edges':adj_n,'generator_edges':gen_n,'total_hyperedges':len(edges),
           'incidences':h.nnz,'leaders':leaders,'mean_size':float(de.mean()),'max_size':int(de.max())}
    if variant=='enhanced_fixed':stats['leader_diagnostics']=leader_diagnostics
    return left.tocsr(),stats


class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,rate):ctx.rate=rate;return x.view_as(x)
    @staticmethod
    def backward(ctx,g):return -ctx.rate*g,None


class Model(nn.Module):
    def __init__(self,dim,classes,hidden=128,out=16):
        super().__init__()
        self.w1=nn.Parameter(torch.empty(dim,hidden));self.w2=nn.Parameter(torch.empty(hidden,out))
        nn.init.xavier_uniform_(self.w1);nn.init.xavier_uniform_(self.w2)
        self.b1=nn.Parameter(torch.zeros(hidden));self.b2=nn.Parameter(torch.zeros(out))
        self.att=nn.Linear(out,1)
        self.cls=nn.Linear(out,classes)
        self.domain=nn.Sequential(nn.Linear(out,40),nn.ReLU(),nn.Dropout(.1),nn.Linear(40,2))

    def encode(self,x,local,global_p,h=None,eta=.25):
        first=torch.sparse.mm(x,self.w1)
        def branch(op):
            z=F.dropout(F.relu(op(first)+self.b1),p=.1,training=self.training)
            return op(z@self.w2)+self.b2
        zl=branch(lambda z:torch.sparse.mm(local,z))
        zg=branch(lambda z:torch.sparse.mm(global_p,z))
        stack=torch.stack([zl,zg],dim=1)
        z=(stack*torch.softmax(self.att(stack),dim=1)).sum(1)
        if h is not None:
            # B B^T = Dv^-1/2 H De^-1 H^T Dv^-1/2; weights all one.
            ht=h.transpose(0,1).coalesce()
            zh=branch(lambda t:torch.sparse.mm(h,torch.sparse.mm(ht,t)))
            z=(1-eta)*z+eta*zh
        return z


def metrics(pred,y,c,tail):
    rec=recall_score(y,pred,labels=list(range(c)),average=None,zero_division=0)
    return {'accuracy':accuracy_score(y,pred),'macro_f1':f1_score(y,pred,labels=list(range(c)),average='macro',zero_division=0),
            'balanced_accuracy':balanced_accuracy_score(y,pred),'per_class_recall':rec.tolist(),
            'source_tail_recall':float(rec[tail].mean()),'predicted_counts':np.bincount(pred,minlength=c).tolist()}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',default='acm');ap.add_argument('--target',default='dblp')
    ap.add_argument('--seeds',type=int,nargs='+',default=[200,201,202])
    ap.add_argument('--ifs',type=float,nargs='+',default=[0,10])
    ap.add_argument('--variants',nargs='+',default=['baseline','generator','enhanced'])
    ap.add_argument('--epochs',type=int,default=200);ap.add_argument('--eta',type=float,default=.25)
    ap.add_argument('--threads',type=int,default=4);ap.add_argument('--device',default='cpu')
    ap.add_argument('--legacy-mean-penalty',action='store_true',help='Historical reproduction only: restore the old linear mean penalty')
    ap.add_argument('--save-analysis',action='store_true',help='Save final checkpoint and target probabilities for post-hoc mechanism analysis')
    ap.add_argument('--output',default='results_no_mean');args=ap.parse_args()
    torch.set_num_threads(args.threads)
    out=ROOT/args.output;out.mkdir(exist_ok=True)
    xs,as_,ys=load_domain(args.source);xt,at,yt_eval=load_domain(args.target)
    assert xs.shape[1]==xt.shape[1]
    for imb in args.ifs:
        for seed in args.seeds:
            x,a,y,idx=subsample_source(xs,as_,ys,imb,seed)
            counts=np.bincount(y);classes=len(counts);tail=np.flatnonzero(counts<counts.mean())
            print('Preparing',args.source,args.target,'IF',imb,'seed',seed,'counts',counts.tolist(),flush=True)
            ls,lt=normalize(a+sp.eye(len(y))),normalize(at+sp.eye(len(yt_eval)))
            ps,pt=ppmi(a,seed),ppmi(at,seed+10000)
            tensors=[sparse_tensor(v,args.device) for v in [x,xt,ls,lt,ps,pt]]
            sx,tx,sl,tl,sg,tg=tensors
            sy=torch.tensor(y,device=args.device)
            for variant in args.variants:
                name=f'{args.source}_to_{args.target}_if{imb:g}_seed{seed}_{variant}'
                result_path=out/(name+'.json')
                if result_path.exists():
                    old=json.loads(result_path.read_text(encoding='utf8'))
                    if old['config'].get('legacy_mean_penalty',True)!=args.legacy_mean_penalty:
                        raise ValueError('Loss recipe differs from saved result; use a new output directory.')
                    print('Skip existing',name,flush=True);continue
                random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
                h=None;hstats=None
                start=time.time()
                if variant!='baseline':
                    hs,hstats=build_hypergraph(x,a,y,variant)
                    h=sparse_tensor(hs,args.device)
                    print('Hypergraph',hstats,flush=True)
                # Identical parameter counts and initialization across variants.
                model=Model(x.shape[1],classes).to(args.device)
                opt=torch.optim.Adam(model.parameters(),lr=.003)
                history=[]
                for epoch in range(1,args.epochs+1):
                    model.train();opt.zero_grad()
                    zs=model.encode(sx,sl,sg,h,args.eta);zt=model.encode(tx,tl,tg)
                    lc=F.cross_entropy(model.cls(zs),sy)
                    # Default repair: remove the signed linear penalty. No added L2/weight decay.
                    reg=sum(p.mean()*.003 for n,p in model.named_parameters() if n in ['w1','w2'] or 'weight' in n) if args.legacy_mean_penalty else 0.
                    rate=min((epoch+1)/args.epochs,.05)
                    ds=model.domain(Reverse.apply(zs,rate));dt=model.domain(Reverse.apply(zt,rate))
                    ld=F.cross_entropy(ds,torch.zeros(len(y),dtype=torch.long,device=args.device))+F.cross_entropy(dt,torch.ones(len(yt_eval),dtype=torch.long,device=args.device))
                    lp=F.log_softmax(model.cls(zt),dim=-1)
                    le=-(lp.exp()*lp).sum(-1).mean()
                    loss=lc+reg+ld+le*(epoch/args.epochs*.01)
                    if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
                    loss.backward();opt.step()
                    if epoch%25==0 or epoch==1 or epoch==args.epochs:
                        rec={'epoch':epoch,'source_ce':float(lc.detach()),'domain_ce':float(ld.detach()),'target_entropy':float(le.detach())}
                        history.append(rec);print(name,rec,'elapsed',round(time.time()-start,1),flush=True)
                model.eval()
                with torch.no_grad():
                    final_logits=model.cls(model.encode(tx,tl,tg))
                    pred=final_logits.argmax(-1).cpu().numpy()
                # The only access to target ground-truth values in this experiment.
                result={'config':vars(args),'source':args.source,'target':args.target,'imbalance_setting':imb,
                        'seed':seed,'variant':variant,'source_counts':counts.tolist(),
                        'actual_source_if':float(counts.max()/counts.min()),'target_counts_for_reporting_only':np.bincount(yt_eval).tolist(),
                        'tail_classes_from_source':tail.tolist(),'hypergraph':hstats,
                        'metrics':metrics(pred,yt_eval,classes,tail),'seconds':time.time()-start,
                        'history':history,'parameter_count':sum(p.numel() for p in model.parameters()),
                        'source_index_sha256':hashlib.sha256(idx.tobytes()).hexdigest(),
                        'model_selection':'fixed final epoch, no target-label selection',
                        'loss_recipe':'legacy_mean' if args.legacy_mean_penalty else 'no_mean_v1',
                        'training_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        'torch_version':torch.__version__}
                result_path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
                extra={}
                if args.save_analysis:
                    extra['target_probabilities']=final_logits.softmax(-1).cpu().numpy()
                    torch.save({'model_state':model.state_dict(),'config':vars(args),'source_original_indices':idx.tolist()},out/(name+'_checkpoint.pt'))
                np.savez_compressed(out/(name+'_predictions.npz'),target_predictions=pred,source_original_indices=idx,**extra)
                from visualize_run import plot_run
                plot_run(result,pred,yt_eval,out/(name+'.png'))
                print('RESULT',name,result['metrics'],flush=True)


if __name__=='__main__':main()
