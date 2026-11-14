"""Factorial losses with exact E09 full-loss replay and matched RNG streams."""
from common import *
e.ROOT=Path(__file__).resolve().parent.parent/'跨图类型验证'
import itertools
PAIRS=list(itertools.permutations(['airport_brazil','airport_europe','airport_usa'],2))+list(itertools.permutations(['webkb_cornell','webkb_texas','webkb_wisconsin'],2))
def load(name):
 p=e.ROOT/'prepared';q=e.ROOT/('prepared_aligned' if name.startswith('webkb_') else 'prepared')
 return sp.load_npz(p/f'{name}_x.npz'),sp.load_npz(p/f'{name}_a.npz'),np.load(q/f'{name}_y.npy')
def sample(name):
 x,a,y=load(name)
 return e.subsample_source(x,a,y,0 if name.startswith('webkb_') else 10,200)
def construct(x,a,mode):
 from sklearn.neighbors import NearestNeighbors
 from sklearn.preprocessing import normalize
 n=x.shape[0];xx=normalize(x,norm='l2');nn=NearestNeighbors(n_neighbors=min(6,n),metric='cosine',algorithm='brute').fit(x)
 dist,ids=nn.kneighbors(x)
 nbr=[[(int(j),float(1-d)) for d,j in zip(ds,js) if j!=i][:5] for i,(ds,js) in enumerate(zip(dist,ids))]
 sets=[set(j for j,_ in v) for v in nbr]
 edges={tuple(sorted((int(i),int(j)))):1. for i,j in zip(*sp.triu(a,k=1).nonzero())};orig=len(edges)
 groups=[]
 for i,row in enumerate(nbr):
  members=[i]
  for j,sim in row:
   if mode=='source_mutual' and (sim<=0 or i not in sets[j]):continue
   if mode=='source_coherent':
    sims=(xx[j]@xx[members].T).toarray().ravel()
    if np.min(sims)<.5:continue
   members.append(j)
  group=tuple(sorted(members));weight=1.
  if mode=='source_weighted' and len(group)>1:
   sims=(xx[list(group)]@xx[list(group)].T).toarray();weight=float(np.clip(sims[np.triu_indices(len(group),1)].mean(),.001,1.))
  # Original binary edges always keep weight1; duplicate groups merge by maximum weight.
  edges[group]=max(edges.get(group,0),weight);groups.append(group)
 covered=set(v for g in edges for v in g)
 for i in range(n):
  if i not in covered:edges[(i,)]=1.
 rr=[];cc=[];ordered=sorted(edges);weights=np.array([edges[g] for g in ordered],dtype='float32')
 for j,g in enumerate(ordered):rr.extend(g);cc.extend([j]*len(g))
 h=sp.csr_matrix((np.ones(len(rr),dtype='float32'),(rr,cc)),shape=(n,len(ordered)));de=np.asarray(h.sum(0)).ravel();dv=np.asarray(h@weights).ravel()
 B=sp.diags(1/np.sqrt(dv))@h@sp.diags(np.sqrt(weights/de))
 stats=dict(original_binary_edges=orig,total_hyperedges=len(ordered),mean_new_group_size=float(np.mean([len(g) for g in groups])),singleton_group_fraction=float(np.mean([len(g)==1 for g in groups])),mean_edge_weight=float(weights.mean()),incidence_sha256=hashlib.sha256(h.indptr.tobytes()+h.indices.tobytes()+weights.tobytes()).hexdigest())
 return e.sparse_tensor(B),stats

E10_ROOT=ROOT
ROOT=Path(__file__).resolve().parent
import os
SEED=int(os.environ["E11_SEED"])
import argparse,random,time
import torch
import torch.nn.functional as F
from visualize_run import plot_run

def weights_hash(model):
    return hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()

def run(s,t):
    torch.set_num_threads(2)
    print("PREPARING",s,t,SEED,flush=True)
    x,a,y,idx=sample(s);xt,at,yt=load(t)
    assert x.shape[1]==xt.shape[1] and set(np.unique(y))==set(np.unique(yt))
    counts=np.bincount(y);c=len(counts);tail=np.flatnonzero(counts<counts.mean());imb=0 if s.startswith('webkb_') else 10

    ls,lt=e.normalize(a+sp.eye(len(y))),e.normalize(at+sp.eye(len(yt)))
    ps,pt=e.ppmi(a,SEED),e.ppmi(at,SEED+10000)
    sx,tx,sl,tl,sg,tg=[e.sparse_tensor(v) for v in [x,xt,ls,lt,ps,pt]]
    h,stats=e.build_hypergraph(x,a,y,'generator');h=e.sparse_tensor(h)
    # Target construction never receives target truth values.
    th,_=e.build_hypergraph(xt,at,np.zeros(len(yt),dtype=int),'generator');th=e.sparse_tensor(th)
    sy=torch.tensor(y);out=ROOT/f'results_seed{SEED}';out.mkdir(exist_ok=True)
    for recipe in ['source','full']:
        for variant in ['baseline','null','source_static','source_mutual','source_coherent','source_weighted']:
            name=f'{s}_to_{t}_{recipe}_{variant}';p=out/(name+'.json')
            if p.exists():continue
            group_stats={}
            if variant in ['source_mutual','source_coherent','source_weighted']:
                h,group_stats=construct(x,a,variant)
            else:h=e.sparse_tensor(e.build_hypergraph(x,a,y,'generator')[0])
            th=e.sparse_tensor(e.build_hypergraph(xt,at,np.zeros(len(yt),dtype=int),'generator')[0])
            if variant=='baseline':h=None;th=None
            updates=[]
            start=time.time();random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
            model=e.Model(x.shape[1],c);initial_hash=weights_hash(model)
            opt=torch.optim.Adam(model.parameters(),lr=.003);hist=[];eta=0 if variant in ['null','baseline'] else .25
            use_adversarial=recipe in ['adversarial','full'];use_entropy=recipe in ['entropy','full']
            for epoch in range(1,201):
                if variant=='both_dynamic' and epoch in [51,76,101,126,151,176]:
                    model.eval()
                    with torch.no_grad():
                        rs=model.encode(sx,sl,sg).numpy();rt=model.encode(tx,tl,tg).numpy()
                    h=e.sparse_tensor(e.build_hypergraph(rs,a,y,'generator')[0])
                    th=e.sparse_tensor(e.build_hypergraph(rt,at,np.zeros(len(yt),dtype=int),'generator')[0])
                    updates.append(dict(epoch=epoch,source_operator_sha256=hashlib.sha256(h.values().numpy().tobytes()+h.indices().numpy().tobytes()).hexdigest(),target_operator_sha256=hashlib.sha256(th.values().numpy().tobytes()+th.indices().numpy().tobytes()).hexdigest()))
                model.train();opt.zero_grad()
                zs=model.encode(sx,sl,sg,h,eta);zt=model.encode(tx,tl,tg,th,0)
                lc=F.cross_entropy(model.cls(zs),sy)
                ds=model.domain(e.Reverse.apply(zs,min((epoch+1)/200,.05)))
                dt=model.domain(e.Reverse.apply(zt,min((epoch+1)/200,.05)))
                ld=F.cross_entropy(ds,torch.zeros(len(y),dtype=torch.long))+F.cross_entropy(dt,torch.ones(len(yt),dtype=torch.long))
                lp=F.log_softmax(model.cls(zt),dim=-1);le=-(lp.exp()*lp).sum(-1).mean()
                loss=lc+ld*int(use_adversarial)+le*(epoch/200*.01)*int(use_entropy)
                assert torch.isfinite(loss);loss.backward();opt.step()
                if epoch%25==0 or epoch==1:
                    print("EPOCH",name,epoch,flush=True)
                    hist.append(dict(epoch=epoch,source_ce=float(lc.detach()),domain_ce=float(ld.detach()),target_entropy=float(le.detach())))
            model.eval()
            with torch.no_grad():
                logits={
                    'source_train':model.cls(model.encode(sx,sl,sg,h,eta)),
                    'source_without_h':model.cls(model.encode(sx,sl,sg)),
                    'target':model.cls(model.encode(tx,tl,tg,th,0)),
                    'target_without_h':model.cls(model.encode(tx,tl,tg)),
                    'target_with_h':model.cls(model.encode(tx,tl,tg,th,eta))}
            predictions={k:v.argmax(-1).numpy() for k,v in logits.items()}
            ms={k:e.metrics(predictions[k],y if k.startswith('source') else yt,c,tail) for k in logits}
            result=dict(group_stats=group_stats,hypergraph_updates=updates,source=s,target=t,seed=SEED,variant=variant,recipe=recipe,imbalance_setting=imb,
                source_counts=counts.tolist(),tail_classes_from_source=tail.tolist(),metrics=ms['target'],all_metrics=ms,
                history=hist,loss_recipe=recipe+' / no mean / diagnostic',epochs=200,eta=eta,seconds=time.time()-start,
                initial_parameter_sha256=initial_hash,source_index_sha256=hashlib.sha256(idx.tobytes()).hexdigest(),
                training_code_sha256=sha(__file__),core_sha256=sha(ROOT.parent/'UDAGCN_超图实验/run_experiment.py'),
                protocol_sha256=sha(ROOT/'protocol.json'),full_loss_replay_passed=False,
                source_metrics_scope='training fit only; no source held-out validation',
                target_h_scope='source-only hypergraph training; target standard path; target_with_h frozen diagnostic uses original Top5 target H')
            dump(p,result)
            np.savez_compressed(out/(name+'_predictions.npz'),source_original_indices=idx,
                **{k+'_predictions':v for k,v in predictions.items()},
                **{k+'_probabilities':v.softmax(-1).numpy() for k,v in logits.items()})
            plot_run(result,predictions['target'],yt,out/(name+'.png'))
            alt=dict(result,metrics=ms['target_with_h'],variant=variant+' / target H diagnostic')
            plot_run(alt,predictions['target_with_h'],yt,out/(name+'_target_h.png'))
            print('DONE',name,'target',round(ms['target']['macro_f1']*100,2),'source_fit',round(ms['source_train']['macro_f1']*100,2),'sec',round(time.time()-start,1),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--target',required=True);args=ap.parse_args()
    assert (args.source,args.target) in PAIRS
    run(args.source,args.target)
