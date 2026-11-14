"""Factorial losses with exact E09 full-loss replay and matched RNG streams."""
from common import *
e.ROOT=Path(__file__).resolve().parent.parent/'多数据集验证'
PAIRS=[('acm','citation'),('citation','acm'),('dblp','citation'),('citation','dblp')]
def load(name):
 p=e.ROOT/'prepared'
 return sp.load_npz(p/f'{name}_x.npz'),sp.load_npz(p/f'{name}_a.npz'),np.load(p/f'{name}_y.npy')
def sample(name):
 x,a,y=load(name)
 return e.subsample_source(x,a,y,20,200)
def reliable(x,a,y):
 # Keep original binary edges; variable-size groups exclude zero-cosine members.
 from sklearn.neighbors import NearestNeighbors
 nn=NearestNeighbors(n_neighbors=min(6,len(y)),metric='cosine',algorithm='brute').fit(x)
 dist,ids=nn.kneighbors(x)
 edges={tuple(sorted((int(i),int(j)))) for i,j in zip(*sp.triu(a,k=1).nonzero())}
 for i,(ds,js) in enumerate(zip(dist,ids)):
  edges.add(tuple(sorted({i}|{int(j) for d,j in zip(ds,js) if j!=i and d<1-1e-8})))
 edges=sorted(edges);rr=[];cc=[]
 for j,edge in enumerate(edges):rr.extend(edge);cc.extend([j]*len(edge))
 h=sp.csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(y),len(edges)),dtype='float32')
 dv=np.asarray(h.sum(1)).ravel();de=np.asarray(h.sum(0)).ravel()
 return sp.diags(1/np.sqrt(dv))@h@sp.diags(1/np.sqrt(de))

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
    counts=np.bincount(y);c=len(counts);tail=np.flatnonzero(counts<counts.mean());imb=20

    ls,lt=e.normalize(a+sp.eye(len(y))),e.normalize(at+sp.eye(len(yt)))
    ps,pt=e.ppmi(a,SEED),e.ppmi(at,SEED+10000)
    sx,tx,sl,tl,sg,tg=[e.sparse_tensor(v) for v in [x,xt,ls,lt,ps,pt]]
    h,stats=e.build_hypergraph(x,a,y,'generator');h=e.sparse_tensor(h)
    # Target construction never receives target truth values.
    th,_=e.build_hypergraph(xt,at,np.zeros(len(yt),dtype=int),'generator');th=e.sparse_tensor(th)
    sy=torch.tensor(y);out=ROOT/f'results_seed{SEED}';out.mkdir(exist_ok=True)
    for recipe in ['source','full']:
        for variant in ['baseline','null','source_static','both_static','both_reliable','both_dynamic']:
            name=f'{s}_to_{t}_{recipe}_{variant}';p=out/(name+'.json')
            if p.exists():continue
            h=e.sparse_tensor(reliable(x,a,y)) if variant=='both_reliable' else e.sparse_tensor(e.build_hypergraph(x,a,y,'generator')[0])
            th=e.sparse_tensor(reliable(xt,at,np.zeros(len(yt),dtype=int))) if variant=='both_reliable' else e.sparse_tensor(e.build_hypergraph(xt,at,np.zeros(len(yt),dtype=int),'generator')[0])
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
                zs=model.encode(sx,sl,sg,h,eta);zt=model.encode(tx,tl,tg,th,0 if variant=='source_static' else eta)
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
                    'target':model.cls(model.encode(tx,tl,tg,th,0 if variant=='source_static' else eta)),
                    'target_without_h':model.cls(model.encode(tx,tl,tg)),
                    'target_with_h':model.cls(model.encode(tx,tl,tg,th,eta))}
            predictions={k:v.argmax(-1).numpy() for k,v in logits.items()}
            ms={k:e.metrics(predictions[k],y if k.startswith('source') else yt,c,tail) for k in logits}
            result=dict(hypergraph_updates=updates,source=s,target=t,seed=SEED,variant=variant,recipe=recipe,imbalance_setting=imb,
                source_counts=counts.tolist(),tail_classes_from_source=tail.tolist(),metrics=ms['target'],all_metrics=ms,
                history=hist,loss_recipe=recipe+' / no mean / diagnostic',epochs=200,eta=eta,seconds=time.time()-start,
                initial_parameter_sha256=initial_hash,source_index_sha256=hashlib.sha256(idx.tobytes()).hexdigest(),
                training_code_sha256=sha(__file__),core_sha256=sha(ROOT.parent/'UDAGCN_超图实验/run_experiment.py'),
                protocol_sha256=sha(ROOT/'protocol.json'),full_loss_replay_passed=False,
                source_metrics_scope='training fit only; no source held-out validation',
                target_h_scope='baseline: no H forward; null: eta0; source_static: source H only; other variants: label-free two-domain H')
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
