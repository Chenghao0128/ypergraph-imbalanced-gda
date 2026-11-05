"""Factorial losses with exact E09 full-loss replay and matched RNG streams."""
from common import *
import argparse,random,time
import torch
import torch.nn.functional as F
from visualize_run import plot_run

def weights_hash(model):
    return hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()

def run(s,t):
    torch.set_num_threads(2)
    x,a,y,idx=sample(s);xt,at,yt=load(t)
    counts=np.bincount(y);c=len(counts);tail=np.flatnonzero(counts<counts.mean());imb=0 if s.startswith('webkb_') else 10
    old=json.loads(old_file(s,t,'generator').read_text(encoding='utf8'))
    assert hashlib.sha256(idx.tobytes()).hexdigest()==old['source_index_sha256']
    ls,lt=e.normalize(a+sp.eye(len(y))),e.normalize(at+sp.eye(len(yt)))
    ps,pt=e.ppmi(a,SEED),e.ppmi(at,SEED+10000)
    sx,tx,sl,tl,sg,tg=[e.sparse_tensor(v) for v in [x,xt,ls,lt,ps,pt]]
    h,stats=e.build_hypergraph(x,a,y,'generator');h=e.sparse_tensor(h)
    # Target construction never receives target truth values.
    th,_=e.build_hypergraph(xt,at,np.zeros(len(yt),dtype=int),'generator');th=e.sparse_tensor(th)
    sy=torch.tensor(y);out=ROOT/'results';out.mkdir(exist_ok=True)
    for recipe in LOSSES:
        for variant in VARIANTS:
            name=f'{s}_to_{t}_{recipe}_{variant}';p=out/(name+'.json')
            if p.exists():continue
            start=time.time();random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
            model=e.Model(x.shape[1],c);initial_hash=weights_hash(model)
            opt=torch.optim.Adam(model.parameters(),lr=.003);hist=[];eta=0 if variant=='null' else .25
            use_adversarial=recipe in ['adversarial','full'];use_entropy=recipe in ['entropy','full']
            for epoch in range(1,201):
                model.train();opt.zero_grad()
                zs=model.encode(sx,sl,sg,h,eta);zt=model.encode(tx,tl,tg)
                lc=F.cross_entropy(model.cls(zs),sy)
                ds=model.domain(e.Reverse.apply(zs,min((epoch+1)/200,.05)))
                dt=model.domain(e.Reverse.apply(zt,min((epoch+1)/200,.05)))
                ld=F.cross_entropy(ds,torch.zeros(len(y),dtype=torch.long))+F.cross_entropy(dt,torch.ones(len(yt),dtype=torch.long))
                lp=F.log_softmax(model.cls(zt),dim=-1);le=-(lp.exp()*lp).sum(-1).mean()
                loss=lc+ld*int(use_adversarial)+le*(epoch/200*.01)*int(use_entropy)
                assert torch.isfinite(loss);loss.backward();opt.step()
                if epoch%25==0 or epoch==1:
                    hist.append(dict(epoch=epoch,source_ce=float(lc.detach()),domain_ce=float(ld.detach()),target_entropy=float(le.detach())))
            model.eval()
            with torch.no_grad():
                logits={
                    'source_train':model.cls(model.encode(sx,sl,sg,h,eta)),
                    'source_without_h':model.cls(model.encode(sx,sl,sg)),
                    'target':model.cls(model.encode(tx,tl,tg)),
                    'target_with_h':model.cls(model.encode(tx,tl,tg,th,eta))}
            predictions={k:v.argmax(-1).numpy() for k,v in logits.items()}
            ms={k:e.metrics(predictions[k],y if k.startswith('source') else yt,c,tail) for k in logits}
            if recipe=='full':
                saved=np.load(old_file(s,t,variant,'_predictions.npz'))
                assert np.array_equal(predictions['target'],saved['target_predictions']),'E09 replay failed'
                assert np.allclose(logits['target'].softmax(-1).numpy(),saved['target_probabilities'],atol=1e-6,rtol=1e-5)
            result=dict(source=s,target=t,seed=SEED,variant=variant,recipe=recipe,imbalance_setting=imb,
                source_counts=counts.tolist(),tail_classes_from_source=tail.tolist(),metrics=ms['target'],all_metrics=ms,
                history=hist,loss_recipe=recipe+' / no mean / diagnostic',epochs=200,eta=eta,seconds=time.time()-start,
                initial_parameter_sha256=initial_hash,source_index_sha256=hashlib.sha256(idx.tobytes()).hexdigest(),
                training_code_sha256=sha(__file__),core_sha256=sha(ROOT.parent/'UDAGCN_超图实验/run_experiment.py'),
                protocol_sha256=sha(ROOT/'protocol.json'),full_loss_replay_passed=recipe=='full',
                source_metrics_scope='training fit only; no source held-out validation',
                target_h_scope='frozen-model, label-free hypergraph construction, fixed eta, no tuning or refit')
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
