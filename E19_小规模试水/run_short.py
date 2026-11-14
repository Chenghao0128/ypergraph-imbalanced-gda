from pathlib import Path
import sys,json,random,hashlib,os
import numpy as np,scipy.sparse as sp,torch
import torch.nn.functional as F
print('IMPORTS_READY',flush=True)
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'UDAGCN_超图实验'));import run_experiment as e
sys.path.insert(0,str(R.parent/'E16_可靠超边构建'));sys.path.insert(0,str(R.parent/'超边与迁移诊断'));os.environ['E11_SEED']='0'
# Coherent construction imported from archived E16 code without changing it.
import importlib.util
spec=importlib.util.spec_from_file_location('construction_e16',R.parent/'E16_可靠超边构建/train.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
from visualize_run import plot_run
O=R/'initial_hypergraph_results_v3';O.mkdir(exist_ok=True);torch.set_num_threads(2)
def adjacency(edges,n):
 a=edges.numpy();return sp.csr_matrix((np.ones(a.shape[1]),(a[0],a[1])),shape=(n,n)).astype('float32')
def global_op(edges,weights,n):
 a=edges.numpy();return sp.csr_matrix((weights.numpy(),(a[1],a[0])),shape=(n,n)).astype('float32')
print('HELPERS_READY',flush=True)
for source,target in [('ACMv9','Citationv1')]:
 stem=R.parent/'E18_ImGDA_PALA对比/initial_author_results_v3'/('ImGDA_'+source+'_to_'+target+'_if20_seed0')
 g=torch.load(str(stem)+'_graphs.pt',map_location='cpu',weights_only=True);z=np.load(str(stem)+'_inputs.npz');audit=json.loads(Path(str(stem)+'_audit.json').read_text())
 print('GRAPHS_LOADED',flush=True)
 x=sp.csr_matrix(g['source_x'].numpy());xt=sp.csr_matrix(g['target_x'].numpy());y=g['source_y'].numpy();yt=g['target_y'].numpy();a=adjacency(g['source_edges'],len(y));at=adjacency(g['target_edges'],len(yt))
 ps=global_op(g['source_global_edges'],g['source_global_norm'],len(y));pt=global_op(g['target_global_edges'],g['target_global_norm'],len(yt))
 sx,tx,sl,tl,sg,tg=[e.sparse_tensor(v) for v in [x,xt,e.normalize(a+sp.eye(len(y))),e.normalize(at+sp.eye(len(yt))),ps,pt]]
 print('TENSORS_READY',flush=True)
 sy=torch.tensor(y);counts=np.bincount(y);c=len(counts);tail=np.flatnonzero(counts<counts.mean());baseh=e.sparse_tensor(e.build_hypergraph(x,a,np.zeros(len(y),dtype=int),'generator')[0]);th=e.sparse_tensor(e.build_hypergraph(xt,at,np.zeros(len(yt),dtype=int),'generator')[0]);coh,_=mod.construct(x,a,'source_coherent')
 print('GROUPS_READY',flush=True)
 for recipe in ['source','full']:
  for variant in ['baseline','null','source_static','source_coherent']:
   name=source+'_to_'+target+'_if20_seed0_'+recipe+'_'+variant;p=O/(name+'.json')
   if p.exists():continue
   random.seed(0);np.random.seed(0);torch.manual_seed(0);m=e.Model(x.shape[1],c);opt=torch.optim.Adam(m.parameters(),lr=.003);hist=[]
   h=None if variant=='baseline' else (coh if variant=='source_coherent' else baseh);targeth=None if variant=='baseline' else th;eta=0 if variant in ['baseline','null'] else .25
   for epoch in range(1,11):
    m.train();opt.zero_grad();zs=m.encode(sx,sl,sg,h,eta);zt=m.encode(tx,tl,tg,targeth,0)
    lc=F.cross_entropy(m.cls(zs),sy);ds=m.domain(e.Reverse.apply(zs,min((epoch+1)/200,.05)));dt=m.domain(e.Reverse.apply(zt,min((epoch+1)/200,.05)))
    ld=F.cross_entropy(ds,torch.zeros(len(y),dtype=torch.long))+F.cross_entropy(dt,torch.ones(len(yt),dtype=torch.long));lp=F.log_softmax(m.cls(zt),-1);le=-(lp.exp()*lp).sum(-1).mean();loss=lc+(ld+le*epoch/200*.01)*int(recipe=='full');assert torch.isfinite(loss);loss.backward();opt.step()
    if epoch==1 or epoch%2==0 or epoch==10:hist.append(dict(epoch=epoch,source_ce=float(lc.detach()),domain_ce=float(ld.detach()),target_entropy=float(le.detach())))
   m.eval()
   with torch.no_grad():logits=m.cls(m.encode(tx,tl,tg,targeth,0));prob=logits.softmax(-1).numpy();pred=prob.argmax(1)
   with torch.no_grad():source_pred=m.cls(m.encode(sx,sl,sg,h,eta)).argmax(-1).numpy()
   source_metrics=e.metrics(source_pred,y,c,tail)
   result=dict(source_training_fit=source_metrics,source=source,target=target,seed=0,variant=variant,recipe=recipe,metrics=e.metrics(pred,yt,c,tail),source_counts=counts.tolist(),tail_classes_from_source=tail.tolist(),history=hist,imbalance_setting=20,loss_recipe=recipe+' /10-epoch feasibility; original 200-epoch loss schedule retained',epochs=10,source_index_sha256=audit['source_indices_sha256'],parameter_count=sum(p.numel() for p in m.parameters()),backbone='existing modern UDAGCN128-16; author exact source graph and provided global cache')
   p.write_text(json.dumps(result,indent=2),encoding='utf8');np.savez_compressed(O/(name+'_predictions.npz'),target_predictions=pred,target_probabilities=prob,source_original_indices=z['source_indices']);plot_run(result,pred,yt,p.with_suffix('.png'));print('DONE',name,result['metrics']['macro_f1'],flush=True)
