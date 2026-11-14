from pathlib import Path
import json,hashlib,random
import numpy as np,scipy.sparse as sp,torch
import torch.nn.functional as F
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'E20_可学习超图融合'))
from model import GatedModel,core
from method_update import source_classification_loss
R=Path(__file__).resolve().parent;O=R/'our_results_30';O.mkdir(exist_ok=True)
torch.set_num_threads(2)
stem=R.parent/'E18_ImGDA_PALA对比/initial_author_results_v3/ImGDA_ACMv9_to_Citationv1_if20_seed0'
g=torch.load(str(stem)+'_graphs.pt',map_location='cpu',weights_only=True);rebuilt=torch.load(R/'prepared/source_global_rebuilt.pt',weights_only=True);g['source_global_edges']=rebuilt['edges'];g['source_global_norm']=rebuilt['norm'];inputs=np.load(str(stem)+'_inputs.npz')
def adj(edges,n,weights=None,transpose=False):
 a=edges.numpy();v=np.ones(a.shape[1]) if weights is None else weights.numpy()
 return sp.csr_matrix((v,(a[1],a[0]) if transpose else (a[0],a[1])),shape=(n,n)).astype('float32')
y=g['source_y'].numpy();yt=g['target_y'].numpy();x=sp.csr_matrix(g['source_x'].numpy());xt=sp.csr_matrix(g['target_x'].numpy());a=adj(g['source_edges'],len(y));at=adj(g['target_edges'],len(yt))
sx,tx,sl,tl,sg,tg=map(core.sparse_tensor,[x,xt,core.normalize(a+sp.eye(len(y))),core.normalize(at+sp.eye(len(yt))),adj(g['source_global_edges'],len(y),g['source_global_norm'],True),adj(g['target_global_edges'],len(yt),g['target_global_norm'],True)])
h=core.sparse_tensor(core.build_hypergraph(x,a,np.zeros(len(y),dtype=int),'generator')[0]);sy=torch.tensor(y);counts=np.bincount(y);counts_tensor=torch.tensor(counts,dtype=torch.float32);tail=np.flatnonzero(counts<counts.mean())
idxhash=hashlib.sha256(inputs['source_indices'].tobytes()).hexdigest()
def mh(m):
 return hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in m.parameters())).hexdigest()
for variant in ['baseline_ce','null_ce','hyper_ce','baseline_logit','null_logit','hyper_logit']:
 mode='baseline' if variant.startswith('baseline') else ('null' if variant.startswith('null') else 'fixed025')
 p=O/(variant+'.json')
 if p.exists():print('SKIP',variant,flush=True);continue
 random.seed(0);np.random.seed(0);torch.manual_seed(0);m=GatedModel(x.shape[1],len(counts));initial=mh(m);opt=torch.optim.Adam(m.parameters(),lr=.003);hist=[]
 for epoch in range(1,31):
  m.train();opt.zero_grad();zs,eta=m.encode_source(sx,sl,sg,h,mode);loss=source_classification_loss(m.cls(zs),sy,counts_tensor,compensate=variant.endswith('logit'));assert torch.isfinite(loss);loss.backward()
  gate_grad=sum(float(p.grad.norm()) for p in m.gate.parameters() if p.grad is not None);opt.step()
  hist.append(dict(epoch=epoch,source_ce=float(loss.detach()),eta_mean=float(eta.detach().mean()),eta_std=float(eta.detach().std()),gate_grad=gate_grad))
  if epoch%10==0:print(mode,epoch,float(loss.detach()),flush=True)
 m.eval()
 with torch.no_grad():
  zs,eta=m.encode_source(sx,sl,sg,h,mode);spb=m.cls(zs).softmax(-1).numpy();tpb=m.cls(m.encode(tx,tl,tg)).softmax(-1).numpy();eta=eta.numpy().ravel()
 result=dict(variant=variant,mode=mode,epochs=30,loss_recipe='source_ce_plus_log_count' if variant.endswith('logit') else 'source_ce',history=hist,metrics=core.metrics(tpb.argmax(1),yt,len(counts),tail),source_training_fit=core.metrics(spb.argmax(1),y,len(counts),tail),source_counts=counts.tolist(),tail_classes=tail.tolist(),initial_parameter_sha256=initial,final_parameter_sha256=mh(m),source_indices_sha256=idxhash,eta=dict(mean=float(eta.mean()),std=float(eta.std()),min=float(eta.min()),max=float(eta.max()),per_source_class=[float(eta[y==k].mean()) for k in range(len(counts))]))
 np.savez_compressed(O/(variant+'_predictions.npz'),target_probabilities=tpb,target_labels=yt,source_probabilities=spb,source_labels=y,source_eta=eta,source_indices=inputs['source_indices'])
 torch.save(m.state_dict(),O/(variant+'_model.pt'));p.write_text(json.dumps(result,indent=2),encoding='utf8');print('DONE',variant,result['metrics'],flush=True)
