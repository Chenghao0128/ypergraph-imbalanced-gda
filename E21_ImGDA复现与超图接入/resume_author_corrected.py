from pathlib import Path
import sys,torch,numpy as np,json,random,hashlib,time
import torch.nn.functional as F
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'vendor'),str(R/'author_modern'),str(R.parent/'UDAGCN_超图实验')]
from torch_geometric.data import Data
from fast_encoder import FastEncoder
from utils import sampling_anchor_nodes,cross_branch_prototype_contrastive_loss,cross_domain_contrastive_loss
import run_experiment as core
import scipy.sparse as sp
O=R/'author_results_rebuilt200_corrected';O.mkdir(exist_ok=True);torch.set_num_threads(2)
stem=R.parent/'E18_ImGDA_PALA对比/initial_author_results_v3/ImGDA_ACMv9_to_Citationv1_if20_seed0'
g=torch.load(str(stem)+'_graphs.pt',weights_only=True);inputs=np.load(str(stem)+'_inputs.npz');rebuilt=torch.load(R/'prepared/source_global_rebuilt.pt',weights_only=True)
y=g['source_y'];yt=g['target_y'];counts=torch.bincount(y);tail=np.flatnonzero(counts.numpy()<counts.numpy().mean())
# Public main.py uses full source counts for dynamic temperature: preserve this quirk.
orig=torch.load(R.parent/'E18_ImGDA_PALA对比/runtime_singlethread/ImGDA/data/ACMv9/processed/data.pt',weights_only=False)[0];full_counts=orig.y.unique(return_counts=True)[1]
edges=g['source_edges'].numpy();a=sp.csr_matrix((np.ones(edges.shape[1]),(edges[0],edges[1])),shape=(len(y),len(y)));h=core.sparse_tensor(core.build_hypergraph(sp.csr_matrix(g['source_x'].numpy()),a,np.zeros(len(y),int),'generator')[0])
def hashparams(models):return hashlib.sha256(b''.join(p.detach().numpy().tobytes() for m in models for p in m.parameters())).hexdigest()
for variant in [sys.argv[1]]:
 assert variant in ['rebuilt_cache','rebuilt_null','rebuilt_hyper']
 path=O/(variant+'.json')
 if path.exists():print('SKIP',variant,flush=True);continue
 # An interrupted trace is never silently overwritten; run in new attempt directory instead.
 trace=O/(variant+'_history.jsonl')
 if trace.exists():raise RuntimeError('Existing incomplete trace: inspect and resume from checkpoint before rerunning')
 source=Data(x=g['source_x'],y=y,edge_index=g['source_edges'],global_adj=(g['source_global_edges'] if variant=='released_cache' else rebuilt['edges']))
 target=Data(x=g['target_x'],edge_index=g['target_edges'],global_adj=g['target_global_edges'])
 random.seed(0);np.random.seed(0);torch.manual_seed(0);enc=FastEncoder(source,512,.1,g['source_x'].shape[1],'cpu');enc.configure(g,rebuilt=None if variant=='released_cache' else rebuilt,hyper=h);clf=torch.nn.Sequential(torch.nn.Linear(512,5));models=[enc,clf];initial=hashparams(models);opt=torch.optim.Adam([p for m in models for p in m.parameters()],lr=.01,weight_decay=.001)
 la=sampling_anchor_nodes(source,200,use_ppmi=False);ga=sampling_anchor_nodes(source,200,use_ppmi=True);history=[];start=time.time()
 def forward(side,global_,comp=False):
  data=source if side=='source' else target
  return enc(data.x,data.edge_index,side,comp,'cpu',use_ppmi=global_)
 ck=torch.load(R/'author_pilot50'/(variant+'_checkpoint.pt'),weights_only=False)
 assert ck['epoch']==50 and initial==ck['initial_hash']
 enc.load_state_dict(ck['encoder']);clf.load_state_dict(ck['classifier']);opt.load_state_dict(ck['optimizer']);history=ck['history'];torch.set_rng_state(ck['rng']);enc.eval();clf.eval()
 # Checkpoint RNG is AFTER epoch50 evaluation: continue directly, no extra forward.
 for epoch in range(51,201):
  enc.train();clf.train()
  ls=forward('source',False,True);lt=forward('target',False);gs=forward('source',True,True);gt=forward('target',True)
  if variant in ['rebuilt_null','rebuilt_hyper']:
   hs=enc(source.x,source.edge_index,'hyper',True,'cpu');eta=.25 if variant=='rebuilt_hyper' else 0;gs=(1-eta)*gs+eta*hs
  cb=cross_branch_prototype_contrastive_loss(la,ga,ls,gs,y,full_counts,.5);cd=cross_domain_contrastive_loss(la,ga,ls,gs,lt+gt,y);ce=F.cross_entropy(clf(gs),y);loss=cb+cd+ce;assert torch.isfinite(loss);opt.zero_grad();loss.backward();opt.step()
  rec=dict(epoch=epoch,loss=float(loss.detach()),source_ce=float(ce.detach()),cross_branch=float(cb.detach()),cross_domain=float(cd.detach()),seconds=time.time()-start);history.append(rec)
  with trace.open('a',encoding='utf8') as f:f.write(json.dumps(rec)+'\n')
  # Save both pre/post evaluation RNG, allowing exact replay of the saved logits.
  rng_before_eval=torch.get_rng_state()
  enc.eval();clf.eval()
  with torch.no_grad():last=clf(forward('target',True))
  if epoch%25==0:
   torch.save(dict(encoder=enc.state_dict(),classifier=clf.state_dict(),optimizer=opt.state_dict(),epoch=epoch,rng=torch.get_rng_state(),rng_before_eval=rng_before_eval,history=history,initial_hash=initial),O/(variant+'_checkpoint.pt'))
   print(variant,epoch,'loss',rec['loss'],'seconds',round(time.time()-start,1),flush=True)
 with torch.no_grad():
  # Keep released final evaluation (Dropout remains active in a Python list).
  tp=last.softmax(-1).numpy()
  sr=clf(forward('source',True,True)).softmax(-1).numpy();sn=clf(forward('source',True,False)).softmax(-1).numpy()
  if variant=='rebuilt_hyper':
   zg=forward('source',True,True);zh=enc(source.x,source.edge_index,'hyper',True,'cpu');sdeploy=clf(.75*zg+.25*zh).softmax(-1).numpy()
  else:sdeploy=sr
 np.savez_compressed(O/(variant+'_predictions.npz'),target_probabilities=tp,target_labels=yt.numpy(),source_probabilities=sdeploy,source_raw_compensated=sr,source_without_compensation=sn,source_labels=y.numpy(),source_indices=inputs['source_indices'])
 d=dict(variant=variant,epochs=200,seed=0,metrics=core.metrics(tp.argmax(1),yt.numpy(),5,tail),source_training_fit=core.metrics(sdeploy.argmax(1),y.numpy(),5,tail),source_without_compensation=core.metrics(sn.argmax(1),y.numpy(),5,tail),history=history,source_counts=counts.tolist(),tail_classes=tail.tolist(),source_index_sha256=hashlib.sha256(inputs['source_indices'].tobytes()).hexdigest(),initial_parameter_sha256=initial,final_parameter_sha256=hashparams(models),seconds=time.time()-start)
 d['resume_from_epoch']=50;d['resume_rng_is_post_evaluation']=True;d['resume_extra_evaluation_count']=0;d['resume_checkpoint']=str(R/'author_pilot50'/(variant+'_checkpoint.pt'));path.write_text(json.dumps(d,indent=2),encoding='utf8');print('DONE',variant,d['metrics'],flush=True)
