from common import *
import gc

torch.set_num_threads(2);g,idx,rebuilt,fc=load_data();train_graphs={k:v for k,v in g.items() if k!='target_y'};source=source_data(g,rebuilt);la=sampling_anchor_nodes(source,200,False);ga=sampling_anchor_nodes(source,200,True);records=[]
for structure in ['baseline','top5','semantic']:
 h=None if structure=='baseline' else core.sparse_tensor(sp.load_npz(R/'prepared'/(structure+'.npz')))
 for recipe in ['source','full']:
  name=structure+'_'+recipe;p=R/'results'/name/'checkpoint_epoch0200.pt';ck=torch.load(p,weights_only=False)
  enc,clf=new_model(g,rebuilt,h);enc.load_state_dict(ck['encoder']);clf.load_state_dict(ck['classifier']);enc.eval();clf.eval()
  ls,lt,gs,gt=encode_views(enc,clf,train_graphs,200,structure)
  ce=torch.nn.functional.cross_entropy(clf(gs),g['source_y']);cb=cross_branch_prototype_contrastive_loss(la,ga,ls,gs,g['source_y'],fc,.5);cd=cross_domain_contrastive_loss(la,ga,ls,gs,lt+gt,g['source_y'])
  params=[layer.weight for layer in enc.conv_layers];grads={}
  for key,loss in [('CE',ce),('CB',cb),('CD',cd)]:
   values=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True);grads[key]=torch.cat([(v if v is not None else torch.zeros_like(p)).reshape(-1).detach() for v,p in zip(values,params)])
  norms={k:float(v.norm()) for k,v in grads.items()}
  def cosine(a,b):
   denom=norms[a]*norms[b]
   return None if denom<1e-20 else float(torch.dot(grads[a],grads[b])/denom)
  with torch.no_grad():
   source_no_comp=enc(g['source_x'],g['source_edges'],'source',False,'cpu')
   if structure!='baseline':source_no_comp=.75*source_no_comp+.25*enc(g['source_x'],g['source_edges'],'hyper',False,'cpu')
   source_no_comp_prob=clf(source_no_comp).softmax(-1).numpy()
  sy=g['source_y'].numpy();counts=np.bincount(sy);tail=np.flatnonzero(counts<counts.mean());no_comp_metrics=core.metrics(source_no_comp_prob.argmax(1),sy,5,tail)
  dest=R/'posthoc_source_compensation';dest.mkdir(exist_ok=True);np.savez_compressed(dest/(name+'_predictions.npz'),source_probabilities=source_no_comp_prob,source_labels=sy)
  row=dict(source_no_compensation_same_structure=no_comp_metrics,name=name,structure=structure,recipe=recipe,epochs=200,loss_values=dict(CE=float(ce.detach()),CB=float(cb.detach()),CD=float(cd.detach())),shared_weight_gradient_norms=norms,cosine_CE_CB=cosine('CE','CB'),cosine_CE_CD=cosine('CE','CD'),cosine_CB_CD=cosine('CB','CD'),target_labels_used=False,parameter_updates=False,mode='eval deterministic fixed final weights; all six predeclared; not causal proof')
  records.append(row);print(name,row,flush=True);del enc,clf,ls,lt,gs,gt,ce,cb,cd,grads;gc.collect()
(R/'gradient_audit.json').write_text(json.dumps(records,indent=2),encoding='utf8')
