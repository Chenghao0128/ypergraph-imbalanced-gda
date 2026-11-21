from common import *
import copy

torch.set_num_threads(2);g,idx,rebuilt,fc=load_data();h=core.sparse_tensor(sp.load_npz(R/'prepared/top5.npz'));s=source_data(g,rebuilt);anchors=(sampling_anchor_nodes(s,200,False),sampling_anchor_nodes(s,200,True));report={'null_equivalence':[],'graph_projection':[]}
for recipe in ['source','full']:
 enc0,clf0=new_model(g,rebuilt,h);enc1,clf1=new_model(g,rebuilt,h);initial0=parameter_hash(enc0,clf0);assert initial0==parameter_hash(enc1,clf1)
 pairs=[(enc0,clf0),(enc1,clf1)];opts=[torch.optim.Adam([p for m in pair for p in m.parameters()],lr=.01,weight_decay=.001) for pair in pairs];rngs=[torch.get_rng_state().clone(),torch.get_rng_state().clone()]
 losses=[]
 for epoch in range(1,4):
  values=[]
  for j,(enc,clf) in enumerate(pairs):
   torch.set_rng_state(rngs[j]);enc.train();clf.train();opts[j].zero_grad()
   loss,*_=compute_loss(enc,clf,g,epoch,'baseline' if j==0 else 'top5',recipe,anchors,fc,eta=0)
   assert torch.isfinite(loss);loss.backward();opts[j].step();rngs[j]=torch.get_rng_state().clone();values.append(float(loss.detach()))
  assert torch.equal(rngs[0],rngs[1]);assert parameter_hash(enc0,clf0)==parameter_hash(enc1,clf1)
  assert values[0]==values[1];losses.append(values[0])
 enc0.eval();clf0.eval();assert all(not m.training for m in enc0.dropout_layers)
 state=torch.get_rng_state().clone()
 with torch.no_grad():
  p=clf0(enc0(g['target_x'],g['target_edges'],'target',False,'cpu'));q=clf0(enc0(g['target_x'],g['target_edges'],'target',False,'cpu'))
 assert torch.equal(p,q) and torch.equal(state,torch.get_rng_state())
 report['null_equivalence'].append(dict(recipe=recipe,steps=3,losses=losses,parameters_bitwise_equal=True,main_rng_identical=True,eval_deterministic=True,initial_hash=initial0));print('PASS eta0',recipe,flush=True)
 del pairs,opts,enc0,enc1,clf0,clf1
for structure in ['top5','semantic']:
 b=sp.load_npz(R/'prepared'/(structure+'.npz'));ht=core.sparse_tensor(b);p=core.sparse_tensor((b@b.T).tocsr());enc,clf=new_model(g,rebuilt,ht);projected,unused=new_model(g,rebuilt,ht);projected.ops[('source',True)]=p
 # Test actual two-layer encoder including ReLU, dropout, bias and source compensation.
 torch.manual_seed(31);a=enc(g['source_x'],g['source_edges'],'hyper',True,'cpu')
 torch.manual_seed(31);z=projected(g['source_x'],g['source_edges'],'source',True,'cpu')
 err=float((a-z).detach().abs().max());assert torch.allclose(a,z,atol=1e-5,rtol=1e-5)
 a.square().mean().backward();z.square().mean().backward();ge=max(float((u.grad-v.grad).abs().max()) for u,v in zip(enc.parameters(),projected.parameters()) if u.grad is not None);assert ge<1e-5
 report['graph_projection'].append(dict(structure=structure,weighted_adjacency_nnz=p._nnz(),max_two_layer_forward_error=err,max_gradient_error=ge,note='P=B BT directly, no extra renormalization or added self loops; algebraic equivalence, not an independently trained control'));print('PASS projection',structure,err,ge,flush=True)
(R/'protocol_verification.json').write_text(json.dumps(report,indent=2),encoding='utf8');print('ALL PROTOCOL CHECKS PASS',flush=True)
