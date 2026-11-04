"""Small numerical/gradient tests of the new experimental mechanisms."""
import numpy as np
import scipy.sparse as sp
import torch
from run_experiment import build_hypergraph, sparse_tensor, Model, subsample_source, Reverse, select_supported_leader

torch.set_num_threads(2)
x=sp.csr_matrix(np.array([[1,0],[1,1],[0,1],[0,2]],dtype='float32'))
a=sp.csr_matrix(np.array([[0,1,0,0],[1,0,1,0],[0,1,0,0],[0,0,0,0]],dtype='float32'))
y=np.array([0,0,0,1])
b,stats=build_hypergraph(x,a,y,'generator',k=1)
h=sparse_tensor(b)
z=torch.randn(4,3,requires_grad=True)
sparse=torch.sparse.mm(h,torch.sparse.mm(h.T.coalesce(),z))
dense=torch.tensor((b@b.T).toarray())@z
assert torch.allclose(sparse,dense,atol=1e-6)
sparse.square().sum().backward()
assert torch.isfinite(z.grad).all()
assert np.isfinite(b.data).all() and (np.asarray(b.sum(1))>0).all()
_,st=build_hypergraph(x,a,y,'enhanced',k=1)
assert set(st['leaders'])=={1} and st['leaders'][1]==3
fixed,fs=build_hypergraph(x,a,y,'enhanced_fixed',k=1)
assert fs['leaders']=={} and fs['leader_diagnostics'][1]['eligible_candidates']==0
assert np.allclose(fixed.toarray(),b.toarray())  # skip enhancement = generator
# Node0's diagonal mass previously makes it win. Node1 has genuine support.
test_s=sp.csr_matrix(np.array([[1,0,0],[0,.7,.3],[0,.1,.9]],dtype='float32'))
test_a=sp.csr_matrix(np.array([[0,0,0],[0,0,1],[0,1,0]],dtype='float32'))
leader,details=select_supported_leader(test_s,test_a,np.zeros(3,dtype=int),0)
assert leader==1 and details['selected_degree']>0
leader,details=select_supported_leader(sp.eye(3,format='csr'),test_a,np.zeros(3,dtype=int),0)
assert leader is None  # nonisolated but no nonself in-class diffusion: also skip
torch.manual_seed(10)
m=Model(2,2,hidden=4,out=3).eval()
eye=sparse_tensor(sp.eye(4))
base=m.encode(sparse_tensor(x),eye,eye)
eta0=m.encode(sparse_tensor(x),eye,eye,h,eta=0)
assert torch.allclose(base,eta0,atol=1e-7)
gate=torch.tensor([[.25],[0.],[.25],[0.]])
only_hyper=m.encode(sparse_tensor(x),eye,eye,h,eta=1.)
gated=m.encode(sparse_tensor(x),eye,eye,h,eta=gate)
assert torch.allclose(gated,(1-gate)*base+gate*only_hyper,atol=1e-7)
assert torch.equal(gated[[1,3]],base[[1,3]])
param_ids=[id(p) for p in m.parameters()]
assert len(param_ids)==len(set(param_ids))
v=torch.tensor([1.],requires_grad=True)
Reverse.apply(v,.2).sum().backward()
assert torch.allclose(v.grad,torch.tensor([-.2]))
_,_,yy,idx=subsample_source(x,a,y,10,50)
assert np.array_equal(yy,y[idx]) and len(np.unique(idx))==len(idx)
# A naturally 15:1 graph must be able to reach 10:1 by reducing the head too.
toy_y=np.repeat(np.arange(3),[150,60,10])
toy_x=sp.eye(len(toy_y),format='csr');toy_a=sp.eye(len(toy_y),format='csr')
_,_,sampled,idx=subsample_source(toy_x,toy_a,toy_y,10,200)
ct=np.bincount(sampled)
assert ct.max()/ct.min()==10 and ct[0]<150
print('PASS: HGNN sparse/dense equality and gradients, isolate handling, source-only leader, eta=0, unique parameters, GRL, induced labels.')
