import torch
from model import GatedModel
m=GatedModel(7,3);x=torch.randn(8,7).to_sparse();op=torch.eye(8).to_sparse();h=torch.rand(8,10).to_sparse()
m.eval()
assert torch.allclose(m.encode_source(x,op,op,h,'null')[0],m.encode(x,op,op))
assert torch.allclose(m.encode_source(x,op,op,h,'fixed025')[0],m.encode(x,op,op,h,.25))
for training in [False,True]:
 m.train(training);torch.manual_seed(4);a=m.encode_source(x,op,op,h,'fixed025')[0]
 torch.manual_seed(4);b,eta=m.encode_source(x,op,op,h,'learned')
 assert torch.equal(a,b) and torch.all(eta==.25)
b.square().sum().backward();assert m.gate[-1].weight.grad.abs().sum()>0
assert eta.min()>=0 and eta.max()<=.5
print('PASS: baseline/null, fixed formula, equal initial learned path incl dropout, nonzero gate gradient, bounds')
