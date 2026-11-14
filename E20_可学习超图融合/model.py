import sys
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'UDAGCN_超图实验'))
import run_experiment as core
class GatedModel(core.Model):
 def __init__(self,dim,classes):
  super().__init__(dim,classes)
  self.gate=nn.Sequential(nn.Linear(32,8),nn.ReLU(),nn.Linear(8,1))
  nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)
 def encode_source(self,x,local,global_p,h,mode):
  first=torch.sparse.mm(x,self.w1)
  def branch(op):
   z=F.dropout(F.relu(op(first)+self.b1),p=.1,training=self.training)
   return op(z@self.w2)+self.b2
  zl=branch(lambda z:torch.sparse.mm(local,z));zg=branch(lambda z:torch.sparse.mm(global_p,z))
  stack=torch.stack([zl,zg],dim=1)
  z=(stack*torch.softmax(self.att(stack),dim=1)).sum(1)
  if mode=='baseline':return z,torch.zeros((len(z),1))
  ht=h.transpose(0,1).coalesce()
  zh=branch(lambda t:torch.sparse.mm(h,torch.sparse.mm(ht,t)))
  raw=.5*torch.sigmoid(self.gate(torch.cat([F.normalize(z,dim=1),F.normalize(zh,dim=1)],1).detach()))
  eta=raw if mode=='learned' else torch.full_like(raw,0 if mode=='null' else .25)
  return (1-eta)*z+eta*zh,eta
