from pathlib import Path
import sys,torch
R=Path(__file__).resolve().parent
sys.path[:0]=[str(R/'vendor'),str(R/'author_modern')]
from Models import GNNEncoder
from GNN.cached_gcn_conv import CachedGCNConv
class FastEncoder(GNNEncoder):
 def configure(self,graphs,rebuilt=None,hyper=None):
  self.ops={};self.features={}
  for side in ['source','target']:
   n=len(graphs[side+'_y']);edge=graphs[side+'_edges'];le,lv=CachedGCNConv.norm2(edge,n,dtype=torch.float32)
   self.ops[(side,False)]=torch.sparse_coo_tensor(le.flip(0),lv,(n,n)).coalesce()
   ge,gv=(rebuilt['edges'],rebuilt['norm']) if side=='source' and rebuilt is not None else (graphs[side+'_global_edges'],graphs[side+'_global_norm'])
   self.ops[(side,True)]=torch.sparse_coo_tensor(ge.flip(0),gv,(n,n)).coalesce()
   self.features[side]=graphs[side+'_x'].to_sparse().coalesce()
  self.hyper=hyper
 def forward(self,x,edge_index,cache_name,compensate,device,use_ppmi=True):
  hyper=cache_name=='hyper';side='source' if hyper else cache_name
  x=self.features[side]
  for i,conv in enumerate(self.conv_layers):
   x=torch.sparse.mm(x,conv.weight) if x.is_sparse else x@conv.weight
   x=torch.sparse.mm(self.hyper,torch.sparse.mm(self.hyper.transpose(0,1),x)) if hyper else torch.sparse.mm(self.ops[(side,use_ppmi)],x)
   x=x+conv.bias
   if compensate:x=self.compensation_layers[i](x)
   if i<len(self.conv_layers)-1:x=self.dropout_layers[i](torch.relu(x))
  return x
