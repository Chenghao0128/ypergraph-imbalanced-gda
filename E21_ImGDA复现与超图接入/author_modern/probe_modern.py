import torch,numpy as np,sys,json
from pathlib import Path
from scipy import sparse as sp
from torch_geometric.data import Data
from Models import GNNEncoder
HERE=Path(__file__).resolve().parent;R=HERE.parent
torch.set_num_threads(1)
g=torch.load(R.parent/'E18_ImGDA_PALA对比/initial_author_results_v3/ImGDA_ACMv9_to_Citationv1_if20_seed0_graphs.pt',weights_only=True)
s=Data(x=g['source_x'],y=g['source_y'],edge_index=g['source_edges'])
torch.manual_seed(0);m=GNNEncoder(s,512,.1,s.x.shape[1],'cpu');records=[]
def stats(tag,actual,expected=None):
 a=actual.detach().numpy();d=dict(tag=tag,shape=list(a.shape),np_min=float(a.min()),np_max=float(a.max()),np_rms=float(np.sqrt(np.mean(a.astype('float64')**2))),torch_rms=float(actual.square().mean().sqrt()))
 if expected is not None:d.update(max_error=float(np.abs(a-expected).max()),reference_rms=float(np.sqrt(np.mean(expected**2))))
 records.append(d);print(d,flush=True)
for i,p in enumerate(m.parameters()):stats('parameter_'+str(i),p)
x=s.x
for i,l in enumerate(m.conv_layers):
 edge=g['source_global_edges'];norm=g['source_global_norm'];l.cache_dict['source']=(edge,norm)
 w=l.weight;actual=x@w;expected=x.detach().numpy().astype('float64')@w.detach().numpy().astype('float64');stats('mm_'+str(i),actual,expected)
 op=sp.csr_matrix((norm.numpy(),(edge[1].numpy(),edge[0].numpy())),shape=(len(x),len(x)))
 p=l.propagate(edge,x=actual,norm=norm)
 expected=op@actual.detach().numpy().astype('float64')+l.bias.detach().numpy();stats('propagate_'+str(i),p,expected)
 x=m.compensation_layers[i](p);stats('compensated_'+str(i),x)
 if i==0:x=torch.relu(x);x=m.dropout_layers[i](x);stats('relu_dropout_'+str(i),x)
(R/'numeric_probe_modern.json').write_text(json.dumps(records,indent=2))
