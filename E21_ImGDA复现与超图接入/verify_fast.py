import sys,json,torch,copy,numpy as np
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'vendor'),str(R/'author_modern')]
from torch_geometric.data import Data
from Models import GNNEncoder
from fast_encoder import FastEncoder
torch.set_num_threads(2)
g=torch.load(R.parent/'E18_ImGDA_PALA对比/initial_author_results_v3/ImGDA_ACMv9_to_Citationv1_if20_seed0_graphs.pt',weights_only=True)
s=Data(x=g['source_x'],y=g['source_y'],edge_index=g['source_edges']);torch.manual_seed(0);slow=GNNEncoder(s,512,.1,6775,'cpu');torch.manual_seed(0);fast=FastEncoder(s,512,.1,6775,'cpu');fast.configure(g)
for l in slow.conv_layers:
 for side in ['source','target']:l.cache_dict[side]=(g[side+'_global_edges'],g[side+'_global_norm'])
checks=[]
for side,global_,comp in [('source',True,True),('source',False,True),('target',True,False),('target',False,False)]:
 x=g[side+'_x'];edge=g[side+'_edges'];torch.manual_seed(8);a=slow(x,edge,side,comp,'cpu',use_ppmi=global_);torch.manual_seed(8);b=fast(x,edge,side,comp,'cpu',use_ppmi=global_)
 err=float((a-b).detach().abs().max());assert torch.allclose(a,b,atol=3e-6,rtol=1e-4)
 slow.zero_grad();fast.zero_grad();a.square().mean().backward();b.square().mean().backward();ge=max(float((p.grad-q.grad).abs().max()) for p,q in zip(slow.parameters(),fast.parameters()) if p.grad is not None)
 assert ge<3e-6
 checks.append(dict(side=side,global_branch=global_,max_output_error=err,max_gradient_error=ge))
(R/'fast_encoder_verification.json').write_text(json.dumps(checks,indent=2));print(checks,flush=True)
