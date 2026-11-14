import torch,numpy as np,json,os
from pathlib import Path
import scipy.sparse as sp
R=Path(__file__).resolve().parent;torch.set_num_threads(1);torch.manual_seed(3)
g=torch.load(R.parent/'E18_ImGDA_PALA对比/initial_author_results_v3/ImGDA_ACMv9_to_Citationv1_if20_seed0_graphs.pt',weights_only=True)
e=g['source_global_edges'];v=g['source_global_norm'];n=len(g['source_y']);x=torch.randn(n,512);src=x[e[0]];msg=v[:,None]*src
expected=v.numpy()[:,None]*src.numpy();d=dict(torch=torch.__version__,capability=os.environ.get('ATEN_CPU_CAPABILITY','unset'),message_max_error=float(np.abs(msg.numpy()-expected).max()))
out=torch.zeros(n,512).scatter_add_(0,e[1][:,None].expand_as(msg),msg);ref=sp.csr_matrix((v.numpy(),(e[1],e[0])),shape=(n,n))@x.numpy();d['scatter_max_error']=float(np.abs(out.numpy()-ref).max())
sparse=torch.sparse_coo_tensor(e.flip(0),v,(n,n)).coalesce();so=torch.sparse.mm(sparse,x);d['sparse_mm_error']=float(np.abs(so.numpy()-ref).max())
print(json.dumps(d),flush=True);(R/('scatter_'+torch.__version__.replace('+','_')+'_'+d['capability']+'.json')).write_text(json.dumps(d,indent=2))
