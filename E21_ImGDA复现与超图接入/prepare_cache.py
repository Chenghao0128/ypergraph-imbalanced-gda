from pathlib import Path
import sys,json,hashlib
import torch,numpy as np
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'vendor'),str(R/'author_modern')]
from GNN.ppmi_conv import PPMIConv
torch.set_num_threads(1);np.random.seed(0)
stem=R.parent/'E18_ImGDA_PALA对比/initial_author_results_v3/ImGDA_ACMv9_to_Citationv1_if20_seed0'
g=torch.load(str(stem)+'_graphs.pt',map_location='cpu',weights_only=True);idx=np.load(str(stem)+'_inputs.npz')['source_indices']
p=R/'prepared';p.mkdir(exist_ok=True);out=p/'source_global_rebuilt.pt'
if out.exists():raise RuntimeError('Cache evidence already exists')
e,v=PPMIConv(1,1).norm(g['source_edges'],len(g['source_y']))
assert v.isfinite().all()
torch.save(dict(edges=e,norm=v,source_indices=torch.from_numpy(idx)),out)
n=len(g['source_y']);local=set((g['source_edges'][0]*n+g['source_edges'][1]).tolist());glob=set((e[0]*n+e[1]).tolist())
a=dict(construction='public PPMIConv.norm unchanged:40 random walks,max length5, signed PMI retained (not paper nonnegative clamp)',numpy_seed=0,source_indices_sha256=hashlib.sha256(idx.tobytes()).hexdigest(),source_edges_sha256=hashlib.sha256(g['source_edges'].numpy().tobytes()).hexdigest(),edges=len(v),negative_weights=int((v<0).sum()),direct_edge_coverage=len(local&glob)/len(local))
(p/'source_global_rebuilt.json').write_text(json.dumps(a,indent=2));print(a,flush=True)
