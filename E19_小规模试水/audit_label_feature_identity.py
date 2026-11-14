from pathlib import Path
import torch,numpy as np,scipy.sparse as sp,json
R=Path(__file__).resolve().parent;E=R.parent/'E18_ImGDA_PALA对比/initial_author_results_v3';stem=E/'ImGDA_ACMv9_to_Citationv1_if20_seed0'
g=torch.load(str(stem)+'_graphs.pt',map_location='cpu',weights_only=True);z=np.load(str(stem)+'_inputs.npz');D=R.parent/'多数据集验证/prepared';out={}
for domain,key in [('acm','source'),('citation','target')]:
 ids=np.load(D/f'{domain}_original_ids.npy');xx=sp.load_npz(D/f'{domain}_x.npz');yy=np.load(D/f'{domain}_y.npy')
 if key=='source':
  indices=z['source_indices'];mp={int(v):i for i,v in enumerate(indices)};keep=np.array([i for i,v in enumerate(ids) if int(v) in mp]);authorrows=np.array([mp[int(ids[i])] for i in keep]);preparedrows=keep
 else:authorrows=ids;preparedrows=np.arange(len(ids))
 ay=g[key+'_y'].numpy()[authorrows];by=yy[preparedrows];ax=sp.csr_matrix(g[key+'_x'].numpy()[authorrows]);bx=xx[preparedrows];delta=ax-bx
 out[domain]=dict(matched_rows=len(ay),labels_agreement=float(np.mean(ay==by)),feature_nonzero_differences=int(delta.nnz),feature_max_abs_difference=float(abs(delta).max()) if delta.nnz else 0.,label_crosstab=[[int(((ay==i)&(by==j)).sum()) for j in range(5)] for i in range(5)])
(R/'author_vs_ASN_identity.json').write_text(json.dumps(out,indent=2),encoding='utf8');print(out)
