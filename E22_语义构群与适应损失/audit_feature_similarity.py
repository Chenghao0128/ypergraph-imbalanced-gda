from common import *
from sklearn.preprocessing import normalize

torch.set_num_threads(2);g,idx,rebuilt,fc=load_data();unit=normalize(sp.csr_matrix(g['source_x'].numpy()).astype('float64'),axis=1);y=g['source_y'].numpy();report={}
for structure in ['top5','semantic']:
 b=sp.load_npz(R/'prepared'/(structure+'.npz')).tocsc();means=[];minimums=[]
 for j in range(b.shape[1]):
  ids=b.indices[b.indptr[j]:b.indptr[j+1]]
  if len(ids)!=6:continue
  gram=(unit[ids]@unit[ids].T).toarray();v=gram[np.triu_indices(6,k=1)];means.append(float(v.mean()));minimums.append(float(v.min()))
 report[structure]=dict(generated_groups=len(means),mean_pairwise_input_cosine=float(np.mean(means)),median_group_mean_cosine=float(np.median(means)),mean_min_pairwise_cosine=float(np.mean(minimums)),p10_group_mean_cosine=float(np.quantile(means,.1)),note='Source features only; generated six-node groups, original binary groups excluded; no threshold selection')
(R/'construction_feature_audit.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
