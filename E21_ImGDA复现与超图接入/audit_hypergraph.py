from pathlib import Path
import sys,json,numpy as np,torch,scipy.sparse as sp
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'UDAGCN_超图实验'));import run_experiment as core
g=torch.load(R.parent/'E18_ImGDA_PALA对比/initial_author_results_v3/ImGDA_ACMv9_to_Citationv1_if20_seed0_graphs.pt',weights_only=True)
y=g['source_y'].numpy();e=g['source_edges'].numpy();n=len(y);a=sp.csr_matrix((np.ones(e.shape[1]),(e[0],e[1])),shape=(n,n));h,stats=core.build_hypergraph(sp.csr_matrix(g['source_x'].numpy()),a,np.zeros(n,int),'generator');csc=h.tocsc();records=[]
for j in range(h.shape[1]):
 ids=csc.indices[csc.indptr[j]:csc.indptr[j+1]];cnt=np.bincount(y[ids],minlength=5);records.append((len(ids),cnt.max()/len(ids),np.count_nonzero(cnt)==1))
byclass=[]
for c in range(5):
 members=np.flatnonzero(y==c);totals=[]
 for i in members:
  groups=h.indices[h.indptr[i]:h.indptr[i+1]];support=set()
  for j in groups:support.update(csc.indices[csc.indptr[j]:csc.indptr[j+1]].tolist())
  support.discard(int(i));totals.append(sum(y[v]==c for v in support)/max(len(support),1))
 byclass.append(dict(class_id=c,source_count=len(members),mean_same_class_fraction_in_H_neighborhood=float(np.mean(totals))))
x=np.array(records,dtype=float);by_size={str(int(k)):dict(count=int((x[:,0]==k).sum()),majority_fraction=float(x[x[:,0]==k,1].mean()),pure_fraction=float(x[x[:,0]==k,2].mean())) for k in np.unique(x[:,0])}
d=dict(stats=stats,mean_group_majority_fraction=float(x[:,1].mean()),pure_group_fraction=float(x[:,2].mean()),by_group_size=by_size,per_source_class=byclass,source_edge_homophily=float((y[e[0]]==y[e[1]]).mean()),warning='Source labels used only for posthoc audit; construction passed all-zero dummy labels. Size2 groups are original binary edges; size6 are generated Top5 groups.')
(R/'hypergraph_source_audit_v2.json').write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8');print(by_size)
