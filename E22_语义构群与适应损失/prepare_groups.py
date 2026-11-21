from common import *
from sklearn.neighbors import NearestNeighbors

def build_groups(x,edges,y,semantic=False):
 n=len(y);a=sp.csr_matrix((np.ones(edges.shape[1]),(edges[0],edges[1])),shape=(n,n));r,c=sp.triu(a,k=1).nonzero();original={tuple(sorted((int(i),int(j)))) for i,j in zip(r,c)};generated=set();center_groups=[]
 partitions=[np.arange(n)] if not semantic else [np.flatnonzero(y==k) for k in np.unique(y)]
 for ids in partitions:
  nn=NearestNeighbors(n_neighbors=min(6,len(ids)),metric='cosine',algorithm='brute',n_jobs=1).fit(x[ids])
  for lo in range(0,len(ids),256):
   neighbors=nn.kneighbors(x[ids[lo:lo+256]],return_distance=False)
   for off,row in enumerate(neighbors):
    i=int(ids[lo+off]);friends=[int(ids[j]) for j in row if int(ids[j])!=i][:5];group=tuple(sorted(set([i]+friends)));generated.add(group);center_groups.append((i,group))
 groups=original|generated;covered=set(v for e in groups for v in e);groups.update((i,) for i in range(n) if i not in covered);groups=sorted(groups)
 rows=[];cols=[]
 for j,e in enumerate(groups):rows.extend(e);cols.extend([j]*len(e))
 h=sp.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(n,len(groups)),dtype='float32');dv=np.asarray(h.sum(1)).ravel();de=np.asarray(h.sum(0)).ravel();b=(sp.diags(1/np.sqrt(dv))@h@sp.diags(1/np.sqrt(de))).tocsr()
 def audit(gs):
  counts=[np.bincount(y[list(e)],minlength=5) for e in gs]
  return dict(count=len(gs),all_same_fraction=float(np.mean([np.count_nonzero(c)==1 for c in counts])),mean_majority_fraction=float(np.mean([c.max()/c.sum() for c in counts])))
 stats=dict(original_binary_groups=len(original),generated=audit(generated),total_groups=len(groups),incidences=h.nnz,generated_size_counts={str(k):sum(len(e)==k for e in generated) for k in sorted(set(map(len,generated)))},source_counts=np.bincount(y).tolist(),semantic_constraint=semantic,labels_used='source training labels only in semantic membership; audits are posthoc')
 for k in range(5):
  members=[e for i,e in center_groups if y[i]==k];stats.setdefault('per_center_class',[]).append(dict(class_id=k,count=len(members),same_class_member_fraction=float(np.mean([np.mean(y[list(e)]==k) for e in members]))))
 return b,stats

if __name__=='__main__':
 torch.set_num_threads(2);g,idx,rebuilt,fc=load_data();O=R/'prepared';O.mkdir(exist_ok=True);x=sp.csr_matrix(g['source_x'].numpy());edges=g['source_edges'].numpy();y=g['source_y'].numpy();audit={}
 for name,semantic in [('top5',False),('semantic',True)]:
  path=O/(name+'.npz')
  if path.exists():raise RuntimeError('Do not overwrite existing construction evidence')
  b,stats=build_groups(x,edges,y,semantic);sp.save_npz(path,b);stats['source_indices_sha256']=hashlib.sha256(idx.tobytes()).hexdigest();stats['B_sha256']=hashlib.sha256(b.indptr.tobytes()+b.indices.tobytes()+b.data.tobytes()).hexdigest()
  (O/(name+'.json')).write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf8');audit[name]=stats
  if name=='top5':
   a=sp.csr_matrix((np.ones(edges.shape[1]),(edges[0],edges[1])),shape=(len(y),len(y)));old,_=core.build_hypergraph(x,a,np.zeros(len(y),int),'generator');assert b.shape==old.shape and (b!=old).nnz==0
 (R/'construction_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(audit,ensure_ascii=False,indent=2),flush=True)
