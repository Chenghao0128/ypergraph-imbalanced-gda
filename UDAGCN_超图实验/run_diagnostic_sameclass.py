"""Hypothesis test: remove cross-class members from source KNN hyperedges.
Source is fully labeled, so this is legal source supervision, not target oracle.
Keep original adjacency hyperedges, training settings and shared parameters.
Only run the preselected DBLP->ACM IF20 seed200 case; no target selection.
"""
import sys
import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors
import run_experiment as exp


def filtered_source_hypergraph(x,a,y,variant,k=5):
    assert variant=='diagnostic_sameclass'
    n=len(y);r,c=sp.triu(a,k=1).nonzero()
    edges={tuple(sorted((int(i),int(j)))) for i,j in zip(r,c)}
    adj=len(edges)
    nbr=NearestNeighbors(n_neighbors=min(k+1,n),metric='cosine',algorithm='brute',n_jobs=1).fit(x)
    for lo in range(0,n,256):
        ids=nbr.kneighbors(x[lo:lo+256],return_distance=False)
        for off,row in enumerate(ids):
            i=lo+off
            candidates=[int(j) for j in row if j!=i][:k]
            members=[j for j in candidates if y[j]==y[i]]
            edges.add(tuple(sorted(set([i]+members))))
    covered={i for e in edges for i in e};edges.update((i,) for i in range(n) if i not in covered)
    rr=[];cc=[]
    for j,e in enumerate(sorted(edges)):rr.extend(e);cc.extend([j]*len(e))
    h=sp.csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(n,len(edges)),dtype='float32')
    dv=np.asarray(h.sum(1)).ravel();de=np.asarray(h.sum(0)).ravel()
    b=sp.diags(dv**-.5)@h@sp.diags(de**-.5)
    return b.tocsr(),{'adj_edges':adj,'total_hyperedges':len(edges),'incidences':h.nnz,
                     'mean_size':float(de.mean()),'max_size':int(de.max()),
                     'intervention':'source-only true-label filtering of original top5; no refilling; adjacency unchanged'}


if __name__=='__main__':
    exp.build_hypergraph=filtered_source_hypergraph
    sys.argv=[sys.argv[0],'--source','dblp','--target','acm','--ifs','20',
              '--seeds','200','--epochs','200','--threads','2',
              '--variants','diagnostic_sameclass','--output','diagnostic_results']
    exp.main()
