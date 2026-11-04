"""Post-hoc diagnostics only. No model training or parameter selection.
Reconstruct exact source operators; use source truth and saved target predictions.
"""
import json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.neighbors import NearestNeighbors
import run_experiment as exp

ROOT=exp.ROOT
OUT=ROOT/'diagnostics'
OUT.mkdir(exist_ok=True)


def operator_support(op,y):
    """Row-normalized positive weights to OTHER nodes, excluding self.
    This is a structural diagnostic, not causal utility or actual feature influence.
    """
    op=op.tocsr().copy()
    diag=op.diagonal()
    total=np.asarray(op.sum(1)).ravel()
    self_fraction=np.divide(diag,total,out=np.zeros_like(total),where=total>0)
    op.setdiag(0);op.eliminate_zeros()
    peer=np.asarray(op.sum(1)).ravel()
    shares=[]
    for c in range(6):
        own=np.asarray(op[:,y==c].sum(1)).ravel()
        shares.append(np.divide(own,peer,out=np.zeros_like(peer),where=peer>0))
    mix=np.stack(shares,axis=1)
    rows=[]
    for c in range(6):
        mask=y==c; has=mask&(peer>0)
        rows.append({'class':c,'nodes':int(mask.sum()),
                     'fraction_without_peer':float(np.mean(peer[mask]==0)),
                     'same_class_peer_weight_share':float(mix[has,c].mean()) if has.any() else None,
                     'self_weight_share':float(self_fraction[mask].mean()),
                     'mean_peer_weight_distribution':mix[has].mean(0).tolist() if has.any() else None})
    return rows


records={}
for source,target in [('acm','dblp'),('dblp','acm')]:
    xx,aa,yy=exp.load_domain(source)
    _,_,ty=exp.load_domain(target)
    for ratio in [10,20,50]:
        x,a,y,idx=exp.subsample_source(xx,aa,yy,ratio,200)
        counts=np.bincount(y); tail=np.flatnonzero(counts<counts.mean())
        deg=np.diff(a.indptr)
        ncomp,comp=connected_components(a,directed=False)
        gen,gs=exp.build_hypergraph(x,a,y,'generator')
        # Capture the exact diffusion used by enhanced construction, avoiding
        # a separate approximate reconstruction.
        captured={};original=exp.diffusion
        def capture(*args,**kwargs):
            captured['s']=original(*args,**kwargs)
            return captured['s']
        exp.diffusion=capture
        try: enh,es=exp.build_hypergraph(x,a,y,'enhanced')
        finally:exp.diffusion=original
        s=captured['s'];mass=np.asarray(s.sum(1)).ravel()
        nbr=NearestNeighbors(n_neighbors=6,metric='cosine',algorithm='brute',n_jobs=1).fit(x)
        knn=[]; sims=[]
        for lo in range(0,len(y),256):
            dist,ids=nbr.kneighbors(x[lo:lo+256])
            for off,(dr,ir) in enumerate(zip(dist,ids)):
                i=lo+off; mask=ir!=i;knn.append(ir[mask][:5]);sims.append(1-dr[mask][:5])
        knn=np.array(knn);sims=np.array(sims)
        perclass=[]
        for c in range(6):
            m=y==c; own=y[knn[m]]==c
            perclass.append({'class':c,'nodes':int(m.sum()),'tail':bool(c in tail),
                             'isolated_fraction':float(np.mean(deg[m]==0)),
                             'knn_same_class_fraction':float(own.mean()),
                             'knn_no_same_class_neighbor_fraction':float(np.mean(own.sum(1)==0)),
                             'knn_mean_cosine':float(sims[m].mean()),
                             'knn_zero_cosine_fraction':float(np.mean(sims[m]<=1e-7))})
        leader_stats=[]
        for c,l in es['leaders'].items():
            row=s.getrow(l);others=row.indices[row.indices!=l]
            leader_stats.append({'class':int(c),'local_id':int(l),'original_id':int(idx[l]),
                                 'degree':int(deg[l]),'component_size':int(np.count_nonzero(comp==comp[l])),
                                 'diffusion_row_mass':float(mass[l]),'diffusion_self_mass':float(s[l,l]),
                                 'nonself_diffusion_entries':len(others),
                                 'original_degree_percentile_in_class':float(np.mean(deg[y==c]<=deg[l]))})
        friend_counts=[]
        for i in np.flatnonzero(np.isin(y,tail)):
            row=s.getrow(i)
            friend_counts.append(int(np.count_nonzero((row.data>.1)&(row.indices!=i))))
        operators={'local':operator_support(exp.normalize(a+sp.eye(len(y))),y),
                   'ppmi':operator_support(exp.ppmi(a,200),y),
                   'generator':operator_support(gen@gen.T,y),
                   'enhanced':operator_support(enh@enh.T,y)}
        target_results={}
        for variant in ['baseline','generator','enhanced']:
            f=ROOT/'pilot_results'/f'{source}_to_{target}_if{ratio}_seed200_{variant}.json'
            r=json.loads(f.read_text(encoding='utf8'))
            assert r['source_counts']==counts.tolist()
            pred=np.load(f.with_name(f.stem+'_predictions.npz'))['target_predictions']
            prec,rec,f1,support=precision_recall_fscore_support(ty,pred,labels=np.arange(6),zero_division=0)
            target_results[variant]={'metrics':r['metrics'],'confusion_counts':confusion_matrix(ty,pred,labels=np.arange(6)).tolist(),
                                     'per_class_precision':prec.tolist(),'per_class_f1':f1.tolist(),
                                     'last_training':r['history'][-1]}
        record={'source_counts':counts.tolist(),'source_total_nodes':len(y),'source_actual_if':float(counts.max()/counts.min()),
                'tail_classes':tail.tolist(),'source_edges':int(a.nnz//2),'components':ncomp,
                'source_isolated_fraction':float(np.mean(deg==0)), 'per_class_construction':perclass,
                'hypergraph_stats':{'generator':gs,'enhanced':es},'leaders':leader_stats,
                'fraction_tail_no_nonself_friend':float(np.mean(np.array(friend_counts)==0)),
                'operators':operators,'target_results':target_results}
        key=f'{source}_to_{target}_if{ratio}'
        records[key]=record
        (OUT/'diagnosis_raw.json').write_text(json.dumps(records,indent=2),encoding='utf8')
        print(key,'tail',tail.tolist(),'isolate',round(record['source_isolated_fraction'],3),
              'leaders degree',[r['degree'] for r in leader_stats],flush=True)
print('Completed all six settings. Post-hoc source/target diagnostics saved.',flush=True)
