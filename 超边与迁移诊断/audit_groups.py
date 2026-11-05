"""Measure constructed groups before using labels; no oracle construction."""
from common import *
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False

def groups(x):
    knn=NearestNeighbors(n_neighbors=min(6,x.shape[0]),metric='cosine',algorithm='brute',n_jobs=1).fit(x)
    centered=[];distances=[]
    for lo in range(0,x.shape[0],256):
        ds,ids=knn.kneighbors(x[lo:lo+256])
        for j,(dd,ii) in enumerate(zip(ds,ids)):
            keep=ii!=lo+j;centered.append(ii[keep][:5]);distances.append(dd[keep][:5])
    return centered,distances

def op_stats(m,y,tail):
    m=m.tocsr().copy();m.setdiag(0);m.eliminate_zeros()
    total=np.asarray(m.sum(1)).ravel();same=np.zeros(len(y))
    for c in np.unique(y):
        ix=np.flatnonzero(y==c);same[ix]=np.asarray(m[ix][:,ix].sum(1)).ravel()
    ratio=np.divide(same,total,out=np.full_like(same,np.nan),where=total>0)
    def part(ix):
        valid=ix[total[ix]>0]
        return dict(nodes=len(ix),with_nonself_support=len(valid),same_class_share=float(np.mean(ratio[valid])) if len(valid) else None,
            any_same_class_support=float(np.mean(same[ix]>1e-12)),zero_nonself_share=float(np.mean(total[ix]==0)))
    return dict(all=part(np.arange(len(y))),tail=part(np.flatnonzero(np.isin(y,tail))),per_class={str(c):part(np.flatnonzero(y==c)) for c in np.unique(y)})

def measure(name,mode,x,a,y,idx):
    counts=np.bincount(y);tail=np.flatnonzero(counts<counts.mean());rows=[]
    for variant in ['generator','shuffled']:
        xx=x if variant=='generator' else x[np.random.default_rng(SEED+77123).permutation(len(y))]
        ng,dd=groups(xx)
        agree=np.array([np.mean(y[js]==y[i]) for i,js in enumerate(ng)])
        expected=(counts[y]-1)/(len(y)-1)
        tailmask=np.isin(y,tail)
        # Reconstruct incidence exactly, including deduplication and uncovered singletons.
        rr,cc=sp.triu(a,k=1).nonzero();edges={tuple(sorted((int(i),int(j)))) for i,j in zip(rr,cc)}
        edges.update(tuple(sorted(set([i]+js.tolist()))) for i,js in enumerate(ng))
        covered=set(v for edge in edges for v in edge);edges.update((i,) for i in range(len(y)) if i not in covered)
        edges=sorted(edges);r=[];c=[]
        for j,edge in enumerate(edges):r.extend(edge);c.extend([j]*len(edge))
        h=sp.csr_matrix((np.ones(len(r)),(r,c)),shape=(len(y),len(edges)))
        dv=np.asarray(h.sum(1)).ravel();de=np.asarray(h.sum(0)).ravel()
        b=(sp.diags(1/np.sqrt(dv))@h@sp.diags(1/np.sqrt(de))).tocsr()
        reference,stats=e.build_hypergraph(xx,a,y,'generator')
        delta=b-reference;assert delta.nnz==0 or np.max(np.abs(delta.data))<1e-6
        m=b@b.T
        rows.append(dict(variant=variant,center_agreement=float(agree.mean()),tail_center_agreement=float(agree[tailmask].mean()),
            tail_random_expectation=float(expected[tailmask].mean()),tail_excess_over_random=float((agree-expected)[tailmask].mean()),
            zero_similarity_neighbor_fraction=float(np.mean(np.concatenate(dd)>=1-1e-7)),
            per_class_center_agreement=[float(agree[y==c].mean()) for c in range(len(counts))],
            operator=op_stats(m,y,tail),mean_self_weight_share=float(np.mean(m.diagonal()/np.asarray(m.sum(1)).ravel())),
            hypergraph=stats))
    return dict(name=name,mode=mode,nodes=len(y),counts=counts.tolist(),tail_classes=tail.tolist(),source_index_sha256=hashlib.sha256(idx.tobytes()).hexdigest(),
        local_operator=op_stats(a,y,tail),groups=rows)

if __name__=='__main__':
    out=ROOT/'audit';out.mkdir(exist_ok=True);records=[]
    names=['airport_brazil','airport_europe','airport_usa','webkb_cornell','webkb_texas','webkb_wisconsin','twitch_pt','twitch_es']
    with threadpool_limits(limits=2):
        for name in names:
            x,a,y=load(name);records.append(measure(name,'full',x,a,y,np.arange(len(y))))
            if not name.startswith('webkb_'):
                x,a,y,idx=sample(name);records.append(measure(name,'source_IF10',x,a,y,idx))
            print('AUDIT',name,flush=True)
    dump(out/'group_quality.json',records)
    selected=[r for r in records if r['mode']=='source_IF10' or r['name'].startswith('webkb_')]
    fig,axs=plt.subplots(1,2,figsize=(13,5));ix=np.arange(len(selected));width=.25
    for off,(key,title) in enumerate([('tail_center_agreement','少数类中心的5个邻居：同类比例'),('operator','少数类非自环传播权重：同类比例')]):
        ax=axs[off]
        for j,v in enumerate(['generator','shuffled']):
            vals=[100*(r['groups'][j][key] if key!='operator' else r['groups'][j]['operator']['tail']['same_class_share']) for r in selected]
            ax.bar(ix+(j-.5)*width,vals,width,label='相似群组' if j==0 else '打乱群组')
        vals=[100*(r['groups'][0]['tail_random_expectation'] if key!='operator' else (r['local_operator']['tail']['same_class_share'] or 0)) for r in selected]
        ax.scatter(ix,vals,marker='x',color='black',label='随机成员期望' if key!='operator' else '原图邻域（无邻居者排除）',zorder=4)
        ax.set(title=title,xticks=ix,xticklabels=[r['name'] for r in selected],ylim=(0,100),ylabel='%')
        ax.tick_params(axis='x',rotation=60);ax.legend(fontsize=8)
    fig.suptitle('固定E09源图样本的超边质量；标签只用于构造后的审计，非训练选参')
    fig.tight_layout();fig.savefig(out/'group_quality.png',dpi=150);plt.close(fig)
