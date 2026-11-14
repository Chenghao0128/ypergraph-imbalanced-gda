from pathlib import Path
import os,sys,inspect,csv,json
import numpy as np
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'超边与迁移诊断'));os.environ['E11_SEED']='200'
import train as t
# Read-only instrumentation of exact construction, without changing training source.
s=inspect.getsource(t.construct).replace('def construct(', 'def audit_construct(').replace('return e.sparse_tensor(B),stats','return B,stats,groups')
ns=dict(t.__dict__);exec(s,ns);build=ns['audit_construct'];rows=[];overall=[]
for name in sorted({s for s,_ in t.PAIRS}):
 x,a,y,idx=t.sample(name);counts=np.bincount(y);tail=np.flatnonzero(counts<counts.mean())
 for mode in ['source_static','source_mutual','source_coherent','source_weighted']:
  B,stats,groups=build(x,a,mode);P=(B@B.T).tocsr();P.setdiag(0);P.eliminate_zeros()
  for c in range(len(counts)):
   centers=np.flatnonzero(y==c);nbs=[np.array([j for j in groups[i] if j!=i],dtype=int) for i in centers]
   has=np.array([len(v)>0 for v in nbs]);agree=[float(np.mean(y[v]==c)) if len(v) else 0. for v in nbs]
   op=[]
   for i in centers:
    row=P.getrow(i);op.append(float(row.data[y[row.indices]==c].sum()/row.data.sum()) if row.nnz else 0.)
   rows.append(dict(graph=name,variant=mode,class_id=c,source_count=int(counts[c]),source_tail=c in tail,mean_retained_neighbors=float(np.mean([len(v) for v in nbs])),singleton_fraction=float(1-has.mean()),agreement_empty_as_zero=float(np.mean(agree)),agreement_supported_only=float(np.mean(np.array(agree)[has])) if has.any() else None,operator_same_class_share_empty_as_zero=float(np.mean(op))))
  rr=[v for v in rows if v['graph']==name and v['variant']==mode and v['source_tail']]
  ww=np.array([v['source_count'] for v in rr]);overall.append(dict(graph=name,variant=mode,tail_agreement_node_weighted=float(np.average([v['agreement_empty_as_zero'] for v in rr],weights=ww)),tail_singleton_node_weighted=float(np.average([v['singleton_fraction'] for v in rr],weights=ww)),**stats))
O=R/'summary'
with (O/'group_per_class.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
(O/'group_audit.json').write_text(json.dumps(overall,ensure_ascii=False,indent=2),encoding='utf8')
for d in overall:print(d['graph'],d['variant'],'tail agreement',round(d['tail_agreement_node_weighted']*100,2),'tail singleton',round(d['tail_singleton_node_weighted']*100,2))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axs=plt.subplots(2,1,figsize=(13,8));names=sorted({d['graph'] for d in overall});modes=['source_static','source_mutual','source_coherent','source_weighted']
for k,v in enumerate(modes):
 rr=[next(d for d in overall if d['graph']==n and d['variant']==v) for n in names]
 for ax,key in zip(axs,['tail_agreement_node_weighted','tail_singleton_node_weighted']):ax.bar(np.arange(6)+(k-1.5)*.2,[d[key]*100 for d in rr],.2,label=v)
for ax,title in zip(axs,['Tail neighbor same-class share (empty groups=0)','Tail singleton group share']):ax.set(title=title,ylabel='%',xticks=range(6),xticklabels=names);ax.tick_params(axis='x',rotation=15);ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(O/'group_audit.png',dpi=140);plt.close(fig)
