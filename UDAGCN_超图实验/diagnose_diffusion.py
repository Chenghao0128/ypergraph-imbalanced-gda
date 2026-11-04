"""Diagnostics, uses source labels only; no target data or model selection."""
import json
import numpy as np
from run_experiment import ROOT, load_domain, subsample_source, diffusion

report={}
for name in ['acm','dblp']:
    xx,aa,yy=load_domain(name)
    for imb in [0,50]:
        x,a,y,idx=subsample_source(xx,aa,yy,imb,200)
        s=diffusion(a)
        mass=np.asarray(s.sum(1)).ravel()
        counts=np.bincount(y)
        tail=np.flatnonzero(counts<counts.mean())
        friends=[]
        for i in np.flatnonzero(np.isin(y,tail)):
            row=s.getrow(i)
            friends.append(int(np.count_nonzero((row.data>.1)&(row.indices!=i))))
        report[f'{name}_if{imb}']={
            'ppr_retained_mass_min_mean_max':[float(mass.min()),float(mass.mean()),float(mass.max())],
            'nonself_friends_min_mean_max':[int(min(friends)),float(np.mean(friends)),int(max(friends))],
            'fraction_tail_nodes_without_nonself_friends':float(np.mean(np.array(friends)==0)),
            'source_counts':counts.tolist(), 'actual_if':float(counts.max()/counts.min())}
(ROOT/'pilot_results'/'diffusion_diagnostics.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print(json.dumps(report,indent=2))
