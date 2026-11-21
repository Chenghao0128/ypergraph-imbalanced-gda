from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import torch
r=Path(__file__).resolve().parent
source=next(r.parent.glob("E18_*/initial_author_results_v3/ImGDA_ACMv9_to_Citationv1_if20_seed0_graphs.pt"))
g=torch.load(source,weights_only=True)
y=g["target_y"].numpy(); sy=g["source_y"].numpy()
df=pd.read_csv(r/"metrics.csv"); cls=pd.read_csv(r/"classes.csv")
assert len(df)==4 and len(cls)==20
ref=np.load(next(r.parent.glob("E23_*/baseline_CE_CB.npz")))
rank=np.load(r/"ranking.npz")
ids=rank["neighbors"]
assert (ids!=np.arange(len(ids))[:,None]).all() and all(len(set(row))==6 for row in ids)
assert (np.diff(rank["cosine"],axis=1)<=0).all()
for row in df.itertuples():
    z=np.load(r/(row.structure+"_CE_CB.npz"))
    assert np.array_equal(z["source_indices"],ref["source_indices"])
    if row.structure=="baseline":assert np.array_equal(z["p"],ref["p"])
    pred=z["p"].argmax(1)
    cm=np.bincount(y*5+pred,minlength=25).reshape(5,5)
    recall=cm.diagonal()/cm.sum(1)
    f=2*cm.diagonal()/(cm.sum(0)+cm.sum(1))
    assert np.allclose([row.accuracy,row.macro,row.tail],[cm.trace()/len(y),f.mean(),recall[np.bincount(sy)<len(sy)/5].mean()])
    subset=cls[cls.run==row.structure+"_CE_CB"]
    assert np.allclose(subset.recall,recall) and np.allclose(subset.f1,f)
print(df.to_string(index=False));print(cls.pivot(index="run",columns="k",values="recall").round(4))
audit=pd.read_csv(r/"neighbors.csv")
for k in [4,5,6]:
    s=audit[(audit.k==k)&(audit.centers<len(sy)/5)]
    print(k, np.average(s.rank_same,weights=s.centers),np.average(s.rank_zero,weights=s.centers),np.average(s.same_per_center,weights=s.centers),s.distinct_same.sum())
inputs=[r/"run.py",r/"ranking.npz",next(r.parent.glob("E22_*/results/baseline_source/checkpoint_epoch0050.pt"))]
(r/"verification.json").write_text(json.dumps(dict(baseline_matches=True,metrics_checked=4,seed=0,epochs=[51,55],sha256={p.name:hashlib.file_digest(p.open("rb"),"sha256").hexdigest() for p in inputs}),indent=2))
