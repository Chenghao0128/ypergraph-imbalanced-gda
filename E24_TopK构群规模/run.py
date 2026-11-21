"""Common baseline CE checkpoint, seed0 IF20, five CE+CB updates. Cosine ties by sampled-graph node ID."""
from pathlib import Path
import sys, json, hashlib, random
import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support,accuracy_score
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parent
prev=next(out.parent.glob("E22_*"))
sys.path.insert(0,str(prev))
import common as m

torch.set_num_threads(2)
graphs,indices,rebuilt,counts=m.load_data()
target_y=graphs.pop("target_y")
source=m.source_data(graphs,rebuilt)
anchors=[m.sampling_anchor_nodes(source,200,v) for v in (False,True)]
rows=[]
classes=[]

from sklearn.preprocessing import normalize
import scipy.sparse as sp
x=normalize(sp.csr_matrix(graphs["source_x"].numpy()))
sy=source.y.numpy()
n=len(sy)
neighbors=[]; similarities=[]
for lo in range(0,n,128):
    scores=(x[lo:lo+128]@x.T).toarray()
    scores[np.arange(len(scores)),lo+np.arange(len(scores))]=-np.inf
    ids=np.argsort(-scores,axis=1,kind="stable")[:,:6]
    neighbors.extend(ids)
    similarities.extend(np.take_along_axis(scores,ids,axis=1))
neighbors=np.asarray(neighbors); similarities=np.asarray(similarities)
if not (out/"ranking.npz").exists(): np.savez_compressed(out/"ranking.npz",neighbors=neighbors,cosine=similarities,source_indices=indices)
original={tuple(sorted((int(a),int(b)))) for a,b in graphs["source_edges"].numpy().T if a!=b}
audit=[]
def hypergraph(k):
    groups=sorted(original|{tuple(sorted([i,*row[:k]])) for i,row in enumerate(neighbors)})
    rr=[v for group in groups for v in group]
    cc=np.repeat(np.arange(len(groups)),list(map(len,groups)))
    H=sp.csr_matrix((np.ones(len(rr),dtype="float32"),(rr,cc)),shape=(n,len(groups)))
    b=sp.diags(np.asarray(H.sum(1)).ravel()**-.5)@H@sp.diags(np.asarray(H.sum(0)).ravel()**-.5)
    for c in np.unique(sy):
        mask=sy==c
        agree=sy[neighbors[mask,:k]]==c
        audit.append(dict(k=k,c=int(c),centers=int(mask.sum()),rank_same=agree[:,-1].mean(),rank_zero=(similarities[mask,k-1]==0).mean(),same_per_center=agree.sum(1).mean(),distinct_same=np.unique(neighbors[mask,:k][agree]).size))
    return m.core.sparse_tensor(b.tocsr())

for ksize in [0,4,5,6]:
    structure="top"+str(ksize) if ksize else "baseline"
    h=hypergraph(ksize) if ksize else None
    checkpoint=prev/"results/baseline_source/checkpoint_epoch0050.pt"
    ck=torch.load(checkpoint,weights_only=False)
    assert ck["epoch"]==50
    for recipe in ("CE_CB",):
        name=structure+"_"+recipe
        dest=out/(name+".npz")
        if not dest.exists():
            # Legacy constructor reads only the target vector length for graph shape.
            shape_inputs=dict(graphs,target_y=torch.zeros(len(graphs["target_x"]),dtype=torch.long))
            enc,clf=m.new_model(shape_inputs,rebuilt,h)
            enc.load_state_dict(ck["encoder"])
            clf.load_state_dict(ck["classifier"])
            opt=torch.optim.Adam(list(enc.parameters())+list(clf.parameters()),lr=.01,weight_decay=.001)
            opt.load_state_dict(torch.load(checkpoint,weights_only=False)["optimizer"])
            torch.set_rng_state(ck["torch_rng"])
            np.random.set_state(ck["numpy_rng"])
            random.setstate(ck["python_rng"])
            losses=[]
            for epoch in range(51,56):
                enc.train(); clf.train(); opt.zero_grad()
                ls,lt,gs,gt=m.encode_views(enc,clf,graphs,epoch,structure)
                train_y=graphs["source_y"]
                loss=torch.nn.functional.cross_entropy(clf(gs),train_y)
                if "CB" in recipe:
                    loss=loss+m.cross_branch_prototype_contrastive_loss(*anchors,ls,gs,train_y,counts,.5)
                if "CD" in recipe:
                    loss=loss+m.cross_domain_contrastive_loss(*anchors,ls,gs,lt+gt,train_y)
                assert torch.isfinite(loss)
                loss.backward()
                opt.step()
                losses.append(loss.item())
            enc.eval(); clf.eval()
            with torch.no_grad():
                probs=clf(enc(graphs["target_x"],graphs["target_edges"],"target",False,"cpu")).softmax(-1).numpy()
            np.savez_compressed(dest,p=probs,losses=losses,source_indices=indices)
        data=np.load(dest)
        p=data["p"]
        assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-6)
        if recipe=="CE":
            hist=json.loads((checkpoint.parent/"result.json").read_text())["history"][50:55]
            assert np.allclose(data["losses"],[x["loss"] for x in hist],rtol=1e-5)
        y=target_y.numpy(); pred=p.argmax(1)
        pr,rc,f,s=precision_recall_fscore_support(y,pred,labels=range(5),zero_division=0)
        tail=np.bincount(source.y.numpy())<len(source.y)/5
        rows.append(dict(structure=structure,loss=recipe,accuracy=accuracy_score(y,pred),macro=f.mean(),tail=rc[tail].mean()))
        for k in range(5):
            classes.append(dict(run=name,k=k,precision=pr[k],recall=rc[k],f1=f[k],support=s[k],predicted=int((pred==k).sum())))
        print(name,rows[-1],flush=True)
pd.DataFrame(audit).to_csv(out/"neighbors.csv",index=False)
df=pd.DataFrame(rows)
df.to_csv(out/"metrics.csv",index=False)
pc=pd.DataFrame(classes)
pc.to_csv(out/"classes.csv",index=False)
fig,axes=plt.subplots(2,2,figsize=(15,10),layout="constrained")
for ax,key in zip(axes.flat[:2],["macro","tail"]):
    df.pivot(index="loss",columns="structure",values=key).plot.bar(ax=ax,title=key,rot=0)
for ax,key in zip(axes.flat[2:],["recall","predicted"]):
    pc.pivot(index="run",columns="k",values=key).plot.bar(ax=ax,title=key,rot=35)
fig.savefig(out/"comparison.png",dpi=140)
