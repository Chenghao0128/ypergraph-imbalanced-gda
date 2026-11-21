"""E25. Compare fixed five vs largest cosine gap after rank 3, 4 or 5, with static vs per-epoch source embeddings."""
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


import scipy.sparse as sp
old=next(out.parent.glob("E24_*"))
ranking=np.load(old/"ranking.npz")
assert np.array_equal(indices,ranking["source_indices"])
pool=ranking["neighbors"]
sy=source.y.numpy()
n=len(sy)
original={tuple(sorted((int(a),int(b)))) for a,b in graphs["source_edges"].numpy().T if a!=b}
audit=[]

def rebuild(enc,structure,epoch,last):
    enc.eval()
    with torch.no_grad():
        z=enc(graphs["source_x"],graphs["source_edges"],"source",False,"cpu")
        z=torch.nn.functional.normalize(z).numpy()
    score=np.stack([np.einsum("ij,ij->i",z,z[col]) for col in pool.T],axis=1)
    order=np.argsort(-score,axis=1,kind="stable")
    ranked=np.take_along_axis(pool,order,1)
    sorted_scores=np.take_along_axis(score,order,1)
    gaps=sorted_scores[:,2:5]-sorted_scores[:,3:6]
    sizes=3+gaps.argmax(1) if "adaptive" in structure else np.full(n,5)
    members=[tuple(sorted(row[:k])) for row,k in zip(ranked,sizes)]
    groups=sorted(original|{tuple(sorted((i,*group))) for i,group in enumerate(members)})
    rr=[v for group in groups for v in group]
    cc=np.repeat(np.arange(len(groups)),list(map(len,groups)))
    H=sp.csr_matrix((np.ones(len(rr),dtype="float32"),(rr,cc)),shape=(n,len(groups)))
    b=sp.diags(np.asarray(H.sum(1)).ravel()**-.5)@H@sp.diags(np.asarray(H.sum(0)).ravel()**-.5)
    for c in np.unique(sy):
        ids=np.flatnonzero(sy==c)
        audit.append(dict(method=structure,epoch=epoch,c=int(c),centers=len(ids),mean_k=sizes[ids].mean(),k3=sum(sizes[ids]==3),k4=sum(sizes[ids]==4),k5=sum(sizes[ids]==5),changed=sum(members[i]!=last[i] for i in ids) if last else 0,exits=sum(len(set(last[i])-set(members[i])) for i in ids) if last else 0))
    np.savez_compressed(out/f"{structure}_{epoch}_groups.npz",ranked=ranked,sizes=sizes)
    return m.core.sparse_tensor(b.tocsr()),members

for structure in ("static_fixed","static_adaptive","dynamic_fixed","dynamic_adaptive"):
    h=None
    last=None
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
                if epoch==51 or structure.startswith("dynamic"):
                    enc.hyper,last=rebuild(enc,structure,epoch,last)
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
