"""ACM→Citation IF20 seed0. From E22 CE epoch50, fixed epochs 51–55, 2 structures × 4 losses."""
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
for structure in ("baseline","semantic"):
    h=None if structure=="baseline" else m.core.sparse_tensor(m.sp.load_npz(prev/"prepared/semantic.npz"))
    checkpoint=prev/"results"/(structure+"_source")/"checkpoint_epoch0050.pt"
    ck=torch.load(checkpoint,weights_only=False)
    assert ck["epoch"]==50
    for recipe in ("CE","CE_CB","CE_CD","CE_CB_CD"):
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
                sy=graphs["source_y"]
                loss=torch.nn.functional.cross_entropy(clf(gs),sy)
                if "CB" in recipe:
                    loss=loss+m.cross_branch_prototype_contrastive_loss(*anchors,ls,gs,sy,counts,.5)
                if "CD" in recipe:
                    loss=loss+m.cross_domain_contrastive_loss(*anchors,ls,gs,lt+gt,sy)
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
