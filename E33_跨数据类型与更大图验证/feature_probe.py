"""Prepare the remaining distinct source and add a fixed feature-only sanity probe."""
from pathlib import Path
import ast,json,sys
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
tree=ast.parse((ROOT/"run.py").read_text(encoding="utf8"))
prefix=[]
for node in tree.body:
    if isinstance(node,ast.For):
        break
    prefix.append(node)
exec(compile(ast.Module(body=prefix,type_ignores=[]),str(ROOT/"run.py"),"exec"),globals())
prepare("twitch_engb",True)
records=[]
with threadpool_limits(limits=2):
    for source,target in TASKS:
        s=prepare(source,True)
        t=prepare(target,False)
        def matrix(data):
            x=data["x"].coalesce()
            return normalize(sp.csr_matrix((x.values().numpy(),x.indices().numpy()),shape=x.shape))
        model=LogisticRegression(C=1,class_weight="balanced",max_iter=1000)
        model.fit(matrix(s),s["y"].numpy())
        pred=model.predict(matrix(t))
        y=t["y"].numpy()
        k=len(s["full_counts"])
        cm=np.bincount(y*k+pred,minlength=k*k).reshape(k,k)
        f=2*cm.diagonal()/(cm.sum(0)+cm.sum(1))
        records.append(dict(task=source+"_to_"+target,accuracy=float(cm.trace()/len(y)),macro=float(f.mean()),recall=(cm.diagonal()/cm.sum(1)).tolist(),purpose="fixed feature-only diagnostic, source labels only; not hypergraph variant"))
(ROOT/"feature_probe.json").write_text(json.dumps(records,indent=2))
print(records)
