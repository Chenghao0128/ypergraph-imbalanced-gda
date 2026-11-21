"""Source-only surrogate checks. Finite differences verify the fixed-mass derivative."""
from pathlib import Path
import ast,json,sys
import numpy as np,torch
import torch.nn.functional as F
import scipy.sparse as sp
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(next(ROOT.parent.glob("E22_*"))))
import common as m
torch.set_num_threads(2)
graphs,_,_,_=m.load_data()
y=graphs["source_y"]
a=np.load(ROOT/"candidates.npz")
pool=torch.from_numpy(a["pool"]);features=torch.from_numpy(a["features"]);n=len(pool)
a=np.load(ROOT/"source_split.npz")
support=torch.from_numpy(a["support"]);query=torch.from_numpy(a["query"])
a=np.load(ROOT/"proxy_data.npz")
proxy_z=torch.from_numpy(a["z"]);base_head=torch.from_numpy(a["base_head"])
original=sorted({tuple(sorted((int(i),int(j)))) for i,j in graphs["source_edges"].T if i!=j})
original_nodes=torch.tensor([v for e in original for v in e])
incidence_nodes=torch.cat([original_nodes,torch.cat([torch.arange(n)[:,None],pool],1).flatten()])
incidence_groups=torch.cat([torch.arange(len(original)).repeat_interleave(2),torch.arange(n).repeat_interleave(11)+len(original)])
group_count=len(original)+n
for node in ast.parse((ROOT/"run.py").read_text(encoding="utf8")).body:
    if isinstance(node,ast.FunctionDef) and node.name in ["proxy_embedding","balanced_loss"]:
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(ROOT/"run.py"),"exec"),globals())

def query_risk(embedding,objective):
    head=base_head.clone().requires_grad_()
    inner=F.cross_entropy(embedding[support]@head,y[support])
    gradient=torch.autograd.grad(inner,head,create_graph=True)[0]
    logits=embedding[query]@(head-gradient)
    return balanced_loss(logits,y[query]) if objective=="balanced" else F.cross_entropy(logits,y[query])

records=[]
for objective in ["uniform","balanced"]:
    selected=json.loads((ROOT/f"selector_{objective}.json").read_text())
    initial,_=proxy_embedding(torch.tensor([1.,0.,0.]),torch.tensor(0.))
    start=query_risk(initial,objective).item()
    weights=torch.tensor(selected["weights"],requires_grad=True)
    embedding,membership=proxy_embedding(weights,torch.tensor(0.))
    loss=query_risk(embedding,objective)
    derivative=torch.autograd.grad(loss,weights)[0]
    finite=[]
    for j in range(3):
        delta=torch.zeros(3);delta[j]=.01
        high,_=proxy_embedding(weights.detach()+delta,torch.tensor(0.))
        low,_=proxy_embedding(weights.detach()-delta,torch.tensor(0.))
        finite.append((query_risk(high,objective).item()-query_risk(low,objective).item())/.02)
    assert np.allclose(derivative.numpy(),finite,atol=5e-5,rtol=.05),(derivative,finite)
    b=m.core.sparse_tensor(sp.load_npz(ROOT/(objective+"_B.npz")))
    hard=.75*proxy_z+.25*torch.sparse.mm(b,torch.sparse.mm(b.T,proxy_z))
    fixed_b=m.core.sparse_tensor(sp.load_npz(ROOT/"fixed_B.npz"))
    fixed_embedding=.75*proxy_z+.25*torch.sparse.mm(fixed_b,torch.sparse.mm(fixed_b.T,proxy_z))
    records.append(dict(fixed_hard_query_loss=query_risk(fixed_embedding,objective).item(),objective=objective,initial_soft_query_loss=start,final_soft_query_loss=loss.item(),final_hard_query_loss=query_risk(hard,objective).item(),max_soft_mass_error=float((membership.sum(1)-5).abs().max().detach()),gradient=derivative.tolist(),finite_difference=finite))
(ROOT/"source_diagnosis.json").write_text(json.dumps(records,indent=2))
print(json.dumps(records,indent=2))
