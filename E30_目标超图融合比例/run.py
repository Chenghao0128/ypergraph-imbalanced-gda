"""Predeclared alpha sensitivity, full loss, common strong checkpoint."""
from pathlib import Path
import json, random, hashlib
import numpy as np
import torch
import torch.nn.functional as F
import helpers as h

ROOT=Path(__file__).resolve().parent
alphas=[0.,.1,.25,.5,1.]

def logits(enc,clf):
    enc.eval();clf.eval()
    with torch.no_grad():
        global_z=enc(h.graphs["target_x"],h.graphs["target_edges"],"target",False,"cpu")
        hyper_z=h.hyper_view(enc,"target",205)
    return global_z,hyper_z

def probabilities(enc,clf,alpha):
    zg,zh=logits(enc,clf)
    with torch.no_grad():
        return clf((1-alpha)*zg+alpha*zh).softmax(-1).numpy()

for alpha in alphas:
    name=f"alpha_{alpha:g}"
    dest=ROOT/(name+".npz")
    if dest.exists():continue
    enc,clf,ck=h.make_model()
    before=probabilities(enc,clf,alpha)
    opt=torch.optim.Adam(list(enc.parameters())+list(clf.parameters()),lr=.01,weight_decay=.001)
    opt.load_state_dict(ck["optimizer"])
    torch.set_rng_state(ck["torch_rng"]);np.random.set_state(ck["numpy_rng"]);random.setstate(ck["python_rng"])
    initial=h.m.parameter_hash(enc,clf)
    history=[]
    for epoch in range(201,206):
        enc.train();clf.train();opt.zero_grad()
        ls,lt,gs,gt=h.m.encode_views(enc,clf,h.graphs,epoch,"baseline")
        if alpha:
            gt=(1-alpha)*gt+alpha*h.hyper_view(enc,"target",epoch)
        sy=h.graphs["source_y"]
        ce=F.cross_entropy(clf(gs),sy)
        cb=h.m.cross_branch_prototype_contrastive_loss(*h.anchors,ls,gs,sy,h.full_counts,.5)
        cd=h.m.cross_domain_contrastive_loss(*h.anchors,ls,gs,lt+gt,sy)
        loss=ce+cb+cd
        assert torch.isfinite(loss)
        loss.backward();opt.step()
        history.append(dict(epoch=epoch,CE=ce.item(),CB=cb.item(),CD=cd.item()))
    after=probabilities(enc,clf,alpha)
    np.savez_compressed(dest,before=before,p=after,source_indices=h.indices)
    (ROOT/(name+"_audit.json")).write_text(json.dumps(dict(initial=initial,final=h.m.parameter_hash(enc,clf),history=history),indent=2))
    if alpha==0:
        zg,zh=logits(enc,clf)
        for a in alphas:
            with torch.no_grad():p=clf((1-a)*zg+a*zh).softmax(-1).numpy()
            np.savez_compressed(ROOT/f"fixed_alpha_{a:g}.npz",p=p)
    print("DONE",alpha,flush=True)
(ROOT/"protocol.json").write_text(json.dumps(dict(seed=0,IF=20,alphas=alphas,epochs=[201,205],fixed_model="alpha0 model at205, all five deployment ratios",training="each alpha independently restores epoch200 complete-loss checkpoint; CE+CB+CD",eta_in_source=0,target_labels="fixed evaluations only, no selection",run_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
