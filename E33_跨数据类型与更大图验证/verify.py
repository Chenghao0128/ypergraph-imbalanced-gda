"""Restore final checkpoints and verify numerical/data protocol invariants."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(next(ROOT.parent.glob("E22_*"))))
import common as m
torch.set_num_threads(2)
records=[]
for protocol_path in sorted(ROOT.glob("*_to_*/protocol.json")):
    dest=protocol_path.parent
    protocol=json.loads((dest/"protocol.json").read_text())
    s=torch.load(ROOT/"prepared"/(protocol["source"]+"_if10.pt"),weights_only=False)
    t=torch.load(ROOT/"prepared"/(protocol["target"]+"_full.pt"),weights_only=False)
    for data in (s,t):
        n=len(data["y"])
        assert data["x"].shape[0]==n
        assert data["edges"].min()>=0 and data["edges"].max()<n
        assert data["global_edges"].min()>=0 and data["global_edges"].max()<n
        assert torch.isfinite(data["global_norm"]).all() and (data["global_norm"]>=0).all()
    g={}
    for side,data in (("source",s),("target",t)):
        g.update({side+"_x":data["x"],side+"_y":data["y"] if side=="source" else torch.zeros(len(data["y"]),dtype=torch.long),side+"_edges":data["edges"],side+"_global_edges":data["global_edges"],side+"_global_norm":data["global_norm"]})
    rebuilt=dict(edges=s["global_edges"],norm=s["global_norm"])
    enc,clf=m.new_model(g,rebuilt,None)
    ck=torch.load(dest/"checkpoint_0200.pt",weights_only=False)
    assert ck["epoch"]==200 and len(ck["history"])==200
    assert {int(v["step"]) for v in ck["optimizer"]["state"].values()}=={200}
    assert ck["code_hash"]==hashlib.sha256((ROOT/"run.py").read_bytes()).hexdigest()
    enc.load_state_dict(ck["encoder"])
    clf.load_state_dict(ck["classifier"])
    enc.eval()
    clf.eval()
    with torch.no_grad():
        target=clf(enc(g["target_x"],g["target_edges"],"target",False,"cpu")).numpy()
        saved=np.load(dest/"logits.npz")["global_logits"]
        error=float(abs(target-saved).max())
        assert error==0
        fits={}
        for comp in (True,False):
            pred=clf(enc(g["source_x"],g["source_edges"],"source",comp,"cpu")).argmax(1).numpy()
            y=s["y"].numpy()
            k=len(s["full_counts"])
            cm=np.bincount(y*k+pred,minlength=k*k).reshape(k,k)
            f=2*cm.diagonal()/(cm.sum(0)+cm.sum(1))
            fits["with_compensation" if comp else "without_compensation"]=dict(accuracy=cm.trace()/len(y),macro=float(f.mean()))
    with torch.no_grad():
        projected=torch.sparse.mm(enc.features["source"],enc.conv_layers[0].weight)
        signal=torch.sparse.mm(enc.ops[("source",True)],projected)+enc.conv_layers[0].bias
        compensation=enc.compensation_layers[0].compensation
        component_norms=dict(first_global_signal=float(signal.norm(dim=1).mean()),first_node_compensation=float(compensation.norm(dim=1).mean()),source_mean_feature_nnz=s["x"]._nnz()/len(s["y"]))
    records.append(dict(task=dest.name,target_logits_exact_replay=True,source_training_fit_only=fits,source_component_norms=component_norms))
    print(records[-1],flush=True)
(ROOT/("checkpoint_verification.json" if len(records)==4 else f"checkpoint_verification_partial{len(records)}.json")).write_text(json.dumps(records,indent=2))
