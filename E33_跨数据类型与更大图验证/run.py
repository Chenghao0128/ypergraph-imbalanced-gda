"""Four new ImGDA tasks, full graphs, predeclared target structure controls."""
from pathlib import Path
import csv
import hashlib
import io
import json
import random
import sys
import time
import zipfile

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent
E22 = next(ROOT.parent.glob("E22_*"))
sys.path.insert(0, str(E22))
import common as m
from utils import make_longtailed_data_remove
from nonnegative_ppmi import NonnegativePPMI

torch.set_num_threads(2)
PREP = ROOT / "prepared"
PREP.mkdir(exist_ok=True)
OLD = ROOT.parent / "跨图类型验证"
TASKS = [("airport_europe", "airport_usa"), ("airport_usa", "airport_europe"), ("twitch_es", "twitch_de"), ("twitch_engb", "twitch_de")]


def raw_data(name):
    if name not in ("twitch_de", "twitch_engb"):
        p = OLD / "prepared"
        return sp.load_npz(p / (name+"_x.npz")), sp.load_npz(p / (name+"_a.npz")), np.load(p / (name+"_y.npy"))
    language = "DE" if name == "twitch_de" else "ENGB"
    with zipfile.ZipFile(OLD / "raw/twitch.zip") as archive:
        stem = "twitch/"+language+"/musae_"+language
        records = list(csv.DictReader(io.StringIO(archive.read(stem+"_target.csv").decode())))
        n = len(records)
        ids = np.array([int(row["new_id"]) for row in records])
        assert np.array_equal(np.sort(ids), np.arange(n))
        labels = np.empty(n, dtype="int64")
        for row in records:
            assert row["mature"] in ("True", "False")
            labels[int(row["new_id"])] = int(row["mature"] == "True")
        edge_rows = list(csv.reader(io.StringIO(archive.read(stem+"_edges.csv").decode())))[1:]
        edges = np.asarray(edge_rows, dtype="int64")
        assert edges.min() >= 0 and edges.max() < n
        adjacency = sp.csr_matrix((np.ones(len(edges)), (edges[:,0],edges[:,1])), shape=(n,n))
        adjacency = adjacency.maximum(adjacency.T).tocsr()
        adjacency.setdiag(0)
        adjacency.eliminate_zeros()
        adjacency.data[:] = 1
        filename = stem+".json" if language == "DE" else stem+"_features.json"
        features = json.loads(archive.read(filename))
        rr, cc = [], []
        for node, values in features.items():
            unique = sorted(set(values))
            assert 0 <= int(node) < n and all(0 <= v < 3170 for v in unique)
            rr.extend([int(node)]*len(unique))
            cc.extend(unique)
        x = sp.csr_matrix((np.ones(len(rr),dtype="float32"),(rr,cc)),shape=(n,3170))
        return x, adjacency, labels


def prepare(name, imbalance):
    tag = name + ("_if10" if imbalance else "_full")
    path = PREP / (tag+".pt")
    if path.exists():
        return torch.load(path, weights_only=False)
    x, adjacency, labels = raw_data(name)
    row, col = adjacency.nonzero()
    edges = torch.tensor(np.stack([row,col]),dtype=torch.long)
    y = torch.from_numpy(labels)
    full_counts = torch.bincount(y)
    indices = torch.arange(len(y))
    if imbalance:
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        _, mask, _, _, edge_mask = make_longtailed_data_remove(edges,y,full_counts.tolist(),len(full_counts),10,torch.ones(len(y),dtype=torch.bool))
        indices = mask.nonzero().flatten()
        mapping = torch.full((len(y),),-1,dtype=torch.long)
        mapping[indices] = torch.arange(len(indices))
        edges = mapping[edges[:,edge_mask]]
        assert (edges >= 0).all()
        x = x[indices.numpy()]
        y = y[indices]
    np.random.seed(0)
    ge, gv = NonnegativePPMI(1,1).norm(edges,len(y))
    assert torch.isfinite(gv).all()
    local = set((edges[0]*len(y)+edges[1]).tolist())
    global_pairs = set((ge[0]*len(y)+ge[1]).tolist())
    data = dict(x=m.core.sparse_tensor(x.tocsr()),y=y,edges=edges,global_edges=ge,global_norm=gv,indices=indices,full_counts=full_counts)
    torch.save(data,path)
    audit = dict(domain=name,source_IF=10 if imbalance else None,full_nodes=len(labels),nodes=len(y),full_undirected_edges=adjacency.nnz//2,induced_undirected_edges=edges.shape[1]//2,features=x.shape[1],classes=len(full_counts),counts=torch.bincount(y).tolist(),source_indices_sha256=m.tensor_hash(indices),global_direct_coverage=len(local&global_pairs)/max(1,len(local)),negative_global_weights=int(sum(gv<0)))
    (PREP/(tag+".json")).write_text(json.dumps(audit,indent=2))
    print("PREPARED",tag,audit["nodes"],flush=True)
    return data


def operator(name, target, kind):
    path = PREP/(name+"_"+kind+"_B.npz")
    if path.exists():
        return m.core.sparse_tensor(sp.load_npz(path))
    n = len(target["y"])
    originals = {tuple(sorted((int(a),int(b)))) for a,b in target["edges"].T if a!=b}
    groups = set(originals)
    if kind != "binary":
        pool_path = PREP/(name+"_pool.npz")
        if pool_path.exists():
            pool = np.load(pool_path)["pool"]
        else:
            coo=target["x"].coalesce()
            x=sp.csr_matrix((coo.values().numpy(),coo.indices().numpy()),shape=coo.shape)
            x=normalize(x)
            pool=[]
            for lo in range(0,n,128):
                score=(x[lo:lo+128]@x.T).toarray()
                score[np.arange(len(score)),lo+np.arange(len(score))]=-np.inf
                pool.extend(np.argsort(-score,axis=1,kind="stable")[:,:10])
            pool=np.asarray(pool)
            np.savez_compressed(pool_path,pool=pool)
        chosen=pool[:,:5] if kind=="top5" else np.take_along_axis(pool,np.argsort(np.random.default_rng(819).random(pool.shape),axis=1)[:,:5],axis=1)
        groups.update(tuple(sorted((i,*row))) for i,row in enumerate(chosen))
    covered={v for group in groups for v in group}
    groups.update((i,) for i in range(n) if i not in covered)
    groups=sorted(groups)
    rr=[v for group in groups for v in group]
    cc=np.repeat(np.arange(len(groups)),list(map(len,groups)))
    h=sp.csr_matrix((np.ones(len(rr),dtype="float32"),(rr,cc)),shape=(n,len(groups)))
    b=sp.diags(np.asarray(h.sum(1)).ravel()**-.5)@h@sp.diags(np.asarray(h.sum(0)).ravel()**-.5)
    sp.save_npz(path,b.tocsr())
    return m.core.sparse_tensor(b.tocsr())


def hyper_logits(enc,clf,b):
    x=enc.features["target"]
    with torch.no_grad():
        for i,conv in enumerate(enc.conv_layers):
            x=torch.sparse.mm(x,conv.weight) if x.is_sparse else x@conv.weight
            x=torch.sparse.mm(b,torch.sparse.mm(b.T,x))+conv.bias
            if i<len(enc.conv_layers)-1:
                x=enc.dropout_layers[i](F.relu(x))
        return clf(x).numpy()


for source_name,target_name in TASKS:
    dest=ROOT/(source_name+"_to_"+target_name)
    dest.mkdir(exist_ok=True)
    if (dest/"logits.npz").exists():
        continue
    s,t=prepare(source_name,True),prepare(target_name,False)
    assert s["x"].shape[1]==t["x"].shape[1] and len(s["full_counts"])==len(t["full_counts"])
    g={}
    for side,data in (("source",s),("target",t)):
        g.update({side+"_x":data["x"],side+"_y":data["y"] if side=="source" else torch.zeros(len(data["y"]),dtype=torch.long),side+"_edges":data["edges"],side+"_global_edges":data["global_edges"],side+"_global_norm":data["global_norm"]})
    rebuilt=dict(edges=s["global_edges"],norm=s["global_norm"])
    random.seed(0)
    np.random.seed(0)
    enc,clf=m.new_model(g,rebuilt,None)
    opt=torch.optim.Adam(list(enc.parameters())+list(clf.parameters()),lr=.01,weight_decay=.001)
    source=m.source_data(g,rebuilt)
    anchors=[m.sampling_anchor_nodes(source,200,v) for v in (False,True)]
    checkpoints=sorted(dest.glob("checkpoint_*.pt"))
    start=0
    history=[]
    if checkpoints:
        ck=torch.load(checkpoints[-1],weights_only=False)
        assert ck["code_hash"]==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        enc.load_state_dict(ck["encoder"])
        clf.load_state_dict(ck["classifier"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng"])
        start=ck["epoch"]
        history=ck["history"]
    started=time.time()
    for epoch in range(start+1,201):
        enc.train()
        clf.train()
        opt.zero_grad()
        ls,lt,gs,gt=m.encode_views(enc,clf,g,epoch,"baseline")
        loss=F.cross_entropy(clf(gs),s["y"])
        loss=loss+m.cross_branch_prototype_contrastive_loss(*anchors,ls,gs,s["y"],s["full_counts"],.5)
        loss=loss+m.cross_domain_contrastive_loss(*anchors,ls,gs,lt+gt,s["y"])
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        history.append(dict(epoch=epoch,loss=loss.item()))
        if epoch%25==0:
            print(dest.name,epoch,round(loss.item(),4),round(time.time()-started,1),flush=True)
        if epoch%50==0:
            path=dest/f"checkpoint_{epoch:04d}.pt"
            assert not path.exists()
            torch.save(dict(encoder=enc.state_dict(),classifier=clf.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),epoch=epoch,history=history,code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),path)
    enc.eval()
    clf.eval()
    with torch.no_grad():
        gt=enc(g["target_x"],g["target_edges"],"target",False,"cpu")
        global_logits=clf(gt).numpy()
    logits={"global_logits":global_logits,"target_y":t["y"].numpy(),"source_counts":torch.bincount(s["y"]).numpy()}
    for kind in ("top5","binary","random10"):
        logits[kind]=hyper_logits(enc,clf,operator(target_name,t,kind))
    np.savez_compressed(dest/"logits.npz",**logits)
    (dest/"protocol.json").write_text(json.dumps(dict(source=source_name,target=target_name,IF=10,seed=0,epochs=200,loss="public CE+CB+CD; temperatures retain full source counts",source_nodes=len(s["y"]),target_nodes=len(t["y"]),target_edges=t["edges"].shape[1]//2,features=s["x"].shape[1],classes=len(s["full_counts"]),alphas=[0,.1,.25],target_labels="final evaluation only",model_parameter_count=sum(p.numel() for model in (enc,clf) for p in model.parameters()),code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
    print("COMPLETE",dest.name,flush=True)
