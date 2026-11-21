"""IF10/20/50 paired short interventions. No target-label selection."""
from pathlib import Path
import sys, json, random, hashlib, gc, io
import numpy as np
import torch
import scipy.sparse as sp
from sklearn.preprocessing import normalize

R=Path(__file__).resolve().parent
E22=next(R.parent.glob("E22_*"))
sys.path.insert(0,str(E22))
import common as m
from utils import make_longtailed_data_remove
from GNN.ppmi_conv import PPMIConv
torch.set_num_threads(2)
torch.storage._load_from_bytes=lambda b:torch.load(io.BytesIO(b),map_location="cpu",weights_only=False)

def digest(t):
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()

def prepare(ifactor):
    dest=R/f"if{ifactor}"
    dest.mkdir(exist_ok=True)
    path=dest/"prepared.pt"
    if path.exists():
        return dest,torch.load(path,weights_only=False)
    g,idx,rebuilt,counts=m.load_data()
    if ifactor!=20:
        raw=torch.load(next(R.parent.glob("E18_*/runtime_singlethread/ImGDA/data/ACMv9/processed/data.pt")),weights_only=False)[0]
        random.seed(0);np.random.seed(0);torch.manual_seed(0)
        nc=torch.bincount(raw.y[raw.train_mask],minlength=5).tolist()
        _,mask,_,_,em=make_longtailed_data_remove(raw.edge_index,raw.y,nc,5,ifactor,raw.train_mask.clone())
        indices=mask.nonzero().flatten()
        remap=torch.full((len(raw.y),),-1,dtype=torch.long)
        remap[indices]=torch.arange(len(indices))
        edges=remap[raw.edge_index[:,em]]
        edges=edges[:,(edges>=0).all(0)]
        g.update(source_x=raw.x[indices],source_y=raw.y[indices],source_edges=edges)
        np.random.seed(0)
        ge,gv=PPMIConv(1,1).norm(edges,len(indices))
        rebuilt=dict(edges=ge,norm=gv,source_indices=indices)
        idx=indices.numpy()
    target_y=g.pop("target_y")
    x=normalize(sp.csr_matrix(g["source_x"].numpy()))
    neighbors=[]
    for lo in range(0,len(idx),128):
        scores=(x[lo:lo+128]@x.T).toarray()
        scores[np.arange(len(scores)),lo+np.arange(len(scores))]=-np.inf
        neighbors.extend(np.argsort(-scores,axis=1,kind="stable")[:,:6])
    pool=np.asarray(neighbors)
    if ifactor==20:
        old=np.load(next(R.parent.glob("E24_*/ranking.npz")))
        assert np.array_equal(pool,old["neighbors"]) and np.array_equal(idx,old["source_indices"])
    data=dict(g=g,idx=idx,rebuilt=rebuilt,counts=counts,target_y=target_y,pool=pool)
    torch.save(data,path)
    meta=dict(IF=ifactor,source_counts=torch.bincount(g["source_y"]).tolist(),source_edges=g["source_edges"].shape[1],source_indices_sha256=hashlib.sha256(idx.tobytes()).hexdigest(),isolated=int((torch.bincount(g["source_edges"].flatten(),minlength=len(idx))==0).sum()),ppmi="public norm, numpy seed0",target_y_used="evaluation only")
    (dest/"protocol.json").write_text(json.dumps(meta,indent=2))
    return dest,data

def model(data):
    shape=dict(data["g"],target_y=torch.zeros(len(data["g"]["target_x"]),dtype=torch.long))
    return m.new_model(shape,data["rebuilt"],None)

def warmup(dest,data,ifactor):
    path=dest/"warmup50.pt"
    if ifactor==20:
        return torch.load(E22/"results/baseline_source/checkpoint_epoch0050.pt",weights_only=False)
    if path.exists():return torch.load(path,weights_only=False)
    enc,clf=model(data)
    opt=torch.optim.Adam(list(enc.parameters())+list(clf.parameters()),lr=.01,weight_decay=.001)
    random.seed(0);np.random.seed(0)
    history=[]
    for epoch in range(1,51):
        enc.train();clf.train();opt.zero_grad()
        _,_,gs,_=m.encode_views(enc,clf,data["g"],epoch,"baseline")
        loss=torch.nn.functional.cross_entropy(clf(gs),data["g"]["source_y"])
        assert torch.isfinite(loss)
        loss.backward();opt.step()
        history.append(loss.item())
        if epoch%10==0:print("warmup",ifactor,epoch,loss.item(),flush=True)
    ck=dict(encoder=enc.state_dict(),classifier=clf.state_dict(),optimizer=opt.state_dict(),epoch=50,torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),history=history)
    torch.save(ck,path)
    return ck

def build(enc,data,method,epoch,dest,last):
    g=data["g"]; pool=data["pool"]; n=len(pool)
    enc.eval()
    with torch.no_grad():
        z=enc(g["source_x"],g["source_edges"],"source",False,"cpu")
        z=torch.nn.functional.normalize(z).numpy()
    scores=np.stack([np.einsum("ij,ij->i",z,z[c]) for c in pool.T],axis=1)
    order=np.argsort(-scores,axis=1,kind="stable")
    ranked=np.take_along_axis(pool,order,1)
    s=np.take_along_axis(scores,order,1)
    sizes=3+(s[:,2:5]-s[:,3:6]).argmax(1) if method=="adaptive" else np.full(n,5)
    members=[tuple(sorted(row[:k])) for row,k in zip(ranked,sizes)]
    original={tuple(sorted((int(a),int(b)))) for a,b in g["source_edges"].numpy().T if a!=b}
    groups=sorted(original|{tuple(sorted((i,*group))) for i,group in enumerate(members)})
    rows=[v for group in groups for v in group]
    cols=np.repeat(np.arange(len(groups)),list(map(len,groups)))
    h=sp.csr_matrix((np.ones(len(rows),dtype="float32"),(rows,cols)),shape=(n,len(groups)))
    b=sp.diags(np.asarray(h.sum(1)).ravel()**-.5)@h@sp.diags(np.asarray(h.sum(0)).ravel()**-.5)
    sy=g["source_y"].numpy()
    audit=[]
    for c in range(5):
        ids=np.flatnonzero(sy==c)
        audit.append(dict(epoch=epoch,c=c,centers=len(ids),mean_k=float(sizes[ids].mean()),k3=int(sum(sizes[ids]==3)),k4=int(sum(sizes[ids]==4)),k5=int(sum(sizes[ids]==5)),same_neighbors=float(np.mean([sum(sy[list(members[i])]==c) for i in ids])),changed=sum(members[i]!=last[i] for i in ids) if last else 0))
    np.savez_compressed(dest/f"{method}_groups{epoch}.npz",ranked=ranked,sizes=sizes)
    return m.core.sparse_tensor(b.tocsr()),members,audit

def run(ifactor):
    dest,data=prepare(ifactor)
    ck=warmup(dest,data,ifactor)
    source=m.source_data(data["g"],data["rebuilt"])
    anchors=[m.sampling_anchor_nodes(source,200,v) for v in (False,True)]
    for method in ("baseline","fixed","adaptive"):
        result=dest/(method+".npz")
        if result.exists():continue
        enc,clf=model(data);enc.load_state_dict(ck["encoder"]);clf.load_state_dict(ck["classifier"])
        opt=torch.optim.Adam(list(enc.parameters())+list(clf.parameters()),lr=.01,weight_decay=.001)
        # Loading anew avoids sharing mutable optimizer tensors between conditions.
        saved=warmup(dest,data,ifactor)
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(ck["torch_rng"]);np.random.set_state(ck["numpy_rng"]);random.setstate(ck["python_rng"])
        history=[];audit=[];last=None
        initial=m.parameter_hash(enc,clf)
        for epoch in range(51,56):
            if method!="baseline":
                enc.hyper,last,entries=build(enc,data,method,epoch,dest,last)
                audit.extend(entries)
            enc.train();clf.train();opt.zero_grad()
            ls,lt,gs,gt=m.encode_views(enc,clf,data["g"],epoch,method)
            loss=torch.nn.functional.cross_entropy(clf(gs),source.y)+m.cross_branch_prototype_contrastive_loss(*anchors,ls,gs,source.y,data["counts"],.5)
            assert torch.isfinite(loss)
            loss.backward();opt.step();history.append(loss.item())
        enc.eval();clf.eval()
        with torch.no_grad():
            prob=clf(enc(data["g"]["target_x"],data["g"]["target_edges"],"target",False,"cpu")).softmax(-1).numpy()
        np.savez_compressed(result,p=prob,losses=history,source_indices=data["idx"])
        (dest/(method+"_audit.json")).write_text(json.dumps(dict(initial=initial,groups=audit),indent=2))
        print("DONE",ifactor,method,flush=True)
        del enc,clf,opt;saved=None;gc.collect()

if __name__=="__main__":
    for ifactor in (20,10,50):run(ifactor)
