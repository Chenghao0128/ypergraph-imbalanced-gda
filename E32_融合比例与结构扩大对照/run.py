"""Full alpha sensitivity with topology controls, two fixed model states."""
from pathlib import Path
import hashlib
import json
import random
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.preprocessing import normalize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
E30 = next(ROOT.parent.glob("E30_*"))
sys.path.insert(0, str(E30))
import helpers as h

ROOT.mkdir(exist_ok=True)
n = len(h.graphs["target_x"])
original = {tuple(sorted((int(a), int(b)))) for a, b in h.graphs["target_edges"].T if a != b}
raw = normalize(sp.csr_matrix(h.graphs["target_x"].numpy()))
pool = []
for lo in range(0, n, 128):
    score = (raw[lo:lo+128] @ raw.T).toarray()
    score[np.arange(len(score)), lo+np.arange(len(score))] = -np.inf
    pool.extend(np.argsort(-score, axis=1, kind="stable")[:, :10])
pool = np.asarray(pool)
assert np.array_equal(pool[:, :5], np.load(E30 / "target_groups.npz")["neighbors"])
randomizer = np.random.default_rng(819)
chosen = np.argsort(randomizer.random((n, 10)), axis=1)[:, :5]
random_members = np.take_along_axis(pool, chosen, axis=1)
np.savez_compressed(ROOT / "members.npz", pool=pool, random_members=random_members)


def incidence(groups):
    groups = set(groups)
    covered = {v for group in groups for v in group}
    groups.update((i,) for i in range(n) if i not in covered)
    groups = sorted(groups)
    rows = [v for group in groups for v in group]
    cols = np.repeat(np.arange(len(groups)), list(map(len, groups)))
    matrix = sp.csr_matrix((np.ones(len(rows), dtype="float32"), (rows, cols)), shape=(n, len(groups)))
    b = sp.diags(np.asarray(matrix.sum(1)).ravel() ** -.5) @ matrix @ sp.diags(np.asarray(matrix.sum(0)).ravel() ** -.5)
    return b.tocsr(), dict(groups=len(groups), singletons=sum(len(g)==1 for g in groups), incidences=len(rows))


operators = {"top5": h.hypergraphs["target"]}
construction = {}
for name, groups in (("binary", original), ("random10", original | {tuple(sorted((i, *row))) for i, row in enumerate(random_members)})):
    b, construction[name] = incidence(groups)
    sp.save_npz(ROOT / (name + "_B.npz"), b)
    operators[name] = h.m.core.sparse_tensor(b)


def export_logits(enc, clf, epoch):
    enc.eval()
    clf.eval()
    result = {}
    with torch.no_grad():
        gt = enc(h.graphs["target_x"], h.graphs["target_edges"], "target", False, "cpu")
        result["global_logits"] = clf(gt).numpy()
        for name, b in operators.items():
            h.hypergraphs["target"] = b
            result[name] = clf(h.hyper_view(enc, "target", epoch)).numpy()
    np.savez_compressed(ROOT / f"logits_{epoch}.npz", **result)
    return result


saved = ROOT / "logits_205.npz"
if not saved.exists():
    enc, clf, ck = h.make_model()
    export_logits(enc, clf, 200)
    opt = torch.optim.Adam(list(enc.parameters())+list(clf.parameters()), lr=.01, weight_decay=.001)
    opt.load_state_dict(ck["optimizer"])
    torch.set_rng_state(ck["torch_rng"])
    np.random.set_state(ck["numpy_rng"])
    random.setstate(ck["python_rng"])
    for epoch in range(201, 206):
        enc.train()
        clf.train()
        opt.zero_grad()
        ls, lt, gs, gt = h.m.encode_views(enc, clf, h.graphs, epoch, "baseline")
        sy = h.graphs["source_y"]
        loss = F.cross_entropy(clf(gs), sy)
        loss = loss+h.m.cross_branch_prototype_contrastive_loss(*h.anchors,ls,gs,sy,h.full_counts,.5)
        loss = loss+h.m.cross_domain_contrastive_loss(*h.anchors,ls,gs,lt+gt,sy)
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
    expected = json.loads((E30 / "alpha_0_audit.json").read_text())["final"]
    assert h.m.parameter_hash(enc,clf) == expected
    export_logits(enc, clf, 205)
    print("Both fixed model states exported", flush=True)

y = h.target_y.numpy()
source_counts = np.bincount(h.graphs["source_y"].numpy())
tail = source_counts < source_counts.mean()
np.savez_compressed(ROOT / "labels.npz", target=y, source_counts=source_counts)
rows, classes = [], []
direct_checks = []
for epoch in (200,205):
    logits = np.load(ROOT / f"logits_{epoch}.npz")
    for method in ("top5", "binary", "random10"):
        for index in range(101):
            alpha = index/100
            scores = (1-alpha)*logits["global_logits"].astype("float64")+alpha*logits[method].astype("float64")
            scores -= scores.max(1,keepdims=True)
            prob = np.exp(scores)
            prob /= prob.sum(1,keepdims=True)
            assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1)
            pred = prob.argmax(1)
            cm = np.bincount(y*5+pred,minlength=25).reshape(5,5)
            tp = cm.diagonal()
            recall = tp/cm.sum(1)
            precision = np.divide(tp,cm.sum(0),out=np.zeros(5),where=cm.sum(0)>0)
            f1 = 2*tp/(cm.sum(0)+cm.sum(1))
            rows.append(dict(epoch=epoch,method=method,alpha=alpha,accuracy=tp.sum()/len(y),macro=f1.mean(),tail=recall[tail].mean(),worst=recall.min()))
            for c in range(5):
                classes.append(dict(epoch=epoch,method=method,alpha=alpha,c=c,precision=precision[c],recall=recall[c],f1=f1[c],support=cm.sum(1)[c],predicted=cm.sum(0)[c]))
            if method=="top5" and index in (0,10,25,50,100):
                reference = np.load(E30 / f"fixed_alpha_{alpha:g}.npz")["p"] if epoch==205 else np.load(E30 / f"alpha_{alpha:g}.npz")["before"]
                error = float(np.abs(prob-reference).max())
                assert error < 3e-6 and np.array_equal(pred, reference.argmax(1))
                direct_checks.append(dict(epoch=epoch,alpha=alpha,max_error=error))
df, pc = pd.DataFrame(rows), pd.DataFrame(classes)
df.to_csv(ROOT / "metrics.csv",index=False)
pc.to_csv(ROOT / "classes.csv",index=False)
fig, axes = plt.subplots(2,2,figsize=(14,10),layout="constrained")
for j,epoch in enumerate((200,205)):
    for i,key in enumerate(("macro","tail")):
        for method in ("top5","binary","random10"):
            part=df[(df.epoch==epoch)&(df.method==method)]
            axes[i,j].plot(part.alpha,part[key]*100,label=method)
        baseline=df[(df.epoch==epoch)&(df.alpha==0)].iloc[0][key]*100
        axes[i,j].axhline(baseline,color="gray",linestyle="--",label="no hyper")
        axes[i,j].set_title(f"Epoch {epoch} {key} (%)")
        axes[i,j].set_xlabel("Hypergraph weight")
        axes[i,j].legend()
fig.savefig(ROOT/"comparison.png",dpi=150)
plt.close(fig)
fig,axes=plt.subplots(2,3,figsize=(16,9),layout="constrained")
for j,method in enumerate(("top5","binary","random10")):
    for c in range(5):
        part=pc[(pc.epoch==205)&(pc.method==method)&(pc.c==c)]
        axes[0,j].plot(part.alpha,part.recall,label=str(c))
        axes[1,j].plot(part.alpha,part.predicted,label=str(c))
    axes[0,j].set_title(method+" recall")
    axes[1,j].set_title(method+" predictions")
    for ax in axes[:,j]:
        ax.legend()
        ax.set_xlabel("Hypergraph weight")
fig.savefig(ROOT/"classes.png",dpi=150)
plt.close(fig)
summaries=[]
for epoch in (200,205):
    baseline=df[(df.epoch==epoch)&(df.alpha==0)].iloc[0]
    for method in ("top5","binary","random10"):
        part=df[(df.epoch==epoch)&(df.method==method)]
        best=part.loc[part.macro.idxmax()]
        positive=part[(part.alpha>0)&(part.macro>baseline["macro"])]
        summaries.append(dict(epoch=epoch,method=method,baseline_macro=baseline["macro"],observed_peak_alpha=best.alpha,observed_peak_macro=best.macro,peak_delta_pp=100*(best.macro-baseline["macro"]),positive_count=len(positive),positive_min=None if positive.empty else positive.alpha.min(),positive_max=None if positive.empty else positive.alpha.max()))
pd.DataFrame(summaries).to_csv(ROOT/"descriptive_summary.csv",index=False)
(ROOT/"verification.json").write_text(json.dumps(dict(paths=606,seed=0,IF=20,checkpoint205_matches_E30=True,linear_classifier_mixture=True,direct_prediction_checks=direct_checks,construction=construction,run_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),purpose="posthoc sensitivity and mechanism controls; not selecting weights or epochs"),indent=2))
print(pd.DataFrame(summaries).to_string(index=False))
