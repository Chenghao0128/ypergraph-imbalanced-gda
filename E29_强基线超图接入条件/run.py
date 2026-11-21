"""Strong-model, paired source/target hypergraph intervention; IF20 seed0."""
from pathlib import Path
import hashlib
import json
import random
import sys

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent
E22 = next(ROOT.parent.glob("E22_*"))
sys.path.insert(0, str(E22))
import common as m

torch.set_num_threads(2)
graphs, indices, rebuilt, full_counts = m.load_data()
target_y = graphs.pop("target_y")
checkpoint_path = E22 / "results/baseline_full/checkpoint_epoch0200.pt"
source = m.source_data(graphs, rebuilt)
anchors = [m.sampling_anchor_nodes(source, 200, view) for view in (False, True)]


def construct(side):
    path = ROOT / (side + "_B.npz")
    if path.exists():
        return m.core.sparse_tensor(sp.load_npz(path))
    raw = normalize(sp.csr_matrix(graphs[side + "_x"].numpy()))
    n = raw.shape[0]
    neighbors = []
    for lo in range(0, n, 128):
        score = (raw[lo:lo + 128] @ raw.T).toarray()
        score[np.arange(len(score)), lo + np.arange(len(score))] = -np.inf
        neighbors.extend(np.argsort(-score, axis=1, kind="stable")[:, :5])
    neighbors = np.asarray(neighbors)
    original = {tuple(sorted((int(a), int(b)))) for a, b in graphs[side + "_edges"].T if a != b}
    groups = sorted(original | {tuple(sorted((i, *row))) for i, row in enumerate(neighbors)})
    rows = [node for group in groups for node in group]
    columns = np.repeat(np.arange(len(groups)), list(map(len, groups)))
    h = sp.csr_matrix((np.ones(len(rows), dtype="float32"), (rows, columns)), shape=(n, len(groups)))
    b = sp.diags(np.asarray(h.sum(1)).ravel() ** -.5) @ h @ sp.diags(np.asarray(h.sum(0)).ravel() ** -.5)
    sp.save_npz(path, b.tocsr())
    np.savez_compressed(ROOT / (side + "_groups.npz"), neighbors=neighbors)
    return m.core.sparse_tensor(b.tocsr())


hypergraphs = {side: construct(side) for side in ("source", "target")}


def make_model():
    shape_graphs = dict(graphs, target_y=torch.zeros(len(graphs["target_x"]), dtype=torch.long))
    enc, clf = m.new_model(shape_graphs, rebuilt, hypergraphs["source"])
    ck = torch.load(checkpoint_path, weights_only=False)
    enc.load_state_dict(ck["encoder"])
    clf.load_state_dict(ck["classifier"])
    return enc, clf, ck


def hyper_view(enc, side, epoch):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed((1_000_000 if side == "source" else 2_000_000) + epoch)
        x = enc.features[side]
        b = hypergraphs[side]
        for i, conv in enumerate(enc.conv_layers):
            x = torch.sparse.mm(x, conv.weight) if x.is_sparse else x @ conv.weight
            x = torch.sparse.mm(b, torch.sparse.mm(b.T, x)) + conv.bias
            if side == "source":
                x = enc.compensation_layers[i](x)
            if i < len(enc.conv_layers) - 1:
                x = enc.dropout_layers[i](F.relu(x))
        return x


def target_probability(enc, clf, placement):
    enc.eval()
    clf.eval()
    with torch.no_grad():
        gt = enc(graphs["target_x"], graphs["target_edges"], "target", False, "cpu")
        if placement in ("target", "both"):
            gt = .75 * gt + .25 * hyper_view(enc, "target", 205)
        return clf(gt).softmax(-1).numpy()


# Verify the generic hypergraph path against the existing source implementation.
enc, clf, _ = make_model()
enc.eval()
with torch.no_grad():
    expected = enc.isolated_hyper(graphs, 200)
    actual = hyper_view(enc, "source", 200)
    assert torch.equal(expected, actual)
old = np.load(E22 / "results/baseline_full/predictions.npz")["target_probabilities"]
assert np.array_equal(target_probability(enc, clf, "none"), old)

for recipe in ("CE_CB", "full"):
    for placement in ("none", "source", "target", "both"):
        name = placement + "_" + recipe
        path = ROOT / (name + ".npz")
        if path.exists():
            continue
        enc, clf, ck = make_model()
        opt = torch.optim.Adam(list(enc.parameters()) + list(clf.parameters()), lr=.01, weight_decay=.001)
        opt.load_state_dict(ck["optimizer"])
        initial = m.parameter_hash(enc, clf)
        before = target_probability(enc, clf, placement)
        torch.set_rng_state(ck["torch_rng"])
        np.random.set_state(ck["numpy_rng"])
        random.setstate(ck["python_rng"])
        history = []
        for epoch in range(201, 206):
            enc.train()
            clf.train()
            opt.zero_grad()
            ls, lt, gs, gt = m.encode_views(enc, clf, graphs, epoch, "baseline")
            if placement in ("source", "both"):
                gs = .75 * gs + .25 * hyper_view(enc, "source", epoch)
            if placement in ("target", "both"):
                gt = .75 * gt + .25 * hyper_view(enc, "target", epoch)
            ce = F.cross_entropy(clf(gs), graphs["source_y"])
            cb = m.cross_branch_prototype_contrastive_loss(*anchors, ls, gs, graphs["source_y"], full_counts, .5)
            cd = m.cross_domain_contrastive_loss(*anchors, ls, gs, lt + gt, graphs["source_y"]) if recipe == "full" else torch.tensor(0.)
            loss = ce + cb + cd
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
            history.append(dict(epoch=epoch, CE=ce.item(), CB=cb.item(), CD=cd.item()))
        after = target_probability(enc, clf, placement)
        np.savez_compressed(path, before=before, p=after, source_indices=indices)
        (ROOT / (name + "_audit.json")).write_text(json.dumps(dict(initial=initial, final=m.parameter_hash(enc, clf), history=history), indent=2))
        print("DONE", name, flush=True)

(ROOT / "protocol.json").write_text(json.dumps(dict(seed=0,IF=20,checkpoint=str(checkpoint_path),checkpoint_sha256=hashlib.file_digest(checkpoint_path.open("rb"),"sha256").hexdigest(),epochs=[201,205],eta=.25,construction="input cosine Top5, same rule in each domain, no labels",losses=["CE+CB", "CE+CB+CD"],target_prediction="global plus hyper only when target placement enabled",source_hyper_exact=True,E22_initial_prediction_exact=True,run_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
