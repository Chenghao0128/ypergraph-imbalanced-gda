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
