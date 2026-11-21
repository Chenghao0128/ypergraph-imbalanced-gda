"""Learn source hyperedge membership with a source degree-shift query split."""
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
PREVIOUS = next(ROOT.parent.glob("E22_*"))
sys.path.insert(0, str(PREVIOUS))
import common as m

torch.set_num_threads(2)
graphs, source_indices, rebuilt, _ = m.load_data()
target_labels = graphs.pop("target_y")
y = graphs["source_y"]
n = len(y)
degree = torch.bincount(graphs["source_edges"].flatten(), minlength=n)
query = torch.zeros(n, dtype=torch.bool)
for c in range(5):
    ids = (y == c).nonzero().flatten()
    ids = ids[torch.argsort(degree[ids], stable=True)]
    query[ids[:max(1, len(ids) // 5)]] = True
support = ~query
assert all((y[support] == c).any() and (y[query] == c).any() for c in range(5))
np.savez_compressed(ROOT / "source_split.npz", support=support.numpy(), query=query.numpy(), source_indices=source_indices)


def new_model(hyper=None):
    shape_graphs = dict(graphs, target_y=torch.zeros(len(graphs["target_x"]), dtype=torch.long))
    return m.new_model(shape_graphs, rebuilt, hyper)


def optimizer_for(enc, clf):
    return torch.optim.Adam(list(enc.parameters()) + list(clf.parameters()), lr=.01, weight_decay=.001)


checkpoint_path = ROOT.parent / "E27_留出风险学习构群" / "support_warmup50.pt"
assert checkpoint_path.exists(), "E27 common support-only checkpoint required"
if not checkpoint_path.exists():
    random.seed(0)
    np.random.seed(0)
    enc, clf = new_model()
    opt = optimizer_for(enc, clf)
    history = []
    for epoch in range(1, 51):
        enc.train()
        clf.train()
        opt.zero_grad()
        _, _, source_global, _ = m.encode_views(enc, clf, graphs, epoch, "baseline")
        loss = F.cross_entropy(clf(source_global)[support], y[support])
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        history.append(loss.item())
        if epoch % 10 == 0:
            print("support warmup", epoch, loss.item(), flush=True)
    torch.save(dict(encoder=enc.state_dict(), classifier=clf.state_dict(), optimizer=opt.state_dict(), torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(), python_rng=random.getstate(), history=history), checkpoint_path)

enc, clf = new_model()
checkpoint = torch.load(checkpoint_path, weights_only=False)
enc.load_state_dict(checkpoint["encoder"])
enc.eval()
with torch.no_grad():
    z = F.normalize(enc(graphs["source_x"], graphs["source_edges"], "source", False, "cpu"), dim=1).detach()
raw = normalize(sp.csr_matrix(graphs["source_x"].numpy()))
pool = []
for lo in range(0, n, 128):
    similarities = (raw[lo:lo + 128] @ raw.T).toarray()
    similarities[np.arange(len(similarities)), lo + np.arange(len(similarities))] = -np.inf
    pool.extend(np.argsort(-similarities, axis=1, kind="stable")[:, :10])
pool = torch.tensor(np.asarray(pool), dtype=torch.long)
neighbors = z[pool]
cosine = (z[:, None] * neighbors).sum(-1)
coherence = ((neighbors * neighbors.sum(1, keepdim=True)).sum(-1) - (neighbors * neighbors).sum(-1)) / 9
prototypes = F.normalize(torch.stack([z[support & (y == c)].mean(0) for c in range(5)]), dim=1)
probabilities = F.normalize((5 * z @ prototypes.T).softmax(-1), dim=1)
semantic = (probabilities[:, None] * probabilities[pool]).sum(-1)
features = torch.stack([cosine, coherence, semantic], dim=-1)
features = ((features - features.mean((0, 1))) / features.std((0, 1)).clamp_min(1e-6)).detach()
np.savez_compressed(ROOT / "candidates.npz", pool=pool.numpy(), features=features.numpy())

# A low-dimensional, frozen proxy limits the cost of differentiating construction.
generator = torch.Generator().manual_seed(731)
projection = torch.linalg.qr(torch.randn(z.shape[1], 32, generator=generator)).Q
proxy_z = F.normalize(z @ projection, dim=1).detach()
original = sorted({tuple(sorted((int(a), int(b)))) for a, b in graphs["source_edges"].T if a != b})
original_nodes = torch.tensor([node for edge in original for node in edge])
original_groups = torch.arange(len(original)).repeat_interleave(2)
generated_nodes = torch.cat([torch.arange(n)[:, None], pool], dim=1).reshape(-1)
generated_groups = torch.arange(n).repeat_interleave(11) + len(original)
incidence_nodes = torch.cat([original_nodes, generated_nodes])
incidence_groups = torch.cat([original_groups, generated_groups])
group_count = len(original) + n


def proxy_embedding(weights, bias):
    scores = features @ weights
    # Solve a per-center threshold with fixed mass five.
    # Its implicit derivative keeps the gradient inside the fixed-mass constraint.
    with torch.no_grad():
        low = scores.min(1, keepdim=True).values - 30
        high = scores.max(1, keepdim=True).values + 30
        for _ in range(35):
            middle = (low + high) / 2
            above = torch.sigmoid(scores - middle).sum(1, keepdim=True) > 5
            low = torch.where(above, middle, low)
            high = torch.where(above, high, middle)
        threshold = (low + high) / 2
    initial = torch.sigmoid(scores - threshold)
    denominator = (initial * (1 - initial)).sum(1, keepdim=True).detach().clamp_min(1e-6)
    threshold = threshold + (initial.sum(1, keepdim=True) - 5) / denominator
    membership = torch.sigmoid(scores - threshold)
    assert torch.allclose(membership.sum(1), torch.full((n,), 5.), atol=2e-5)
    generated = torch.cat([torch.ones(n, 1), membership], dim=1).reshape(-1)
    values = torch.cat([torch.ones(len(original_nodes)), generated])
    dv = torch.zeros(n).index_add(0, incidence_nodes, values).clamp_min(1e-6)
    de = torch.zeros(group_count).index_add(0, incidence_groups, values).clamp_min(1e-6)
    normalized = values / torch.sqrt(dv[incidence_nodes] * de[incidence_groups])
    edge_z = torch.zeros(group_count, 32).index_add(0, incidence_groups, normalized[:, None] * proxy_z[incidence_nodes])
    propagated = torch.zeros(n, 32).index_add(0, incidence_nodes, normalized[:, None] * edge_z[incidence_groups])
    return .75 * proxy_z + .25 * propagated, membership


def balanced_loss(logits, labels):
    return torch.stack([F.cross_entropy(logits[labels == c], labels[labels == c]) for c in range(5)]).mean()


# This classifier sees support labels only. Query labels enter only the outer loss.
head = torch.zeros(32, 5, requires_grad=True)
head_opt = torch.optim.SGD([head], lr=1)
for _ in range(100):
    head_opt.zero_grad()
    loss = F.cross_entropy(proxy_z[support] @ head, y[support])
    loss.backward()
    head_opt.step()
base_head = head.detach()
np.savez_compressed(ROOT / "proxy_data.npz", z=proxy_z.numpy(), base_head=base_head.numpy())
selectors = {}
for objective in ("uniform", "balanced"):
    path = ROOT / ("selector_" + objective + ".json")
    if path.exists():
        selectors[objective] = json.loads(path.read_text())
        continue
    weights = torch.nn.Parameter(torch.tensor([1., 0., 0.]))
    bias = torch.nn.Parameter(torch.tensor(0.))
    opt = torch.optim.Adam([weights], lr=.05)
    trace = []
    for step in range(60):
        opt.zero_grad()
        embedding, membership = proxy_embedding(weights, bias)
        inner_head = base_head.clone().requires_grad_()
        inner_loss = F.cross_entropy(embedding[support] @ inner_head, y[support])
        gradient = torch.autograd.grad(inner_loss, inner_head, create_graph=True)[0]
        updated_head = inner_head - gradient
        query_logits = embedding[query] @ updated_head
        query_loss = balanced_loss(query_logits, y[query]) if objective == "balanced" else F.cross_entropy(query_logits, y[query])
        budget_loss = ((membership.sum(1) - 5) ** 2).mean()
        loss = query_loss
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        trace.append(dict(step=step, query_loss=query_loss.item(), budget_loss=budget_loss.item(), weights=weights.detach().tolist(), bias=bias.item()))
    selectors[objective] = dict(weights=weights.detach().tolist(), bias=bias.item(), trace=trace)
    path.write_text(json.dumps(selectors[objective], indent=2))
    print("selector", objective, selectors[objective]["weights"], bias.item(), flush=True)


def construct(method):
    if method == "baseline":
        return None, None, None
    if method == "fixed":
        scores = cosine
        sizes = torch.full((n,), 5)
    elif method == "random":
        scores = torch.rand(n, 10, generator=torch.Generator().manual_seed(819))
        sizes = torch.full((n,), 5)
    else:
        selector = selectors["balanced" if method == "balanced" else "uniform"]
        scores = features @ torch.tensor(selector["weights"]) + selector["bias"]
        sizes = torch.full((n,), 5)
    ranked = pool.gather(1, torch.argsort(scores, descending=True, stable=True))
    groups = sorted(set(original) | {tuple(sorted((i, *ranked[i, :int(sizes[i])].tolist()))) for i in range(n)})
    rows = [node for group in groups for node in group]
    cols = np.repeat(np.arange(len(groups)), list(map(len, groups)))
    h = sp.csr_matrix((np.ones(len(rows), dtype="float32"), (rows, cols)), shape=(n, len(groups)))
    b = sp.diags(np.asarray(h.sum(1)).ravel() ** -.5) @ h @ sp.diags(np.asarray(h.sum(0)).ravel() ** -.5)
    sp.save_npz(ROOT / (method + "_B.npz"), b.tocsr())
    np.savez_compressed(ROOT / (method + "_groups.npz"), ranked=ranked.numpy(), sizes=sizes.numpy())
    return m.core.sparse_tensor(b.tocsr()), ranked, sizes


# Once the rule is fixed, every condition uses all source labels in the final fit.
# Query labels remain unavailable during the backbone warmup and proxy inner fit.
source = m.source_data(graphs, rebuilt)
anchors = [m.sampling_anchor_nodes(source, 200, view) for view in (False, True)]
source_counts = torch.bincount(y)
for method in ("baseline", "fixed", "uniform", "balanced", "random"):
    output = ROOT / (method + ".npz")
    if output.exists():
        continue
    hyper, _, _ = construct(method)
    enc, clf = new_model(hyper)
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    enc.load_state_dict(checkpoint["encoder"])
    clf.load_state_dict(checkpoint["classifier"])
    opt = optimizer_for(enc, clf)
    opt.load_state_dict(checkpoint["optimizer"])
    torch.set_rng_state(checkpoint["torch_rng"])
    np.random.set_state(checkpoint["numpy_rng"])
    random.setstate(checkpoint["python_rng"])
    initial = m.parameter_hash(enc, clf)
    losses = []
    for epoch in range(51, 56):
        enc.train()
        clf.train()
        opt.zero_grad()
        ls, _, gs, _ = m.encode_views(enc, clf, graphs, epoch, method)
        loss = F.cross_entropy(clf(gs), y) + m.cross_branch_prototype_contrastive_loss(*anchors, ls, gs, y, source_counts, .5)
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    enc.eval()
    clf.eval()
    with torch.no_grad():
        probability = clf(enc(graphs["target_x"], graphs["target_edges"], "target", False, "cpu")).softmax(-1).numpy()
    np.savez_compressed(output, p=probability, losses=losses, source_indices=source_indices)
    (ROOT / (method + "_audit.json")).write_text(json.dumps(dict(initial=initial, support_count=int(support.sum()), query_count=int(query.sum())), indent=2))
    print("DONE", method, flush=True)

(ROOT / "protocol.json").write_text(json.dumps(dict(seed=0,IF=20,warmup=50,intervention=5,meta_steps=60,features=["embedding cosine", "candidate coherence", "support prototype agreement"],split="lowest-degree 20 percent within each source class is outer query",final_fit="all source labels equally available to all five conditions",proxy="frozen 32D embedding, soft incidence, one linear-head inner update",hardening="rank ten candidates and select exactly five; differentiable mass is fixed at five; no budget penalty",run_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=2))
