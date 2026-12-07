"""E47D-v2: unified E33 base backbones (Stage 0) + frozen top5_edge cross-data validation (Stage 1/2)."""
from pathlib import Path
import argparse, datetime, hashlib, importlib.util, json, random, sys, time
import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
E18 = next(REPO.glob('E18_*')); E21 = next(REPO.glob('E21_*')); E33 = next(REPO.glob('E33_*'))
E34 = next(REPO.glob('E34_*')); E35 = next(REPO.glob('E35_*')); E40 = next(REPO.glob('E40_*'))
E45 = next(REPO.glob('E45_*')); E47B = next(REPO.glob('E47B_*')); OLD = REPO / '跨图类型验证'
sys.path.insert(0, str(next(REPO.glob('E22_*'))))
sys.path.insert(0, str(E33))
import common as m
from utils import make_longtailed_data_remove
from nonnegative_ppmi import NonnegativePPMI

TASKS = ['acm_to_citation_if20', 'airport_europe_to_airport_usa', 'webkb_cornell_to_webkb_texas', 'twitch_es_to_twitch_de']
SEEDS = [0, 1, 2]
EPOCHS_BASE = 200
EPOCHS_STAGE1 = 50
VARIANTS = ['baseline', 'binary_edge', 'random5_edge', 'top5_linear', 'top5_node', 'top5_edge']

def now(): return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def th(x): return hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p, data):
    p = Path(p); assert not p.exists(), str(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
def seed_all(seed): random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def modules():
    spec = importlib.util.spec_from_file_location('e40run', E40 / 'run.py')
    e40 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e40)
    torch.set_num_threads(4)
    return e40, e40.rp, e40.rp.base.m

def e47b():
    spec = importlib.util.spec_from_file_location('e47brun', E47B / 'run.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

# ---------------------------------------------------------------- data preparation
def _csr(x):
    if x.is_sparse:
        x = x.coalesce()
        return sp.csr_matrix((x.values().numpy(), x.indices().numpy()), shape=tuple(x.shape))
    return sp.csr_matrix(x.numpy())

def build_acm():
    g = torch.load(E18 / 'initial_author_results_v3' / 'ImGDA_ACMv9_to_Citationv1_if20_seed0_graphs.pt', weights_only=False)
    inp = np.load(E18 / 'initial_author_results_v3' / 'ImGDA_ACMv9_to_Citationv1_if20_seed0_inputs.npz')
    acm_y = np.load(REPO / '多数据集验证' / 'prepared' / 'acm_y.npy')
    s = dict(x=m.core.sparse_tensor(_csr(g['source_x'])), y=g['source_y'].long(), edges=g['source_edges'].long(),
             global_edges=g['source_global_edges'].long(), global_norm=g['source_global_norm'].float(),
             indices=torch.from_numpy(inp['source_indices'].astype('int64')),
             full_counts=torch.from_numpy(np.bincount(acm_y).astype('int64')))
    t = dict(x=m.core.sparse_tensor(_csr(g['target_x'])), y=g['target_y'].long(), edges=g['target_edges'].long(),
             global_edges=g['target_global_edges'].long(), global_norm=g['target_global_norm'].float(),
             indices=torch.arange(g['target_x'].shape[0], dtype=torch.long),
             full_counts=torch.bincount(g['target_y'].long()))
    return s, t

def build_webkb(name, imbalance):
    x = sp.load_npz(OLD / 'prepared' / (name + '_x.npz'))
    adjacency = sp.load_npz(OLD / 'prepared' / (name + '_a.npz'))
    labels = np.load(OLD / 'prepared_aligned' / (name + '_y.npy')).astype('int64')
    row, col = adjacency.nonzero()
    edges = torch.tensor(np.stack([row, col]), dtype=torch.long)
    y = torch.from_numpy(labels)
    full_counts = torch.bincount(y)
    indices = torch.arange(len(y))
    if imbalance:
        random.seed(0); np.random.seed(0); torch.manual_seed(0)
        _, mask, _, _, edge_mask = make_longtailed_data_remove(edges, y, full_counts.tolist(), len(full_counts), 10,
                                                               torch.ones(len(y), dtype=torch.bool))
        indices = mask.nonzero().flatten()
        mapping = torch.full((len(y),), -1, dtype=torch.long)
        mapping[indices] = torch.arange(len(indices))
        edges = mapping[edges[:, edge_mask]]
        assert (edges >= 0).all()
        x = x[indices.numpy()]; y = y[indices]
    np.random.seed(0)
    ge, gv = NonnegativePPMI(1, 1).norm(edges, len(y))
    assert torch.isfinite(gv).all()
    return dict(x=m.core.sparse_tensor(x.tocsr()), y=y, edges=edges, global_edges=ge, global_norm=gv,
                indices=indices, full_counts=full_counts)

def load_e33(name, imbalance):
    tag = name + ('_if10' if imbalance else '_full')
    return torch.load(E33 / 'prepared' / (tag + '.pt'), weights_only=False)

def prepare_data():
    MODELS = {
        'acm_to_citation_if20': ('acm', 'citation'),
        'airport_europe_to_airport_usa': ('airport_europe', 'airport_usa'),
        'webkb_cornell_to_webkb_texas': ('webkb_cornell', 'webkb_texas'),
        'twitch_es_to_twitch_de': ('twitch_es', 'twitch_de'),
    }
    for task in TASKS:
        d = ROOT / 'prepared_data' / task
        if (d / 'meta.json').exists():
            print('SKIP_PREPARE', task, flush=True); continue
        sn, tn = MODELS[task]
        if task.startswith('acm'):
            s, t = build_acm()
        elif task.startswith('webkb'):
            s, t = build_webkb(sn, True), build_webkb(tn, False)
        else:
            s, t = load_e33(sn, True), load_e33(tn, False)
        assert s['x'].shape[1] == t['x'].shape[1], (task, s['x'].shape, t['x'].shape)
        d.mkdir(parents=True, exist_ok=True)
        torch.save(dict(source=s, target=t), d / 'unit.pt')
        meta = dict(task=task, source=sn, target=tn, created_at=now(), target_labels_read=False,
                    source_nodes=len(s['y']), target_nodes=len(t['y']), features=int(s['x'].shape[1]),
                    source_counts=torch.bincount(s['y']).tolist(), source_full_counts=s['full_counts'].tolist(),
                    target_counts=torch.bincount(t['y']).tolist(),
                    source_indices_sha256=th(s['indices']),
                    source_x_sha256=sha_bytes(s['x']), target_x_sha256=sha_bytes(t['x']),
                    source_edges_sha256=sha_bytes_ints(s['edges']), target_edges_sha256=sha_bytes_ints(t['edges']))
        write(d / 'meta.json', meta)
        print('PREPARED_DATA', task, meta['source_nodes'], meta['target_nodes'], flush=True)

def sha_bytes(sparse):  # sparse tensor values+indices+shape
    x = sparse.coalesce()
    h = hashlib.sha256()
    h.update(x.values().numpy().tobytes())
    h.update(np.ascontiguousarray(x.indices().numpy()).tobytes())
    h.update(np.asarray(x.shape, dtype='int64').tobytes())
    return h.hexdigest()
def sha_bytes_ints(t): return hashlib.sha256(t.numpy().tobytes()).hexdigest()

# ---------------------------------------------------------------- stage 0 base
def load_unit(task):
    return torch.load(ROOT / 'prepared_data' / task / 'unit.pt', weights_only=False)

def graph_of(s, t):
    g = {}
    for side, d in [('source', s), ('target', t)]:
        g.update({side + '_' + k: d[k] for k in ['x', 'edges', 'global_edges', 'global_norm']})
        g[side + '_y'] = s['y'] if side == 'source' else torch.zeros(t['x'].shape[0], dtype=torch.long)
    return g, dict(edges=s['global_edges'], norm=s['global_norm'])

def cp_path(task, seed):
    # reuse existing E33-protocol bases where verified
    if task == 'airport_europe_to_airport_usa': return E45 / task / f'base_seed{seed}' / 'checkpoint_0200.pt'
    if task == 'twitch_es_to_twitch_de':
        return (E34 / task / 'reduced' / 'checkpoint_0200.pt') if seed == 0 else (E35 / task / f'reduced_seed{seed}' / 'checkpoint_0200.pt')
    return ROOT / 'stage0' / task / f'seed{seed}' / 'checkpoint_0200.pt'

def train_base(task, seed, e40, rp):
    out = ROOT / 'stage0' / task / f'seed{seed}'; out.mkdir(parents=True, exist_ok=True)
    final = out / 'checkpoint_0200.pt'
    if final.exists(): print('SKIP_BASE', task, seed, flush=True); return
    unit = load_unit(task); s, t = unit['source'], unit['target']
    g, rebuilt = graph_of(s, t)
    seed_all(seed)
    enc, clf, initial = rp.new_model(g, rebuilt, .1, seed)
    opt = torch.optim.Adam([v for module in (enc, clf) for v in module.parameters() if v.requires_grad], lr=.01, weight_decay=.001)
    source = m.source_data(g, rebuilt)
    anchors = [m.sampling_anchor_nodes(source, 200, v) for v in (False, True)]
    identity = dict(task=task, seed=seed, epochs=EPOCHS_BASE, lr=.01, weight_decay=.001, IF='as_prepared',
                    loss='CE+CB+CD; full original source class counts; E33 nonnegative PPMI', compensation_scale=.1,
                    source_indices_sha256=th(s['indices']), initial_parameters_sha256=initial,
                    anchors_sha256=[th(torch.as_tensor(a)) for a in anchors],
                    prepared_meta_sha256=sha(ROOT / 'prepared_data' / task / 'meta.json'),
                    code_sha256=sha(__file__), target_labels_read=False)
    if (out / 'protocol.json').exists(): assert read(out / 'protocol.json') == identity
    else: write(out / 'protocol.json', identity)
    history = []; start = 0
    cks = sorted(out.glob('checkpoint_*.pt'), key=lambda p: int(p.stem.split('_')[1]))
    if cks:
        ck = torch.load(cks[-1], weights_only=False); assert ck['identity'] == identity
        enc.load_state_dict(ck['encoder']); clf.load_state_dict(ck['classifier'])
        opt.load_state_dict(ck['optimizer']); torch.set_rng_state(ck['rng']); start = ck['epoch']; history = ck['history']
    begin = time.time()
    for epoch in range(start + 1, EPOCHS_BASE + 1):
        enc.train(); clf.train(); opt.zero_grad()
        ls, lt, gs, gt = m.encode_views(enc, clf, g, epoch, 'baseline')
        loss = F.cross_entropy(clf(gs), s['y'])
        loss = loss + m.cross_branch_prototype_contrastive_loss(*anchors, ls, gs, s['y'], s['full_counts'], .5)
        loss = loss + m.cross_domain_contrastive_loss(*anchors, ls, gs, lt + gt, s['y'])
        assert torch.isfinite(loss)
        loss.backward(); opt.step()
        history.append(dict(epoch=epoch, loss=float(loss.detach())))
        if epoch % 25 == 0: print('BASE', task, seed, epoch, round(float(loss.detach()), 4), round(time.time() - begin, 1), flush=True)
        if epoch % 50 == 0:
            path = out / f'checkpoint_{epoch:04d}.pt'; assert not path.exists()
            torch.save(dict(encoder=enc.state_dict(), classifier=clf.state_dict(), optimizer=opt.state_dict(),
                            rng=torch.get_rng_state(), epoch=epoch, history=history, identity=identity), path)
    enc.eval(); clf.eval()
    write(out / 'history.json', history)
    write(out / 'complete.json', dict(completed_at=now(), checkpoint_sha256=sha(final),
                                      code_sha256=sha(__file__), target_labels_read=False))
    print('BASE_COMPLETE', task, seed, flush=True)

def stage0():
    e40, rp, mm = modules()
    for task in TASKS:
        if task in ('airport_europe_to_airport_usa', 'twitch_es_to_twitch_de'):
            print('REUSE_BASE', task, flush=True)
            continue  # reuse verified E45 / E34+E35 bases
        for seed in SEEDS:
            train_base(task, seed, e40, rp)

def export_inputs():
    """Write inputs/{task}.pt and inputs/{task}_seed{seed}_weights.pt from prepared data + base checkpoint."""
    out = ROOT / 'inputs'; out.mkdir(exist_ok=True)
    for task in TASKS:
        unit = load_unit(task); s, t = unit['source'], unit['target']
        safe_s = {k: s[k] for k in ['x', 'y', 'edges', 'global_edges', 'global_norm', 'indices', 'full_counts']}
        safe_t = {k: t[k] for k in ['x', 'edges', 'global_edges', 'global_norm']}
        p = out / f'{task}.pt'; assert not p.exists()
        torch.save(dict(source=safe_s, target=safe_t), p)
        for seed in SEEDS:
            ck = torch.load(cp_path(task, seed), weights_only=False)
            assert ck['epoch'] == 200, (task, seed, ck.get('epoch'))
            pr_path = cp_path(task, seed).parent / 'protocol.json'
            if pr_path.exists():
                pr = read(pr_path)
                if 'source_indices_sha256' in pr:
                    assert pr['source_indices_sha256'] == th(s['indices']), (task, seed, 'source_indices mismatch')
                if 'compensation_scale' in pr:
                    assert float(pr['compensation_scale']) == 0.1, (task, seed)
            w = out / f'{task}_seed{seed}_weights.pt'; assert not w.exists()
            torch.save(dict(encoder=ck['encoder'], classifier=ck['classifier']), w)
            print('EXPORTED', task, seed, flush=True)

# ---------------------------------------------------------------- stage 1
def source_pool(x, path):
    if path.exists(): return np.load(path)['pool']
    x = normalize(x); pool = []
    for lo in range(0, x.shape[0], 128):
        score = (x[lo:lo + 128] @ x.T).toarray()
        score[np.arange(len(score)), lo + np.arange(len(score))] = -np.inf
        pool.extend(np.argsort(-score, axis=1, kind='stable')[:, :10])
    pool = np.asarray(pool, dtype='int64'); np.savez_compressed(path, pool=pool); return pool

def matrix(edges, n, members):
    base = sorted({tuple(sorted((int(i), int(j)))) for i, j in edges.T if i != j})
    added = [tuple([i] + [int(j) for j in row if j >= 0]) for i, row in enumerate(members) if (row >= 0).sum() >= 2]
    groups = base + added
    covered = {v for g in groups for v in g}
    groups.extend((i,) for i in range(n) if i not in covered)
    rr = np.array([v for g in groups for v in g]); cc = np.repeat(np.arange(len(groups)), list(map(len, groups)))
    H = sp.csr_matrix((np.ones(len(rr), dtype='float32'), (rr, cc)), shape=(n, len(groups)))
    B = sp.diags(np.asarray(H.sum(1)).ravel() ** -.5) @ H @ sp.diags(np.asarray(H.sum(0)).ravel() ** -.5)
    return B.tocsr(), dict(binary_groups=len(base), added_groups=len(added), total_groups=len(groups))

def prepare_structures():
    """Build pool/members/B for source+target per task-seed (no labels used)."""
    for task in TASKS:
        unit = load_unit(task); s, t = unit['source'], unit['target']
        for seed in SEEDS:
            out = ROOT / 'prepared' / task / f'seed{seed}'; out.mkdir(parents=True, exist_ok=True)
            if (out / 'manifest.json').exists(): print('SKIP_PREP', task, seed, flush=True); continue
            pools = {}
            for dom, d in [('source', s), ('target', t)]:
                x = d['x'].coalesce()
                X = sp.csr_matrix((x.values().numpy(), x.indices().numpy()), shape=x.shape)
                pools[dom] = source_pool(X, out / f'{dom}_pool_top10.npz')
            arrays = {}
            for dom, d in [('source', s), ('target', t)]:
                n = d['x'].shape[0]; pool = pools[dom]; top = pool[:, :5].copy()
                rng = np.random.default_rng(471000 + seed + (0 if dom == 'source' else 100))
                rnd = np.empty_like(top)
                for i in range(n):
                    draw = rng.choice(n - 1, 5, replace=False); draw = draw + (draw >= i); rnd[i] = draw
                arrays[dom] = dict(top5=top, random5=rnd, binary=np.full_like(top, -1))
                np.savez_compressed(out / f'{dom}_members.npz', **arrays[dom])
                for kind, mm in arrays[dom].items():
                    for i, row in enumerate(mm):
                        valid = row[row >= 0]
                        assert len(set(valid)) == len(valid) and i not in valid and ((valid >= 0) & (valid < n)).all()
                    B, meta = matrix(d['edges'].numpy(), n, mm)
                    sp.save_npz(out / f'{dom}_{kind}_B.npz', B)
                    if dom == 'source' and kind == 'top5': src_meta = meta
            write(out / 'manifest.json', dict(task=task, seed=seed, created_at=now(), target_labels_read=False,
                                              source_indices_sha256=th(s['indices']), base_checkpoint_sha256=sha(cp_path(task, seed)),
                                              matrices=src_meta, files={p.name: sha(p) for p in out.iterdir() if p.is_file()}))
            print('PREPARED_STRUCT', task, seed, flush=True)

def view(call, seed, epoch, branch):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4_710_000 + seed * 10000 + epoch * 10 + branch)
        return call()

def setup(task, seed, variant, e40, rp, e47b_mod):
    unit = load_unit(task); s, t = unit['source'], unit['target']
    g, rebuilt = graph_of(s, t)
    enc, clf, _ = rp.new_model(g, rebuilt, .1, seed)
    w = torch.load(ROOT / 'inputs' / f'{task}_seed{seed}_weights.pt', weights_only=False)
    enc.load_state_dict(w['encoder']); clf.load_state_dict(w['classifier'])
    for mod in [enc, clf]:
        for p in mod.parameters(): p.requires_grad_(True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4_720_000 + seed); extra = e47b_mod.GroupModule()
    kind = variant.split('_')[0] if '_' in variant else 'binary'
    mode = variant.split('_')[-1] if '_' in variant else 'linear'
    B = {d: m.core.sparse_tensor(sp.load_npz(ROOT / 'prepared' / task / f'seed{seed}' / f'{d}_{kind}_B.npz')) for d in ['source', 'target']}
    anchors = [m.sampling_anchor_nodes(m.source_data(g, rebuilt), 200, v) for v in (False, True)]
    return s, t, g, enc, clf, extra, B, anchors, mode

def forward_loss(seed, epoch, variant, s, g, enc, clf, extra, B, anchors, mode, e47b_mod, counts):
    ls = view(lambda: enc(g['source_x'], g['source_edges'], 'source', variant == 'baseline', 'cpu', use_ppmi=False), seed, epoch, 0)
    lt = view(lambda: enc(g['target_x'], g['target_edges'], 'target', False, 'cpu', use_ppmi=False), seed, epoch, 1)
    if variant == 'baseline':
        zs = view(lambda: enc(g['source_x'], g['source_edges'], 'source', True, 'cpu'), seed, epoch, 2)
        zt = view(lambda: enc(g['target_x'], g['target_edges'], 'target', False, 'cpu'), seed, epoch, 3)
    else:
        zs = view(lambda: e47b_mod.representation(enc, B['source'], 'source', extra, mode), seed, epoch, 2)
        zt = view(lambda: e47b_mod.representation(enc, B['target'], 'target', extra, mode), seed, epoch, 3)
    ce = F.cross_entropy(clf(zs), s['y'])
    cb = m.cross_branch_prototype_contrastive_loss(*anchors, ls, zs, s['y'], counts, .5)
    cd = m.cross_domain_contrastive_loss(*anchors, ls, zs, lt + zt, s['y'])
    return ce + cb + cd, (ce, cb, cd), zs, zt

def train_one(task, seed, variant, e40, rp, e47b_mod):
    out = ROOT / task / f'{variant}_seed{seed}'; out.mkdir(parents=True, exist_ok=True)
    if (out / 'complete.json').exists():
        done = read(out / 'complete.json'); assert sha(out / 'predictions_no_target.npz') == done['prediction_sha256']
        print('SKIP_COMPLETE', task, seed, variant, flush=True); return
    s, t, g, enc, clf, extra, B, anchors, mode = setup(task, seed, variant, e40, rp, e47b_mod)
    params = [p for mod in [enc, clf, extra] for p in mod.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=.001, weight_decay=.001)
    counts = s['full_counts']
    identity = dict(task=task, seed=seed, variant=variant, epochs=EPOCHS_STAGE1, lr=.001, weight_decay=.001,
                    loss='CE+CB+CD; unweighted CE; legacy CB full counts', base_parameter_hash=m.parameter_hash(enc, clf),
                    extra_initial_hash=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in extra.parameters())).hexdigest(),
                    base_checkpoint_sha256=sha(ROOT / 'inputs' / f'{task}_seed{seed}_weights.pt'),
                    source_indices_sha256=th(s['indices']), anchors_sha256=[th(torch.as_tensor(a)) for a in anchors],
                    trainable_parameters=sum(p.numel() for p in params),
                    rng_formula='4710000+seed*10000+epoch*10+branch; fork_rng per branch',
                    module_initialization_seed=4720000 + seed, run_sha256=sha(__file__), target_labels_read=False)
    if (out / 'protocol.json').exists(): assert read(out / 'protocol.json') == identity
    else: write(out / 'protocol.json', identity)
    history = []; start = 0; mid = out / 'checkpoint_0025.pt'
    if mid.exists():
        ck = torch.load(mid, weights_only=False); assert ck['identity'] == identity
        enc.load_state_dict(ck['encoder']); clf.load_state_dict(ck['classifier']); extra.load_state_dict(ck['extra'])
        opt.load_state_dict(ck['optimizer']); history = ck['history']; start = 25
    begin = time.time()
    for epoch in range(start + 1, EPOCHS_STAGE1 + 1):
        enc.train(); clf.train(); extra.train(); opt.zero_grad()
        loss, parts, zs, zt = forward_loss(seed, epoch, variant, s, g, enc, clf, extra, B, anchors, mode, e47b_mod, counts)
        assert torch.isfinite(loss); loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in params)
        opt.step()
        with torch.no_grad():
            pred = clf(zt).argmax(1); maxfrac = float(torch.bincount(pred, minlength=len(torch.unique(s['y']))).max() / len(pred))
        history.append(dict(epoch=epoch, loss=float(loss.detach()), ce=float(parts[0].detach()), cb=float(parts[1].detach()),
                            cd=float(parts[2].detach()), unlabeled_max_prediction_fraction=maxfrac))
        if epoch % 10 == 0: print('TRAIN', task, seed, variant, epoch, round(float(loss.detach()), 4), round(time.time() - begin, 1), flush=True)
        if epoch in (25, 50):
            path = out / f'checkpoint_{epoch:04d}.pt'; assert not path.exists()
            torch.save(dict(encoder=enc.state_dict(), classifier=clf.state_dict(), extra=extra.state_dict(),
                            optimizer=opt.state_dict(), epoch=epoch, history=history, identity=identity), path)
    enc.eval(); clf.eval(); extra.eval()
    with torch.no_grad():
        if variant == 'baseline':
            zt = enc(g['target_x'], g['target_edges'], 'target', False, 'cpu')
            zs = enc(g['source_x'], g['source_edges'], 'source', True, 'cpu')
        else:
            zt = e47b_mod.representation(enc, B['target'], 'target', extra, mode)
            zs = e47b_mod.representation(enc, B['source'], 'source', extra, mode)
        logits = clf(zt).numpy(); sl = clf(zs).numpy()
        prob = torch.softmax(torch.tensor(logits), 1).numpy()
        assert np.isfinite(prob).all() and np.allclose(prob.sum(1), 1, atol=1e-6)
    np.savez_compressed(out / 'predictions_no_target.npz', target_logits=logits, source_logits=sl,
                        source_y=s['y'].numpy(), source_indices=s['indices'].numpy())
    write(out / 'history.json', history)
    write(out / 'complete.json', dict(completed_at=now(), prediction_sha256=sha(out / 'predictions_no_target.npz'),
                                      checkpoint_sha256=sha(out / 'checkpoint_0050.pt'), protocol_sha256=sha(out / 'protocol.json'),
                                      target_labels_read=False, elapsed_seconds=time.time() - begin))
    print('COMPLETE', task, seed, variant, flush=True)

def stage1():
    e40, rp, mm = modules(); mod = e47b()
    for task in TASKS:
        for seed in SEEDS:
            for variant in VARIANTS: train_one(task, seed, variant, e40, rp, mod)
    files = {str(p.relative_to(ROOT)): sha(p) for task in TASKS for seed in SEEDS for variant in VARIANTS
             for p in (ROOT / task / f'{variant}_seed{seed}').iterdir() if p.is_file()}
    write(ROOT / 'training_manifest.json', dict(completed_at=now(), units=len(TASKS) * len(SEEDS) * len(VARIANTS),
                                                epochs_per_unit=EPOCHS_STAGE1, target_labels_read=False, files=files,
                                                code_sha256=sha(__file__)))

def smoke():
    e40, rp, mm = modules(); mod = e47b()
    for variant in ['baseline', 'top5_linear', 'top5_edge']:
        train_one('webkb_cornell_to_webkb_texas', 0, variant, e40, rp, mod)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('phase', choices=['prepare', 'stage0', 'export', 'structs', 'smoke', 'stage1'])
    args = ap.parse_args()
    {'prepare': prepare_data, 'stage0': stage0, 'export': export_inputs, 'structs': prepare_structures,
     'smoke': smoke, 'stage1': stage1}[args.phase]()
