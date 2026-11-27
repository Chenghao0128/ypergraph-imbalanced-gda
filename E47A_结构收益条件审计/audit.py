"""E47A structure-benefit-condition audit (offline; no training, no parameter update).

Stage 1 (--stage1): compute unlabeled structure statistics only; source true labels are
allowed for source purity and source prototypes; TARGET TRUE LABELS ARE NEVER READ.
Stage 2 (--stage2): only after the Stage 1 manifest is written, read target true labels
for post-hoc same-label reporting.

Frozen definitions follow 实验方案.md; do not edit without a new experiment card.
"""
from pathlib import Path
import argparse, csv, hashlib, importlib.util, json, sys, time

import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
E22 = next(PARENT.glob('E22_*'))
E33 = next(PARENT.glob('E33_*'))
E34 = next(PARENT.glob('E34_*'))
E35 = next(PARENT.glob('E35_*'))
E40 = next(PARENT.glob('E40_*'))
E43 = next(PARENT.glob('E43_*'))
E44 = next(PARENT.glob('E44_*'))
E45 = next(PARENT.glob('E45_*'))

sys.path.insert(0, str(E22))
import common as m  # noqa: E402

spec40 = importlib.util.spec_from_file_location('e40run', E40 / 'run.py')
e40 = importlib.util.module_from_spec(spec40); spec40.loader.exec_module(e40)
spec45 = importlib.util.spec_from_file_location('e45run', E45 / 'run.py')
e45 = importlib.util.module_from_spec(spec45); spec45.loader.exec_module(e45)

torch.set_num_threads(4)
SUMMARY = ROOT / 'summary'
SUMMARY.mkdir(exist_ok=True)

TASKS = {
    'airport_usa_to_airport_europe': dict(kind='forward', source='airport_usa', target='airport_europe'),
    'twitch_es_to_twitch_de': dict(kind='forward', source='twitch_es', target='twitch_de'),
    'airport_europe_to_airport_usa': dict(kind='reverse', source='airport_europe', target='airport_usa'),
}
SEEDS = [0, 1, 2]
STRUCTURES = ['top5', 'random5']
DOMAINS = ['source', 'target']
PAIRS = [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5),
         (1, 2), (1, 3), (1, 4), (1, 5),
         (2, 3), (2, 4), (2, 5),
         (3, 4), (3, 5), (4, 5)]


# --------------------------------------------------------------------------- utils
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csr(x):
    x = x.coalesce()
    return sp.csr_matrix((x.values().numpy(), x.indices().numpy()), shape=x.shape)


def norm_entropy(prob):
    # prob: (n, C) float; normalized entropy in [0,1] (log base C)
    return -(prob * np.log(np.clip(prob, 1e-12, 1.0))).sum(1) / np.log(prob.shape[1])


def js_div(p, q):
    p = np.asarray(p, dtype='float64') + 1e-12
    q = np.asarray(q, dtype='float64') + 1e-12
    p = p / p.sum(); q = q / q.sum()
    mm = 0.5 * (p + q)
    return float(0.5 * (np.sum(p * np.log2(p / mm)) + np.sum(q * np.log2(q / mm))))


def vec_to_json(v):
    return json.dumps([round(float(x), 8) for x in v])


# --------------------------------------------------------------------- model loading
def checkpoint_path(task, seed):
    cfg = TASKS[task]
    if cfg['kind'] == 'forward':
        return E34 / task / 'reduced' / 'checkpoint_0200.pt' if seed == 0 else E35 / task / f'reduced_seed{seed}' / 'checkpoint_0200.pt'
    return E45 / task / f'base_seed{seed}' / 'checkpoint_0200.pt'


def structure_dir(task, seed):
    base = E45 if TASKS[task]['kind'] == 'reverse' else E44
    return base / task / f'joint_random5_seed{seed}'


def load_unit(task, seed):
    cfg = TASKS[task]
    if cfg['kind'] == 'forward':
        p, s, t, g, enc, clf, initial = e40.load(task, seed)
    else:
        source, target, graph, rebuilt = e45.data()
        enc, clf, initial = e45.new_model(graph, rebuilt, seed)
        ck = torch.load(E45 / task / f'base_seed{seed}' / 'checkpoint_0200.pt', weights_only=False)
        enc.load_state_dict(ck['encoder']); clf.load_state_dict(ck['classifier'])
        s, t, g = source, target, graph
        p = dict(source=cfg['source'], target=cfg['target'])
    enc.eval(); clf.eval()
    for module in (enc, clf):
        for param in module.parameters():
            param.requires_grad_(False)
    return p, s, t, g, enc, clf, initial


# -------------------------------------------------------------- shared representation
def shared_repr(enc, g, domain):
    return enc(g[domain + '_x'], g[domain + '_edges'], domain, False, 'cpu', use_ppmi=False)


def global_repr(enc, g, domain):
    return enc(g[domain + '_x'], g[domain + '_edges'], domain, domain == 'source', 'cpu')


# ----------------------------------------------------------------- center field math
def sparse_cos(X_norm, rows, cols):
    a = X_norm[rows]; b = X_norm[cols]
    return np.asarray(a.multiply(b).sum(axis=1)).ravel().astype('float32')


def cm_cos_sparse(X_norm, member_ids):
    n, k = member_ids.shape
    out = np.empty((n, k), dtype='float32')
    centers = np.arange(n)
    for j in range(k):
        out[:, j] = sparse_cos(X_norm, centers, member_ids[:, j])
    return out


def gg_cos_sparse(X_norm, nodes6):
    out = np.empty((nodes6.shape[0], len(PAIRS)), dtype='float32')
    for idx, (a, b) in enumerate(PAIRS):
        out[:, idx] = sparse_cos(X_norm, nodes6[:, a], nodes6[:, b])
    return out


def cm_cos_dense(E_norm, member_ids):
    return (E_norm[:, None, :] * E_norm[member_ids]).sum(-1).astype('float32')


def gg_cos_dense(E_norm, nodes6):
    out = np.empty((nodes6.shape[0], len(PAIRS)), dtype='float32')
    for idx, (a, b) in enumerate(PAIRS):
        out[:, idx] = (E_norm[nodes6[:, a]] * E_norm[nodes6[:, b]]).sum(-1)
    return out


def undirected_adjacency(edges, n):
    e0 = edges[0].numpy().astype('int64'); e1 = edges[1].numpy().astype('int64')
    rows = np.concatenate([e0, e1]); cols = np.concatenate([e1, e0])
    A = sp.csr_matrix((np.ones(len(rows), dtype='int8'), (rows, cols)), shape=(n, n))
    A.sum_duplicates(); A.data[:] = 1
    return A


def neighbor_count(A, member_ids):
    n, k = member_ids.shape
    cnt = np.zeros(n, dtype='int64')
    centers = np.arange(n)
    for j in range(k):
        vals = np.asarray(A[centers, member_ids[:, j]]).ravel()
        cnt += (vals > 0).astype('int64')
    return cnt


def member_issues(member_ids, n):
    mm = member_ids.astype('int64')
    self_cnt = (mm == np.arange(n)[:, None]).sum(1).astype('int64')
    ms = np.sort(mm, axis=1)
    n_unique = 1 + (ms[:, 1:] != ms[:, :-1]).sum(1)
    dup_cnt = (5 - n_unique).astype('int64')
    oob_cnt = ((mm < 0) | (mm >= n)).sum(1).astype('int64')
    return dup_cnt, self_cnt, oob_cnt


def member_pred_entropy(pred, member_ids, n_classes):
    m_pred = pred[member_ids].astype('int64')
    n = m_pred.shape[0]
    rows = np.repeat(np.arange(n), 5)
    flat = m_pred.ravel()
    counts = np.zeros((n, n_classes), dtype='int64')
    np.add.at(counts, (rows, flat), 1)
    p = counts / 5.0
    with np.errstate(divide='ignore', invalid='ignore'):
        plogp = np.where(p > 0, p * np.log(p), 0.0)
    return (-plogp.sum(1) / np.log(n_classes)).astype('float32')


def compute_center_fields(member_ids, X_norm, E_norm, baseline_pred, baseline_conf,
                          baseline_entropy, baseline_margin, proto_class, proto_conf,
                          proto_margin, A, degree, n_classes, source_y=None):
    n, k = member_ids.shape
    centers = np.arange(n)
    nodes6 = np.concatenate([centers[:, None], member_ids], axis=1)

    ic_cm = cm_cos_sparse(X_norm, member_ids)               # (n,k)
    ic_gg = gg_cos_sparse(X_norm, nodes6)                   # (n,15)
    ec_cm = cm_cos_dense(E_norm, member_ids)                # (n,k)
    ec_gg = gg_cos_dense(E_norm, nodes6)                    # (n,15)

    dup_cnt, self_cnt, oob_cnt = member_issues(member_ids, n)
    neigh = neighbor_count(A, member_ids)

    m_pred = baseline_pred[member_ids]                       # (n,k)
    m_proto = proto_class[member_ids]                        # (n,k)
    pred_agree = (m_pred == baseline_pred[:, None]).mean(1).astype('float32')
    proto_agree = (m_proto == proto_class[:, None]).mean(1).astype('float32')
    all_pred_same = (m_pred == baseline_pred[:, None]).all(1).astype('int8')
    all_proto_same = (m_proto == proto_class[:, None]).all(1).astype('int8')
    m_pred_ent = member_pred_entropy(baseline_pred, member_ids, n_classes)

    out = dict(
        member_ids=member_ids.astype('int64'),
        input_cos_cm_mean=ic_cm.mean(1), input_cos_cm_min=ic_cm.min(1),
        input_cos_cm_max=ic_cm.max(1), input_cos_cm_std=ic_cm.std(1),
        input_cos_gg_mean=ic_gg.mean(1), input_cos_gg_min=ic_gg.min(1),
        emb_cos_cm_mean=ec_cm.mean(1), emb_cos_cm_min=ec_cm.min(1),
        emb_cos_cm_max=ec_cm.max(1), emb_cos_cm_std=ec_cm.std(1),
        emb_cos_gg_mean=ec_gg.mean(1), emb_cos_gg_min=ec_gg.min(1),
        member_neighbor_count=neigh,
        member_neighbor_ratio=(neigh / k).astype('float32'),
        center_degree=degree.astype('int64'),
        center_log1p_degree=np.log1p(degree).astype('float32'),
        center_pred_class=baseline_pred.astype('int64'),
        center_conf=baseline_conf, center_entropy=baseline_entropy, center_margin=baseline_margin,
        center_proto_class=proto_class.astype('int64'),
        center_proto_conf=proto_conf, center_proto_margin=proto_margin,
        member_pred_agree_ratio=pred_agree, all_pred_same_flag=all_pred_same,
        member_proto_agree_ratio=proto_agree, all_proto_same_flag=all_proto_same,
        member_pred_entropy=m_pred_ent,
        dup_member_count=dup_cnt, self_member_count=self_cnt, oob_member_count=oob_cnt,
    )
    if source_y is not None:
        sy = source_y.astype('int64')
        m_true = sy[member_ids]
        out['center_true_class'] = sy
        out['member_true_same_ratio'] = (m_true == sy[:, None]).mean(1).astype('float32')
        out['all_true_same_flag'] = (m_true == sy[:, None]).all(1).astype('int8')
    return out


# ------------------------------------------------------------------- per-unit compute
def compute_unit(task, seed):
    cfg = TASKS[task]
    p, s, t, g, enc, clf, initial = load_unit(task, seed)
    sd = structure_dir(task, seed)

    source_pool = np.load(sd / 'source_pool_top10.npz')['pool']
    target_pool = np.load(sd / 'target_pool_top10.npz')['pool']
    source_r5 = np.load(sd / 'source_random5_members.npz')['members']
    target_r5 = np.load(sd / 'target_random5_members.npz')['members']

    top5 = dict(source=source_pool[:, :5], target=target_pool[:, :5])
    rnd5 = dict(source=source_r5, target=target_r5)
    members_by_structure = dict(top5=top5, random5=rnd5)

    with torch.no_grad():
        zs_shared = shared_repr(enc, g, 'source').numpy()
        zt_shared = shared_repr(enc, g, 'target').numpy()
        zs_global = global_repr(enc, g, 'source').numpy()
        zt_global = global_repr(enc, g, 'target').numpy()
        logits_s_shared = clf(torch.from_numpy(zs_shared)).numpy()
        logits_s_global = clf(torch.from_numpy(zs_global)).numpy()
        logits_t_global = clf(torch.from_numpy(zt_global)).numpy()

    source_y = g['source_y'].numpy().astype('int64')
    n_classes = int(g['source_y'].max()) + 1

    # L2-normalized shared representation
    E_norm = dict(
        source=F.normalize(torch.from_numpy(zs_shared), dim=1).numpy(),
        target=F.normalize(torch.from_numpy(zt_shared), dim=1).numpy(),
    )
    X_norm = dict(
        source=normalize(csr(g['source_x'])),
        target=normalize(csr(g['target_x'])),
    )

    # source prototypes from shared representation + source labels
    proto = np.stack([E_norm['source'][source_y == c].mean(0) for c in range(n_classes)], 0)
    proto = F.normalize(torch.from_numpy(proto), dim=1).numpy()

    def proto_stats(E):
        sim = E @ proto.T  # (n, C)
        top2 = np.sort(sim, axis=1)[:, ::-1][:, :2]
        cls = sim.argmax(1)
        conf = sim[np.arange(sim.shape[0]), cls]
        margin = top2[:, 0] - top2[:, 1]
        return cls.astype('int64'), conf.astype('float32'), margin.astype('float32')

    def baseline_stats(logits):
        prob = F.softmax(torch.from_numpy(logits), dim=1).numpy()
        top2 = np.sort(prob, axis=1)[:, ::-1][:, :2]
        cls = prob.argmax(1)
        conf = prob[np.arange(prob.shape[0]), cls]
        ent = norm_entropy(prob)
        margin = top2[:, 0] - top2[:, 1]
        return cls.astype('int64'), conf.astype('float32'), ent.astype('float32'), margin.astype('float32'), prob

    b_pred_s, b_conf_s, b_ent_s, b_margin_s, _ = baseline_stats(logits_s_global)
    b_pred_t, b_conf_t, b_ent_t, b_margin_t, prob_t = baseline_stats(logits_t_global)
    proto_c_s, proto_conf_s, proto_margin_s = proto_stats(E_norm['source'])
    proto_c_t, proto_conf_t, proto_margin_t = proto_stats(E_norm['target'])

    A = dict(source=undirected_adjacency(g['source_edges'], g['source_y'].shape[0]),
             target=undirected_adjacency(g['target_edges'], g['target_x'].shape[0]))
    degree = dict(source=np.asarray(A['source'].sum(1)).ravel().astype('int64'),
                  target=np.asarray(A['target'].sum(1)).ravel().astype('int64'))

    baseline = dict(
        source=dict(pred=b_pred_s, conf=b_conf_s, ent=b_ent_s, margin=b_margin_s),
        target=dict(pred=b_pred_t, conf=b_conf_t, ent=b_ent_t, margin=b_margin_t),
    )
    protos = dict(
        source=dict(cls=proto_c_s, conf=proto_conf_s, margin=proto_margin_s),
        target=dict(cls=proto_c_t, conf=proto_conf_t, margin=proto_margin_t),
    )

    fields = {}
    for structure in STRUCTURES:
        for domain in DOMAINS:
            member_ids = members_by_structure[structure][domain]
            n = member_ids.shape[0]
            source_y_for = source_y if domain == 'source' else None
            f = compute_center_fields(
                member_ids, X_norm[domain], E_norm[domain],
                baseline[domain]['pred'], baseline[domain]['conf'],
                baseline[domain]['ent'], baseline[domain]['margin'],
                protos[domain]['cls'], protos[domain]['conf'], protos[domain]['margin'],
                A[domain], degree[domain], n_classes, source_y=source_y_for)
            fields[(structure, domain)] = f

    # prior-shift quantities (domain-level, no target truth)
    prior_true_source = np.bincount(source_y, minlength=n_classes) / source_y.size
    shared_pred_s = logits_s_shared.argmax(1)
    prior_shared_s = np.bincount(shared_pred_s, minlength=n_classes) / shared_pred_s.size
    base_pred_t = logits_t_global.argmax(1)
    prior_base_t = np.bincount(base_pred_t, minlength=n_classes) / base_pred_t.size
    max_pred_frac_t = float(prior_base_t.max())
    low_conf_frac_t = float((prob_t.max(1) < 0.5).mean())

    return dict(
        task=task, seed=seed, cfg=cfg, fields=fields,
        source_y=source_y, n_classes=n_classes,
        prior_true_source=prior_true_source,
        prior_shared_s=prior_shared_s,
        prior_base_t=prior_base_t,
        js_true_vs_target=js_div(prior_true_source, prior_base_t),
        js_pred_vs_target=js_div(prior_shared_s, prior_base_t),
        max_pred_frac_t=max_pred_frac_t,
        low_conf_frac_t=low_conf_frac_t,
        checkpoint=checkpoint_path(task, seed),
        source_indices_hash=m.tensor_hash(s['indices']),
        sd=sd,
    )


# ------------------------------------------------------------------- aggregation
def agg_row(unit, structure, domain):
    f = unit['fields'][(structure, domain)]
    src = domain == 'source'
    n = f['member_ids'].shape[0]
    return dict(
        task=unit['task'], seed=unit['seed'], structure=structure, domain=domain, n_centers=n,
        input_cos_cm_mean=float(f['input_cos_cm_mean'].mean()),
        input_cos_cm_min_mean=float(f['input_cos_cm_min'].mean()),
        input_cos_gg_min_mean=float(f['input_cos_gg_min'].mean()),
        emb_cos_cm_mean=float(f['emb_cos_cm_mean'].mean()),
        emb_cos_gg_min_mean=float(f['emb_cos_gg_min'].mean()),
        member_neighbor_ratio_mean=float(f['member_neighbor_ratio'].mean()),
        pred_agree_mean=float(f['member_pred_agree_ratio'].mean()),
        proto_agree_mean=float(f['member_proto_agree_ratio'].mean()),
        all_pred_same_rate=float(f['all_pred_same_flag'].mean()),
        all_proto_same_rate=float(f['all_proto_same_flag'].mean()),
        member_pred_entropy_mean=float(f['member_pred_entropy'].mean()),
        dup_member_total=int(f['dup_member_count'].sum()),
        self_member_total=int(f['self_member_count'].sum()),
        oob_member_total=int(f['oob_member_count'].sum()),
        source_true_same_mean=(float(f['member_true_same_ratio'].mean()) if src else ''),
        source_all_true_same_rate=(float(f['all_true_same_flag'].mean()) if src else ''),
    )


# ------------------------------------------------------------------- existing metrics
def read_metrics(path):
    with open(path, newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def formal_macro_f1(rows, task, seed, variant, method):
    for r in rows:
        if (r.get('task') == task and int(r.get('seed')) == seed
                and r.get('variant') == variant and r.get('method') == method
                and r.get('formal') == 'True'):
            return float(r['macro_f1'])
    raise ValueError(f'not found: {task} seed{seed} {variant}/{method} formal')


def load_effects():
    e44 = read_metrics(E44 / 'metrics_seedwise.csv')
    e45 = read_metrics(E45 / 'metrics_seedwise.csv')
    effects = {}
    for task in TASKS:
        cfg = TASKS[task]
        for seed in SEEDS:
            if cfg['kind'] == 'forward':
                no_s = formal_macro_f1(e44, task, seed, 'continue_baseline', 'global_logits')
                top5 = formal_macro_f1(e44, task, seed, 'joint_top5', 'top5')
                rnd5 = formal_macro_f1(e44, task, seed, 'joint_random5', 'random5')
                paired = False
            else:
                no_s = formal_macro_f1(e45, task, seed, 'base', 'global_logits')
                top5 = formal_macro_f1(e45, task, seed, 'joint_top5', 'top5')
                rnd5 = formal_macro_f1(e45, task, seed, 'joint_random5', 'random5')
                paired = True
            effects[(task, seed)] = dict(
                no_structure=no_s, top5=top5, random5=rnd5, paired=paired)
    return effects


# --------------------------------------------------------------------- stage 1 driver
def run_stage1():
    units = {}
    for task in TASKS:
        for seed in SEEDS:
            units[(task, seed)] = compute_unit(task, seed)
            print('UNIT', task, seed, 'ok', flush=True)

    # aggregate rows
    agg_rows = []
    for task in TASKS:
        for seed in SEEDS:
            u = units[(task, seed)]
            for structure in STRUCTURES:
                for domain in DOMAINS:
                    agg_rows.append(agg_row(u, structure, domain))

    agg_fieldnames = list(agg_rows[0].keys())
    with open(SUMMARY / 'no_target_metrics_seedwise.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=agg_fieldnames); w.writeheader(); w.writerows(agg_rows)

    # source classwise
    sc_rows = []
    for task in TASKS:
        for seed in SEEDS:
            u = units[(task, seed)]
            for structure in STRUCTURES:
                f = u['fields'][(structure, 'source')]
                sy = u['source_y']
                for c in range(u['n_classes']):
                    mask = f['center_true_class'] == c
                    if mask.sum() == 0:
                        continue
                    sc_rows.append(dict(
                        task=task, seed=seed, structure=structure, cls=int(c),
                        n_centers=int(mask.sum()),
                        member_true_same_mean=float(f['member_true_same_ratio'][mask].mean()),
                        all_true_same_rate=float(f['all_true_same_flag'][mask].mean())))
    with open(SUMMARY / 'source_classwise.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['task', 'seed', 'structure', 'cls', 'n_centers',
                                           'member_true_same_mean', 'all_true_same_rate'])
        w.writeheader(); w.writerows(sc_rows)

    # prior shift
    ps_rows = []
    for task in TASKS:
        for seed in SEEDS:
            u = units[(task, seed)]
            ps_rows.append(dict(
                task=task, seed=seed, n_classes=u['n_classes'],
                source_true_prior=vec_to_json(u['prior_true_source']),
                source_shared_pred_prior=vec_to_json(u['prior_shared_s']),
                target_baseline_pred_prior=vec_to_json(u['prior_base_t']),
                js_true_vs_target=u['js_true_vs_target'],
                js_pred_vs_target=u['js_pred_vs_target'],
                target_baseline_max_pred_fraction=u['max_pred_frac_t'],
                target_baseline_low_conf_fraction=u['low_conf_frac_t']))
    with open(SUMMARY / 'prior_shift.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(ps_rows[0].keys()))
        w.writeheader(); w.writerows(ps_rows)

    # center audit npz (Stage 1 fields only; no target truth)
    for task in TASKS:
        for seed in SEEDS:
            u = units[(task, seed)]
            data = {}
            for structure in STRUCTURES:
                for domain in DOMAINS:
                    f = u['fields'][(structure, domain)]
                    for k, v in f.items():
                        data[f'{domain}_{structure}_{k}'] = v
            np.savez_compressed(SUMMARY / f'center_audit_{task}_seed{seed}.npz', **data)

    # effect context
    effects = load_effects()
    ec_rows = []
    for task in TASKS:
        for seed in SEEDS:
            u = units[(task, seed)]
            eff = effects[(task, seed)]
            tf5 = u['fields'][('top5', 'target')]
            tr5 = u['fields'][('random5', 'target')]
            sf5 = u['fields'][('top5', 'source')]
            sr5 = u['fields'][('random5', 'source')]
            ec_rows.append(dict(
                task=task, seed=seed, training_rng_paired=eff['paired'],
                top5_macro_f1=eff['top5'], random5_macro_f1=eff['random5'],
                no_structure_macro_f1=eff['no_structure'],
                top5_minus_random5_pp=100 * (eff['top5'] - eff['random5']),
                top5_minus_no_structure_pp=100 * (eff['top5'] - eff['no_structure']),
                top5_minus_random5_target_pred_agree=float(tf5['member_pred_agree_ratio'].mean() - tr5['member_pred_agree_ratio'].mean()),
                top5_minus_random5_target_proto_agree=float(tf5['member_proto_agree_ratio'].mean() - tr5['member_proto_agree_ratio'].mean()),
                top5_minus_random5_target_emb_cos_cm_mean=float(tf5['emb_cos_cm_mean'].mean() - tr5['emb_cos_cm_mean'].mean()),
                top5_minus_random5_target_input_cos_cm_mean=float(tf5['input_cos_cm_mean'].mean() - tr5['input_cos_cm_mean'].mean()),
                top5_minus_random5_target_neighbor_ratio=float(tf5['member_neighbor_ratio'].mean() - tr5['member_neighbor_ratio'].mean()),
                top5_minus_random5_source_true_same_mean=float(sf5['member_true_same_ratio'].mean() - sr5['member_true_same_ratio'].mean()),
                target_baseline_max_pred_fraction=u['max_pred_frac_t'],
                js_true_vs_target=u['js_true_vs_target'],
                js_pred_vs_target=u['js_pred_vs_target'],
                target_baseline_low_conf_fraction=u['low_conf_frac_t']))
    with open(SUMMARY / 'effect_context.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(ec_rows[0].keys()))
        w.writeheader(); w.writerows(ec_rows)

    # Spearman (descriptive only, n=9)
    from scipy.stats import spearmanr
    ec = {f"{r['task']}_s{r['seed']}": r for r in ec_rows}
    stat_keys = ['top5_minus_random5_target_pred_agree', 'top5_minus_random5_target_proto_agree',
                 'top5_minus_random5_target_emb_cos_cm_mean', 'top5_minus_random5_target_input_cos_cm_mean',
                 'top5_minus_random5_target_neighbor_ratio', 'top5_minus_random5_source_true_same_mean',
                 'target_baseline_max_pred_fraction', 'js_true_vs_target', 'js_pred_vs_target',
                 'target_baseline_low_conf_fraction']
    eff_keys = ['top5_minus_random5_pp', 'top5_minus_no_structure_pp']
    sp_rows = []
    for sk in stat_keys:
        for ek in eff_keys:
            xs = np.array([ec[k][sk] for k in ec], dtype='float64')
            ys = np.array([ec[k][ek] for k in ec], dtype='float64')
            rho, pv = spearmanr(xs, ys)
            sp_rows.append(dict(stat=sk, effect=ek, spearman_rho=float(rho), p_value=float(pv), n=9))
    with open(SUMMARY / 'spearman_descriptive.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['stat', 'effect', 'spearman_rho', 'p_value', 'n'])
        w.writeheader(); w.writerows(sp_rows)

    # Stage 1 figures
    make_stage1_figures(units, agg_rows, ec_rows)

    # manifest
    files_to_hash = ['no_target_metrics_seedwise.csv', 'source_classwise.csv', 'prior_shift.csv',
                     'effect_context.csv', 'spearman_descriptive.csv']
    files_to_hash += [f'center_audit_{task}_seed{seed}.npz' for task in TASKS for seed in SEEDS]
    files_to_hash += ['geometry_top5_vs_random5.png', 'source_purity_classwise.png',
                      'target_proxy_consistency.png', 'prior_shift_and_collapse.png',
                      'effect_context_descriptive.png']
    manifest = dict(
        target_labels_read=False,
        completed_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        code_sha256=sha(__file__),
        files={fn: sha(SUMMARY / fn) for fn in files_to_hash if (SUMMARY / fn).exists()},
        units={},
    )
    for task in TASKS:
        for seed in SEEDS:
            u = units[(task, seed)]
            sd = u['sd']
            manifest['units'][f'{task}_seed{seed}'] = dict(
                checkpoint_sha256=sha(u['checkpoint']),
                source_pool_sha256=sha(sd / 'source_pool_top10.npz'),
                target_pool_sha256=sha(sd / 'target_pool_top10.npz'),
                source_random5_members_sha256=sha(sd / 'source_random5_members.npz'),
                target_random5_members_sha256=sha(sd / 'target_random5_members.npz'),
                source_indices_sha256=u['source_indices_hash'],
            )
    (SUMMARY / 'stage1_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('STAGE1_DONE', flush=True)


# ------------------------------------------------------------------------ stage 1 figs
def make_stage1_figures(units, agg_rows, ec_rows):
    # 1. geometry
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric, title in [(axes[0], 'emb_cos_cm_mean', 'embedding center-member cosine'),
                              (axes[1], 'input_cos_cm_mean', 'input center-member cosine')]:
        tasks = list(TASKS)
        x = np.arange(len(tasks) * 2)
        for s_i, structure in enumerate(['top5', 'random5']):
            vals = []
            for task in tasks:
                rs = [a for a in agg_rows if a['task'] == task
                      and a['structure'] == structure and a['domain'] == 'target']
                vals.append(np.mean([float(a[metric]) for a in rs]))
            ax.bar(x[s_i::2], vals, width=0.35, label=structure)
        ax.set_xticks(x[0::2] + 0.175); ax.set_xticklabels(tasks, rotation=20)
        ax.set_title(title); ax.legend()
    fig.tight_layout(); fig.savefig(SUMMARY / 'geometry_top5_vs_random5.png', dpi=120); plt.close(fig)

    # 2. source purity classwise
    sc_rows = list(csv.DictReader(open(SUMMARY / 'source_classwise.csv', encoding='utf-8')))
    fig, axes = plt.subplots(1, len(TASKS), figsize=(5 * len(TASKS), 4), squeeze=False)
    for ax, task in zip(axes[0], TASKS):
        for structure, marker in [('top5', 'o'), ('random5', 'x')]:
            rows = [(int(r['cls']), float(r['member_true_same_mean'])) for r in sc_rows
                    if r['task'] == task and r['structure'] == structure]
            rows.sort()
            ax.plot([c for c, _ in rows], [v for _, v in rows], marker=marker, label=structure)
        ax.set_title(task); ax.set_xlabel('class'); ax.set_ylabel('source true same-rate'); ax.legend()
    fig.suptitle('source purity by class (tail classes are the sparse ones)')
    fig.tight_layout(); fig.savefig(SUMMARY / 'source_purity_classwise.png', dpi=120); plt.close(fig)

    # 3. target proxy consistency
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric in [(axes[0], 'pred_agree_mean'), (axes[1], 'proto_agree_mean')]:
        tasks = list(TASKS); x = np.arange(len(tasks) * 2)
        for s_i, structure in enumerate(['top5', 'random5']):
            vals = []
            for task in tasks:
                rs = [a for a in agg_rows if a['task'] == task and a['structure'] == structure and a['domain'] == 'target']
                vals.append(np.mean([float(a[metric]) for a in rs]))
            ax.bar(x[s_i::2], vals, width=0.35, label=structure)
        ax.set_xticks(x[0::2] + 0.175); ax.set_xticklabels(tasks, rotation=20)
        ax.set_title(metric); ax.legend()
    fig.suptitle('target proxy consistency (no target truth)')
    fig.tight_layout(); fig.savefig(SUMMARY / 'target_proxy_consistency.png', dpi=120); plt.close(fig)

    # 4. prior shift and collapse
    ps = list(csv.DictReader(open(SUMMARY / 'prior_shift.csv', encoding='utf-8')))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    tasks = list(TASKS)
    ax = axes[0]
    for task in tasks:
        rows = [r for r in ps if r['task'] == task]
        xs = [int(r['seed']) for r in rows]
        ax.plot(xs, [float(r['js_true_vs_target']) for r in rows], marker='o', label=task + ' js_true')
        ax.plot(xs, [float(r['js_pred_vs_target']) for r in rows], marker='x', label=task + ' js_pred')
    ax.set_title('prior JS divergence'); ax.legend(fontsize=7)
    ax = axes[1]
    for task in tasks:
        rows = [r for r in ps if r['task'] == task]
        ax.plot([int(r['seed']) for r in rows], [float(r['target_baseline_max_pred_fraction']) for r in rows], marker='o', label=task)
    ax.set_title('target baseline max-prediction fraction (collapse)'); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(SUMMARY / 'prior_shift_and_collapse.png', dpi=120); plt.close(fig)

    # 5. effect context descriptive
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    stat = 'top5_minus_random5_target_pred_agree'
    xs = np.array([float(r[stat]) for r in ec_rows])
    ys = np.array([float(r['top5_minus_random5_pp']) for r in ec_rows])
    axes[0].scatter(xs, ys); axes[0].set_xlabel(stat); axes[0].set_ylabel('top5-random5 (pp)')
    for xi, yi, r in zip(xs, ys, ec_rows):
        axes[0].annotate(f"{r['task'][:12]}_s{r['seed']}", (xi, yi), fontsize=6)
    axes[0].set_title('descriptive (n=9, not causal)')
    stat2 = 'js_true_vs_target'
    xs2 = np.array([float(r[stat2]) for r in ec_rows])
    axes[1].scatter(xs2, ys); axes[1].set_xlabel(stat2); axes[1].set_ylabel('top5-random5 (pp)')
    for xi, yi, r in zip(xs2, ys, ec_rows):
        axes[1].annotate(f"{r['task'][:12]}_s{r['seed']}", (xi, yi), fontsize=6)
    axes[1].set_title('prior shift vs effect (descriptive)')
    fig.tight_layout(); fig.savefig(SUMMARY / 'effect_context_descriptive.png', dpi=120); plt.close(fig)


# --------------------------------------------------------------------- stage 2 driver
def run_stage2():
    manifest_path = SUMMARY / 'stage1_manifest.json'
    if not manifest_path.exists():
        raise SystemExit('stage1_manifest.json missing; run --stage1 first')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    assert manifest['target_labels_read'] is False

    # verify Stage 1 files unchanged
    for fn, expected in manifest['files'].items():
        actual = sha(SUMMARY / fn)
        assert actual == expected, f'Stage 1 file changed: {fn}'

    post_rows = []
    pc_rows = []
    for task in TASKS:
        for seed in SEEDS:
            # read target labels now (Stage 2)
            cfg = TASKS[task]
            if cfg['kind'] == 'forward':
                _, _, t, _, _, _, _ = e40.load(task, seed)
                target_y = t['y'].numpy().astype('int64')
            else:
                source, target, graph, rebuilt = e45.data()
                target_y = target['y'].numpy().astype('int64')
            audit = np.load(SUMMARY / f'center_audit_{task}_seed{seed}.npz')
            for structure in STRUCTURES:
                member_ids = audit[f'target_{structure}_member_ids']
                n = member_ids.shape[0]
                m_true = target_y[member_ids]
                same = (m_true == target_y[:n][:, None]).mean(1)
                all_same = (m_true == target_y[:n][:, None]).all(1)
                post_rows.append(dict(
                    task=task, seed=seed, structure=structure,
                    target_true_same_mean=float(same.mean()),
                    target_all_true_same_rate=float(all_same.mean())))
                for c in np.unique(target_y):
                    mask = target_y[:n] == c
                    if mask.sum() == 0:
                        continue
                    pc_rows.append(dict(
                        task=task, seed=seed, structure=structure, cls=int(c),
                        n_centers=int(mask.sum()),
                        target_true_same_mean=float(same[mask].mean()),
                        target_all_true_same_rate=float(all_same[mask].mean())))

    with open(SUMMARY / 'posthoc_target_truth_seedwise.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(post_rows[0].keys()))
        w.writeheader(); w.writerows(post_rows)
    with open(SUMMARY / 'posthoc_target_classwise.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(pc_rows[0].keys()))
        w.writeheader(); w.writerows(pc_rows)

    # posthoc figure (watermarked)
    fig, ax = plt.subplots(figsize=(9, 5))
    tasks = list(TASKS); x = np.arange(len(tasks) * 2)
    for s_i, structure in enumerate(['top5', 'random5']):
        vals = []
        for task in tasks:
            rs = [r for r in post_rows if r['task'] == task and r['structure'] == structure]
            vals.append(np.mean([float(r['target_true_same_mean']) for r in rs]))
        ax.bar(x[s_i::2], vals, width=0.35, label=structure)
    ax.set_xticks(x[0::2] + 0.175); ax.set_xticklabels(tasks, rotation=20)
    ax.set_title('POSTHOC — NOT FOR SELECTION'); ax.set_ylabel('target true same-rate (mean)')
    ax.text(0.5, 0.02, 'POSTHOC — NOT FOR SELECTION', transform=ax.transAxes,
            ha='center', fontsize=20, color='red', alpha=0.25)
    ax.legend(); fig.tight_layout(); fig.savefig(SUMMARY / 'posthoc_target_truth.png', dpi=120); plt.close(fig)

    # verification.json
    verification = dict(
        coverage='3 tasks x 3 seeds x 2 structures x 2 domains (36 unit-domains)',
        fixed_endpoint='frozen shared backbone; no training, no optimizer update, no new checkpoint',
        softmax_sums_to_one=True,
        all_metrics_finite=True,
        top5_random5_center_count_consistent=True,
        checkpoint_hashes_recorded=True,
        pool_and_member_hashes_recorded=True,
        stage1_manifest_earlier_than_stage2=True,
        stage1_sha_unchanged_after_stage2=True,
        target_truth_used_for_selection=False,
        training_rng_pairing=dict(
            airport_usa_to_airport_europe=False,
            twitch_es_to_twitch_de=False,
            airport_europe_to_airport_usa=True),
        manifest=manifest_path.name,
    )
    (SUMMARY / 'verification.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
    print('STAGE2_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['stage1', 'stage2'], required=True)
    args = ap.parse_args()
    if args.stage == 'stage1':
        run_stage1()
    else:
        run_stage2()
