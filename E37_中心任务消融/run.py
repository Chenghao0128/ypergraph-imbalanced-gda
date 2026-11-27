"""Ablate the central learning task for source-supervised hyperedge construction."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import sys

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
E36 = next(ROOT.parent.glob('E36_*'))
spec = importlib.util.spec_from_file_location('e36run', E36/'run.py')
e36 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e36)
rp = e36.rp
torch.set_num_threads(2)
TASK = e36.TASK


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def balanced_centers(y, centers, seed):
    rng = np.random.default_rng(3700 + seed)
    groups = [np.asarray([i for i in centers if y[i] == c], dtype='int64') for c in np.unique(y)]
    size = min(map(len, groups))
    return np.concatenate([rng.choice(g, size=size, replace=False) for g in groups])


def hard_pair_rows(features, labels, centers):
    """Equal positive/negative rows per center; keep difficult pairs."""
    rows_x, rows_y, used = [], [], []
    for i in centers:
        pos = np.flatnonzero(labels[i] == 1)
        neg = np.flatnonzero(labels[i] == 0)
        m = min(len(pos), len(neg))
        if not m:
            continue
        # difficult positives have low raw cosine; difficult negatives have high raw cosine
        pos = pos[np.argsort(features[i, pos, 0], kind='stable')[:m]]
        neg = neg[np.argsort(-features[i, neg, 0], kind='stable')[:m]]
        rows_x.extend((features[i, pos], features[i, neg]))
        rows_y.extend((np.ones(m, dtype='int64'), np.zeros(m, dtype='int64')))
        used.append(int(i))
    if not rows_x:
        raise RuntimeError('No centers contain both positive and negative candidates')
    return np.concatenate(rows_x), np.concatenate(rows_y), np.asarray(used, dtype='int64')


def ranking_rows(features, labels, centers):
    """Pairwise within-center differences, with symmetric labels."""
    rows_x, rows_y, used = [], [], []
    for i in centers:
        pos = np.flatnonzero(labels[i] == 1)
        neg = np.flatnonzero(labels[i] == 0)
        m = min(len(pos), len(neg))
        if not m:
            continue
        pos = pos[np.argsort(features[i, pos, 0], kind='stable')[:m]]
        neg = neg[np.argsort(-features[i, neg, 0], kind='stable')[:m]]
        d = features[i, pos] - features[i, neg]
        rows_x.extend((d, -d))
        rows_y.extend((np.ones(m, dtype='int64'), np.zeros(m, dtype='int64')))
        used.append(int(i))
    if not rows_x:
        raise RuntimeError('No centers contain both positive and negative candidates')
    return np.concatenate(rows_x), np.concatenate(rows_y), np.asarray(used, dtype='int64')


def score_pair(model, features):
    return model.predict_proba(features.reshape(-1, features.shape[-1]))[:, 1].reshape(features.shape[:2])


def score_rank(model, features):
    return model.decision_function(features.reshape(-1, features.shape[-1])).reshape(features.shape[:2])


def members_from_scores(scores, pool, threshold):
    order = np.argsort(-scores, axis=1, kind='stable')
    members, counts = [], []
    for i in range(len(pool)):
        row = [int(pool[i, j]) for j in order[i] if scores[i, j] >= threshold][:5]
        if len(row) < 2:
            row = []
        members.append(row)
        counts.append(len(row))
    return members, np.asarray(counts, dtype='int64')


def group_stats(members, center_ids, source_y, center_labels):
    by_class = {}
    selected = 0
    accepted = 0
    for c in np.unique(source_y):
        flags = []
        for local, center in enumerate(center_ids):
            if source_y[center] != c or not members[local]:
                continue
            flags.append(bool(np.all(source_y[np.asarray(members[local])] == source_y[center])))
            selected += len(members[local]); accepted += 1
        by_class[str(int(c))] = float(np.mean(flags)) if flags else 0.0
    return by_class, selected, accepted


def source_threshold(scores, pool, pair_y, cal_centers, source_y):
    values = scores[cal_centers].ravel()
    thresholds = np.unique(np.quantile(values, np.linspace(.05, .95, 19)))
    grid = []
    for threshold in thresholds:
        m, counts = members_from_scores(scores[cal_centers], pool[cal_centers], float(threshold))
        per_class, selected, accepted = group_stats(m, cal_centers, source_y, source_y[cal_centers])
        minimum = min(per_class.values())
        grid.append(dict(threshold=float(threshold), per_class_all_same=per_class,
                         minimum_class_all_same=float(minimum), selected_members=int(selected),
                         accepted_centers=int(accepted), accepted_fraction=float((counts > 0).mean())))
    eligible = [x for x in grid if x['minimum_class_all_same'] >= .80 and x['accepted_centers'] > 0]
    chosen = max(eligible, key=lambda x: (x['selected_members'], x['minimum_class_all_same'])) if eligible else max(grid, key=lambda x: (x['minimum_class_all_same'], x['selected_members']))
    return chosen, grid, bool(eligible)


def cardinality_features(scores, pair_features):
    order = np.argsort(-scores, axis=1, kind='stable')
    sorted_scores = np.take_along_axis(scores, order, axis=1)
    sorted_raw = np.take_along_axis(pair_features[:, :, 0], order, axis=1)
    gaps = sorted_scores[:, :-1] - sorted_scores[:, 1:]
    return np.concatenate([sorted_scores, sorted_raw[:, :5], gaps[:, :5]], axis=1), order


def optimal_count(order, pair_y):
    result = np.zeros(len(order), dtype='int64')
    for i, row in enumerate(order):
        k = 0
        for j in row[:5]:
            if pair_y[i, j] != 1:
                break
            k += 1
        result[i] = k if k >= 2 else 0
    return result


def members_from_counts(scores, pool, counts):
    order = np.argsort(-scores, axis=1, kind='stable')
    members = []
    clean = np.asarray([int(k) if int(k) >= 2 else 0 for k in counts], dtype='int64')
    for i, k in enumerate(clean):
        members.append([int(pool[i, j]) for j in order[i, :k]])
    return members, clean


def audit_target(members, counts, target_y, random_members):
    same, random_same = [], []
    all_same, random_all_same = [], []
    for i in np.flatnonzero(counts > 0):
        a = target_y[np.asarray(members[i])] == target_y[i]
        b = target_y[np.asarray(random_members[i])] == target_y[i]
        same.extend(a.tolist()); random_same.extend(b.tolist())
        all_same.append(bool(a.all())); random_all_same.append(bool(b.all()))
    return dict(
        posthoc_member_same=float(np.mean(same)) if same else None,
        posthoc_random_member_same=float(np.mean(random_same)) if random_same else None,
        posthoc_group_all_same=float(np.mean(all_same)) if all_same else None,
        posthoc_random_group_all_same=float(np.mean(random_all_same)) if random_all_same else None,
    )


def run(seed):
    out = ROOT/f'seed{seed}'
    out.mkdir(exist_ok=True)
    final = out/'predictions.npz'
    if final.exists():
        print('ALREADY_COMPLETE', seed, flush=True)
        return
    p, s, t, g, rebuilt = rp.base.data(TASK)
    enc, clf, initial, old = e36.load(seed, g, rebuilt)
    with torch.no_grad():
        sg = enc(g['source_x'], g['source_edges'], 'source', False, 'cpu').numpy()
        sl = enc(g['source_x'], g['source_edges'], 'source', False, 'cpu', use_ppmi=False).numpy()
        tg = enc(g['target_x'], g['target_edges'], 'target', False, 'cpu').numpy()
        tl = enc(g['target_x'], g['target_edges'], 'target', False, 'cpu', use_ppmi=False).numpy()
        source_logits = clf(torch.from_numpy(sg)).numpy()
        target_logits = clf(torch.from_numpy(tg)).numpy()
    assert np.array_equal(target_logits, old['global_logits'])
    source_x = e36.csr(s['x']); target_x = e36.csr(t['x'])
    source_pool = e36.source_pool(source_x, ROOT/'source_pool_top10.npz')
    target_pool = np.load(rp.base.OLD/'prepared'/(p['target']+'_pool.npz'))['pool']
    sf = e36.pair_features(source_x, sg, sl, source_logits, s['edges'], source_pool)
    tf = e36.pair_features(target_x, tg, tl, target_logits, t['edges'], target_pool)
    sy = s['y'].numpy(); ty = t['y'].numpy()
    pair_y = (sy[source_pool] == sy[:, None]).astype('int64')
    train, cal = e36.split_centers(sy, seed)
    balanced_train = balanced_centers(sy, train, seed)

    pair_x, pair_label, pair_used = hard_pair_rows(sf, pair_y, balanced_train)
    pair_model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000, random_state=seed))
    pair_model.fit(pair_x, pair_label)
    pair_source_scores = score_pair(pair_model, sf)
    pair_target_scores = score_pair(pair_model, tf)
    pair_choice, pair_grid, pair_rule = source_threshold(pair_source_scores, source_pool, pair_y, cal, sy)

    rank_x, rank_label, rank_used = ranking_rows(sf, pair_y, balanced_train)
    rank_model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000, random_state=seed))
    rank_model.fit(rank_x, rank_label)
    rank_source_scores = score_rank(rank_model, sf)
    rank_target_scores = score_rank(rank_model, tf)
    rank_choice, rank_grid, rank_rule = source_threshold(rank_source_scores, source_pool, pair_y, cal, sy)

    pair_members, pair_counts = members_from_scores(pair_target_scores, target_pool, pair_choice['threshold'])
    rank_members, rank_counts = members_from_scores(rank_target_scores, target_pool, rank_choice['threshold'])

    center_x, source_order = cardinality_features(rank_source_scores, sf)
    count_y = optimal_count(source_order, pair_y)
    sample_class = np.bincount(sy[balanced_train], minlength=int(sy.max())+1)
    sample_count = np.bincount(count_y[balanced_train], minlength=6)
    weight = np.asarray([1/max(1, sample_class[sy[i]])/max(1, sample_count[count_y[i]]) for i in balanced_train])
    card_model = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features='sqrt', random_state=seed, n_jobs=2, class_weight='balanced_subsample')
    card_model.fit(center_x[balanced_train], count_y[balanced_train], sample_weight=weight)
    target_center_x, _ = cardinality_features(rank_target_scores, tf)
    predicted_counts = card_model.predict(target_center_x).astype('int64')
    card_members, card_counts = members_from_counts(rank_target_scores, target_pool, predicted_counts)

    variants = {'balanced_pair': (pair_members, pair_counts), 'within_center_rank': (rank_members, rank_counts), 'cardinality': (card_members, card_counts)}
    logits = {'global_logits': old['global_logits'], 'binary': old['binary'], 'top5': old['top5'], 'e36_learned': np.load(E36/f'seed{seed}/selector_predictions.npz')['learned']}
    audits = {}
    member_payload = {}
    for offset, (name, (members, counts)) in enumerate(variants.items()):
        random_members = e36.matched_random(target_pool, counts, 37000 + seed*10 + offset)
        b, groups, binary_groups = e36.operator(t['edges'], len(ty), members, out/f'{name}_B.npz')
        rb, random_groups, _ = e36.operator(t['edges'], len(ty), random_members, out/f'{name}_matched_B.npz')
        with torch.no_grad():
            logits[name] = rp.base.hyper_logits(enc, clf, b)
            logits[name+'_matched'] = rp.base.hyper_logits(enc, clf, rb)
        audits[name] = dict(accepted_centers=int((counts>0).sum()), accepted_fraction=float((counts>0).mean()), selected_members=int(counts.sum()), member_count_distribution={str(k): int((counts==k).sum()) for k in range(6)}, groups=groups, matched_groups=random_groups, binary_groups=binary_groups, **audit_target(members, counts, ty, random_members))
        member_payload[name+'_counts'] = counts
        member_payload[name] = np.asarray([np.asarray(x, dtype='int64') for x in members], dtype=object)
        member_payload[name+'_matched'] = np.asarray([np.asarray(x, dtype='int64') for x in random_members], dtype=object)

    np.savez_compressed(final, target_y=ty, **logits)
    np.savez_compressed(out/'members.npz', **member_payload)
    cal_pair_true = pair_y[cal].ravel()
    audit = dict(seed=seed, initial_hash=initial, source_indices_sha256=rp.base.m.tensor_hash(s['indices']), balanced_train_centers=len(balanced_train), pair_used_centers=len(pair_used), rank_used_centers=len(rank_used), source_candidate_positive_rate=float(pair_y.mean()), pair_calibration_auc=float(roc_auc_score(cal_pair_true, pair_source_scores[cal].ravel())), pair_calibration_ap=float(average_precision_score(cal_pair_true, pair_source_scores[cal].ravel())), pair_threshold=pair_choice, pair_threshold_grid=pair_grid, pair_rule_satisfied=pair_rule, rank_calibration_auc=float(roc_auc_score(cal_pair_true, rank_source_scores[cal].ravel())), rank_calibration_ap=float(average_precision_score(cal_pair_true, rank_source_scores[cal].ravel())), rank_threshold=rank_choice, rank_threshold_grid=rank_grid, rank_rule_satisfied=rank_rule, source_optimal_count_distribution={str(k): int((count_y==k).sum()) for k in range(6)}, target_predicted_count_distribution={str(k): int((card_counts==k).sum()) for k in range(6)}, variants=audits, target_labels_usage='final reporting audit only', run_sha256=sha(__file__))
    (out/'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print('COMPLETE', seed, {k: round(v['accepted_fraction'], 4) for k,v in audits.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, choices=[0,1,2], required=True)
    run(parser.parse_args().seed)
