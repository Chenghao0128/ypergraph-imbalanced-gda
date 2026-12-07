"""E47D Stage 2: posthoc target evaluation after all Stage 1 predictions are sealed."""
from pathlib import Path
import csv, datetime, hashlib, importlib.util, json, sys
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent; REPO = ROOT.parent; S = ROOT / 'summary'
TASKS = ['acm_to_citation_if20', 'airport_europe_to_airport_usa', 'webkb_cornell_to_webkb_texas', 'twitch_es_to_twitch_de']
LABELS = ['ACM→Citation', 'Airport EU→US', 'WebKB Cornell→Texas', 'Twitch ES→DE']
SEEDS = [0, 1, 2]
VARIANTS = ['baseline', 'binary_edge', 'random5_edge', 'top5_linear', 'top5_node', 'top5_edge']

def now(): return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p, v):
    p = Path(p); assert not p.exists(), str(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2), encoding='utf-8')
def csvwrite(p, rs):
    p = Path(p); assert not p.exists(), str(p)
    with open(p, 'w', encoding='utf-8-sig', newline='') as h:
        w = csv.DictWriter(h, fieldnames=list(rs[0])); w.writeheader(); w.writerows(rs)
def stat(rs, k, scale=100):
    v = np.array([float(r[k]) * scale for r in rs]); return f'{v.mean():.2f}±{v.std(ddof=1):.2f}'

def write_over(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2), encoding='utf-8')

def maybe_csvwrite(p, rs):
    p = Path(p)
    if p.exists(): return
    csvwrite(p, rs)

def execution():
    spec = importlib.util.spec_from_file_location('e47d_run', ROOT / 'run.py')
    return importlib.util.module_from_spec(spec), spec

def evaluate():
    train = read(ROOT / 'training_manifest.json')
    assert train['target_labels_read'] is False and train['units'] == len(TASKS) * len(SEEDS) * len(VARIANTS)
    for fn, h in train['files'].items(): assert sha(ROOT / fn) == h, fn
    module, spec = execution(); spec.loader.exec_module(module)
    e40, rp, mm = module.modules(); mod = module.e47b()
    S.mkdir(exist_ok=True)
    metrics = []; classes = []; dists = []; verify = []; histories = []
    for task, label in zip(TASKS, LABELS):
        unit = torch.load(ROOT / 'prepared_data' / task / 'unit.pt', weights_only=False)
        s, t = unit['source'], unit['target']
        y = t['y'].numpy(); C = int(y.max()) + 1
        for seed in SEEDS:
            for variant in VARIANTS:
                d = ROOT / task / f'{variant}_seed{seed}'; pr = read(d / 'protocol.json'); done = read(d / 'complete.json')
                o = np.load(d / 'predictions_no_target.npz'); sy = o['source_y']
                assert pr['source_indices_sha256'] == hashlib.sha256(o['source_indices'].tobytes()).hexdigest()
                logits = o['target_logits']; assert len(logits) == len(y)
                prob = torch.softmax(torch.tensor(logits), 1).numpy(); pred = prob.argmax(1)
                s2, t2, g, enc, clf, extra, B, anchors, mode = module.setup(task, seed, variant, e40, rp, mod)
                ck = torch.load(d / 'checkpoint_0050.pt', weights_only=False); assert ck['epoch'] == 50
                enc.load_state_dict(ck['encoder']); clf.load_state_dict(ck['classifier']); extra.load_state_dict(ck['extra'])
                enc.eval(); clf.eval(); extra.eval()
                with torch.no_grad():
                    if variant == 'baseline':
                        zt = enc(g['target_x'], g['target_edges'], 'target', False, 'cpu')
                    else:
                        zt = mod.representation(enc, B['target'], 'target', extra, mode)
                    replay = clf(zt).numpy()
                err = float(np.abs(replay - logits).max()); assert err < 1e-6, (task, seed, variant, err)
                assert np.isfinite(prob).all() and np.allclose(prob.sum(1), 1, atol=1e-6)
                p, r, f, support = precision_recall_fscore_support(y, pred, labels=range(C), zero_division=0)
                cm = confusion_matrix(y, pred, labels=range(C))
                tp = cm.diagonal(); mp = np.divide(tp, cm.sum(0), out=np.zeros(C), where=cm.sum(0) > 0)
                mr = tp / cm.sum(1); mf = np.divide(2 * mp * mr, mp + mr, out=np.zeros(C), where=mp + mr > 0)
                assert np.allclose(p, mp) and np.allclose(r, mr) and np.allclose(f, mf)
                assert abs(mf.mean() - f1_score(y, pred, average='macro')) < 1e-12
                tail = int(np.bincount(sy).argmin())
                tail_target_recall = float(r[tail]) if tail < C else float('nan')
                metrics.append(dict(task=task, seed=seed, variant=variant, accuracy=accuracy_score(y, pred), macro_f1=float(f.mean()),
                                    worst_class_recall=float(r.min()), worst_class_f1=float(f.min()), tail_class=tail,
                                    tail_target_recall=tail_target_recall, zero_recall_classes=int((r == 0).sum()),
                                    max_prediction_fraction=float(np.bincount(pred, minlength=C).max() / len(y)),
                                    source_macro_f1=float(f1_score(sy, o['source_logits'].argmax(1), average='macro'))))
                for c in range(C):
                    classes.append(dict(task=task, seed=seed, variant=variant, cls=c, precision=float(p[c]), recall=float(r[c]),
                                        f1=float(f[c]), support=int(support[c])))
                    dists.append(dict(task=task, seed=seed, variant=variant, cls=c, true_fraction=float((y == c).mean()),
                                      predicted_fraction=float((pred == c).mean())))
                verify.append(dict(task=task, seed=seed, variant=variant, softmax_max_sum_error=float(np.abs(prob.sum(1) - 1).max()),
                                   manual_sklearn_match=True, checkpoint_replay_max_error=err, confusion_matrix=cm.tolist(),
                                   checkpoint_sha256=done['checkpoint_sha256']))
                histories.extend(dict(task=task, seed=seed, variant=variant, **row) for row in read(d / 'history.json'))
                print('EVALUATED_AND_REPLAYED', task, seed, variant, flush=True)
    assert len(metrics) == len(TASKS) * len(SEEDS) * len(VARIANTS)
    paired = []
    comps = [('vs_baseline', 'top5_edge', 'baseline'), ('vs_random5', 'top5_edge', 'random5_edge'),
             ('vs_top5_linear', 'top5_edge', 'top5_linear'), ('vs_top5_node', 'top5_edge', 'top5_node')]
    for task in TASKS:
        for seed in SEEDS:
            rs = [m for m in metrics if m['task'] == task and m['seed'] == seed]; by = {m['variant']: m for m in rs}
            for name, a, b in comps:
                paired.append(dict(task=task, seed=seed, comparison=name, variant_a=a, variant_b=b,
                                   macro_f1_difference_pp=100 * (by[a]['macro_f1'] - by[b]['macro_f1']),
                                   worst_class_recall_difference_pp=100 * (by[a]['worst_class_recall'] - by[b]['worst_class_recall']),
                                   max_prediction_fraction_difference_pp=100 * (by[a]['max_prediction_fraction'] - by[b]['max_prediction_fraction'])))
    means = []
    for task in TASKS:
        for variant in VARIANTS:
            rs = [m for m in metrics if m['task'] == task and m['variant'] == variant]; row = dict(task=task, variant=variant, n=len(rs))
            for key in ['accuracy', 'macro_f1', 'worst_class_recall', 'worst_class_f1', 'tail_target_recall', 'max_prediction_fraction', 'source_macro_f1']:
                v = np.array([r[key] for r in rs]); row[key + '_mean'] = float(v.mean()); row[key + '_sd'] = float(v.std(ddof=1))
            means.append(row)
    for name, rs in [('metrics_seedwise.csv', metrics), ('metrics_three_seed.csv', means), ('classes_seedwise.csv', classes),
                     ('prediction_distribution.csv', dists), ('paired_effects.csv', paired), ('training_history.csv', histories)]:
        maybe_csvwrite(S / name, rs)
    figures(means, classes, dists, paired, histories)
    per_task = {t: {m['variant']: m for m in means if m['task'] == t} for t in TASKS}
    sealed = []
    for task in TASKS:
        for seed in SEEDS:
            by = {m['variant']: m for m in metrics if m['task'] == task and m['seed'] == seed}
            diffs = [100 * (by['top5_edge']['macro_f1'] - by['baseline']['macro_f1']),
                     100 * (by['top5_edge']['macro_f1'] - by['random5_edge']['macro_f1'])]
            sealed.append(dict(task=task, seed=seed, top5_minus_baseline_pp=diffs[0], top5_minus_random5_pp=diffs[1],
                               top5_edge_macro_f1=by['top5_edge']['macro_f1'], baseline_macro_f1=by['baseline']['macro_f1'],
                               max_pred_fraction_top5=by['top5_edge']['max_prediction_fraction']))
    maybe_csvwrite(S / 'single_task_effect.csv', sealed)
    valid = {}
    for task in TASKS:
        rows = [r for r in sealed if r['task'] == task]
        cond1 = np.mean([r['top5_minus_baseline_pp'] for r in rows]) > 0
        cond2 = np.mean([r['top5_minus_random5_pp'] for r in rows]) > 0
        pos_b = sum(r['top5_minus_baseline_pp'] > 0 for r in rows); pos_r = sum(r['top5_minus_random5_pp'] > 0 for r in rows)
        cond3 = pos_b >= 2 and pos_r >= 2
        cond4 = all(r['max_pred_fraction_top5'] < 0.95 for r in rows)
        worst = [m for m in metrics if m['task'] == task and m['variant'] == 'top5_edge']
        base = [m for m in metrics if m['task'] == task and m['variant'] == 'baseline']
        cond5 = bool(np.mean([w['worst_class_recall'] for w in worst]) >= np.mean([b['worst_class_recall'] for b in base]) - 0.02)
        valid[task] = dict(task=task, cond1_above_baseline=bool(cond1), cond2_above_random5=bool(cond2), cond3_two_of_three_pos=bool(cond3),
                           cond4_no_new_collapse=bool(cond4), cond5_worst_class_not_worse=cond5, valid=bool(cond1 and cond2 and cond3 and cond4 and cond5))
    valid_count = sum(v['valid'] for v in valid.values())
    write_over(S / 'verification.json', dict(status='complete', completed_at=now(), tasks=len(TASKS), seeds=len(SEEDS), variants=len(VARIANTS),
                                        runs=len(metrics), epochs_per_run=50, all_probabilities_finite_and_normalized=True,
                                        manual_sklearn_metrics_agree=True, all_checkpoints_replayed=True, target_truth_used_for_selection=False,
                                        training_manifest_sha256=sha(ROOT / 'training_manifest.json'), single_task_validity=valid,
                                        valid_task_count=valid_count, cross_data_universal=valid_count >= 3,
                                        stage2_read_target_truth_after_seal=True, code_sha256=sha(__file__), checks=verify))
    reports(metrics, means, paired, valid, valid_count, sealed)
    print('E47D_STAGE2_COMPLETE', flush=True)
    for t, row in per_task.items():
        print(t, 'top5_edge', f"{row['top5_edge']['macro_f1_mean']:.2f}", 'baseline', f"{row['baseline']['macro_f1_mean']:.2f}",
              'random5_edge', f"{row['random5_edge']['macro_f1_mean']:.2f}")

def figures(means, classes, dists, paired, histories):
    tasks = TASKS; V = VARIANTS
    fig, axes = plt.subplots(1, len(tasks), figsize=(5 * len(tasks), 5), squeeze=False)
    for ax, task, label in zip(axes[0], tasks, LABELS):
        for i, v in enumerate(V):
            rs = [r for r in means if r['task'] == task and r['variant'] == v][0]
            ax.bar(i, 100 * rs['macro_f1_mean'], yerr=100 * rs['macro_f1_sd'], color='#267e95' if v == 'top5_edge' else '#b4bdc7')
        ax.set_xticks(range(len(V)), V, rotation=60, ha='right', fontsize=7); ax.set_title(label); ax.set_ylabel('Macro-F1 (%)'); ax.grid(axis='y', alpha=.2)
    fig.suptitle('E47D-v2 unified E33 backbone, fixed epoch 50'); fig.tight_layout(); fig.savefig(S / 'main_comparison.png', dpi=150); plt.close(fig)
    for kind, key, rs, filename in [('Recall', 'recall', classes, 'class_recall.png'), ('Predicted fraction', 'predicted_fraction', dists, 'prediction_distribution.png')]:
        fig, axes = plt.subplots(1, len(tasks), figsize=(5 * len(tasks), 6), squeeze=False)
        for ax, task, label in zip(axes[0], tasks, LABELS):
            C = 5 if task.startswith(('acm', 'webkb')) else (4 if task.startswith('airport') else 2)
            M = np.array([[np.mean([r[key] for r in rs if r['task'] == task and r['variant'] == v and r['cls'] == c]) for c in range(C)] for v in V])
            im = ax.imshow(M, vmin=0, vmax=1, cmap='YlGnBu', aspect='auto')
            for i in range(len(V)):
                for j in range(C): ax.text(j, i, f'{100*M[i,j]:.0f}', ha='center', va='center', fontsize=7, color='white' if M[i, j] > .55 else 'black')
            ax.set_xticks(range(C), [f'C{c}' for c in range(C)]); ax.set_yticks(range(len(V)), V, fontsize=7); ax.set_title(label + ' — ' + kind)
            fig.colorbar(im, ax=ax, fraction=.04)
        fig.suptitle('Three-seed mean (%) — POSTHOC'); fig.tight_layout(); fig.savefig(S / filename, dpi=150); plt.close(fig)
    names = ['vs_baseline', 'vs_random5', 'vs_top5_linear', 'vs_top5_node']
    fig, axes = plt.subplots(1, len(tasks), figsize=(5 * len(tasks), 5), squeeze=False)
    for ax, task, label in zip(axes[0], tasks, LABELS):
        for i, name in enumerate(names):
            rs = [r for r in paired if r['task'] == task and r['comparison'] == name]
            xs = [r['macro_f1_difference_pp'] for r in rs]
            ax.bar(i, np.mean(xs), yerr=np.std(xs, ddof=1)); ax.scatter([i] * len(xs), xs, c='black', s=10)
        ax.set_xticks(range(len(names)), names, rotation=45, ha='right', fontsize=7); ax.axhline(0, c='black', lw=.7); ax.set_title(label); ax.set_ylabel('top5_edge − control (pp)')
    fig.suptitle('Predeclared paired contrasts — 3 seeds, no significance claim'); fig.tight_layout(); fig.savefig(S / 'paired_effects.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, len(tasks), figsize=(5 * len(tasks), 4), squeeze=False)
    for ax, task, label in zip(axes[0], tasks, LABELS):
        for v in V:
            ax.plot(range(1, 51), [np.mean([r['loss'] for r in histories if r['task'] == task and r['variant'] == v and r['epoch'] == e]) for e in range(1, 51)], label=v, lw=1)
        ax.set_title(label); ax.set_xlabel('Epoch'); ax.set_ylabel('CE+CB+CD'); ax.legend(fontsize=5, ncol=2); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(S / 'training_curves.png', dpi=150); plt.close(fig)

def table(rs):
    ks = list(rs[0]); return '|' + '|'.join(ks) + '|\n|' + '|'.join(['---'] * len(ks)) + '|\n' + ''.join('|' + '|'.join(str(r[k]) for k in ks) + '|\n' for r in rs)

def reports(metrics, means, paired, valid, valid_count, sealed):
    rows = [dict(任务=label, 配置=v, Accuracy=stat([m for m in metrics if m['task'] == t and m['variant'] == v], 'accuracy'),
                 MacroF1=stat([m for m in metrics if m['task'] == t and m['variant'] == v], 'macro_f1'),
                 最弱类召回=stat([m for m in metrics if m['task'] == t and m['variant'] == v], 'worst_class_recall'),
                 尾类目标召回=stat([m for m in metrics if m['task'] == t and m['variant'] == v], 'tail_target_recall'),
                 最大预测类占比=stat([m for m in metrics if m['task'] == t and m['variant'] == v], 'max_prediction_fraction'))
            for t, label in zip(TASKS, LABELS) for v in VARIANTS]
    eff = []
    for t, label in zip(TASKS, LABELS):
        for name in ['vs_baseline', 'vs_random5', 'vs_top5_linear', 'vs_top5_node']:
            rs = [r for r in paired if r['task'] == t and r['comparison'] == name]
            eff.append(dict(任务=label, 对照=name, 差值pp=f"{np.mean([r['macro_f1_difference_pp'] for r in rs]):.2f}",
                            逐种子='/'.join(f"{r['macro_f1_difference_pp']:+.2f}" for r in rs), 正号数=sum(r['macro_f1_difference_pp'] > 0 for r in rs)))
    text = '# E47D 实验结果\n\n日期：2026-12-06/07。统一 E33 重实现骨干；Stage 0 四任务×3seed 200 轮基础；Stage 1 六配置×4任务×3seed 固定 50 轮；预测先封存、Stage 2 统一读目标标签。三种子均值±样本标准差，不作显著性声明。ImGDA 官方 73.92±0.83 与本地 E21 73.26 仅作背景，不进入本表。\n\n' + table(rows) + '\n## 配对效应（top5_edge 减去对照，pp）\n\n' + table(eff) + '\n## 单任务有效性与跨数据\n\n' + table([dict(任务=LABELS[TASKS.index(t)], **{k: v for k, v in valid[t].items() if k != 'task'}) for t in TASKS]) + f'\n\n满足单任务有效标准：{valid_count}/4；4 任务中至少 3 个有效：{"是" if valid_count >= 3 else "否"}。\n'
    (S / '实验结果.md').write_text(text, encoding='utf-8')
    analysis = ['# E47D 实验分析\n\n本批验证冻结候选 top5_edge 在统一 E33 骨干上的跨数据可重复性。Stage 0 与 Stage 1 全程不读目标标签；Stage 2 才读取。\n\n## 事实（目标 Macro-F1%，三种子均值±标准差）\n']
    for t, label in zip(TASKS, LABELS):
        def v(k):
            rs = [m for m in means if m['task'] == t and m['variant'] == k][0]; return f"{100*rs['macro_f1_mean']:.2f}±{100*rs['macro_f1_sd']:.2f}"
        analysis.append(f"\n### {label}\n\nbaseline {v('baseline')}，binary_edge {v('binary_edge')}，random5_edge {v('random5_edge')}，top5_linear {v('top5_linear')}，top5_node {v('top5_node')}，top5_edge {v('top5_edge')}。\n")
        for name in ['vs_baseline', 'vs_random5', 'vs_top5_linear', 'vs_top5_node']:
            rs = [r for r in paired if r['task'] == t and r['comparison'] == name]
            analysis.append(f"- top5_edge {name}：{np.mean([r['macro_f1_difference_pp'] for r in rs]):+.2f}pp；逐种子" + '/'.join(f"{r['macro_f1_difference_pp']:+.2f}" for r in rs) + '。\n')
    analysis.append('\n## 解释与失败边界\n\n' + ('4 个任务中 ' + str(valid_count) + ' 个满足单任务有效标准。' + ('达到「初步跨数据普适」（≥3）。' if valid_count >= 3 else '未达到跨数据普适；只能称条件性有效或总结失败边界。') + '\n') +
                    '统一 E33 重实现上的 ImGDA 风格基线，不等同论文 73.92±0.83 的公开复现。两/三种子样本有限，不作显著性声明。结构路径关闭源补偿，baseline 保留 PPMI+补偿，差值含路径差异。\n')
    (S / '实验分析.md').write_text(''.join(analysis), encoding='utf-8')
    rec = '# 47D ImGDA基线与Top5超边非线性跨数据验证\n\n2026-12-06/07。Stage 0 统一 E33 重实现补齐四任务×3seed 200 轮基础；Stage 1 六配置×4任务×3seed 固定 50 轮；Stage 2 封存后统一评价。\n\n' + table(rows) + f'\n满足单任务有效标准 {valid_count}/4；跨数据普适（≥3）：{"是" if valid_count >= 3 else "否"}。完整分析见[实验分析](summary/实验分析.md)，结果见[实验结果](summary/实验结果.md)，核验见[verification](summary/verification.json)。未提交/推送 Git。\n'
    rp = REPO / '实验记录' / '47D_ImGDA基线与Top5超边非线性跨数据验证.md'; rp.write_text(rec, encoding='utf-8')

if __name__ == '__main__':
    evaluate()
