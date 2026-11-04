"""Verify every saved diagnostic checkpoint, then write comparable tables."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from run_multidataset import ROOT, exp, load_prepared

OUT = ROOT/'baseline_diagnosis'
parser = argparse.ArgumentParser()
parser.add_argument('--require-complete', action='store_true')
args = parser.parse_args()
names = {
    'full': '原基线', 'source_only': '关闭对抗与熵', 'no_entropy': '仅关闭熵',
    'no_adversary': '仅关闭对抗', 'identity_source_only': '仅源监督、无图传播',
    'local_source_only': '仅源监督、仅局部图', 'no_mean_source_only': '仅源监督、移除均值惩罚',
    'no_mean_full': '完整适应、移除均值惩罚', 'l2_full': '完整适应、特征L2归一化',
    'l2_source_only': '仅源监督、特征L2归一化', 'soft_adversary': '对抗强度降至0.005',
    'decay_source_only': '仅源监督、增加权重衰减', 'decay_full': '完整适应、增加权重衰减',
    'slow_full': '完整适应、学习率0.001',
    'no_mean_no_entropy': '移除均值惩罚、关闭熵',
    'no_mean_no_adversary': '移除均值惩罚、关闭对抗',
}
rows, timelines = [], []
for path in sorted(OUT.glob('*_if20_seed*.json')):
    result = json.loads(path.read_text(encoding='utf8'))
    y = load_prepared(result['target'])[2]
    saved = np.load(path.with_name(path.stem+'_predictions.npz'))
    assert result['source_index_sha256'] == __import__('hashlib').sha256(saved['source_original_indices'].tobytes()).hexdigest()
    counts = np.array(result['source_counts'])
    for record in result['history']:
        metrics = exp.metrics(saved[f"epoch_{record['epoch']}"], y, len(counts), np.flatnonzero(counts < counts.mean()))
        expected = record['target_metrics_retrospective_only']
        assert abs(metrics['macro_f1'] - expected['macro_f1']) < 1e-12
        assert abs(metrics['accuracy'] - expected['accuracy']) < 1e-12
        assert abs(metrics['balanced_accuracy'] - expected['balanced_accuracy']) < 1e-12
        assert np.allclose(metrics['per_class_recall'], expected['per_class_recall'], atol=1e-12, rtol=0)
        assert metrics['predicted_counts'] == expected['predicted_counts']
        timelines.append(dict(pair=result['source']+'->'+result['target'], seed=result['seed'],
                              setting=result['setting'], epoch=record['epoch'],
                              source_macro_f1=record['source_metrics']['macro_f1']*100,
                              target_macro_f1=metrics['macro_f1']*100,
                              target_max_class_fraction=max(metrics['predicted_counts'])/len(y),
                              target_embedding_norm=record['target_embedding_norm'],
                              domain_ce=record['domain_ce']))
    final = result['history'][-1]
    rows.append(dict(pair=result['source']+'->'+result['target'], seed=result['seed'],
                     setting=result['setting'], source_macro_f1=final['source_metrics']['macro_f1']*100,
                     target_macro_f1=result['metrics']['macro_f1']*100,
                     balanced_accuracy=result['metrics']['balanced_accuracy']*100,
                     target_max_class_fraction=max(result['metrics']['predicted_counts'])/len(y),
                     target_embedding_norm=final['target_embedding_norm'],
                     source_index_sha256=result['source_index_sha256']))
if args.require_complete:
    factorial_settings = ['full', 'source_only', 'no_entropy', 'no_adversary',
                          'no_mean_full', 'no_mean_source_only', 'no_mean_no_entropy', 'no_mean_no_adversary']
    expected_runs = {(pair, 200, setting) for pair in ['acm->citation', 'dblp->acm'] for setting in factorial_settings}
    observed_runs = {(r['pair'], r['seed'], r['setting']) for r in rows}
    assert expected_runs <= observed_runs, sorted(expected_runs-observed_runs)
    for pair in ['acm->citation', 'dblp->acm']:
        hashes = {r['source_index_sha256'] for r in rows if r['pair'] == pair and r['seed'] == 200}
        assert len(hashes) == 1
for name, data in [('summary.csv', rows), ('training_trajectories.csv', timelines)]:
    if data:
        with (OUT/name).open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
lines = ['# 新数据基线退化：受控诊断', '',
         '所有主对照固定IF20、种子200、同一源域节点、200轮末轮。目标类别只在训练完成后用于评价；中间轮次是事后诊断，不用于早停或选参。',
         '原基线在两个代表方向精确复跑，最终节点预测一致率均100%。原实验与共享训练代码未覆盖。', '',
         '|方向|种子|设置|源训练Macro-F1（%）|目标Macro-F1（%）|目标BAcc（%）|目标最大预测类占比（%）|',
         '|---|---:|---|---:|---:|---:|---:|']
for row in rows:
    lines.append(f"|{row['pair']}|{row['seed']}|{names.get(row['setting'],row['setting'])}|{row['source_macro_f1']:.2f}|{row['target_macro_f1']:.2f}|{row['balanced_accuracy']:.2f}|{row['target_max_class_fraction']*100:.2f}|")
lines += ['', '## 诊断边界', '',
          '- 表内源指标是训练集拟合度，不是源域泛化成绩。',
          '- 仅一个种子时不能声称稳定提升；后续增加的种子属于诊断复核。',
          '- 移除损失与特征归一化等属于探索性消融，不能依据目标结果选出配置后当成独立测试成绩。',
          '- 无图传播与仅局部图改变了编码形式；线性探针不是参数量匹配消融。',
          '- ASN三域单标签子集与旧UDAGCN六类数据是不同基准，不能将差值解释为单一数据因素。', '',
          '输入、图同配性与算子审计：input_operator_audit.json。图传播线性探针：local_graph_feature_probe.json。',
          '每个JSON及对应预测NPZ可复算；本脚本已独立复算所有已保存轮次的目标Macro-F1与预测类计数。', '']
lines += ['## 已确认的问题与解释', '',
          '1. 继承的权重均值项不是L2正则。最小化正系数乘权重均值，会把权重持续推向负值。仅源监督时，源域未出现的特征列没有分类梯度，均值项仍通过Adam更新对应权重。',
          '新数据W1共有867200个元素，单个元素的均值项梯度约3.459e-9。按默认Adam epsilon=1e-8、lr=0.003，200次更新使这些权重整体偏移约-0.1542，而初始化范围只有约±0.02948。恒定梯度模拟与解析值误差约1.04e-7。',
          'ACM→Citation有1204列源域未出现；这些列占目标特征总质量约17.32%。DBLP→ACM有2363列，占约29.87%。这使非负目标特征经过首层时得到额外负贡献，能被ReLU截断。该精确梯度分析仅适用于无对抗、无熵、无权重衰减的源监督对照；完整适应还会产生目标梯度。',
          '只移除均值项，源监督ACM→Citation的末轮Macro-F1从14.91升至28.37，DBLP→ACM从8.66升至31.61。后者目标表征平均范数末轮从约0.18恢复至约8.59，支持这一实现项确实造成了后期退化。详见mean_penalty_mechanism.json和训练轨迹图。', '',
          '2. 目标熵最小化在当前不平衡设置下会放大类别集中。移除均值项后，从源监督设置单独加入熵损失，ACM→Citation从28.37降至8.06，DBLP→ACM从31.61降至8.38。预测几乎全部集中到源域最多的类别1；低熵并不等于识别正确。', '',
          '3. 域对抗具有明显方向依赖。移除均值项且关闭熵时，单独加入对抗，ACM→Citation从28.37变成38.45，DBLP→ACM却从31.61降至8.38。当前固定强度的总体域对抗无法保证类别层面的正确迁移。是否由类先验差异或具体结构差异触发，尚未做进一步因果分解。', '',
          '4. 图包含可迁移信息。固定源监督线性探针使用两层局部图传播后的特征，六方向Macro-F1约37.31%–42.46%，平均39.89%。这支持图中存在有效信号，但该探针不与神经网络匹配参数量、正则或优化方式，不能据此断言传播模块完全无问题。', '',
          '## 新旧数据差异与后续修正顺序', '',
          '输入审计未发现非有限特征、负传播权重或异常行和。新三域完整图边同类比例约82.10%–88.37%；采样源域孤立节点约14.43%–20.61%，目标约0.11%–1.34%。',
          '新DBLP→ACM的目标特征中，源采样图未见列贡献约29.87%质量；旧六类版本对应值约5.83%。新数据更暴露了未见特征权重漂移的弱点。这是不同数据版本的描述性对比，不是只改变一个因素的实验，不能解释全部退化。',
          '修正顺序：移除错误的均值惩罚，独立验证标准权重衰减；建立可信的源监督图模型参照；分别验证域对抗和熵项，再考虑强度、预热及类别平衡机制。特征L2归一化、权重衰减和减小对抗强度目前只是可运行选项，本轮没有运行验证，不应称为已证实有效。',
          '当前结果属于两个代表方向、单种子的诊断；主因交互已定位，但不能称为已获得稳定修复的GDA基线。修正配置需在其他方向、种子复核后再与超图公平比较。旧结果保留为旧配置的结果，不能直接把此前新数据上超图的负效果解释为超图思想无效。', '']
(OUT/'受控对照结果.md').write_text('\n'.join(lines), encoding='utf8')
print('VERIFIED', len(rows), 'runs;', len(timelines), 'checkpoints')
print('\n'.join(lines[:len(rows)+8]))
