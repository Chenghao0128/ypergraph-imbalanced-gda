"""Verify saved predictions and groups, then report all predeclared conditions."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(next(ROOT.parent.glob("E22_*"))))
import common as m

graphs, indices, _, _ = m.load_data()
y = graphs["target_y"].numpy()
sy = graphs["source_y"].numpy()
counts = np.bincount(sy)
tail = counts < counts.mean()
candidates = np.load(ROOT / "candidates.npz")["pool"]
split = np.load(ROOT / "source_split.npz")
assert np.all(split["support"] ^ split["query"])
assert np.array_equal(split["source_indices"], indices)
metrics, classes, groups, hashes = [], [], [], []
methods = ["baseline", "fixed", "uniform", "balanced", "permuted"]
fixed = np.load(ROOT / "fixed_groups.npz")["ranked"][:, :5]
for method in methods:
    data = np.load(ROOT / (method + ".npz"))
    prob = data["p"]
    assert prob.shape == (len(y), 5)
    assert np.isfinite(prob).all() and (prob >= 0).all()
    assert np.allclose(prob.sum(1), 1, atol=1e-6)
    assert np.array_equal(data["source_indices"], indices)
    cm = np.bincount(y * 5 + prob.argmax(1), minlength=25).reshape(5, 5)
    tp = cm.diagonal()
    recall = tp / cm.sum(1)
    precision = np.divide(tp, cm.sum(0), out=np.zeros(5), where=cm.sum(0) > 0)
    f1 = 2 * tp / (cm.sum(0) + cm.sum(1))
    metrics.append(dict(method=method, accuracy=tp.sum()/len(y), macro=f1.mean(), tail=recall[tail].mean(), worst=recall.min(), max_prediction=cm.sum(0).max()/len(y)))
    for c in range(5):
        classes.append(dict(method=method, c=c, source_count=counts[c], precision=precision[c], recall=recall[c], f1=f1[c], target_support=cm.sum(1)[c], predicted=cm.sum(0)[c]))
    hashes.append(json.loads((ROOT / (method + "_audit.json")).read_text())["initial"])
    if method == "baseline":
        continue
    g = np.load(ROOT / (method + "_groups.npz"))
    ranked, sizes = g["ranked"], g["sizes"]
    assert np.array_equal(np.sort(ranked, axis=1), np.sort(candidates, axis=1))
    assert np.all(np.isin(sizes, [5] if method == "fixed" else [3, 4, 5]))
    for c in range(5):
        ids = np.flatnonzero(sy == c)
        members = [ranked[i, :sizes[i]] for i in ids]
        groups.append(dict(method=method, c=c, centers=len(ids), mean_k=sizes[ids].mean(), k3=int(sum(sizes[ids]==3)), k4=int(sum(sizes[ids]==4)), k5=int(sum(sizes[ids]==5)), same_class_fraction=np.mean([np.mean(sy[nodes] == c) for nodes in members]), same_neighbors=np.mean([np.sum(sy[nodes] == c) for nodes in members]), changed_vs_fixed=np.mean([set(ranked[i, :sizes[i]]) != set(fixed[i]) for i in ids])))
assert len(set(hashes)) == 1
balanced = np.load(ROOT / "balanced_groups.npz")
permuted = np.load(ROOT / "permuted_groups.npz")
assert np.array_equal(balanced["ranked"], permuted["ranked"])
assert np.array_equal(np.sort(balanced["sizes"]), np.sort(permuted["sizes"]))
df, pc, ga = pd.DataFrame(metrics), pd.DataFrame(classes), pd.DataFrame(groups)
df.to_csv(ROOT / "metrics.csv", index=False)
pc.to_csv(ROOT / "classes.csv", index=False)
ga.to_csv(ROOT / "groups.csv", index=False)
fig, axes = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
(df.set_index("method")[["macro", "tail"]]*100).plot.bar(ax=axes[0, 0], rot=25, title="Target metrics (%)")
pc.pivot(index="c", columns="method", values="recall").plot.bar(ax=axes[0, 1], rot=0, title="Target recall by class")
pc.pivot(index="c", columns="method", values="predicted").plot.bar(ax=axes[1, 0], rot=0, title="Target prediction counts")
ga.pivot(index="c", columns="method", values="mean_k").plot.bar(ax=axes[1, 1], rot=0, title="Mean neighbor count by source class")
fig.savefig(ROOT / "comparison.png", dpi=150)
plt.close(fig)
fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
for objective in ("uniform", "balanced"):
    trace = pd.DataFrame(json.loads((ROOT / ("selector_" + objective + ".json")).read_text())["trace"])
    axes[0].plot(trace.step, trace.query_loss, label=objective)
    axes[1].plot(trace.step, trace.budget_loss, label=objective)
axes[0].set_title("Source outer objective (different class weighting)")
axes[1].set_title("Soft membership budget error")
for ax in axes:
    ax.legend()
fig.savefig(ROOT / "selector_training.png", dpi=150)
plt.close(fig)
lines = ["# E27 留出风险学习构群", "2026-11-20。ACM→Citation，IF20，seed0。每类源节点中最低度20%作查询集，预训练50轮仅使用其余源标签。候选与原型只使用特征、结构及支持标签。轻量32维冻结表示代理中，支持集训练线性头，查询损失通过一步内层更新学习三个评分权重及阈值。60个固定外层步骤。普通平均/按类平均从同一权重出发。最终规则固定后，各条件均使用全部源标签续训5轮CE+CB。目标真值仅固定结束后评价。", "## 固定末轮成绩", "|方法|Accuracy %|Macro-F1 %|尾类召回 %|", "|---|---:|---:|---:|"]
for row in df.itertuples():
    lines.append(f"|{row.method}|{row.accuracy*100:.2f}|{row.macro*100:.2f}|{row.tail*100:.2f}|")
lines.append("## 构群及失败分析")
for method in methods:
    sub = pc[pc.method == method]
    lines.append(method + "目标逐类召回为 " + "/".join(f"{v*100:.2f}" for v in sub.recall) + "%。")
    if method != "baseline":
        sub = ga[ga.method == method]
        lines.append(f"平均K={np.average(sub.mean_k,weights=sub.centers):.3f}，与固定Top5不同的中心比例={np.average(sub.changed_vs_fixed,weights=sub.centers)*100:.2f}%。")
lines.extend(["## 有效性与边界", "五组起始参数哈希匹配，概率与混淆矩阵复算通过，候选池一致，随机K对照与按类学习组排名相同且K直方图相同。学习组额外使用60步代理优化，代价需作为方法成本报告。", "查询标签用于源域外层训练，并非独立测试标签。所有组最终均有相同源标签访问权限；只有构群规则使用外层查询优化。该查询划分模拟度偏移，不能保证代表真实跨图偏移。", "代理为冻结32维线性头与软关联，部署为离散成员及完整ImGDA编码器，存在代理和硬化误差。成员数约束只是预算，当前未加入专门的尾类可靠覆盖约束。构群只作用源域，目标仍沿全局图分支。单方向单种子短程结果，未进行首创性或高阶独有性证明，未提交Git。"])
(ROOT / "实验结论.md").write_text("\n".join(lines), encoding="utf8")
(ROOT / "verification.json").write_text(json.dumps(dict(conditions=5,paired_initial_parameters=True,candidate_pool_checked=True,permuted_k_histogram=True,run_sha256=hashlib.sha256((ROOT/"run.py").read_bytes()).hexdigest()),indent=2))
print(df.to_string(index=False))
print(ga.to_string(index=False))
