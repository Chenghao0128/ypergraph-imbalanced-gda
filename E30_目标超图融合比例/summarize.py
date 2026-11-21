from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(next(ROOT.parent.glob("E22_*"))))
import common as m

g, indices, _, _ = m.load_data()
y = g["target_y"].numpy()
tail = np.bincount(g["source_y"].numpy()) < len(g["source_y"]) / 5
alphas = [0., .1, .25, .5, 1.]
rows, classes, hashes = [], [], []
for alpha in alphas:
    name = f"alpha_{alpha:g}"
    data = np.load(ROOT / (name + ".npz"))
    fixed = np.load(ROOT / ("fixed_" + name + ".npz"))["p"]
    assert np.array_equal(data["source_indices"], indices)
    audit = json.loads((ROOT / (name + "_audit.json")).read_text())
    hashes.append(audit["initial"])
    for stage, p in (("before200", data["before"]), ("fixed205", fixed), ("trained205", data["p"])):
        assert p.shape == (len(y), 5)
        assert np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1, atol=1e-6)
        cm = np.bincount(y * 5 + p.argmax(1), minlength=25).reshape(5, 5)
        tp = cm.diagonal()
        recall = tp / cm.sum(1)
        precision = np.divide(tp, cm.sum(0), out=np.zeros(5), where=cm.sum(0) > 0)
        f1 = 2 * tp / (cm.sum(0) + cm.sum(1))
        rows.append(dict(alpha=alpha, stage=stage, accuracy=tp.sum()/len(y), macro=f1.mean(), tail=recall[tail].mean(), worst=recall.min(), max_prediction=cm.sum(0).max()/len(y)))
        for c in range(5):
            classes.append(dict(alpha=alpha, stage=stage, c=c, precision=precision[c], recall=recall[c], f1=f1[c], support=cm.sum(1)[c], predicted=cm.sum(0)[c]))
assert len(set(hashes)) == 1
old = next(ROOT.parent.glob("E29_*"))
for alpha, name in ((0., "none_full"), (.25, "target_full")):
    actual = np.load(ROOT / f"alpha_{alpha:g}.npz")
    expected = np.load(old / (name + ".npz"))
    assert np.array_equal(actual["p"], expected["p"])
    assert np.array_equal(actual["before"], expected["before"])
df, pc = pd.DataFrame(rows), pd.DataFrame(classes)
df.to_csv(ROOT / "metrics.csv", index=False)
pc.to_csv(ROOT / "classes.csv", index=False)
fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
for ax, key in zip(axes, ("macro", "tail", "accuracy")):
    for stage in ("before200", "fixed205", "trained205"):
        part = df[df.stage == stage]
        ax.plot(part.alpha, part[key]*100, "o-", label=stage)
    ax.set_xlabel("Hypergraph weight")
    ax.set_title(key + " (%)")
    ax.legend()
fig.savefig(ROOT / "comparison.png", dpi=150)
plt.close(fig)
fig, axes = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
for j, stage in enumerate(("fixed205", "trained205")):
    for i, key in enumerate(("recall", "predicted")):
        pc[pc.stage == stage].pivot(index="c", columns="alpha", values=key).plot.bar(ax=axes[i, j], rot=0, title=stage + " " + key)
fig.savefig(ROOT / "classes.png", dpi=150)
plt.close(fig)
lines = ["# E30 目标域超图融合比例", "2026-11-20。ACM→Citation、IF20、seed0。沿用E29的原输入余弦Top5目标超图、相同200轮强模型、Adam及随机状态。预设权重0/0.1/0.25/0.5/1。源域均无超图。完整损失CE+CB+CD。", "before200是在共同第200轮权重上改变预测比例；fixed205是在权重0模型续训5轮后，固定该权重改变预测比例；trained205为各比例分别续训相同201—205轮后的结果。目标真值只在固定结束后报告。", "|超图权重|固定205模型Macro-F1 %|独立续训Macro-F1 %|独立续训尾类召回 %|", "|---|---:|---:|---:|"]
for alpha in alphas:
    fixed = df[(df.alpha == alpha) & (df.stage == "fixed205")].iloc[0]
    trained = df[(df.alpha == alpha) & (df.stage == "trained205")].iloc[0]
    lines.append(f"|{alpha:g}|{fixed['macro']*100:.2f}|{trained['macro']*100:.2f}|{trained['tail']*100:.2f}|")
lines.append("## 逐类表现")
for alpha in alphas:
    part = pc[(pc.alpha == alpha) & (pc.stage == "trained205")]
    lines.append(f"权重{alpha:g}召回 " + "/".join(f"{v*100:.2f}" for v in part.recall) + "%。")
lines.extend(["## 核验与局限", "五组初始参数哈希一致，0和0.25的接入前后概率与E29逐元素重放。全部概率、混淆矩阵和逐类指标已核验。", "单方向、单种子、末段5轮敏感性实验。全部权重报告，观察到的最高目标分数不用于选择正式默认权重。尚需按源验证规则确定比例、配对多种子、原二元边及随机成员对照。未提交Git。"])
(ROOT / "实验结论.md").write_text("\n".join(lines), encoding="utf8")
(ROOT / "verification.json").write_text(json.dumps(dict(conditions=5,evaluation_paths=15,initial_parameters_matched=True,E29_alpha0_and_025_exact=True,probabilities_and_metrics=True),indent=2))
print(df.to_string(index=False))
