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
sy = g["source_y"].numpy()
tail = np.bincount(sy) < len(sy) / 5
rows, classes = [], []
hashes = {}
for recipe in ("CE_CB", "full"):
    for placement in ("none", "source", "target", "both"):
        name = placement + "_" + recipe
        data = np.load(ROOT / (name + ".npz"))
        assert np.array_equal(data["source_indices"], indices)
        audit = json.loads((ROOT / (name + "_audit.json")).read_text())
        hashes[name] = audit
        assert [row["epoch"] for row in audit["history"]] == list(range(201, 206))
        for stage, key in (("before", "before"), ("after", "p")):
            p = data[key]
            assert np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1, atol=1e-6)
            cm = np.bincount(y * 5 + p.argmax(1), minlength=25).reshape(5, 5)
            tp = cm.diagonal()
            recall = tp / cm.sum(1)
            precision = np.divide(tp, cm.sum(0), out=np.zeros(5), where=cm.sum(0) > 0)
            f1 = 2 * tp / (cm.sum(0) + cm.sum(1))
            rows.append(dict(recipe=recipe, placement=placement, stage=stage, accuracy=tp.sum()/len(y), macro=f1.mean(), tail=recall[tail].mean(), worst=recall.min(), max_prediction=cm.sum(0).max()/len(y)))
            for c in range(5):
                classes.append(dict(recipe=recipe, placement=placement, stage=stage, c=c, precision=precision[c], recall=recall[c], f1=f1[c], support=cm.sum(1)[c], predicted=cm.sum(0)[c]))
assert len({a["initial"] for a in hashes.values()}) == 1
assert hashes["none_CE_CB"]["final"] == hashes["target_CE_CB"]["final"]
assert hashes["source_CE_CB"]["final"] == hashes["both_CE_CB"]["final"]
df = pd.DataFrame(rows)
pc = pd.DataFrame(classes)
df.to_csv(ROOT / "metrics.csv", index=False)
pc.to_csv(ROOT / "classes.csv", index=False)
after = df[df.stage == "after"].copy()
effects = []
for recipe in ("CE_CB", "full"):
    baseline = after[(after.recipe == recipe) & (after.placement == "none")].iloc[0]
    for row in after[after.recipe == recipe].itertuples():
        before = df[(df.recipe == recipe) & (df.placement == row.placement) & (df.stage == "before")].iloc[0]
        effects.append(dict(recipe=recipe, placement=row.placement, macro_vs_baseline_pp=100*(row.macro-baseline["macro"]), tail_vs_baseline_pp=100*(row.tail-baseline["tail"]), macro_adaptation_pp=100*(row.macro-before["macro"])))
pd.DataFrame(effects).to_csv(ROOT / "effects.csv", index=False)
fig, axes = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
for ax, key in zip(axes[0], ("macro", "tail")):
    (after.pivot(index="placement", columns="recipe", values=key)*100).plot.bar(ax=ax, rot=0, title="After five updates: " + key + " (%)")
for ax, recipe in zip(axes[1], ("CE_CB", "full")):
    selected = df[df.recipe == recipe]
    (selected.pivot(index="placement", columns="stage", values="macro")*100).plot.bar(ax=ax, rot=0, title=recipe + " before/after")
fig.savefig(ROOT / "comparison.png", dpi=150)
plt.close(fig)
fig, axes = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
for j, recipe in enumerate(("CE_CB", "full")):
    for i, key in enumerate(("recall", "predicted")):
        pc[(pc.recipe == recipe) & (pc.stage == "after")].pivot(index="c", columns="placement", values=key).plot.bar(ax=axes[i, j], rot=0, title=recipe + " " + key)
fig.savefig(ROOT / "classes.png", dpi=150)
plt.close(fig)
group_rows = []
for side in ("source", "target"):
    neighbors = np.load(ROOT / (side + "_groups.npz"))["neighbors"]
    labels = sy if side == "source" else y
    assert (neighbors != np.arange(len(neighbors))[:, None]).all()
    for c in range(5):
        ids = np.flatnonzero(labels == c)
        group_rows.append(dict(side=side, c=c, count=len(ids),same_neighbor_fraction=np.mean(labels[neighbors[ids]] == c)))
pd.DataFrame(group_rows).to_csv(ROOT / "groups.csv", index=False)
lines = ["# E29 强基线超图接入条件", "2026-11-20。ACM→Citation、IF20、seed0。全部从E22完整损失无超图第200轮检查点出发，恢复相同Adam与随机状态，续训201—205轮。原输入余弦Top5，原二元边保留，两域同一规则。源域或目标域采用25%超图表示。两损失为CE+CB及CE+CB+CD。目标标签仅固定前后评价及事后审计。", "## 固定末轮成绩", "|损失|接入位置|Accuracy %|Macro-F1 %|尾类召回 %|", "|---|---|---:|---:|---:|"]
for row in after.itertuples():
    lines.append(f"|{row.recipe}|{row.placement}|{row.accuracy*100:.2f}|{row.macro*100:.2f}|{row.tail*100:.2f}|")
lines.extend(["## 配对效应", pd.DataFrame(effects).to_string(index=False), "## 逐类失败分析"])
for recipe in ("CE_CB", "full"):
    for placement in ("none", "source", "target", "both"):
        selected = pc[(pc.recipe == recipe) & (pc.placement == placement) & (pc.stage == "after")]
        lines.append(recipe + " " + placement + "逐类召回 " + "/".join(f"{v*100:.2f}" for v in selected.recall) + "%。")
lines.extend(["## 核验和边界", "源超图新路径与E22源路径逐元素一致，初始无超图目标概率逐元素重放E22。八组初始参数一致。CE+CB下目标超图不进入损失，对应none/target、source/both的最终参数分别逐位一致，显示额外超图随机流未改变原路径。", "before包含在固定模型上改变目标部署路径的即时效果，after再包含五次训练效果；这是接入干预，尚不能替代从头完整训练的最终结论。CE+CB组也从完整损失训练200轮状态出发。单方向单种子，无显著性结论。共同起点的75.41%与短程弱起点实验不同。目标标签不构群、不选参数；相似度不保证同类，高阶表达独有性尚未证明。未提交Git。"])
(ROOT / "实验结论.md").write_text("\n".join(lines), encoding="utf8")
(ROOT / "verification.json").write_text(json.dumps(dict(completed=8,initial_parameters_matched=True,probabilities_and_metrics=True,CE_CB_target_hyper_parameter_identity=True),indent=2))
print(after.to_string(index=False))
print(pd.DataFrame(effects).to_string(index=False))
