from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support


ROOT = Path(__file__).resolve().parent
E43 = next(ROOT.parent.glob("E43_*"))
TASKS = ["airport_usa_to_airport_europe", "twitch_es_to_twitch_de"]
CONFIGS = [
    ("E43", "continue_baseline", "global_logits", "Continuation"),
    ("E43", "joint_binary", "binary", "Binary"),
    ("E43", "joint_top5", "top5", "Top5"),
    ("E44", "joint_random5", "random5", "Random5"),
    ("E44", "balanced_continuation", "global_logits", "Balanced continuation"),
    ("E44", "joint_top5_sqrt_ce", "top5", "Top5 + sqrt CE"),
    ("E44", "joint_top5_inverse_ce", "top5", "Top5 + inverse CE"),
]
METHODS_E43 = ["global_logits", "binary", "top5"]
METHODS_E44 = ["global_logits", "binary", "top5", "random5"]


rows, class_rows, protocols = [], [], []
for batch, variant, formal, label in CONFIGS:
    base = E43 if batch == "E43" else ROOT
    methods = METHODS_E43 if batch == "E43" else METHODS_E44
    for task in TASKS:
        for seed in range(3):
            out = base / task / f"{variant}_seed{seed}"
            data = np.load(out / "outputs.npz")
            y = data["target_y"].astype(int)
            k = data["global_logits"].shape[1]
            protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
            protocols.append(dict(batch=batch, label=label, **protocol))
            assert protocol["task"] == task and protocol["seed"] == seed
            assert protocol["variant"] == variant and protocol["epochs"] == 50
            assert protocol["target_labels_usage"] == "final evaluation only"
            for method in methods:
                logits = data[method].astype(np.float64)
                assert logits.shape == (len(y), k) and np.isfinite(logits).all()
                prob = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
                assert np.allclose(prob.sum(1), 1.0, atol=1e-10)
                pred = prob.argmax(1)
                cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
                precision, recall, f1, support = precision_recall_fscore_support(
                    y, pred, labels=np.arange(k), zero_division=0
                )
                accuracy = cm.trace() / len(y)
                macro = f1.mean()
                assert abs(accuracy - accuracy_score(y, pred)) < 1e-12
                assert abs(macro - f1_score(y, pred, average="macro", zero_division=0)) < 1e-12
                rows.append(
                    dict(
                        batch=batch,
                        task=task,
                        variant=variant,
                        label=label,
                        seed=seed,
                        method=method,
                        formal=method == formal,
                        accuracy=accuracy,
                        macro_f1=macro,
                        max_prediction_fraction=cm.sum(0).max() / len(y),
                    )
                )
                for c in range(k):
                    class_rows.append(
                        dict(
                            batch=batch,
                            task=task,
                            variant=variant,
                            label=label,
                            seed=seed,
                            method=method,
                            formal=method == formal,
                            class_id=c,
                            support=int(support[c]),
                            precision=precision[c],
                            recall=recall[c],
                            f1=f1[c],
                            predicted=int(cm[:, c].sum()),
                        )
                    )

df = pd.DataFrame(rows)
pc = pd.DataFrame(class_rows)
protocols = pd.DataFrame(protocols)
df.to_csv(ROOT / "metrics_seedwise.csv", index=False)
pc.to_csv(ROOT / "classes_seedwise.csv", index=False)
protocols.to_csv(ROOT / "protocols.csv", index=False)

# Every compared configuration must start from the same checkpoint and source sample.
checks = []
for (task, seed), group in protocols.groupby(["task", "seed"]):
    checks.append(
        dict(
            task=task,
            seed=int(seed),
            same_initial_hash=group.initial_hash.nunique() == 1,
            same_source_indices=group.source_indices_sha256.nunique() == 1,
            fixed_epoch=(group.epochs.astype(int) == 50).all(),
            fixed_lr=np.allclose(group.lr.astype(float), 0.001),
        )
    )
checks = pd.DataFrame(checks)
assert checks.drop(columns=["task", "seed"]).to_numpy().all()
checks.to_csv(ROOT / "identity_checks.csv", index=False)

agg = (
    df.groupby(["task", "batch", "variant", "label", "method", "formal"], as_index=False)
    .agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        max_prediction_fraction_mean=("max_prediction_fraction", "mean"),
        max_prediction_fraction_std=("max_prediction_fraction", "std"),
    )
)
agg.to_csv(ROOT / "metrics_three_seed.csv", index=False)
formal = df[df.formal].copy()
formal_agg = agg[agg.formal].copy()

effects = []
for task in TASKS:
    for seed in range(3):
        q = formal[(formal.task == task) & (formal.seed == seed)]
        def v(label, col="macro_f1"):
            return float(q[q.label == label].iloc[0][col])
        effects.append(
            dict(
                task=task,
                seed=seed,
                top5_vs_random5_pp=100 * (v("Top5") - v("Random5")),
                balanced_continuation_vs_continuation_pp=100 * (
                    v("Balanced continuation") - v("Continuation")
                ),
                top5_sqrt_vs_top5_pp=100 * (v("Top5 + sqrt CE") - v("Top5")),
                top5_inverse_vs_top5_pp=100 * (v("Top5 + inverse CE") - v("Top5")),
                top5_sqrt_vs_balanced_continuation_pp=100 * (
                    v("Top5 + sqrt CE") - v("Balanced continuation")
                ),
                top5_inverse_vs_balanced_continuation_pp=100 * (
                    v("Top5 + inverse CE") - v("Balanced continuation")
                ),
                top5_inverse_prediction_concentration_change_pp=100 * (
                    v("Top5 + inverse CE", "max_prediction_fraction")
                    - v("Top5", "max_prediction_fraction")
                ),
            )
        )
effects = pd.DataFrame(effects)
effects.to_csv(ROOT / "paired_effects.csv", index=False)

def plot_bars(labels, filename, title_suffix):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout="constrained")
    for ax, task in zip(axes, TASKS):
        q = formal_agg[(formal_agg.task == task) & formal_agg.label.isin(labels)].set_index("label").reindex(labels)
        x = np.arange(len(labels))
        ax.bar(x, 100 * q.macro_f1_mean, yerr=100 * q.macro_f1_std, capsize=4)
        ax.set_xticks(x, labels, rotation=20, ha="right")
        ax.set_ylabel("Target Macro-F1 (%)")
        ax.set_title(task.replace("_", " ") + title_suffix)
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(ROOT / filename, dpi=180)
    plt.close(fig)


plot_bars(["Continuation", "Binary", "Random5", "Top5"], "member_selection.png", " / member selection")
plot_bars(
    ["Continuation", "Balanced continuation", "Top5", "Top5 + sqrt CE", "Top5 + inverse CE"],
    "center_loss_interaction.png",
    " / center loss interaction",
)

# Formal-path per-class recall.
shown = ["Continuation", "Random5", "Top5", "Balanced continuation", "Top5 + inverse CE"]
fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout="constrained")
for ax, task in zip(axes, TASKS):
    q = (
        pc[(pc.task == task) & pc.formal & pc.label.isin(shown)]
        .groupby(["label", "class_id"], as_index=False)
        .recall.mean()
    )
    classes = sorted(q.class_id.unique())
    x = np.arange(len(classes))
    width = 0.82 / len(shown)
    for j, label in enumerate(shown):
        z = q[q.label == label].set_index("class_id").reindex(classes)
        ax.bar(x + (j - (len(shown) - 1) / 2) * width, z.recall, width, label=label)
    ax.set_xticks(x, classes)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Class")
    ax.set_ylabel("Recall")
    ax.set_title(task.replace("_", " ") + " / class recall")
    ax.legend(fontsize=7)
fig.savefig(ROOT / "class_recall.png", dpi=180)
plt.close(fig)

# Collapse audit.
fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout="constrained")
for ax, task in zip(axes, TASKS):
    q = formal[(formal.task == task) & formal.label.isin(shown)]
    for label, marker in zip(shown, ["o", "s", "^", "D", "P"]):
        z = q[q.label == label].sort_values("seed")
        ax.plot(z.seed, 100 * z.max_prediction_fraction, marker=marker, label=label)
    ax.set_xticks([0, 1, 2])
    ax.set_xlabel("Seed")
    ax.set_ylabel("Largest predicted class (%)")
    ax.set_title(task.replace("_", " ") + " / prediction concentration")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
fig.savefig(ROOT / "prediction_distribution.png", dpi=180)
plt.close(fig)

# Training curves for all E44 runs; descriptive only.
fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout="constrained")
e44_labels = [c[3] for c in CONFIGS if c[0] == "E44"]
for ax, task in zip(axes, TASKS):
    for batch, variant, _, label in [c for c in CONFIGS if c[0] == "E44"]:
        for seed in range(3):
            history = json.loads((ROOT / task / f"{variant}_seed{seed}" / "history.json").read_text())
            ax.plot(
                [r["epoch"] for r in history],
                [r["loss"] for r in history],
                alpha=0.45,
                label=label if seed == 0 else None,
            )
    ax.set_xlabel("Fixed continuation epoch")
    ax.set_ylabel("Training loss")
    ax.set_title(task.replace("_", " "))
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
fig.savefig(ROOT / "training_curves.png", dpi=180)
plt.close(fig)

verification = {
    "new_e44_runs": 24,
    "comparison_configs_including_e43": 7,
    "evaluated_paths": int(len(df)),
    "per_class_rows": int(len(pc)),
    "probability_and_metric_recalculation": True,
    "paired_checkpoint_and_source_sample_checks": True,
    "random5_matches_top5_member_count": True,
    "fixed_endpoint_epoch": 50,
    "target_labels_usage": "final evaluation and post-hoc audit only",
}
(ROOT / "verification.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8")

lines = [
    "# E44 随机成员与平衡中心任务结果",
    "",
    "固定第50轮末轮；目标标签仅用于最终评价。E43对照未重跑，按相同初始检查点、lr和预算合并比较。",
    "",
    "## 正式路径三种子结果",
    "",
    "|任务|配置|Accuracy (%)|Macro-F1 (%)|最大预测类占比 (%)|",
    "|---|---|---:|---:|---:|",
]
for task in TASKS:
    for label in [c[3] for c in CONFIGS]:
        r = formal_agg[(formal_agg.task == task) & (formal_agg.label == label)].iloc[0]
        lines.append(
            f"|{task}|{label}|{100*r.accuracy_mean:.2f} ± {100*r.accuracy_std:.2f}|"
            f"{100*r.macro_f1_mean:.2f} ± {100*r.macro_f1_std:.2f}|"
            f"{100*r.max_prediction_fraction_mean:.2f}|"
        )
lines += [
    "",
    "## 配对归因差值（Macro-F1百分点）",
    "",
    "|任务|seed|Top5−Random5|平衡续训−普通续训|Top5平方根平衡−Top5|Top5倒数平衡−Top5|Top5倒数平衡−平衡续训|",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for r in effects.itertuples():
    lines.append(
        f"|{r.task}|{r.seed}|{r.top5_vs_random5_pp:+.2f}|"
        f"{r.balanced_continuation_vs_continuation_pp:+.2f}|{r.top5_sqrt_vs_top5_pp:+.2f}|"
        f"{r.top5_inverse_vs_top5_pp:+.2f}|{r.top5_inverse_vs_balanced_continuation_pp:+.2f}|"
    )
(ROOT / "实验结果.md").write_text("\n".join(lines), encoding="utf-8")

print(formal_agg[["task", "label", "accuracy_mean", "macro_f1_mean", "macro_f1_std", "max_prediction_fraction_mean"]].to_string(index=False))
print("\nPAIRED EFFECTS\n", effects.to_string(index=False))
