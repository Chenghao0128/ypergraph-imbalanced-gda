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
TASKS = ["airport_usa_to_airport_europe", "twitch_es_to_twitch_de"]
VARIANTS = ["continue_baseline", "joint_binary", "joint_top5"]
METHODS = ["global_logits", "binary", "top5"]
PRIMARY = {
    "continue_baseline": "global_logits",
    "joint_binary": "binary",
    "joint_top5": "top5",
}
LABEL = {
    "continue_baseline": "Original-loss continuation",
    "joint_binary": "Binary-edge joint training",
    "joint_top5": "Top5-hyperedge joint training",
}


rows, class_rows, protocol_rows = [], [], []
for task in TASKS:
    for variant in VARIANTS:
        for seed in range(3):
            out_dir = ROOT / task / f"{variant}_seed{seed}"
            data = np.load(out_dir / "outputs.npz")
            y = data["target_y"].astype(int)
            k = data["global_logits"].shape[1]
            protocol = json.loads((out_dir / "protocol.json").read_text(encoding="utf-8"))
            protocol_rows.append(protocol)
            assert protocol["task"] == task and protocol["seed"] == seed
            assert protocol["variant"] == variant and protocol["epochs"] == 50
            assert protocol["target_labels_usage"] == "final evaluation only"
            for method in METHODS:
                logits = data[method].astype(np.float64)
                assert logits.shape == (len(y), k) and np.isfinite(logits).all()
                prob = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
                assert np.allclose(prob.sum(axis=1), 1.0, atol=1e-10)
                pred = prob.argmax(axis=1)
                cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
                precision, recall, f1, support = precision_recall_fscore_support(
                    y, pred, labels=np.arange(k), zero_division=0
                )
                accuracy = cm.trace() / len(y)
                macro = f1.mean()
                assert abs(accuracy - accuracy_score(y, pred)) < 1e-12
                assert abs(macro - f1_score(y, pred, average="macro", zero_division=0)) < 1e-12
                tail_class = int(np.argmin(np.bincount(y, minlength=k)))
                rows.append(
                    dict(
                        task=task,
                        variant=variant,
                        seed=seed,
                        method=method,
                        primary=method == PRIMARY[variant],
                        accuracy=accuracy,
                        macro_f1=macro,
                        tail_class=tail_class,
                        tail_recall=recall[tail_class],
                        tail_f1=f1[tail_class],
                        max_prediction_fraction=cm.sum(axis=0).max() / len(y),
                    )
                )
                for c in range(k):
                    class_rows.append(
                        dict(
                            task=task,
                            variant=variant,
                            seed=seed,
                            method=method,
                            primary=method == PRIMARY[variant],
                            class_id=c,
                            precision=precision[c],
                            recall=recall[c],
                            f1=f1[c],
                            support=int(support[c]),
                            predicted=int(cm[:, c].sum()),
                        )
                    )

df = pd.DataFrame(rows)
pc = pd.DataFrame(class_rows)
protocols = pd.DataFrame(protocol_rows)
df.to_csv(ROOT / "metrics_seedwise.csv", index=False)
pc.to_csv(ROOT / "classes_seedwise.csv", index=False)
protocols.to_csv(ROOT / "protocols.csv", index=False)

# Protocol identity must be paired within every task/seed.
identity_checks = []
for (task, seed), group in protocols.groupby(["task", "seed"]):
    identity_checks.append(
        dict(
            task=task,
            seed=int(seed),
            same_initial_hash=group.initial_hash.nunique() == 1,
            same_source_indices=group.source_indices_sha256.nunique() == 1,
            same_run_code=group.run_sha256.nunique() == 1,
            all_lr_0001=np.allclose(group.lr.astype(float), 0.001),
        )
    )
identity = pd.DataFrame(identity_checks)
assert identity.drop(columns=["task", "seed"]).to_numpy().all()
identity.to_csv(ROOT / "identity_checks.csv", index=False)

agg = (
    df.groupby(["task", "variant", "method", "primary"], as_index=False)
    .agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        tail_recall_mean=("tail_recall", "mean"),
        tail_recall_std=("tail_recall", "std"),
        tail_f1_mean=("tail_f1", "mean"),
        tail_f1_std=("tail_f1", "std"),
        max_prediction_fraction_mean=("max_prediction_fraction", "mean"),
    )
)
agg.to_csv(ROOT / "metrics_three_seed.csv", index=False)

effects = []
for task in TASKS:
    for seed in range(3):
        q = df[(df.task == task) & (df.seed == seed)]
        def value(variant, method, col="macro_f1"):
            return float(q[(q.variant == variant) & (q.method == method)].iloc[0][col])
        effects.append(
            dict(
                task=task,
                seed=seed,
                top5_train_vs_binary_train_pp=100 * (
                    value("joint_top5", "top5") - value("joint_binary", "binary")
                ),
                top5_train_vs_continuation_pp=100 * (
                    value("joint_top5", "top5") - value("continue_baseline", "global_logits")
                ),
                binary_train_vs_continuation_pp=100 * (
                    value("joint_binary", "binary") - value("continue_baseline", "global_logits")
                ),
                top5_inference_vs_own_binary_pp=100 * (
                    value("joint_top5", "top5") - value("joint_top5", "binary")
                ),
                top5_train_tail_recall_vs_binary_train_pp=100 * (
                    value("joint_top5", "top5", "tail_recall")
                    - value("joint_binary", "binary", "tail_recall")
                ),
            )
        )
effects = pd.DataFrame(effects)
effects.to_csv(ROOT / "paired_effects.csv", index=False)

# Main plot: only predeclared formal evaluation paths.
primary = agg[agg.primary].copy()
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
for ax, task in zip(axes, TASKS):
    q = primary[primary.task == task].set_index("variant").reindex(VARIANTS)
    x = np.arange(len(q))
    colors = ["#7f8c8d", "#4c78a8", "#f58518"]
    ax.bar(x, 100 * q.macro_f1_mean, yerr=100 * q.macro_f1_std, capsize=4, color=colors)
    ax.set_xticks(x, ["Continuation", "Binary", "Top5"])
    ax.set_ylabel("Target Macro-F1 (%)")
    ax.set_title(task.replace("_", " "))
    ax.grid(axis="y", alpha=0.25)
fig.savefig(ROOT / "primary_comparison.png", dpi=180)
plt.close(fig)

# Cross-path audit: separates training effect from inference path effect.
fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout="constrained")
for ax, task in zip(axes, TASKS):
    q = agg[agg.task == task]
    x = np.arange(len(VARIANTS))
    width = 0.24
    for j, method in enumerate(METHODS):
        z = q[q.method == method].set_index("variant").reindex(VARIANTS)
        ax.bar(x + (j - 1) * width, 100 * z.macro_f1_mean, width, label=method.replace("_logits", ""))
    ax.set_xticks(x, ["Continuation", "Binary train", "Top5 train"])
    ax.set_ylabel("Target Macro-F1 (%)")
    ax.set_title(task.replace("_", " "))
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
fig.savefig(ROOT / "cross_path_comparison.png", dpi=180)
plt.close(fig)

# Per-class recall on formal paths.
fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
for ax, task in zip(axes, TASKS):
    q = pc[(pc.task == task) & pc.primary].groupby(["variant", "class_id"], as_index=False).recall.mean()
    classes = sorted(q.class_id.unique())
    x = np.arange(len(classes))
    width = 0.8 / len(VARIANTS)
    for j, variant in enumerate(VARIANTS):
        z = q[q.variant == variant].set_index("class_id").reindex(classes)
        ax.bar(x + (j - 1) * width, z.recall, width, label=LABEL[variant])
    ax.set_xticks(x, classes)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Class")
    ax.set_ylabel("Recall")
    ax.set_title(task.replace("_", " ") + " / per-class recall")
    ax.legend(fontsize=8)
fig.savefig(ROOT / "class_recall.png", dpi=180)
plt.close(fig)

# Prediction concentration is a direct collapse diagnostic.
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
for ax, task in zip(axes, TASKS):
    q = df[(df.task == task) & df.primary]
    for variant, marker in zip(VARIANTS, ["o", "s", "^"]):
        z = q[q.variant == variant].sort_values("seed")
        ax.plot(z.seed, 100 * z.max_prediction_fraction, marker=marker, label=LABEL[variant])
    ax.set_xticks([0, 1, 2])
    ax.set_xlabel("Seed")
    ax.set_ylabel("Largest predicted class (%)")
    ax.set_title(task.replace("_", " ") + " / prediction concentration")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
fig.savefig(ROOT / "prediction_distribution.png", dpi=180)
plt.close(fig)

# Loss curves are descriptive only; target labels never choose an endpoint.
fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
for ax, task in zip(axes, TASKS):
    for variant, color in zip(VARIANTS, ["#7f8c8d", "#4c78a8", "#f58518"]):
        for seed in range(3):
            history = json.loads((ROOT / task / f"{variant}_seed{seed}" / "history.json").read_text())
            ax.plot(
                [r["epoch"] for r in history],
                [r["loss"] for r in history],
                color=color,
                alpha=0.45,
                label=LABEL[variant] if seed == 0 else None,
            )
    ax.set_xlabel("Fixed continuation epoch")
    ax.set_ylabel("Training loss")
    ax.set_title(task.replace("_", " "))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
fig.savefig(ROOT / "training_curves.png", dpi=180)
plt.close(fig)

verification = {
    "run_directories": 18,
    "evaluated_logit_paths": int(len(df)),
    "per_class_rows": int(len(pc)),
    "all_logits_finite": True,
    "probabilities_sum_to_one": True,
    "sklearn_and_confusion_matrix_recalculation": True,
    "paired_initialization_source_index_and_code_checks": True,
    "fixed_endpoint_epoch": 50,
    "target_labels_usage": "final evaluation and post-hoc audit only",
}
(ROOT / "verification.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8")

def fmt(row, prefix="macro_f1"):
    return f"{100 * row[prefix + '_mean']:.2f} ± {100 * row[prefix + '_std']:.2f}"

lines = [
    "# E43 低学习率跨数据复核结果",
    "",
    "固定从相同E35检查点继续50轮，新Adam学习率0.001；正式结果固定末轮，目标标签仅用于最终评价。",
    "",
    "## 正式路径三种子结果",
    "",
    "|任务|训练方式|正式评价路径|Accuracy (%)|Macro-F1 (%)|尾类召回 (%)|最大预测类占比 (%)|",
    "|---|---|---|---:|---:|---:|---:|",
]
for task in TASKS:
    for variant in VARIANTS:
        r = primary[(primary.task == task) & (primary.variant == variant)].iloc[0]
        lines.append(
            f"|{task}|{LABEL[variant]}|{PRIMARY[variant]}|{fmt(r, 'accuracy')}|{fmt(r)}|"
            f"{fmt(r, 'tail_recall')}|{100 * r.max_prediction_fraction_mean:.2f}|"
        )
lines += [
    "",
    "## 配对Macro-F1差值（百分点）",
    "",
    "|任务|seed|Top5训练−二元训练|Top5训练−普通续训|二元训练−普通续训|Top5推理−同模型二元推理|",
    "|---|---:|---:|---:|---:|---:|",
]
for r in effects.itertuples():
    lines.append(
        f"|{r.task}|{r.seed}|{r.top5_train_vs_binary_train_pp:+.2f}|"
        f"{r.top5_train_vs_continuation_pp:+.2f}|{r.binary_train_vs_continuation_pp:+.2f}|"
        f"{r.top5_inference_vs_own_binary_pp:+.2f}|"
    )
(ROOT / "实验结果.md").write_text("\n".join(lines), encoding="utf-8")

print(primary[["task", "variant", "method", "accuracy_mean", "macro_f1_mean", "macro_f1_std", "tail_recall_mean"]].to_string(index=False))
print("\nPAIRED EFFECTS\n", effects.to_string(index=False))
