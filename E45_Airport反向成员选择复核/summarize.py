from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support


ROOT = Path(__file__).resolve().parent
TASK = "airport_europe_to_airport_usa"
BASE = ROOT / TASK
CONFIGS = [
    ("base", "global_logits", "Base"),
    ("joint_random5", "random5", "Random5"),
    ("joint_top5", "top5", "Top5"),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


rows, classes, protocols = [], [], []
for variant, formal, label in CONFIGS:
    for seed in range(3):
        out = BASE / f"{variant}_seed{seed}"
        data = np.load(out / "outputs.npz")
        protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
        protocols.append(dict(label=label, **protocol))
        y = data["target_y"].astype(int)
        methods = ["global_logits"] if variant == "base" else ["global_logits", "binary", "random5", "top5"]
        for method in methods:
            logits = data[method].astype(np.float64)
            assert np.isfinite(logits).all()
            probability = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
            assert np.allclose(probability.sum(1), 1.0, atol=1e-10)
            prediction = probability.argmax(1)
            k = logits.shape[1]
            cm = np.bincount(y * k + prediction, minlength=k * k).reshape(k, k)
            precision, recall, f1, support = precision_recall_fscore_support(
                y, prediction, labels=np.arange(k), zero_division=0
            )
            accuracy = cm.trace() / len(y)
            macro = f1.mean()
            assert abs(accuracy - accuracy_score(y, prediction)) < 1e-12
            assert abs(macro - f1_score(y, prediction, average="macro", zero_division=0)) < 1e-12
            rows.append(
                dict(
                    task=TASK,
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
                classes.append(
                    dict(
                        task=TASK,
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
pc = pd.DataFrame(classes)
protocols = pd.DataFrame(protocols)
df.to_csv(ROOT / "metrics_seedwise.csv", index=False)
pc.to_csv(ROOT / "classes_seedwise.csv", index=False)
protocols.to_csv(ROOT / "protocols.csv", index=False)

checks = []
for seed in range(3):
    base_protocol = json.loads((BASE / f"base_seed{seed}" / "protocol.json").read_text())
    base_hash = sha(BASE / f"base_seed{seed}" / "checkpoint_0200.pt")
    random_protocol = json.loads((BASE / f"joint_random5_seed{seed}" / "protocol.json").read_text())
    top5_protocol = json.loads((BASE / f"joint_top5_seed{seed}" / "protocol.json").read_text())
    checks.append(
        dict(
            seed=seed,
            same_initial_hash=base_protocol["initial_hash"] == random_protocol["initial_hash"] == top5_protocol["initial_hash"],
            same_source_indices=base_protocol["source_indices_sha256"] == random_protocol["source_indices_sha256"] == top5_protocol["source_indices_sha256"],
            random_uses_exact_base=random_protocol["base_checkpoint_sha256"] == base_hash,
            top5_uses_exact_base=top5_protocol["base_checkpoint_sha256"] == base_hash,
            fixed_joint_budget=random_protocol["epochs"] == top5_protocol["epochs"] == 50,
        )
    )
checks = pd.DataFrame(checks)
assert checks.drop(columns="seed").to_numpy().all()
checks.to_csv(ROOT / "identity_checks.csv", index=False)

agg = (
    df.groupby(["task", "variant", "label", "method", "formal"], as_index=False)
    .agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        max_prediction_fraction_mean=("max_prediction_fraction", "mean"),
    )
)
agg.to_csv(ROOT / "metrics_three_seed.csv", index=False)
formal = df[df.formal]
formal_agg = agg[agg.formal]

effects = []
for seed in range(3):
    q = formal[formal.seed == seed]
    def value(label):
        return float(q[q.label == label].iloc[0].macro_f1)
    effects.append(
        dict(
            seed=seed,
            top5_vs_random5_pp=100 * (value("Top5") - value("Random5")),
            random5_vs_base_pp=100 * (value("Random5") - value("Base")),
            top5_vs_base_pp=100 * (value("Top5") - value("Base")),
        )
    )
effects = pd.DataFrame(effects)
effects.to_csv(ROOT / "paired_effects.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
q = formal_agg.set_index("label").reindex(["Base", "Random5", "Top5"])
x = np.arange(3)
ax.bar(x, 100 * q.macro_f1_mean, yerr=100 * q.macro_f1_std, capsize=4, color=["#7f8c8d", "#4c78a8", "#f58518"])
ax.set_xticks(x, ["Base", "Random5", "Top5"])
ax.set_ylabel("Target Macro-F1 (%)")
ax.set_title("Airport Europe to USA / reverse direction")
ax.grid(axis="y", alpha=0.25)
fig.savefig(ROOT / "main_comparison.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
q = pc[pc.formal].groupby(["label", "class_id"], as_index=False).recall.mean()
ids = sorted(q.class_id.unique())
x = np.arange(len(ids))
width = 0.25
for j, label in enumerate(["Base", "Random5", "Top5"]):
    z = q[q.label == label].set_index("class_id").reindex(ids)
    ax.bar(x + (j - 1) * width, z.recall, width, label=label)
ax.set_xticks(x, ids)
ax.set_ylim(0, 1.05)
ax.set_xlabel("Class")
ax.set_ylabel("Recall")
ax.set_title("Per-class recall")
ax.legend()
fig.savefig(ROOT / "class_recall.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
for label, marker in zip(["Base", "Random5", "Top5"], ["o", "s", "^"]):
    z = formal[formal.label == label].sort_values("seed")
    ax.plot(z.seed, 100 * z.max_prediction_fraction, marker=marker, label=label)
ax.set_xticks([0, 1, 2])
ax.set_xlabel("Seed")
ax.set_ylabel("Largest predicted class (%)")
ax.set_title("Prediction concentration")
ax.grid(alpha=0.25)
ax.legend()
fig.savefig(ROOT / "prediction_distribution.png", dpi=180)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
for seed in range(3):
    h = json.loads((BASE / f"base_seed{seed}" / "history.json").read_text())
    axes[0].plot([r["epoch"] for r in h], [r["loss"] for r in h], label=f"seed {seed}")
    for variant, label in (("joint_random5", "Random5"), ("joint_top5", "Top5")):
        h = json.loads((BASE / f"{variant}_seed{seed}" / "history.json").read_text())
        axes[1].plot([r["epoch"] for r in h], [r["loss"] for r in h], label=f"{label} s{seed}")
axes[0].set_title("Base training")
axes[1].set_title("Fixed 50-epoch joint training")
for ax in axes:
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training loss")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
fig.savefig(ROOT / "training_curves.png", dpi=180)
plt.close(fig)

verification = {
    "runs": 9,
    "evaluated_paths": int(len(df)),
    "per_class_rows": int(len(pc)),
    "probability_and_metric_recalculation": True,
    "paired_base_checkpoint_hash_checks": True,
    "fixed_joint_endpoint": 50,
    "target_labels_usage": "final evaluation and post-hoc audit only",
}
(ROOT / "verification.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8")

lines = [
    "# E45 Airport 反向成员选择复核结果",
    "",
    "|配置|Accuracy (%)|Macro-F1 (%)|最大预测类占比 (%)|",
    "|---|---:|---:|---:|",
]
for label in ["Base", "Random5", "Top5"]:
    r = formal_agg[formal_agg.label == label].iloc[0]
    lines.append(
        f"|{label}|{100*r.accuracy_mean:.2f} ± {100*r.accuracy_std:.2f}|"
        f"{100*r.macro_f1_mean:.2f} ± {100*r.macro_f1_std:.2f}|{100*r.max_prediction_fraction_mean:.2f}|"
    )
lines += ["", "|seed|Top5−Random5 (pp)|Random5−Base (pp)|Top5−Base (pp)|", "|---:|---:|---:|---:|"]
for r in effects.itertuples():
    lines.append(f"|{r.seed}|{r.top5_vs_random5_pp:+.2f}|{r.random5_vs_base_pp:+.2f}|{r.top5_vs_base_pp:+.2f}|")
(ROOT / "实验结果.md").write_text("\n".join(lines), encoding="utf-8")

print(formal_agg[["label", "accuracy_mean", "macro_f1_mean", "macro_f1_std", "max_prediction_fraction_mean"]].to_string(index=False))
print(effects.to_string(index=False))
