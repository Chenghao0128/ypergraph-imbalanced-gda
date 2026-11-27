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
E45 = next(ROOT.parent.glob("E45_*"))
TASK = "airport_europe_to_airport_usa"
CONFIGS = [
    (E45, "base", "global_logits", "Base"),
    (E45, "joint_random5", "random5", "Random5"),
    (E45, "joint_top5", "top5", "Top5"),
    (ROOT, "balanced_continuation", "global_logits", "Balanced continuation"),
    (ROOT, "joint_top5_inverse_ce", "top5", "Top5 + inverse CE"),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


rows, classes, protocols = [], [], []
for root, variant, method, label in CONFIGS:
    for seed in range(3):
        out = root / TASK / f"{variant}_seed{seed}"
        data = np.load(out / "outputs.npz")
        protocol = json.loads((out / "protocol.json").read_text())
        protocols.append(dict(label=label, **protocol))
        y = data["target_y"].astype(int)
        logits = data[method].astype(np.float64)
        assert np.isfinite(logits).all()
        probability = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        assert np.allclose(probability.sum(1), 1.0, atol=1e-10)
        prediction = probability.argmax(1)
        k = logits.shape[1]
        cm = np.bincount(y * k + prediction, minlength=k * k).reshape(k, k)
        precision, recall, f1, support = precision_recall_fscore_support(y, prediction, labels=np.arange(k), zero_division=0)
        accuracy = cm.trace() / len(y)
        macro = f1.mean()
        assert abs(accuracy - accuracy_score(y, prediction)) < 1e-12
        assert abs(macro - f1_score(y, prediction, average="macro", zero_division=0)) < 1e-12
        rows.append(dict(label=label, variant=variant, seed=seed, method=method, accuracy=accuracy, macro_f1=macro, max_prediction_fraction=cm.sum(0).max()/len(y)))
        for c in range(k):
            classes.append(dict(label=label, variant=variant, seed=seed, method=method, class_id=c, support=int(support[c]), precision=precision[c], recall=recall[c], f1=f1[c], predicted=int(cm[:,c].sum())))

df = pd.DataFrame(rows)
pc = pd.DataFrame(classes)
protocols = pd.DataFrame(protocols)
df.to_csv(ROOT / "metrics_seedwise.csv", index=False)
pc.to_csv(ROOT / "classes_seedwise.csv", index=False)
protocols.to_csv(ROOT / "protocols.csv", index=False)

checks = []
for seed in range(3):
    base = E45 / TASK / f"base_seed{seed}" / "checkpoint_0200.pt"
    base_hash = sha(base)
    q = protocols[protocols.seed == seed]
    continued = q[q.label.isin(["Random5", "Top5", "Balanced continuation", "Top5 + inverse CE"])]
    checks.append(dict(seed=seed, same_initial_hash=q.initial_hash.nunique()==1, same_source_indices=q.source_indices_sha256.nunique()==1, all_continuations_use_exact_base=(continued.base_checkpoint_sha256==base_hash).all()))
checks = pd.DataFrame(checks)
assert checks.drop(columns="seed").to_numpy().all()
checks.to_csv(ROOT / "identity_checks.csv", index=False)

agg = df.groupby(["label", "variant", "method"], as_index=False).agg(accuracy_mean=("accuracy","mean"), accuracy_std=("accuracy","std"), macro_f1_mean=("macro_f1","mean"), macro_f1_std=("macro_f1","std"), max_prediction_fraction_mean=("max_prediction_fraction","mean"))
agg.to_csv(ROOT / "metrics_three_seed.csv", index=False)
effects=[]
for seed in range(3):
    q=df[df.seed==seed]
    def v(label): return float(q[q.label==label].iloc[0].macro_f1)
    effects.append(dict(seed=seed, top5_inverse_vs_top5_pp=100*(v("Top5 + inverse CE")-v("Top5")), balanced_continuation_vs_base_pp=100*(v("Balanced continuation")-v("Base")), top5_inverse_vs_balanced_continuation_pp=100*(v("Top5 + inverse CE")-v("Balanced continuation"))))
effects=pd.DataFrame(effects);effects.to_csv(ROOT/"paired_effects.csv",index=False)

labels=[c[3] for c in CONFIGS]
fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
q=agg.set_index("label").reindex(labels);x=np.arange(len(labels));ax.bar(x,100*q.macro_f1_mean,yerr=100*q.macro_f1_std,capsize=4);ax.set_xticks(x,labels,rotation=18,ha="right");ax.set_ylabel("Target Macro-F1 (%)");ax.set_title("Airport Europe to USA / balanced center-task audit");ax.grid(axis="y",alpha=.25);fig.savefig(ROOT/"main_comparison.png",dpi=180);plt.close(fig)

fig,ax=plt.subplots(figsize=(11,5),layout="constrained");q=pc.groupby(["label","class_id"],as_index=False).recall.mean();ids=sorted(q.class_id.unique());x=np.arange(len(ids));w=.82/len(labels)
for j,label in enumerate(labels):
    z=q[q.label==label].set_index("class_id").reindex(ids);ax.bar(x+(j-(len(labels)-1)/2)*w,z.recall,w,label=label)
ax.set_xticks(x,ids);ax.set_ylim(0,1.05);ax.set_xlabel("Class");ax.set_ylabel("Recall");ax.set_title("Per-class recall");ax.legend(fontsize=8);fig.savefig(ROOT/"class_recall.png",dpi=180);plt.close(fig)

fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
for label,marker in zip(labels,["o","s","^","D","P"]):
    z=df[df.label==label].sort_values("seed");ax.plot(z.seed,100*z.max_prediction_fraction,marker=marker,label=label)
ax.set_xticks([0,1,2]);ax.set_xlabel("Seed");ax.set_ylabel("Largest predicted class (%)");ax.set_title("Prediction concentration");ax.grid(alpha=.25);ax.legend(fontsize=8);fig.savefig(ROOT/"prediction_distribution.png",dpi=180);plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(13,5),layout="constrained")
for seed in range(3):
    for variant,label in (("balanced_continuation","Balanced continuation"),("joint_top5_inverse_ce","Top5 + inverse CE")):
        h=json.loads((ROOT/TASK/f"{variant}_seed{seed}"/"history.json").read_text());axes[0 if variant=="balanced_continuation" else 1].plot([r["epoch"] for r in h],[r["loss"] for r in h],label=f"seed {seed}")
axes[0].set_title("Balanced continuation");axes[1].set_title("Top5 + inverse CE")
for ax in axes:ax.set_xlabel("Fixed continuation epoch");ax.set_ylabel("Training loss");ax.grid(alpha=.2);ax.legend()
fig.savefig(ROOT/"training_curves.png",dpi=180);plt.close(fig)

verification=dict(new_runs=6,comparison_configs=5,evaluated_paths=len(df),per_class_rows=len(pc),probability_and_metric_recalculation=True,exact_base_checkpoint_hash_checks=True,fixed_endpoint=50,target_labels_usage="final evaluation and post-hoc audit only")
(ROOT/"verification.json").write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding="utf-8")

lines=["# E46 Airport反向平衡中心任务结果","","|配置|Accuracy (%)|Macro-F1 (%)|最大预测类占比 (%)|","|---|---:|---:|---:|"]
for label in labels:
    r=agg[agg.label==label].iloc[0];lines.append(f"|{label}|{100*r.accuracy_mean:.2f} ± {100*r.accuracy_std:.2f}|{100*r.macro_f1_mean:.2f} ± {100*r.macro_f1_std:.2f}|{100*r.max_prediction_fraction_mean:.2f}|")
lines += ["","|seed|Top5倒数平衡−Top5|平衡续训−基础|Top5倒数平衡−平衡续训|","|---:|---:|---:|---:|"]
for r in effects.itertuples():lines.append(f"|{r.seed}|{r.top5_inverse_vs_top5_pp:+.2f}|{r.balanced_continuation_vs_base_pp:+.2f}|{r.top5_inverse_vs_balanced_continuation_pp:+.2f}|")
(ROOT/"实验结果.md").write_text("\n".join(lines),encoding="utf-8")
print(agg.to_string(index=False));print(effects.to_string(index=False))
