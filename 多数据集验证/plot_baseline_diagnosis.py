"""Scientific figure of fixed-run retrospective diagnostics; no model selection."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_multidataset import ROOT

OUT = ROOT/'baseline_diagnosis'
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharex=True)
colors = {'full': '#6b7280', 'source_only': '#c94848', 'no_mean_source_only': '#087f8c'}
labels = {'full': '原完整GDA', 'source_only': '仅源监督：保留均值项',
          'no_mean_source_only': '仅源监督：移除均值项'}
for col, (source, target) in enumerate([('acm', 'citation'), ('dblp', 'acm')]):
    for setting in colors:
        path = OUT/f'{source}_to_{target}_if20_seed200_{setting}.json'
        data = json.loads(path.read_text(encoding='utf8'))['history']
        epochs = [v['epoch'] for v in data]
        axes[0, col].plot(epochs, [v['target_metrics_retrospective_only']['macro_f1']*100 for v in data],
                          color=colors[setting], label=labels[setting], marker='o', markersize=3)
        if setting != 'full':
            axes[1, col].plot(epochs, [v['target_embedding_norm'] for v in data],
                              color=colors[setting], label=labels[setting], marker='o', markersize=3)
    axes[0, col].set_title(f'{source.upper()} → {target.upper()}')
    axes[0, col].set_ylabel('目标 Macro-F1（%）')
    axes[0, col].set_ylim(0, 55)
    axes[1, col].set_ylabel('目标表征平均范数（对数轴）')
    axes[1, col].set_yscale('log')
    axes[1, col].set_xlabel('训练轮次')
    for ax in axes[:, col]:
        ax.grid(alpha=.18)
        ax.spines[['top', 'right']].set_visible(False)
handles, names = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, names, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(.5, .025))
fig.suptitle('新数据基线退化：均值惩罚与目标表征衰减', fontsize=14)
fig.text(.5, .005, 'IF20；seed200；固定训练200轮；目标指标只作训练完成后的回溯诊断，不用于挑选轮次。',
         ha='center', fontsize=9, color='#555555')
fig.tight_layout(rect=(0, .08, 1, .95))
fig.savefig(OUT/'baseline_diagnosis.png', dpi=170)
fig.savefig(OUT/'baseline_diagnosis.pdf')
print(OUT/'baseline_diagnosis.png')
