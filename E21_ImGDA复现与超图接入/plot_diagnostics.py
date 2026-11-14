from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;O=R/'diagnostic_figures';O.mkdir(exist_ok=True);plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
old=json.loads((R/'diagnostic_loss.json').read_text());modern=json.loads((R/'modern_diagnostic_loss.json').read_text());a=json.loads((R/'numeric_probe.json').read_text());b=json.loads((R/'numeric_probe_modern.json').read_text())
fig,axs=plt.subplots(1,2,figsize=(11,4))
for label,vals in [('旧Torch2.4CPU单线程（计算不正确）',old),('当前Torch2.10CPU',modern)]:axs[0].semilogy([i['epoch'] for i in vals],[i['source_ce'] for i in vals],marker='o',label=label)
axs[0].set(title='相同公开模型：源分类损失诊断',xlabel='固定10轮',ylabel='源CE（对数轴）');axs[0].legend(fontsize=8)
xx=np.arange(2)
for delta,(label,vals) in zip([-.18,.18],[('旧环境',a),('当前环境',b)]):
 es=[i['max_error'] for i in vals if i['tag'].startswith('propagate')];axs[1].bar(xx+delta,es,width=.36,label=label)
axs[1].set_yscale('log');axs[1].set_xticks(xx,['第1层图传播','第2层图传播']);axs[1].set(title='与独立SciPy结果的最大绝对误差',ylabel='误差（对数轴）');axs[1].legend();fig.tight_layout();fig.savefig(O/'numeric_runtime.png',dpi=160);plt.close(fig)
audit=json.loads((R/'cache_structure_audit.json').read_text());regen=json.loads((R/'prepared/source_global_rebuilt.json').read_text());fig,ax=plt.subplots(figsize=(9,4));vals=[audit['source']['direct_edge_coverage']*100,audit['source']['permuted_coverage']*100,audit['target']['direct_edge_coverage']*100,regen['direct_edge_coverage']*100];bars=ax.bar(['公开源缓存','随机节点编号对照','公开目标缓存','当前源图重建缓存'],vals,color=['tomato','gray','steelblue','seagreen'])
for bar,v in zip(bars,vals):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+1,f'{v:.2f}%',ha='center')
ax.set(ylim=(0,110),ylabel='原图直接边被缓存覆盖比例（%）',title='缓存与节点编号兼容性诊断');fig.tight_layout();fig.savefig(O/'cache_structure.png',dpi=160);plt.close(fig)
print('Saved numerical and cache diagnostics')
