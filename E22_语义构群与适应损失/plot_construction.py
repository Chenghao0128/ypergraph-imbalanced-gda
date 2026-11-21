from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;O=R/'construction_figures';O.mkdir(exist_ok=True);plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
c=json.loads((R/'construction_audit.json').read_text());f=json.loads((R/'construction_feature_audit.json').read_text());p=json.loads((R/'propagation_audit.json').read_text());xx=np.arange(2);names=['原特征Top5','源标签约束Top5'];keys=['top5','semantic'];fig,axs=plt.subplots(1,2,figsize=(11,4.5))
for offset,values,label in [(-.18,[c[k]['generated']['all_same_fraction']*100 for k in keys],'新增群组全同类比例'),(.18,[p[k]['off_diagonal_same_class_mass_fraction']*100 for k in keys],'传播非自环同类权重占比')]:
 bars=axs[0].bar(xx+offset,values,width=.36,label=label)
 for b,v in zip(bars,values):axs[0].text(b.get_x()+b.get_width()/2,v+1,f'{v:.1f}',ha='center',fontsize=9)
axs[0].set_xticks(xx,names);axs[0].set(ylim=(0,115),title='源类别一致性（构造及事后审计）',ylabel='%');axs[0].legend(fontsize=8)
values=[f[k]['mean_pairwise_input_cosine'] for k in keys];bars=axs[1].bar(xx,values,color=['steelblue','orange'])
for b,v in zip(bars,values):axs[1].text(b.get_x()+b.get_width()/2,v+.001,f'{v:.4f}',ha='center')
axs[1].set_xticks(xx,names);axs[1].set(ylim=(0,.075),title='新增六节点群组平均两两输入cosine')
fig.text(.5,.01,'源端同类率由构造保证；它不是目标迁移有效性的证据。',ha='center',fontsize=10);fig.tight_layout(rect=(0,.04,1,1));fig.savefig(O/'construction_comparison.png',dpi=170);print('Saved construction comparison')
