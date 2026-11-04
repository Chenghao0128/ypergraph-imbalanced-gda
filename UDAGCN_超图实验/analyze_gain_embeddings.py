"""Post-hoc trained-representation diagnostics; target labels for reporting only."""
import json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_experiment as e

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'gain_audit_results'
torch.set_num_threads(1)
xs,a,ys=e.load_domain('acm');xt,at,yt=e.load_domain('dblp')
records={}
for seed in [200,201,202]:
    x,sa,y,ids=e.subsample_source(xs,a,ys,10,seed)
    sx,tx,sl,tl,sg,tg=[e.sparse_tensor(v) for v in [x,xt,e.normalize(sa+sp.eye(len(y))),e.normalize(at+sp.eye(len(yt))),e.ppmi(sa,seed),e.ppmi(at,seed+10000)]]
    h=e.sparse_tensor(e.build_hypergraph(x,sa,y,'generator')[0])
    permutation=np.random.default_rng(seed+77123).permutation(len(y))
    shuffled_h=e.sparse_tensor(e.build_hypergraph(x[permutation],sa,y,'generator')[0])
    for variant in ['baseline','generator','shuffled']:
        ck=torch.load(OUT/f'acm_to_dblp_if10_seed{seed}_{variant}_checkpoint.pt',map_location='cpu',weights_only=True)
        assert ck['source_original_indices']==ids.tolist()
        model=e.Model(x.shape[1],6).eval();model.load_state_dict(ck['model_state'])
        with torch.no_grad():
            current_h={'baseline':None,'generator':h,'shuffled':shuffled_h}[variant]
            zs=model.encode(sx,sl,sg,current_h)
            zs_plain=model.encode(sx,sl,sg)
            zt=model.encode(tx,tl,tg)
            logits=model.cls(zt)
            sy_pred=model.cls(zs).argmax(-1).numpy();plain_pred=model.cls(zs_plain).argmax(-1).numpy()
            sy_proto=torch.stack([zs[y==c].mean(0) for c in range(6)])
            ty_proto=torch.stack([zt[yt==c].mean(0) for c in range(6)])
            cosine=F.cosine_similarity(sy_proto,ty_proto).numpy()
            true=logits[torch.arange(len(yt)),torch.tensor(yt)]
            other=logits.clone();other[torch.arange(len(yt)),torch.tensor(yt)]=-torch.inf
            margin=(true-other.max(1).values).numpy()
            record=dict(source_recall_with_training_path=[float(np.mean(sy_pred[y==c]==c)) for c in range(6)],
                        source_recall_without_hyper=[float(np.mean(plain_pred[y==c]==c)) for c in range(6)],
                        source_within_class_squared_radius=[float(((zs[y==c]-sy_proto[c])**2).sum(1).mean()) for c in range(6)],
                        cross_domain_true_class_prototype_cosine=cosine.tolist(),
                        target_true_class_mean_logit_margin=[float(margin[yt==c].mean()) for c in range(6)],
                        interpretation='Post-hoc association only, not causal evidence or a training objective.')
        records[f'{seed}_{variant}']=record
(OUT/'embedding_diagnostics.json').write_text(json.dumps(records,indent=2),encoding='utf8')
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
fig,axs=plt.subplots(1,3,figsize=(13,4),sharey=True)
for ax,seed in zip(axs,[200,201,202]):
    for v,label,color in [('baseline','基线','#777'),('generator','相似群组','#268b9b'),('shuffled','打乱群组','#cf663b')]:
        ax.plot(range(6),records[f'{seed}_{v}']['target_true_class_mean_logit_margin'],'o-',label=label,color=color)
    ax.axhline(0,color='#333',linewidth=.7);ax.set(title=f'seed{seed}',xlabel='真实类别编号',xticks=range(6));ax.grid(alpha=.15)
axs[0].set_ylabel('目标真实类分数 − 最强其他类分数（均值）');axs[-1].legend()
fig.suptitle('表征诊断：类别决策间隔（正值更有利，但均值不等于准确率）')
fig.tight_layout(rect=(0,0,1,.92));fig.savefig(OUT/'class_margin.png',dpi=150);plt.close(fig)
print('Saved nine checkpoint diagnostics and margin figure')
