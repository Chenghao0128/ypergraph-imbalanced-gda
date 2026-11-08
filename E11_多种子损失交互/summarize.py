"""Read-only metric verification and diagnostic plots after all fixed epochs."""
from common import *
import os
SEED=int(os.environ["E11_SEED"])
ROOT=Path(__file__).resolve().parent
from sklearn.metrics import f1_score,balanced_accuracy_score,recall_score,roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
out=ROOT/f'summary_seed{SEED}';out.mkdir(exist_ok=True)
names={'source':'仅源监督','adversarial':'源监督+对抗','entropy':'源监督+熵','full':'源监督+对抗+熵'}
recs={};rows=[];files=[];extra={}
for s,t in PAIRS:
    _,_,y,idx=sample(s);_,_,yt=load(t)
    init=set();index_hashes=set()
    for loss in LOSSES:
        for v in VARIANTS:
            stem=f'{s}_to_{t}_{loss}_{v}';p=ROOT/f'results_seed{SEED}'/(stem+'.json');d=json.loads(p.read_text(encoding='utf8'))
            z=np.load(p.with_name(stem+'_predictions.npz'))
            assert np.array_equal(z['source_original_indices'],idx)
            init.add(d['initial_parameter_sha256']);index_hashes.add(d['source_index_sha256'])
            assert d['epochs']==200 and d['history'][-1]['epoch']==200
            assert d['core_sha256']==sha(ROOT.parent/'UDAGCN_超图实验/run_experiment.py')
            assert d['protocol_sha256']==sha(ROOT/'protocol.json')
            for path in ['source_train','source_without_h','target','target_with_h']:
                truth=y if path.startswith('source') else yt;pred=z[path+'_predictions'];prob=z[path+'_probabilities']
                assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1,atol=1e-6)
                assert np.array_equal(pred,prob.argmax(1))
                actual=d['all_metrics'][path]
                assert abs(f1_score(truth,pred,average='macro')-actual['macro_f1'])<1e-12
                assert abs(balanced_accuracy_score(truth,pred)-actual['balanced_accuracy'])<1e-12
                assert np.allclose(recall_score(truth,pred,labels=range(len(d['source_counts'])),average=None,zero_division=0),actual['per_class_recall'])
            if v=='null':
                assert np.array_equal(z['target_predictions'],z['target_with_h_predictions'])
                assert np.array_equal(z['source_train_predictions'],z['source_without_h_predictions'])
            assert p.with_suffix('.png').exists() and p.with_name(stem+'_target_h.png').exists()
            recs[s,t,loss,v]=d
            row=dict(source=s,target=t,loss=loss,variant=v)
            for path in ['source_train','source_without_h','target','target_with_h']:
                m=d['all_metrics'][path]
                row[path+'_f1']=m['macro_f1']*100;row[path+'_tail_recall']=m['source_tail_recall']*100
                row[path+'_max_prediction_share']=max(m['predicted_counts'])/sum(m['predicted_counts'])*100
                if len(d['source_counts'])==2:
                    prob=z[path+'_probabilities'];score=np.log(np.clip(prob[:,1],1e-30,1))-np.log(np.clip(prob[:,0],1e-30,1))
                    row[path+'_auc']=float(roc_auc_score(y if path.startswith('source') else yt,score))
            rows.append(row);files.append(dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p)))
    assert len(init)==len(index_hashes)==1
assert len(rows)==24
dump(out/'metrics.json',rows)
dump(out/'verification.json',dict(trainings=24,metric_paths_verified=96,full_e09_replays=0,
    audit_graph_views=13,audit_sha256=sha(ROOT.parent/'超边与迁移诊断/audit/group_quality.json'),audit_code_sha256=sha(ROOT.parent/'超边与迁移诊断/audit_groups.py'),
    same_initial_weights_and_source_indices_per_direction=True,no_target_label_selection=True,files=files))
import csv
with (out/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
    keys=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def metric(s,t,l,v,path,key):return recs[s,t,l,v]['all_metrics'][path][key]*100

fig,axs=plt.subplots(3,2,figsize=(13,11))
for i,(s,t) in enumerate(PAIRS):
    xx=np.arange(4)
    for j,v in enumerate(VARIANTS):
        for ax,path,key in [(axs[i,0],'target','macro_f1'),(axs[i,1],'target','source_tail_recall')]:
            vals=[metric(s,t,l,v,path,key) for l in LOSSES]
            bars=ax.bar(xx+(j-.5)*.32,vals,.32,label='零融合' if v=='null' else '相似超图')
            ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=2)
    for ax,title in zip(axs[i],['目标Macro-F1','目标源尾类召回']):
        ax.set(title=f'{s} → {t}\n{title}',xticks=xx,xticklabels=[names[l] for l in LOSSES],ylabel='%',ylim=(0,105))
        ax.tick_params(axis='x',rotation=12);ax.legend(fontsize=8)
fig.suptitle('固定超图与初始化，拆开域适应损失；新种子，200轮末轮，诊断选例')
fig.tight_layout(rect=(0,0,1,.96));fig.savefig(out/'loss_ablation.png',dpi=150);plt.close(fig)

fig,axs=plt.subplots(1,3,figsize=(15,4.5))
for ax,(s,t) in zip(axs,PAIRS):
    xx=np.arange(4)
    for path,label,style in [('source_train','源训练拟合','-o'),('source_without_h','源关闭超图','--s'),('target','目标原路径','-^'),('target_with_h','目标也用超图',':D')]:
        vals=[metric(s,t,l,'generator',path,'macro_f1') for l in LOSSES]
        ax.plot(xx,vals,style,label=label)
    ax.set(title=f'{s} → {t}',xticks=xx,xticklabels=[names[l] for l in LOSSES],ylim=(0,105),ylabel='Macro-F1 (%)')
    ax.tick_params(axis='x',rotation=25);ax.legend(fontsize=8)
fig.suptitle('源分支依赖与目标路径诊断：源指标是训练拟合；目标加超图未重训或选参')
fig.tight_layout(rect=(0,0,1,.93));fig.savefig(out/'path_diagnostic.png',dpi=150);plt.close(fig)

fig,axs=plt.subplots(3,2,figsize=(13,10))
for i,(s,t) in enumerate(PAIRS):
    counts=recs[s,t,'source','generator']['source_counts'];_,_,target_y=load(t)
    class_names=['course','faculty','project','staff','student'] if s.startswith('webkb_') else [str(j) for j in range(len(counts))]
    for j,path in enumerate(['source_train','target']):
        vals=np.array([recs[s,t,l,'generator']['all_metrics'][path]['per_class_recall'] for l in LOSSES])*100
        ax=axs[i,j];ax.imshow(vals,vmin=0,vmax=100,cmap='Blues',aspect='auto')
        for row in range(4):
            for col in range(len(counts)):
                ax.text(col,row,f'{vals[row,col]:.1f}',ha='center',va='center',color='white' if vals[row,col]>60 else '#222',fontsize=9)
        support=counts if j==0 else np.bincount(target_y,minlength=len(counts)).tolist()
        ax.set(title=(s+' 源训练召回' if j==0 else t+' 目标召回'),yticks=range(4),yticklabels=[names[l] for l in LOSSES],
            xticks=range(len(counts)),xticklabels=[f'{a}\nn={b}' for a,b in zip(class_names,support)])
fig.suptitle('相似超图：哪些类别在加入适应损失后丢失？单位%；源为训练拟合')
fig.tight_layout(rect=(0,0,1,.96));fig.savefig(out/'class_recall.png',dpi=150);plt.close(fig)

