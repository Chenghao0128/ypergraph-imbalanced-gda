"""Read-only metric verification and diagnostic plots after all fixed epochs."""
from common import *
from sklearn.metrics import f1_score,balanced_accuracy_score,recall_score,roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
out=ROOT/'summary';out.mkdir(exist_ok=True)
names={'source':'仅源监督','adversarial':'源监督+对抗','entropy':'源监督+熵','full':'源监督+对抗+熵'}
recs={};rows=[];files=[];extra={}
for s,t in PAIRS:
    _,_,y,idx=sample(s);_,_,yt=load(t)
    init=set();index_hashes=set()
    for loss in LOSSES:
        for v in VARIANTS:
            stem=f'{s}_to_{t}_{loss}_{v}';p=ROOT/'results'/(stem+'.json');d=json.loads(p.read_text(encoding='utf8'))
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
            if loss=='full':
                assert d['full_loss_replay_passed']
                old=np.load(old_file(s,t,v,'_predictions.npz'))
                assert np.array_equal(z['target_predictions'],old['target_predictions'])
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
dump(out/'verification.json',dict(trainings=24,metric_paths_verified=96,full_e09_replays=6,
    audit_graph_views=13,audit_sha256=sha(ROOT/'audit/group_quality.json'),audit_code_sha256=sha(ROOT/'audit_groups.py'),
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
fig.suptitle('固定超图与初始化，拆开域适应损失；seed200，200轮末轮，诊断选例')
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

lines=['# E10：超边质量与迁移损失诊断','','2026-11-05。先固定协议，再对全部8张图审计构群；选取E09一个正向、一个负向、一个塌缩方向做诊断，seed200，200轮。24次训练全部完成；6次完整损失模型精确重现E09目标预测，概率也通过容差检查。不是独立确认性测试。','',
    '## 先前回答的简要归纳','','差异可能来自数据与构群的匹配程度、仅移植GraphDEH部分机制、源域单侧增强、域适应损失与不平衡采样协议。现有数据不能直接证明“超图适合单图、不适合GDA”。本轮具体检查构群可靠性与适应损失影响，不复现GraphDEH。','',
    '## 1. 超边有没有提供同类支持？','','下表使用E09固定源样本；“少数类”指源计数低于源各类平均值。邻居比例不含中心自身；随机期望为(n_c−1)/(n−1)，按同一批尾类中心平均。标签仅用于构造后评价。','',
    '|源图|相似群组：尾类邻居同类比例|随机成员期望|打乱群组|原图尾类邻居同类比例|超图非自环同类权重比例|',
    '|---|---:|---:|---:|---:|---:|']
audit=json.loads((ROOT/'audit/group_quality.json').read_text(encoding='utf8'))
for r in audit:
    if r['mode']!='source_IF10' and not r['name'].startswith('webkb_'):continue
    g,sh=r['groups'];vals=[g['tail_center_agreement'],g['tail_random_expectation'],sh['tail_center_agreement'],r['local_operator']['tail']['same_class_share'],g['operator']['tail']['same_class_share']]
    lines.append('|'+r['name']+'|'+'|'.join(f'{100*v:.2f}%' for v in vals)+'|')
lines+=['','以上按尾类节点平均，不是按类别等权；按类别等权的版本另见../audit/class_balanced.json，逐类支持见../audit/per_class.csv。Texas的staff仅1个源节点，没有任何同类非自身节点可供构群支持；相似群组的整体改善不代表每个尾类都得到支持。','',
    '原图邻居比例使用原始邻接A，不是UDAGCN注意力混合后的完整算子。超图权重比例使用实际BBᵀ、删除对角、对每个有非自身支持的尾类节点求比例再平均。两列不是只改变归一化的单因素比较。','',
    '同类支持有利于检验本方法的设计假设，但不等价于分类收益的充分或必要条件：异类关系也可能包含有用信息；相似群组中仍可能有多数类污染。高纯度、源域训练拟合提高都不能代替源域留出集泛化验证。','',
    '![构群质量](../audit/group_quality.png)','','## 2. 适应损失是否抵消收益？','',
    '零融合与相似超图有相同模型参数、初始化、源样本及分支随机数消耗。所有设置都计算相同前向，只有域对抗/熵项系数开关变化；完整设置沿用E09强度和调度。不新增标准权重衰减、不做目标调参。','',
    '|方向|损失|零融合目标F1|超图目标F1|超图−零融合|零融合源训练F1|超图源训练F1|',
    '|---|---|---:|---:|---:|---:|---:|']
for s,t in PAIRS:
    for l in LOSSES:
        a=metric(s,t,l,'null','target','macro_f1');b=metric(s,t,l,'generator','target','macro_f1')
        lines.append(f'|{s}→{t}|{names[l]}|{a:.2f}|{b:.2f}|{b-a:+.2f}|{metric(s,t,l,"null","source_train","macro_f1"):.2f}|{metric(s,t,l,"generator","source_train","macro_f1"):.2f}|')
lines+=['','![损失消融](loss_ablation.png)','','![逐类召回](class_recall.png)','','## 3. 只增强源域是否造成路径依赖？','',
    '以下仅报告相似超图模型：源关闭超图为同一个已训练模型的分支消融；目标加超图依据目标特征和原图，传入全零占位标签构造，强度固定0.25，不重新训练。两项均为预设诊断，不从目标成绩选择路径。','',
    '|方向|损失|源训练原路径F1|源关闭超图F1|目标原路径F1|目标加超图F1|',
    '|---|---|---:|---:|---:|---:|']
for s,t in PAIRS:
    for l in LOSSES:
        vals=[metric(s,t,l,'generator',p,'macro_f1') for p in ['source_train','source_without_h','target','target_with_h']]
        lines.append('|'+s+'→'+t+'|'+names[l]+'|'+'|'.join(f'{v:.2f}' for v in vals)+'|')
lines+=['','![传播路径](path_diagnostic.png)','','Twitch排序诊断：','',
    '|损失|版本|目标原路径AUC|目标超图路径AUC|','|---|---|---:|---:|']
for r in rows:
    if r['source']=='twitch_es':lines.append(f'|{names[r["loss"]]}|{r["variant"]}|{r["target_auc"]:.3f}|{r["target_with_h_auc"]:.3f}|')
lines+=['','仅源监督超图模型在目标加超图后F1提高，但AUC略降，因此不能据此声称排序能力或跨域语义一致性提高。完整适应下目标加超图仍未救回单类塌缩。','',
    '## 证据与限制','','- 源指标是训练拟合，未做源域留出测试；因此不能据此宣布GraphDEH单图泛化收益被GDA吃掉。','- 各损失组合有重新训练，能检验固定协议下增加损失的干预效果；不能据单种子将原因唯一归于类别先验或结构域偏移。','- 三个方向依据E09现象挑选，是机制诊断，不是全方向或多种子结论。','- 目标加超图改变推理路径；若改善，支持路径值得研究，不证明语义已经跨域对齐；若无改善，也不能证明一切目标超图方案无效。','- 每次训练和目标路径诊断均保存混淆矩阵、逐类召回、预测分布、损失图；源/目标四路径概率和预测均保留。','- 本轮不与普通加边比较，也不证明独有高阶能力。','',
    '完整数字见metrics.csv与metrics.json；独立复算96个源/目标路径评价通过，见verification.json。']
(out/'结果与图表.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
for r in rows:
    print(r['source'],r['loss'],r['variant'],'target',round(r['target_f1'],2),'tail',round(r['target_tail_recall'],2),'sourcefit',round(r['source_train_f1'],2),'targetH',round(r['target_with_h_f1'],2))
