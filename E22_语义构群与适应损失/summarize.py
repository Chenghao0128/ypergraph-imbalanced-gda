from common import *
import csv
from sklearn.metrics import accuracy_score,f1_score,precision_recall_fscore_support,confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
O=R/'summary';O.mkdir(exist_ok=True);gradient_records=json.loads((R/'gradient_audit.json').read_text());proper_no_comp={v['name']:v['source_no_compensation_same_structure'] for v in gradient_records};names=dict(baseline='不加超图',top5='原特征Top5超图',semantic='源标签约束Top5超图');recipes=dict(source='仅源分类损失',full='完整ImGDA损失');rows=[];perclass=[];checks=[];all_results={}
for structure in ['baseline','top5','semantic']:
 for recipe in ['source','full']:
  name=structure+'_'+recipe;P=R/'results'/name;d=json.loads((P/'result.json').read_text());z=np.load(P/'predictions.npz');p=z['target_probabilities'];y=z['target_labels'];pred=p.argmax(1);sy=z['source_labels'];tail=np.array(d['tail_classes']);c=p.shape[1]
  assert len(d['history'])==200 and [i['epoch'] for i in d['history']]==list(range(1,201));assert all(np.isfinite(i['loss']) for i in d['history'])
  assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5);assert np.array_equal(pred,z['target_predictions'])
  acc=accuracy_score(y,pred);mf=f1_score(y,pred,labels=range(c),average='macro',zero_division=0);assert abs(acc-f1_score(y,pred,average='micro'))<1e-12
  pr,re,f,sup=precision_recall_fscore_support(y,pred,labels=range(c),zero_division=0)
  assert abs(acc-d['metrics']['accuracy'])<1e-12 and abs(mf-d['metrics']['macro_f1'])<1e-12 and np.allclose(re,d['metrics']['per_class_recall']);assert abs(re[tail].mean()-d['metrics']['source_tail_recall'])<1e-12
  no_comp=np.load(R/'posthoc_source_compensation'/(name+'_predictions.npz'));npb=no_comp['source_probabilities'];assert np.isfinite(npb).all() and np.allclose(npb.sum(1),1,atol=1e-5) and np.array_equal(no_comp['source_labels'],sy);assert abs(f1_score(sy,npb.argmax(1),average='macro',zero_division=0)-proper_no_comp[name]['macro_f1'])<1e-12
  spb=z['source_probabilities'];assert np.isfinite(spb).all() and np.allclose(spb.sum(1),1,atol=1e-5);sf=f1_score(sy,spb.argmax(1),average='macro',zero_division=0);assert abs(sf-d['source_training_fit']['macro_f1'])<1e-12
  idxhash=hashlib.sha256(z['source_indices'].tobytes()).hexdigest();assert idxhash==d['source_indices_sha256']
  counts=np.bincount(pred,minlength=c);row=dict(name=name,structure=structure,recipe=recipe,method=names[structure],loss_recipe=recipes[recipe],accuracy=acc,macro_f1=mf,balanced_accuracy=float(re.mean()),tail_recall=float(re[tail].mean()),source_training_macro_f1=sf,source_without_compensation_macro_f1=proper_no_comp[name]['macro_f1'],max_predicted_fraction=float(counts.max()/len(y)),zero_recall_classes=int((re==0).sum()),epochs=200,seed=0)
  rows.append(row);all_results[name]=d;checks.append(dict(name=name,probabilities_metrics_pass=True,source_indices_sha256=idxhash,initial_hash=d['initial_parameter_sha256'],code_fingerprint=d['code_fingerprint']))
  for k in range(c):perclass.append(dict(name=name,structure=structure,recipe=recipe,class_id=k,source_count=int((sy==k).sum()),target_support=int(sup[k]),precision=pr[k],recall=re[k],f1=f[k],predicted_count=int(counts[k]),source_tail=bool(k in tail)))
  fig,ax=plt.subplots(2,2,figsize=(11,8));hist=d['history'];ax[0,0].plot([v['epoch'] for v in hist],[v['source_ce'] for v in hist],label='CE')
  if recipe=='full':
   for key,label in [('cross_branch','CB'),('cross_domain','CD')]:ax[0,0].plot([v['epoch'] for v in hist],[v[key] for v in hist],label=label)
  ax[0,0].set(title='训练损失',xlabel='轮次');ax[0,0].legend();im=ax[0,1].imshow(confusion_matrix(y,pred,labels=range(c)),cmap='Blues');fig.colorbar(im,ax=ax[0,1]);ax[0,1].set(title='目标混淆矩阵',xlabel='预测类别',ylabel='真实类别')
  xx=np.arange(c);ax[1,0].bar(xx-.2,re,width=.4,label='召回');ax[1,0].bar(xx+.2,f,width=.4,label='F1');ax[1,0].set(title='目标逐类指标',ylim=(0,1));ax[1,0].legend();ax[1,1].bar(xx-.2,np.bincount(y,minlength=c)/len(y),width=.4,label='真实');ax[1,1].bar(xx+.2,counts/len(y),width=.4,label='预测');ax[1,1].set(title='目标类别分布',ylim=(0,1));ax[1,1].legend();fig.suptitle(names[structure]+' / '+recipes[recipe]);fig.tight_layout();fig.savefig(O/(name+'_diagnostics.png'),dpi=160);plt.close(fig)
assert len(set(i['source_indices_sha256'] for i in checks))==1;assert len(set(i['initial_hash'] for i in checks))==1;assert len(set(i['code_fingerprint'] for i in checks))==1
for file,data in [('metrics.csv',rows),('per_class.csv',perclass)]:
 with (O/file).open('w',encoding='utf-8-sig',newline='') as stream:w=csv.DictWriter(stream,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
by={a['name']:a for a in rows};effects=[]
for metric in ['macro_f1','tail_recall','accuracy']:
 for structure in ['top5','semantic']:
  ds=by[structure+'_source'][metric]-by['baseline_source'][metric];df=by[structure+'_full'][metric]-by['baseline_full'][metric]
  effects.append(dict(metric=metric,structure=structure,effect_source=ds,effect_full=df,interaction_full_minus_source=df-ds))
with (O/'interaction.csv').open('w',encoding='utf-8-sig',newline='') as stream:w=csv.DictWriter(stream,fieldnames=effects[0].keys());w.writeheader();w.writerows(effects)
fig,axs=plt.subplots(1,2,figsize=(12,4.5))
for ax,metric,title in [(axs[0],'macro_f1','Macro-F1'),(axs[1],'tail_recall','尾类召回')]:
 for structure in names:ax.plot([0,1],[by[structure+'_source'][metric]*100,by[structure+'_full'][metric]*100],marker='o',label=names[structure])
 ax.set_xticks([0,1],['仅源分类','完整ImGDA']);ax.set(title='构群与适应损失交互：'+title,ylabel='%');ax.legend(fontsize=8);ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(O/'interaction.png',dpi=170);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(12,4.5));xx=np.arange(3)
for ax,recipe in zip(axs,['source','full']):
 for j,(metric,label) in enumerate([('accuracy','Accuracy'),('macro_f1','Macro-F1'),('tail_recall','尾类召回')]):ax.bar(xx+(j-1)*.23,[by[s+'_'+recipe][metric]*100 for s in names],width=.23,label=label)
 ax.set_xticks(xx,list(names.values()),rotation=10);ax.set(title=recipes[recipe],ylabel='%');ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(O/'batch_comparison.png',dpi=170);plt.close(fig)
mat=np.array([[p['recall']*100 for p in perclass if p['name']==a['name']] for a in rows]);fig,ax=plt.subplots(figsize=(9,5));im=ax.imshow(mat,vmin=0,vmax=100,cmap='YlGnBu');ax.set_xticks(range(5),[f'类别{k}' for k in range(5)]);ax.set_yticks(range(6),[names[a['structure']]+' / '+recipes[a['recipe']] for a in rows])
for i in range(6):
 for j in range(5):ax.text(j,i,f'{mat[i,j]:.1f}',ha='center',va='center',color='white' if mat[i,j]>55 else 'black')
fig.colorbar(im,ax=ax,label='召回 %');fig.tight_layout();fig.savefig(O/'class_recall.png',dpi=170);plt.close(fig)
verification=dict(runs=checks,probabilities_and_metrics_independently_verified=True,initialization_and_sampling_equal=True,code_fingerprint_equal=True,fixed_final_epoch=200,selection='No target-based checkpoint/parameter/seed selection',protocol_checks=json.loads((R/'protocol_verification.json').read_text()))
(O/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf8')
lines=['# E22：源标签约束构群与适应损失','', 'ACMv9→Citationv1，IF20，seed0，全部固定200轮。三结构×两损失共6组。新协议注册Dropout，H分支隔离随机数；本批基线重新建立，不与E21旧轨迹差值作因果比较。', '', '|构群|损失|Accuracy %|Macro-F1 %|尾类召回 %|源训练Macro-F1 %|', '|---|---|---:|---:|---:|---:|']
for a in rows:lines.append('|'+a['method']+'|'+a['loss_recipe']+'|'+ '|'.join(f"{a[k]*100:.2f}" for k in ['accuracy','macro_f1','tail_recall','source_training_macro_f1'])+'|')
lines+=['', '## 预先确定的问题与观察','']
for recipe in recipes:
 diff=by['semantic_'+recipe]['macro_f1']-by['top5_'+recipe]['macro_f1'];base=by['semantic_'+recipe]['macro_f1']-by['baseline_'+recipe]['macro_f1'];lines.append(f"{recipes[recipe]}：语义构群相对原Top5 Macro-F1 {diff*100:+.2f}个百分点，相对不加H基线{base*100:+.2f}。")
for e in effects:
 if e['metric']=='macro_f1':lines.append(f"{names[e['structure']]}：相对基线的超图效应在源分类下{e['effect_source']*100:+.2f}、完整适应下{e['effect_full']*100:+.2f}，交互差{e['interaction_full_minus_source']*100:+.2f}个百分点。这里只是一个种子的条件差，非统计显著性或普适结论。")
lines+=['','## 构群与线性传播','原二元边6098条全部保留。原Top5新增4064个六节点群组，纯同类率9.77%；源训练标签约束后新增4052个群组，纯同类率100%是构造保证，不是方法有效证据。目标标签不参与构群。去重规则相同，但两种结构群组数量略有差异，不能宣称所有拓扑统计完全匹配。', '原Top5组内平均输入cosine约0.0593，标签约束组约0.0556；本批检验语义一致性，而不是增加原始特征相似度。', '投影传播矩阵中，非自环同类权重占比由54.90%升到95.23%；但同类权重高不保证目标泛化，源标签仅用于已声明的语义构群和事后审计。', '真实两层编码器中B(BT X)与P X、P=B BT的前向最大误差约4.8e-7，梯度误差约1e-9；对照保留相同自环和归一化，不额外加I。无需把相同算子重复训练成独立方法结果。当前收益最多支持该邻域结构/传播的作用，不能据此宣称高阶群组表达优势。预算匹配的其他普通加边方案尚未训练。', '', '## 逐类失败与源拟合','']
for a in rows:
 sub=[p for p in perclass if p['name']==a['name']];d=all_results[a['name']];lines.append(f"{a['name']}：目标逐类召回（%）"+' / '.join(f"{p['recall']*100:.2f}" for p in sub)+f"；最大单类预测占比{a['max_predicted_fraction']*100:.2f}%，零召回类别{a['zero_recall_classes']}个。源训练Macro-F1 {a['source_training_macro_f1']*100:.2f}%，保持同样构群、去掉源节点补偿后{a['source_without_compensation_macro_f1']*100:.2f}%。源训练拟合不是验证集成绩，差值不能单独证明记忆机制。训练JSON中的source_without_compensation_fit是原global-only路径诊断；此处使用posthoc_source_compensation中保持H不变的对照。")
lines+=['', '源尾类为0/3/4（源节点数低于类别均值）。逐类precision/recall/F1、真实支持和预测数见per_class.csv。指标升高但某尾类下降仍应明确报告。', '', '## 梯度事后诊断','']
grad=json.loads((R/'gradient_audit.json').read_text())
for v in grad:lines.append(v['name']+'：共享卷积权重梯度cos(CE,CB)='+str(v['cosine_CE_CB'])+'，cos(CE,CD)='+str(v['cosine_CE_CD'])+'。')
lines+=['这些是在固定最终权重、eval模式下的诊断关联，无参数更新、无目标标签，不作为调参依据，也不能仅凭负余弦证明适应损失造成负迁移。', '', '## 实现、核验与边界','分类项保持公开ImGDA普通CE和逐源节点补偿；full只增加公开CB/CD，不替换成论文Eq13。温度保留公开完整源计数的实现差异；三结构共用原图和已修复源缓存、相同初始化、相同优化器和主随机数调用顺序，H随机流按epoch单独确定。原二元边仍可能跨类。目标推断仅原global分支，不加H。', '权重0两种配方连续三步与基线参数、损失及主RNG逐位相同；eval预测重复一致且不消耗主RNG。此代数/随机性控制不另算200轮结果。每50轮保存独立检查点，明确在优化器更新后且跨轮无eval；恢复时直接进入下一轮。', '本批一个方向一个种子，无均值/标准差、显著性结论，也不是完整论文主表复现。所有目标指标只在固定训练完成后评价；未用目标标签挑轮次、参数或种子。', '下一步应完整保留主要对照补配对种子，检验本批条件效应是否稳定；若研究群组表达，需单独加入群组非线性并对照普通图，不能把多个新机制一起改动。', '未自动提交或推送Git；原证据未覆盖。']
(O/'实验结论.md').write_text('\n'.join(lines)+'\n',encoding='utf8');print(json.dumps(dict(metrics=rows,effects=effects),ensure_ascii=False,indent=2))
