from pathlib import Path
import json,csv,hashlib
import numpy as np
from sklearn.metrics import accuracy_score,f1_score,precision_recall_fscore_support,confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;O=R/'summary';O.mkdir(exist_ok=True)
plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
names=dict(released_cache='ImGDA公开缓存',rebuilt_cache='ImGDA重建源缓存',rebuilt_null='重建缓存+超图权重0',rebuilt_hyper='重建缓存+源超图25%',baseline_ce='原骨干+普通CE',null_ce='普通CE+超图权重0',hyper_ce='超图+普通CE',baseline_logit='原骨干+数量补偿',null_logit='数量补偿+超图权重0',hyper_logit='超图+数量补偿')
ep=json.loads((R/'protocol_staging.json').read_text(encoding='utf8'))['author_pilot_epochs']
groups=[('our_results_30',list(names)[4:],'我们的方法：固定30轮'),(f'author_pilot{ep}',list(names)[:4],f'作者代码对照：固定{ep}轮'),('author_results_200',['released_cache'],'作者公开缓存：固定200轮'),('author_results_rebuilt200_corrected',['rebuilt_cache','rebuilt_null','rebuilt_hyper'],'作者骨干修复与超图：固定200轮')]
rows=[];pc=[];checks=[];initials={};sourcehash=[];records={}
for folder,variants,title in groups:
 fig,axes=plt.subplots(2,2,figsize=(12,8));group_rows=[]
 for variant in variants:
  p=R/folder/(variant+'.json');d=json.loads(p.read_text(encoding='utf8'));z=np.load(p.with_name(variant+'_predictions.npz'));y=z['target_labels'];probs=z['target_probabilities'];pred=probs.argmax(1);c=probs.shape[1];tail=np.array(d['tail_classes']);name=names[variant]
  assert np.isfinite(probs).all() and (probs>=0).all() and np.allclose(probs.sum(1),1,atol=1e-5)
  acc=accuracy_score(y,pred);assert abs(acc-f1_score(y,pred,average='micro'))<1e-12;f1=f1_score(y,pred,labels=range(c),average='macro',zero_division=0);pr,re,fs,sup=precision_recall_fscore_support(y,pred,labels=range(c),zero_division=0)
  assert abs(acc-d['metrics']['accuracy'])<1e-12 and abs(f1-d['metrics']['macro_f1'])<1e-12
  assert np.allclose(re,d['metrics']['per_class_recall']) and abs(re[tail].mean()-d['metrics']['source_tail_recall'])<1e-12
  source_probs=z['source_probabilities'];assert np.isfinite(source_probs).all() and np.allclose(source_probs.sum(1),1,atol=1e-5)
  sy=z['source_labels'];sf=f1_score(sy,source_probs.argmax(1),average='macro',zero_division=0);assert abs(sf-d['source_training_fit']['macro_f1'])<1e-12
  sh=hashlib.sha256(z['source_indices'].tobytes()).hexdigest();assert sh==d.get('source_index_sha256',d.get('source_indices_sha256'));sourcehash.append(sh)
  initials.setdefault('our' if folder.startswith('our') else 'author',[]).append(d['initial_parameter_sha256'])
  row=dict(group=folder,variant=variant,method=name,epochs=d.get('epochs',30),accuracy=acc,macro_f1=f1,balanced_accuracy=float(re.mean()),tail_recall=re[tail].mean(),source_training_macro_f1=sf,largest_predicted_fraction=np.bincount(pred,minlength=c).max()/len(y),zero_recall_classes=int((re==0).sum()))
  rows.append(row);group_rows.append(row);records[(folder,variant)]=d;checks.append(dict(group=folder,variant=variant,probability_and_metrics_pass=True,source_hash=sh))
  for k in range(c):pc.append(dict(group=folder,variant=variant,method=name,class_id=k,source_count=int((sy==k).sum()),target_support=int(sup[k]),target_precision=pr[k],target_recall=re[k],target_f1=fs[k],target_predicted_count=int((pred==k).sum()),source_tail=bool(k in tail)))
  h=d['history'];axes[0,0].plot([i['epoch'] for i in h],[i['source_ce'] for i in h],label=name)
  axes[0,1].plot(range(c),re,marker='o',label=name);axes[1,0].plot(range(c),np.bincount(pred,minlength=c)/len(y),marker='o',label=name)
  if 'cross_branch' in h[0]:axes[1,1].plot([i['epoch'] for i in h],[i['cross_branch'] for i in h],label=name+'：跨分支');axes[1,1].plot([i['epoch'] for i in h],[i['cross_domain'] for i in h],linestyle='--',label=name+'：跨域')
  ff,aa=plt.subplots(1,3,figsize=(13,4));cm=confusion_matrix(y,pred,labels=range(c));im=aa[0].imshow(cm,cmap='Blues');ff.colorbar(im,ax=aa[0]);aa[0].set(xlabel='预测类别',ylabel='真实类别',title=name+' 混淆矩阵')
  aa[1].bar(np.arange(c)-.2,re,width=.4,label='召回');aa[1].bar(np.arange(c)+.2,fs,width=.4,label='F1');aa[1].set(ylim=(0,1),title='逐类表现');aa[1].legend();aa[2].bar(np.arange(c)-.2,np.bincount(y,minlength=c)/len(y),width=.4,label='真实');aa[2].bar(np.arange(c)+.2,np.bincount(pred,minlength=c)/len(y),width=.4,label='预测');aa[2].set(title='目标类别分布');aa[2].legend();ff.tight_layout();ff.savefig(O/(folder+'_'+variant+'_classes.png'),dpi=150);plt.close(ff)
 for ax,t in zip(axes.flat,['分类训练目标（配方不同，数值不可直接比较）','目标逐类召回','目标预测占比','作者两项对比损失']):ax.set_title(t);ax.grid(alpha=.2);ax.legend(fontsize=7)
 if folder.startswith('our'):axes[1,1].axis('off');axes[1,1].text(.05,.8,'类别数量补偿：\n训练CE(logits + log源类别数量)\n推断使用原始logits\n仅改变源分类目标，不用目标标签',fontsize=12)
 fig.suptitle(title);fig.tight_layout();fig.savefig(O/(folder+'_diagnostics.png'),dpi=160);plt.close(fig)
 fig,ax=plt.subplots(figsize=(max(9,len(group_rows)*2),4));xx=np.arange(len(group_rows))
 for j,(key,label) in enumerate([('accuracy','Accuracy'),('macro_f1','Macro-F1'),('tail_recall','尾类召回')]):ax.bar(xx+(j-1)*.23,[a[key]*100 for a in group_rows],width=.23,label=label)
 ax.set_xticks(xx,[a['method'] for a in group_rows],rotation=12,ha='right');ax.set_ylabel('%');ax.set_title(title);ax.legend();fig.tight_layout();fig.savefig(O/(folder+'_comparison.png'),dpi=160);plt.close(fig)
for key,hs in initials.items():assert len(set(hs))==1,key
assert len(set(sourcehash))==1
for fn,data in [('metrics.csv',rows),('per_class.csv',pc)]:
 with (O/fn).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
checks.append(dict(paired_initializations_equal=True,source_sampling_identical=True,fixed_epochs=True,target_labels_used_only_after_fixed_training=True,selection_assertion_basis='training scripts never read target labels in loop; no target-best checkpoint code'))
(O/'verification.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf8')
lines=['# E21：ImGDA复现诊断、超图接入与数量补偿','', '范围：ACMv9→Citationv1，IF20，seed0。各预算固定；只在同表同预算内作条件比较。未按目标成绩挑轮次、参数或种子。', '', '## 论文参考', 'ImGDA论文Table1在IF20、A→C报告Micro-F1 77.30±1.05、Macro-F1 73.92±0.83（五次运行）。论文URL见protocol.json。当前CPU代码运行、单种子、固定末轮，与公开main.py按目标Micro最佳轮次的协议不同；不直接排名。', '', '## 数值正确性与缓存', '此前Torch2.4CPU环境即使单线程，图聚合也不正确：随机实输入scatter对SciPy最大误差超过1000，系统Torch2.10约3.6e-7。第一层矩阵乘法误差约1e-7。旧E18单线程短实验及E19引用的作者成绩不再作为方法证据；旧文件保留。', '当前源缓存覆盖当前原图边0.70%，随机编号对照0.50%；目标98.28%。按公开norm()在当前源图生成后覆盖99.67%，元数据绑定源索引与边哈希。这证明缓存/图兼容性明显异常，缺少原作者缓存索引不能断定错配的具体生成环节。', '源缓存重建保留作者signed PMI规则；未擅自改为论文的非负PPMI。目标缓存保留原版；源标签只用于既定删点和监督，不用于超图生成。', '', '## 成绩']
for folder,variants,title in groups:
 lines+=['', '### '+title,'','|方法|Accuracy %|Macro-F1 %|尾类召回 %|源训练Macro-F1 %|','|---|---:|---:|---:|---:|']
 for a in [x for x in rows if x['group']==folder]:lines.append('|'+a['method']+'|'+ '|'.join(f"{a[k]*100:.2f}" for k in ['accuracy','macro_f1','tail_recall','source_training_macro_f1'])+'|')
ours={a['variant']:a for a in rows if a['group']=='our_results_30'};ap={a['variant']:a for a in rows if a['group']==f'author_pilot{ep}'}
lines+=['','## 控制比较与失败分析',f"我们的方法：超图+普通CE→超图+数量补偿，Macro-F1 {(ours['hyper_logit']['macro_f1']-ours['hyper_ce']['macro_f1'])*100:+.2f}个百分点；尾类召回{(ours['hyper_logit']['tail_recall']-ours['hyper_ce']['tail_recall'])*100:+.2f}个百分点。",f"数量补偿条件下加超图相对不加超图：Macro-F1 {(ours['hyper_logit']['macro_f1']-ours['baseline_logit']['macro_f1'])*100:+.2f}个百分点，相对超图权重0对照{(ours['hyper_logit']['macro_f1']-ours['null_logit']['macro_f1'])*100:+.2f}。这是单方向单种子的初步信号。",f"作者代码同预算重建缓存相对公开缓存：Macro-F1 {(ap['rebuilt_cache']['macro_f1']-ap['released_cache']['macro_f1'])*100:+.2f}个百分点。重建后加超图相对不加超图{(ap['rebuilt_hyper']['macro_f1']-ap['rebuilt_cache']['macro_f1'])*100:+.2f}，相对权重0对照{(ap['rebuilt_hyper']['macro_f1']-ap['rebuilt_null']['macro_f1'])*100:+.2f}。",'权重0条件计算额外超图分支，会消耗Dropout随机数；虽然权重0不参与表示融合，训练轨迹与跳过分支的基线仍可能不同。必须保留两类对照。', '尾类按源样本数低于类别均值定义，是0/3/4；尾类平均高也可能掩盖头类失效，需要同时看逐类召回与预测分布。', '']
for a in rows:
 sub=[v for v in pc if v['group']==a['group'] and v['variant']==a['variant']];lines.append(f"{a['group']}/{a['method']}：最大预测类占比{a['largest_predicted_fraction']*100:.2f}%；各类召回（%）"+' / '.join(f"{v['target_recall']*100:.2f}" for v in sub)+'。')
lines+=['','## 接入与优化到底改了什么', '作者代码+超图：沿用共享512×512编码器及公开三个损失，只把源global嵌入与源H嵌入按75%/25%混合。H仍是原二元边与输入特征cosine Top5中心群组，传播BBT，共享两层权重和原source compensation；不增加目标超图，不加新的目标真值信息。', '我们的方法优化：骨干128→16、注意力和Top5超图不变，训练分类目标由普通CE改为论文Eq13的CE(logits+log Nc)，推断不加补偿。没有直接搬入作者的逐源节点可学习补偿。当前我们这组仅源分类目标，作者组含两项对比适应损失；跨组只能作背景对照。', '', '## 论文与公开代码差异', 'public_code_audit.json逐项列出：锚点参数被忽略、无注意力、分类补偿形式不同、温度使用完整源类别计数、对比损失的分母和样本权重不同、eval仍启用Dropout、signed PMI、按目标选最佳轮次。这些是代码事实，不代表逐项已验证造成多少差距；本轮没有把它们一起改掉。', '', '## 构群事后审计', '在本源图上，6098条原二元边之外新增4064个六节点Top5群组；新增群组纯同类比例9.77%，平均多数类占比65.55%。这不等于只有9.77%的超边有用，但说明输入余弦相似不能保证语义同类。少数类4在超图邻域中的同类占比均值约21.61%。标签只用于训练完成后的事后审计，不参与该构图。', '', '## 局限与下一步', '当前还不能声称复现论文主表成功。只有一个方向/一个种子；作者的50轮与我们的30轮不能作公平排名，200轮覆盖全部四个作者骨干条件，三个修复条件从固定50轮检查点续跑。原缓存节点映射缺少元数据，重建是可核验的内部一致方案。', '下一步先在固定重建缓存和同预算下补齐少量种子，检验数量补偿与超图增益是否稳定；再单独比较按论文原型公式实现与公开损失，保留源分类对照。未跑普通加边对照，也未跑全IF全方向。未提交或推送Git。']
(O/'复现诊断与方法更新.md').write_text('\n'.join(lines),encoding='utf8');print(json.dumps(rows,ensure_ascii=False,indent=2))
