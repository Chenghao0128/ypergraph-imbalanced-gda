from pathlib import Path
import json,csv,hashlib,subprocess,sys
import numpy as np,torch
from sklearn.metrics import f1_score,accuracy_score,precision_recall_fscore_support
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;O=R/'summary';plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
with (O/'metrics.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
for a in rows:
 for k in ['accuracy','macro_f1','tail_recall','source_training_macro_f1','largest_predicted_fraction']:a[k]=float(a[k])
ours={r['variant']:r for r in rows if r['group']=='our_results_30'}
author={r['variant']:r for r in rows if 'results_' in r['group'] and r['group'].startswith('author')}
pilot={v:json.loads((R/'deterministic50'/(v+'.json')).read_text())['metrics'] for v in ['released_cache','rebuilt_cache','rebuilt_null','rebuilt_hyper']}
variants=['released_cache','rebuilt_cache','rebuilt_null','rebuilt_hyper'];names=['公开缓存','重建源缓存','重建+超图权重0','重建+源超图25%'];dm=[];dc=[]
for v in variants:
 d=json.loads((R/'deterministic_evaluation_corrected'/(v+'.json')).read_text());z=np.load(R/'deterministic_evaluation_corrected'/(v+'_predictions.npz'));p=z['target_probabilities'];y=z['target_labels'];pred=p.argmax(1)
 assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-5)
 f=f1_score(y,pred,average='macro',zero_division=0);assert abs(f-d['metrics']['macro_f1'])<1e-12
 acc=accuracy_score(y,pred);assert abs(acc-d['metrics']['accuracy'])<1e-12
 pr,re,fs,sup=precision_recall_fscore_support(y,pred,labels=range(5),zero_division=0)
 dm.append(dict(variant=v,accuracy=acc,macro_f1=f,tail_recall=d['metrics']['source_tail_recall'],checkpoint_replay_max_error=d['checkpoint_replay_max_error'],deterministic_repeat_exact=d['deterministic_repeat_exact']))
 for k in range(5):dc.append(dict(variant=v,class_id=k,precision=pr[k],recall=re[k],f1=fs[k],support=int(sup[k]),predicted_count=int((pred==k).sum())))
for filename,data in [('deterministic_metrics.csv',dm),('deterministic_per_class.csv',dc)]:
 with (O/filename).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
fig,axs=plt.subplots(1,2,figsize=(13,4.5));xx=np.arange(4)
for delta,key,label in [(-.12,'accuracy','Accuracy'),(.12,'macro_f1','Macro-F1')]:axs[0].bar(xx+delta,[author[v][key]*100 for v in variants],width=.24,label=label)
axs[0].set_xticks(xx,names,rotation=15);axs[0].set(title='同一作者骨干：固定200轮、seed0',ylabel='%');axs[0].legend()
axs[1].bar(xx-.15,[author[v]['macro_f1']*100 for v in variants],width=.3,label='保留公开eval Dropout');axs[1].bar(xx+.15,[m['macro_f1']*100 for m in dm],width=.3,label='仅推断关闭Dropout');axs[1].set_xticks(xx,names,rotation=15);axs[1].set(title='相同最终权重：评估实现检查',ylabel='Macro-F1 %');axs[1].legend(fontsize=8);fig.tight_layout();fig.savefig(O/'author200_comparison.png',dpi=160);plt.close(fig)
summary=['# E21 本批结论：复现ImGDA、接入超图与改进源分类目标','','ACMv9→Citationv1，IF20，seed0。四组作者骨干均固定200轮；我们的方法六组固定30轮。不同预算分表。所有50轮、200轮均预先固定，未选择目标最优轮次。','', '## 复现差距的原因', '1. 旧Torch2.4CPU单线程仍有图聚合数值错误。直接对SciPy比较可复现，并非仅靠目标成绩判断。旧E18单线程短实验已撤销有效性判断，原文件保留。当前Torch2.10图传播、梯度、前10轮训练路径通过核验。', '2. 源图缓存不兼容：原缓存对当前源图直接边覆盖0.70%，目标98.28%；重建源99.67%。特征、标签、原图诱导边已与作者数据逐项对齐，进一步缩小问题到缓存兼容性。缺少作者原缓存索引，具体生成环节仍不确定。', f"3. 预算：正确运算环境下固定10轮仍出现单类预测，不能以10轮诊断代表论文最终效果。保留公开缓存跑满200轮，Accuracy {author['released_cache']['accuracy']*100:.2f}、Macro-F1 {author['released_cache']['macro_f1']*100:.2f}。", '4. 论文与公开代码不同：原型忽略锚点参数、没有论文注意力融合、没有Eq13类别logit补偿，另有温度计数和对比损失形式差异；公开脚本按目标最佳轮次，而我们固定末轮。逐项差异不等于逐项原因已量化。', '', '## 作者骨干：固定200轮', '', '|方法|Accuracy %|Macro-F1 %|尾类召回 %|','|---|---:|---:|---:|']
for v,name in zip(variants,names):summary.append('|'+name+'|'+ '|'.join(f"{author[v][k]*100:.2f}" for k in ['accuracy','macro_f1','tail_recall'])+'|')
summary+=['', '论文Table1的A→C、IF20为Micro-F1 77.30±1.05、Macro-F1 73.92±0.83，五次运行；仅作参考，不与单种子CPU固定末轮直接排名。论文链接：https://proceedings.neurips.cc/paper_files/paper/2025/file/455b24e256981fb97f7a650993c35c98-Paper-Conference.pdf', f"同一50轮、关闭Dropout统一推断：重建源缓存相对公开缓存Macro-F1 {(pilot['rebuilt_cache']['macro_f1']-pilot['released_cache']['macro_f1'])*100:+.2f}个百分点。同一200轮：该差值{(author['rebuilt_cache']['macro_f1']-author['released_cache']['macro_f1'])*100:+.2f}个百分点。不得把50轮的差值当成200轮的差值。", f"源超图25%相对重建缓存基线：Macro-F1 {(author['rebuilt_hyper']['macro_f1']-author['rebuilt_cache']['macro_f1'])*100:+.2f}个百分点，相对超图权重0对照{(author['rebuilt_hyper']['macro_f1']-author['rebuilt_null']['macro_f1'])*100:+.2f}；尾类召回相对基线{(author['rebuilt_hyper']['tail_recall']-author['rebuilt_cache']['tail_recall'])*100:+.2f}个百分点。", '', '## 我们的方法：固定30轮','','|方案|Accuracy %|Macro-F1 %|尾类召回 %|','|---|---:|---:|---:|']
for v in ['baseline_ce','null_ce','hyper_ce','baseline_logit','null_logit','hyper_logit']:
 a=ours[v];summary.append('|'+a['method']+'|'+ '|'.join(f"{a[k]*100:.2f}" for k in ['accuracy','macro_f1','tail_recall'])+'|')
summary+=['', f"超图+数量补偿相对超图+普通CE：Macro-F1 {(ours['hyper_logit']['macro_f1']-ours['hyper_ce']['macro_f1'])*100:+.2f}个百分点；相对只加数量补偿的基线{(ours['hyper_logit']['macro_f1']-ours['baseline_logit']['macro_f1'])*100:+.2f}。较大一部分收益来自类别数量补偿，不能全算为超图增益。", '', '## 本次接入和优化', '作者骨干接入：共享作者512×512两层GCN权重，保持公开三个损失，仅在源global输出融合25%的H分支，保留原源节点补偿。H由原二元边+输入余弦Top5中心群组构成；目标不使用超图。', '我们的方法更新：保持128→16骨干、注意力和H构群，把普通CE替换为论文Eq13的CE(logits+log源类数量)，推断使用原始logits。仅用源标签统计数量，无目标类数量、额外可调参数。可复用实现为method_update.py，执行脚本为run_ours.py；原实际执行脚本保留为run_ours_executed.py。', '', '## 逐类失败与评估核验', '尾类定义是源样本数低于源类别均值，对应0/3/4。每类精确率、召回、F1、真实支持与预测数已保存per_class.csv，不能仅据尾类平均分判断全部类别改善。']
for v in variants:
 folder='author_results_200' if v=='released_cache' else 'author_results_rebuilt200_corrected';d=json.loads((R/folder/(v+'.json')).read_text());summary.append(f"200轮/{v}：逐类召回（%）"+' / '.join(f'{q*100:.2f}' for q in d['metrics']['per_class_recall'])+f"；最大单类预测占比{author[v]['largest_predicted_fraction']*100:.2f}%。")
summary+=['我们的方法30轮超图+数量补偿仍存在类3召回仅8.41%的失败；总体提升不代表少数类问题已解决。', '构群审计：新增4064个六节点Top5群组，仅9.77%全部同类，平均多数类占比65.55%。这不等于其余群组无用，但说明输入余弦相似并不保证类别相同；标签仅用于该事后审计。', '已对所有保存概率独立复算主要指标和逐类指标；初始化、源采样哈希一致，修正续跑从50轮评估后状态直接进入51轮；恢复优化器与RNG，并用作者原始传播独立复核第51步损失。修正续跑三组最终检查点保留eval前RNG，可重放并与保存概率比较；公开缓存200轮只存eval后RNG，无法重放原先同一次随机评估，相关检查标为不可用而非通过。四组均另关闭Dropout做固定权重确定性评估，不选择较高者。', '', '|固定200轮方案|公开eval Macro-F1 %|确定性eval Macro-F1 %|','|---|---:|---:|']
for v,name,d in zip(variants,names,dm):summary.append(f"|{name}|{author[v]['macro_f1']*100:.2f}|{d['macro_f1']*100:.2f}|")
summary+=['', '## 续跑随机序列更正与结论范围', '续跑初版误把保存的eval后RNG当eval前状态，额外做了一次eval。三组旧结果保留author_results_rebuilt200和summary_rng_shifted_stage2，退出严格配对主表。全部三组从原50轮检查点按正确流程重跑到200轮，主表只使用_corrected目录，不按成绩择优。', '这是一次单方向单种子的受控复现与接入，不是五种子论文主表完整复现。不同骨干和训练预算不能作公平排名。旧作者环境误差的底层二进制/运行时原因尚未确定；本机CPU环境结论不能推广为作者CUDA运行存在同样问题。', '此前E20可学习融合结论仅适用于旧缓存条件，不能作为否定门控方向的最终证据。后续优先固定正确缓存与类别数量补偿，补少量配对种子，并把源标签语义约束的构群和普通加边放在同预算下比较。对公开代码与论文公式的差异应逐项测试，不一起改完后宣称复现。', '未提交或推送Git；原结果和原代码快照均保留。']
text='\n'.join(summary);(O/'最终结论.md').write_text(text,encoding='utf8');(R.parent/'实验记录/21_ImGDA复现诊断与超图接入.md').write_text(text,encoding='utf8')
files=[p for p in R.rglob('*.py') if '__pycache__' not in p.parts and 'vendor' not in p.parts]+[R/'vendor/torch_geometric/inspector.py',R.parent/'UDAGCN_超图实验/run_experiment.py',R.parent/'E20_可学习超图融合/model.py']
audit=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,git_head=subprocess.check_output(['git','-C',str(R.parent),'rev-parse','HEAD'],text=True).strip(),git_action='read-only status/head; no commit/push',source_snapshot='d4237cdb142a4618057090b6d23af0ff85aa6ae9',file_hashes={str(p.relative_to(R.parent)) if p.is_relative_to(R.parent) else str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},protocols={p.name:json.loads(p.read_text(encoding='utf8')) for p in R.glob('protocol*.json')})
(R/'code_audit_final.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(dict(author200=author,our30=ours,deterministic=dm),ensure_ascii=False,indent=2))
