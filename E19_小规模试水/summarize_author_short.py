from pathlib import Path
import json,csv,hashlib
import numpy as np
from sklearn.metrics import accuracy_score,f1_score,precision_recall_fscore_support,confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;E=R.parent/'E18_ImGDA_PALA对比/short_singlethread10';O=R/'summary_author_short';O.mkdir(exist_ok=True)
rows=[];classes=[];source_hashes=set();probs={};truth=None
for m in ['PALA','ImGDA']:
 status=json.loads((E/(m+'_status.json')).read_text());assert status['returncode']==0 and status['epochs']==10
 logits=np.load(E/(m+'_last_logits.npy'));z=np.load(E/(m+'_inputs.npz'));y=z['target_y'];truth=y;counts=np.bincount(z['source_y']);tail=np.flatnonzero(counts<counts.mean());pred=logits.argmax(1);q=logits-logits.max(1,keepdims=True);prob=np.exp(q);prob/=prob.sum(1,keepdims=True)
 assert np.isfinite(logits).all() and np.allclose(prob.sum(1),1,atol=1e-6)
 source_hashes.add(hashlib.sha256(z['source_indices'].tobytes()).hexdigest())
 losses=[json.loads(line)['loss'] for line in (E/(m+'_loss.jsonl')).read_text().splitlines()];assert len(losses)==10 and np.isfinite(losses).all()
 pr,re,ff,su=precision_recall_fscore_support(y,pred,labels=range(5),zero_division=0)
 rows.append(dict(model=m,training='author full recipe',epochs=10,accuracy=accuracy_score(y,pred)*100,macro_f1=f1_score(y,pred,average='macro')*100,tail_recall=float(re[tail].mean()*100),max_prediction_share=max(np.bincount(pred,minlength=5))/len(y)*100,loss_initial=losses[0],loss_final=losses[-1]))
 for i in range(5):classes.append(dict(model=m,class_id=i,precision=pr[i],recall=re[i],f1=ff[i],support=int(su[i]),predicted_count=int((pred==i).sum())))
 np.savez_compressed(O/(m+'_predictions.npz'),predictions=pred,probabilities=prob)
 probs[m]=(pred,losses)
assert len(source_hashes)==1
for p in (R/'initial_hypergraph_results_v3').glob('*.json'):
 d=json.loads(p.read_text());z=np.load(p.with_name(p.stem+'_predictions.npz'));assert hashlib.sha256(z['source_original_indices'].tobytes()).hexdigest() in source_hashes
 rows.append(dict(model=d['variant'],training=d['recipe'],epochs=10,accuracy=d['metrics']['accuracy']*100,macro_f1=d['metrics']['macro_f1']*100,tail_recall=d['metrics']['source_tail_recall']*100,max_prediction_share=max(d['metrics']['predicted_counts'])/len(truth)*100,loss_initial=None,loss_final=None))
for name,data in [('metrics.csv',rows),('author_per_class.csv',classes)]:
 with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
fig,axs=plt.subplots(2,2,figsize=(12,8))
for i,m in enumerate(['PALA','ImGDA']):
 pred,losses=probs[m];axs[i,0].imshow(confusion_matrix(truth,pred,labels=range(5),normalize='true'),vmin=0,vmax=1);axs[i,0].set(title=m+' target confusion matrix',xlabel='Prediction',ylabel='Truth');axs[i,1].plot(range(1,11),losses,'-o');axs[i,1].set(title=m+' author total loss',xlabel='Epoch')
fig.tight_layout();fig.savefig(O/'author_diagnostics.png',dpi=150);plt.close(fig)
fig,ax=plt.subplots(figsize=(12,5));ax.bar(range(len(rows)),[d['macro_f1'] for d in rows]);ax.set(ylabel='Target Macro-F1 (%)',ylim=(0,100),xticks=range(len(rows)),xticklabels=[d['model']+' / '+d['training'] for d in rows]);ax.tick_params(axis='x',rotation=30,labelsize=8);fig.tight_layout();fig.savefig(O/'short_comparison.png',dpi=150);plt.close(fig)
lines=['# 修正环境后的10轮小试','','固定ACMv9→Citationv1、IF20、seed0，源样本hash各方法完全一致。作者模型Torch2.4单线程原始损失，超图模型Torch2.10双线程；基础算子正确性均已测试。两者骨干维度512和128→16、训练配方不同，本表为短程可运行性诊断，不是最终方法排名。未用目标标签选轮或参数。','','|模型|训练|Accuracy|Macro-F1|尾类召回|最大预测占比|','|---|---|---:|---:|---:|---:|']
for d in rows:lines.append(f"|{d['model']}|{d['training']}|{d['accuracy']:.2f}|{d['macro_f1']:.2f}|{d['tail_recall']:.2f}|{d['max_prediction_share']:.2f}|")
lines+=['','![短程比较](short_comparison.png)','','![作者模型诊断](author_diagnostics.png)','','前期E18的9.91分及PALA inf使用了数值错误的本机Torch2.4双线程环境，现已标记无效保留，不继续用于模型比较。改为单线程并恢复PALA原始utils，2轮和10轮检查结果见本报告；能运行不等于已复现论文。','10轮只反映很早期的优化状态，不能据此宣称超图优于论文方法或原论文不可复现。即便源特征和标签与ASN可配对部分一致，作者缓存源节点身份未完全核实，仍需审计。','用户只要小试，不恢复200轮、不扩IF/种子；全部模型结果和预测分布保留，不操作Git。']
(O/'小试对比与更正.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
(O/'verification.json').write_text(json.dumps(dict(author_trainings=2,hypergraph_trainings=8,epochs=10,same_source_indices=True,finite_losses_and_logits=True),indent=2),encoding='utf8')
print('\n'.join(lines[:18]))
