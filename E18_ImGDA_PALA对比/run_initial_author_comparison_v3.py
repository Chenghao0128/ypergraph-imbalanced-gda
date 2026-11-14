from pathlib import Path
import os,sys,subprocess,json,hashlib
import numpy as np
from sklearn.metrics import accuracy_score,f1_score,recall_score,precision_recall_fscore_support,confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;O=R/'initial_author_results_v3';O.mkdir(exist_ok=True)
records=[]
for s,t in [('ACMv9','Citationv1'),('Citationv1','ACMv9')]:
 for method in ['ImGDA','PALA']:
  name=method+'_'+s+'_to_'+t+'_if20_seed0';stem=O/name
  if stem.with_suffix('.json').exists():records.append(json.loads(stem.with_suffix('.json').read_text(encoding='utf8')));continue
  env=os.environ.copy();env['E18_OUTPUT']=str(stem);env['E18_NUM_CLASSES']='5';env['E18_TRAIN_SEED']='0'
  with (O/(name+'.log')).open('w',encoding='utf8') as f:
   res=subprocess.run([sys.executable,str(R/'runtime_v3'/method/'cpu_entry.py'),'--device','cpu','--source',s,'--target',t,'--imbalance_factor','20','--epochs','200','--times','1'],cwd=R/'runtime_v3'/method,env=env,stdout=f,stderr=subprocess.STDOUT)
  if res.returncode:raise RuntimeError(name+' failed; see log')
  z=np.load(str(stem)+'_inputs.npz');a=json.loads(Path(str(stem)+'_audit.json').read_text());logits=np.load(str(stem)+'_last_logits.npy');assert np.isfinite(logits).all()
  yy=z['target_y'];pred=logits.argmax(1);counts=np.bincount(z['source_y']);c=len(counts);tail=np.flatnonzero(counts<counts.mean());rec=recall_score(yy,pred,labels=range(c),average=None,zero_division=0)
  losses=[json.loads(line)['loss'] for line in Path(str(stem)+'_loss.jsonl').read_text().splitlines()];assert len(losses)==200
  d=dict(method=method,source=s,target=t,seed=0,IF=20,epochs=200,selection='fixed epoch200, no target-best',accuracy=float(accuracy_score(yy,pred)),macro_f1=float(f1_score(yy,pred,average='macro')),per_class_recall=rec.tolist(),source_tail_recall=float(rec[tail].mean()),source_counts=counts.tolist(),parameter_scope='author defaults hidden512; CPU-adapted author code',audit=a)
  stem.with_suffix('.json').write_text(json.dumps(d,indent=2),encoding='utf8');records.append(d)
  fig,axs=plt.subplots(2,2,figsize=(11,7));cm=confusion_matrix(yy,pred,labels=range(c),normalize='true');axs[0,0].imshow(cm,vmin=0,vmax=1);axs[0,0].set_title('Target confusion matrix')
  axs[0,1].bar(range(c),rec*100);axs[0,1].set(title='Per-class target recall (%)',ylim=(0,100))
  axs[1,0].bar(np.arange(c)-.2,np.bincount(yy,minlength=c)/len(yy),.4,label='Truth');axs[1,0].bar(np.arange(c)+.2,np.bincount(pred,minlength=c)/len(yy),.4,label='Prediction');axs[1,0].legend()
  axs[1,1].plot(losses);axs[1,1].set_title('Training loss');fig.suptitle(name);fig.tight_layout();fig.savefig(stem.with_suffix('.png'),dpi=140);plt.close(fig)
  print('DONE',name,d['macro_f1'],flush=True)
for s,t in [('ACMv9','Citationv1'),('Citationv1','ACMv9')]:
 rr=[d for d in records if d['source']==s];assert len({d['audit']['source_indices_sha256'] for d in rr})==1,'author samples differ; comparison invalid'
(R/'initial_author_complete_v3.json').write_text(json.dumps(dict(trainings=4,scope='single-seed author-only initial comparison; hypergraph comparison pending',records=records),indent=2),encoding='utf8')

subprocess.run([sys.executable,str(R/'run_hypergraph_pilot_v3.py')],check=True)
