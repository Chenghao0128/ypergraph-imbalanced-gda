from common import *
import argparse,time,random,os,traceback,psutil,gc
from sklearn.metrics import precision_recall_fscore_support

def code_fingerprint():
 paths=[R/'common.py',R/'train.py',R/'protocol.json',E21/'fast_encoder.py',E21/'author_modern/Models.py',E21/'author_modern/utils.py',E21/'vendor/torch_geometric/inspector.py']
 d={str(p.relative_to(R.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
 return hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest(),d

def acquire_lock(path):
 record=dict(pid=os.getpid(),create_time=psutil.Process().create_time())
 try:
  with path.open('x',encoding='utf8') as f:json.dump(record,f)
 except FileExistsError:
  previous=json.loads(path.read_text())
  try:
   proc=psutil.Process(previous['pid'])
   if abs(proc.create_time()-previous['create_time'])<.01:raise RuntimeError('Training already active: '+str(path))
  except psutil.NoSuchProcess:pass
  path.rename(path.with_name('stale_lock_'+str(time.time_ns())+'.json'))
  with path.open('x',encoding='utf8') as f:json.dump(record,f)
 return record

def class_metrics(prob,y):
 pr,re,f1,sup=precision_recall_fscore_support(y,prob.argmax(1),labels=range(prob.shape[1]),zero_division=0)
 return [dict(class_id=k,precision=float(pr[k]),recall=float(re[k]),f1=float(f1[k]),support=int(sup[k]),predicted_count=int((prob.argmax(1)==k).sum())) for k in range(prob.shape[1])]

def run_condition(g,idx,rebuilt,full_counts,h,structure,recipe):
 name=structure+'_'+recipe;O=R/'results'/name;O.mkdir(parents=True,exist_ok=True);result_path=O/'result.json'
 if result_path.exists():
  existing=json.loads(result_path.read_text());assert existing['epochs']==200 and (O/'predictions.npz').exists();print('SKIP',name,flush=True);return
 lock_path=O/'run.lock';lock=acquire_lock(lock_path);attempt=1+len(list(O.glob('history_attempt*.jsonl')));trace=O/f'history_attempt{attempt}.jsonl';started=time.time()
 try:
  fingerprint,hashes=code_fingerprint();random.seed(0);np.random.seed(0);enc,clf=new_model(g,rebuilt,h);initial=parameter_hash(enc,clf);opt=torch.optim.Adam([p for m in [enc,clf] for p in m.parameters()],lr=.01,weight_decay=.001)
  source=source_data(g,rebuilt);anchors=(sampling_anchor_nodes(source,200,False),sampling_anchor_nodes(source,200,True));history=[];start_epoch=0
  snapshots=sorted(O.glob('checkpoint_epoch*.pt'))
  if snapshots:
   ck=torch.load(snapshots[-1],weights_only=False)
   assert ck['code_fingerprint']==fingerprint and ck['phase']=='after_optimizer_step_no_interepoch_eval' and ck['initial_parameter_sha256']==initial
   enc.load_state_dict(ck['encoder']);clf.load_state_dict(ck['classifier']);opt.load_state_dict(ck['optimizer']);torch.set_rng_state(ck['torch_rng']);np.random.set_state(ck['numpy_rng']);random.setstate(ck['python_rng']);history=ck['history'];start_epoch=ck['epoch']
   print('RESUME',name,start_epoch,flush=True)
  audit=dict(name=name,structure=structure,recipe=recipe,seed=0,epochs=200,attempt=attempt,code_fingerprint=fingerprint,code_hashes=hashes,source_indices_sha256=hashlib.sha256(idx.tobytes()).hexdigest(),initial_parameter_sha256=initial,hypergraph_sha256=None if h is None else tensor_hash(h.values()),anchor_counts=[np.bincount(g['source_y'][a].numpy(),minlength=5).tolist() for a in anchors],loss_recipe='CE' if recipe=='source' else 'CE+public_CB+public_CD',eval='registered Dropout disabled in eval; final epoch only',start_epoch=start_epoch)
  (O/f'audit_attempt{attempt}.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
  # True target labels are kept outside all loss-function inputs.
  train_graphs={k:v for k,v in g.items() if k!='target_y'}
  for epoch in range(start_epoch+1,201):
   enc.train();clf.train();opt.zero_grad();loss,ce,cb,cd=compute_loss(enc,clf,train_graphs,epoch,structure,recipe,anchors,full_counts)
   assert torch.isfinite(loss),'nonfinite training loss';loss.backward();opt.step()
   rec=dict(epoch=epoch,loss=float(loss.detach()),source_ce=float(ce.detach()),cross_branch=None if cb is None else float(cb.detach()),cross_domain=None if cd is None else float(cd.detach()),attempt=attempt,attempt_seconds=time.time()-started);history.append(rec)
   with trace.open('a',encoding='utf8') as f:f.write(json.dumps(rec)+'\n')
   if epoch%25==0:print(name,epoch,'loss',round(rec['loss'],5),'seconds',round(time.time()-started,1),flush=True)
   if epoch%50==0:
    path=O/f'checkpoint_epoch{epoch:04d}.pt'
    if path.exists():raise RuntimeError('Refuse to overwrite checkpoint evidence')
    ck=dict(encoder=enc.state_dict(),classifier=clf.state_dict(),optimizer=opt.state_dict(),epoch=epoch,torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),history=history,code_fingerprint=fingerprint,initial_parameter_sha256=initial,phase='after_optimizer_step_no_interepoch_eval')
    temporary=path.with_suffix('.tmp');torch.save(ck,temporary);temporary.rename(path)
  enc.eval();clf.eval();assert all(not m.training for m in enc.dropout_layers);eval_rng=torch.get_rng_state().clone()
  with torch.no_grad():
   target_logits=clf(enc(g['target_x'],g['target_edges'],'target',False,'cpu'));tp=target_logits.softmax(-1).numpy()
   repeated=clf(enc(g['target_x'],g['target_edges'],'target',False,'cpu'));assert torch.equal(target_logits,repeated)
   gs=enc(g['source_x'],g['source_edges'],'source',True,'cpu');without_h=clf(gs).softmax(-1).numpy()
   if structure!='baseline':gs=.75*gs+.25*enc.isolated_hyper(train_graphs,200)
   source_prob=clf(gs).softmax(-1).numpy();source_no_comp=clf(enc(g['source_x'],g['source_edges'],'source',False,'cpu')).softmax(-1).numpy()
  assert torch.equal(eval_rng,torch.get_rng_state()),'deterministic evaluation must not consume main RNG'
  y=g['source_y'].numpy();yt=g['target_y'].numpy();counts=np.bincount(y);tail=np.flatnonzero(counts<counts.mean())
  np.savez_compressed(O/'predictions.npz',target_probabilities=tp,target_predictions=tp.argmax(1),target_labels=yt,source_probabilities=source_prob,source_without_h=without_h,source_without_compensation=source_no_comp,source_labels=y,source_indices=idx)
  result=dict(**audit,metrics=core.metrics(tp.argmax(1),yt,5,tail),target_per_class=class_metrics(tp,yt),source_training_fit=core.metrics(source_prob.argmax(1),y,5,tail),source_without_h_fit=core.metrics(without_h.argmax(1),y,5,tail),source_without_compensation_fit=core.metrics(source_no_comp.argmax(1),y,5,tail),source_counts=counts.tolist(),tail_classes=tail.tolist(),history=history,final_parameter_sha256=parameter_hash(enc,clf),deterministic_eval_exact=True,attempt_seconds=time.time()-started,parameter_count=sum(p.numel() for m in [enc,clf] for p in m.parameters()))
  result_path.write_text(json.dumps(result,indent=2),encoding='utf8');print('DONE',name,result['metrics'],flush=True)
 except BaseException as exc:
  (O/f'failure_attempt{attempt}.json').write_text(json.dumps(dict(error=repr(exc),traceback=traceback.format_exc()),indent=2),encoding='utf8');raise
 finally:
  if lock_path.exists():
   current=json.loads(lock_path.read_text())
   if current==lock:lock_path.unlink()
 gc.collect()

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--structure',choices=['baseline','top5','semantic'],required=True);args=ap.parse_args();torch.set_num_threads(2)
 if not (R/'protocol_verification.json').exists():raise RuntimeError('Protocol checks must pass before training')
 g,idx,rebuilt,full_counts=load_data();h=None if args.structure=='baseline' else core.sparse_tensor(sp.load_npz(R/'prepared'/(args.structure+'.npz')))
 for recipe in ['source','full']:run_condition(g,idx,rebuilt,full_counts,h,args.structure,recipe)
