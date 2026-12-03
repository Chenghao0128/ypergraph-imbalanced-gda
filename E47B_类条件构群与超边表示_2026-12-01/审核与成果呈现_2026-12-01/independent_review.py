"""Independent E47B audit; append-only review output, no training or artifact edits."""
from pathlib import Path
import csv,json,hashlib,datetime,importlib.util
import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support,confusion_matrix,accuracy_score
R=Path(r'E:\知识图谱图的域迁移问题\实验\E47B_类条件构群与超边表示_2026-12-01');S=R/'summary';O=R/'审核与成果呈现_2026-12-01'
T=['airport_usa_to_airport_europe','twitch_es_to_twitch_de']
V=['baseline','binary','top5_linear','rule_linear','top5_edge','rule_edge','random5_linear','matched_linear','matched_edge','top5_node']
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
def rows(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def savecsv(p,rs):
 assert not p.exists()
 with open(p,'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def choose(rs,**kw):return [r for r in rs if all(str(r[k])==str(v) for k,v in kw.items())]
assert not (O/'独立核验.json').exists();O.mkdir(exist_ok=True)
train=read(R/'training_manifest.json');ver=read(S/'verification.json');close=read(S/'closeout_manifest.json')
issues=[];hashes=0
for fn,h in train['files'].items():assert sha(R/fn)==h,fn;hashes+=1
for fn,e in close['files'].items():assert sha(R/fn)==e['sha256'],fn;hashes+=1
for fn,h in close.get('external_files',{}).items():
 if sha(R.parent/fn)!=h:issues.append(dict(kind='external_document_changed_since_closeout',path=fn))
for fn,h in read(R/'dependency_manifest.json')['files'].items():assert sha(Path(fn))==h,fn
assert sha(R/'training_manifest.json')==ver['training_manifest_sha256']
assert train['completed_at']<ver['completed_at']<close['completed_at']
print('HASH_AND_CHRONOLOGY_OK',hashes,flush=True)
spec=importlib.util.spec_from_file_location('review_execution',R/'run.py');run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)
e40,m=run.modules();stored=rows(S/'metrics_seedwise.csv');storedclass=rows(S/'classes_seedwise.csv');storedmeans=rows(S/'metrics_three_seed.csv')
actual=[];cl=[];replays=[];support=[];identities=[]
for task in T:
 target='airport_europe' if task.startswith('airport') else 'twitch_de'
 truthfile=next(R.parent.glob('E33_*'))/'prepared'/f'{target}_full.pt'
 y=torch.load(truthfile,weights_only=False)['y'].numpy();C=int(y.max())+1
 for seed in range(3):
  prs=[];prep=R/'prepared'/task/f'seed{seed}';meta=read(prep/'manifest.json')
  for v in V:
   d=R/task/f'{v}_seed{seed}';p=read(d/'protocol.json');done=read(d/'complete.json');h=read(d/'history.json');prs.append(p)
   assert len(h)==50 and h[-1]['epoch']==50
   assert sha(d/'checkpoint_0050.pt')==done['checkpoint_sha256']
   out=np.load(d/'predictions_no_target.npz');logits=out['target_logits'];prob=torch.softmax(torch.from_numpy(logits),1).numpy();pred=prob.argmax(1)
   assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1,atol=1e-6)
   pp,rr,ff,nn=precision_recall_fscore_support(y,pred,labels=range(C),zero_division=0);cm=confusion_matrix(y,pred,labels=range(C));tp=cm.diagonal()
   mp=np.divide(tp,cm.sum(0),out=np.zeros(C,dtype=float),where=cm.sum(0)>0);mr=tp/cm.sum(1);mf=np.divide(2*mp*mr,mp+mr,out=np.zeros(C),where=mp+mr>0)
   assert np.allclose(mp,pp) and np.allclose(mr,rr) and np.allclose(mf,ff)
   tail=int(np.bincount(out['source_y']).argmin())
   row=dict(task=task,seed=seed,variant=v,accuracy=float(accuracy_score(y,pred)),macro_f1=float(mf.mean()),tail_recall=float(mr[tail]),max_prediction_fraction=float(np.bincount(pred,minlength=C).max()/len(y)))
   old=choose(stored,task=task,seed=seed,variant=v)[0]
   for k in ['accuracy','macro_f1','tail_recall','max_prediction_fraction']:assert abs(row[k]-float(old[k]))<1e-12,(task,seed,v,k)
   actual.append(row)
   for c in range(C):
    oldc=choose(storedclass,task=task,seed=seed,variant=v,cls=c)[0]
    for k,a in [('precision',mp[c]),('recall',mr[c]),('f1',mf[c])]:assert abs(float(oldc[k])-a)<1e-12
    cl.append(dict(task=task,seed=seed,variant=v,cls=c,precision=float(mp[c]),recall=float(mr[c]),f1=float(mf[c])))
   ss,tt,gg,enc,clf,extra,B,anchors,mode=run.setup(task,seed,v,e40,m)
   ck=torch.load(d/'checkpoint_0050.pt',weights_only=False);assert ck['epoch']==50
   enc.load_state_dict(ck['encoder']);clf.load_state_dict(ck['classifier']);extra.load_state_dict(ck['extra']);enc.eval();clf.eval();extra.eval()
   with torch.no_grad():
    z=enc(gg['target_x'],gg['target_edges'],'target',False,'cpu') if v=='baseline' else run.representation(enc,B['target'],'target',extra,mode)
    replay=clf(z).numpy()
   error=float(np.abs(replay-logits).max());assert error<1e-6
   replays.append(dict(task=task,seed=seed,variant=v,checkpoint_replay_max_error=error,metric_match=True))
   print('AUDITED',task,seed,v,flush=True)
  for key in ['base_parameter_hash','extra_initial_hash','source_indices_sha256']:assert len({p[key] for p in prs})==1
  assert all(p['anchors_sha256']==prs[0]['anchors_sha256'] for p in prs)
  identities.append(dict(task=task,seed=seed,all_ten_initial_backbones_equal=True,all_ten_initial_extra_modules_equal=True,source_indices_and_anchors_equal=True))
  for dom,yy in [('source',ss['y'].numpy()),('target',y)]:
   mm=np.load(prep/f'{dom}_members.npz');assert np.array_equal((mm['rule']>=0).sum(1),(mm['matched']>=0).sum(1))
   assert meta['matrices'][dom+'_rule']['total_groups']==meta['matrices'][dom+'_matched']['total_groups']
   for kind in mm.files:
    for i,row in enumerate(mm[kind]):
     vs=row[row>=0];assert len(set(vs))==len(vs) and i not in vs and ((vs>=0)&(vs<len(yy))).all()
    for c in range(C):
     centers=np.flatnonzero(yy==c);accepted=[i for i in centers if (mm[kind][i]>=0).sum()>0];pairs=[(i,int(j)) for i in accepted for j in mm[kind][i] if j>=0]
     support.append(dict(task=task,seed=seed,domain=dom,kind=kind,cls=c,centers=len(centers),accepted_centers=len(accepted),coverage=len(accepted)/len(centers),pair_purity=float(np.mean([yy[i]==yy[j] for i,j in pairs])) if pairs else ''))
means=[]
for task in T:
 for v in V:
  rs=choose(actual,task=task,variant=v);old=choose(storedmeans,task=task,variant=v)[0];row=dict(task=task,variant=v)
  for k in ['accuracy','macro_f1','tail_recall','max_prediction_fraction']:
   vals=np.array([r[k] for r in rs]);row[k+'_mean']=float(vals.mean());row[k+'_sd']=float(vals.std(ddof=1));assert abs(row[k+'_mean']-float(old[k+'_mean']))<1e-12 and abs(row[k+'_sd']-float(old[k+'_sd']))<1e-12
  means.append(row)
contrasts=[]
for row in rows(S/'paired_effects.csv'):
 task=row['task'];seed=int(row['seed']);by={r['variant']:r for r in choose(actual,task=task,seed=seed)}
 if row['comparison']=='factorial_interaction':value=100*((by['rule_edge']['macro_f1']-by['rule_linear']['macro_f1'])-(by['top5_edge']['macro_f1']-by['top5_linear']['macro_f1']))
 else:value=100*(by[row['variant_a']]['macro_f1']-by[row['variant_b']]['macro_f1'])
 assert abs(value-float(row['macro_f1_difference_pp']))<1e-12
 contrasts.append(dict(task=task,seed=seed,comparison=row['comparison'],difference_pp=value))
savecsv(O/'独立复算_逐种子.csv',actual);savecsv(O/'独立复算_三种子.csv',means);savecsv(O/'独立复算_逐类.csv',cl);savecsv(O/'独立复算_配对效应.csv',contrasts);savecsv(O/'独立复算_结构支持.csv',support);savecsv(O/'独立复算_检查点重放.csv',replays)
result=dict(completed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),status='numeric_and_artifact_checks_passed_interpretation_needs_correction',
 audited_runs=60,checkpoint_replays=60,max_replay_error=max(r['checkpoint_replay_max_error'] for r in replays),all_metrics_and_sample_sd_match=True,paired_effects_match=True,
 training_and_closeout_hash_checks=hashes,external_document_changes=issues,training_precedes_evaluation=True,member_validity_and_matched_counts_pass=True,
 runtime_initialization_identity_groups=identities,training_manifest_sha256=sha(R/'training_manifest.json'),original_review_sha256=sha(S/'审阅结论.md'),code_sha256=sha(__file__),
 limitation='Historical runtime isolation is supported by frozen code and logs; this retrospective audit is not proof that no external label access ever occurred.')
assert not (O/'独立核验.json').exists();(O/'独立核验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print('REVIEW_COMPLETE',json.dumps(result,ensure_ascii=False),flush=True)
for task in T:
 print('CONTRASTS',task)
 for name in sorted({r['comparison'] for r in contrasts}):
  vals=[r['difference_pp'] for r in choose(contrasts,task=task,comparison=name)];print(name,'mean',np.mean(vals),'seeds',vals,'positive',sum(x>0 for x in vals))
