from common import *
import gc

torch.set_num_threads(2);g,idx,rebuilt,fc=load_data();records=[]
for structure in ['baseline','top5','semantic']:
 h=None if structure=='baseline' else core.sparse_tensor(sp.load_npz(R/'prepared'/(structure+'.npz')))
 if structure!='baseline':
  b=sp.load_npz(R/'prepared'/(structure+'.npz'));digest=hashlib.sha256(b.indptr.tobytes()+b.indices.tobytes()+b.data.tobytes()).hexdigest();assert digest==json.loads((R/'prepared'/(structure+'.json')).read_text())['B_sha256']
 for recipe in ['source','full']:
  name=structure+'_'+recipe;O=R/'results'/name;d=json.loads((O/'result.json').read_text());ck=torch.load(O/'checkpoint_epoch0200.pt',weights_only=False);z=np.load(O/'predictions.npz');enc,clf=new_model(g,rebuilt,h);enc.load_state_dict(ck['encoder']);clf.load_state_dict(ck['classifier']);enc.eval();clf.eval()
  assert parameter_hash(enc,clf)==d['final_parameter_sha256'];assert ck['phase']=='after_optimizer_step_no_interepoch_eval' and ck['epoch']==200 and len(ck['history'])==200
  steps=sorted(set(float(v['step']) for v in ck['optimizer']['state'].values()));assert steps==[200.]
  before=torch.get_rng_state().clone()
  with torch.no_grad():p=clf(enc(g['target_x'],g['target_edges'],'target',False,'cpu')).softmax(-1).numpy()
  error=float(np.abs(p-z['target_probabilities']).max());assert error==0 and torch.equal(before,torch.get_rng_state())
  records.append(dict(name=name,checkpoint_probability_replay_max_error=error,final_parameters_hash_match=True,optimizer_steps=steps,construction_hash_pass=True,eval_rng_unchanged=True));print('REPLAY PASS',name,flush=True)
  del enc,clf,ck;gc.collect()
(R/'checkpoint_verification.json').write_text(json.dumps(records,indent=2),encoding='utf8')
