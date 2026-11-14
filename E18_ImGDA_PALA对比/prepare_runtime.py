from pathlib import Path
import shutil,zipfile,json,hashlib
R=Path(__file__).resolve().parent
for method in ['ImGDA','PALA']:
 src=next((R/'reference').glob(method+'-*'));dest=R/'runtime'/method
 if dest.exists():raise RuntimeError('Runtime exists; do not overwrite evidence')
 shutil.copytree(src,dest)
 for folder in ['data','tmp']:
  for z in list((dest/folder).glob('*.zip')):
   zz=zipfile.ZipFile(z)
   for name in zz.namelist():assert (dest/folder/name).resolve().is_relative_to((dest/folder).resolve())
   zz.extractall(dest/folder)
 # CPU device portability only; leave numerical formulas and RNG schedule unchanged.
 conv=dest/'GNN/cached_gcn_conv.py';s=conv.read_text(encoding='utf8').replace(".to('cuda')",'.to(x.device)');conv.write_text(s,encoding='utf8')
 models=dest/'Models.py';s=models.read_text(encoding='utf8')
 if method=='PALA':
  s='import os\n'+s;s=s.replace('num_class = target_data.y.max().item()+1',"num_class = int(os.environ['E18_NUM_CLASSES'])").replace('num_class=target_data.y.max().item()+1',"num_class=int(os.environ['E18_NUM_CLASSES'])").replace('num_class = target_data.y.max().item() + 1',"num_class = int(os.environ['E18_NUM_CLASSES'])")
 models.write_text(s,encoding='utf8')
 main=dest/'main.py';s=main.read_text(encoding='utf8')
 s='import os,json,hashlib\n'+s
 # Explicit deterministic sampling before graph preparation.
 s=s.replace('args = getargs()',"args = getargs()\nrandom.seed(0);np.random.seed(0);torch.manual_seed(0)\nos.environ['E18_NUM_CLASSES']=str(int(os.environ.get('E18_NUM_CLASSES','5')))")
 s=s.replace('random.seed(time)',"random.seed(int(os.environ.get('E18_TRAIN_SEED',time)))").replace('np.random.seed(time)',"np.random.seed(int(os.environ.get('E18_TRAIN_SEED',time)))").replace('torch.manual_seed(time)',"torch.manual_seed(int(os.environ.get('E18_TRAIN_SEED',time)))")
 # Never choose epoch based on target test performance.
 s=s.replace('if f1_micro > best_f1_micro:', 'if epoch == args.epochs - 1:')
 marker='loss_func = nn.CrossEntropyLoss().to(args.device)'
 audit="""source_idx=train_node_indices.cpu().numpy()
with open('tmp/'+imbalance_cache_name+'.pkl','rb') as f:sa,sn=pickle.load(f)
with open('tmp/'+args.target+'.pkl','rb') as f:ta,tn=pickle.load(f)
torch.save({'source_x':x_train.cpu(),'source_y':y_train.cpu(),'source_edges':new_edge_index.cpu(),'source_global_edges':sa.cpu(),'source_global_norm':sn.cpu(),'target_x':target_data.x.cpu(),'target_y':target_data.y.cpu(),'target_edges':target_data.edge_index.cpu(),'target_global_edges':ta.cpu(),'target_global_norm':tn.cpu()},os.environ['E18_OUTPUT']+'_graphs.pt')
np.savez_compressed(os.environ['E18_OUTPUT']+'_inputs.npz',source_indices=source_idx,source_y=y_train.cpu().numpy(),target_y=target_data.y.cpu().numpy())
audit={'source_counts':torch.bincount(y_train).tolist(),'source_indices_sha256':hashlib.sha256(source_idx.tobytes()).hexdigest(),'source_nodes':len(y_train),'target_nodes':len(target_data.y),'features':int(x_train.shape[1]),'cache_max_source':int(source_edge_index.max()),'cache_max_target':int(target_edge_index.max())}
assert int(source_edge_index.max())<len(y_train) and int(target_edge_index.max())<len(target_data.y),'cache nodes mismatch'
with open(os.environ['E18_OUTPUT']+'_audit.json','w') as f:json.dump(audit,f,indent=2)
"""
 s=s.replace(marker,marker+"\nos.environ['E18_NUM_CLASSES']=str(int(y_train.max().item())+1)\n"+audit)
 s=s.replace('loss.backward()',"assert torch.isfinite(loss), 'nonfinite training loss'\n    with open(os.environ['E18_OUTPUT']+'_loss.jsonl','a') as f: f.write(json.dumps({'loss':float(loss.detach())})+'\\n')\n    loss.backward()")
 # Capture exactly the author's existing evaluation forwards, without additional RNG use.
 s=s.replace('preds = logits.argmax(dim=1)',"np.save(os.environ['E18_OUTPUT']+'_last_logits.npy',logits.detach().cpu().numpy())\n    preds = logits.argmax(dim=1)")
 main.write_text(s,encoding='utf8')
 bootstrap="""import torch,io,runpy,sys
from pathlib import Path
torch.set_num_threads(2)
torch.storage._load_from_bytes=lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
runpy.run_path(str(Path(__file__).with_name('main.py')),run_name='__main__')
"""
 (dest/'cpu_entry.py').write_text(bootstrap,encoding='utf8')
 (dest/'modification_record.json').write_text(json.dumps(dict(method=method,changes=['CPU hardcoding portability','CPU remap serialized tensor storage','seed0 before deterministic data preparation','fixed final epoch replaces target-best epoch','capture existing forward logits without extra RNG','source-defined class count for PALA ELR'],original_main_sha256=hashlib.sha256((src/'main.py').read_bytes()).hexdigest(),adapted_main_sha256=hashlib.sha256(main.read_bytes()).hexdigest()),indent=2),encoding='utf8')
print('Runtime copies prepared; author snapshots untouched',flush=True)
