from pathlib import Path
import sys,json,torch,numpy as np,hashlib
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'vendor'),str(R/'author_modern'),str(R.parent/'UDAGCN_超图实验')]
from torch_geometric.data import Data
from fast_encoder import FastEncoder
import run_experiment as core
torch.set_num_threads(2)
epoch=json.loads((R/'protocol_staging.json').read_text(encoding='utf8'))['author_pilot_epochs'];O=R/f'author_pilot{epoch}';O.mkdir(exist_ok=True);path=O/'released_cache.json'
if path.exists():raise RuntimeError('Pinned result exists')
stem=R.parent/'E18_ImGDA_PALA对比/initial_author_results_v3/ImGDA_ACMv9_to_Citationv1_if20_seed0'
g=torch.load(str(stem)+'_graphs.pt',weights_only=True);idx=np.load(str(stem)+'_inputs.npz')['source_indices'];ck=torch.load(R/f'released_cache_epoch{epoch}_checkpoint.pt',weights_only=False)
s=Data(x=g['source_x'],y=g['source_y'],edge_index=g['source_edges']);torch.manual_seed(0);enc=FastEncoder(s,512,.1,6775,'cpu');enc.configure(g);clf=torch.nn.Sequential(torch.nn.Linear(512,5));enc.load_state_dict(ck['encoder']);clf.load_state_dict(ck['classifier']);torch.set_rng_state(ck['rng']);enc.eval();clf.eval()
with torch.no_grad():
 tp=clf(enc(g['target_x'],g['target_edges'],'target',False,'cpu')).softmax(-1).numpy()
 sr=clf(enc(s.x,s.edge_index,'source',True,'cpu')).softmax(-1).numpy();sn=clf(enc(s.x,s.edge_index,'source',False,'cpu')).softmax(-1).numpy()
y=s.y.numpy();yt=g['target_y'].numpy();counts=np.bincount(y);tail=np.flatnonzero(counts<counts.mean())
np.savez_compressed(O/'released_cache_predictions.npz',target_probabilities=tp,target_labels=yt,source_probabilities=sr,source_without_compensation=sn,source_labels=y,source_indices=idx)
d=dict(variant='released_cache',epochs=epoch,seed=0,metrics=core.metrics(tp.argmax(1),yt,5,tail),source_training_fit=core.metrics(sr.argmax(1),y,5,tail),source_without_compensation=core.metrics(sn.argmax(1),y,5,tail),history=ck['history'],source_counts=counts.tolist(),tail_classes=tail.tolist(),source_index_sha256=hashlib.sha256(idx.tobytes()).hexdigest(),initial_parameter_sha256=ck['initial_hash'],provenance='pinned checkpoint; reconstructed exact public eval forward from RNG saved immediately before evaluation; no retraining')
path.write_text(json.dumps(d,indent=2),encoding='utf8');print(d['metrics'])
