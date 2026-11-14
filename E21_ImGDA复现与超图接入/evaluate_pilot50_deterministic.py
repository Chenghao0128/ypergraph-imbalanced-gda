from pathlib import Path
import sys,json,torch,numpy as np
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'vendor'),str(R/'author_modern'),str(R.parent/'UDAGCN_超图实验')]
from torch_geometric.data import Data
from fast_encoder import FastEncoder
import run_experiment as core
torch.set_num_threads(2)
stem=R.parent/'E18_ImGDA_PALA对比/initial_author_results_v3/ImGDA_ACMv9_to_Citationv1_if20_seed0';g=torch.load(str(stem)+'_graphs.pt',weights_only=True);rebuilt=torch.load(R/'prepared/source_global_rebuilt.pt',weights_only=True)
s=Data(x=g['source_x'],y=g['source_y'],edge_index=g['source_edges']);counts=torch.bincount(s.y).numpy();tail=np.flatnonzero(counts<counts.mean());O=R/'deterministic50';O.mkdir(exist_ok=True);reports=[]
for v in ['released_cache','rebuilt_cache','rebuilt_null','rebuilt_hyper']:
 p=R/'released_cache_epoch50_checkpoint.pt' if v=='released_cache' else R/'author_pilot50'/(v+'_checkpoint.pt');ck=torch.load(p,weights_only=False)
 torch.manual_seed(0);enc=FastEncoder(s,512,.1,6775,'cpu');enc.configure(g,None if v=='released_cache' else rebuilt);clf=torch.nn.Sequential(torch.nn.Linear(512,5));enc.load_state_dict(ck['encoder']);clf.load_state_dict(ck['classifier']);enc.eval();clf.eval()
 for d in enc.dropout_layers:d.eval()
 with torch.no_grad():probs=clf(enc(g['target_x'],g['target_edges'],'target',False,'cpu')).softmax(-1).numpy()
 d=dict(variant=v,epochs=50,metrics=core.metrics(probs.argmax(1),g['target_y'].numpy(),5,tail),note='fixed50 weights, dropout disabled only in posthoc inference; no retraining or selection')
 np.savez_compressed(O/(v+'_predictions.npz'),target_probabilities=probs,target_labels=g['target_y'].numpy());(O/(v+'.json')).write_text(json.dumps(d,indent=2));reports.append(d);print(v,d['metrics'],flush=True)
(O/'metrics.json').write_text(json.dumps(reports,indent=2))
