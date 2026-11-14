from pathlib import Path
import sys,json,torch,numpy as np
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'vendor'),str(R/'author_modern'),str(R.parent/'UDAGCN_超图实验')]
from torch_geometric.data import Data
from fast_encoder import FastEncoder
import run_experiment as core
torch.set_num_threads(2)
stem=R.parent/'E18_ImGDA_PALA对比/initial_author_results_v3/ImGDA_ACMv9_to_Citationv1_if20_seed0';g=torch.load(str(stem)+'_graphs.pt',weights_only=True);rebuilt=torch.load(R/'prepared/source_global_rebuilt.pt',weights_only=True)
s=Data(x=g['source_x'],y=g['source_y'],edge_index=g['source_edges']);counts=torch.bincount(s.y).numpy();tail=np.flatnonzero(counts<counts.mean());O=R/'deterministic_evaluation_corrected';O.mkdir(exist_ok=True);reports=[]
for variant in ['released_cache','rebuilt_cache','rebuilt_null','rebuilt_hyper']:
 folder=R/('author_results_200' if variant=='released_cache' else 'author_results_rebuilt200_corrected');ck=torch.load(folder/(variant+'_checkpoint.pt'),weights_only=False);saved=np.load(folder/(variant+'_predictions.npz'))['target_probabilities']
 torch.manual_seed(0);enc=FastEncoder(s,512,.1,6775,'cpu');enc.configure(g,None if variant=='released_cache' else rebuilt);clf=torch.nn.Sequential(torch.nn.Linear(512,5));enc.load_state_dict(ck['encoder']);clf.load_state_dict(ck['classifier']);enc.eval();clf.eval();torch.set_rng_state(ck.get('rng_before_eval',ck['rng']))
 assert all(d.training for d in enc.dropout_layers)
 with torch.no_grad():replayed=clf(enc(g['target_x'],g['target_edges'],'target',False,'cpu')).softmax(-1).numpy()
 available='rng_before_eval' in ck
 err=float(np.abs(saved-replayed).max()) if available else None
 if available:assert np.allclose(saved,replayed,atol=1e-7,rtol=1e-6)
 for d in enc.dropout_layers:d.eval()
 with torch.no_grad():det=clf(enc(g['target_x'],g['target_edges'],'target',False,'cpu')).softmax(-1).numpy();again=clf(enc(g['target_x'],g['target_edges'],'target',False,'cpu')).softmax(-1).numpy()
 assert np.array_equal(det,again)
 np.savez_compressed(O/(variant+'_predictions.npz'),target_probabilities=det,target_labels=g['target_y'].numpy())
 report=dict(variant=variant,epochs=200,checkpoint_replay_max_error=err,checkpoint_replay_available=available,saved_rng_position='pre and post eval' if available else 'post eval only; original draw cannot be replayed',deterministic_repeat_exact=True,metrics=core.metrics(det.argmax(1),g['target_y'].numpy(),5,tail),public_eval_metrics=core.metrics(saved.argmax(1),g['target_y'].numpy(),5,tail),note='post-training only: disable list-held Dropout for deterministic inference; no retraining, no checkpoint/parameter selection')
 reports.append(report);(O/(variant+'.json')).write_text(json.dumps(report,indent=2));print(variant,report['metrics'],flush=True)
(O/'verification.json').write_text(json.dumps(reports,indent=2))
