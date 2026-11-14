from pathlib import Path
import sys,torch,numpy as np,json
import torch.nn.functional as F
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'vendor'),str(R/'author_modern')]
from torch_geometric.data import Data
from Models import GNNEncoder
from utils import sampling_anchor_nodes,cross_branch_prototype_contrastive_loss,cross_domain_contrastive_loss
torch.set_num_threads(2)
stem=R.parent/'E18_ImGDA_PALA对比/initial_author_results_v3/ImGDA_ACMv9_to_Citationv1_if20_seed0';g=torch.load(str(stem)+'_graphs.pt',weights_only=True);rebuilt=torch.load(R/'prepared/source_global_rebuilt.pt',weights_only=True);ck=torch.load(R/'author_pilot50/rebuilt_cache_checkpoint.pt',weights_only=False)
s=Data(x=g['source_x'],y=g['source_y'],edge_index=g['source_edges'],global_adj=rebuilt['edges']);enc=GNNEncoder(s,512,.1,6775,'cpu');clf=torch.nn.Sequential(torch.nn.Linear(512,5));enc.load_state_dict(ck['encoder']);clf.load_state_dict(ck['classifier'])
for l in enc.conv_layers:l.cache_dict['source']=(rebuilt['edges'],rebuilt['norm']);l.cache_dict['target']=(g['target_global_edges'],g['target_global_norm'])
la=sampling_anchor_nodes(s,200,False);ga=sampling_anchor_nodes(s,200,True);orig=torch.load(R.parent/'E18_ImGDA_PALA对比/runtime_singlethread/ImGDA/data/ACMv9/processed/data.pt',weights_only=False)[0];fc=orig.y.unique(return_counts=True)[1]
torch.set_rng_state(ck['rng']);enc.train();clf.train()
ls=enc(s.x,s.edge_index,'source',True,'cpu',use_ppmi=False);lt=enc(g['target_x'],g['target_edges'],'target',False,'cpu',use_ppmi=False);gs=enc(s.x,s.edge_index,'source',True,'cpu');gt=enc(g['target_x'],g['target_edges'],'target',False,'cpu')
cb=cross_branch_prototype_contrastive_loss(la,ga,ls,gs,s.y,fc,.5);cd=cross_domain_contrastive_loss(la,ga,ls,gs,lt+gt,s.y);ce=F.cross_entropy(clf(gs),s.y)
actual=dict(loss=float((cb+cd+ce).detach()),source_ce=float(ce.detach()),cross_branch=float(cb.detach()),cross_domain=float(cd.detach()))
first=json.loads((R/'author_results_rebuilt200_corrected/rebuilt_cache_history.jsonl').read_text().splitlines()[0]);errors={k:abs(actual[k]-first[k]) for k in actual};assert first['epoch']==51 and max(errors.values())<1e-4
report=dict(reference='native author GNN, step51 directly from saved post-eval RNG, no extra forward',fast_resume_first_step=first,native_values=actual,absolute_errors=errors,pass_=True)
(R/'resume_step51_verification.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
