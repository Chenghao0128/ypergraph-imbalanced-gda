from pathlib import Path
import sys,json,torch,numpy as np
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'vendor'));torch.set_num_threads(2)
stem=R.parent/'E18_ImGDA_PALA对比/initial_author_results_v3/ImGDA_ACMv9_to_Citationv1_if20_seed0';g=torch.load(str(stem)+'_graphs.pt',weights_only=True);idx=torch.from_numpy(np.load(str(stem)+'_inputs.npz')['source_indices'])
base=R.parent/'E18_ImGDA_PALA对比/runtime_singlethread/ImGDA/data'
s=torch.load(base/'ACMv9/processed/data.pt',weights_only=False)[0];t=torch.load(base/'Citationv1/processed/data.pt',weights_only=False)[0]
x_ok=torch.equal(g['source_x'],s.x[idx]);y_ok=torch.equal(g['source_y'],s.y[idx]);tx_ok=torch.equal(g['target_x'],t.x);ty_ok=torch.equal(g['target_y'],t.y)
lookup=torch.full((len(s.y),),-1,dtype=torch.long);lookup[idx]=torch.arange(len(idx));mapped=lookup[s.edge_index];mask=(mapped>=0).all(0);reconstructed=mapped[:,mask];n=len(idx)
a=set((reconstructed[0]*n+reconstructed[1]).tolist());b=set((g['source_edges'][0]*n+g['source_edges'][1]).tolist());edge_ok=a==b;te_ok=torch.equal(g['target_edges'],t.edge_index)
d=dict(source_features_match_author_subset=x_ok,source_labels_match_author_subset=y_ok,source_edges_match_author_induced_graph=edge_ok,target_features_match_author=tx_ok,target_labels_match_author=ty_ok,target_edges_match_author=te_ok,source_nodes=len(idx),target_nodes=len(t.y),source_counts=torch.bincount(g['source_y']).tolist())
assert all([x_ok,y_ok,edge_ok,tx_ok,ty_ok,te_ok]);(R/'input_identity_verification.json').write_text(json.dumps(d,indent=2));print(d)
