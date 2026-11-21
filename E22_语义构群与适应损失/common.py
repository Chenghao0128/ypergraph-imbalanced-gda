from pathlib import Path
import sys,hashlib,json
import torch,numpy as np,scipy.sparse as sp
R=Path(__file__).resolve().parent;E21=R.parent/'E21_ImGDA复现与超图接入'
sys.path[:0]=[str(E21/'vendor'),str(E21/'author_modern'),str(E21),str(R.parent/'UDAGCN_超图实验')]
from torch_geometric.data import Data
from fast_encoder import FastEncoder
from utils import sampling_anchor_nodes,cross_branch_prototype_contrastive_loss,cross_domain_contrastive_loss
import run_experiment as core

def load_data():
 stem=R.parent/'E18_ImGDA_PALA对比/initial_author_results_v3/ImGDA_ACMv9_to_Citationv1_if20_seed0'
 g=torch.load(str(stem)+'_graphs.pt',weights_only=True);idx=np.load(str(stem)+'_inputs.npz')['source_indices'];rebuilt=torch.load(E21/'prepared/source_global_rebuilt.pt',weights_only=True)
 assert np.array_equal(idx,rebuilt['source_indices'].numpy())
 orig=torch.load(R.parent/'E18_ImGDA_PALA对比/runtime_singlethread/ImGDA/data/ACMv9/processed/data.pt',weights_only=False)[0]
 full_counts=torch.bincount(orig.y)
 return g,idx,rebuilt,full_counts

def source_data(g,rebuilt):return Data(x=g['source_x'],y=g['source_y'],edge_index=g['source_edges'],global_adj=rebuilt['edges'])
def parameter_hash(enc,clf):return hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for m in [enc,clf] for p in m.parameters())).hexdigest()
def tensor_hash(t):return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()

class TrialEncoder(FastEncoder):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  self.dropout_layers=torch.nn.ModuleList(self.dropout_layers)
 def isolated_hyper(self,graphs,epoch):
  # H cannot advance random streams used by original source/target branches.
  with torch.random.fork_rng(devices=[]):
   torch.manual_seed(1_000_000+self.experiment_seed*10_000+epoch)
   return self(graphs['source_x'],graphs['source_edges'],'hyper',True,'cpu')

def new_model(g,rebuilt,h,seed=0):
 torch.manual_seed(seed)
 enc=TrialEncoder(source_data(g,rebuilt),512,.1,g['source_x'].shape[1],'cpu');enc.experiment_seed=seed;enc.configure(g,rebuilt,h)
 clf=torch.nn.Sequential(torch.nn.Linear(512,int(g['source_y'].max())+1))
 return enc,clf

def encode_views(enc,clf,g,epoch,structure,eta=.25):
 # Common schedule retained even in source-only loss condition; target labels absent.
 ls=enc(g['source_x'],g['source_edges'],'source',True,'cpu',use_ppmi=False)
 lt=enc(g['target_x'],g['target_edges'],'target',False,'cpu',use_ppmi=False)
 gs=enc(g['source_x'],g['source_edges'],'source',True,'cpu')
 gt=enc(g['target_x'],g['target_edges'],'target',False,'cpu')
 if structure!='baseline':
  hs=enc.isolated_hyper(g,epoch)
  if eta!=0:gs=(1-eta)*gs+eta*hs
 return ls,lt,gs,gt

def compute_loss(enc,clf,g,epoch,structure,recipe,anchors,full_counts,eta=.25):
 ls,lt,gs,gt=encode_views(enc,clf,g,epoch,structure,eta)
 ce=torch.nn.functional.cross_entropy(clf(gs),g['source_y']);cb=cd=None
 if recipe=='full':
  la,ga=anchors;cb=cross_branch_prototype_contrastive_loss(la,ga,ls,gs,g['source_y'],full_counts,.5);cd=cross_domain_contrastive_loss(la,ga,ls,gs,lt+gt,g['source_y'])
 loss=ce if recipe=='source' else ce+cb+cd
 return loss,ce,cb,cd
