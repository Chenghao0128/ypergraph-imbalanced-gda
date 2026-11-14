from pathlib import Path
import torch,numpy as np,json
R=Path(__file__).resolve().parent
for folder in ['smoke_v2','smoke_v3']:
 for p in (R/folder).glob('*_graphs.pt'):
  g=torch.load(p,map_location='cpu',weights_only=True);print(p)
  for k,v in g.items():print(k,tuple(v.shape),bool(torch.isfinite(v).all()),float(v.min()),float(v.max()))
