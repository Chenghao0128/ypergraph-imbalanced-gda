import os,sys
from pathlib import Path
import numpy as np,scipy.sparse as sp,torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'超边与迁移诊断'));os.environ['E11_SEED']='200'
import train as t
x=sp.csr_matrix([[1,0],[1,0],[0,1],[0,1],[0,0]],dtype='float32');a=sp.csr_matrix((5,5))
for mode in ['source_mutual','source_coherent','source_weighted']:
 B,stats=t.construct(x,a,mode);P=torch.sparse.mm(B,B.transpose(0,1)).to_dense().numpy()
 assert np.isfinite(P).all() and np.allclose(P,P.T)
 assert P[0,2]==0 or mode=='source_weighted'
 assert P[4,4]>0
 print(mode,stats)
print('PASS finite symmetric operator, incompatible-group exclusion, isolated-node support')
