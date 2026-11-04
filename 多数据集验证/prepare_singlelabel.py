"""Explicit benchmark derivation: drop multi-label nodes; no label argmax loss.
This is dataset preparation, not using target labels for training/model selection.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import scipy.io as sio
import scipy.sparse as sp

ROOT=Path(__file__).resolve().parent
out=ROOT/'prepared';out.mkdir(exist_ok=True)
audit=json.loads((ROOT/'data_audit.json').read_text(encoding='utf8'))
report={'source_audit':'data_audit.json','policy':'retain exactly-one-label nodes; induced graph; shared released feature columns retained',
        'training_target_labels':'target class values for evaluation only; cardinality filter defines the benchmark', 'domains':{}}
for name,raw_name in [('acm','acmv9'),('citation','citationv1'),('dblp','dblpv7')]:
    f=ROOT/'raw'/(raw_name+'.mat')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==audit['datasets'][raw_name]['sha256']
    d=sio.loadmat(f)
    group=d['group'].toarray() if sp.issparse(d['group']) else d['group']
    assert group.shape[1]==5 and np.isin(group,[0,1]).all()
    ids=np.flatnonzero(group.sum(1)==1)
    x=sp.csr_matrix(d['attrb'])[ids].astype('float32')
    a=sp.csr_matrix(d['network'])[ids][:,ids]
    a=a.maximum(a.T).tocsr();a.data[:]=1;a.setdiag(0);a.eliminate_zeros()
    y=group[ids].argmax(1).astype('int64')
    assert x.shape[1]==6775 and set(y)==set(range(5))
    sp.save_npz(out/f'{name}_x.npz',x);sp.save_npz(out/f'{name}_a.npz',a)
    np.save(out/f'{name}_y.npy',y);np.save(out/f'{name}_original_ids.npy',ids)
    report['domains'][name]={'raw_name':raw_name,'original_nodes':len(group),'retained_nodes':len(ids),
                             'dropped_multilabel_nodes':int(np.count_nonzero(group.sum(1)>1)),
                             'undirected_edges':int(a.nnz//2),'features':x.shape[1],'classes':5,
                             'class_counts':np.bincount(y).tolist(),'isolated_fraction':float(np.mean(np.diff(a.indptr)==0)),
                             'node_mapping_sha256':hashlib.sha256(ids.tobytes()).hexdigest()}
(ROOT/'singlelabel_audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print(json.dumps(report,indent=2))
