"""Pinned Geom-GCN WebKB release, common 1703 columns and five labels."""
from pathlib import Path
import hashlib,json
import requests
import numpy as np
import scipy.sparse as sp

ROOT=Path(__file__).resolve().parent;RAW=ROOT/'raw';PREP=ROOT/'prepared'
report=json.loads((ROOT/'data_audit.json').read_text(encoding='utf8'))
COMMIT='1124af17444d7fd09686504ec46caa3f39f4f632'
for name in ['cornell','texas','wisconsin']:
    files=[]
    for suffix in ['out1_node_feature_label.txt','out1_graph_edges.txt']:
        url=f'https://raw.githubusercontent.com/bingzhewei/geom-gcn/{COMMIT}/new_data/{name}/{suffix}'
        path=RAW/f'{name}_{suffix}'
        if not path.exists():
            r=requests.get(url,timeout=90);r.raise_for_status();path.write_bytes(r.content)
        report['files'][path.name]=dict(url=url,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        files.append(path)
    rows=[line.split('\t') for line in files[0].read_text().splitlines()[1:] if line.strip()]
    ids=np.array([int(r[0]) for r in rows]);mapping={int(v):i for i,v in enumerate(ids)}
    assert len(mapping)==len(ids)
    x=sp.csr_matrix(np.array([[int(v) for v in r[1].split(',')] for r in rows],dtype='float32'))
    y=np.array([int(r[2]) for r in rows],dtype='int64')
    e=np.array([[int(v) for v in line.split()] for line in files[1].read_text().splitlines()[1:] if line.strip()])
    r=np.array([mapping[int(v)] for v in e[:,0]]);c=np.array([mapping[int(v)] for v in e[:,1]])
    a=sp.csr_matrix((np.ones(len(e)),(r,c)),shape=(len(y),len(y)))
    a=a.maximum(a.T).tocsr();a.setdiag(0);a.eliminate_zeros();a.data[:]=1
    assert x.shape[1]==1703 and np.array_equal(np.unique(y),np.arange(5))
    key='webkb_'+name
    sp.save_npz(PREP/f'{key}_x.npz',x);sp.save_npz(PREP/f'{key}_a.npz',a);np.save(PREP/f'{key}_y.npy',y);np.save(PREP/f'{key}_original_ids.npy',ids)
    rr,cc=a.nonzero()
    report['domains'][key]=dict(family='WebKB',nodes=len(y),edges=a.nnz//2,features=x.shape[1],classes=5,
        counts=np.bincount(y).tolist(),isolated_fraction=float(np.mean(np.diff(a.indptr)==0)),
        homophily_reporting_only=float(np.mean(y[rr]==y[cc])),feature_rule='released common 1703-dimensional page word attributes',
        preprocessing='ID-aligned nodes; symmetrize edges, remove self loops and duplicates',source_commit=COMMIT)
    print(key,report['domains'][key],flush=True)
(ROOT/'data_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
