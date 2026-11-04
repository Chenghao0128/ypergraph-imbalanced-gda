"""E09: author/SNAP data, common node-feature/label spaces, no PyG needed."""
from pathlib import Path
import csv,hashlib,io,json,zipfile
import requests
import numpy as np
import scipy.sparse as sp

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'raw';PREP=ROOT/'prepared'
RAW.mkdir(exist_ok=True);PREP.mkdir(exist_ok=True)
COMMIT='77b4cc63e79a37b1496f340c7772d932038417ec'
session=requests.Session()
report=dict(date='2026-11-05',protocol='full graph features, then induced source IF sampling; no target labels for training',files={},domains={})
def obtain(url,path):
    if not path.exists():
        with session.get(url,stream=True,timeout=(30,180)) as r:
            r.raise_for_status()
            with path.open('wb') as f:
                for chunk in r.iter_content(1024*1024):f.write(chunk)
    report['files'][path.name]=dict(url=url,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return path
def save(name,x,a,y,extra):
    a=a.maximum(a.T).tocsr();a.setdiag(0);a.eliminate_zeros();a.data[:]=1
    assert x.shape[0]==a.shape[0]==len(y) and np.isfinite(x.data).all()
    assert np.array_equal(np.unique(y),np.arange(len(np.unique(y))))
    sp.save_npz(PREP/f'{name}_x.npz',x);sp.save_npz(PREP/f'{name}_a.npz',a);np.save(PREP/f'{name}_y.npy',y)
    r,c=a.nonzero()
    report['domains'][name]=dict(nodes=len(y),edges=a.nnz//2,features=x.shape[1],classes=len(np.unique(y)),
        counts=np.bincount(y).tolist(),isolated_fraction=float(np.mean(np.diff(a.indptr)==0)),
        homophily_reporting_only=float(np.mean(y[r]==y[c])),**extra)
    print(name,report['domains'][name],flush=True)

airports={}
for country in ['brazil','europe','usa']:
    edge=obtain(f'https://raw.githubusercontent.com/leoribeiro/struc2vec/{COMMIT}/graph/{country}-airports.edgelist',RAW/f'{country}_edges.txt')
    label=obtain(f'https://raw.githubusercontent.com/leoribeiro/struc2vec/{COMMIT}/graph/labels-{country}-airports.txt',RAW/f'{country}_labels.txt')
    e=np.loadtxt(edge,dtype=int)
    rows=[]
    for line in label.read_text().splitlines():
        fields=line.split()
        if len(fields)==2 and fields[0].lstrip('-').isdigit():rows.append([int(v) for v in fields])
    labels=np.array(rows);ids=labels[:,0];mapping={int(v):i for i,v in enumerate(ids)}
    assert len(mapping)==len(ids)
    rr=np.array([mapping[int(v)] for v in e[:,0]]);cc=np.array([mapping[int(v)] for v in e[:,1]])
    a=sp.csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(ids),len(ids)))
    a=a.maximum(a.T).tocsr();a.setdiag(0);a.eliminate_zeros();a.data[:]=1
    airports[country]=(a,labels[:,1],ids)
max_degree=max(int(np.diff(a.indptr).max()) for a,_,_ in airports.values())
for country,(a,y,ids) in airports.items():
    degree=np.diff(a.indptr)
    x=sp.csr_matrix((np.ones(len(y),dtype='float32'),(np.arange(len(y)),degree)),shape=(len(y),max_degree+1))
    np.save(PREP/f'airport_{country}_original_ids.npy',ids)
    save('airport_'+country,x,a,y,dict(family='Airport',feature_rule='one-hot full undirected graph degree; common max across all three domains',max_degree=max_degree,source_commit=COMMIT))

archive=obtain('https://snap.stanford.edu/data/twitch.zip',RAW/'twitch.zip')
with zipfile.ZipFile(archive) as z:
    names=z.namelist()
    (RAW/'twitch_archive_inventory.json').write_text(json.dumps(names,indent=2),encoding='utf8')
    for lang,folder in [('pt','PTBR'),('es','ES')]:
        def member(suffix):
            matches=[n for n in names if n.endswith(f'musae_{folder}_{suffix}')]
            assert len(matches)==1,(folder,suffix,matches)
            return z.read(matches[0])
        rows=list(csv.DictReader(io.StringIO(member('target.csv').decode('utf8'))))
        assert 'new_id' in rows[0] and 'mature' in rows[0],rows[0].keys()
        ids=np.array([int(r['new_id']) for r in rows]);assert len(set(ids))==len(ids)
        assert np.array_equal(np.sort(ids),np.arange(len(ids)))
        y=np.empty(len(ids),dtype='int64')
        for r in rows:
            assert r['mature'] in ['True','False']
            y[int(r['new_id'])]=int(r['mature']=='True')
        edges=list(csv.reader(io.StringIO(member('edges.csv').decode('utf8'))))[1:]
        e=np.array(edges,dtype=int)
        assert e.min()>=0 and e.max()<len(y)
        a=sp.csr_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(y),len(y)))
        features=json.loads(member('features.json'))
        rr=[];cc=[]
        for node,values in features.items():
            node=int(node);assert 0<=node<len(y)
            assert all(0<=int(v)<3170 for v in values)
            unique=sorted(set(values));rr.extend([node]*len(unique));cc.extend(unique)
        x=sp.csr_matrix((np.ones(len(rr),dtype='float32'),(rr,cc)),shape=(len(y),3170))
        save('twitch_'+lang,x,a,y,dict(family='Twitch',label='mature: False=0, True=1',node_alignment='new_id matches edge/feature IDs',feature_rule='shared released 3170 columns; no target-supervised feature selection'))
(ROOT/'data_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
