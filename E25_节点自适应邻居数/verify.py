from pathlib import Path
import numpy as np,pandas as pd,torch,json,hashlib
from sklearn.metrics import confusion_matrix
r=Path(__file__).resolve().parent
e24=next(r.parent.glob('E24_*')); pool=np.load(e24/'ranking.npz')['neighbors']
g=torch.load(next(r.parent.glob('E18_*/initial_author_results_v3/ImGDA_ACMv9_to_Citationv1_if20_seed0_graphs.pt')),weights_only=True)
y=g['target_y'].numpy();sy=g['source_y'].numpy()
metrics=pd.read_csv(r/'metrics.csv')
classes=pd.read_csv(r/'classes.csv')
for row in metrics.itertuples():
    name=row.structure
    p=np.load(r/(name+'_CE_CB.npz'))['p']
    assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
    cm=confusion_matrix(y,p.argmax(1));tp=cm.diagonal();rc=tp/cm.sum(1);f=2*tp/(cm.sum(1)+cm.sum(0))
    assert np.allclose([row.macro,row.tail,row.accuracy],[f.mean(),rc[np.bincount(sy)<len(sy)/5].mean(),tp.sum()/len(y)])
    assert np.allclose(classes[classes.run==name+'_CE_CB'].recall,rc)
    for epoch in (range(51,56) if name.startswith('dynamic') else [51]):
        z=np.load(r/f'{name}_{epoch}_groups.npz')
        assert np.array_equal(np.sort(z['ranked'],axis=1),np.sort(pool,axis=1))
        assert np.all(np.isin(z['sizes'],[5] if name.endswith('fixed') else [3,4,5]))
for suffix in ['fixed','adaptive']:
    a,b=[np.load(r/f'{s}_{suffix}_51_groups.npz') for s in ['static','dynamic']]
    assert all(np.array_equal(a[k],b[k]) for k in a.files)
audit=pd.read_csv(r/'neighbors.csv'); dyn=audit[audit.method=='dynamic_adaptive']
print(metrics);print(classes.pivot(index='run',columns='k',values='recall').round(3))
print(dyn.groupby('epoch')[['centers','k3','k4','k5','changed','exits']].sum());print(dyn[dyn.epoch==55][['c','mean_k']])
inputs=[r/'run.py',e24/'ranking.npz',next(r.parent.glob('E22_*/results/baseline_source/checkpoint_epoch0050.pt'))]
(r/'verification.json').write_text(json.dumps(dict(checked=4,code_and_inputs={p.name:hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in inputs}),indent=2))
