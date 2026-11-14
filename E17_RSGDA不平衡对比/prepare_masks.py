from pathlib import Path
import hashlib,json
import numpy as np
R=Path(__file__).resolve().parent;D=R.parent/'跨图类型验证/prepared';O=R/'masks';O.mkdir(exist_ok=True)
rows=[]
for name in ['airport_brazil','airport_europe','airport_usa']:
 y=np.load(D/f'{name}_y.npy');counts=np.bincount(y);order=np.argsort(-counts,kind='stable');c=len(counts)
 for IF in [1,5,10,20]:
  weights=IF**(-np.arange(c)/(c-1));raw=32*weights/weights.sum();n=np.maximum(1,np.floor(raw).astype(int))
  while n.sum()<32:n[np.argmax(raw-n)]+=1
  while n.sum()>32:
   candidates=np.flatnonzero(n>1);n[candidates[np.argmax((n-raw)[candidates])]]-=1
  assert n.sum()==32 and np.all(n<=counts[order])
  for seed in [200,201,202]:
   rng=np.random.default_rng(seed);idx=np.sort(np.concatenate([rng.choice(np.flatnonzero(y==cls),int(num),replace=False) for cls,num in zip(order,n)]))
   cc=np.bincount(y[idx],minlength=c);assert len(np.unique(idx))==32 and (cc>0).all()
   path=O/f'{name}_if{IF}_seed{seed}.npz';np.savez_compressed(path,labeled_source_indices=idx)
   rows.append(dict(graph=name,seed=seed,requested_IF=IF,actual_IF=float(cc.max()/cc.min()),visible_counts=cc.tolist(),label_budget=32,source_label_index_sha256=hashlib.sha256(idx.tobytes()).hexdigest(),source_y_sha256=hashlib.sha256((D/f'{name}_y.npy').read_bytes()).hexdigest()))
(R/'sampling_manifest.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
print('Prepared',len(rows),'source masks; all budgets32; original graphs retained')
for d in rows:
 if d['seed']==200:print(d['graph'],d['requested_IF'],d['actual_IF'],d['visible_counts'])
