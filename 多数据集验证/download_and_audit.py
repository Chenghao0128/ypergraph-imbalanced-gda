from pathlib import Path
import requests,json,hashlib
import scipy.io as sio
import scipy.sparse as sp
import numpy as np
root=Path(__file__).parent;raw=root/'raw';raw.mkdir(exist_ok=True)
sess=requests.Session()
meta=sess.get('https://api.github.com/repos/yuntaodu/ASN/commits/main',timeout=30);meta.raise_for_status();commit=meta.json()['sha']
report={'source':'https://github.com/yuntaodu/ASN/tree/main/data','commit':commit,'datasets':{}}
for name in ['acmv9','citationv1','dblpv7']:
 url=f'https://raw.githubusercontent.com/yuntaodu/ASN/{commit}/data/{name}.mat'
 f=raw/(name+'.mat')
 if not f.exists():
  r=sess.get(url,timeout=120);r.raise_for_status();f.write_bytes(r.content)
 d=sio.loadmat(f);info={}
 for k,v in d.items():
  if k.startswith('__'):continue
  info[k]={'shape':list(v.shape),'sparse':sp.issparse(v),'dtype':str(v.dtype)}
  if k=='group':
   arr=v.toarray() if sp.issparse(v) else np.asarray(v)
   info[k].update({'row_label_count_min':float(arr.sum(1).min()),'row_label_count_max':float(arr.sum(1).max()),'unlabeled_rows':int(np.count_nonzero(arr.sum(1)==0)),'multilabel_rows':int(np.count_nonzero(arr.sum(1)>1)),'class_counts':arr.sum(0).tolist()})
 report['datasets'][name]={'url':url,'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'arrays':info}
 print(name,json.dumps(info),flush=True)
(root/'data_audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
