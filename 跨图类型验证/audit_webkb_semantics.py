"""Optional provenance audit: exact feature matching to named LINQS labels.
No model outputs, permutation search, or target-score optimization is used.
"""
import io,tarfile,json,hashlib,collections
from pathlib import Path
import requests,numpy as np,scipy.sparse as sp

ROOT=Path(__file__).resolve().parent
url='https://linqs-data.soe.ucsc.edu/public/lbc/WebKB.tgz'
path=ROOT/'raw'/'WebKB.tgz'
if not path.exists():
    r=requests.get(url,timeout=90);r.raise_for_status();path.write_bytes(r.content)
report=dict(source=url,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),matching='exact feature row only; no model performance used',domains={})
with tarfile.open(path) as tar:
    members=[m for m in tar.getmembers() if m.isfile() and m.name.endswith('.content')]
    report['content_members']=[m.name for m in members]
    for name in ['cornell','texas','wisconsin']:
        matched=[m for m in members if name in m.name.lower()]
        feature_labels=collections.defaultdict(set)
        for member in matched:
            for line in tar.extractfile(member).read().decode('utf8').splitlines():
                fields=line.split()
                if len(fields)==1705:
                    vector=np.array(fields[1:-1],dtype='float32')
                    feature_labels[vector.tobytes()].add(fields[-1])
        x=sp.load_npz(ROOT/'prepared'/f'webkb_{name}_x.npz').toarray()
        y=np.load(ROOT/'prepared'/f'webkb_{name}_y.npy')
        table={str(c):collections.Counter() for c in range(5)};unmatched=0;ambiguous=0
        for row,label in zip(x,y):
            meanings=feature_labels.get(row.tobytes(),set())
            if len(meanings)==1:table[str(label)][next(iter(meanings))]+=1
            elif not meanings:unmatched+=1
            else:ambiguous+=1
        report['domains'][name]=dict(exact_matches=sum(sum(v.values()) for v in table.values()),
            unmatched=unmatched,ambiguous=ambiguous,label_contingency={c:dict(v) for c,v in table.items()})
(ROOT/'label_semantics_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(report['domains'],indent=2))
