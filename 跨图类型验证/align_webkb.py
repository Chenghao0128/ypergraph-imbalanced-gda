"""Canonical named-label alignment, based solely on original dataset semantics."""
from pathlib import Path
import json,hashlib
import numpy as np

ROOT=Path(__file__).resolve().parent
audit_path=ROOT/'label_semantics_audit.json'
audit=json.loads(audit_path.read_text(encoding='utf8'))
classes=['course','faculty','project','staff','student']
out=ROOT/'prepared_aligned';out.mkdir(exist_ok=True)
report=dict(rule='canonical alphabetical named classes from original LINQS; no predictions or target scores used',
            class_names=classes,semantic_audit_sha256=hashlib.sha256(audit_path.read_bytes()).hexdigest(),domains={})
for domain in ['cornell','texas','wisconsin']:
    details=audit['domains'][domain]
    original=np.load(ROOT/'prepared'/f'webkb_{domain}_y.npy')
    assert details['exact_matches']==len(original) and details['unmatched']==0 and details['ambiguous']==0
    mapping={}
    for old,table in details['label_contingency'].items():
        assert len(table)==1 and sum(table.values())==int(np.sum(original==int(old)))
        mapping[int(old)]=classes.index(next(iter(table)))
    assert set(mapping.values())==set(range(5))
    y=np.array([mapping[int(v)] for v in original],dtype='int64')
    np.save(out/f'webkb_{domain}_y.npy',y)
    report['domains']['webkb_'+domain]=dict(released_to_canonical=mapping,counts=np.bincount(y).tolist(),
        canonical_label_sha256=hashlib.sha256(y.tobytes()).hexdigest())
(ROOT/'webkb_label_alignment.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(report,indent=2))
