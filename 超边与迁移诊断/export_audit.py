"""Export class-balanced as well as node-weighted group diagnostics."""
import json,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parent
records=json.loads((ROOT/'audit/group_quality.json').read_text(encoding='utf8'))
rows=[]
for r in records:
    counts=r['counts'];n=sum(counts)
    for v in r['groups']:
        for c,count in enumerate(counts):
            op=v['operator']['per_class'][str(c)]
            rows.append(dict(graph=r['name'],view=r['mode'],variant=v['variant'],class_id=c,
                class_count=count,is_source_tail=c in r['tail_classes'],
                center_neighbor_agreement=v['per_class_center_agreement'][c],random_expectation=(count-1)/(n-1),
                nonself_operator_same_class_share=op['same_class_share'],any_same_class_support=op['any_same_class_support']))
with (ROOT/'audit/per_class.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
aggregate=[]
for r in records:
    selected=[v for v in rows if v['graph']==r['name'] and v['view']==r['mode'] and v['variant']=='generator' and v['is_source_tail']]
    aggregate.append(dict(graph=r['name'],view=r['mode'],tail_classes=r['tail_classes'],
        node_weighted_center_agreement=r['groups'][0]['tail_center_agreement'],
        class_balanced_center_agreement=sum(v['center_neighbor_agreement'] for v in selected)/len(selected),
        class_balanced_random_expectation=sum(v['random_expectation'] for v in selected)/len(selected)))
(ROOT/'audit/class_balanced.json').write_text(json.dumps(aggregate,ensure_ascii=False,indent=2),encoding='utf8')
for d in aggregate:
    if d['view']=='source_IF10' or d['graph'].startswith('webkb_'):
        print(d['graph'],'class-balanced purity/random',round(100*d['class_balanced_center_agreement'],2),round(100*d['class_balanced_random_expectation'],2))
