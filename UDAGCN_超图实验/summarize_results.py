import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
groups=defaultdict(list)
for f in (root/'pilot_results').glob('*.json'):
    r=json.loads(f.read_text(encoding='utf8'))
    if 'metrics' not in r: continue
    groups[(r['source'],r['target'],r['imbalance_setting'],r['variant'])].append(r)
rows=[]
for key, rs in sorted(groups.items()):
    row=dict(zip(['source','target','source_setting','variant'],key));row['runs']=len(rs)
    row['actual_source_if']=np.mean([r['actual_source_if'] for r in rs])
    for m in ['accuracy','macro_f1','balanced_accuracy','source_tail_recall']:
        v=np.array([r['metrics'][m]*100 for r in rs])
        row[m+'_mean']=v.mean();row[m+'_std']=v.std(ddof=1) if len(v)>1 else 0
    row['seconds_mean']=np.mean([r['seconds'] for r in rs]);rows.append(row)
out=root/'pilot_results'/'summary.csv'
if rows:
    with out.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    lines=['# 源域超图试验结果','', '末轮评价；单位为百分比。单次结果不估计标准差；多次为均值 ± 样本标准差。三种方法为同一修正版UDAGCN核心。', '',
           '|源→目标|源设置|方法|运行数|Accuracy|Macro-F1|BAcc|源尾类目标召回|',
           '|---|---|---|---:|---:|---:|---:|---:|']
    for r in rows:
        vals=[(f"{r[m+'_mean']:.2f} ± {r[m+'_std']:.2f}" if r['runs']>1 else f"{r[m+'_mean']:.2f}") for m in ['accuracy','macro_f1','balanced_accuracy','source_tail_recall']]
        lines.append('|'+ '|'.join([r['source']+'→'+r['target'],str(r['source_setting']),r['variant'],str(r['runs'])]+vals)+'|')
    lines+=['','源设置0表示自然分布；10、20、50表示源域诱导长尾子图的请求比例，实际比例见CSV和逐次JSON（整数取整可能有偏差）；目标类别比例未重采样。',
            '试验不能证明独有的高阶收益；未与PALA/ImGDA统一比较。逐次结果与预测文件位于本目录。']
    (root/'pilot_results'/'结果汇总.md').write_text('\n'.join(lines),encoding='utf8')
    print('\n'.join(lines))
