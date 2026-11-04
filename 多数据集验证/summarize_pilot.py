import csv,json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
ROOT=Path(__file__).resolve().parent
PAIRS=[(s,t) for s in ['acm','citation','dblp'] for t in ['acm','citation','dblp'] if s!=t]
rows=[];missing=[]
probe_file=ROOT/'feature_transfer_probe.json'
probe=json.loads(probe_file.read_text(encoding='utf8')) if probe_file.exists() else {}
for s,t in PAIRS:
    group={}
    for variant in ['baseline','generator']:
        f=ROOT/'pilot20_results'/f'{s}_to_{t}_if20_seed200_{variant}.json'
        if not f.exists():missing.append(f.name);continue
        r=json.loads(f.read_text(encoding='utf8'))
        pred=np.load(f.with_name(f.stem+'_predictions.npz'))['target_predictions']
        labels=np.load(ROOT/'prepared'/f'{t}_y.npy')
        assert abs(f1_score(labels,pred,average='macro')-r['metrics']['macro_f1'])<1e-10
        assert r['config']['epochs']==200 and r['config']['eta']==.25
        assert r['history'][-1]['epoch']==200
        assert len(r['source_counts'])==5
        group[variant]=r
    if len(group)!=2:continue
    b,g=group['baseline'],group['generator']
    assert b['source_index_sha256']==g['source_index_sha256']
    assert b['parameter_count']==g['parameter_count']
    row={'source':s,'target':t,'actual_if':b['actual_source_if'],'source_nodes':sum(b['source_counts'])}
    for variant,r in group.items():
        for metric in ['accuracy','macro_f1','balanced_accuracy','source_tail_recall']:
            row[f'{variant}_{metric}']=r['metrics'][metric]*100
    row['delta_macro_f1_pp']=row['generator_macro_f1']-row['baseline_macro_f1']
    row['linear_probe_macro_f1']=probe.get(s+'->'+t,{}).get('macro_f1',float('nan'))*100
    row['baseline_max_predicted_fraction']=max(b['metrics']['predicted_counts'])/sum(b['metrics']['predicted_counts'])
    row['generator_max_predicted_fraction']=max(g['metrics']['predicted_counts'])/sum(g['metrics']['predicted_counts'])
    rows.append(row)
if missing:
    print(f'Batch incomplete: {12-len(missing)}/12 runs, {len(rows)}/6 completed pairs.');raise SystemExit(0)
lines=['# ASN三域单标签子集首轮结果','',
       'ACM、Citation、DBLP使用同一发布版本，剔除多标签节点后形成诱导子图；6775维、5类。',
       '与旧UDAGCN的7537维、6类实验分开报告。固定请求IF20、种子200、200轮末轮评价，目标图保持完整的单标签子集。',
       '仅比较统一UDAGCN修正版核心与源域超图生成器；eta=0.25、K=5，无目标标签构图和选参。', '',
       '|方向|实际源IF|基线Macro-F1|生成器Macro-F1|差值百分点|基线BAcc|生成器BAcc|仅特征线性探针Macro-F1|',
       '|---|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:
    vals=[f"{r['source']}→{r['target']}",f"{r['actual_if']:.2f}",f"{r['baseline_macro_f1']:.2f}",
          f"{r['generator_macro_f1']:.2f}",f"{r['delta_macro_f1_pp']:+.2f}",
          f"{r['baseline_balanced_accuracy']:.2f}",f"{r['generator_balanced_accuracy']:.2f}",f"{r['linear_probe_macro_f1']:.2f}"]
    lines.append('|'+ '|'.join(vals)+'|')
lines+=['',f"六方向Macro-F1平均：基线{np.mean([r['baseline_macro_f1'] for r in rows]):.2f}，生成器{np.mean([r['generator_macro_f1'] for r in rows]):.2f}。",
        f"生成器在{sum(r['delta_macro_f1_pp']>0 for r in rows)}/6方向提高。六方向相互关联，不能当作六个独立随机重复。",'',
        '这是研究用派生单标签数据集，不是ASN原始多标签任务的严格复现。',
        '仅一个种子和一个比例，不能作稳定性或普遍性结论；三域均为引文网络，尚未覆盖不同图类型。',
        '源域诱导采样同时改变节点数量与结构。目标标签基数仅用于定义单标签基准子集，真实类别不进入训练、构图或轮次选择。']
lines+=['','附加线性探针固定C=1、LBFGS、最多500轮，无类重加权，只使用同一源域子图的特征和标签；目标只评价。它是诊断参照，不是参数量匹配的消融。',
        '预测最大单类占比见CSV；低熵和更高置信不保证类别正确。若GDA低于简单特征探针并出现单类集中，应先核查基础编码、特征尺度与域适应优化，不把微小相对提升当作可靠方法证据。']
out=ROOT/'pilot20_results'
(out/'三域首轮对照.md').write_text('\n'.join(lines),encoding='utf8')
with (out/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
print('\n'.join(lines));print('All 12 results verified against saved predictions.')
