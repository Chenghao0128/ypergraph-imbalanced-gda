"""Verify fixed-protocol runs and summarize paired multi-seed results."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score

ROOT=Path(__file__).resolve().parent
CASES=[('acm','dblp',10),('dblp','acm',20)]
SEEDS=[200,201,202]
VARIANTS=['baseline','generator','enhanced','enhanced_fixed']
LABELS={'baseline':'基线','generator':'仅生成器','enhanced':'原增强器','enhanced_fixed':'修正增强器'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--require-complete',action='store_true');args=ap.parse_args()
    folder=ROOT/'multi_seed_results'
    runs={};missing=[]
    for s,t,ratio in CASES:
        target_y=np.load(ROOT/'cache'/f'{t}_y.npy')
        for seed in SEEDS:
            group=[]
            for variant in VARIANTS:
                f=folder/f'{s}_to_{t}_if{ratio}_seed{seed}_{variant}.json'
                if not f.exists():missing.append(f.name);continue
                r=json.loads(f.read_text(encoding='utf8'))
                assert r['seed']==seed and r['config']['epochs']==200 and r['config']['eta']==.25
                assert r['history'][-1]['epoch']==200
                pred=np.load(f.with_name(f.stem+'_predictions.npz'))['target_predictions']
                assert abs(f1_score(target_y,pred,average='macro')-r['metrics']['macro_f1'])<1e-10
                if variant=='enhanced_fixed':
                    assert all(d.get('selected_degree',1)>0 for d in r['hypergraph']['leader_diagnostics'].values())
                runs[(s,t,ratio,seed,variant)]=r;group.append(r)
            if group:
                assert len({r['source_index_sha256'] for r in group})==1
                assert len({r['parameter_count'] for r in group})==1
    if missing:
        print(f'Completed {len(runs)}/24; missing {len(missing)} runs.')
        if args.require_complete:raise RuntimeError('Batch incomplete')
        return
    rows=[]
    lines=['# 领袖修正多种子对照','',
           '两个预设场景，种子200、201、202，每次固定200轮末轮评价。均值 ± 样本标准差，单位百分比。',
           '种子同时控制源图抽样、PPMI游走和参数初始化；不是只改变优化随机性。种子200的八次结果经索引与配置校验后复用，新增16次。', '',
           '|场景|版本|Macro-F1|BAcc|源尾类目标召回|',
           '|---|---|---:|---:|---:|']
    for s,t,ratio in CASES:
        for variant in VARIANTS:
            rs=[runs[(s,t,ratio,seed,variant)] for seed in SEEDS]
            row={'source':s,'target':t,'IF':ratio,'variant':variant,'n':3}
            parts=[]
            for metric in ['macro_f1','balanced_accuracy','source_tail_recall']:
                values=np.array([r['metrics'][metric]*100 for r in rs])
                row[metric+'_mean']=float(values.mean());row[metric+'_std']=float(values.std(ddof=1))
                parts.append(f'{values.mean():.2f} ± {values.std(ddof=1):.2f}')
            rows.append(row);lines.append('|'+ '|'.join([f'{s}→{t} IF{ratio}',LABELS[variant]]+parts)+'|')
    lines+=['','## 逐种子Macro-F1与配对差值','',
            '|场景|种子|基线|生成器|原增强器|修正增强器|修正减原增强|修正减生成器|',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    paired=[]
    for s,t,ratio in CASES:
        for seed in SEEDS:
            vals=[runs[(s,t,ratio,seed,v)]['metrics']['macro_f1']*100 for v in VARIANTS]
            lines.append('|'+ '|'.join([f'{s}→{t} IF{ratio}',str(seed)]+[f'{v:.2f}' for v in vals]+[f'{vals[3]-vals[2]:+.2f}',f'{vals[3]-vals[1]:+.2f}'])+'|')
        for comparator in ['enhanced','generator','baseline']:
            delta=np.array([(runs[(s,t,ratio,seed,'enhanced_fixed')]['metrics']['macro_f1']-
                             runs[(s,t,ratio,seed,comparator)]['metrics']['macro_f1'])*100 for seed in SEEDS])
            paired.append({'case':f'{s}->{t} IF{ratio}','comparator':comparator,'delta_mean_pp':float(delta.mean()),
                           'delta_std_pp':float(delta.std(ddof=1)),'wins':int(np.count_nonzero(delta>0)),
                           'ties':int(np.count_nonzero(delta==0)),'deltas_by_seed':delta.tolist()})
    lines+=['','## 修正版本配对比较','']
    for r in paired:
        lines.append(f"- {r['case']} 对比{LABELS[r['comparator']]}：平均差 {r['delta_mean_pp']:+.2f} 个百分点，配对差标准差 {r['delta_std_pp']:.2f}；3次中胜出{r['wins']}次。")
    lines+=['','该统计只覆盖两个场景和三个种子，不作显著性或全数据集有效性声明。目标真实标签仅末轮评价，未用于挑选轮次或参数。',
            '单个版本的标准差与配对差标准差含义不同；关注同种子内的差值，不能只比较最好的单次结果。',
            '原始UDAGCN与GraphDEH的实现差异见实验README；未与PALA/ImGDA统一比较。']
    (folder/'多种子对照.md').write_text('\n'.join(lines),encoding='utf8')
    with (folder/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    (folder/'paired_deltas.json').write_text(json.dumps(paired,indent=2),encoding='utf8')
    print('\n'.join(lines));print('Verified all 24 completed runs against saved predictions.')


if __name__=='__main__':main()
