"""Exact F1 contribution accounting and predeclared control comparison."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support,accuracy_score,f1_score
from run_experiment import load_domain

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'gain_audit_results'
parser=argparse.ArgumentParser();parser.add_argument('--require-complete',action='store_true');args=parser.parse_args()
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
y=load_domain('dblp')[2]
names={'baseline':'基线','generator':'原相似群组','null':'零融合随机性对照','adjacency':'仅原边超图',
       'shuffled':'打乱特征的群组','tail025':'仅源尾类融合0.25','tail050':'仅源尾类融合0.50',
       'matched_generator':'相似群组（随机流匹配）','matched_null':'零融合（随机流匹配）'}
records={};rows=[];decomposed={}
for variant in names:
    values=[]
    for seed in [200,201,202]:
        path=OUT/f'acm_to_dblp_if10_seed{seed}_{variant}.json'
        if not path.exists():continue
        result=json.loads(path.read_text(encoding='utf8'))
        saved=np.load(path.with_name(path.stem+'_predictions.npz'))
        pred=saved['target_predictions']
        assert abs(f1_score(y,pred,average='macro')-result['metrics']['macro_f1'])<1e-12
        assert result['source_index_sha256']==hashlib.sha256(saved['source_original_indices'].tobytes()).hexdigest()
        baseline=json.loads((OUT/f'acm_to_dblp_if10_seed{seed}_baseline.json').read_text(encoding='utf8'))
        assert result['source_index_sha256']==baseline['source_index_sha256']
        assert result['parameter_count']==baseline['parameter_count']
        assert result['loss_recipe']=='no_mean_v1' and result['config']['epochs']==200
        assert not result['config']['legacy_mean_penalty']
        probabilities=saved['target_probabilities']
        assert probabilities.shape==(len(y),6) and np.isfinite(probabilities).all()
        assert np.allclose(probabilities.sum(1),1,atol=1e-6)
        assert np.array_equal(probabilities.argmax(1),pred)
        assert path.with_suffix('.png').exists()
        records[variant,seed]=result
        values.append(result['metrics']['macro_f1']*100)
        rows.append(dict(setting=variant,seed=seed,macro_f1=values[-1],
                         tail_recall=result['metrics']['source_tail_recall']*100,
                         max_prediction_share=max(result['metrics']['predicted_counts'])/len(y)*100))
    if values:print(variant,len(values),'mean',round(np.mean(values),3),'sd',round(np.std(values,ddof=1),3) if len(values)>1 else None)
if args.require_complete:
    assert all((v,s) in records for v in ['baseline','generator','null','adjacency','shuffled','tail025','tail050'] for s in [200,201,202])
for recipe,folder in [('legacy','multi_seed_results'),('no_mean','gain_audit_results')]:
    decomposed[recipe]={}
    for seed in [200,201,202]:
        a,b=[np.load(ROOT/folder/f'acm_to_dblp_if10_seed{seed}_{v}_predictions.npz')['target_predictions'] for v in ['baseline','generator']]
        aa,bb=[precision_recall_fscore_support(y,p,labels=range(6),zero_division=0) for p in [a,b]]
        delta=(bb[2]-aa[2])*100
        decomposed[recipe][seed]=dict(f1_delta=delta.tolist(),macro_contribution=(delta/6).tolist(),
            baseline_precision=(aa[0]*100).tolist(),generator_precision=(bb[0]*100).tolist(),
            baseline_f1=(aa[2]*100).tolist(),generator_f1=(bb[2]*100).tolist(),
            baseline_recall=(aa[1]*100).tolist(),generator_recall=(bb[1]*100).tolist(),
            fixed_errors=[int(np.sum((a!=y)&(b==y)&(y==c))) for c in range(6)],
            broken_correct=[int(np.sum((a==y)&(b!=y)&(y==c))) for c in range(6)])
        assert abs(delta.mean()-(f1_score(y,b,average='macro')-f1_score(y,a,average='macro'))*100)<1e-10
(OUT/'class_gain_decomposition.json').write_text(json.dumps(decomposed,indent=2),encoding='utf8')
with (OUT/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

fig,axs=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
for ax,(recipe,folder) in zip(axs,[('旧均值配置','multi_seed_results'),('去均值配置','gain_audit_results')]):
    for seed,color in zip([200,201,202],['#268b9b','#cf663b','#6655a2']):
        vals=[json.loads((ROOT/folder/f'acm_to_dblp_if10_seed{seed}_{v}.json').read_text(encoding='utf8'))['metrics']['macro_f1']*100 for v in ['baseline','generator']]
        ax.plot([0,1],vals,'o-',color=color,label=f'seed{seed}')
        for i,v in enumerate(vals):ax.annotate(f'{v:.2f}',(i,v),xytext=(5,4),textcoords='offset points',fontsize=8)
    ax.set(title=recipe,xticks=[0,1],xticklabels=['基线','相似超图生成器'],xlim=(-.2,1.35),ylim=(30,95));ax.grid(alpha=.15);ax.legend()
axs[0].set_ylabel('目标 Macro-F1（%）');fig.suptitle('收益复核：ACM→DBLP，IF10，固定200轮')
fig.tight_layout(rect=(0,0,1,.93));fig.savefig(OUT/'replication.png',dpi=160);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11,4.1))
for ax,(recipe,title) in zip(axs,[('legacy','旧均值配置'),('no_mean','去均值配置')]):
    values=np.array([decomposed[recipe][seed]['macro_contribution'] for seed in [200,201,202]])
    im=ax.imshow(values,cmap='RdBu',vmin=-13,vmax=13,aspect='auto')
    for i in range(3):
        for j in range(6):ax.text(j,i,f'{values[i,j]:+.2f}',ha='center',va='center',fontsize=8,color='white' if abs(values[i,j])>7 else '#222')
    ax.set(title=title,xticks=range(6),xlabel='真实类别编号（尾类：1、3、4、5）',yticks=range(3),yticklabels=['seed200','seed201','seed202'])
    fig.colorbar(im,ax=ax,fraction=.04,label='对Macro-F1增量的贡献（百分点）')
fig.suptitle('收益来自哪里：每类F1变化 ÷ 6，逐行相加即总收益')
fig.tight_layout(rect=(0,0,1,.93));fig.savefig(OUT/'class_contribution.png',dpi=160);plt.close(fig)

complete=[v for v in names if all((v,s) in records for s in [200,201,202])]
fig,ax=plt.subplots(figsize=(10,5))
for i,v in enumerate(complete):
    vals=np.array([records[v,s]['metrics']['macro_f1']*100 for s in [200,201,202]])
    ax.bar(i,vals.mean(),color='#268b9b' if v in ['baseline','generator'] else '#b5c9cc',alpha=.75)
    ax.errorbar(i,vals.mean(),yerr=vals.std(ddof=1),fmt='none',color='#333',capsize=4)
    ax.scatter(i+np.array([-.10,0,.10]),vals,color=['#268b9b','#cf663b','#6655a2'],s=25,zorder=4)
    ax.text(i,vals.mean()+vals.std(ddof=1)+2,f'{vals.mean():.2f}',ha='center',fontsize=9)
ax.set(xticks=range(len(complete)),xticklabels=[names[v].replace('（','\n（') for v in complete],ylabel='目标 Macro-F1（%）',ylim=(0,110),title='机制与放大探索：三种子均值、样本标准差和单次结果')
ax.tick_params(axis='x',labelrotation=18,labelsize=8);ax.grid(axis='y',alpha=.15)
for seed,color in zip([200,201,202],['#268b9b','#cf663b','#6655a2']):ax.scatter([],[],color=color,label=f'seed{seed}')
ax.legend(ncol=3,loc='upper right',fontsize=8)
fig.text(.5,.01,'探索性消融；没有用目标标签训练或选轮次；根据本批成绩选择的方案仍需独立设置验证。',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.035,1,1));fig.savefig(OUT/'controls.png',dpi=160);plt.close(fig)
if all((v,s) in records for v in ['baseline','generator','null','shuffled','tail025','tail050'] for s in [200,201,202]):
    fig,axs=plt.subplots(1,2,figsize=(11,4.4))
    for ax,comparisons,title in [
        (axs[0],[('generator','null','相似群组 − 零融合'),('shuffled','null','打乱群组 − 零融合')],'融合效应：匹配随机流'),
        (axs[1],[('tail025','generator','尾类0.25 − 原生成器'),('tail050','generator','尾类0.50 − 原生成器')],'放大检验：是否超过原生成器')]:
        for i,(v,ref,label) in enumerate(comparisons):
            delta=[(records[v,s]['metrics']['macro_f1']-records[ref,s]['metrics']['macro_f1'])*100 for s in [200,201,202]]
            bars=ax.bar(np.arange(3)+(i-.5)*.32,delta,.32,label=label)
            ax.bar_label(bars,fmt='%+.2f',padding=3,fontsize=8)
        ax.axhline(0,color='#333',linewidth=.8);ax.grid(axis='y',alpha=.15)
        ax.set(title=title,xticks=range(3),xticklabels=['seed200','seed201','seed202'],ylabel='配对Macro-F1差（百分点）');ax.legend(fontsize=8)
        ax.margins(y=.25)
    fig.suptitle('机制与放大必须看配对差，而非只看最高分')
    fig.tight_layout(rect=(0,0,1,.92));fig.savefig(OUT/'paired_effects.png',dpi=160);plt.close(fig)
lines=['# E08：收益分解、机制对照与放大探索','','场景固定旧六类ACM→DBLP、IF10、seed200/201/202、200轮末轮；移除均值项；不新增目标监督。', '',
       '|设置|完成种子数|Macro-F1均值±样本SD|相对基线平均差|对基线胜出|',
       '|---|---:|---:|---:|---:|']
for v in names:
    seeds=[s for s in [200,201,202] if (v,s) in records]
    if not seeds:continue
    vals=np.array([records[v,s]['metrics']['macro_f1']*100 for s in seeds]);base=np.array([records['baseline',s]['metrics']['macro_f1']*100 for s in seeds])
    sd=f'{vals.std(ddof=1):.2f}' if len(vals)>1 else 'NA'
    lines.append(f'|{names[v]}|{len(vals)}|{vals.mean():.2f}±{sd}|{(vals-base).mean():+.2f}|{int(np.sum(vals>base))}/{len(vals)}|')
lines+=['','## 关键配对比较','','|比较|平均差±配对差样本SD（百分点）|胜出|逐种子差值|','|---|---:|---:|---|']
for v,ref in [('generator','null'),('generator','adjacency'),('generator','shuffled'),('tail025','generator'),('tail050','generator')]:
    if not all((x,s) in records for x in [v,ref] for s in [200,201,202]):continue
    delta=np.array([(records[v,s]['metrics']['macro_f1']-records[ref,s]['metrics']['macro_f1'])*100 for s in [200,201,202]])
    lines.append(f"|{names[v]} − {names[ref]}|{delta.mean():+.2f}±{delta.std(ddof=1):.2f}|{int(np.sum(delta>0))}/3|"+', '.join(f'{x:+.2f}' for x in delta)+'|')
lines+=['','![复核](replication.png)','','![贡献分解](class_contribution.png)','','![对照](controls.png)','','![配对效应](paired_effects.png)','','![表征间隔](class_margin.png)','','## 解读与限制','',
        '目标图推理没有超图分支。超图通过改变源域训练信号，影响共享编码器参数，随后改变目标表征；不能解释为目标少数类直接通过超边收到源节点消息。',
        '每类F1变化除以6是Macro-F1变化的精确算术分解，不是对内部因果机制的证明。源尾类由源类数量低于均值定义，目标域未必也少。',
        '种子同时改变源图采样、PPMI游走与初始化，标准差不只反映优化噪声。生成器与null对照有同样的分支与随机数消耗，直接比较二者比只比较原基线更能隔离非零超图融合的作用。',
        '均值、差值均按未四舍五入的原始分数计算，再格式化显示，因此显示均值相减可能相差0.01。',
        'null对照保持额外超图分支的随机数消耗但融合为零；与基线的差异可暴露原实现额外dropout随机流的影响。adjacency改变传播与归一化；shuffled打乱特征行并保留原边，不严格匹配所有节点超度，因此不能视为完美单因素语义实验。',
        'tail025/tail050只用合法源标签决定节点融合权重，头类0，尾类分别0.25/0.50；两种强度均运行全部预设种子，没有只报告最优种子。这是事后机制探索，不是独立测试的新方法成绩。',
        '线性HGNN的BBᵀ算子也可写成加权图传播，本批没有证明独有的高阶表达能力。三个种子不作统计显著性声明。', '']
prior_file=OUT/'source_prior_probe.json'
if prior_file.exists():
    prior=json.loads(prior_file.read_text(encoding='utf8'))['runs']
    lines+=['## 常规源先验补偿参照','','推理时使用log(p_model)−log(源类别频率)，强度固定1，未使用目标真实类别比例，也未搜索强度。它相当于期望均匀类别先验的决策补偿，不保证符合实际目标分布；属于常规参照，不是新方法贡献。', '',
            '|设置|补偿前均值|补偿后均值±样本SD|平均变化|补偿胜出|','|---|---:|---:|---:|---:|']
    for setting in ['baseline','generator','null','adjacency','shuffled','tail025','tail050']:
        selected=[r for r in prior if r['setting']==setting]
        values=np.array([r['corrected_macro_f1'] for r in selected]);delta=np.array([r['delta_pp'] for r in selected])
        lines.append(f"|{names[setting]}|{np.mean([r['original_macro_f1'] for r in selected]):.2f}|{values.mean():.2f}±{values.std(ddof=1):.2f}|{delta.mean():+.2f}|{int(np.sum(delta>0))}/3|")
    lines+=['','![补偿](source_prior_probe.png)','','![补偿逐类与分布](prior_class_distribution.png)','','补偿规则提出时已观察过该基准的结果，因此本批仍是探索性评价，不能当作独立测试。不同方案应在相同补偿条件下比较，不能将联合收益全部归给超图。', '']
(OUT/'收益机制与探索.md').write_text('\n'.join(lines),encoding='utf8')
print('Verified',len(rows),'runs')
