from pathlib import Path
import csv,json,hashlib,datetime,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(r'E:\知识图谱图的域迁移问题\实验');N=R/'E47A_封账复核_2026-11-30';S=N/'summary';O=R/'E47A_结构收益条件审计'/'summary'
TASKS=['airport_usa_to_airport_europe','twitch_es_to_twitch_de','airport_europe_to_airport_usa']
LABELS=['Airport US→EU','Twitch ES→DE','Airport EU→US']
def rows(f,p=S):
    with open(p/f,encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def write(f,text):
    assert not f.exists(),str(f);f.write_text(text,encoding='utf-8')
def table(rs,keys):
    return '|'+ '|'.join(keys)+'|\n|'+'|'.join(['---']*len(keys))+'|\n'+''.join('|'+ '|'.join(str(r[k]) for k in keys)+'|\n' for r in rs)
def csvwrite(f,rs):
    assert not f.exists(),str(f)
    with open(f,'w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def mean(rs,k):return float(np.mean([float(r[k]) for r in rs]))
def fmt(rs,k,scale=1):
    v=[float(r[k])*scale for r in rs];return f'{np.mean(v):.2f}±{np.std(v,ddof=1):.2f}'
def select(rs,**filters):return [r for r in rs if all(r[k]==str(v) for k,v in filters.items())]
agg=rows('no_target_metrics_seedwise.csv');sc=rows('source_classwise.csv');ps=rows('prior_shift.csv')
truth=rows('posthoc_target_truth_seedwise.csv');tc=rows('posthoc_target_truth_classwise.csv');perf=rows('posthoc_target_truth_performance.csv');pc=rows('posthoc_target_truth_performance_classwise.csv');eff=rows('effect_context.csv')
summary=[];classrows=[]
for t in TASKS:
    for st in ['top5','random5']:
        a=select(agg,task=t,domain='target',structure=st);ss=select(agg,task=t,domain='source',structure=st);tr=select(truth,task=t,structure=st)
        summary.append(dict(task=t,structure=st,target_input_cosine=mean(a,'input_cos_cm_mean'),target_embedding_cosine=mean(a,'emb_cos_cm_mean'),target_prediction_agreement=mean(a,'pred_agree_mean'),target_prototype_agreement=mean(a,'proto_agree_mean'),source_same_class=mean(ss,'source_true_same_mean'),posthoc_target_same_class=mean(tr,'target_true_same_mean'),posthoc_target_pure_group=mean(tr,'target_all_true_same_rate')))
    for c in range(2 if t.startswith('twitch') else 4):
        for st in ['top5','random5']:
            sr=select(sc,task=t,structure=st,cls=c);tr=select(tc,task=t,structure=st,cls=c)
            classrows.append(dict(task=t,cls=c,structure=st,source_count=int(sr[0]['n_centers']),source_member_same_mean=mean(sr,'member_true_same_mean'),source_member_same_sd=float(np.std([float(r['member_true_same_mean']) for r in sr],ddof=1)),target_count=int(tr[0]['n_centers']),posthoc_target_member_same_mean=mean(tr,'target_true_same_mean')))
csvwrite(S/'closeout_structure_three_seed.csv',summary);csvwrite(S/'closeout_classwise_three_seed.csv',classrows)

# Supplement figures leave sealed Stage 1 figures untouched.
fig,axes=plt.subplots(2,2,figsize=(12,7.2))
for ax,key,title in zip(axes.flat,['target_input_cosine','target_embedding_cosine','target_prediction_agreement','target_prototype_agreement'],['Input cosine','Shared embedding cosine','Prediction agreement','Prototype agreement (corrected)']):
    for j,st in enumerate(['top5','random5']):
        ax.bar(np.arange(3)+(j-.5)*.32,[next(r[key] for r in summary if r['task']==t and r['structure']==st) for t in TASKS],.32,label=st)
    ax.set_xticks(range(3),LABELS);ax.set_ylim(0,1.04);ax.set_title(title);ax.legend()
fig.suptitle('Frozen Stage 1 data — target-label-free statistics');fig.tight_layout();fig.savefig(S/'closeout_geometry_and_proxy.png',dpi=150);plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(13,4.2))
fig2,axes2=plt.subplots(1,3,figsize=(13,4.2))
for ax,ax2,t,l in zip(axes,axes2,TASKS,LABELS):
    C=2 if t.startswith('twitch') else 4;x=np.arange(C);counts=[next(r['source_count'] for r in classrows if r['task']==t and r['cls']==c) for c in x]
    for j,st in enumerate(['top5','random5']):
        sr=[select(sc,task=t,structure=st,cls=c) for c in x]
        ax.bar(x+(j-.5)*.33,[mean(z,'member_true_same_mean') for z in sr],.33,yerr=[np.std([float(r['member_true_same_mean']) for r in z],ddof=1) for z in sr],label=st)
        ax2.bar(x+(j-.5)*.33,[mean(select(tc,task=t,structure=st,cls=c),'target_true_same_mean') for c in x],.33,label=st)
    ax.set_xticks(x,[f'{c}\nn={n}' for c,n in zip(x,counts)]);ax.get_xticklabels()[int(np.argmin(counts))].set_color('red')
    ax2.set_xticks(x)
    for aa in [ax,ax2]:aa.set_title(l);aa.set_ylim(0,1.04);aa.legend();aa.set_ylabel('Member same-class rate')
fig.suptitle('Source support by class — red label: smallest source class');fig.tight_layout();fig.savefig(S/'closeout_source_classwise.png',dpi=150);plt.close(fig)
fig2.suptitle('POSTHOC — NOT FOR SELECTION: target support by true class');fig2.tight_layout();fig2.savefig(S/'posthoc_target_truth_classwise.png',dpi=150);plt.close(fig2)

prior_rows=[];fig,axes=plt.subplots(1,3,figsize=(13,4))
for ax,t,l in zip(axes,TASKS,LABELS):
    rs=select(ps,task=t);C=int(rs[0]['n_classes']);x=np.arange(C)
    for j,(field,label) in enumerate([('source_true_prior','Source true'),('source_shared_pred_prior','Source shared pred'),('target_baseline_pred_prior','Target baseline pred')]):
        v=np.array([json.loads(r[field]) for r in rs]);mu=v.mean(0)
        ax.bar(x+(j-1)*.25,mu,.25,yerr=v.std(0,ddof=1),label=label)
        for c in range(C):prior_rows.append(dict(task=t,distribution=field,cls=c,fraction_mean=float(mu[c]),fraction_sd=float(v[:,c].std(ddof=1))))
    ax.set_title(l);ax.set_xticks(x);ax.set_ylim(0,1.04);ax.legend(fontsize=7)
fig.suptitle('Stage 1 priors — target distribution is prediction, not target truth');fig.tight_layout();fig.savefig(S/'closeout_prior_prediction_distribution.png',dpi=150);plt.close(fig);csvwrite(S/'closeout_prior_prediction_distribution.csv',prior_rows)

fig,axes=plt.subplots(1,2,figsize=(12,4.4))
for ax,key,title in zip(axes,['top5_minus_random5_target_pred_agree','top5_minus_random5_target_proto_agree'],['Prediction agreement difference','Prototype agreement difference']):
    for t,l,col in zip(TASKS,LABELS,['#137f98','#d98e33','#7963a2']):
        rs=select(eff,task=t);x=[float(r[key])*100 for r in rs];y=[float(r['top5_minus_random5_pp']) for r in rs]
        paired=rs[0]['training_rng_paired']=='True';ax.scatter(x,y,label=l+(' paired' if paired else ' unpaired'),marker='s' if paired else 'o',c=col)
        for xx,yy,r in zip(x,y,rs):ax.annotate('s'+r['seed'],(xx,yy),fontsize=7,xytext=(3,3),textcoords='offset points')
    ax.set_xlabel(title+' (pp)');ax.set_ylabel('Top5−Random5 Macro-F1 (pp)');ax.legend(fontsize=7)
fig.suptitle('Descriptive n=9; task confounding; no significance or causal claim');fig.tight_layout();fig.savefig(S/'closeout_effect_context_descriptive.png',dpi=150);plt.close(fig)
csvwrite(S/'paired_reverse_only.csv',select(eff,task=TASKS[2]))

comparisons=[]
for t in TASKS:
    for seed in range(3):
        fn=f'center_audit_{t}_seed{seed}.npz';a=np.load(O/fn);b=np.load(S/fn)
        assert set(a.files)==set(b.files)
        for k in a.files:
            changed=not np.array_equal(a[k],b[k]);delta=float(np.abs(a[k].astype(float)-b[k].astype(float)).max())
            comparisons.append(dict(task=t,seed=seed,field=k,changed=changed,max_abs_difference=delta))
            if changed:assert 'proto' in k,(t,seed,k,delta)
csvwrite(S/'legacy_replay_comparison.csv',comparisons)

main=[]
for t,l in zip(TASKS,LABELS):
    e=select(eff,task=t)
    main.append(dict(任务=l,无新增结构=fmt(select(perf,task=t,method='no_structure'),'macro_f1',100),Random5=fmt(select(perf,task=t,method='random5'),'macro_f1',100),Top5=fmt(select(perf,task=t,method='top5'),'macro_f1',100),差值pp=f"{mean(e,'top5_minus_random5_pp'):+.2f}",训练随机流='配对' if t==TASKS[2] else '未配对'))
metrics=[]
for t,l in zip(TASKS,LABELS):
    for st in ['top5','random5']:
        row=next(r for r in summary if r['task']==t and r['structure']==st)
        metrics.append(dict(任务=l,结构=st,输入余弦=f"{row['target_input_cosine']:.3f}",表示余弦=f"{row['target_embedding_cosine']:.3f}",预测一致率=f"{100*row['target_prediction_agreement']:.2f}%",原型一致率=f"{100*row['target_prototype_agreement']:.2f}%",源同类率=f"{100*row['source_same_class']:.2f}%",事后目标同类率=f"{100*row['posthoc_target_same_class']:.2f}%",事后整组纯度=f"{100*row['posthoc_target_pure_group']:.3f}%"))
class_table=[]
for t,l in zip(TASKS,LABELS):
    for c in range(2 if t.startswith('twitch') else 4):
        a=next(r for r in classrows if r['task']==t and r['cls']==c and r['structure']=='top5');b=next(r for r in classrows if r['task']==t and r['cls']==c and r['structure']=='random5')
        class_table.append(dict(任务=l,类=c,源数=a['source_count'],源Top5=f"{a['source_member_same_mean']*100:.2f}",源Random5=f"{b['source_member_same_mean']*100:.2f}",目标Top5事后=f"{a['posthoc_target_member_same_mean']*100:.2f}",目标Random5事后=f"{b['posthoc_target_member_same_mean']*100:.2f}"))
performance_table=[]
for t,l in zip(TASKS,LABELS):
    for m in ['no_structure','random5','top5']:
        a=select(perf,task=t,method=m)
        performance_table.append(dict(任务=l,方法=m,Accuracy=fmt(a,'accuracy',100),MacroF1=fmt(a,'macro_f1',100),最大预测类占比=fmt(a,'max_prediction_fraction',100)))
pr_table=[]
for t,l in zip(TASKS,LABELS):
    for c in range(2 if t.startswith('twitch') else 4):
        row=dict(任务=l,类别=c)
        for m in ['no_structure','random5','top5']:
            a=select(pc,task=t,method=m,cls=c);row[m+'召回']=f"{mean(a,'recall')*100:.2f}"
        pr_table.append(row)
results='''# E47A 封账复核：实验结果

日期：2026-11-30。状态：封账完成，保留并披露历史协议偏差；不能把原 Stage 1 标为隔离协议通过。正式复核输出位于本目录，原 E47A 输出原样保留。

## 覆盖与隔离

3任务×3种子×2结构×2域，共36个结构—域单元；无训练、无优化器更新、无新增检查点。原 Stage 1 未保存当时的 manifest，数据加载器会反序列化目标 y；只看到指标代码未使用目标真值，不能证明未读取。新目录先做独立前处理（明确反序列化目标标签容器），剥离 target y；新 Stage 1 在独立进程仅读取剥离副本，记录读取限制、softmax与模型哈希，封存 manifest 后才运行独立 Stage 2。target_labels_read=false 只指新 Stage 1，不指前处理或历史全流程。

源原型修正为“原始共享表示按类均值后L2归一化”。新旧逐中心对比除 proto 字段外全部逐元素一致，见 legacy_replay_comparison.csv。成员、阈值、数据划分和骨干未变。

## 固定末轮历史成绩独立复算

单位%，均值±样本标准差（三种子）。反向无新增结构参照为 base200；不是等预算普通续训。前向和Twitch的Top5/Random5训练随机流未配对，差值不作严格因果效果。

'''+table(main,list(main[0]))+'\n'+table(performance_table,list(performance_table[0]))+'''
## 结构条件

以下是三种子算术均值。事后列仅在 Stage 1 封存后计算，POSTHOC—NOT FOR SELECTION。

'''+table(metrics,list(metrics[0]))+'''
## 源尾类与事后目标逐类支持

同类成员率单位%。源最稀少类：Airport两向类2；Twitch类1。源统计按当前训练样本；目标统计按全部目标节点。

'''+table(class_table,list(class_table[0]))+'''
## 逐类下游表现

以下为三种子召回均值（%）。完整逐种子 Precision/Recall/F1/support 见 posthoc_target_truth_performance_classwise.csv；混淆矩阵和独立手工/sklearn核对见 verification.json。禁止以这些事后结果选择配置。

'''+table(pr_table,list(pr_table[0]))+'''
复算修正：Airport正向 Random5 类0召回为13.47%，旧E44文字写12.8%；本次以保存预测独立复算为准，未改旧文档。

## 核验与文件

- verification.json：36单元实测检查、成员与历史池/文件逐元素一致、当前检查点/成员/协议SHA、全部中心数匹配、合法唯一非自身五成员、有限数、概率归一、手工/sklearn一致、Stage1文件在Stage2后SHA不变、旧证据SHA不变。
- stage1_manifest.json、stage1_runtime_evidence.json、../export_manifest.json：阶段顺序、代码/文件/输入身份、目标字段白名单、读取日志与模型参数前后相同。
- E45有历史基础检查点SHA且匹配；E34/E35没有历史基础SHA，指定路径/epoch/当前SHA和source索引可核验，历史字节身份无法追溯证明。
- closeout_structure_three_seed.csv / closeout_classwise_three_seed.csv：报告表格和补充结构图数据。
- no_target_metrics_seedwise.csv / source_classwise.csv / prior_shift.csv / effect_context.csv：封存的Stage1原始汇总；center_audit_*.npz 的中心id为行号，task/seed来自文件名，domain/structure来自字段前缀。
- posthoc_target_truth*.csv/png：独立Stage2同类支持、整组纯度、逐类、主要指标和预测分布。posthoc_target_classwise.csv为实验卡要求的同内容兼容文件。
- paired_reverse_only.csv：只列3个配对点，不作小样本相关结论。

Git未提交、未推送；没有启动E47B。
'''
write(S/'实验结果.md',results)

analysis='''# E47A 封账复核：实验分析

日期：2026-11-30。结论：相似成员有条件地改善结构支持，但当前代理不足以给出通用启用规则；E47A不能证明超边已解决不平衡图域适应。历史Stage1隔离证据不足，新的隔离重放完成。此次没有训练、调参或选择阈值。

## 事实

### Airport USA→Europe：支持改进存在，但尾类污染仍高

Top5目标同类成员率39.95%，随机24.29%，提高15.66pp；源同类率71.09%对40.47%。目标输入/表示余弦0.725/0.837，对随机0.024/0.441；目标预测一致55.62%对51.18%，原型一致71.16%对36.89%。几何与原型差异比预测一致差异更明显。

然而源多数类3的Top5同类率97.39%，最小源类2仅26.21%；目标整组六节点全同类只有0.50%。目标类0 Top5同类率23.03%还低于随机24.92%，其下游召回却从13.47%提高至31.65%。这直接否定“某一类局部同类率越高，其下游收益必然越大”的简单解释；训练动态、原边及归一化的共同影响没有被本次离线审计分离。

Top5固定末轮Macro-F1 39.42±1.34，高于随机34.38±2.73和普通续训24.89±1.24。类0/1/2召回31.65/34.34/18.52%，类3为84.97%；随机类0为13.47%。提示成员排序有价值，不能排除不同训练随机流的贡献。

### Airport Europe→USA：高一致性和高总体纯度掩盖尾类失败

源Top5同类率74.78%，随机40.52%；但源类0为99.57%、类3为83.73%，类1仅9.52%（随机13.97%），最稀少类2只有4.00%（随机5.33%）。总体均值改善并未保护尾类，180个源训练节点的类别支持非常不均。

目标Top5预测一致98.49%，原型一致92.18%；随机也已达97.07%/91.16%。基线目标最大预测类占比98.57%，随机成员表示余弦也高达0.869。高一致性可由共同塌缩产生，不能当作可靠标签证据。目标真实同类率Top5为38.71%，随机24.99%，但Top5整组纯度为0（所有种子均无纯组）。成员真实同类有所改善，不代表整个超边可靠。

Top5下游最大预测类占比95.38%，类0/1/2召回1.46/1.68/1.01%，类3为99.67%，Macro-F1仅12.35±0.20。与随机的+0.80pp配对更严格，但没有实用的性能恢复。极小源域、源尾类构群污染与已有塌缩是事实；将其具体归因为某种过平滑或对比吸引仍需干预，不能从离线统计推出因果。

### Twitch ES→DE：高源纯度无法迁移；相似也会混类

源Top5同类率86.61%，随机83.48%，大部分源均值来自占90.93%的类0；源尾类1仅24.45%对随机9.51%。目标真实同类率Top5为56.25%，随机52.14%，仅+4.11pp。目标类0为48.00%，类1为61.65%；Top5六节点纯组8.72%，约九成群组仍混类。

目标预测一致74.52%对随机58.95%，原型一致76.09%对59.90%；较高代理一致并未对应实用净收益。Top5目标预测94.21%集中到源多数类0，目标类1召回8.51%，普通续训为43.77%；Top5 Macro-F1 36.81±2.27，比普通续训低19.80pp。源分布[3288,328]，事后目标[3756,5742]，多数类反转；这是解释用真值，不是启用规则。

## 先验统计和低置信指标的边界

共同起点基线最大预测类占比：Airport正向68.17%、Twitch68.77%、Airport反向98.57%。源真实先验对目标预测先验JS分别0.0910/0.0637/0.2246；源共享预测对目标预测JS分别0.1145/0.0190/0.3149。Twitch的JS反而小，说明“预测先验接近源域”不能证明目标真实先验匹配。它可能恰是错误先验被模型复制；不能单凭小JS判断安全。

原卡低置信定义max softmax<0.5，在二分类中数学上恒不可能（max至少0.5），Twitch该字段恒0；正向Airport为12.11%，反向为0.42%。跨类别数比较有结构性偏差，不能把这个阈值当成通用可靠性规则。本批保留冻结定义，没有看目标结果改阈值。

## 描述性关联

spearman_descriptive.csv为9个任务—种子点，20项预列统计—效应组合；不同点共享任务、数据和源采样，不能视作9个独立任务。举例：目标原型一致率增量与Top5−Random5的rho=0.483，预测一致增量rho=0.250；输入余弦增量rho=-0.333。低置信比例与Top5−无结构rho=0.936、邻居重合增量rho=-0.883也受任务分组、二分类阈值退化与反向参照预算差异影响。CSV保留原程序p值，但不能作有效显著性证据，也不按相关大小筛选规则。E45的3个配对点单列，不作相关结论。

## 不能支持的结论

- 不能说固定Top5普遍有效、源纯度高可保证迁移、目标预测/原型一致即是真实可靠。
- 不能说相似成员的优势就是超图独有高阶表达收益；当前线性B(BᵀX)仍等价相应加权普通图。
- Airport正向/Twitch的Top5−Random5未配对随机流，不作严格因果效应。反向Top5−base混有50轮续训预算，不能作为等预算结构净效应。
- 无法追溯证明旧Stage1未读取标签；新重放不能洗去历史偏差。E34/E35缺历史基础文件SHA也不能通过今天计算哈希补造。

## E47B可能使用的无标签信号（仅建议）

1. 预测集中度与源共享路径/目标预测先验冲突联合报告，作为风险提示；不能把小JS当作安全通行证。
2. 几何紧致和伪标签—源原型交叉一致的联合证据，必须附带置信/间隔及塌缩检查；预测与原型可能共同错误，单个一致率不够。
3. 源分层校准的逐类支持、尤其尾类污染与可拒绝构群的覆盖权衡。源类1/2受损的反向案例说明必须逐类检查，不能只优化总均值。

没有证明这些信号可以无监督预测结构收益，没有新阈值或最佳规则；任何E47B方案须另行冻结并获用户决定。本次不启动。

## 协议、核验与局限

旧证据原样保存；legacy_snapshot.json不填假历史时间或target_labels_read=false。旧loader完整载入target y，未见其进入Stage1指标，历史隔离状态仍是不通过/证据不足。新前处理如实声明会反序列化带标签容器，仅把非标签字段交给独立Stage1进程；不能称整个工作流从未接触目标标签。Stage1运行时open审计钩子提供本次可核验的路径证据，不是操作系统级对任意恶意代码的形式化隔离证明。

新Stage1只做冻结骨干前向，模型参数前后哈希相同，分类softmax逐次核验；Stage2读取真值后Stage1全部封存文件SHA不变。所有36个结构—域单元成员与指定历史保存文件一致，无非法/重复/自身成员，中心数一致，指标有限。27份历史末轮预测独立复算Accuracy、Macro-F1、逐类P/R/F1、混淆矩阵，手工公式与sklearn一致，Macro-F1与effect_context一致。

源原型修正仅影响proto字段，新旧逐中心非proto数组完全一致；center_id为行号、其余标识编码在文件名和字段前缀，可无歧义恢复。Top5静态池跨种子完全相同时，三种子的目标纯度也相同，不能把零方差误认作多个独立数据证据。仅三个任务、两个数据家族，不能推断普适性；只审计共同起点，未测量结构续训过程中纯度或表示动态；低置信冻结阈值在二分类退化。运行前发现其他Python进程，其命令行查询无权限，本次未启动训练或终止外部进程；当前实验环境与交接一致（Python3.14.5、Torch2.10.0+cpu）。

Git未提交、未推送。E01—E46未重跑，E47B未启动。
'''
write(S/'实验分析.md',analysis)
record='''# 47A 结构收益条件审计：封账记录

2026-11-30。状态：完成并披露协议偏差。未训练、未调参、未重跑E01—E46；未启动E47B，未提交/推送Git。

实际仓库E:\\知识图谱图的域迁移问题\\实验，核对本地main/HEAD=caa53b135a62420b06a3b25216f9a1fbd89cb446。接手时工作区存在未跟踪交接文档，未删除或覆盖。

旧E47A_结构收益条件审计保留：当时没有Stage1 manifest，load链会反序列化目标y，不能补造target_labels_read=false；代码未见目标真值进入无标签指标，但历史隔离证据不足。新建[E47A封账复核](../E47A_封账复核_2026-11-30/实验方案.md)，在独立前处理（声明会读取目标标签容器）导出无目标标签副本后，用独立进程重放Stage1，封存manifest后执行独立Stage2。修正原型为原始共享表示类均值再归一化；其余非proto逐中心数组与旧证据逐元素相同。

覆盖3任务×3种子×2结构×2域=36；指定检查点、source_indices、训练Top5池、Random5文件核对通过。E45历史基础SHA匹配；E34/E35仅能核验当前路径/epoch/协议/SHA，历史字节缺乏同期哈希证明。

Top5/Random5事后目标同类成员率：Airport正向39.95/24.29%，反向38.71/24.99%，Twitch56.25/52.14%。更同类不保证净收益；Airport反向目标预测一致98.49%，但Top5纯组六节点占比0，尾类支持和下游召回仍失败。Twitch目标Top5类1召回8.51%，普通续训43.77%；二分类max softmax<0.5指标恒0，不能从其高相关推导门控。

固定末轮Macro-F1独立复算：Airport正向无结构24.89±1.24/Random5 34.38±2.73/Top5 39.42±1.34；反向base200 9.99±0.01/11.56±0.37/12.35±0.20；Twitch56.61±0.53/34.02±0.54/36.81±2.27。前向/Twitch随机流未配对，反向配对；反向base并非同预算续训。Airport正向Random5类0召回复算13.47%，旧文字12.8%不准确。

主文件：[结果](../E47A_封账复核_2026-11-30/summary/实验结果.md)、[失败分析](../E47A_封账复核_2026-11-30/summary/实验分析.md)、[verification](../E47A_封账复核_2026-11-30/summary/verification.json)、[Stage1 manifest](../E47A_封账复核_2026-11-30/summary/stage1_manifest.json)。对应逐类P/R/F1、预测分布、主指标、事后纯度、无标签结构CSV和图齐备。描述性相关n=9，存在任务混杂、不作显著性或因果判断。

仅建议后续保留塌缩/先验风险、几何与预测—原型交叉证据、源逐类尤其尾类支持三类候选信号；尚未验证可用门控或阈值，等待用户决定E47B。
'''
write(R/'实验记录'/'47A_结构收益条件审计.md',record)
readme=R/'README.md';body=readme.read_text(encoding='utf-8-sig')
assert 'E47A封账复核完成（2026-11-30）' not in body
prefix='''**E47A封账复核完成（2026-11-30），历史协议偏差已披露：**[完整结果](E47A_封账复核_2026-11-30/summary/实验结果.md)、[中文失败分析](E47A_封账复核_2026-11-30/summary/实验分析.md)、[实验记录](实验记录/47A_结构收益条件审计.md)、[核验](E47A_封账复核_2026-11-30/summary/verification.json)。旧Stage1缺同期manifest，loader会反序列化目标标签，隔离证据不足；旧证据原样保留。新目录使用剥离目标标签的输入独立重放Stage1、封存后执行Stage2，不训练、不调参。Top5事后目标同类率较随机提高不代表迁移净收益；反向Airport和Twitch仍失败。前向/Twitch随机流未配对，反向参照base200非等预算续训。E47B未启动，Git未提交/推送。下文更新日以前的“下一步”和“进行中”为历史状态。

'''
parts=body.split('\n',2);newbody=parts[0]+'\n\n'+prefix+'\n'.join(parts[1:])
readme.write_text(newbody,encoding='utf-8')
write(N/'environment.json',json.dumps(dict(python=sys.version,numpy=np.__version__,matplotlib=matplotlib.__version__,torch=__import__('torch').__version__,scipy=__import__('scipy').__version__,sklearn=__import__('sklearn').__version__,timezone='Asia/Shanghai'),indent=2))
print('REPORTS_AND_FIGURES_DONE')
