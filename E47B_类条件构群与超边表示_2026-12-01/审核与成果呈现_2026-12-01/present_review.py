from pathlib import Path
import csv,json,hashlib,datetime
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
R=Path(r'E:\知识图谱图的域迁移问题\实验\E47B_类条件构群与超边表示_2026-12-01');S=R/'summary';O=R/'审核与成果呈现_2026-12-01'
assert (O/'独立核验.json').exists();check=json.loads((O/'独立核验.json').read_text(encoding='utf-8'));assert check['audited_runs']==check['checkpoint_replays']==60
font=FontProperties(fname=r'C:\Windows\Fonts\msyh.ttc');plt.rcParams['font.family']=font.get_name();plt.rcParams['axes.unicode_minus']=False
def rows(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def select(rs,**kw):return [r for r in rs if all(str(r[k])==str(v) for k,v in kw.items())]
def avg(rs,k):return float(np.mean([float(r[k]) for r in rs]))
def stat(rs,k,scale=100):
 x=[float(r[k])*scale for r in rs];return f'{np.mean(x):.2f}±{np.std(x,ddof=1):.2f}'
def write(p,t):assert not p.exists(),str(p);p.write_text(t,encoding='utf-8')
def csvwrite(p,rs):
 assert not p.exists()
 with open(p,'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
T=['airport_usa_to_airport_europe','twitch_es_to_twitch_de'];TASKLABEL=['Airport：美国→欧洲','Twitch：西班牙→德国']
V=['baseline','binary','random5_linear','top5_linear','rule_linear','matched_linear','top5_node','top5_edge','rule_edge','matched_edge']
LABEL={'baseline':'普通续训','binary':'二元边','random5_linear':'随机5成员·线性','top5_linear':'相似Top5·线性','rule_linear':'筛选规则·线性','matched_linear':'匹配随机·线性','top5_node':'相似Top5·节点模块','top5_edge':'相似Top5·显式超边','rule_edge':'筛选规则·显式超边','matched_edge':'匹配随机·显式超边'}
COLOR={'baseline':'#66717e','binary':'#aeb6c0','random5_linear':'#c1c6ce','top5_linear':'#407aa6','rule_linear':'#d28b41','matched_linear':'#c3aa8a','top5_node':'#8876ad','top5_edge':'#137e82','rule_edge':'#c07535','matched_edge':'#b39a83'}
metrics=rows(O/'独立复算_逐种子.csv');classes=rows(O/'独立复算_逐类.csv');pairs=rows(O/'独立复算_配对效应.csv');dist=rows(S/'prediction_distribution.csv')
summary=[]
for t,l in zip(T,TASKLABEL):
 for v in V:
  rs=select(metrics,task=t,variant=v);summary.append(dict(任务=l,配置=LABEL[v],代码=v,Accuracy=stat(rs,'accuracy'),MacroF1=stat(rs,'macro_f1'),源尾类目标召回=stat(rs,'tail_recall'),最大预测类占比=stat(rs,'max_prediction_fraction')))
csvwrite(O/'成果主表.csv',summary)
contrast=[]
for t,l in zip(T,TASKLABEL):
 for key,name in [('top5_vs_random','相似Top5−随机5'),('operator_top5','显式超边−线性（Top5）'),('edge_vs_node','显式超边−节点模块（Top5）'),('member_linear','筛选规则−Top5（线性）'),('member_edge','筛选规则−Top5（显式超边）'),('reliability_linear','筛选−匹配随机（线性）'),('reliability_edge','筛选−匹配随机（显式超边）')]:
  rs=select(pairs,task=t,comparison=key);x=[float(r['difference_pp']) for r in rs]
  contrast.append(dict(任务=l,比较=name,均值pp=float(np.mean(x)),样本标准差pp=float(np.std(x,ddof=1)),seed0=x[0],seed1=x[1],seed2=x[2],正号数=sum(z>0 for z in x)))
csvwrite(O/'成果配对差值.csv',contrast)
fig,axes=plt.subplots(2,2,figsize=(16,12),gridspec_kw={'height_ratios':[1.65,1]})
for ax,t,l in zip(axes[0],T,TASKLABEL):
 for i,v in enumerate(V):
  x=[float(r['macro_f1'])*100 for r in select(metrics,task=t,variant=v)];mu=np.mean(x);sd=np.std(x,ddof=1)
  ax.barh(i,mu,xerr=sd,height=.68,color=COLOR[v],error_kw={'capsize':3,'elinewidth':1});ax.scatter(x,[i]*3,c='black',s=12,zorder=3,alpha=.6)
  ax.text(mu+sd+.7,i,f'{mu:.2f}±{sd:.2f}',va='center',fontsize=9)
 ax.set_yticks(range(len(V)),[LABEL[v] for v in V],fontsize=10);ax.invert_yaxis();ax.set_xlim(0,70);ax.set_xlabel('目标 Macro-F1（%）');ax.set_title(l,fontsize=14,fontweight='bold');ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
ax=axes[1,0];names=[('top5_vs_random','相似−随机'),('operator_top5','超边−线性'),('edge_vs_node','超边−节点模块')];xx=np.arange(3)
for j,(t,l,col) in enumerate(zip(T,['Airport','Twitch'],['#137e82','#d28b41'])):
 mu=[];sd=[]
 for key,_ in names:
  x=[float(r['difference_pp']) for r in select(pairs,task=t,comparison=key)];mu.append(np.mean(x));sd.append(np.std(x,ddof=1))
 ax.bar(xx+(j-.5)*.34,mu,.34,yerr=sd,capsize=3,color=col,label=l)
 for k,val in enumerate(mu):ax.text(xx[k]+(j-.5)*.34,val+(1.1 if val>=0 else -1.1),f'{val:+.2f}',ha='center',va='bottom' if val>=0 else 'top',fontsize=10)
ax.axhline(0,c='black',lw=.8);ax.set_xticks(xx,[n for _,n in names]);ax.set_ylabel('配对 Macro-F1 差值（百分点）');ax.set_ylim(-11,13);ax.set_title('三项核心证据：两任务方向不同');ax.legend()
ax=axes[1,1];chosen=['baseline','top5_linear','top5_node','top5_edge','rule_linear','rule_edge'];x=np.arange(len(chosen))
for t,l,col,marker in zip(T,['Airport：源类2','Twitch：源类1'],['#137e82','#d28b41'],['o','s']):
 mu=[];sd=[]
 for v in chosen:
  z=[float(r['tail_recall'])*100 for r in select(metrics,task=t,variant=v)];mu.append(np.mean(z));sd.append(np.std(z,ddof=1))
 ax.errorbar(x,mu,yerr=sd,color=col,marker=marker,capsize=3,label=l)
ax.set_xticks(x,['普通续训','Top5线性','Top5节点','Top5超边','筛选线性','筛选超边'],rotation=25,ha='right');ax.set_ylabel('源最稀少类在目标域的召回（%）');ax.set_ylim(0,58);ax.set_title('最高总分不等于最高尾类召回');ax.legend(fontsize=9);ax.grid(axis='y',alpha=.15)
fig.suptitle('E47B 审核后成果总览｜60次固定末轮实验，两个任务、三个种子',fontsize=18,fontweight='bold',y=.995)
fig.text(.5,.005,'误差线为三种子样本标准差；黑点为单种子。仅描述本批结果，不作显著性或超图独有能力声明。',ha='center',fontsize=10)
fig.tight_layout(rect=[0,.025,1,.975]);fig.savefig(O/'成果总览.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(14,13))
for col,(t,l) in enumerate(zip(T,TASKLABEL)):
 C=4 if t.startswith('airport') else 2
 for row,key,title,rs in [(0,'recall','逐类召回',classes),(1,'predicted_fraction','预测分布',dist)]:
  ax=axes[row,col];arr=np.array([[avg(select(rs,task=t,variant=v,cls=c),key) for c in range(C)] for v in V]);im=ax.imshow(arr,cmap='YlGnBu',vmin=0,vmax=1,aspect='auto')
  for i in range(len(V)):
   for c in range(C):ax.text(c,i,f'{arr[i,c]*100:.1f}',ha='center',va='center',color='white' if arr[i,c]>.55 else 'black',fontsize=10)
  true=[avg(select(dist,task=t,cls=c),'true_fraction') for c in range(C)]
  ax.set_xticks(range(C),[f'类{c}\n目标占比{true[c]*100:.1f}%' for c in range(C)]);ax.set_yticks(range(len(V)),[LABEL[v] for v in V]);ax.set_title(l+'｜'+title+'（%）');fig.colorbar(im,ax=ax,fraction=.04)
fig.suptitle('逐类表现与预测塌缩｜事后目标真值评价，不用于选择配置',fontsize=17,fontweight='bold');fig.tight_layout(rect=[0,0,1,.97]);fig.savefig(O/'逐类表现与预测塌缩.png',dpi=180);plt.close(fig)
fixes=[
dict(级别='重要',原表述='只有两条稳定复现的结论',审核='遗漏Airport edge−node：+1.61pp，三个种子+1.78/+2.11/+0.94。它是控制新增参数量后的条件性信号，但不等于超图独有。'),
dict(级别='重要',原表述='筛选规则没有价值',审核='应限于没有优于固定Top5。Airport rule−matched：线性+3.75pp、超边+1.34pp，均仅2/3正号；不能抹去部分相对随机的信号，也不能称稳定成功。'),
dict(级别='重要',原表述='拒绝尾类直接压低目标召回',审核='可报告低源覆盖与低目标召回并存；缺少只改变尾类接纳而保持其他条件的干预，直接机制因果尚未识别。'),
dict(级别='重要',原表述='源目标先验反转是根因',审核='先验反转是已知数据事实和候选贡献因素，当前矩阵未独立干预先验、平滑、损失路径或伪标签，不足以认定唯一或主要根因。'),
dict(级别='数值/呈现',原表述='尾类排序中random14.14 > binary15.49',审核='排序错误。Airport召回从高到低：Top5节点19.87、Top5线性19.53、Top5超边18.86、匹配线性17.85、匹配超边16.84、二元边=筛选超边15.49、筛选线性14.48、随机14.14、普通续训7.07。'),
dict(级别='证据边界',原表述='显式超边是放大器；结构开关能控制Twitch伤害',审核='可作为机制假设或后续研究问题；当前只支持给定Top5算子效应在两任务方向相反，未验证有效的无标签开关。'),
dict(级别='解释遗漏',原表述='Airport总分提升隐含保护尾类',审核='Top5超边相对线性：类0召回21.21→41.75%，类2召回19.53→18.86%。本次算子收益主要来自类0，不能称最稀少类召回改善。')]
csvwrite(O/'审核修订清单.csv',fixes)
report='''# E47B 独立审核报告与成果呈现

审核日期：2026-12-01。审核结论：**数值与工件核验通过；科学表述需要修订。** 原DeepSeek报告保留，不覆盖旧CSV、图、模型或封账文件。本目录提供追加审核证据与汇报图。

## 1. 独立核验

独立重算60份末轮预测的Accuracy、Macro-F1、逐类Precision/Recall/F1、尾类召回及最大预测类占比，手工混淆矩阵公式与sklearn一致；三种子均值和样本标准差、66个预列配对差值与原CSV一致。再次独立载入60个第50轮检查点重放，最大logit误差为0。共验证训练与封账清单979个文件引用的SHA，训练代码/依赖身份与冻结协议一致；六组各十配置的起点、源索引、锚点和额外模块初始化匹配，成员合法及rule/matched规模匹配。

训练manifest完成时间03:54:31，原评价verification为10:48:31，原封账为10:58:29（北京时间）。这支持先封存后评价的工件顺序；回溯核验不能形式化证明任何外部进程从未接触标签。本次未训练、未调参、未选择配置，未提交/推送Git。

## 2. 可以汇报的三项成果

**成果一：在相同起点与训练随机流下，进一步确认了相似成员的排序价值。** Top5线性−Random5线性：Airport +7.07pp（+4.78/+9.14/+7.30），Twitch +3.69pp（+8.15/+1.01/+1.90），均3/3同号。相比早期E43/E44混有不同训练随机流，本批归因更严格。但Twitch相似结构仍低于普通续训，排序价值不等于实用净收益。

**成果二：显式群组非线性在Airport有超过同参数量节点模块的条件性收益。** Top5显式超边42.11±0.26，线性38.28±2.85，节点模块40.49±0.85。超边−线性+3.83pp、超边−节点+1.61pp，均3/3同号。普通续训24.99±0.34、二元边35.23±2.65。可保留为当前Airport条件下的候选算子；因MLP也作用于原二元边、缺binary_edge及更一般图网络对照，不能称超图独有高阶收益。

**成果三：可靠性筛选的失败边界已被具体证伪。** 在Airport，rule线性36.77±3.65、rule超边41.29±0.29，分别低于同算子的Top5约1.50/0.81pp，均3/3负号。源类2覆盖3.45%、条件同类率0；目标类2召回rule线性14.48%、rule超边15.49%，低于Top5线性19.53%、Top5超边18.86%。Twitch尾类源覆盖0.10%，rule超边最大预测类占比98.19%，未修复塌缩。这否定了“本套源校准预测—原型筛选能优于Top5并保护尾类”的假设，不否定所有成员规则。

## 3. 完整主结果

单位%，三种子均值±样本标准差。不是按目标成绩筛选后的排行榜，全部预注册配置均列出。

'''
keys=list(summary[0]);report+='|'+'|'.join(keys)+'|\n|'+'|'.join(['---']*len(keys))+'|\n'+''.join('|'+'|'.join(str(r[k]) for k in keys)+'|\n' for r in summary)
report+='''
## 4. 不能遗漏的反例和折中

- Twitch普通续训56.73±1.10，Top5线性37.31±0.28，Top5超边30.94±1.79；超边−线性−6.36pp，三个种子全负。Top5超边−节点模块仅+0.046pp，1/3正号，无一致优势。不能将Airport的算子收益外推。
- Airport高总分不等于最高尾类召回：Top5超边的类2召回18.86%，低于节点模块19.87%与线性19.53%。相对线性，类0召回从21.21%升至41.75%，其F1提高约18.94pp，是总体Macro-F1增益的主要来源；类1召回39.39%降至32.32%，类2略降，存在类间折中。
- rule没有优于Top5，不等于没有任何成员信息：Airport rule相对相同中心/大小的匹配随机，线性均值+3.75pp、超边+1.34pp，均仅2/3同号。Twitch对应−3.40pp（1/3正）/+0.37pp（2/3正）。正确结论是信号有限且依任务/算子，不足以替代固定Top5。
- 普通续训保留源补偿/PPMI，而结构路径关闭源补偿；与baseline差值包含训练路径差异。四核心、匹配随机和参数量对照更适合局部归因。

## 5. 对原审阅结论的修订

'''
for i,item in enumerate(fixes,1):report+=f"{i}. **{item['原表述']}**：{item['审核']}\n\n"
report+='''
## 6. 当前贡献与边界

可定位为：在不平衡图域适应中，完成成员相似性与群组算子的配对因子研究，得到Airport的条件性收益，以及源纯度、尾类覆盖与目标迁移之间的失败证据。未形成已验证的通用原创算法；新增MLP/残差是借鉴组件。本批没有原句/事件证据，不是MMGraph-Agent的RAG复现，也没有证明有效的无标签结构开关。

仅两任务、三种子，不作显著性声明。支持/校准划分发生在全源预训练之后，不是独立骨干留出验证；成员对相关，经验0.8门槛不是统计可靠性保证。新增组保留中心身份，与旧set去重不同，不混用历史数值作严格配对。下一步若继续，应先补足归因缺口与尾类支持机制；本审核不启动新实验、不决定新阈值。

## 7. 汇报用表述

“我们完成了两个迁移任务、三个种子、十种配置的60次受控实验。在共享骨干起点和训练随机流下，相似成员选择相对随机成员保持一致排序优势；显式群组非线性在Airport得到42.11±0.26的Macro-F1，并比同参数量节点模块高1.61个百分点。但该算子在Twitch加重负迁移，源域校准的可靠性筛选也未改善尾类。因此目前成果是条件性结构收益及可复核的失败机制线索，尚不能宣称解决了类别不平衡图域适应。”

## 8. 文件

- 成果总览.png：主指标全矩阵、三项核心配对差值、尾类折中。
- 逐类表现与预测塌缩.png：全部配置逐类召回与预测分布。
- 成果主表.csv、成果配对差值.csv：图和汇报表的对应数据。
- 审核修订清单.csv：数字/措辞/归因修正。
- 独立核验.json及独立复算_*.csv：核验依据。

旧证据保持原样；没有训练、提交、推送或自动启动下一批。
'''
write(O/'审核报告与成果呈现.md',report)
manifest=dict(created_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),numeric_audit_passed=True,original_evidence_modified=False,training_started=False,
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in O.iterdir() if p.is_file()})
write(O/'成果清单.json',json.dumps(manifest,ensure_ascii=False,indent=2))
print('PRESENTATION_CREATED',len(summary),'rows; 2 figures; review report')
