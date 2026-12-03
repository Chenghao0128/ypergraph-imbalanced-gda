from pathlib import Path
import csv,json,hashlib,datetime
import numpy as np
REPO=Path(r'E:\知识图谱图的域迁移问题\实验');ROOT=REPO/'E47B_类条件构群与超边表示_2026-12-01'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def new(p,t):
    assert not p.exists(),str(p);p.write_text(t,encoding='utf-8')
manifest=read(ROOT/'training_manifest.json');assert manifest['units']==60 and manifest['target_labels_read'] is False
steps=0;groups={};checks=[]
for p in sorted(ROOT.glob('*/*/complete.json')):
    d=p.parent;c=read(p);pr=read(d/'protocol.json');h=read(d/'history.json')
    assert len(h)==50 and [r['epoch'] for r in h]==list(range(1,51))
    assert all(all(np.isfinite(r[k]) for k in ['loss','ce','cb','cd','unlabeled_max_prediction_fraction']) for r in h)
    assert sha(d/'predictions_no_target.npz')==c['prediction_sha256']
    assert sha(d/'protocol.json')==c['protocol_sha256']
    steps+=len(h);groups.setdefault((pr['task'],pr['seed']),[]).append(pr)
    checks.append(dict(task=pr['task'],seed=pr['seed'],variant=pr['variant'],epochs=50,prediction_sha_match=True,protocol_sha_match=True))
assert len(checks)==60 and steps==3000
for key,rs in groups.items():
    assert len(rs)==10
    for k in ['base_parameter_hash','extra_initial_hash','source_indices_sha256']:assert len({r[k] for r in rs})==1
    assert all(r['anchors_sha256']==rs[0]['anchors_sha256'] for r in rs)
new(ROOT/'handoff_status_2026-12-01.json',json.dumps(dict(captured_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
    status='training_complete_evaluation_pending_handed_to_DeepSeek',completed_runs=60,optimizer_steps=steps,
    target_metrics_computed_here=False,target_truth_read_here=False,training_manifest_sha256=sha(ROOT/'training_manifest.json'),
    checks=checks,identity_groups=6,lightweight_checks_passed=True,
    pending=['full training/checkpoint/preparation SHA verification','all 60 final checkpoint replays','posthoc target truth metrics','CSV and plots','visual QA','final Chinese interpretation and record','final_verify.py'],
    note='The old execution session is already closed; no experiment process was killed and no other Python process was touched.'),ensure_ascii=False,indent=2))
summary='''# E47B 阶段总结：训练完成，目标评价交DeepSeek

更新：2026-12-01。用户要求“已有的进行总结，没做完的写成实验卡，交给DeepSeek做”。因此本对话停在已完成工件核对和交接，不启动目标真值评价。

## 已完成的成果

1. 延续E47A：历史隔离偏差已披露，旧证据保留，新目录隔离审计已封账。本批复用其去目标标签输入和剥离的共同起点权重。
2. E47B方案、代码与校准规则已在训练前冻结，2任务×3种子×10配置=60次续训全部完成；每次固定50轮，共3000次优化器更新。原始基础200轮未重跑，E01—E46未重跑。
3. 四核心因子为固定Top5/可拒绝规则×线性/显式超边表示；另有普通续训、二元边、随机五成员、逐中心成员数匹配随机的线性/显式超边、参数量匹配节点模块对照。
4. 初始edge/node/linear前向等价、BBᵀ数值和有限损失/梯度首检通过。edge/node均新增33824参数，末层零初始化；新模块不改变初始函数。
5. 全6任务—种子单元的成员/阈值/算子已保存。rule与matched接纳中心、每中心成员数、新增组数和实际H总列数均匹配；群组保留中心身份。
6. 训练manifest于2026-12-01 03:54:31（北京时间）封存，声明target_labels_read=false，blocked_reads为空。训练进程只消费剥离输入，Python open读取限制和访问日志在manifest内，不宣称操作系统级形式化隔离。
7. 本次交接轻量复核：60份完成标志、60×50轮完整有限损失记录、预测文件与protocol的SHA一致；6组各10配置的基础参数、额外模块初始化、源索引和锚点一致。未做完整检查点SHA复核或60模型重放，交DeepSeek完成。

## 已知源域结果（不能替代目标效果）

下表为三种子源真实类别下的接纳中心比例，以及有接纳成员对时的条件同类率均值；低覆盖或无有效对不能当作高质量支持。

|任务|源真实类|接纳中心比例|接纳成员对同类率|
|---|---:|---:|---:|
|Airport USA→Europe|0|1.45%|0.00%|
|Airport USA→Europe|1|47.92%|96.32%|
|Airport USA→Europe|2（最稀少）|3.45%|0.00%|
|Airport USA→Europe|3（多数）|85.28%|100.00%|
|Twitch ES→DE|0（多数）|58.64%|99.997%|
|Twitch ES→DE|1（最稀少）|0.10%|0.00%|

明确事实：这套规则把可靠新增支持主要留给多数类/部分较强类，尾类覆盖极低且剩余成员仍不可靠。不能把整体源纯度提高称为尾类保护成功。预测类阈值拒绝不等于该真实类节点全部退出，误分类节点仍可能按其他预测类入组。

这些事实提示类别偏置风险；是否影响目标Macro-F1、尾类召回，仍未评价，不能提前断言性能上升或下降。

## 尚未完成

- 本批目标Accuracy/Macro-F1和逐类P/R/F1、预测分布、配对效应、事后目标纯度全部尚未计算。
- 60个末轮检查点独立重放、训练manifest全部文件SHA/准备工件SHA复核尚未完成。
- 对应CSV、主要指标/逐类/预测分布/因子对照图、图表视觉检查、中文最终失败分析和正式实验记录尚未完成。
- summarize.py与final_verify.py已准备好，但都尚未运行；没有summary/verification.json。不能把有脚本等同于已完成交付。

## 解释边界

源骨干预训练见过全部当前源标签，本批校准不是严格独立泛化验证。源置信度与原型可能共同错误；本批没有额外先验冲突自动门控或类别平衡。新增组保留中心身份、不合并同成员组，与旧E43的set去重算子不同，不能混入历史成绩作配对结果。

显式超边MLP作用于原二元边和新增群组，缺binary_edge独立臂；node参数对照仅直接覆盖Top5，缺rule_node。不能宣称显式超边或高阶能力独有收益。MMGraph-Agent启发的是保留关系单元，本批仍没有原句/事件等外部语义证据，也不是其RAG复现。

## 交接入口

真实仓库：E:\\知识图谱图的域迁移问题\\实验。桌面同名目录不是完整Git工作区。

先读根目录《GPT实验卡_E47B_结果评价与封账_交DeepSeek_2026-12-01.md》，再按其顺序完成剩余封账。不要重跑已经完成的60次训练，不改阈值/成员/轮次，不自动扩展反向Airport或新配置，不提交/推送Git。

正式记录文件名“实验记录/47B_类条件构群与超边表示.md”预留给summarize.py，当前阶段记录另存，避免执行时文件名冲突。用户原有README修改和E47A未跟踪工件均保留。
'''
new(ROOT/'阶段总结_训练完成待评价.md',summary)
new(REPO/'实验记录'/'47B_阶段总结_待DeepSeek封账_2026-12-01.md',summary)
card='''# GPT实验卡：E47B 已有训练结果评价与封账（交DeepSeek）

签发/交接日期：2026-12-01。用户明确要求总结已有工作，把没做完的交DeepSeek。任务性质：只做已完成训练的复核、末轮评价、图表和记录；禁止新训练、改阈值或扩展矩阵。完成后报告并停止，不自动提交或推送Git。

## 1. 真实位置和当前状态

真实完整Git仓库：`E:\\知识图谱图的域迁移问题\\实验`。不要使用桌面同名的不完整目录。

本批：`E47B_类条件构群与超边表示_2026-12-01`。60/60次固定50轮训练均完成，合计3000次优化器更新；6任务—种子单元×10配置。训练于2026-12-01 03:54:31（+08:00）完成封存。训练进程已自然退出，旧工具会话已关闭；不要因为上一次聊天进度停在55/60就误判剩余训练未做，更不要重跑。

任务：Airport USA→Europe、Twitch ES→DE；seed0/1/2。配置：baseline、binary、top5_linear、rule_linear、top5_edge、rule_edge、random5_linear、matched_linear、matched_edge、top5_node。

每个运行目录已有protocol.json、history.json、checkpoint_0025.pt、checkpoint_0050.pt、predictions_no_target.npz、message_statistics.json、complete.json。预测文件含target_logits，不含target_y。summary/verification.json尚不存在，目标真值评价、图表和正式记录尚未完成。

## 2. 必须先读

1. 根目录AGENTS.md。
2. 本实验卡。
3. 本批阶段总结_训练完成待评价.md。
4. 本批实验方案.md（训练前冻结，不得回改）。
5. 本批预评价局限补充.md。
6. 本批preparation_manifest.json、smoke_verification.json、training_manifest.json、dependency_manifest.json、handoff_status_2026-12-01.json。
7. 本批run.py、summarize.py、final_verify.py（先审查后执行）。
8. E47A_封账复核_2026-11-30/summary/实验分析.md及verification.json，理解历史隔离偏差和输入来源。

本地Git HEAD接手时为caa53b135a62420b06a3b25216f9a1fbd89cb446，main与origin/main当时一致，README已有E47A修改及多个有效未跟踪工件。现在重新只读核对，不reset、不clean、不覆盖。用户禁止自动commit/push优先于AGENTS的一般同步要求。

## 3. 固定身份和禁止事项

training_manifest.json SHA256：`f0507f5df12dd886aa97e2aaaefa9147f9c59bdc6197f15afdb003891f6f773a`。

run.py SHA256：`99ac268c0b68067e5660b3dd028619b1ee3f7a6fd35fb6a9cba288882e141644`。

不可覆盖run.py、实验方案.md、prepared成员/阈值/算子、已完成预测、检查点或manifest。不可用目标真值选配置、挑轮次、改校准规则或只报告最佳种子。正式比较只能使用当前60个末轮预测，不以旧E43/E44未配对成绩替代本批对照。

先只读检查：60份complete、每份history恰50轮、训练manifest覆盖、源索引/基础参数/锚点/额外模块初始化的配对身份。原对话已做预测及protocol SHA轻量核对，但尚未完整核验所有checkpoint/成员SHA或重放模型。接手须完成，而不是照抄true标记。

## 4. 执行顺序

### A. 只读预检

- Git状态、环境、可用磁盘、活跃进程；不要终止其他Python进程。
- 打开training_manifest，核对上述SHA、units=60、epochs_per_unit=50、target_labels_read=false、blocked_reads为空；对files逐一实际重算SHA。
- 核对preparation_manifest所有文件SHA与run/方案SHA；核对6单元rule/matched成员数、接纳中心、实际H新增组数/总列数一致，成员合法唯一非自身。
- 若文件缺失、身份冲突、哈希变化，停止对应单元并报告，不使用其他文件替代，不自行重训。

### B. 独立末轮评价和重放

审阅summarize.py后，在真实仓库使用当前有效Python环境执行：

```powershell
python -B "E:\\知识图谱图的域迁移问题\\实验\\E47B_类条件构群与超边表示_2026-12-01\\summarize.py"
```

该脚本先验证训练封存，再读取原目标full.pt中的y，核对其SHA；对全部60个checkpoint_0050独立重放，比较保存target_logits（最大误差<1e-6）；计算固定末轮Accuracy/Macro-F1、逐类P/R/F1/support、源尾类对应目标召回、最差类召回、零召回类别数、最大预测类占比、预测分布与混淆矩阵，并用独立手工公式与sklearn核对。

目标真值仅用于本阶段评价及事后群组纯度，不反馈到任何配置。源域校准的高纯度不替代目标表现，不用目标标签重做成员或重新筛选中心。

脚本会生成summary CSV/7张图/verification/中文初稿，创建正式实验记录47B_类条件构群与超边表示.md并在README前追加状态。执行前确认这些输出不存在；当前阶段记录使用了不同文件名，没有占用正式记录名。

注意：脚本不是安全的可覆盖重跑器。若执行中断并产生部分输出，先保留现场、确认已做项。必要时在新文件中修复汇总程序、输出到新的封账子目录，记录版本与原脚本SHA；不要删旧CSV/图或反复运行覆盖。允许修复评价/排版代码错误，禁止变更训练定义或成员。若需改变实验卡定义，停止并报告。

### C. 图和对应数据

至少交付：主要指标main_comparison.png、class_recall.png、prediction_distribution.png、paired_factorial_effects.png、source_class_support.png、posthoc_target_truth_support.png、training_curves.png。逐图打开检查标签、图例、坐标、错误线和裁切，不能只确认文件存在。图必须有对应CSV；必要时补逐类Precision/F1图，保留已有输出。

### D. 人工解读和中文封账

summarize.py的实验分析只是带结果数字的初稿，必须阅读全矩阵后完善解读，或另写审阅结论.md，明确事实、机制假设、不能支持的结论和局限。不得把“脚本跑完”当作科研分析完成。

预注册重点比较：

- 成员效应：rule_linear−top5_linear；rule_edge−top5_edge。
- 算子效应：top5_edge−top5_linear；rule_edge−rule_linear。
- 交互：(rule_edge−rule_linear)−(top5_edge−top5_linear)。
- 筛选归因：rule_linear−matched_linear；rule_edge−matched_edge。
- 参数归因：top5_edge−top5_node。
- 固定相似成员：top5_linear−random5_linear。
- 实用净收益：与baseline、binary同时比较，不仅与随机比较。

均逐seed列差值和正号数，并报告均值±样本标准差；两任务分别分析，不把60个配置当60个独立重复，不作显著性或普适因果声明。

若只提高总体纯度而尾类覆盖/召回或Macro-F1未改善，明确不支持“保护尾类”假设。若与匹配随机相当，无法把收益归于可靠成员选择。若不优于node对照，不能归为群组特有信息。出现涨分也要检查是否只改善多数类、是否三个种子一致。

### E. 最终核验与停止

只有所有图已实际视觉检查、解读和正式记录完成后，才执行：

```powershell
python -B "E:\\知识图谱图的域迁移问题\\实验\\E47B_类条件构群与超边表示_2026-12-01\\final_verify.py"
```

该脚本检查60个模型重放记录、3000轮记录、complete里的checkpoint/预测/protocol SHA、输入和依赖SHA、E47A旧证据不变，生成最终closeout_manifest。脚本中的figures_visually_reviewed=true是执行前提，不是脚本自动证明；未看图不得运行它假装通过。

最后核对Git diff --check与状态，无自动提交/推送。向用户报告结果后停止，不自行补binary_edge、rule_node、反向Airport、新阈值或新种子。

## 5. 必须披露的局限

- 骨干曾见全部当前源标签；本次支持/校准划分只隔离原型与阈值步骤，非严格独立源泛化验证。经验0.8精度与相关成员对不是统计可靠性保证。
- 源预评价事实：Airport真类2接纳约3.45%、同类率0；Twitch真类1接纳约0.10%、同类率0。多数类纯度高不能掩盖尾类失败。拒绝预测类也不等于所有同真实类中心均被拒绝。
- 显式MLP作用于原二元边和新增群组；缺binary_edge，不能把算子收益只归于多成员超边。node对照只覆盖Top5，缺rule_node。
- 新增群组保留中心身份，不合并同成员组，与旧E43 set去重不同；本批全部对照重训并配对随机流，旧数字仅作背景。
- 普通续训保留源补偿/PPMI路径，结构路径关闭源补偿；与baseline差值包含路径差异，最严格归因看四因子与匹配对照。
- 本批未实现外部原句/事件证据、先验冲突自动开关或新增平衡损失。不是MMGraph-Agent复现，不宣称新MLP/残差首创，不证明普通图不可替代。
- target_labels_read=false指本批准备/训练进程，不是全研究历史从未接触目标真值；旧E47A隔离偏差不能抹去。Python读取钩子不是操作系统形式化隔离证明。

## 6. 完成回报格式

状态：评价封账完成/受阻；训练是否复用60/60；核验是否实际完成。
两任务各列10配置Macro-F1、Accuracy、尾类召回、最大预测类占比。
核心配对差值、逐seed同号数、成员数匹配随机与参数量对照结论。
源覆盖/纯度与目标事后纯度分别列，解释尾类失败是否恢复。
列支持/不支持假设、局限，明确不做显著性声明。
链接最终结果、人工分析、CSV、图、verification/closeout_manifest和实验记录。
Git未提交/未推送；不启动新实验，等待用户决定。
'''
new(REPO/'GPT实验卡_E47B_结果评价与封账_交DeepSeek_2026-12-01.md',card)
new(ROOT/'DeepSeek接手入口.md','''# DeepSeek接手入口

训练已完成60/60，不要重跑。尚未执行目标评价、60模型重放、图表与最终分析。

先读[根目录实验卡](../GPT实验卡_E47B_结果评价与封账_交DeepSeek_2026-12-01.md)，再读[阶段总结](阶段总结_训练完成待评价.md)。训练已自然结束，无需终止其他Python进程。不要直接运行run.py batch，也不要把summarize.py尚未执行误认作封账已完成。正式记录名预留给评价程序，阶段记录另存。

不启动新训练，不改阈值/成员，不提交或推送Git。按卡完成后汇报并停止。
''')
README=REPO/'README.md';body=README.read_text(encoding='utf-8-sig');first,rest=body.split('\n',1)
prefix='''**E47B训练已完成，评价交DeepSeek（2026-12-01）：**60/60个固定50轮运行已封存，目标指标/图表/最终分析尚未完成。[阶段总结](E47B_类条件构群与超边表示_2026-12-01/阶段总结_训练完成待评价.md)、[DeepSeek实验卡](GPT实验卡_E47B_结果评价与封账_交DeepSeek_2026-12-01.md)。不要重跑训练或把已备汇总脚本视作已完成封账；不自动提交/推送Git。

'''
assert 'E47B训练已完成，评价交DeepSeek' not in body;README.write_text(first+'\n\n'+prefix+rest,encoding='utf-8')
print('HANDOFF_WRITTEN; 60 completed runs; no target evaluation launched')
