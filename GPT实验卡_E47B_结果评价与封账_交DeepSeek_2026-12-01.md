# GPT实验卡：E47B 已有训练结果评价与封账（交DeepSeek）

签发/交接日期：2026-12-01。用户明确要求总结已有工作，把没做完的交DeepSeek。任务性质：只做已完成训练的复核、末轮评价、图表和记录；禁止新训练、改阈值或扩展矩阵。完成后报告并停止，不自动提交或推送Git。

## 1. 真实位置和当前状态

真实完整Git仓库：`E:\知识图谱图的域迁移问题\实验`。不要使用桌面同名的不完整目录。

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
python -B "E:\知识图谱图的域迁移问题\实验\E47B_类条件构群与超边表示_2026-12-01\summarize.py"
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
python -B "E:\知识图谱图的域迁移问题\实验\E47B_类条件构群与超边表示_2026-12-01\final_verify.py"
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
