# E09：近期论文数据上的多类型验证

日期2026-11-05。8张图、3类网络、14个方向；正式比较56次完整训练（4版本），并对这56个模型逐一进行推理补偿评价，不重新训练。只跑seed200，不能说明跨种子稳定性。

论文来源与选择理由见[论文与数据来源](论文与数据来源.md)。完整指标和图表在[结果报告](summary/结果与图表.md)。

## 数据

|类型|域|节点数|特征|类别|源分布|
|---|---|---|---:|---:|---|
|Airport|Brazil / Europe / USA|131 / 399 / 1190|239度one-hot|4|请求IF10，实际比率见JSON|
|WebKB|Cornell / Texas / Wisconsin|183 / 183 / 251|1703|5|保留自然分布，Texas有一类仅1个节点|
|Twitch|PTBR / ES|1912 / 4648|3170|2|请求IF10|

Airport/WebKB各6个有向迁移，Twitch双向。三类分别汇总，不作跨类型统一均值先进性结论。

## 协议与版本

- 复用现代稀疏UDAGCN核心，去掉均值项，128→16、lr0.003、200轮末轮、seed200；未增加权重衰减或做目标标签调参。
- baseline无超图；generator为原边二元超边+中心Top5余弦群组；shuffled只打乱构群特征行，训练特征/标签不变；null构建生成器但eta0，保留额外分支随机数消耗。
- 超图只作用于源域，固定融合0.25；同方向各版本源索引、参数量与初始化预算一致。零融合用于匹配额外分支随机流。
- 对每个模型额外应用固定强度1的log(p_model)−log(源类频率)推理补偿，目标真实比例不参与。它是常规参照，不是创新。
- Airport完整图先去自环并对称化，再构造度特征；源诱导采样后保留这些特征。其他类型保持发布的特征列。
- WebKB必须统一具名类别。18次未对齐编码的初始试跑在results/保留并排除，正式结果只来自results_webkb_aligned/。原适配代码的快照保存在reference_code/供追溯。
- 标签规范化属于共同任务定义，不是目标监督训练；没有按目标分数搜索标签排列。
- 每次训练及补偿均有四面板PNG：混淆矩阵、逐类召回、真实/预测分布、损失。补偿图沿用原模型损失曲线。LR探针另有三面板图，不是参数量匹配的消融。

## 复现顺序

```powershell
python download_prepare.py
python prepare_webkb.py
python audit_webkb_semantics.py
python align_webkb.py
python run_batch.py
python run_aligned_batch.py
python run_null_batch.py
python summarize.py
python verify.py
```

run_batch.py已跳过原数字标签的WebKB，必须走aligned入口。run_remaining.py是本次保留旧无效试跑并补跑的历史调度脚本，非首次复现的必需步骤。

原始数据、prepared与缓存不入Git；结果、概率、预测和图表入Git，检查点仅本地。已有结果自动跳过；完整重训请复制脚本及准备数据到新实验目录，使用新输出位置，不覆盖原证据。

## 解释范围

这里只使用近期论文采用的数据家族，不是TASSC/RSGDA官方实现或原文协议复现。源域诱导采样同时改变数量与结构，WebKB保留自然分布；小图少数类样本极少、二分类可能塌缩，需结合逐类指标。后续应补多种子、仅源监督图参照和稳定骨干，再讨论普适增益。
