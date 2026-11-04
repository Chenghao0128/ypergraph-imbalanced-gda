# UDAGCN 源域超图初步实验

## E08收益机制审计

完成正向七设置三种子21次、反向三设置单种子3次，共24次完整训练，均去均值、固定200轮；每次保存概率与最终检查点（检查点仅本地，Git忽略*.pt），生成四面板图。另做固定强度1的源先验补偿，不用目标真实比例。
正向相似群组61.99%，零融合55.95%，打乱构群特征行68.64%；尾类硬门控未稳定放大。补偿后相似群组64.61%、打乱群组70.92%。反向仅一seed打乱群组+补偿49.41%，尚低于历史旧配方基线53.33。

结果：[正向全部对照](gain_audit_results/收益机制与探索.md)、[反向复核](gain_reverse_results/反向复核.md)、[机制与局限](../实验记录/06_收益机制假设.md)。

```powershell
python run_gain_audit.py
python run_gain_controls.py
python analyze_gain_embeddings.py
python probe_source_prior.py
python summarize_gain_audit.py --require-complete
python run_gain_reverse.py
python summarize_gain_reverse.py
```

完整结果已在Git中，运行时会跳过；若需重建未入Git的检查点，请先使用新输出目录完整训练，并将分析脚本的OUT指向新目录，勿覆盖原始证据。首次并发控制因内存压力中断后，改为单进程队列完整重跑；中断日志不计为性能结果。源先验补偿与打乱群组都是探索性参照，不是已验证的新方法贡献。

## 当前训练默认值与自动图表（E07）

正式训练已默认移除线性权重均值项，默认输出目录为`results_no_mean`。未额外加入L2、权重衰减或特征归一化。
历史配置复现须给下文旧训练命令追加`--legacy-mean-penalty`；同名结果的损失配方不一致会报错，避免静默复用旧结果。
每次训练结束自动保存同名PNG：混淆矩阵、逐类召回、真实/预测类别分布及训练损失。目标标签只在训练完成后用于图表与评价。

> 最新状态（2026-11-04）：三种子复核已完成，见本文末节。下文首轮尚未完成种子201/202的描述是当时的历史状态。新三域受控诊断已确认继承的权重均值惩罚会造成退化；当前代码和旧结果保留用于追溯，不应直接当作修正后推荐基线。见[基线诊断](../多数据集验证/baseline_diagnosis/受控对照结果.md)与[实验总览](../README.md)。

这是保留 UDAGCN 核心训练机制的现代稀疏重实现，并增加仅作用于源域的超图通道。原始仓库 `../UDAGCN` 未修改。结果不是 WWW 2020 论文数字的严格复现，也不是 GraphDEH 官方代码复现。

## 数据与实验设置

- 下载来源：UDAGCN README 中作者公开的 Google Drive 文件 `1DzQ3QN9yjQxU4vtYkXyCiJKFw7oCCPSM`。
- 作者下载包实际包含 ACM 7410 节点、DBLP 5578 节点；均为 7537 维特征、6 类单标签整数标签。未自行增加 Citation 数据。
- 原始 ACM 类别数量 `[1502,969,2947,1324,201,467]`，DBLP `[928,1094,906,596,894,1160]`。原图本身不均衡，`--ifs 0` 表示原始分布，绝不表示平衡。
- `--ifs 50` 按原始类别频次排序，按指数序列下采样源域节点，生成诱导子图；所有保留源节点标签可用。类别数量和结构会一起变化，尚未做独立的结构因果实验。实际 IF 和各类数量记录于 JSON。
- 源域与目标域共享类别空间和特征维度。目标域仅末轮评价时读取标签值，不用标签构图、训练、早停或调参。
- 首轮固定 200 轮、预设种子200、两个方向 ACM→DBLP、DBLP→ACM，两种源分布、三个版本，共12次完整训练。原拟3个种子，但本机内存使用超过90%、CPU耗时较长，首轮主动缩小范围；种子201/202尚未完成，不纳入结论。多种子命令保留如下。超图融合 eta=0.25、相似 K=5 是预设值，未按目标分数搜索。
- 报告 Accuracy、Macro-F1、BAcc、逐类召回率、源域尾部类别在目标域上的平均召回率。尾部按当前源域类别数低于源域均值定义，目标域本身未必长尾。

## 三个对照

1. baseline：局部GCN＋PPMI全局GCN＋注意力，源域分类＋域对抗＋目标熵。
2. generator：源域增加邻接超边和特征相似超边。
3. enhanced：在 generator 上增加少数类代表和扩散朋友构成的超边。

## 扩展为10 20 50三档

2026年11月4日补跑：两个迁移方向、IF10与IF20、种子200、200轮、三版本，共新增12次。IF50六次结果复用，采样索引SHA256逐项核对完全一致。

ACM原始IF约14.66，旧的“固定最大类数量、仅截断尾类”规则不能形成IF10。本次统一使用可行的指数长尾序列：先按原始类数量排序，以 `min(count[c] * IF**(rank/(C-1)))` 确定最大类预算，再按指数递减生成各类预算，向下取整。必要时降低头类数量，不过采样、不增加节点。该规则在IF50与旧采样完全相同。不同IF下总节点数、连边和头类预算会变化，不能当作仅改变一个标签比率的因果实验。

种子200实际类数量（按标签0到5）：

|源域|请求IF|类数量|实际IF|
|---|---:|---|---:|
|ACM|10|1268 504 2010 800 201 318|10.00|
|ACM|20|1502 453 2734 825 136 248|20.10|
|ACM|50|1347 281 2947 616 58 128|50.81|
|DBLP|10|461 731 291 116 183 1160|10.00|
|DBLP|20|349 637 192 58 105 1160|20.00|
|DBLP|50|242 530 110 23 50 1160|50.43|

```powershell
python run_experiment.py --source acm --target dblp --ifs 10 20 50 --seeds 200 --epochs 200 --threads 2 --output pilot_results
python run_experiment.py --source dblp --target acm --ifs 10 20 50 --seeds 200 --epochs 200 --threads 2 --output pilot_results
python summarize_results.py
```

源域表示为 `(1-eta)*z_uda + eta*z_hyper`；目标域仍为 `z_uda`。HGNN共享GCN两层权重与偏置，三个版本参数数目相同。三版本共享同一源域抽样、PPMI缓存、初始化与优化预算；不同传播路径消耗的随机数不同，不宣称各轮dropout完全一致。

## GraphDEH 构图实现约定

- 邻接：每条无向边是一条二元超边。
- 相似：每个源节点及余弦 Top-5 非自身邻居组成一条超边。相似成员不按标签过滤。这是对原文歧义的明确约定。
- 扩散：alpha=0.05 的行随机 PPR，100 次稀疏迭代，每步 Top-32；不是精确逆矩阵，也不同于只在完整计算后Top-K。采用行表示起点的约定，与原文 AD^-1 的列随机方向不同，不能混称。
- 每个源域少数类选领袖：类内扩散影响和的0.2倍减去类外的0.8倍，取本类得分最高节点。
- 增强超边：少数类节点＋本类领袖＋该节点扩散行中大于0.1的朋友。原文式(5)D记号解释为扩散矩阵S；不额外要求朋友同类。
- 合并去重；未被覆盖的节点增加单节点超边；超边权重全部为1。
- HGNN算子使用 `Dv^-1/2 H De^-1 H^T Dv^-1/2`，补齐原文缺失的转置。
- 本实验仅依赖合法的全标注源域标签选少数类和领袖。

## 与原 UDAGCN demo 的差异

- 支持CPU，不硬编码CUDA设备；无额外PyG和torch_scatter依赖。
- 参数共享只注册一次，避免原demo重复优化同一参数；GRL返回正确的梯度个数。
- 正确管理训练／评价dropout（原demo把dropout存在普通list，eval不能关闭）；本实现dropout仍为代码默认0.1。
- 依论文PPMI定义截断负值，避免负度数导致非有限值。保留原代码40轮、最长10步随机游走概率配方。每域固定一张PPMI用于两层，原代码可能按层单独采样。稀疏矩阵按行聚合，与原PyG消息传递方向未做逐数值复刻。
- 特征输入保持原值，转换为稀疏存储；没有另做目标监督特征选择。
- 使用原demo的学习率0.003、渐增熵系数0.01与最高0.05的GRL系数；保留原demo非标准的参数均值惩罚，但共享参数不重复计算。不是论文中1e-4、0.8等配置。
- 训练恰好200轮；原demo循环为1到199。末轮一次评价，不用目标标签挑最高准确率。

## 运行

当前系统 Python 为 D:/Python/python.exe，已包含 PyTorch 2.10.0+cpu、numpy、scipy、scikit-learn、requests。未修改系统依赖。虽然有 RTX 4050，但当前 Torch 不支持 CUDA。

```powershell
python run_experiment.py --source acm --target dblp --ifs 0 50 --seeds 200 201 202 --epochs 200 --threads 2 --output pilot_results
python run_experiment.py --source dblp --target acm --ifs 0 50 --seeds 200 201 202 --epochs 200 --threads 2 --output pilot_results
python test_core.py
```

JSON保存配置、类数量、最终指标、训练损失、构图规模、参数数目与源域索引哈希。NPZ保存目标预测与源域索引，可复核逐类结果。`smoke_results` 仅为2轮功能测试，不能当成性能实验。已有结果自动跳过；改变配置请使用新的output目录。

## 结论范围

这是源域结构增强的pilot，不含新增类别平衡损失，不是完整不平衡GDA新方法。仍需普通增边、等价加权图、相同尺度的扩散对照、独立特征与结构变化、多数据集和统一基线复现，才能判断高阶机制及新颖性。不得用当前试验声称超图一定有效或超过PALA/ImGDA。

## 领袖修正 enhanced_fixed

保留旧 enhanced 逻辑与全部结果，新增 enhanced_fixed，唯一方法改动在领袖选择与无候选时的跳过规则：

- 候选必须在源诱导图上度大于0。
- 评分中的类内影响剔除自身PPR对角项，类外项不变：`0.2*(inside-Svv)-0.8*outside`。
- 候选必须具有正的非自身类内扩散质量（1e-12为数值容差，不是按目标指标选取的阈值）。
- 无候选则跳过该类整组领袖增强，保留已有邻接和相似超边。
- 没有修改Top-5相似成员、PPR近似、friend阈值、融合0.25、损失、训练轮数、种子和目标路径。
- 只表示排除结构退化，不保证被选者语义可靠或具有全类代表性。

首轮预设诊断场景为DBLP→ACM IF20和ACM→DBLP IF10，均种子200、200轮。结果单独保存在leader_fix_results，不覆盖原结果。

```powershell
python run_experiment.py --source dblp --target acm --ifs 20 --seeds 200 --variants enhanced_fixed --epochs 200 --threads 2 --output leader_fix_results
python run_experiment.py --source acm --target dblp --ifs 10 --seeds 200 --variants enhanced_fixed --epochs 200 --threads 2 --output leader_fix_results
```

## 多种子领袖修正复核

2026年11月4日扩展到种子200、201、202，固定两个场景ACM→DBLP IF10及DBLP→ACM IF20，对比baseline、generator、enhanced、enhanced_fixed。共24次，种子200八次经采样索引和配置校验后复用，补跑16次。种子控制数据抽样、PPMI和初始化。没有按目标指标挑种子，固定200轮、eta=0.25、原有损失与采样协议。

结果独立保存于multi_seed_results；批次清单batch_manifest.json记录代码哈希和复用文件；summarize_multiseed.py核对预测和样本一致性后报告均值、样本标准差、逐种子配对差值。

```powershell
python run_experiment.py --source acm --target dblp --ifs 10 --seeds 200 201 202 --variants baseline generator enhanced enhanced_fixed --epochs 200 --threads 2 --output multi_seed_results
python run_experiment.py --source dblp --target acm --ifs 20 --seeds 200 201 202 --variants baseline generator enhanced enhanced_fixed --epochs 200 --threads 2 --output multi_seed_results
python summarize_multiseed.py --require-complete
```
