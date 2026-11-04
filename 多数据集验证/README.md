# 多数据集验证

## E07：正式移除均值项与逐次可视化

`run_multidataset.py`复用的正式核心已默认移除均值惩罚，每次运行自动生成四面板PNG。历史复现须显式开启`--legacy-mean-penalty`，旧批处理脚本已显式保留它。
本轮只改变均值项，运行两个代表方向的baseline/generator、IF20、seed200、固定200轮。结果目录`no_mean_v1_results`与旧数据分开保存。

```powershell
python run_multidataset.py --source acm --target citation --ifs 20 --seeds 200 --variants baseline generator --epochs 200 --threads 2 --output no_mean_v1_results
python run_multidataset.py --source dblp --target acm --ifs 20 --seeds 200 --variants baseline generator --epochs 200 --threads 2 --output no_mean_v1_results
python summarize_no_mean.py
```

图表与新旧对照见[本轮报告](no_mean_v1_results/结果与图表.md)。未额外改变归一化、正则、域对抗、目标熵或训练预算。

数据来自ASN作者仓库 https://github.com/yuntaodu/ASN/tree/main/data 。下载时固定commit，原文件SHA256与字段检查见data_audit.json。原始数据含5类多标签，用户明确选择先用单标签子集。

## 派生数据与边界

prepare_singlelabel.py只保留group行和为1的节点，取诱导子图；不把多标签argmax成单标签。保留作者同一版本的6775个特征列及5个标签列。原始mat文件保留。

|域|原始节点|移除多标签节点|保留节点|无向边|
|---|---:|---:|---:|---:|
|ACM|9360|581|8779|13547|
|Citation|8935|166|8769|14783|
|DBLP|5484|15|5469|8085|

prepared中的original_ids.npy映射到原mat节点。单标签筛选是数据集定义步骤，训练时目标真实类别不用于构图、损失或模型选择。本派生数据不是ASN原多标签任务的官方复现，也不能与旧UDAGCN 7537维6类数据拼接或合并成绩。

## 首轮固定协议

- 6个有向迁移任务，源域请求IF20，种子200，200轮末轮评价。
- baseline与generator各一组，共12次，不加入领袖修正或其他新损失。
- 源图按可行指数长尾下采样，保留源节点全标注；目标使用完整单标签子集。
- 生成器为原边二元超边＋中心及Top-5余弦相似节点群组；只作用于源域；融合0.25，复用GCN权重。
- 复用../UDAGCN_超图实验/run_experiment.py的训练核心，仅替换load_domain和ROOT。所有缓存与结果单独保存。
- 两个CPU工作进程，每个2线程，不安装新环境、不使用目标测试指标选参数。
- 结果只说明这组三域、单比例和单种子的现象，尚不是多图类型泛化证明。

```powershell
python prepare_singlelabel.py
python run_pilot_batch.py --pairs acm:citation citation:dblp dblp:acm
python run_pilot_batch.py --pairs citation:acm dblp:citation acm:dblp
python summarize_pilot.py
```

源域JSON索引指向单标签派生图；如需原mat索引，使用prepared/{source}_original_ids.npy[source_original_indices]。逐次JSON记录实际IF，预测NPZ可独立复算指标。

## 基线退化诊断（2026-11-04）

独立目录baseline_diagnosis保存受控对照，不覆盖首轮结果，不改共享训练核心。
两个代表方向ACM→Citation与DBLP→ACM，固定IF20、seed200、200轮。
均值惩罚/域对抗/目标熵三个二元开关形成16次全因子对照，另加ACM→Citation的仅局部图、无图传播两个编码对照，共18次。
全部目标指标在训练完成后回溯计算，中间轮次不用于选择模型。

已发现：继承的权重均值项会使源域未见特征的权重负向漂移；关闭该项后源监督参照恢复部分迁移能力；熵项可强化多数类集中，域对抗在DBLP→ACM仍明显负迁移。详细证据、边界及全表见baseline_diagnosis/受控对照结果.md。
这属于诊断，尚非修复后基线的多种子验证。

```powershell
python run_baseline_diagnosis_batch.py
python run_baseline_diagnosis_batch.py --settings no_mean_source_only no_mean_full
python run_baseline_diagnosis_batch.py --settings no_mean_no_entropy no_mean_no_adversary
python diagnose_baseline.py --source acm --target citation --setting local_source_only
python diagnose_baseline.py --source acm --target citation --setting identity_source_only
python audit_baseline_inputs.py
python check_graph_feature_transfer.py
python summarize_baseline_diagnosis.py --require-complete
python plot_baseline_diagnosis.py
```

原基线精确复跑的预测一致率100%。最终汇总独立复算18次实验的162个检查点指标，并核对各方向的源采样索引哈希一致。
