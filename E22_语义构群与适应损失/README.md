# E22 语义构群与适应损失（已完成）

ACMv9→Citationv1、IF20、seed0、固定200轮，3构群×2损失共6组。见protocol.json。

三种结构：不加H、旧输入Top5 H、源训练标签约束的同类Top5 H。源global固定25%融合H，原二元边保留，目标不用H。两损失为相同源CE，以及源CE+公开CB/CD。保持原作者逐源节点补偿及温度计数，不同时引入论文Eq13。

新协议注册Dropout模块，最终确定性评估；H的随机数流单独隔离。protocol_verification.json在真实数据上验证source/full两种配方的权重0连续三步与基线参数/RNG完全相等，并验证BBT与加权图两层前向/反向等价。因此无需把代数相同的加权图重复训练成新方法成绩。

训练入口train.py --structure baseline|top5|semantic；每个独立worker依次source/full。每50轮保存独立检查点（优化器之后、无跨轮评估），可恢复优化器与Torch/Numpy/Python RNG；旧trace保留，新attempt单独日志。锁文件防重复进程。没有目标选轮次、参数或种子。

每批完成后保存独立指标复算、逐类、预测分布、源拟合、批次图及中文失败分析。本批不自动提交/推送Git。

最终结论：summary/实验结论.md；独立复算：summary/verification.json；六个最终模型概率重放误差均0：checkpoint_verification.json。图：summary/interaction.png、summary/class_recall.png、summary/batch_comparison.png。所有后续建议尚未启动。
