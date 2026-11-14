# E21：ImGDA复现诊断与超图接入（已完成）

唯一主报告：summary/最终结论.md；配置索引：protocol_final.json。

ACMv9→Citationv1、IF20、seed0。作者骨干四条件固定200轮；我们的方法六条件固定30轮。不同预算分表，未按目标成绩选轮次或种子。未提交/推送Git。

## 有效结果

- author_results_200/released_cache：公开缓存，200轮，Accuracy74.02 / Macro-F1 63.23。
- author_results_rebuilt200_corrected/rebuilt_cache：重建源缓存，200轮，76.13 / 73.26。
- 同目录rebuilt_null：超图表示权重0，200轮，73.03 / 69.78。
- 同目录rebuilt_hyper：固定25%源超图，200轮，74.68 / 70.74。
- our_results_30：原128→16骨干，不用超图/权重0/固定25% × 普通CE/源类数量补偿。超图+数量补偿为50.07 / 44.12。
- deterministic_evaluation_corrected：相同200轮权重，统一关闭未注册Dropout的补充评估。重建缓存基线76.66 / 73.87；全部条件均报告，不选较高者。
- deterministic50：统一关闭Dropout的50轮缓存诊断；不作为最终200轮成绩。

## 复现原因与方法更新

旧Torch2.4CPU即使单线程仍有错误的图聚合；现在系统Torch2.10CPU通过独立SciPy前向、梯度、10轮训练路径和续跑首步核验。原源缓存与当前源图不兼容，原图直接边覆盖0.70%，重建99.67%；目标缓存98.28%，保留原版。特征、标签、诱导边身份检查全部通过。

重建保留作者公开norm()规则（40次随机游走、最大长度5、signed PMI），没有用目标标签，也没有直接更改为论文的正PPMI。prepared文件绑定源索引和原图边哈希。

超图沿用原二元边+输入余弦Top5中心群组，以归一化关联矩阵B的BBT传播。作者骨干共享原512×512两层GCN和源补偿参数，只在源global表示融合25%H；目标路径不改。我们的方法保持原128→16骨干和注意力，仅把源CE替换为论文Eq13的CE(logits+log源类数量)，推断用原logits；可复用实现method_update.py。本批不学习门控，沿用E20统一初始化，门控参数不参与训练。

## 执行与证据

环境D:/Python/python.exe（Torch2.10CPU）；vendor为本地纯Python PyG2.6.1，类型注解有Python3.14兼容补丁。cpu_scatter是等价原生加法聚合适配。fast_encoder.py的稀疏执行通过前向/梯度和原始训练路径核验。作者源快照在E18/reference，未修改。

有效训练入口run_author_public200_only.py、resume_author_corrected.py、run_ours.py；完整JSON存在时跳过。仅有未完成trace会拒绝覆盖，须查明后按检查点进入新attempt目录。

最终汇总依次：evaluate_checkpoints_corrected.py、summarize_corrected.py、finish_report_corrected.py。概率独立复算见summary/verification.json，确定性评估复核见deterministic_evaluation_corrected/verification.json，源与初始化哈希见code_audit_final.json。

## 历史证据的更正

author_results_rebuilt200是初版续跑：误把eval后RNG当eval前，额外做一次eval，已从严格配对主表排除；原文件和summary_rng_shifted_stage2保留。正确续跑三组全部从原50轮状态重做51–200，没有按成绩选择旧新结果。

公开缓存50轮的旧提取项是固定权重的一次额外随机评估，不是原eval逐位重放；严格50轮比较看deterministic50。公开缓存200轮只保存eval后RNG，无法重放原同次随机eval；三个修正条件保存eval前后RNG，原概率重放最大误差均0。四组统一确定性重复推断均逐位一致。

论文Table1参考：A→C、IF20，Micro77.30±1.05、Macro73.92±0.83，五次运行；本批一个种子CPU固定末轮，尚非完整主表复现。作者公开代码与论文的注意力、锚点、补偿和对比损失差异见public_code_audit.json。
