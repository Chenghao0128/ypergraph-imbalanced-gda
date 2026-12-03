# E47A 封账复核（2026-11-30）

状态：完成，披露历史协议偏差。原 E47A 输出原样保留。没有训练、调参、重跑旧实验或启动 E47B；没有提交或推送 Git。

正式阅读入口：

- [实验方案](实验方案.md)
- [实验结果](summary/实验结果.md)
- [中文失败分析](summary/实验分析.md)
- [Stage1封存manifest](summary/stage1_manifest.json)
- [实测核验](summary/verification.json)
- [最终交付核验](summary/closeout_verification.json)
- [全部文件交付SHA](summary/delivery_manifest.json)
- [实验记录](../实验记录/47A_结构收益条件审计.md)

历史隔离证据不足，不能回填成通过。新 Stage1 的 target_labels_read=false 仅指使用剥离副本的独立进程；export 前处理明确会反序列化带标签容器。原型按冻结定义修正，非proto逐中心数组与旧版完全相同。

安全执行入口为 e47a_closeout.py 的 export / stage1 / stage2 三个独立进程，且只可在全新输出目录按方案执行；断点或重复运行会拒绝覆盖。audit.py 是复用的计算辅助模块，封账流程通过 wrapper 注入无标签加载器；不得直接运行 audit.py 的原有命令行入口，它仍保留历史默认加载器。e47a_report.py 负责中文报告和补充图，不得重复运行覆盖已有结果。

逐节点完整概率另在 Stage2 后由 e47a_probability_evidence.py 仅从去标签输入重放并补存，匹配此前封存的预测和置信度；其时间真实记录，不冒充Stage2前证据。supplementary_no_target_node_probabilities_*.npz含source/target全局概率、source共享路径概率和显式center_id；标识可结合文件名task/seed和字段前缀还原。读取日志和哈希见 supplementary_no_target_probability_manifest.json。原Stage1 manifest和其封存文件未改变。

主指标和逐类P/R/F1、预测分布的CSV均来自已有固定末轮预测复算；没有重训练。反向无结构比较是base200，非等预算普通续训。所有均值±标准差使用三种子样本标准差。n=9相关仅描述，3个配对反向点独立列出，不作相关结论。

inputs中的权重/数据副本以及summary中的NPZ大文件按现有.gitignore保留本机；代码、小型CSV、图和文档尚未提交。
