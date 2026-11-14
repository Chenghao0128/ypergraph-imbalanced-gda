# E18 ImGDA/PALA与我们的超图

2026-11-12实际启动准备。作者源码快照及版本JSON已下载；独立Python3.11+Torch2.4CPU/PyG2.6.1环境安装中，完成后自动建立runtime副本并各跑2轮最小验证。reference保持原样；CPU可移植性及固定末轮修改记录写入runtime。

两轮结果不是正式成绩。先审计源采样/PPMI缓存及CPU数值，再跑固定200轮。不得将target-best作者原数字当本批成绩。源不平衡协议优先作者发布的ACMv9/Citationv1、IF10/20/50缓存，不套用E17 Airport32标签mask；这是为了先确保方法实际可运行，不是按目标分数挑数据。

对照包括作者ImGDA、PALA、我们的UDAGCN风格baseline/eta0/源Top5/两两相似0.5。骨干和参数量不同必须报告。我们的超图不是GraphDEH完整版，也不是RSGDA超图扩展。全部结果新目录、固定末轮、逐类指标/图表/失败证据、环境/代码/索引哈希保留。用户要求不自动Git操作。进度见setup_stdout.log和setup_stderr.log、smoke目录；目前还没有正式成绩。
